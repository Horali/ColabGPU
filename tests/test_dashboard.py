"""Offline unit and HTTP/SSE integration tests for factory.dashboard."""

from __future__ import annotations

import contextlib
import gc
import json
import socket
import sqlite3
import threading
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from factory.dashboard import (
    DEFAULT_DASHBOARD_PORT,
    DashboardService,
    PortInUseError,
    create_server,
    main,
    resolve_factory_root,
)
from factory.dashboard.parsers import (
    extract_export_summary,
    extract_milestones,
    parse_colab_sessions_output,
    parse_cpu_sidecar_job,
    parse_job_progress,
    parse_watchdog_line,
    parse_watchdog_log,
)
from factory.queue_db import QueueDB


def _make_synthetic_factory(tmp_path: Path) -> Path:
    root = tmp_path / "factory"
    (root / "queue").mkdir(parents=True)
    (root / "logs").mkdir(parents=True)
    (root / "outputs" / "datacrunch2_wave4_v2").mkdir(parents=True)

    db_path = root / "queue" / "g4_factory.sqlite3"
    qdb = QueueDB(db_path)
    j1 = qdb.enqueue_job(
        name="clipmaker_wave4_m6_vision",
        project="ClipMaker",
        script_path="dummy.ipynb",
        priority=40,
        gpu="G4",
        max_hours=10.0,
        env_vars={"M6_TIER2_MAX_HOURS": "7.5", "M6_TIER2_MAX_CLIPS": "6550"},
    )
    j2 = qdb.enqueue_job(
        name="datacrunch2_wave4_v2",
        project="CrunchDAO",
        script_path="dc2.py",
        priority=5,
        gpu="A100",
        max_hours=7.0,
    )
    qdb.enqueue_job(
        name="quantbot_pending_test",
        project="QuantBot",
        script_path="qb.py",
        priority=60,
        gpu="H100",
    )
    with contextlib.closing(qdb._connect()) as conn:
        conn.execute(
            "UPDATE jobs SET status='running', worker_id=1, retries=2, max_retries=8, "
            "created_at='2026-12-19T16:00:00Z', started_at='2026-12-19T22:40:00Z', cu_estimate=95.0 WHERE id=?",
            (j1,),
        )
        conn.execute(
            "UPDATE jobs SET status='done', worker_id=1, "
            "started_at='2026-12-19T12:58:24Z', finished_at='2026-12-19T15:29:44Z', cu_estimate=7.88 WHERE id=?",
            (j2,),
        )
    qdb.record_session_cu(
        session_name="g4_factory_w1",
        worker_id=1,
        gpu_type="G4",
        started_at="2026-12-19T16:07:00Z",
        stopped_at=None,
        estimated_cu=74.1,  # ~6.0h at 12.35 CU/hr
        job_name="clipmaker_wave4_m6_vision",
    )
    del qdb
    gc.collect()

    (root / "logs" / "job_clipmaker_wave4_m6_vision.log").write_text(
        "\n".join(
            [
                "[colab] Parsing notebook '/mnt/c/x.ipynb'...",
                "[colab] Executing cell 3/7 - 8bb98ac3d341...",
                "[Tier-2 Pipeline] pending=6550 prefetch_workers=3",
                "[Tier-2 Extract+Omni] extracted=4500/6550 omni_graded=4500 dl_err=1 omni_err=0",
                "[Tier-2 Extract+Omni] extracted=4750/6550 omni_graded=4750 dl_err=2 omni_err=0",
                "RuntimeError: Connection was lost.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "logs" / "job_datacrunch2_wave4_v2.log").write_text(
        "[cv] Fold 4: train=637m val=129m (gap=4m)\n"
        "[export] Wrote /content/datacrunch2_submission_20261219_152916.zip (13.7 MB)\n",
        encoding="utf-8",
    )
    (root / "logs" / "daemon_w1.log").write_text(
        "[2026-12-19T22:40:00Z][w1] Starting job id=1 name='clipmaker_wave4_m6_vision' project='ClipMaker' gpu=G4\n",
        encoding="utf-8",
    )
    (root / "logs" / "watchdog.log").write_text(
        "\n".join(
            [
                "2026-12-20 05:25 OK | job=clipmaker_wave4_m6_vision | pid=12528(up) | gpu=90% 89829/97887MiB 196W | cpu=2% | cu=1986.42@12.61/h | stalls=0",
                "2026-12-20 05:30 BAD LOG:Traceback | job=clipmaker_wave4_m6_vision | pid=12528(up) | gpu=63% 89829/97887MiB 177W | cpu=4% | cu=1985.37@12.35/h | stalls=0",
                "2026-12-20 05:35 OK | idle pending=1 done=1 | pid=12528(up) | cu=1984.34@12.35/h | stalls=0",
                "2026-12-20 05:40 OK | job=clipmaker_wave4_m6_vision | pid=12528(up) | gpu=91% 89829/97887MiB 193W | cpu=2% | cu=1983.31@12.35/h | stalls=0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "logs" / "job_dc2_top1_cpu1.log").write_text(
        "[env] DC2_MODE=cpu_highram DC2_WINDOW_MOONS=416 cpus=8\n",
        encoding="utf-8",
    )
    (root / "queue" / "worker_1.pid").write_text("12528\n", encoding="utf-8")

    out_dir = root / "outputs" / "datacrunch2_wave4_v2"
    zip_path = out_dir / "datacrunch2_submission_20261219_152916.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("main.py", "print('ok')\n")
        zf.writestr("benchmark_report.json", "{}")
    (out_dir / "benchmark_report.json").write_text(
        json.dumps(
            {
                "oof_ensemble": {"sharpe_ic": 1.32019, "mean_ic": 0.03393, "hit_rate": 0.9105},
                "holdout_reduced_local": {"sharpe_ic": 1.38551, "mean_ic": 0.03405},
            }
        ),
        encoding="utf-8",
    )
    return root


def test_default_port_is_8797() -> None:
    assert DEFAULT_DASHBOARD_PORT == 8797


def test_resolve_factory_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    explicit = tmp_path / "explicit"
    explicit.mkdir()
    assert resolve_factory_root(explicit) == explicit.resolve()

    env_dir = tmp_path / "env_root"
    env_dir.mkdir()
    monkeypatch.setenv("COLABGPU_FACTORY_ROOT", str(env_dir))
    assert resolve_factory_root() == env_dir.resolve()
    monkeypatch.delenv("COLABGPU_FACTORY_ROOT", raising=False)

    # Simulate git worktree pointer file
    main_repo = tmp_path / "main_repo"
    wt_git_dir = main_repo / ".git" / "worktrees" / "feat-dash"
    wt_git_dir.mkdir(parents=True)
    wt_checkout = tmp_path / "wt_checkout"
    wt_checkout.mkdir()
    (wt_checkout / ".git").write_text(f"gitdir: {wt_git_dir}\n", encoding="utf-8")
    assert resolve_factory_root(base_root=wt_checkout) == main_repo.resolve()

    # Normal repo checkout (.git directory)
    (main_repo / ".git").mkdir(exist_ok=True)
    assert resolve_factory_root(base_root=main_repo) == main_repo.resolve()


def test_sqlite_strictly_readonly(tmp_path: Path) -> None:
    missing_root = tmp_path / "empty_factory"
    missing_root.mkdir()
    svc_empty = DashboardService(missing_root, enable_wsl=False)
    snap = svc_empty.get_snapshot()
    assert snap["meta"]["db_exists"] is False
    assert snap["queue"]["total"] == 0
    assert not (missing_root / "queue" / "g4_factory.sqlite3").exists()

    root = _make_synthetic_factory(tmp_path)
    db_file = root / "queue" / "g4_factory.sqlite3"
    before_mtime = db_file.stat().st_mtime_ns
    svc = DashboardService(root, enable_wsl=False, pid_alive_fn=lambda pid: pid == 12528)
    conn = svc._connect_readonly()
    assert conn is not None
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO jobs (name, project, script_path, created_at, updated_at) VALUES ('x','p','s','t','t')")
    finally:
        conn.close()

    snap_live = svc.get_snapshot()
    assert snap_live["queue"]["total"] == 3
    assert db_file.stat().st_mtime_ns == before_mtime


def test_parse_watchdog_lines_and_log(tmp_path: Path) -> None:
    ok_line = (
        "2026-12-20 03:45 OK | job=clipmaker_wave4_m6_vision(+2w) | pid=12528(up) | "
        "syn=185 | ext=186 | gpu=98% 89829/97887MiB 309W | cpu=34% | cu=2007.10@12.35/h | stalls=0"
    )
    r = parse_watchdog_line(ok_line)
    assert r is not None
    assert r["ok"] is True
    assert r["job"] == "clipmaker_wave4_m6_vision"
    assert r["extra_workers"] == 2
    assert r["syn"] == 185 and r["ext"] == 186
    assert r["gpu_pct"] == 98.0 and r["vram_used_mib"] == 89829.0 and r["vram_total_mib"] == 97887.0
    assert r["power_w"] == 309.0 and r["cpu_pct"] == 34.0
    assert r["cu_balance"] == 2007.10 and r["cu_rate"] == 12.35

    bad_line = "2026-12-20 05:30 BAD LOG:Traceback,STALLED | job=clipmaker_wave4_m6_vision | pid=12528(down) | gpu=63% 72111MiB | cu=1985.37@12.35/h | stalls=2"
    rb = parse_watchdog_line(bad_line)
    assert rb is not None
    assert rb["ok"] is False and rb["reasons"] == ["LOG:Traceback", "STALLED"]
    assert rb["pid_alive"] is False and rb["vram_total_mib"] is None and rb["power_w"] is None

    idle_line = "2026-12-20 05:35 OK | idle pending=1 done=11 | pid=12528(up) | cu=1984.34@12.35/h | stalls=0"
    ri = parse_watchdog_line(idle_line)
    assert ri is not None and ri["idle"] is True and ri["pending"] == 1 and ri["done"] == 11

    wd_path = tmp_path / "watchdog.log"
    wd_path.write_text("\n".join([ok_line, "garbage", bad_line, idle_line]), encoding="utf-8")
    assert len(parse_watchdog_log(wd_path)) == 3


def test_parse_colab_sessions_output() -> None:
    sample = "\n".join(
        [
            "[g4_factory_w1] gpu-g4-s-asso1c1-1iwzgqnt9rh9c | Hardware: G4 | Shape: Standard | Variant: GPU",
            "[?] m-s-abc123 | Hardware: None | Shape: High-RAM | Variant: CPU",
            "[h100_box] gpu-h100-xyz | Hardware: H100 | Shape: High-RAM | Variant: GPU",
        ]
    )
    sessions = parse_colab_sessions_output(sample)
    assert len(sessions) == 3
    assert sessions[0]["hardware"] == "G4" and sessions[0]["kind"] == "gpu"
    assert sessions[1]["name"] == "cpu_highram_sidecar" and sessions[1]["kind"] == "cpu"
    assert sessions[1]["cu_rate"] == 0.26 and sessions[1]["default_cpus"] == 8 and sessions[1]["default_ram_gb"] == 51.0
    assert sessions[2]["hardware"] == "H100" and sessions[2]["cu_rate"] == 19.0


def test_parse_job_progress_variants() -> None:
    # 1. Tier-2 Extract+Omni with cap tighter than rate ETA and tail error resilience
    t2 = (
        "[colab] Parsing notebook 'm6.ipynb'...\n"
        "[colab] Executing cell 3/7 - 8bb98ac3d341...\n"
        "[Tier-2 Pipeline] pending=6550 prefetch_workers=3\n"
        "[Tier-2 Extract+Omni] extracted=4750/6550 omni_graded=4750 dl_err=2 omni_err=0\n"
        "RuntimeError: Connection was lost.\n"
    )
    p = parse_job_progress(
        t2,
        {"M6_TIER2_MAX_HOURS": "7.5"},
        max_hours=10.0,
        total_elapsed_h=6.4,
        attempt_elapsed_h=0.2,
        status="running",
    )
    assert p["source"] == "tier2_clips"
    assert p["percent"] == pytest.approx(72.5, abs=0.1)
    assert "4,750 / 6,550 clips" in p["label"]
    assert p["eta_h"] == pytest.approx(1.1, abs=0.05)  # 7.5h cap tighter than ~2.4h rate ETA
    assert "7.5h Tier-2 cap" in p["eta_note"]
    assert p["recent_error"] is not None

    # 2. Optuna trials
    po = parse_job_progress("Trial 42 finished\n", {"META_VOL_OPTUNA_TRIALS": "120"}, max_hours=4.0, total_elapsed_h=0.5, attempt_elapsed_h=0.5, status="running")
    assert po["source"] == "optuna" and po["current"] == 42 and po["total"] == 120

    # 3. Splits / Folds
    ps = parse_job_progress("[colab] Executing cell 2/4\nsplit 4/5\n", {}, max_hours=2.0, total_elapsed_h=0.4, attempt_elapsed_h=0.4, status="running")
    assert ps["source"] == "splits" and ps["percent"] == 80.0

    # 4. Epochs
    pe = parse_job_progress("[StudentDistill Epoch 7/8] loss=0.02\n", {}, max_hours=2.0, total_elapsed_h=0.2, attempt_elapsed_h=0.2, status="running")
    assert pe["source"] == "epochs" and pe["percent"] == 87.5

    # 5. Cell fallback
    pc = parse_job_progress("[colab] Executing cell 3/7 - prep\n", {}, max_hours=2.0, total_elapsed_h=0.2, attempt_elapsed_h=0.2, status="running")
    assert pc["source"] == "cells" and pc["current"] == 3 and pc["total"] == 7

    # 6. Time-cap fallback
    pt = parse_job_progress("starting up...\n", {}, max_hours=4.0, total_elapsed_h=1.0, attempt_elapsed_h=1.0, status="running")
    assert pt["source"] == "time" and pt["percent"] == 25.0 and pt["eta_h"] == 3.0


def test_export_summary_and_milestones(tmp_path: Path) -> None:
    root = _make_synthetic_factory(tmp_path)
    out_dir = root / "outputs" / "datacrunch2_wave4_v2"
    bad_zip = out_dir / "corrupt.zip"
    bad_zip.write_bytes(b"not a zip")
    log_text = (root / "logs" / "job_datacrunch2_wave4_v2.log").read_text(encoding="utf-8")
    zip_cache: dict = {}
    summary = extract_export_summary("datacrunch2_wave4_v2", out_dir, log_text, zip_cache)
    assert summary["zip_count"] == 2
    assert summary["all_zips_valid"] is False
    assert any(m["label"] == "OOF Sharpe IC" and m["value"] == "1.3202" for m in summary["metrics"])

    milestones = extract_milestones(
        running_logs={"clipmaker_wave4_m6_vision": (root / "logs" / "job_clipmaker_wave4_m6_vision.log").read_text(encoding="utf-8")},
        jobs=[{"name": "datacrunch2_wave4_v2", "project": "CrunchDAO", "status": "done", "finished_at": "2026-12-19T15:29:44Z", "cu_estimate": 7.88}],
        exports_by_job={"datacrunch2_wave4_v2": summary},
        daemon_tail="[2026-12-19T22:40:00Z][w1] Starting job id=1 name='clipmaker_wave4_m6_vision'\n",
        watchdog_rows=parse_watchdog_log(root / "logs" / "watchdog.log"),
        cpu_log_name="dc2_top1_cpu1",
        cpu_log_tail="[env] DC2_MODE=cpu_highram cpus=8\n",
    )
    badges = {m["badge"] for m in milestones}
    assert "CLIPS" in badges and "EXPORT" in badges and "ALERT" in badges and "CPU" in badges


def test_wsl_poller_fallback_and_throttle(tmp_path: Path) -> None:
    root = _make_synthetic_factory(tmp_path)
    calls = {"n": 0}

    def _flaky_probe() -> dict:
        calls["n"] += 1
        raise RuntimeError("wsl unavailable")

    svc = DashboardService(
        root,
        enable_wsl=True,
        wsl_poll_interval_s=1.0,  # must be clamped >= 20s
        wsl_probe_fn=_flaky_probe,
        pid_alive_fn=lambda _: True,
    )
    assert svc.wsl_poll_interval_s >= 20.0
    svc.poll_wsl_once()
    snap = svc.get_snapshot()
    assert calls["n"] == 1
    assert snap["cu"]["source"] == "watchdog"
    assert snap["cu"]["balance"] == 1983.31
    assert len(snap["sessions"]) == 1 and snap["sessions"][0]["from_watchdog"] is True


@pytest.mark.parametrize("age,stalls,vram,expected", [
    (2, 0, 89829, True), (16, 0, 89829, False),
    (2, 1, 89829, False), (2, 0, 10240, False),
])
def test_detached_requires_recent_kernel_evidence(tmp_path, age, stalls, vram, expected):
    root = _make_synthetic_factory(tmp_path)
    job = "clipmaker_wave4_m6_vision"
    (root / "logs" / f"job_{job}.log").write_text("RuntimeError: Connection was lost.\n")
    (root / "logs" / "watchdog.log").write_text(
        f"2026-12-20 05:00 BAD LOG:Traceback | job={job} | gpu=91% {vram}/97887MiB 193W | stalls={stalls}\n"
    )
    now = datetime(2026, 12, 20, 5, age).astimezone(timezone.utc)
    svc = DashboardService(root, enable_wsl=False, now_fn=lambda: now)
    snapshot = svc.get_snapshot("all")
    assert snapshot["active_jobs"][0]["progress"]["detached"] is expected
    assert snapshot["telemetry"]["vram_pct"]["points"][0]["v"] == round(100 * vram / 97887, 1)


def test_parse_cpu_sidecar_job_phases() -> None:
    now = datetime(2026, 12, 19, 23, 15, 0, tzinfo=timezone.utc)  # 2026-12-20 06:15 WIB

    # 1. Uploading bundle with chunk progress & ETA
    up_log = (
        "[2026-12-20 05:53:57] Starting isolated High-RAM CPU session 'cpu_highram_sidecar'...\n"
        "[2026-12-20 05:54:05] CPU runtime ready: cpus=8 ram_gib=50.99\n"
        "[2026-12-20 05:54:07] Uploading datacrunch2_top1_cpu2.zip (1,903,080,874 bytes) -> /content/jobs/dc2_top1_cpu2...\n"
    )
    pu = parse_cpu_sidecar_job(
        up_log,
        job_name="dc2_top1_cpu2",
        active=True,
        upload_chunk_progress=(103, 114),
        now_utc=now,
    )
    assert pu["project"] == "CrunchDAO"
    assert pu["cpus"] == 8 and pu["ram_gb"] == 51.0
    assert pu["is_uploading"] is True
    assert pu["upload_done"] == 103 and pu["upload_total"] == 114
    assert pu["progress"]["percent"] == pytest.approx(90.4, abs=0.1)
    assert "103 / 114 upload chunks" in pu["progress"]["label"]
    assert pu["progress"]["eta_h"] is not None

    # 2. Remote training with live [status] load1 / mem_avail / elapsed
    tr_log = (
        up_log
        + "[2026-12-20 06:05:00] Bundle upload complete.\n"
        + "[2026-12-20 06:05:20] Detached training started cleanly: pid=4242\n"
        + "[2026-12-20 06:14:20] [status] pid=4242 alive=True rc=None log=8192/8192B load1=6.40 mem_avail=38.4GiB elapsed=20.4m\n"
    )
    pt = parse_cpu_sidecar_job(tr_log, job_name="dc2_top1_cpu2", active=True, now_utc=now)
    assert pt["is_uploading"] is False
    assert pt["remote_pid"] == 4242
    assert pt["load1"] == 6.4 and pt["cpu_pct"] == pytest.approx(80.0, abs=0.1)
    assert pt["ram_used_gb"] == pytest.approx(12.6, abs=0.1)
    assert pt["ram_pct"] == pytest.approx(24.7, abs=0.2)
    assert "Remote CPU Training" in pt["phase"]

    # 3. Completed SUMMARY_JSON
    done_log = tr_log + '[2026-12-20 06:30:00] SUMMARY_JSON:{"ok": true}\n'
    pd = parse_cpu_sidecar_job(done_log, job_name="dc2_top1_cpu2", active=True, now_utc=now)
    assert pd["phase"] == "Completed" and pd["progress"]["percent"] == 100.0


def test_cpu_sidecar_promoted_into_active_jobs_and_queue(tmp_path: Path) -> None:
    root = _make_synthetic_factory(tmp_path)
    (root / "logs" / "job_dc2_top1_cpu2.log").write_text(
        "[2026-12-20 05:53:57] Starting isolated High-RAM CPU session 'cpu_highram_sidecar'...\n"
        "[2026-12-20 05:54:05] CPU runtime ready: cpus=8 ram_gib=50.99\n"
        "[2026-12-20 05:54:07] Uploading datacrunch2_top1_cpu2.zip (1,903,080,874 bytes) -> /content/jobs/dc2_top1_cpu2...\n",
        encoding="utf-8",
    )
    svc = DashboardService(
        root,
        enable_wsl=True,
        wsl_probe_fn=lambda: {
            "sessions": [
                {"name": "g4_factory_w1", "endpoint": "gpu-g4", "hardware": "G4", "shape": "Standard", "variant": "GPU", "kind": "gpu", "is_highram": False, "cu_rate": 12.35, "default_ram_gb": 167.0, "default_vram_gb": 96.0},
                {"name": "cpu_highram_sidecar", "endpoint": "m-hm-cpu", "hardware": "CPU High-RAM", "shape": "High-RAM", "variant": "CPU", "kind": "cpu", "is_highram": True, "cu_rate": 0.26, "default_ram_gb": 51.0, "default_cpus": 8, "default_vram_gb": 0.0},
            ],
            "usage": {"balance": 1977.07, "rate": 12.61, "active_assignments": 2},
        },
        upload_chunk_probe_fn=lambda _logs, _job: (103, 114),
        pid_alive_fn=lambda _: True,
    )
    svc.poll_wsl_once()
    snap = svc.get_snapshot()
    assert snap["cpu_sidecar"]["active"] is True
    assert snap["cpu_sidecar"]["job_name"] == "dc2_top1_cpu2"
    assert snap["cpu_sidecar"]["upload_done"] == 103
    assert [j["name"] for j in snap["active_jobs"]] == ["clipmaker_wave4_m6_vision", "dc2_top1_cpu2"]
    assert snap["queue"]["counts"]["running"] == 2
    assert snap["queue"]["jobs"][0]["status"] == "running"
    assert snap["queue"]["jobs"][1]["status"] == "running"


def test_concurrent_cpu_uploads(tmp_path: Path) -> None:
    from factory.dashboard.service import _upload_progress

    root = _make_synthetic_factory(tmp_path)
    logs = root / "logs"
    lines = []
    for suffix, alias, index in [("a", "", 1), ("b", "_2", 2)]:
        job = f"dc2_top1_cpu2{suffix}"
        (logs / f"job_{job}.log").write_text(
            f"Starting isolated High-RAM CPU session 'cpu_highram_sidecar{alias}'\n"
            f"Uploading same.zip (123 bytes) -> /content/jobs/{job}...\n"
        )
        folder = logs / f"chunk_{suffix}"
        folder.mkdir()
        for part in range(index + 2):
            (folder / f"same.zip.part{part:04}").touch()
        lines.append(f"colab upload /logs/{folder.name}/same.zip.part{index:04} /content/jobs/{job}/.same.zip")
    chunks = _upload_progress(logs, lines)
    cpu = {"name": "cpu_highram_sidecar", "kind": "cpu"}
    svc = DashboardService(
        root, wsl_probe_fn=lambda: {"sessions": [cpu, cpu]},
        upload_chunk_probe_fn=lambda _, name: chunks[name],
    )
    svc.poll_wsl_once()
    snapshot = svc.get_snapshot()
    assert snapshot["queue"]["counts"]["running"] == 3
    a, b = snapshot["cpu_sidecars"]
    assert (a["job_name"], a["upload_done"], a["upload_total"]) == ("dc2_top1_cpu2a", 1, 3)
    assert (b["job_name"], b["upload_done"], b["upload_total"]) == ("dc2_top1_cpu2b", 2, 4)
    for card in (a, b):
        assert svc.get_logs(card["log_source"])["path_name"] == f"job_{card['job_name']}.log"


def test_busy_port_raises_clean_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    busy_port = sock.getsockname()[1]
    log_file = tmp_path / "dash.log"
    try:
        with pytest.raises(PortInUseError, match=str(busy_port)):
            create_server("127.0.0.1", busy_port, enable_wsl=False)
        rc = main(["--port", str(busy_port), "--no-wsl", "--log-file", str(log_file)])
        assert rc == 2
        captured = capsys.readouterr()
        assert "already in use" in captured.err
        assert str(busy_port) in captured.err
        assert "already in use" in log_file.read_text(encoding="utf-8")

        # Also safe when sys.stdout/sys.stderr are None (pythonw.exe)
        monkeypatch.setattr("sys.stdout", None)
        monkeypatch.setattr("sys.stderr", None)
        assert main(["--port", str(busy_port), "--no-wsl", "--log-file", str(log_file)]) == 2
    finally:
        sock.close()


def test_http_routes_security_and_sse_stream(tmp_path: Path) -> None:
    root = _make_synthetic_factory(tmp_path)
    fixed_now = datetime(2026, 12, 19, 23, 4, 0, tzinfo=timezone.utc)
    svc = DashboardService(
        root,
        enable_wsl=False,
        pid_alive_fn=lambda pid: pid == 12528,
        now_fn=lambda: fixed_now,
    )
    server = create_server("127.0.0.1", 0, service=svc)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/") as r:
            assert r.status == 200 and b"ColabGPU Factory" in r.read()
        with urllib.request.urlopen(f"{base}/static/app.css") as r:
            assert r.status == 200 and "text/css" in r.headers.get("Content-Type", "")
        with urllib.request.urlopen(f"{base}/static/app.js") as r:
            assert r.status == 200 and "javascript" in r.headers.get("Content-Type", "")
        with urllib.request.urlopen(f"{base}/api/health") as r:
            health = json.loads(r.read().decode("utf-8"))
            assert health["ok"] is True and health["service"] == "colabgpu-dashboard" and health["read_only"] is True
        with urllib.request.urlopen(f"{base}/api/snapshot?window=all") as r:
            snap = json.loads(r.read().decode("utf-8"))
            assert snap["active_jobs"][0]["name"] == "clipmaker_wave4_m6_vision"
            assert snap["active_jobs"][0]["progress"]["total_elapsed_h"] == pytest.approx(6.4, abs=0.05)
            assert len(snap["exports"]) == 1
        with urllib.request.urlopen(f"{base}/api/logs?source=watchdog") as r:
            logs = json.loads(r.read().decode("utf-8"))
            assert logs["source"] == "watchdog" and len(logs["lines"]) == 4

        # Path traversal rejected
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/api/logs?source=job:../../secret")
        assert exc_info.value.code == 400

        # Live SSE snapshot + log_init + log_append
        req = urllib.request.Request(f"{base}/api/stream?log=active&interval=0.2")
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            events: list[tuple[str, dict]] = []
            appended = False
            deadline = time.monotonic() + 4.0
            cur_event = ""
            while time.monotonic() < deadline:
                raw = resp.readline().decode("utf-8", errors="replace")
                if not raw:
                    break
                line = raw.strip()
                if line.startswith("event:"):
                    cur_event = line.split(":", 1)[1].strip()
                elif line.startswith("data:") and cur_event:
                    events.append((cur_event, json.loads(line.split(":", 1)[1].strip())))
                    if cur_event == "log_init" and not appended:
                        appended = True
                        with (root / "logs" / "job_clipmaker_wave4_m6_vision.log").open("a", encoding="utf-8") as fh:
                            fh.write("[Tier-2 Extract+Omni] extracted=4800/6550 omni_graded=4800 dl_err=2 omni_err=0\n")
                    if cur_event == "log_append":
                        break
            event_names = [e[0] for e in events]
            assert "snapshot" in event_names
            assert "log_init" in event_names
            assert "log_append" in event_names
            append_payload = next(p for e, p in events if e == "log_append")
            assert any("4800/6550" in ln for ln in append_payload["lines"])
    finally:
        server.stop_event.set()
        server.shutdown()
        server.server_close()
