"""Offline unit tests for ColabGPU headless 24/7 G4 factory."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Sequence

import pytest

from factory.colab_runner import (
    ColabAuthError,
    ColabCapacityError,
    ColabRunner,
    ColabRunnerError,
    ColabSessionLostError,
    CommandResult,
    WrongGpuError,
    classify_gpu_tier,
    is_approved_gpu,
    matches_auth_error,
    matches_capacity_error,
    matches_session_lost,
    parse_nvidia_smi_vram_gb,
    win_to_wsl_path,
    wsl_to_win_path,
)
from factory.data_feeder import DEFAULT_CATALOG_PATH, inspect_or_feed, load_catalog, refill_queue
from factory.g4_daemon import G4Daemon
from factory.queue_db import QueueDB


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class RecordingWslRunner:
    """Mock WSL colab CLI runner recording every invocation."""

    def __init__(self, gpu_line: str = "NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB") -> None:
        self.gpu_line = gpu_line
        self.calls: list[list[str]] = []
        self.exec_contents: list[str] = []
        self.fail_g4_capacity = False
        self.exec_failures_remaining = 0
        self.status_alive = False
        self.download_payload_files: dict[str, list[str]] = {}

    def __call__(
        self,
        args: Sequence[str],
        *,
        timeout_s: float | None = None,
        log_file: Path | None = None,
    ) -> CommandResult:
        cmd = list(args)
        self.calls.append(cmd)
        subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]

        if len(cmd) > 1 and "colab_adopt.py" in cmd[1]:
            if "--unregister" in cmd:
                return CommandResult(0, '{"unregistered": true}\n', "")
            if "--clone-from" in cmd:
                sess = cmd[cmd.index("--session") + 1] if "--session" in cmd else "cloned"
                return CommandResult(0, json.dumps({"cloned": True, "session": sess, "endpoint": "gpu-g4-live"}) + "\n", "")
            return CommandResult(0, '{"adopted": false}\n', "")

        if subcmd == "status":
            if self.status_alive:
                return CommandResult(0, "RUNNING", "")
            return CommandResult(1, "", "Session not found")

        if subcmd == "new":
            if "--gpu" in cmd and cmd[cmd.index("--gpu") + 1] == "G4" and self.fail_g4_capacity:
                return CommandResult(1, "", "503 Service Unavailable: capacity exhausted")
            self.status_alive = True
            return CommandResult(0, "Created session", "")

        if subcmd == "stop":
            self.status_alive = False
            return CommandResult(0, "Stopped", "")

        if subcmd in ("upload", "install"):
            return CommandResult(0, "OK", "")

        if subcmd == "download":
            dest_wsl = cmd[-1]
            win_dest = wsl_to_win_path(dest_wsl)
            win_dest.parent.mkdir(parents=True, exist_ok=True)
            win_dest.write_text("dummy_artifact", encoding="utf-8")
            return CommandResult(0, "Downloaded", "")

        if subcmd == "exec":
            f_idx = cmd.index("-f") + 1 if "-f" in cmd else -1
            target_win = wsl_to_win_path(cmd[f_idx]) if f_idx >= 0 else None
            content = target_win.read_text(encoding="utf-8") if target_win and target_win.exists() else ""
            self.exec_contents.append(content)

            if "nvidia-smi" in content:
                return CommandResult(0, self.gpu_line + "\n", "")
            if "__DL_JSON__" in content:
                return CommandResult(0, "__DL_JSON__" + json.dumps(self.download_payload_files) + "\n", "")
            if "google.colab.drive" in content or "mkdir(parents=True" in content:
                return CommandResult(0, "OK\n", "")

            if self.exec_failures_remaining > 0:
                self.exec_failures_remaining -= 1
                self.status_alive = False
                return CommandResult(1, "", "[colab] Session appears to be lost (404)")

            if log_file is not None:
                log_file.parent.mkdir(parents=True, exist_ok=True)
                log_file.write_text("Training done\n", encoding="utf-8")
            return CommandResult(0, "Training done\n", "")

        return CommandResult(0, "", "")


def test_path_conversions() -> None:
    assert win_to_wsl_path(r"C:\Users\child\PROJECTS\ColabGPU\a.py") == "/mnt/c/Users/child/PROJECTS/ColabGPU/a.py"
    assert win_to_wsl_path("/content/out.zip") == "/content/out.zip"
    assert wsl_to_win_path("/mnt/c/Users/child/out.zip") == Path(r"C:\Users\child\out.zip")


def test_queue_db_crud_priority_retries_and_cu_cap(tmp_path: Path) -> None:
    db = QueueDB(tmp_path / "factory.sqlite3")
    db.init_db()

    with pytest.raises(ValueError, match="L4/T4"):
        db.enqueue_job(name="bad_gpu", project="X", script_path="train.py", gpu="L4")

    id_low = db.enqueue_job(name="low_prio", project="QuantBot", script_path="a.py", priority=50, gpu="G4")
    id_high = db.enqueue_job(name="high_prio", project="ClipMaker", script_path="b.py", priority=10, gpu="G4")
    assert id_high > id_low

    first = db.claim_next_job(worker_id=1)
    assert first is not None and first.name == "high_prio" and first.status == "running"

    # Orphan recovery puts running job back to pending
    assert db.recover_orphaned_jobs(worker_id=1) == 1
    reclaimed = db.claim_next_job(worker_id=1)
    assert reclaimed is not None and reclaimed.name == "high_prio"

    # Retry transitions until exhausted
    assert db.mark_failed_or_retry(reclaimed.id, error="err1") == "pending"
    j = db.claim_next_job(1)
    assert j is not None and db.mark_failed_or_retry(j.id, error="err2") == "pending"
    j = db.claim_next_job(1)
    assert j is not None and db.mark_failed_or_retry(j.id, error="err3") == "pending"
    j = db.claim_next_job(1)
    assert j is not None and db.mark_failed_or_retry(j.id, error="err4") == "failed"

    db.record_session_cu(
        session_name="g4_factory_w1",
        worker_id=1,
        gpu_type="G4",
        started_at="2026-12-18T10:00:00Z",
        stopped_at="2026-12-18T12:00:00Z",
        estimated_cu=16.5,
        job_name="high_prio",
    )
    assert pytest.approx(db.total_cu_used(), rel=1e-6) == 16.5
    summary = db.get_status_summary(cu_cap=1700.0)
    assert summary["counts"]["failed"] == 1
    assert summary["counts"]["pending"] == 1
    assert summary["cu_remaining"] == pytest.approx(1683.5, rel=1e-6)


@pytest.mark.parametrize(
    "gpu_line,expected_ok,expected_tier",
    [
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB", True, "G4"),
        ("NVIDIA A100-SXM4-80GB, 81920 MiB", True, "A100"),
        ("NVIDIA H100 80GB HBM3, 81559 MiB", True, "H100"),
        ("NVIDIA L4, 23034 MiB", False, "G4"),
        ("Tesla T4, 15360 MiB", False, "G4"),
        ("NVIDIA L40S, 46068 MiB", False, "G4"),
        ("NO_GPU", False, "G4"),
    ],
)
def test_gpu_guard_classification(gpu_line: str, expected_ok: bool, expected_tier: str) -> None:
    assert is_approved_gpu(gpu_line) is expected_ok
    if expected_ok:
        assert classify_gpu_tier(gpu_line) == expected_tier


def test_wrong_gpu_triggers_immediate_stop(tmp_path: Path) -> None:
    rec = RecordingWslRunner(gpu_line="Tesla T4, 15360 MiB")
    runner = ColabRunner(worker_id=1, command_runner=rec, logs_dir=tmp_path / "logs")
    with pytest.raises(WrongGpuError, match="T4"):
        runner.ensure_session("g4_factory_w1", gpu="G4", allow_a100_fallback=False)
    stop_calls = [c for c in rec.calls if "stop" in c]
    assert len(stop_calls) >= 1
    assert all("drivemount" not in c for c in rec.calls)


def test_g4_capacity_falls_back_to_a100(tmp_path: Path) -> None:
    rec = RecordingWslRunner(gpu_line="NVIDIA A100-SXM4-80GB, 81920 MiB")
    rec.fail_g4_capacity = True
    runner = ColabRunner(worker_id=2, command_runner=rec, logs_dir=tmp_path / "logs")
    line, tier = runner.ensure_session("g4_factory_w2", gpu="G4", allow_a100_fallback=True)
    assert "A100" in line
    assert tier == "A100"
    new_calls = [c for c in rec.calls if "new" in c]
    assert len(new_calls) == 2
    assert "--high-mem" not in new_calls[1]


def test_g4_and_standard_a100_capacity_falls_back_to_high_mem(tmp_path: Path) -> None:
    class OnlyHighMemRunner(RecordingWslRunner):
        def __call__(self, args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
            cmd = list(args)
            subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
            if subcmd == "new" and "--high-mem" not in cmd:
                self.calls.append(cmd)
                return CommandResult(1, "", "503 Service Unavailable")
            return super().__call__(args, timeout_s=timeout_s, log_file=log_file)

    rec = OnlyHighMemRunner(gpu_line="NVIDIA A100-SXM4-80GB, 81920 MiB")
    runner = ColabRunner(worker_id=2, command_runner=rec, logs_dir=tmp_path / "logs")
    line, tier = runner.ensure_session("g4_factory_w2", gpu="G4", allow_a100_fallback=True)
    assert "A100" in line and tier == "A100"
    new_calls = [c for c in rec.calls if "new" in c]
    assert len(new_calls) == 3
    assert "--high-mem" in new_calls[2]


def test_g4_and_a100_capacity_falls_back_to_h100(tmp_path: Path) -> None:
    class OnlyH100Runner(RecordingWslRunner):
        def __call__(self, args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
            cmd = list(args)
            subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
            if subcmd == "new" and "--gpu" in cmd and cmd[cmd.index("--gpu") + 1] != "H100":
                self.calls.append(cmd)
                return CommandResult(1, "", "503 Service Unavailable")
            return super().__call__(args, timeout_s=timeout_s, log_file=log_file)

    rec = OnlyH100Runner(gpu_line="NVIDIA H100 80GB HBM3, 81559 MiB")
    runner = ColabRunner(worker_id=2, command_runner=rec, logs_dir=tmp_path / "logs")
    line, tier = runner.ensure_session("g4_factory_w2", gpu="G4", allow_a100_fallback=True)
    assert "H100" in line and tier == "H100"
    new_calls = [c for c in rec.calls if "new" in c]
    assert len(new_calls) == 2
    assert new_calls[0][new_calls[0].index("--gpu") + 1] == "G4"
    assert new_calls[1][new_calls[1].index("--gpu") + 1] == "H100"


def test_all_capacity_exhausted_triggers_daemon_backoff_sleep(tmp_path: Path) -> None:
    class All503Runner(RecordingWslRunner):
        def __call__(self, args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
            cmd = list(args)
            subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
            if subcmd == "new":
                self.calls.append(cmd)
                return CommandResult(1, "", "503 Service Unavailable")
            return super().__call__(args, timeout_s=timeout_s, log_file=log_file)

    rec = All503Runner()
    runner = ColabRunner(worker_id=1, command_runner=rec, logs_dir=tmp_path / "logs")
    with pytest.raises(ColabCapacityError, match="503"):
        runner.ensure_session("g4_factory_w1", gpu="G4", allow_a100_fallback=True)

    db = QueueDB(tmp_path / "factory.sqlite3")
    db.enqueue_job(name="cap_job", project="ClipMaker", script_path=str(tmp_path / "s.py"), gpu="G4")
    sleeps: list[float] = []
    daemon = G4Daemon(
        worker_id=1,
        capacity_backoff_s=120.0,
        db=db,
        runner=runner,
        logs_dir=tmp_path / "logs",
        sleeper=sleeps.append,
    )
    assert daemon.step() == "worked"
    assert sleeps == [120.0]
    j = db.get_job("cap_job")
    assert j is not None and j.status == "pending" and j.retries == 0


def test_capacity_backoff_escalates_and_caps_at_15m(tmp_path: Path) -> None:
    class All503Runner(RecordingWslRunner):
        def __call__(self, args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
            cmd = list(args)
            subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
            if subcmd == "new":
                self.calls.append(cmd)
                return CommandResult(1, "", "503 Service Unavailable")
            return super().__call__(args, timeout_s=timeout_s, log_file=log_file)

    runner = ColabRunner(worker_id=1, command_runner=All503Runner(), logs_dir=tmp_path / "logs")
    db = QueueDB(tmp_path / "factory.sqlite3")
    db.enqueue_job(name="cap_job_15m", project="ClipMaker", script_path=str(tmp_path / "s.py"), gpu="G4")
    sleeps: list[float] = []
    daemon = G4Daemon(
        worker_id=1,
        capacity_backoff_s=180.0,
        db=db,
        runner=runner,
        logs_dir=tmp_path / "logs",
        sleeper=sleeps.append,
    )
    for _ in range(5):
        assert daemon.step() == "worked"
    assert sleeps == [180.0, 360.0, 720.0, 900.0, 900.0]
    j = db.get_job("cap_job_15m")
    assert j is not None and j.status == "pending" and j.retries == 0


def test_g4_timeout_also_falls_back_to_a100(tmp_path: Path) -> None:
    class TimeoutG4Runner(RecordingWslRunner):
        def __call__(self, args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
            cmd = list(args)
            subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
            if subcmd == "new" and "--gpu" in cmd and cmd[cmd.index("--gpu") + 1] == "G4":
                self.calls.append(cmd)
                return CommandResult(1, "", "Command timed out after 180.0s")
            return super().__call__(args, timeout_s=timeout_s, log_file=log_file)

    rec = TimeoutG4Runner(gpu_line="NVIDIA A100-SXM4-80GB, 81920 MiB")
    runner = ColabRunner(worker_id=2, command_runner=rec, logs_dir=tmp_path / "logs")
    line, tier = runner.ensure_session("g4_factory_w2", gpu="G4", allow_a100_fallback=True)
    assert "A100" in line
    assert tier == "A100"


def test_drive_shim_blocks_mlbb_bbai_lab_and_never_calls_drivemount(tmp_path: Path) -> None:
    rec = RecordingWslRunner()
    runner = ColabRunner(worker_id=1, command_runner=rec, logs_dir=tmp_path / "logs")
    assert runner.exec_idle_timeout_s == 0.0
    with pytest.raises(ValueError, match="forbidden Drive"):
        runner.install_headless_drive_shim("s1", drive_root_rel="mlbb-bbai-lab")
    runner.install_headless_drive_shim("s1", drive_root_rel="ClipMaker_ML/m6_viral_scorer")
    assert all("drivemount" not in c for c in rec.calls)
    assert any("COLAB_GPU" in snippet for snippet in rec.exec_contents)


def test_exec_job_passes_zero_idle_timeout_by_default(tmp_path: Path) -> None:
    rec = RecordingWslRunner()
    runner = ColabRunner(worker_id=1, command_runner=rec, logs_dir=tmp_path / "logs")
    script = tmp_path / "job.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    runner.exec_job("s1", job_name="silent_long", script_path=script)
    exec_calls = [c for c in rec.calls if "exec" in c]
    assert len(exec_calls) == 1
    cmd = exec_calls[0]
    assert cmd[cmd.index("--timeout") + 1] == "0"


def test_daemon_executes_recovers_from_404_stops_idle_and_respects_cu_cap(tmp_path: Path) -> None:
    db = QueueDB(tmp_path / "factory.sqlite3")
    clock = FakeClock(start=100.0)
    rec = RecordingWslRunner()
    rec.exec_failures_remaining = 1

    script = tmp_path / "train.ipynb"
    script.write_text('{"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": []}', encoding="utf-8")
    bundle = tmp_path / "bundle.zip"
    bundle.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    out_dir = tmp_path / "outputs"

    rec.download_payload_files = {"/content/drive/MyDrive/QuantBot_ML/exports/*.zip": ["/content/drive/MyDrive/QuantBot_ML/exports/out.zip"]}

    db.enqueue_job(
        name="job1",
        project="QuantBot",
        script_path=str(script),
        priority=10,
        gpu="G4",
        upload_paths=[str(bundle)],
        download_map={"/content/drive/MyDrive/QuantBot_ML/exports/*.zip": str(out_dir)},
        env_vars={"COLAB_DRIVE_ROOT_REL": "QuantBot_ML"},
    )

    runner = ColabRunner(worker_id=1, command_runner=rec, logs_dir=tmp_path / "logs")
    daemon = G4Daemon(
        worker_id=1,
        cu_cap=50.0,
        idle_stop_min=5.0,
        db=db,
        runner=runner,
        logs_dir=tmp_path / "logs",
        clock=clock,
        sleeper=lambda _s: None,
    )

    # First attempt hits simulated 404 -> stops VM and re-queues pending (retries=1)
    assert daemon.step() == "worked"
    j = db.get_job("job1")
    assert j is not None and j.status == "pending" and j.retries == 1
    assert not daemon.vm_active

    # Second attempt succeeds cleanly and downloads output without modifying source script path
    clock.advance(1800.0)
    assert daemon.step() == "worked"
    j = db.get_job("job1")
    assert j is not None and j.status == "done"
    assert (out_dir / "out.zip").is_file()
    assert not (tmp_path / "train_output.ipynb").exists()

    # Empty queue: wait < 5m stays idle without stopping yet, then >= 5m auto-stops VM
    assert daemon.step() == "idle"
    assert daemon.vm_active
    clock.advance(301.0)
    assert daemon.step() == "idle"
    assert not daemon.vm_active

    # Exceeding CU cap stops daemon immediately
    db.record_session_cu(
        session_name="g4_factory_w1",
        worker_id=1,
        gpu_type="G4",
        started_at="2026-12-18T10:00:00Z",
        stopped_at="2026-12-18T16:00:00Z",
        estimated_cu=60.0,
    )
    assert daemon.step() == "capped"
    assert daemon.stop_requested


def test_daemon_run_forever_writes_startup_log_handles_none_stdout_and_cleans_pid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = QueueDB(tmp_path / "factory.sqlite3")
    rec = RecordingWslRunner()
    logs_dir = tmp_path / "logs"
    pid_file = tmp_path / "worker_1.pid"
    runner = ColabRunner(worker_id=1, command_runner=rec, logs_dir=logs_dir)
    daemon = G4Daemon(
        worker_id=1,
        cu_cap=50.0,
        db=db,
        runner=runner,
        logs_dir=logs_dir,
        pid_file=pid_file,
        sleeper=lambda _s: None,
    )
    monkeypatch.setattr("sys.stdout", None)
    rc = daemon.run_forever(once=True)
    assert rc == 0
    assert not pid_file.exists()
    log_txt = (logs_dir / "daemon_w1.log").read_text(encoding="utf-8")
    assert "Daemon worker 1 started" in log_txt


def test_data_feeder_dry_run_and_catalog_excludes_zindi_drivendata(tmp_path: Path) -> None:
    catalog_entries = load_catalog(DEFAULT_CATALOG_PATH)
    names_and_projects = " ".join(f"{e['name']} {e['project']} {e.get('notes','')}" for e in catalog_entries).lower()
    assert "zindi" not in names_and_projects
    assert "drivendata" not in names_and_projects
    assert "telcoretrieve" not in names_and_projects
    assert "wild features" not in names_and_projects

    repo = tmp_path / "ClipMaker"
    (repo / "ml" / "viral_scorer" / "colab").mkdir(parents=True)
    script = repo / "ml" / "viral_scorer" / "colab" / "06_train_m6_viral_scorer.ipynb"
    script.write_text("{}", encoding="utf-8")

    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(
        json.dumps(
            {
                "pipelines": [
                    {
                        "name": "clipmaker_test",
                        "project": "ClipMaker",
                        "priority": 10,
                        "gpu": "G4",
                        "cu_estimate": 100.0,
                        "repo_candidates": [str(repo)],
                        "python_exe": "python",
                        "script_rel": "ml/viral_scorer/colab/06_train_m6_viral_scorer.ipynb",
                        "bundle_glob": "dist/colab_bundles/clipmaker_m6_bundle_*.zip",
                        "required_prep_files": ["data/ml/m6_viral_scorer/public_train.jsonl"],
                        "prep_steps": [
                            {"only_if_missing": "data/ml/m6_viral_scorer/public_train.jsonl", "cmd": ["{python}", "make_bundle.py"]},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    db = QueueDB(tmp_path / "factory.sqlite3")
    prep_calls: list[list[str]] = []

    def fake_prep(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        prep_calls.append(cmd)
        (repo / "data" / "ml" / "m6_viral_scorer").mkdir(parents=True, exist_ok=True)
        (repo / "data" / "ml" / "m6_viral_scorer" / "public_train.jsonl").write_text("{}\n", encoding="utf-8")
        (repo / "dist" / "colab_bundles").mkdir(parents=True, exist_ok=True)
        (repo / "dist" / "colab_bundles" / "clipmaker_m6_bundle_r1.zip").write_bytes(b"PK")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    dry = inspect_or_feed(db=db, catalog_path=cat_path, dry_run=True, prep_runner=fake_prep)
    assert len(dry) == 1 and dry[0].state == "needs_prep"
    assert prep_calls == []

    fed = inspect_or_feed(db=db, catalog_path=cat_path, dry_run=False, prep_runner=fake_prep)
    assert len(fed) == 1 and fed[0].state == "enqueued"
    assert len(prep_calls) == 1
    assert db.get_job("clipmaker_test") is not None

    repeat = inspect_or_feed(db=db, catalog_path=cat_path, dry_run=False, prep_runner=fake_prep)
    assert repeat[0].state == "already_pending"


def test_status_timeout_proceeds_to_new_or_capacity_without_burning_retry(tmp_path: Path) -> None:
    class StatusTimeoutRunner(RecordingWslRunner):
        def __call__(self, args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
            cmd = list(args)
            subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
            if subcmd == "status":
                self.calls.append(cmd)
                raise ColabRunnerError("Command timed out after 45.0s: colab status -s g4_factory_w1")
            if subcmd == "new":
                self.calls.append(cmd)
                return CommandResult(1, "", "503 Service Unavailable")
            return super().__call__(args, timeout_s=timeout_s, log_file=log_file)

    runner = ColabRunner(worker_id=1, command_runner=StatusTimeoutRunner(), logs_dir=tmp_path / "logs")
    with pytest.raises(ColabCapacityError, match="503"):
        runner.ensure_session("g4_factory_w1", gpu="G4", allow_a100_fallback=True)

    db = QueueDB(tmp_path / "factory.sqlite3")
    db.enqueue_job(name="status_timeout_job", project="ClipMaker", script_path=str(tmp_path / "s.py"), gpu="G4")
    sleeps: list[float] = []
    daemon = G4Daemon(
        worker_id=1,
        capacity_backoff_s=180.0,
        db=db,
        runner=runner,
        logs_dir=tmp_path / "logs",
        sleeper=sleeps.append,
    )
    assert daemon.step() == "worked"
    assert sleeps == [180.0]
    j = db.get_job("status_timeout_job")
    assert j is not None and j.status == "pending" and j.retries == 0


def test_min_vram_80gb_guard_and_two_worker_lane_affinity(tmp_path: Path) -> None:
    assert parse_nvidia_smi_vram_gb("NVIDIA A100-SXM4-40GB, 40960 MiB") == pytest.approx(40.0)
    assert parse_nvidia_smi_vram_gb("NVIDIA A100-SXM4-80GB, 81920 MiB") == pytest.approx(80.0)
    assert parse_nvidia_smi_vram_gb("NVIDIA RTX PRO 6000 Blackwell, 97887 MiB") == pytest.approx(95.59, abs=0.05)
    assert parse_nvidia_smi_vram_gb("NO_GPU") is None

    # 80GB+ strict job uses speed-first fallback: G4 -> H100 -> A100 --high-mem (never plain 40GB A100).
    class VramGuardedRunner(RecordingWslRunner):
        def __init__(self) -> None:
            super().__init__()
            self.last_new_cmd: list[str] = []

        def __call__(self, args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
            cmd = list(args)
            subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
            if subcmd == "new":
                self.last_new_cmd = cmd
                gpu_arg = cmd[cmd.index("--gpu") + 1] if "--gpu" in cmd else ""
                if gpu_arg == "G4":
                    self.calls.append(cmd)
                    return CommandResult(1, "", "503 Service Unavailable")
                self.gpu_line = (
                    "NVIDIA H100 80GB HBM3, 81559 MiB"
                    if gpu_arg == "H100"
                    else "NVIDIA A100-SXM4-40GB, 40960 MiB"
                )
            return super().__call__(args, timeout_s=timeout_s, log_file=log_file)

    rec = VramGuardedRunner()
    runner = ColabRunner(worker_id=1, command_runner=rec, logs_dir=tmp_path / "logs")
    line, tier = runner.ensure_session("g4_factory_w1", gpu="G4", allow_a100_fallback=True, min_vram_gb=75.0)
    assert "H100" in line and tier == "H100"
    new_calls = [c for c in rec.calls if "new" in c]
    assert len(new_calls) == 2
    assert new_calls[0][new_calls[0].index("--gpu") + 1] == "G4"
    assert new_calls[1][new_calls[1].index("--gpu") + 1] == "H100"

    # If G4 and H100 return 503 and A100 --high-mem returns 40GB, reject/stop it and raise ColabCapacityError without burning retry.
    class Reject40And503H100Runner(VramGuardedRunner):
        def __call__(self, args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
            cmd = list(args)
            subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
            if subcmd == "new" and "--gpu" in cmd and cmd[cmd.index("--gpu") + 1] == "H100":
                self.calls.append(cmd)
                return CommandResult(1, "", "503 Service Unavailable")
            return super().__call__(args, timeout_s=timeout_s, log_file=log_file)

    rec_fail = Reject40And503H100Runner()
    runner_fail = ColabRunner(worker_id=1, command_runner=rec_fail, logs_dir=tmp_path / "logs")
    with pytest.raises(ColabCapacityError, match="below required min_vram_gb=75"):
        runner_fail.ensure_session("g4_factory_w1", gpu="G4", allow_a100_fallback=True, min_vram_gb=75.0)
    fail_new_calls = [c for c in rec_fail.calls if "new" in c]
    assert len(fail_new_calls) == 3
    assert fail_new_calls[1][fail_new_calls[1].index("--gpu") + 1] == "H100"
    assert fail_new_calls[2][fail_new_calls[2].index("--gpu") + 1] == "A100" and "--high-mem" in fail_new_calls[2]
    assert any("stop" in c for c in rec_fail.calls)
    db_fail = QueueDB(tmp_path / "cap_vram.sqlite3")
    db_fail.enqueue_job(
        name="clipmaker_80gb",
        project="ClipMaker",
        script_path=str(tmp_path / "s.py"),
        gpu="G4",
        env_vars={"COLAB_MIN_VRAM_GB": "75"},
    )
    sleeps: list[float] = []
    daemon_fail = G4Daemon(worker_id=1, capacity_backoff_s=180.0, db=db_fail, runner=runner_fail, logs_dir=tmp_path / "logs", sleeper=sleeps.append)
    assert daemon_fail.step() == "worked"
    assert sleeps == [180.0]
    jf = db_fail.get_job("clipmaker_80gb")
    assert jf is not None and jf.status == "pending" and jf.retries == 0

    # Worker 2 claims low-VRAM Wave 2 jobs before competing with Worker 1 on 75GB+ M6
    db_lane = QueueDB(tmp_path / "lanes.sqlite3")
    db_lane.enqueue_job(
        name="m6_heavy",
        project="ClipMaker",
        script_path="m6.ipynb",
        priority=10,
        gpu="G4",
        env_vars={"COLAB_MIN_VRAM_GB": "75"},
    )
    db_lane.enqueue_job(
        name="meta_light",
        project="MetaculusBot",
        script_path="meta.ipynb",
        priority=15,
        gpu="G4",
        env_vars={},
    )
    w2_first = db_lane.claim_next_job(worker_id=2, prefer_low_vram_first=True)
    w1_first = db_lane.claim_next_job(worker_id=1, prefer_low_vram_first=False)
    assert w2_first is not None and w2_first.name == "meta_light"
    assert w1_first is not None and w1_first.name == "m6_heavy"
    assert db_lane.claim_next_job(worker_id=2, prefer_low_vram_first=True) is None


def test_adopt_live_chrome_session_and_safe_low_vram_unregister(tmp_path: Path) -> None:
    # 1. Adopting a healthy Chrome G4 (96GB) skips `colab new` completely.
    class AdoptG4Runner(RecordingWslRunner):
        def __call__(self, args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
            cmd = list(args)
            if len(cmd) > 1 and "colab_adopt.py" in cmd[1]:
                self.calls.append(cmd)
                if "--unregister" in cmd:
                    return CommandResult(0, '{"unregistered": true}\n', "")
                return CommandResult(
                    0,
                    '{"adopted": true, "already_owned": false, "endpoint": "gpu-g4-live", "accelerator": "G4", "machine_shape": "STANDARD"}\n',
                    "",
                )
            return super().__call__(args, timeout_s=timeout_s, log_file=log_file)

    rec = AdoptG4Runner(gpu_line="NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB")
    runner = ColabRunner(worker_id=1, command_runner=rec, logs_dir=tmp_path / "logs")
    line, tier = runner.ensure_session("g4_factory_w1", gpu="G4", min_vram_gb=75.0)
    assert "RTX PRO 6000" in line and tier == "G4"
    assert not any("new" in c for c in rec.calls)

    # 2. If an adopted session only has 40GB (< 75GB), unregister locally WITHOUT calling `colab stop`, then fall through to `colab new`.
    class Adopt40ThenH100Runner(AdoptG4Runner):
        def __call__(self, args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
            cmd = list(args)
            subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
            if subcmd == "new":
                self.gpu_line = (
                    "NVIDIA H100 80GB HBM3, 81559 MiB"
                    if "--gpu" in cmd and cmd[cmd.index("--gpu") + 1] == "H100"
                    else "NVIDIA RTX PRO 6000 Blackwell, 97887 MiB"
                )
            return super().__call__(args, timeout_s=timeout_s, log_file=log_file)

    rec2 = Adopt40ThenH100Runner(gpu_line="NVIDIA A100-SXM4-40GB, 40960 MiB")
    runner2 = ColabRunner(worker_id=1, command_runner=rec2, logs_dir=tmp_path / "logs")
    line2, tier2 = runner2.ensure_session("g4_factory_w1", gpu="G4", min_vram_gb=75.0)
    assert tier2 == "G4"
    assert any("--unregister" in c for c in rec2.calls)
    assert not any("stop" in c for c in rec2.calls)
    assert any("new" in c for c in rec2.calls)


def test_daemon_keeps_live_vm_warm_on_script_error(tmp_path: Path) -> None:
    class ScriptErrorRunner(RecordingWslRunner):
        def __call__(self, args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
            cmd = list(args)
            subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
            if subcmd == "exec":
                res = super().__call__(args, timeout_s=timeout_s, log_file=log_file)
                if "nvidia-smi" in self.exec_contents[-1] or "google.colab.drive" in self.exec_contents[-1]:
                    return res
                return CommandResult(1, "", "AssertionError: Dataset SHA-256 check FAILED")
            return super().__call__(args, timeout_s=timeout_s, log_file=log_file)

    db = QueueDB(tmp_path / "warm.sqlite3")
    script = tmp_path / "train.ipynb"
    script.write_text('{"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": []}', encoding="utf-8")
    db.enqueue_job(name="warm_job", project="ClipMaker", script_path=str(script), gpu="G4")

    rec = ScriptErrorRunner()
    runner = ColabRunner(worker_id=1, command_runner=rec, logs_dir=tmp_path / "logs")
    daemon = G4Daemon(worker_id=1, db=db, runner=runner, logs_dir=tmp_path / "logs", sleeper=lambda _s: None)
    assert daemon.step() == "worked"
    assert daemon.vm_active is True
    assert not any("stop" in c for c in rec.calls)
    j = db.get_job("warm_job")
    assert j is not None and j.status == "pending" and j.retries == 1


def test_claim_compatible_job_respects_group_and_vram_budget(tmp_path: Path) -> None:
    db = QueueDB(tmp_path / "pack_claim.sqlite3")
    db.enqueue_job(
        name="seed_std",
        project="MetaculusBot",
        script_path="a.ipynb",
        priority=10,
        gpu="G4",
        env_vars={"COLAB_PACK_GROUP": "pack_std_ml", "COLAB_VRAM_EST_GB": "12"},
    )
    db.enqueue_job(
        name="other_group",
        project="QuantBot",
        script_path="b.ipynb",
        priority=12,
        gpu="G4",
        env_vars={"COLAB_PACK_GROUP": "pack_quantbot_t4", "COLAB_VRAM_EST_GB": "35"},
    )
    db.enqueue_job(
        name="std_fits",
        project="QuantBot",
        script_path="c.ipynb",
        priority=14,
        gpu="G4",
        env_vars={"COLAB_PACK_GROUP": "pack_std_ml", "COLAB_VRAM_EST_GB": "10"},
    )
    db.enqueue_job(
        name="std_too_big",
        project="QuantBot",
        script_path="d.ipynb",
        priority=16,
        gpu="G4",
        env_vars={"COLAB_PACK_GROUP": "pack_std_ml", "COLAB_VRAM_EST_GB": "60"},
    )

    seed = db.claim_next_job(1)
    assert seed is not None and seed.name == "seed_std"
    # Remaining budget = 50 GB -> skips other_group, claims std_fits, skips std_too_big
    next_fit = db.claim_compatible_job(1, pack_group="pack_std_ml", max_vram_gb=50.0, gpu_vram_gb=95.0)
    assert next_fit is not None and next_fit.name == "std_fits"
    assert db.claim_compatible_job(1, pack_group="pack_std_ml", max_vram_gb=40.0, gpu_vram_gb=95.0) is None
    assert db.claim_compatible_job(1, pack_group="exclusive:anything", max_vram_gb=40.0, gpu_vram_gb=95.0) is None


def test_daemon_packs_compatible_jobs_on_single_vm_with_single_cu_charge(tmp_path: Path) -> None:
    db = QueueDB(tmp_path / "pack_daemon.sqlite3")
    s1 = tmp_path / "meta.ipynb"
    s2 = tmp_path / "deeplob.ipynb"
    s3 = tmp_path / "fail_slot.ipynb"
    s4 = tmp_path / "shock.ipynb"
    nb_empty = '{"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": []}'
    for p in (s1, s2, s3, s4):
        p.write_text(nb_empty, encoding="utf-8")

    db.enqueue_job(
        name="meta_p1",
        project="MetaculusBot",
        script_path=str(s1),
        priority=10,
        gpu="G4",
        env_vars={"COLAB_PACK_GROUP": "pack_std_ml", "COLAB_VRAM_EST_GB": "12"},
    )
    db.enqueue_job(
        name="deeplob_p2",
        project="QuantBot",
        script_path=str(s2),
        priority=12,
        gpu="G4",
        env_vars={"COLAB_PACK_GROUP": "pack_std_ml", "COLAB_VRAM_EST_GB": "10"},
    )
    db.enqueue_job(
        name="fail_p3",
        project="QuantBot",
        script_path=str(s3),
        priority=14,
        gpu="G4",
        env_vars={"COLAB_PACK_GROUP": "pack_std_ml", "COLAB_VRAM_EST_GB": "8"},
    )
    db.enqueue_job(
        name="shock_incompatible",
        project="QuantBot",
        script_path=str(s4),
        priority=16,
        gpu="G4",
        env_vars={"COLAB_PACK_GROUP": "pack_quantbot_t4", "COLAB_VRAM_EST_GB": "35"},
    )

    class PackedTestRunner(RecordingWslRunner):
        def __call__(self, args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
            cmd = list(args)
            subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
            if subcmd == "exec" and log_file is not None and "job_fail_p3.log" in str(log_file):
                self.calls.append(cmd)
                return CommandResult(1, "", "RuntimeError: simulated slot failure")
            return super().__call__(args, timeout_s=timeout_s, log_file=log_file)

    clk = FakeClock(start=1000.0)
    sleeps: list[float] = []

    class AdvancingRunner(PackedTestRunner):
        def __call__(self, args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
            clk.advance(60.0)
            return super().__call__(args, timeout_s=timeout_s, log_file=log_file)

    rec = AdvancingRunner(gpu_line="NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB")
    runner = ColabRunner(worker_id=1, command_runner=rec, logs_dir=tmp_path / "logs")
    daemon = G4Daemon(
        worker_id=1,
        max_packed_jobs=3,
        vram_budget_gb=80.0,
        pack_stagger_s=10.0,
        db=db,
        runner=runner,
        logs_dir=tmp_path / "logs",
        clock=clk,
        sleeper=sleeps.append,
    )
    assert daemon.step() == "worked"
    assert sorted(sleeps) == [10.0, 20.0]

    # Compatible succeeding slots finished done; incompatible stayed pending; failing slot kept VM warm
    j1 = db.get_job("meta_p1")
    j2 = db.get_job("deeplob_p2")
    j3 = db.get_job("fail_p3")
    j4 = db.get_job("shock_incompatible")
    assert j1 is not None and j1.status == "done"
    assert j2 is not None and j2.status == "done"
    assert j3 is not None and j3.status == "pending" and j3.retries == 1
    assert j4 is not None and j4.status == "pending" and j4.retries == 0

    # Slot configs were unregistered cleanly WITHOUT calling `colab stop` and live VM remained active
    assert daemon.vm_active is True
    assert not any("stop" in c for c in rec.calls)
    clone_calls = [c for c in rec.calls if "--clone-from" in c]
    unreg_calls = [c for c in rec.calls if "--unregister" in c]
    assert len(clone_calls) == 2
    assert len(unreg_calls) == 2

    # Exactly ONE CU ledger entry for the shared VM batch
    rows = db.list_session_cu() if hasattr(db, "list_session_cu") else None
    with db._connect() as conn:
        ledger = conn.execute("SELECT * FROM cu_ledger").fetchall()
    assert len(ledger) == 1
    assert "meta_p1" in ledger[0]["job_name"] and "deeplob_p2" in ledger[0]["job_name"] and "fail_p3" in ledger[0]["job_name"]
    assert db.total_cu_used() == pytest.approx(float(ledger[0]["estimated_cu"]))

    daemon_log_text = (tmp_path / "logs" / "daemon_w1.log").read_text(encoding="utf-8")
    assert "finished body" in daemon_log_text
    assert "raised" in daemon_log_text


def test_watchdog_ok_stall_and_summary(tmp_path: Path) -> None:
    from datetime import datetime, timedelta
    from factory.watchdog import format_summary, run_check

    db = QueueDB(tmp_path / "wd.sqlite3")
    db.enqueue_job(name="clipmaker_m6_wave1", project="ClipMaker", script_path="m6.ipynb", gpu="G4")
    job = db.claim_next_job(1)
    assert job is not None

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True)
    log_path = logs_dir / "watchdog.log"
    state_path = tmp_path / "watchdog_state.json"
    pid_file = tmp_path / "worker_1.pid"
    pid_file.write_text("12345\n", encoding="utf-8")

    job_log = logs_dir / "job_clipmaker_m6_wave1.log"
    # Prepend an old traceback before [colab] Parsing notebook to prove only current run is inspected,
    # and include expected YouTube DL WARN in the current run.
    job_log.write_text(
        "Traceback (most recent call last): old error\n"
        "[colab] Parsing notebook 'm6.ipynb'...\n"
        "[colab] Executing cell 3/7...\n"
        "[Tier-2 DL WARN] clip=ytshort:abc rc=1: bot check\n",
        encoding="utf-8",
    )

    t0 = datetime(2026, 12, 19, 1, 0)
    tick = {"i": 0}
    syn_counts = [10, 45, 45, 45]

    def now_fn() -> datetime:
        return t0 + timedelta(minutes=5 * tick["i"])

    def remote_probe(_job_name: str) -> dict[str, Any]:
        return {
            "endpoint": "gpu-g4-live",
            "gpu_util_pct": 70.0,
            "vram_used_mib": 70000.0,
            "vram_total_mib": 97887.0,
            "power_w": 200.0,
            "syn_lines": syn_counts[tick["i"]],
            "ext_lines": syn_counts[tick["i"]] + 1,
        }

    def usage_probe() -> dict[str, Any]:
        return {"balance": 2250.0, "rate": 12.35, "active_assignments": 1}

    # Check 0 & 1: syn_lines increases 10 -> 45, expected DL WARN ignored -> OK
    for i in (0, 1):
        tick["i"] = i
        res = run_check(
            db=db,
            pid_file=pid_file,
            logs_dir=logs_dir,
            log_path=log_path,
            state_path=state_path,
            now_fn=now_fn,
            pid_alive_fn=lambda _p: True,
            usage_probe_fn=usage_probe,
            remote_probe_fn=remote_probe,
        )
        assert res["ok"] is True, res

    # Check 2: 1st flat count (stalls=1), still OK; Check 3: 2nd flat count -> BAD STALLED
    tick["i"] = 2
    r2 = run_check(
        db=db, pid_file=pid_file, logs_dir=logs_dir, log_path=log_path, state_path=state_path,
        now_fn=now_fn, pid_alive_fn=lambda _p: True, usage_probe_fn=usage_probe, remote_probe_fn=remote_probe,
    )
    assert r2["ok"] is True and r2["consecutive_stalls"] == 1
    tick["i"] = 3
    r3 = run_check(
        db=db, pid_file=pid_file, logs_dir=logs_dir, log_path=log_path, state_path=state_path,
        now_fn=now_fn, pid_alive_fn=lambda _p: True, usage_probe_fn=usage_probe, remote_probe_fn=remote_probe,
    )
    assert r3["ok"] is False and "STALLED" in r3["reasons"]

    # Append a fatal Omni warning -> triggers BAD LOG:[Tier-2 Omni WARN]
    with job_log.open("a", encoding="utf-8") as fh:
        fh.write("[Tier-2 Omni WARN] clip=tw1: OOM\n")
    syn_counts.append(46)
    tick["i"] = 4
    r4 = run_check(
        db=db, pid_file=pid_file, logs_dir=logs_dir, log_path=log_path, state_path=state_path,
        now_fn=now_fn, pid_alive_fn=lambda _p: True, usage_probe_fn=usage_probe, remote_probe_fn=remote_probe,
    )
    assert r4["ok"] is False and "LOG:[Tier-2 Omni WARN]" in r4["reasons"]

    summary = format_summary(log_path, since="01:00", now_fn=lambda: datetime(2026, 12, 19, 1, 22))
    assert "Checks: 5" in summary and "BAD=2" in summary
    assert len(summary.splitlines()) <= 15


def test_chunked_upload_splits_retries_and_verifies_sha256(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    import factory.colab_runner as cr

    monkeypatch.setattr(cr, "CHUNK_UPLOAD_THRESHOLD_BYTES", 100)
    monkeypatch.setattr(cr, "CHUNK_UPLOAD_SIZE_BYTES", 40)

    payload = b"0123456789abcdef" * 8  # 128 bytes -> 4 parts (40, 40, 40, 8)
    expected_sha = hashlib.sha256(payload).hexdigest()
    src = tmp_path / "big_bundle.zip"
    src.write_bytes(payload)

    uploaded_parts: list[tuple[str, bytes]] = []
    inline_scripts: list[str] = []
    failed_once = {"done": False}

    def fake_runner(args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
        cmd = list(args)
        subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
        if subcmd == "upload":
            local_wsl = cmd[-2]
            remote_dst = cmd[-1]
            if remote_dst.endswith(".part0001") and not failed_once["done"]:
                failed_once["done"] = True
                return CommandResult(1, "", "TimeoutError: transient chunk failure")
            local_win = cr.wsl_to_win_path(local_wsl)
            uploaded_parts.append((remote_dst, local_win.read_bytes()))
            return CommandResult(0, "[colab] Uploaded", "")
        if subcmd == "exec":
            script_win = cr.wsl_to_win_path(cmd[cmd.index("-f") + 1])
            inline_scripts.append(script_win.read_text(encoding="utf-8"))
            return CommandResult(0, "", "")
        return CommandResult(0, "", "")

    logs_dir = tmp_path / "logs"
    runner = ColabRunner(worker_id=1, command_runner=fake_runner, logs_dir=logs_dir)
    out = runner.upload_inputs("g4_factory_w1", [str(src)], remote_dir="/content/jobs/test_chunk")
    assert out == ["/content/jobs/test_chunk/big_bundle.zip"]
    assert failed_once["done"] is True
    assert len(uploaded_parts) == 4
    assert b"".join(data for _dst, data in uploaded_parts) == payload
    assert [dst.rsplit(".", 1)[-1] for dst, _data in uploaded_parts] == ["part0000", "part0001", "part0002", "part0003"]
    assert any(expected_sha in s and "unlink" in s for s in inline_scripts)
    assert list(logs_dir.glob("chunk_*")) == []


def test_release_kernel_vram_runs_cleanup_and_ignores_errors(tmp_path: Path) -> None:
    scripts: list[str] = []

    def ok_runner(args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
        cmd = list(args)
        if "-f" in cmd:
            scripts.append(wsl_to_win_path(cmd[cmd.index("-f") + 1]).read_text(encoding="utf-8"))
        return CommandResult(0, "", "")

    runner = ColabRunner(worker_id=1, command_runner=ok_runner, logs_dir=tmp_path / "logs")
    runner.release_kernel_vram("g4_factory_w1")
    assert len(scripts) == 1
    assert "gc.collect()" in scripts[0] and "torch.cuda.empty_cache()" in scripts[0]

    def boom_runner(args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
        return CommandResult(1, "", "RuntimeError: transient")

    runner_err = ColabRunner(worker_id=1, command_runner=boom_runner, logs_dir=tmp_path / "logs")
    runner_err.release_kernel_vram("g4_factory_w1")


def test_exec_notebook_stdout_numbers_do_not_trigger_false_auth_or_session_teardown(tmp_path: Path) -> None:
    noisy_stdout = "\n".join(
        [
            "[colab] Parsing notebook '/tmp/staged.ipynb'...",
            "S2 Tick Regimes: {'mid_tick': 118403, 'wide': 4012, 'calm': 40499}",
            "File not found: optional_cache.csv",
            "TypeError: expected np.ndarray (got Tensor)",
            "[colab] Saving notebook with outputs to '/tmp/out.ipynb'...",
        ]
    )

    def exec_fail_runner(args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
        cmd = list(args)
        subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
        if subcmd == "exec":
            return CommandResult(1, noisy_stdout, "")
        return CommandResult(0, "", "")

    runner = ColabRunner(worker_id=1, command_runner=exec_fail_runner, logs_dir=tmp_path / "logs")
    with pytest.raises(ColabRunnerError) as exc_info:
        runner._invoke(["exec", "-s", "g4_factory_w1", "-f", "/tmp/staged.ipynb"], timeout_s=60.0)
    assert not isinstance(exc_info.value, (ColabAuthError, ColabSessionLostError))

    # Even without the saving-notebook marker, arbitrary notebook stdout must not trip auth/session errors.
    def exec_fail_no_marker(args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
        return CommandResult(1, "{'mid_tick': 118403}\nFile not found: foo.csv\n", "")

    runner_nm = ColabRunner(worker_id=1, command_runner=exec_fail_no_marker, logs_dir=tmp_path / "logs")
    with pytest.raises(ColabRunnerError) as exc_nm:
        runner_nm._invoke(["exec", "-s", "g4_factory_w1", "-f", "/tmp/staged.ipynb"], timeout_s=60.0)
    assert not isinstance(exc_nm.value, (ColabAuthError, ColabSessionLostError))

    # Daemon must keep the warm VM alive and keep auth_blocked=False on notebook script errors.
    db = QueueDB(tmp_path / "q.sqlite3")
    db.init_db()
    job_id = db.enqueue_job(
        name="nb_err_118403",
        project="QuantBot",
        script_path=str(tmp_path / "job.ipynb"),
        gpu="G4",
    )
    (tmp_path / "job.ipynb").write_text('{"cells": []}', encoding="utf-8")
    rec = RecordingWslRunner()

    def wrapped_rec(args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
        cmd = list(args)
        subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
        if subcmd == "exec":
            f_idx = cmd.index("-f") + 1 if "-f" in cmd else -1
            content = wsl_to_win_path(cmd[f_idx]).read_text(encoding="utf-8") if f_idx >= 0 else ""
            if "nvidia-smi" not in content and "google.colab.drive" not in content and "mkdir(parents=True" not in content and "__DL_JSON__" not in content:
                return CommandResult(1, noisy_stdout, "")
        return rec(args, timeout_s=timeout_s, log_file=log_file)

    daemon = G4Daemon(
        db=db,
        runner=ColabRunner(worker_id=1, command_runner=wrapped_rec, logs_dir=tmp_path / "logs"),
        worker_id=1,
        cu_cap=100.0,
        idle_stop_min=5.0,
        clock=FakeClock(),
        sleeper=lambda _s: None,
        logs_dir=tmp_path / "logs",
    )
    assert daemon.step() == "worked"
    assert daemon.auth_blocked is False
    assert daemon.vm_active is True
    assert db.get_job("nb_err_118403").status == "pending"
    assert not any(c[3] == "stop" for c in rec.calls if len(c) > 3 and c[1] == "--config")


def test_real_auth_and_session_lost_errors_still_match() -> None:
    assert matches_auth_error("HTTP 403 Forbidden")
    assert matches_auth_error("status=403 access denied")
    assert matches_auth_error("invalid_grant: Token has been expired or revoked")
    assert not matches_auth_error("S2 Tick Regimes: {'mid_tick': 118403}")

    assert matches_session_lost("HTTP 401 Unauthorized")
    assert matches_session_lost("HTTP 404 Not Found")
    assert matches_session_lost("[colab] Session appears to be lost (404)")
    assert not matches_session_lost("File not found: foo.csv")
    assert not matches_session_lost("value=404123")

    assert matches_capacity_error("Backend returned HTTP 503 while allocating H100")
    assert not matches_capacity_error("count=15032")

    auth_samples = ("HTTP 403 Forbidden", "invalid_grant: bad refresh token")
    for sample in auth_samples:
        r = ColabRunner(
            worker_id=1,
            command_runner=lambda _a, _s=sample, timeout_s=None, log_file=None: CommandResult(1, "", _s),
        )
        with pytest.raises(ColabAuthError):
            r._invoke(["usage"], timeout_s=30.0)

    lost_samples = ("HTTP 401 Unauthorized", "HTTP 404 Not Found", "[colab] Session appears to be lost (404)")
    for sample in lost_samples:
        r = ColabRunner(
            worker_id=1,
            command_runner=lambda _a, _s=sample, timeout_s=None, log_file=None: CommandResult(1, "", _s),
        )
        with pytest.raises(ColabSessionLostError):
            r._invoke(["exec", "-s", "g4_factory_w1", "-f", "/tmp/a.ipynb"], timeout_s=30.0)


def test_data_feeder_skips_failed_and_cancelled_by_default(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    script = repo / "train.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    bundle = repo / "job_bundle_1.zip"
    bundle.write_bytes(b"zip")

    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(
        json.dumps(
            {
                "pipelines": [
                    {
                        "name": "fail_job",
                        "project": "Test",
                        "priority": 10,
                        "gpu": "G4",
                        "repo_candidates": [str(repo)],
                        "script_rel": "train.py",
                        "bundle_glob": "job_bundle_*.zip",
                        "enabled": True,
                    },
                    {
                        "name": "cancel_job",
                        "project": "Test",
                        "priority": 20,
                        "gpu": "G4",
                        "repo_candidates": [str(repo)],
                        "script_rel": "train.py",
                        "bundle_glob": "job_bundle_*.zip",
                        "enabled": True,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    db = QueueDB(tmp_path / "q.sqlite3")
    db.init_db()
    first = inspect_or_feed(db=db, catalog_path=cat_path, dry_run=False)
    assert [r.state for r in first] == ["enqueued", "enqueued"]

    j_fail = db.claim_next_job(worker_id=1)
    assert j_fail is not None and j_fail.name == "fail_job"
    db.mark_failed_or_retry(j_fail.id, error="boom", retryable=False)
    j_cancel = db.get_job("cancel_job")
    assert j_cancel is not None
    assert db.cancel_job("cancel_job") is True

    # Default refill_queue must NOT re-enqueue failed or cancelled jobs.
    refill = refill_queue(db=db, catalog_path=cat_path)
    states = {r.name: r.state for r in refill}
    assert states == {"fail_job": "already_failed", "cancel_job": "already_cancelled"}
    assert db.get_job("fail_job").status == "failed"
    assert db.get_job("cancel_job").status == "cancelled"

    # Explicit include_failed=True re-enqueues failed/cancelled jobs when requested.
    retried = inspect_or_feed(db=db, catalog_path=cat_path, dry_run=False, include_failed=True)
    assert {r.name: r.state for r in retried} == {"fail_job": "enqueued", "cancel_job": "enqueued"}
    assert db.get_job("fail_job").status == "pending"


def test_watchdog_cpu_activity_avoids_false_stall_and_still_catches_idle_hang(tmp_path: Path) -> None:
    from datetime import datetime, timedelta
    from factory.watchdog import run_check

    db = QueueDB(tmp_path / "wd_cpu.sqlite3")
    db.enqueue_job(name="primary_job", project="CrunchDAO", script_path="train.py", gpu="G4")
    db.enqueue_job(name="sibling_job", project="QuantBot", script_path="sib.py", gpu="G4")
    j1 = db.claim_next_job(1)
    j2 = db.claim_next_job(1)
    assert j1 is not None and j2 is not None

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True)
    log_path = logs_dir / "watchdog.log"
    state_path = tmp_path / "watchdog_state.json"
    pid_file = tmp_path / "worker_1.pid"
    pid_file.write_text("12345\n", encoding="utf-8")
    primary_log = logs_dir / "job_primary_job.log"
    sibling_log = logs_dir / "job_sibling_job.log"
    primary_log.write_text("[colab] Parsing notebook 'train.py'...\nfold 0\n", encoding="utf-8")
    sibling_log.write_text("init\n", encoding="utf-8")

    t0 = datetime(2026, 12, 19, 21, 0)
    tick = {"i": 0}
    cpu_val = {"pct": 85.0}

    def now_fn() -> datetime:
        return t0 + timedelta(minutes=5 * tick["i"])

    def usage_probe() -> dict[str, Any]:
        return {"balance": 2080.0, "rate": 13.10, "active_assignments": 1}

    def remote_probe(_job_name: str) -> dict[str, Any]:
        return {
            "endpoint": "gpu-a100-live",
            "gpu_util_pct": 0.0,
            "vram_used_mib": 12000.0,
            "vram_total_mib": 81920.0,
            "power_w": 62.0,
            "cpu_util_pct": cpu_val["pct"],
            "load1": 4.2,
        }

    def check() -> dict[str, Any]:
        res = run_check(
            db=db,
            pid_file=pid_file,
            logs_dir=logs_dir,
            log_path=log_path,
            state_path=state_path,
            now_fn=now_fn,
            pid_alive_fn=lambda _p: True,
            usage_probe_fn=usage_probe,
            remote_probe_fn=remote_probe,
        )
        tick["i"] += 1
        return res

    # Tick 0 baseline + ticks 1..6 (30 min silent CPU at 85%) stay OK with stalls=0 and report cpu=85%.
    for _ in range(7):
        res = check()
        assert res["ok"] is True and res["consecutive_stalls"] == 0, res
        assert "cpu=85%" in res["line"]

    # Exceeding the 30-min silent CPU cap starts counting stalls and flags BAD STALLED on tick 8.
    r7 = check()
    assert r7["ok"] is True and r7["consecutive_stalls"] == 1, r7
    r8 = check()
    assert r8["ok"] is False and "STALLED" in r8["reasons"] and r8["consecutive_stalls"] == 2, r8

    # Sibling running-job log byte growth resets stalls back to 0.
    sibling_log.write_text("init\nstep 1 finished\n", encoding="utf-8")
    r_sib = check()
    assert r_sib["ok"] is True and r_sib["consecutive_stalls"] == 0, r_sib

    # Low CPU (2%) with flat logs flags BAD STALLED on tick 2.
    cpu_val["pct"] = 2.0
    r_low1 = check()
    assert r_low1["ok"] is True and r_low1["consecutive_stalls"] == 1, r_low1
    r_low2 = check()
    assert r_low2["ok"] is False and "STALLED" in r_low2["reasons"] and r_low2["consecutive_stalls"] == 2, r_low2


def test_exec_inline_retries_transient_timeout_not_auth(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def flaky_timeout_runner(args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
        calls.append(list(args))
        if len(calls) == 1:
            raise ColabRunnerError("Command timed out after 150.0s: colab exec ...")
        return CommandResult(0, "ok\n", "")

    runner = ColabRunner(worker_id=1, command_runner=flaky_timeout_runner, logs_dir=tmp_path / "logs")
    res = runner._exec_inline("g4_factory_w1", "print('ok')\n", timeout_s=120.0, retries=1)
    assert res.returncode == 0 and len(calls) == 2

    auth_calls: list[list[str]] = []

    def auth_fail_runner(args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
        auth_calls.append(list(args))
        return CommandResult(1, "", "HTTP 403 Forbidden")

    auth_runner = ColabRunner(worker_id=1, command_runner=auth_fail_runner, logs_dir=tmp_path / "logs")
    with pytest.raises(ColabAuthError):
        auth_runner._exec_inline("g4_factory_w1", "print('ok')\n", timeout_s=120.0, retries=2)
    assert len(auth_calls) == 1


def test_ensure_session_tries_g4_upgrade_before_reusing_a100(tmp_path: Path) -> None:
    A100_LINE = "NVIDIA A100-SXM4-80GB, 81920 MiB"
    G4_LINE = "NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB"

    class UpgradeProbeRunner(RecordingWslRunner):
        def __init__(self, *, active_gpu: str, adopt_g4: bool, cli_new_g4: bool) -> None:
            super().__init__(gpu_line=active_gpu)
            self.status_alive = True
            self.adopt_g4 = adopt_g4
            self.cli_new_g4 = cli_new_g4
            self.session_gpus = {"g4_factory_w1": active_gpu}

        def __call__(self, args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
            cmd = list(args)
            if len(cmd) > 1 and "colab_adopt.py" in cmd[1]:
                self.calls.append(cmd)
                if "--unregister" in cmd:
                    sess = cmd[cmd.index("--session") + 1]
                    self.session_gpus.pop(sess, None)
                    return CommandResult(0, '{"unregistered": true}\n', "")
                if "--clone-from" in cmd:
                    src = cmd[cmd.index("--from-session") + 1]
                    dst = cmd[cmd.index("--session") + 1]
                    if src in self.session_gpus:
                        self.session_gpus[dst] = self.session_gpus[src]
                    return CommandResult(0, json.dumps({"cloned": True, "session": dst}) + "\n", "")
                if "--require-accelerator" in cmd and cmd[cmd.index("--require-accelerator") + 1] == "G4" and self.adopt_g4:
                    sess = cmd[cmd.index("--session") + 1]
                    self.session_gpus[sess] = G4_LINE
                    return CommandResult(0, json.dumps({"adopted": True, "accelerator": "G4"}) + "\n", "")
                return CommandResult(0, '{"adopted": false}\n', "")

            subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
            sess = cmd[cmd.index("-s") + 1] if "-s" in cmd else "g4_factory_w1"
            if subcmd == "new":
                self.calls.append(cmd)
                if self.cli_new_g4 and "--gpu" in cmd and cmd[cmd.index("--gpu") + 1] == "G4":
                    self.session_gpus[sess] = G4_LINE
                    return CommandResult(0, "Created G4", "")
                return CommandResult(1, "", "503 Service Unavailable")
            if subcmd == "stop":
                self.calls.append(cmd)
                self.session_gpus.pop(sess, None)
                return CommandResult(0, "Stopped", "")
            if subcmd == "exec":
                self.calls.append(cmd)
                f_idx = cmd.index("-f") + 1 if "-f" in cmd else -1
                content = wsl_to_win_path(cmd[f_idx]).read_text(encoding="utf-8") if f_idx >= 0 else ""
                if "nvidia-smi" in content:
                    return CommandResult(0, self.session_gpus.get(sess, "NO_GPU") + "\n", "")
            return super().__call__(args, timeout_s=timeout_s, log_file=log_file)

    # Case 1: G4 unavailable (adopt=False, new=503) -> stays on A100 without stopping g4_factory_w1.
    r1 = UpgradeProbeRunner(active_gpu=A100_LINE, adopt_g4=False, cli_new_g4=False)
    line1, tier1 = ColabRunner(worker_id=1, command_runner=r1, logs_dir=tmp_path / "l1").ensure_session("g4_factory_w1", gpu="G4")
    assert tier1 == "A100" and "A100" in line1
    assert any("--require-accelerator" in c for c in r1.calls)
    assert any("new" in c and "g4_factory_w1_g4_probe" in c for c in r1.calls)
    assert not any("stop" in c and "g4_factory_w1" in c for c in r1.calls)

    # Case 2: G4 available via CLI new -> stops old A100, promotes probe, returns G4.
    r2 = UpgradeProbeRunner(active_gpu=A100_LINE, adopt_g4=False, cli_new_g4=True)
    line2, tier2 = ColabRunner(worker_id=1, command_runner=r2, logs_dir=tmp_path / "l2").ensure_session("g4_factory_w1", gpu="G4")
    assert tier2 == "G4" and "RTX PRO 6000" in line2
    assert any("stop" in c and "g4_factory_w1" in c for c in r2.calls)
    assert any("--clone-from" in c and "--from-session" in c and "g4_factory_w1_g4_probe" in c for c in r2.calls)
    assert r2.session_gpus.get("g4_factory_w1") == G4_LINE

    # Case 3: G4 available via unclaimed adopt -> no `colab new`, stops old A100, promotes probe, returns G4.
    r3 = UpgradeProbeRunner(active_gpu=A100_LINE, adopt_g4=True, cli_new_g4=False)
    line3, tier3 = ColabRunner(worker_id=1, command_runner=r3, logs_dir=tmp_path / "l3").ensure_session("g4_factory_w1", gpu="G4")
    assert tier3 == "G4" and "RTX PRO 6000" in line3
    assert not any("new" in c for c in r3.calls)
    assert any("stop" in c and "g4_factory_w1" in c for c in r3.calls)
    assert any("--clone-from" in c for c in r3.calls)

    # Case 4: Already on G4 -> zero probe calls.
    r4 = UpgradeProbeRunner(active_gpu=G4_LINE, adopt_g4=True, cli_new_g4=True)
    line4, tier4 = ColabRunner(worker_id=1, command_runner=r4, logs_dir=tmp_path / "l4").ensure_session("g4_factory_w1", gpu="G4")
    assert tier4 == "G4" and "RTX PRO 6000" in line4
    assert not any("--require-accelerator" in c for c in r4.calls)
    assert not any("g4_factory_w1_g4_probe" in " ".join(c) for c in r4.calls)


def test_ensure_session_h100_priority_and_vram_guard(tmp_path: Path) -> None:
    G4_LINE = "NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB"
    H100_LINE = "NVIDIA H100 80GB HBM3, 81559 MiB"
    A100_LINE = "NVIDIA A100-SXM4-40GB, 40960 MiB"

    class H100ProbeRunner(RecordingWslRunner):
        def __init__(self, *, status_alive: bool, active_gpu: str, h100_ok: bool, g4_ok: bool = False, a100_hm_ok: bool = False) -> None:
            super().__init__(gpu_line=active_gpu)
            self.status_alive = status_alive
            self.h100_ok = h100_ok
            self.g4_ok = g4_ok
            self.a100_hm_ok = a100_hm_ok
            self.session_gpus = {"g4_factory_w1": active_gpu} if status_alive else {}
            self.new_attempts: list[tuple[str, bool]] = []

        def __call__(self, args: Sequence[str], *, timeout_s: float | None = None, log_file: Path | None = None) -> CommandResult:
            cmd = list(args)
            if len(cmd) > 1 and "colab_adopt.py" in cmd[1]:
                self.calls.append(cmd)
                if "--unregister" in cmd:
                    sess = cmd[cmd.index("--session") + 1]
                    self.session_gpus.pop(sess, None)
                    return CommandResult(0, '{"unregistered": true}\n', "")
                if "--clone-from" in cmd:
                    src = cmd[cmd.index("--from-session") + 1]
                    dst = cmd[cmd.index("--session") + 1]
                    if src in self.session_gpus:
                        self.session_gpus[dst] = self.session_gpus[src]
                    return CommandResult(0, json.dumps({"cloned": True, "session": dst}) + "\n", "")
                return CommandResult(0, '{"adopted": false}\n', "")

            subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
            sess = cmd[cmd.index("-s") + 1] if "-s" in cmd else "g4_factory_w1"
            if subcmd == "status":
                self.calls.append(cmd)
                return CommandResult(0 if sess in self.session_gpus else 1, "active" if sess in self.session_gpus else "Session not found", "")
            if subcmd == "new":
                self.calls.append(cmd)
                gpu_req = cmd[cmd.index("--gpu") + 1] if "--gpu" in cmd else "CPU"
                high_mem = "--high-mem" in cmd
                self.new_attempts.append((gpu_req, high_mem))
                if gpu_req == "H100" and self.h100_ok:
                    self.session_gpus[sess] = H100_LINE
                    return CommandResult(0, "Created H100", "")
                if gpu_req == "G4" and self.g4_ok:
                    self.session_gpus[sess] = G4_LINE
                    return CommandResult(0, "Created G4", "")
                if gpu_req == "A100" and high_mem and self.a100_hm_ok:
                    self.session_gpus[sess] = "NVIDIA A100-SXM4-80GB, 81920 MiB"
                    return CommandResult(0, "Created A100 HM", "")
                if gpu_req == "A100" and not high_mem:
                    self.session_gpus[sess] = A100_LINE
                    return CommandResult(0, "Created A100", "")
                return CommandResult(1, "", "503 Service Unavailable")
            if subcmd == "stop":
                self.calls.append(cmd)
                self.session_gpus.pop(sess, None)
                return CommandResult(0, "Stopped", "")
            if subcmd == "exec":
                self.calls.append(cmd)
                f_idx = cmd.index("-f") + 1 if "-f" in cmd else -1
                content = wsl_to_win_path(cmd[f_idx]).read_text(encoding="utf-8") if f_idx >= 0 else ""
                if "nvidia-smi" in content:
                    return CommandResult(0, self.session_gpus.get(sess, "NO_GPU") + "\n", "")
            return super().__call__(args, timeout_s=timeout_s, log_file=log_file)

    # 1a. Active G4 + prefer_h100 + <75GB, H100 available -> upgrades to H100, stops old G4.
    r1 = H100ProbeRunner(status_alive=True, active_gpu=G4_LINE, h100_ok=True)
    line1, tier1 = ColabRunner(worker_id=1, command_runner=r1, logs_dir=tmp_path / "h1").ensure_session(
        "g4_factory_w1", gpu="G4", min_vram_gb=0.0, prefer_h100=True
    )
    assert tier1 == "H100" and "H100" in line1
    assert any("new" in c and "g4_factory_w1_h100_probe" in c and "H100" in c for c in r1.calls)
    assert any("stop" in c and "g4_factory_w1" in c for c in r1.calls)
    assert r1.session_gpus.get("g4_factory_w1") == H100_LINE

    # 1b. Active G4 + prefer_h100 + <75GB, H100 returns 503 -> keeps G4 untouched.
    r2 = H100ProbeRunner(status_alive=True, active_gpu=G4_LINE, h100_ok=False)
    line2, tier2 = ColabRunner(worker_id=1, command_runner=r2, logs_dir=tmp_path / "h2").ensure_session(
        "g4_factory_w1", gpu="G4", min_vram_gb=0.0, prefer_h100=True
    )
    assert tier2 == "G4" and "RTX PRO 6000" in line2
    assert any("new" in c and "g4_factory_w1_h100_probe" in c for c in r2.calls)
    assert not any("stop" in c and "g4_factory_w1" in c for c in r2.calls)

    # 2. Fresh session + prefer_h100 + <75GB -> tries H100 -> G4 -> A100 HM -> A100.
    r3 = H100ProbeRunner(status_alive=False, active_gpu=A100_LINE, h100_ok=False, g4_ok=False, a100_hm_ok=False)
    line3, tier3 = ColabRunner(worker_id=1, command_runner=r3, logs_dir=tmp_path / "h3").ensure_session(
        "g4_factory_w1", gpu="G4", min_vram_gb=0.0, prefer_h100=True
    )
    assert tier3 == "A100" and "40GB" in line3
    assert r3.new_attempts == [("H100", False), ("G4", False), ("A100", True), ("A100", False)]
    assert any("--prefer-accelerator" in c and "H100" in c for c in r3.calls)

    # 3. Active G4 + prefer_h100 + >=75GB -> stays G4-first with zero H100 probe.
    r4 = H100ProbeRunner(status_alive=True, active_gpu=G4_LINE, h100_ok=True)
    line4, tier4 = ColabRunner(worker_id=1, command_runner=r4, logs_dir=tmp_path / "h4").ensure_session(
        "g4_factory_w1", gpu="G4", min_vram_gb=75.0, prefer_h100=True
    )
    assert tier4 == "G4" and "RTX PRO 6000" in line4
    assert not any("h100_probe" in " ".join(c) for c in r4.calls)
    assert not any("new" in c for c in r4.calls)


def test_concurrent_cpu_runner_isolation_and_guaranteed_teardown(tmp_path: Path) -> None:
    from factory.cpu_runner import CPU_WORKER_CONFIG_WSL, DEFAULT_CPU_SESSION, run_concurrent_cpu_job

    script = tmp_path / "cpu_job.py"
    script.write_text("print('cpu ok')\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    class FakeCpuRunner:
        def __init__(self, *, spec_line: str = "cpus=8 ram_gib=51.00", exec_rc: int = 0) -> None:
            self.spec_line = spec_line
            self.exec_rc = exec_rc
            self.calls: list[list[str]] = []

        def __call__(
            self,
            args: Sequence[str],
            *,
            timeout_s: float | None = None,
            log_file: Path | None = None,
        ) -> CommandResult:
            cmd = list(args)
            self.calls.append(cmd)
            subcmd = cmd[3] if len(cmd) > 3 and cmd[1] == "--config" else cmd[1]
            if subcmd == "new":
                return CommandResult(0, "Session READY.", "")
            if subcmd == "exec":
                f_idx = cmd.index("-f") + 1
                content = wsl_to_win_path(cmd[f_idx]).read_text(encoding="utf-8")
                if "MemTotal:" in content:
                    return CommandResult(0, self.spec_line + "\n", "")
                if "__DL_JSON__" in content:
                    return CommandResult(0, '__DL_JSON__{"/content/out/r.json": ["/content/out/r.json"]}\n', "")
                if "cpu_job.py" in cmd[f_idx]:
                    if self.exec_rc != 0:
                        return CommandResult(self.exec_rc, "", "RuntimeError: simulated cpu failure")
                    return CommandResult(0, "cpu ok\n", "")
                return CommandResult(0, "ok\n", "")
            if subcmd == "download":
                return CommandResult(0, "downloaded", "")
            if subcmd == "stop":
                return CommandResult(0, "stopped", "")
            return CommandResult(0, "", "")

    # 1. Happy path: isolated config, high-mem CPU new (no --gpu), download, stop only CPU session.
    r_ok = FakeCpuRunner()
    res = run_concurrent_cpu_job(
        name="dc2_cpu_test",
        script_path=script,
        download_map={"/content/out/r.json": str(out_dir)},
        logs_dir=tmp_path / "logs1",
        command_runner=r_ok,
    )
    assert res["ok"] is True and res["cpus"] == 8 and res["ram_gib"] == pytest.approx(51.0)
    assert res["downloaded"] == [str(out_dir / "r.json")]
    assert all(c[1] == "--config" and c[2] == CPU_WORKER_CONFIG_WSL for c in r_ok.calls)
    assert all("worker_1.json" not in " ".join(c) for c in r_ok.calls)
    new_cmd = next(c for c in r_ok.calls if c[3] == "new")
    assert "--high-mem" in new_cmd and "--gpu" not in new_cmd
    stop_cmds = [c for c in r_ok.calls if c[3] == "stop"]
    assert len(stop_cmds) == 1 and stop_cmds[0][-2:] == ["-s", DEFAULT_CPU_SESSION]
    assert "--all" not in stop_cmds[0]

    # 2. Exec error path: raises AND finally still stops only CPU session.
    r_err = FakeCpuRunner(exec_rc=1)
    with pytest.raises(ColabRunnerError):
        run_concurrent_cpu_job(
            name="dc2_cpu_fail",
            script_path=script,
            logs_dir=tmp_path / "logs2",
            command_runner=r_err,
        )
    stop_err = [c for c in r_err.calls if c[3] == "stop"]
    assert len(stop_err) == 1 and stop_err[0][-2:] == ["-s", DEFAULT_CPU_SESSION]

    # 3. Low-RAM path: raises AND finally still stops only CPU session.
    r_low = FakeCpuRunner(spec_line="cpus=2 ram_gib=12.60")
    with pytest.raises(ColabRunnerError, match="below required"):
        run_concurrent_cpu_job(
            name="dc2_cpu_low",
            script_path=script,
            min_ram_gb=32.0,
            logs_dir=tmp_path / "logs3",
            command_runner=r_low,
        )
    stop_low = [c for c in r_low.calls if c[3] == "stop"]
    assert len(stop_low) == 1 and stop_low[0][-2:] == ["-s", DEFAULT_CPU_SESSION]

    # 4. Config safety guard: refuses worker_1.json immediately with zero commands run.
    r_guard = FakeCpuRunner()
    with pytest.raises(ValueError, match="Refusing non-isolated"):
        run_concurrent_cpu_job(
            name="dc2_bad_cfg",
            script_path=script,
            config_path_wsl="/home/horali/.config/colab-cli/worker_1.json",
            logs_dir=tmp_path / "logs4",
            command_runner=r_guard,
        )
    assert r_guard.calls == []




