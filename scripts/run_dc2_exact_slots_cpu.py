"""Isolated High-RAM CPU Colab driver for DataCrunch #2 exact 4-slot 637m validation.

Safety guarantees:
- Strictly CPU_HIGHRAM on ``main`` (``horalixscripts11``) with isolated config
  ``cpu_worker_exact.json`` (never touches ``worker_1.json`` or ``cpu_worker_3a.json``).
- Verifies local and remote SHA-256 of ``exact_slots_code_v1.zip`` (4a209907...).
- Runs ``scripts/validate_exact_slots.py`` sequentially (one slot at a time, <= 4 threads)
  and downloads + verifies each slot's artifacts immediately after that slot finishes.
- Stops ONLY its own ``--session`` in ``finally``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(r"C:\Users\child\PROJECTS\ColabGPU")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from factory import DEFAULT_LOGS_DIR
from factory.colab_runner import ColabRunner, ColabRunnerError, make_wsl_runner, win_to_wsl_path
from run_dc2_concurrent_worker import (
    MAX_CONSECUTIVE_POLL_ERRORS,
    POLL_INTERVAL_S,
    _account_state,
    _assert_account_config,
    _build_poll_code,
    _download_file_with_retries,
    _make_logger,
    _parse_launched_pid,
    _parse_marker_json,
    _provision_session,
    _resumable_serialized_upload,
)

DEFAULT_BASE_BUNDLE = Path(
    r"C:\Users\child\.t3\worktrees\CrunchDAO\explore-top1-datacrunch-2aaf51d81067cff3\dist\datacrunch2_top1_gpu3.zip"
)
DEFAULT_OVERLAY_ZIP = Path(
    r"C:\Users\child\.t3\worktrees\CrunchDAO\explore-top1-datacrunch-2aaf51d81067cff3\dist\exact_slots\exact_slots_code_v1.zip"
)
DEFAULT_OVERLAY_SHA256 = "4a2099072c14741a0417ef007a3a4fb1fd55f1754de0698bc98a74349f2c9c86"
DEFAULT_OUT_DIR = Path(r"C:\Users\child\PROJECTS\ColabGPU\outputs\dc2_exact_4a209907")
DEFAULT_SLOTS = (
    "slot0_hermite_multi3",
    "slot4_lgbm_hurdle_exp",
    "slot3_catboost_hurdle",
    "slot2_neural_tabm_v5",
)
ALLOWED_CPU_TIERS = frozenset({"CPU_HIGHRAM"})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _build_setup_code(
    *,
    remote_base_zip: str,
    remote_overlay_zip: str,
    expected_overlay_sha: str,
    remote_work_dir: str,
) -> str:
    return f"""
import gc, hashlib, importlib.util, json, pathlib, shutil, subprocess, sys, zipfile

base_zip = pathlib.Path({remote_base_zip!r})
overlay_zip = pathlib.Path({remote_overlay_zip!r})
work_dir = pathlib.Path({remote_work_dir!r})

if not (work_dir / ".exact_setup_ok").is_file():
    if not base_zip.is_file():
        raise FileNotFoundError(f"Missing base bundle: {{base_zip}}")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(base_zip, "r") as zf:
        names = zf.namelist()
        if "bundle_manifest.json" not in names:
            raise ValueError("Missing bundle_manifest.json in base bundle.")
        manifest = json.loads(zf.read("bundle_manifest.json"))
        for rel_name, digest in manifest.items():
            target = (work_dir / rel_name).resolve()
            if not target.is_relative_to(work_dir.resolve()):
                raise ValueError(f"Unsafe path in base bundle: {{rel_name}}")
            with zf.open(rel_name) as src:
                actual = hashlib.file_digest(src, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"Base SHA-256 mismatch for {{rel_name}}")
        zf.extractall(work_dir)
    print(f"[bundle] Verified and extracted {{len(manifest)}} base files.", flush=True)

    with overlay_zip.open("rb") as fh:
        actual_sha = hashlib.file_digest(fh, "sha256").hexdigest()
    if actual_sha != {expected_overlay_sha!r}:
        raise ValueError(f"Overlay SHA mismatch: {{actual_sha}} != {expected_overlay_sha!r}")

    with zipfile.ZipFile(overlay_zip, "r") as zf:
        work_resolved = work_dir.resolve()
        for nm in zf.namelist():
            if nm.endswith("/"):
                continue
            target = (work_dir / nm).resolve()
            if not target.is_relative_to(work_resolved):
                raise ValueError(f"Unsafe path in overlay: {{nm}}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(nm) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    print(f"[overlay] Verified SHA-256={{actual_sha}} and extracted overlay.", flush=True)

    to_install = []
    for mod_name, pip_name in [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scipy", "scipy"),
        ("psutil", "psutil"),
        ("lightgbm", "lightgbm"),
        ("catboost", "catboost"),
        ("tabm", "tabm==0.0.3"),
    ]:
        if importlib.util.find_spec(mod_name) is None:
            to_install.append(pip_name)
    if to_install:
        print(f"[pip] Installing missing packages: {{to_install}}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *to_install], check=True)
    else:
        print("[pip] All required packages present.", flush=True)

    (work_dir / ".exact_setup_ok").write_text("ok", encoding="utf-8")
else:
    print("[setup] Already extracted and deps installed.", flush=True)
gc.collect()
print("SETUP_OK", flush=True)
"""


def _build_launch_slot_code(
    *,
    remote_work_dir: str,
    remote_out_dir: str,
    slot: str,
    threads: int,
) -> str:
    slot_dir = f"{remote_out_dir}/slots/{slot}"
    return f"""
import os, pathlib, subprocess

work_dir = pathlib.Path({remote_work_dir!r})
out_dir = pathlib.Path({remote_out_dir!r})
slot_dir = pathlib.Path({slot_dir!r})
slot_dir.mkdir(parents=True, exist_ok=True)

for stale in ("train.rc", "train.pid", "train.log", "run.sh"):
    p = slot_dir / stale
    if p.exists():
        p.unlink()

run_sh = slot_dir / "run.sh"
run_sh.write_text(
    \"\"\"#!/usr/bin/env bash
set -eo pipefail
export CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS={threads}
export OMP_NUM_THREADS={threads}
export MKL_NUM_THREADS={threads}
export BLIS_NUM_THREADS={threads}
export PYTHONUNBUFFERED=1
cd {remote_work_dir}
set +e
python3 scripts/validate_exact_slots.py \\
  --data-dir {remote_work_dir}/data \\
  --spec-json {remote_work_dir}/configs/round50_4slot_spec.json \\
  --slot {slot} \\
  --out-dir {remote_out_dir}
rc=$?
echo "$rc" > {slot_dir}/train.rc
exit "$rc"
\"\"\",
    encoding="utf-8",
)
os.chmod(run_sh, 0o755)

log_fh = open(slot_dir / "train.log", "wb")
proc = subprocess.Popen(
    ["nohup", "bash", str(run_sh)],
    stdin=subprocess.DEVNULL,
    stdout=log_fh,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
)
(slot_dir / "train.pid").write_text(str(proc.pid), encoding="utf-8")
print(f"LAUNCHED pid={{proc.pid}}", flush=True)
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="dc2_exact_slots_cpu")
    parser.add_argument("--account", choices=("main",), default="main")
    parser.add_argument("--config-name", default="cpu_worker_exact.json")
    parser.add_argument("--session", default="cpu_highram_exact_slots")
    parser.add_argument("--slots", default=",".join(DEFAULT_SLOTS))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-hours", type=float, default=6.0)
    args = parser.parse_args()

    slots = [s.strip() for s in args.slots.split(",") if s.strip()]
    base_bundle_path = DEFAULT_BASE_BUNDLE
    overlay_zip_path = DEFAULT_OVERLAY_ZIP
    if not base_bundle_path.is_file():
        raise FileNotFoundError(f"Base bundle not found: {base_bundle_path}")
    if not overlay_zip_path.is_file():
        raise FileNotFoundError(f"Overlay zip not found: {overlay_zip_path}")

    actual_sha = _sha256_file(overlay_zip_path)
    if actual_sha != DEFAULT_OVERLAY_SHA256:
        raise ValueError(f"Overlay SHA mismatch: {actual_sha} != {DEFAULT_OVERLAY_SHA256}")

    env_script, config_wsl = _assert_account_config(args.account, args.config_name)
    out_dir_local = DEFAULT_OUT_DIR
    out_dir_local.mkdir(parents=True, exist_ok=True)
    job_log = DEFAULT_LOGS_DIR / f"job_{args.name}.log"
    job_log.parent.mkdir(parents=True, exist_ok=True)
    job_log.write_text("", encoding="utf-8")
    _log, _append_raw = _make_logger(job_log)

    remote_bundle_dir = f"/content/jobs/{args.name}"
    remote_work_dir = f"/content/{args.name}_work"
    remote_out_dir = "/content/dc2_exact_4a209907"
    remote_base_zip = f"{remote_bundle_dir}/{base_bundle_path.name}"
    remote_overlay_zip = f"{remote_bundle_dir}/{overlay_zip_path.name}"

    runner = ColabRunner(
        worker_id=93,
        command_runner=make_wsl_runner(env_script),
        logs_dir=DEFAULT_LOGS_DIR,
        config_path_override=config_wsl,
    )

    provisioned = False
    t0 = time.monotonic()
    completed_slots: dict[str, Any] = {}

    try:
        _log(
            f"[start] name={args.name} account={args.account} session={args.session} "
            f"config={config_wsl} slots={slots} threads={args.threads}"
        )
        probe_code = (
            "import os, pathlib\n"
            "kb = int(next(l for l in pathlib.Path('/proc/meminfo').read_text().splitlines() "
            "if l.startswith('MemTotal:')).split()[1])\n"
            "print(f'cpus={os.cpu_count()} ram_gib={kb / (1024 * 1024):.2f}')\n"
        )
        probe_res = None
        try:
            probe_res = runner._exec_inline(args.session, probe_code, timeout_s=30.0, retries=0)
            if "ram_gib=" in (probe_res.stdout or ""):
                _log(f"[cpu reuse] Reusing live session {args.session}.")
                provisioned = True
            else:
                probe_res = None
        except Exception:
            probe_res = None

        if probe_res is None:
            runner._invoke(
                ["new", "-s", args.session, "--high-mem"],
                use_worker_config=True,
                timeout_s=180.0,
                check=True,
            )
            provisioned = True
            probe_res = runner._exec_inline(
                args.session,
                probe_code,
                timeout_s=60.0,
                retries=1,
            )
        hw_desc = (probe_res.stdout or "").strip()
        _log(f"[cpu ready] {hw_desc}")
        m_ram = re.search(r"ram_gib=([0-9.]+)", hw_desc)
        if not m_ram or float(m_ram.group(1)) < 32.0:
            raise ColabRunnerError(f"SAFETY ABORT: expected High-RAM CPU (>=32 GiB), got {hw_desc!r}")

        eff_threads = int(args.threads)
        m_cpu = re.search(r"cpus=(\d+)", hw_desc)
        if m_cpu:
            eff_threads = max(1, min(eff_threads, int(m_cpu.group(1))))

        runner.install_headless_drive_shim(args.session, drive_root_rel=None)
        _resumable_serialized_upload(runner, args.session, base_bundle_path, remote_bundle_dir, _log, args.name)

        _log(f"[overlay] Uploading {overlay_zip_path.name} ({overlay_zip_path.stat().st_size:,} bytes)...")
        overlay_wsl = win_to_wsl_path(str(overlay_zip_path))
        ov_ok = False
        ov_err: Exception | None = None
        for ov_att in range(1, 7):
            try:
                runner._invoke(
                    ["upload", "-s", args.session, overlay_wsl, remote_overlay_zip],
                    use_worker_config=True,
                    timeout_s=90.0,
                    check=True,
                )
                ov_ok = True
                break
            except Exception as exc:
                ov_err = exc
                _log(f"[overlay retry {ov_att}/6] {str(exc)[:180]}")
                time.sleep(min(15.0, 3.0 * ov_att))
        if not ov_ok:
            raise ColabRunnerError(f"Overlay upload failed after 6 attempts: {ov_err}")

        setup_res = runner._exec_inline(
            args.session,
            _build_setup_code(
                remote_base_zip=remote_base_zip,
                remote_overlay_zip=remote_overlay_zip,
                expected_overlay_sha=actual_sha,
                remote_work_dir=remote_work_dir,
            ),
            timeout_s=420.0,
            retries=2,
        )
        _append_raw(setup_res.stdout)
        if "SETUP_OK" not in (setup_res.stdout or ""):
            raise ColabRunnerError("Setup did not emit SETUP_OK")

        deadline = time.monotonic() + (float(args.max_hours) * 3600.0)
        for slot in slots:
            _log(f"[slot] === Launching exact validation for {slot} ===")
            launch_res = runner._exec_inline(
                args.session,
                _build_launch_slot_code(
                    remote_work_dir=remote_work_dir,
                    remote_out_dir=remote_out_dir,
                    slot=slot,
                    threads=eff_threads,
                ),
                timeout_s=90.0,
                retries=2,
            )
            _append_raw(launch_res.stdout)
            pid = _parse_launched_pid(launch_res.stdout)
            slot_remote_dir = f"{remote_out_dir}/slots/{slot}"
            _log(f"[slot] {slot} detached pid={pid}")

            offset = 0
            consecutive_errors = 0
            poll_count = 0
            final_rc: int | None = None

            while True:
                if time.monotonic() > deadline:
                    raise ColabRunnerError(f"Exceeded max_hours={args.max_hours} on slot {slot}")
                try:
                    poll_res = runner._exec_inline(
                        args.session,
                        _build_poll_code(slot_remote_dir, pid, offset, False),
                        timeout_s=45.0,
                        retries=0,
                    )
                    info = _parse_marker_json(poll_res.stdout, "POLL_JSON:")
                    consecutive_errors = 0
                    poll_count += 1
                except Exception as exc:
                    consecutive_errors += 1
                    _log(f"[poll warn {consecutive_errors}/{MAX_CONSECUTIVE_POLL_ERRORS}] {slot}: {str(exc)[:180]}")
                    if consecutive_errors >= MAX_CONSECUTIVE_POLL_ERRORS:
                        raise ColabRunnerError(f"Poll failed for {slot}: {exc}") from exc
                    time.sleep(POLL_INTERVAL_S)
                    continue

                offset = int(info["offset"])
                total_size = int(info["total_size"])
                if info.get("chunk"):
                    _append_raw(info["chunk"])

                rc = info.get("rc")
                alive = bool(info.get("alive"))
                if poll_count == 1 or poll_count % 4 == 0 or rc is not None or not alive:
                    elapsed_m = (time.monotonic() - t0) / 60.0
                    _log(
                        f"[status] slot={slot} pid={pid} alive={alive} rc={rc} "
                        f"log={offset}/{total_size}B load1={info.get('load1')} "
                        f"mem_avail={info.get('mem_avail_gib')}GiB elapsed={elapsed_m:.1f}m"
                    )

                if rc is not None:
                    if offset < total_size:
                        time.sleep(1.0)
                        continue
                    final_rc = int(rc)
                    break

                if not alive:
                    time.sleep(3.0)
                    chk2 = runner._exec_inline(
                        args.session, _build_poll_code(slot_remote_dir, pid, offset, False), timeout_s=45.0, retries=1
                    )
                    info2 = _parse_marker_json(chk2.stdout, "POLL_JSON:")
                    offset = int(info2["offset"])
                    if info2.get("chunk"):
                        _append_raw(info2["chunk"])
                    if info2.get("rc") is not None:
                        final_rc = int(info2["rc"])
                        break
                    raise ColabRunnerError(f"Slot {slot} PID {pid} exited without train.rc")

                if offset < total_size:
                    continue
                time.sleep(POLL_INTERVAL_S)

            if final_rc != 0:
                _log(f"[slot FAIL] {slot} rc={final_rc}; continuing to remaining slots.")
                completed_slots[slot] = {"ok": False, "rc": final_rc}
                continue

            local_slot_dir = out_dir_local / "slots" / slot
            local_slot_dir.mkdir(parents=True, exist_ok=True)
            targets = [
                (f"{slot_remote_dir}/slot_report.json", local_slot_dir / "slot_report.json"),
                (f"{slot_remote_dir}/exact_{slot}.zip", local_slot_dir / f"exact_{slot}.zip"),
                (f"{slot_remote_dir}/oof_{slot}.npz", local_slot_dir / f"oof_{slot}.npz"),
                (f"{slot_remote_dir}/train.log", local_slot_dir / "train.log"),
            ]
            for rp, lp in targets:
                _download_file_with_retries(args.account, env_script, runner, config_wsl, args.session, rp, lp, _log)

            zpath = local_slot_dir / f"exact_{slot}.zip"
            with zipfile.ZipFile(zpath, "r") as zf:
                bad = zf.testzip()
                if bad is not None:
                    raise ValueError(f"Bad CRC in {zpath.name}: {bad}")
            rep = json.loads((local_slot_dir / "slot_report.json").read_text(encoding="utf-8"))
            completed_slots[slot] = {"ok": True, "rc": 0, "report": rep}
            _log(f"[slot DONE] {slot} downloaded & CRC-verified -> {local_slot_dir}")

        summary = {
            "ok": all(v.get("ok") for v in completed_slots.values()) and len(completed_slots) == len(slots),
            "name": args.name,
            "elapsed_s": round(max(0.0, time.monotonic() - t0), 1),
            "slots": completed_slots,
        }
        (out_dir_local / "summary_exact_slots.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _log("SUMMARY_JSON:" + json.dumps({"ok": summary["ok"], "done_slots": list(completed_slots.keys())}))
        return 0 if summary["ok"] else 1
    except Exception as exc:
        _log(f"[FATAL] {type(exc).__name__}: {exc}")
        raise
    finally:
        if provisioned:
            try:
                _log(f"[cleanup] Stopping ONLY {args.account} session '{args.session}'...")
                runner.stop_session(args.session)
                st = _account_state(args.account, env_script)
                _log(
                    f"[cleanup ok] Stopped '{args.session}'. "
                    f"{args.account} active={len(st['assignments'])}/3 balance={st['balance']:.2f} CU rate={st['rate']:.2f}/hr"
                )
            except Exception as exc:
                _log(f"[cleanup warn] Failed stopping '{args.session}': {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
