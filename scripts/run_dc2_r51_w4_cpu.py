"""Isolated High-RAM CPU Colab driver for DataCrunch #2 Round 51 Wave 4 Job 3 (LGBM wf8).

Strictly uses ``horalixscripts11`` (``main``) High-RAM CPU (never touches ``xscripts5``,
``anwar``, ``worker_1.json``, or Google Drive). Run immediately after ``dc2_exact_a`` or
``dc2_exact_b`` finishes.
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
    _resumable_serialized_upload,
)

DEFAULT_BASE_BUNDLE = Path(
    r"C:\Users\child\.t3\worktrees\CrunchDAO\explore-top1-datacrunch-2aaf51d81067cff3\dist\datacrunch2_top1_gpu3.zip"
)
DEFAULT_OVERLAY_ZIP = Path(
    r"C:\Users\child\.t3\worktrees\CrunchDAO\explore-dc2-r51-top1-4012c2acd92aa761\dist\datacrunch2_top1_r51_w4a.zip"
)
DEFAULT_OVERLAY_SHA256 = "6021b8e109deb4cab6df1631b6b38eaea5f60937f75311d3fa29b69ca3064dae"
DEFAULT_OUT_DIR = Path(r"C:\Users\child\PROJECTS\ColabGPU\outputs\dc2_r51_w4c_cpu_lgbm_wf8")
DEFAULT_FAMILIES = "lgbm_ft_fast_v7_ms,lgbm_ft_dro_v7_ms"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def _build_setup_code(
    *,
    remote_base_zip: str,
    remote_overlay_zip: str,
    expected_overlay_sha: str,
    remote_data_dir: str,
    remote_work_dir: str,
) -> str:
    return f"""
import gc, hashlib, importlib.util, json, pathlib, shutil, subprocess, sys, zipfile

base_zip = pathlib.Path({remote_base_zip!r})
overlay_zip = pathlib.Path({remote_overlay_zip!r})
data_dir = pathlib.Path({remote_data_dir!r})
work_dir = pathlib.Path({remote_work_dir!r})
req_files = ("X_uint8.npy", "y_f32.npy", "moons_i32.npy", "ids_i32.npy", "meta.json")

if not (data_dir / ".verified_uint8_ok").is_file():
    reused = False
    for cand in (
        pathlib.Path("/content/dc2_exact_a_work/data"),
        pathlib.Path("/content/dc2_exact_b_work/data"),
    ):
        if all((cand / f).is_file() and (cand / f).stat().st_size > 0 for f in req_files):
            data_dir.mkdir(parents=True, exist_ok=True)
            for f in req_files:
                shutil.copy2(cand / f, data_dir / f)
            (data_dir / ".verified_uint8_ok").write_text("reused", encoding="utf-8")
            print(f"[data] Reused uint8 panel from {{cand}} -> {{data_dir}}", flush=True)
            reused = True
            break
    if not reused:
        if not base_zip.is_file():
            raise FileNotFoundError(f"Missing base bundle: {{base_zip}}")
        data_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(base_zip, "r") as zf:
            manifest = json.loads(zf.read("bundle_manifest.json")) if "bundle_manifest.json" in zf.namelist() else {{}}
            for rel in sorted(zf.namelist()):
                if not rel.startswith("data/") or rel.endswith("/"):
                    continue
                dst = (data_dir / pathlib.Path(rel).name).resolve()
                if not dst.is_relative_to(data_dir.resolve()):
                    raise ValueError(f"Unsafe path: {{rel}}")
                with zf.open(rel) as src, dst.open("wb") as out:
                    shutil.copyfileobj(src, out)
                if rel in manifest:
                    with dst.open("rb") as chk:
                        actual = hashlib.file_digest(chk, "sha256").hexdigest()
                    if actual != manifest[rel]:
                        raise ValueError(f"Base data SHA mismatch for {{rel}}")
        (data_dir / ".verified_uint8_ok").write_text("ok", encoding="utf-8")
        print(f"[data] Extracted and SHA-256 verified uint8 data to {{data_dir}}", flush=True)

with overlay_zip.open("rb") as fh:
    actual_sha = hashlib.file_digest(fh, "sha256").hexdigest().lower()
if actual_sha != {expected_overlay_sha!r}:
    raise ValueError(f"Overlay SHA mismatch: {{actual_sha}} != {expected_overlay_sha!r}")

if work_dir.exists():
    shutil.rmtree(work_dir)
work_dir.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(overlay_zip, "r") as zf:
    wres = work_dir.resolve()
    for nm in zf.namelist():
        if nm.endswith("/"):
            continue
        dst = (work_dir / nm).resolve()
        if not dst.is_relative_to(wres):
            raise ValueError(f"Unsafe overlay path: {{nm}}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(nm) as src, dst.open("wb") as out:
            shutil.copyfileobj(src, out)
print(f"[overlay] Verified SHA-256={{actual_sha}} and extracted to {{work_dir}}", flush=True)

to_install = []
for mod_name, pip_name in [
    ("lightgbm", "lightgbm"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("threadpoolctl", "threadpoolctl"),
    ("psutil", "psutil"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
]:
    if importlib.util.find_spec(mod_name) is None:
        to_install.append(pip_name)
if to_install:
    print(f"[pip] Installing missing packages: {{to_install}}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *to_install], check=True)
gc.collect()
print("SETUP_OK", flush=True)
"""


def _build_launch_code(
    *,
    remote_work_dir: str,
    remote_data_dir: str,
    remote_out_dir: str,
    families: str,
    threads: int,
    n_seeds: int,
) -> str:
    return f"""
import os, pathlib, subprocess

out_dir = pathlib.Path({remote_out_dir!r})
out_dir.mkdir(parents=True, exist_ok=True)
for stale in ("train.rc", "train.pid", "run.sh"):
    p = out_dir / stale
    if p.exists():
        p.unlink()

run_sh = out_dir / "run.sh"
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
python3 scripts/train_g4_wave4.py \\
  --data-dir {remote_data_dir} \\
  --out-dir {remote_out_dir} \\
  --families {families} \\
  --cadence wf8 \\
  --window 0 \\
  --n-seeds {n_seeds} \\
  --threads {threads} \\
  --resume
rc=$?
echo "$rc" > {remote_out_dir}/train.rc
exit "$rc"
\"\"\",
    encoding="utf-8",
)
os.chmod(run_sh, 0o755)

log_fh = open(out_dir / "train.log", "ab")
proc = subprocess.Popen(
    ["nohup", "bash", str(run_sh)],
    stdin=subprocess.DEVNULL,
    stdout=log_fh,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
)
(out_dir / "train.pid").write_text(str(proc.pid), encoding="utf-8")
print(f"LAUNCHED pid={{proc.pid}}", flush=True)
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="dc2_r51_w4c_cpu_lgbm_wf8")
    parser.add_argument("--account", choices=("main",), default="main")
    parser.add_argument("--config-name", default="cpu_worker_r51_w4c.json")
    parser.add_argument("--session", default="cpu_highram_r51_w4c")
    parser.add_argument("--families", default=DEFAULT_FAMILIES)
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-hours", type=float, default=6.0)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    if not DEFAULT_BASE_BUNDLE.is_file():
        raise FileNotFoundError(f"Base bundle not found: {DEFAULT_BASE_BUNDLE}")
    if not DEFAULT_OVERLAY_ZIP.is_file():
        raise FileNotFoundError(f"Overlay zip not found: {DEFAULT_OVERLAY_ZIP}")
    actual_sha = _sha256_file(DEFAULT_OVERLAY_ZIP)
    if actual_sha != DEFAULT_OVERLAY_SHA256:
        raise ValueError(f"Overlay SHA mismatch: {actual_sha} != {DEFAULT_OVERLAY_SHA256}")

    env_script, config_wsl = _assert_account_config(args.account, args.config_name)
    if args.check_only:
        print(f"CHECK_OK overlay_sha={actual_sha} config={config_wsl} session={args.session}")
        return 0

    out_dir_local = DEFAULT_OUT_DIR
    out_dir_local.mkdir(parents=True, exist_ok=True)
    job_log = DEFAULT_LOGS_DIR / f"job_{args.name}.log"
    job_log.parent.mkdir(parents=True, exist_ok=True)
    job_log.write_text("", encoding="utf-8")
    _log, _append_raw = _make_logger(job_log)

    remote_bundle_dir = f"/content/jobs/{args.name}"
    remote_data_dir = "/content/dc2_data"
    remote_work_dir = f"/content/{args.name}_work"
    remote_out_dir = "/content/dc2_out_w4c_wf8"
    remote_base_zip = f"{remote_bundle_dir}/{DEFAULT_BASE_BUNDLE.name}"
    remote_overlay_zip = f"{remote_bundle_dir}/{DEFAULT_OVERLAY_ZIP.name}"

    runner = ColabRunner(
        worker_id=94,
        command_runner=make_wsl_runner(env_script),
        logs_dir=DEFAULT_LOGS_DIR,
        config_path_override=config_wsl,
    )

    provisioned = False
    t0 = time.monotonic()
    try:
        _log(f"[start] name={args.name} account={args.account} session={args.session} threads={args.threads}")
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
            runner._invoke(["new", "-s", args.session, "--high-mem"], use_worker_config=True, timeout_s=180.0, check=True)
            provisioned = True
            probe_res = runner._exec_inline(args.session, probe_code, timeout_s=60.0, retries=1)

        hw_desc = (probe_res.stdout or "").strip()
        _log(f"[cpu ready] {hw_desc}")
        m_ram = re.search(r"ram_gib=([0-9.]+)", hw_desc)
        if not m_ram or float(m_ram.group(1)) < 32.0:
            raise ColabRunnerError(f"SAFETY ABORT: expected High-RAM CPU (>=32 GiB), got {hw_desc!r}")

        runner.install_headless_drive_shim(args.session, drive_root_rel=None)

        # Skip 1.8 GB upload if verified uint8 data already exists on this reused VM.
        chk_data = runner._exec_inline(
            args.session,
            "import pathlib; print('HAS_DATA=' + str(any((pathlib.Path(d)/'X_uint8.npy').is_file() "
            "for d in ('/content/dc2_data','/content/dc2_exact_a_work/data','/content/dc2_exact_b_work/data'))))",
            timeout_s=30.0,
            retries=1,
        )
        if "HAS_DATA=True" not in (chk_data.stdout or ""):
            _resumable_serialized_upload(runner, args.session, DEFAULT_BASE_BUNDLE, remote_bundle_dir, _log, args.name)
        else:
            runner._exec_inline(
                args.session,
                f"import pathlib; pathlib.Path({remote_bundle_dir!r}).mkdir(parents=True, exist_ok=True)",
                timeout_s=30.0,
                retries=1,
            )
            _log("[data] Reusing uint8 dataset already on VM; skipped 1.8 GB upload.")

        overlay_wsl = win_to_wsl_path(str(DEFAULT_OVERLAY_ZIP))
        ov_ok = False
        ov_err: Exception | None = None
        for att in range(1, 7):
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
                _log(f"[overlay retry {att}/6] {str(exc)[:180]}")
                time.sleep(min(15.0, 3.0 * att))
        if not ov_ok:
            raise ColabRunnerError(f"Overlay upload failed after 6 attempts: {ov_err}")

        setup_res = runner._exec_inline(
            args.session,
            _build_setup_code(
                remote_base_zip=remote_base_zip,
                remote_overlay_zip=remote_overlay_zip,
                expected_overlay_sha=actual_sha,
                remote_data_dir=remote_data_dir,
                remote_work_dir=remote_work_dir,
            ),
            timeout_s=420.0,
            retries=2,
        )
        _append_raw(setup_res.stdout)
        if "SETUP_OK" not in (setup_res.stdout or ""):
            raise ColabRunnerError("Setup did not emit SETUP_OK")

        launch_res = runner._exec_inline(
            args.session,
            _build_launch_code(
                remote_work_dir=remote_work_dir,
                remote_data_dir=remote_data_dir,
                remote_out_dir=remote_out_dir,
                families=args.families,
                threads=args.threads,
                n_seeds=args.n_seeds,
            ),
            timeout_s=90.0,
            retries=2,
        )
        _append_raw(launch_res.stdout)
        pid = _parse_launched_pid(launch_res.stdout)
        _log(f"[launched] pid={pid}")

        deadline = time.monotonic() + (float(args.max_hours) * 3600.0)
        offset = 0
        consecutive_errors = 0
        poll_count = 0
        final_rc: int | None = None

        while True:
            if time.monotonic() > deadline:
                raise ColabRunnerError(f"Exceeded max_hours={args.max_hours}")
            try:
                poll_res = runner._exec_inline(
                    args.session,
                    _build_poll_code(remote_out_dir, pid, offset, False),
                    timeout_s=45.0,
                    retries=0,
                )
                info = _parse_marker_json(poll_res.stdout, "POLL_JSON:")
                consecutive_errors = 0
                poll_count += 1
            except Exception as exc:
                consecutive_errors += 1
                _log(f"[poll warn {consecutive_errors}/{MAX_CONSECUTIVE_POLL_ERRORS}] {str(exc)[:180]}")
                if consecutive_errors >= MAX_CONSECUTIVE_POLL_ERRORS:
                    raise ColabRunnerError(f"Poll failed: {exc}") from exc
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
                    f"[status] pid={pid} alive={alive} rc={rc} log={offset}/{total_size}B "
                    f"load1={info.get('load1')} mem_avail={info.get('mem_avail_gib')}GiB elapsed={elapsed_m:.1f}m"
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
                    args.session, _build_poll_code(remote_out_dir, pid, offset, False), timeout_s=45.0, retries=1
                )
                info2 = _parse_marker_json(chk2.stdout, "POLL_JSON:")
                offset = int(info2["offset"])
                if info2.get("chunk"):
                    _append_raw(info2["chunk"])
                if info2.get("rc") is not None:
                    final_rc = int(info2["rc"])
                    break
                raise ColabRunnerError(f"PID {pid} exited without train.rc")
            if offset < total_size:
                continue
            time.sleep(POLL_INTERVAL_S)

        if final_rc != 0:
            raise ColabRunnerError(f"train_g4_wave4.py failed with rc={final_rc}")

        for rp, lp in (
            (f"{remote_out_dir}/benchmark_report.json", out_dir_local / "benchmark_report.json"),
            (f"{remote_out_dir}/raw_outputs.zip", out_dir_local / "raw_outputs.zip"),
            (f"{remote_out_dir}/train.log", out_dir_local / "train.log"),
        ):
            _download_file_with_retries(args.account, env_script, runner, config_wsl, args.session, rp, lp, _log)

        zpath = out_dir_local / "raw_outputs.zip"
        with zipfile.ZipFile(zpath, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise ValueError(f"Bad CRC in {zpath.name}: {bad}")
        _log(f"[DONE] Downloaded & CRC-verified all outputs -> {out_dir_local}")
        return 0
    except Exception as exc:
        _log(f"[FATAL] {type(exc).__name__}: {exc}")
        raise
    finally:
        if provisioned:
            _log(f"[cleanup] Stopping ONLY {args.account} session '{args.session}'...")
            try:
                runner.stop_session(args.session)
            except Exception as exc:
                _log(f"[cleanup warn] stop_session failed: {exc}")
            try:
                st = _account_state(args.account, env_script)
                _log(
                    f"[cleanup ok] Stopped '{args.session}'. {args.account} active={len(st['assignments'])}/3 "
                    f"balance={st['balance']:.2f} CU rate={st['rate']:.2f}/hr"
                )
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
