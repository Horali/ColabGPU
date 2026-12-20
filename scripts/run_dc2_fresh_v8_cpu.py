"""Isolated CPU-only Colab driver for CrunchDAO DataCrunch #2 dc2_strict_fresh_v8.

Safety guarantees:
- Strictly CPU-only (CPU_HIGHRAM, fallback CPU_STANDARD); rejects any GPU tier.
- Uses an isolated config JSON inside the target account's .config/colab-cli/ tree;
  never touches Worker 1, Drive, or any existing session.
- Verifies local and remote SHA-256 of the immutable code-only overlay zip.
- Reuses verified gpu3 data/*.npy and meta.json via GCP-to-GCP seeding from Worker 1
  (with resumable serialized upload fallback if seeding is unavailable).
- Stops ONLY its own --session in finally.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
from factory.colab_runner import (
    ColabRunner,
    ColabRunnerError,
    make_wsl_runner,
    win_to_wsl_path,
)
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
    _seed_bundle_from_worker1,
)

DEFAULT_BASE_BUNDLE = Path(
    r"C:\Users\child\.t3\worktrees\CrunchDAO\explore-top1-datacrunch-2aaf51d81067cff3\dist\datacrunch2_top1_gpu3.zip"
)
DEFAULT_OVERLAY_ZIP = Path(
    r"C:\Users\child\.t3\worktrees\CrunchDAO\explore-top1-datacrunch-2aaf51d81067cff3\dist\fresh_v8\datacrunch2_top1_fresh_v8_code_only.zip"
)
DEFAULT_OVERLAY_SHA256 = "e6e54e81f019991d399230bdc9b1de78bbdc0b5af9f86bcb50d1f82564fd6744"
DEFAULT_OUT_DIR = Path(r"C:\Users\child\PROJECTS\ColabGPU\outputs\dc2_strict_fresh_v8")
ALLOWED_CPU_TIERS = frozenset({"CPU_HIGHRAM", "CPU_STANDARD"})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _build_overlay_and_launch_code(
    *,
    remote_base_zip: str,
    remote_overlay_zip: str,
    expected_overlay_sha: str,
    remote_work_dir: str,
    remote_out_dir: str,
    threads: int,
    ram_limit_mb: int,
) -> str:
    return f"""
import gc, hashlib, importlib.util, json, os, pathlib, shutil, subprocess, sys, zipfile

base_zip = pathlib.Path({remote_base_zip!r})
overlay_zip = pathlib.Path({remote_overlay_zip!r})
work_dir = pathlib.Path({remote_work_dir!r})
out_dir = pathlib.Path({remote_out_dir!r})

pid_path = out_dir / "train.pid"
if pid_path.is_file():
    raw_pid = pid_path.read_text(encoding="utf-8", errors="replace").strip()
    if raw_pid.isdigit() and pathlib.Path(f"/proc/{{raw_pid}}").exists():
        print(f"LAUNCHED pid={{raw_pid}} (reattached)", flush=True)
        raise SystemExit(0)

if (work_dir / ".seeded_ok").is_file() and (work_dir / "bundle_manifest.json").is_file():
    print(f"[bundle] Using GCP-seeded workspace at {{work_dir}}", flush=True)
else:
    if not base_zip.is_file():
        raise FileNotFoundError(f"Missing base bundle zip: {{base_zip}}")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(base_zip, "r") as zf:
        names = zf.namelist()
        if "bundle_manifest.json" not in names:
            raise ValueError("Missing bundle_manifest.json in base bundle.")
        manifest = json.loads(zf.read("bundle_manifest.json"))
        expected = set(manifest) | {{"bundle_manifest.json"}}
        if set(names) != expected:
            raise ValueError(f"Base manifest mismatch extra={{set(names)-expected}} missing={{expected-set(names)}}")
        for rel_name, digest in manifest.items():
            target = (work_dir / rel_name).resolve()
            if not target.is_relative_to(work_dir.resolve()):
                raise ValueError(f"Unsafe path in base bundle: {{rel_name}}")
            with zf.open(rel_name) as src:
                actual = hashlib.file_digest(src, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"Base SHA-256 mismatch for {{rel_name}}: {{actual}} != {{digest}}")
        zf.extractall(work_dir)
    print(f"[bundle] Verified and extracted {{len(manifest)}} base files to {{work_dir}}", flush=True)

required_data = [
    "data/X_uint8.npy",
    "data/y_f32.npy",
    "data/moons_i32.npy",
    "data/ids_i32.npy",
    "data/meta.json",
]
for rel in required_data:
    p = work_dir / rel
    if not p.is_file() or p.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty required data file: {{p}}")
print(f"[data] Verified all {{len(required_data)}} required data files.", flush=True)

if not overlay_zip.is_file():
    raise FileNotFoundError(f"Missing overlay zip: {{overlay_zip}}")
with overlay_zip.open("rb") as fh:
    actual_overlay_sha = hashlib.file_digest(fh, "sha256").hexdigest()
if actual_overlay_sha != {expected_overlay_sha!r}:
    raise ValueError(f"Overlay SHA-256 mismatch: {{actual_overlay_sha}} != {expected_overlay_sha!r}")

with zipfile.ZipFile(overlay_zip, "r") as zf:
    names = zf.namelist()
    overlay_manifest = json.loads(zf.read("bundle_manifest.json")) if "bundle_manifest.json" in names else None
    work_resolved = work_dir.resolve()
    for nm in names:
        if nm.endswith("/"):
            continue
        target = (work_dir / nm).resolve()
        if not target.is_relative_to(work_resolved):
            raise ValueError(f"Unsafe path in overlay: {{nm}}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(nm) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    if isinstance(overlay_manifest, dict):
        for rel_name, digest in overlay_manifest.items():
            target = (work_dir / rel_name).resolve()
            if not target.is_file():
                raise FileNotFoundError(f"Overlay manifest entry missing after extract: {{rel_name}}")
            with target.open("rb") as chk:
                actual = hashlib.file_digest(chk, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"Overlay entry SHA-256 mismatch for {{rel_name}}: {{actual}} != {{digest}}")
        print(f"[overlay] Verified SHA-256={{actual_overlay_sha}} and extracted {{len(overlay_manifest)}} manifest entries.", flush=True)
    else:
        print(f"[overlay] Verified SHA-256={{actual_overlay_sha}} and extracted {{len(names)}} entries.", flush=True)

to_install = []
for mod_name, pip_name in [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("threadpoolctl", "threadpoolctl"),
    ("psutil", "psutil"),
]:
    if importlib.util.find_spec(mod_name) is None:
        to_install.append(pip_name)
if to_install:
    print(f"[pip] Installing missing packages: {{to_install}}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *to_install], check=True)
else:
    print("[pip] All required packages already present.", flush=True)

gc.collect()
out_dir.mkdir(parents=True, exist_ok=True)
for stale in ("train.rc", "train.pid", "train.log", "run.sh", "fresh_v8_run.log", "fresh_v8_outputs.zip"):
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
export FRESH_V8_RAM_LIMIT_MB={ram_limit_mb}
export PYTHONUNBUFFERED=1
cd {remote_work_dir}
mkdir -p outputs
set +e
OPENBLAS_NUM_THREADS={threads} OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} BLIS_NUM_THREADS={threads} FRESH_V8_RAM_LIMIT_MB={ram_limit_mb} python3 scripts/nested_fresh_v8.py --data-dir data --out-dir outputs/fresh_v8 --threads {threads} 2>&1 | tee outputs/fresh_v8_run.log
rc=${{PIPESTATUS[0]}}
if [ "$rc" -eq 0 ]; then
  python3 - <<'PY'
import pathlib, zipfile
src_root = pathlib.Path("outputs/fresh_v8")
dst_zip = pathlib.Path("outputs/fresh_v8_outputs.zip")
with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(src_root.rglob("*")):
        if p.is_file():
            zf.write(p, arcname=str(p.relative_to(src_root.parent)))
with zipfile.ZipFile(dst_zip, "r") as zf:
    bad = zf.testzip()
    if bad is not None:
        raise RuntimeError(f"Bad zip entry: {{bad}}")
    print(f"ZIP_OK entries={{len(zf.namelist())}} bytes={{dst_zip.stat().st_size}}", flush=True)
PY
  rc=$?
fi
echo "$rc" > outputs/train.rc
exit "$rc"
\"\"\",
    encoding="utf-8",
)
os.chmod(run_sh, 0o755)

log_fh = open(out_dir / "train.log", "wb")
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


def _extract_summary_highlights(summary: Any, log_path: Path) -> dict[str, Any]:
    highlights: dict[str, Any] = {
        "fixed_models": {},
        "stack_ridge": None,
        "base_inf": None,
        "peak_rss_mb": None,
    }
    if isinstance(summary, dict):
        for key in ("peak_rss_mb", "max_rss_mb", "rss_peak_mb"):
            if key in summary:
                highlights["peak_rss_mb"] = summary[key]
                break
        fixed_node = summary.get("fixed") or summary.get("oof_fixed") or summary.get("models") or {}
        if isinstance(fixed_node, dict):
            highlights["fixed_models"] = fixed_node
            highlights["stack_ridge"] = fixed_node.get("stack_ridge")
            highlights["base_inf"] = fixed_node.get("base_inf")
        if highlights["stack_ridge"] is None and "stack_ridge" in summary:
            highlights["stack_ridge"] = summary["stack_ridge"]
        if highlights["base_inf"] is None and "base_inf" in summary:
            highlights["base_inf"] = summary["base_inf"]

    if highlights["peak_rss_mb"] is None and log_path.is_file():
        txt = log_path.read_text(encoding="utf-8", errors="replace")
        m = re.findall(r"peak[_ ]rss(?:_mb)?[=:\s]+([0-9]+(?:\.[0-9]+)?)", txt, flags=re.IGNORECASE)
        if m:
            highlights["peak_rss_mb"] = float(m[-1])
    return highlights


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="dc2_strict_fresh_v8")
    parser.add_argument("--account", choices=("anwar", "xscripts5"), default="anwar")
    parser.add_argument("--config-name", default="anwar_fresh_v8_cpu.json")
    parser.add_argument("--session", default="dc2_strict_fresh_v8")
    parser.add_argument("--tiers", default="CPU_HIGHRAM,CPU_STANDARD")
    parser.add_argument("--base-bundle", default=str(DEFAULT_BASE_BUNDLE))
    parser.add_argument("--overlay-zip", default=str(DEFAULT_OVERLAY_ZIP))
    parser.add_argument("--expected-overlay-sha256", default=DEFAULT_OVERLAY_SHA256)
    parser.add_argument("--out-dir-local", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--log-file", default="")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ram-limit-mb", type=int, default=6500)
    parser.add_argument("--max-hours", type=float, default=2.0)
    parser.add_argument("--no-seed-from-worker1", action="store_true")
    args = parser.parse_args()

    tiers = [t.strip().upper() for t in args.tiers.split(",") if t.strip()]
    if not tiers or any(t not in ALLOWED_CPU_TIERS for t in tiers):
        raise ValueError(f"SAFETY ABORT: CPU-only driver rejected tiers={tiers!r} (allowed: {sorted(ALLOWED_CPU_TIERS)})")

    base_bundle_path = Path(args.base_bundle)
    overlay_zip_path = Path(args.overlay_zip)
    if not base_bundle_path.is_file():
        raise FileNotFoundError(f"Base bundle not found: {base_bundle_path}")
    if not overlay_zip_path.is_file():
        raise FileNotFoundError(f"Overlay zip not found: {overlay_zip_path}")

    actual_local_overlay_sha = _sha256_file(overlay_zip_path)
    expected_sha = args.expected_overlay_sha256.strip().lower()
    if actual_local_overlay_sha != expected_sha:
        raise ValueError(f"LOCAL OVERLAY SHA-256 MISMATCH: {actual_local_overlay_sha} != {expected_sha}")

    env_script, config_wsl = _assert_account_config(args.account, args.config_name)
    out_dir_local = Path(args.out_dir_local)
    out_dir_local.mkdir(parents=True, exist_ok=True)
    job_log = Path(args.log_file) if args.log_file else (DEFAULT_LOGS_DIR / f"job_{args.name}.log")
    job_log.parent.mkdir(parents=True, exist_ok=True)
    job_log.write_text("", encoding="utf-8")
    _log, _append_raw = _make_logger(job_log)

    remote_bundle_dir = f"/content/jobs/{args.name}"
    remote_work_dir = f"/content/{args.name}"
    remote_out_dir = f"/content/{args.name}/outputs"
    remote_base_zip = f"{remote_bundle_dir}/{base_bundle_path.name}"
    remote_overlay_zip = f"{remote_bundle_dir}/{overlay_zip_path.name}"

    runner = ColabRunner(
        worker_id=94,
        command_runner=make_wsl_runner(env_script),
        logs_dir=DEFAULT_LOGS_DIR,
        config_path_override=config_wsl,
    )

    provisioned = False
    t0 = time.monotonic()

    try:
        _log(
            f"[start] name={args.name} account={args.account} session={args.session} "
            f"config={config_wsl} tiers={tiers} overlay_sha256={actual_local_overlay_sha} "
            f"threads={args.threads} ram_limit_mb={args.ram_limit_mb}"
        )
        tier_used, hw_desc = _provision_session(
            args.account, env_script, config_wsl, runner, args.session, tiers, _log
        )
        if tier_used not in ALLOWED_CPU_TIERS:
            raise ColabRunnerError(f"SAFETY ABORT: non-CPU tier returned: {tier_used!r}")
        provisioned = True

        eff_threads = int(args.threads)
        m_cpu = re.search(r"cpus=(\d+)", hw_desc)
        if m_cpu:
            eff_threads = max(1, min(eff_threads, int(m_cpu.group(1))))
        t0 = time.monotonic()

        runner.install_headless_drive_shim(args.session, drive_root_rel=None)

        chk = runner._exec_inline(
            args.session,
            f"import pathlib; w=pathlib.Path({remote_work_dir!r})/'.seeded_ok'; p=pathlib.Path({remote_base_zip!r}); "
            "print('SEEDED' if w.is_file() else ('SIZE ' + str(p.stat().st_size if p.is_file() else -1)))",
            timeout_s=45.0,
            retries=1,
        )
        expected_base_sz = base_bundle_path.stat().st_size
        if "SEEDED" in (chk.stdout or ""):
            _log("[seed] Workspace already seeded and verified on VM; skipping base seed.")
        elif f"SIZE {expected_base_sz}" in (chk.stdout or ""):
            _log(f"[upload] Base bundle already on VM ({expected_base_sz:,} bytes); skipping base seed.")
        else:
            seeded = False
            if not args.no_seed_from_worker1:
                seeded = _seed_bundle_from_worker1(
                    runner, args.session, base_bundle_path, remote_bundle_dir, remote_work_dir, _log
                )
            if not seeded:
                _log(f"[upload] Falling back to serialized resumable upload for {base_bundle_path.name}...")
                _resumable_serialized_upload(runner, args.session, base_bundle_path, remote_bundle_dir, _log, args.name)

        _log(f"[overlay] Uploading {overlay_zip_path.name} ({overlay_zip_path.stat().st_size:,} bytes)...")
        runner._exec_inline(
            args.session,
            f"import pathlib; pathlib.Path({remote_bundle_dir!r}).mkdir(parents=True, exist_ok=True); print('DIR_OK')",
            timeout_s=30.0,
            retries=2,
        )
        overlay_wsl = win_to_wsl_path(str(overlay_zip_path))
        up_ok = False
        last_up_err: Exception | None = None
        for att in range(1, 5):
            try:
                runner._invoke(
                    ["upload", "-s", args.session, overlay_wsl, remote_overlay_zip],
                    use_worker_config=True,
                    timeout_s=90.0,
                    check=True,
                )
                up_ok = True
                break
            except Exception as exc:
                last_up_err = exc
                _log(f"[overlay warn] upload attempt {att}/4 failed: {str(exc)[:140]}")
                time.sleep(3.0 * att)
        if not up_ok:
            raise ColabRunnerError(f"Overlay upload failed after 4 attempts: {last_up_err}")

        setup_res = runner._exec_inline(
            args.session,
            _build_overlay_and_launch_code(
                remote_base_zip=remote_base_zip,
                remote_overlay_zip=remote_overlay_zip,
                expected_overlay_sha=actual_local_overlay_sha,
                remote_work_dir=remote_work_dir,
                remote_out_dir=remote_out_dir,
                threads=eff_threads,
                ram_limit_mb=int(args.ram_limit_mb),
            ),
            timeout_s=420.0,
            retries=1,
        )
        _append_raw(setup_res.stdout)
        pid = _parse_launched_pid(setup_res.stdout)
        _log(f"[launched] Detached {args.name} nohup pid={pid} tier={tier_used} hw={hw_desc} eff_threads={eff_threads}")

        deadline = time.monotonic() + (float(args.max_hours) * 3600.0)
        offset = 0
        consecutive_errors = 0
        poll_count = 0
        final_rc: int | None = None

        while True:
            if time.monotonic() > deadline:
                raise ColabRunnerError(f"Exceeded max_hours={args.max_hours} polling {args.name}")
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
                _log(f"[poll warn {consecutive_errors}/{MAX_CONSECUTIVE_POLL_ERRORS}] {str(exc)[:200]}")
                if consecutive_errors >= MAX_CONSECUTIVE_POLL_ERRORS:
                    raise ColabRunnerError(f"Aborting after {consecutive_errors} poll errors: {exc}") from exc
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
                    f"[status] pid={pid} alive={alive} rc={rc} "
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
                    args.session, _build_poll_code(remote_out_dir, pid, offset, False), timeout_s=45.0, retries=1
                )
                info2 = _parse_marker_json(chk2.stdout, "POLL_JSON:")
                offset = int(info2["offset"])
                if info2.get("chunk"):
                    _append_raw(info2["chunk"])
                if info2.get("rc") is not None:
                    if offset < int(info2["total_size"]):
                        continue
                    final_rc = int(info2["rc"])
                    break
                raise ColabRunnerError(f"Remote PID {pid} exited without writing train.rc")

            if offset < total_size:
                continue
            time.sleep(POLL_INTERVAL_S)

        if final_rc != 0:
            try:
                _download_file_with_retries(
                    args.account,
                    env_script,
                    runner,
                    config_wsl,
                    args.session,
                    f"{remote_out_dir}/fresh_v8_run.log",
                    out_dir_local / "fresh_v8_run.log",
                    _log,
                )
            except Exception:
                pass
            tail = "\n".join(job_log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
            raise ColabRunnerError(f"nested_fresh_v8.py failed rc={final_rc}. Tail:\n{tail}")

        _log("[download] Training finished rc=0. Downloading all 5 requested artifacts...")
        targets = [
            (f"{remote_out_dir}/fresh_v8_outputs.zip", out_dir_local / "fresh_v8_outputs.zip"),
            (f"{remote_out_dir}/fresh_v8/summary.json", out_dir_local / "summary.json"),
            (f"{remote_out_dir}/fresh_v8/history.json", out_dir_local / "history.json"),
            (f"{remote_out_dir}/fresh_v8/scores_dev.npz", out_dir_local / "scores_dev.npz"),
            (f"{remote_out_dir}/fresh_v8_run.log", out_dir_local / "fresh_v8_run.log"),
        ]
        for remote_p, local_p in targets:
            _download_file_with_retries(
                args.account, env_script, runner, config_wsl, args.session, remote_p, local_p, _log
            )

        out_zip = out_dir_local / "fresh_v8_outputs.zip"
        with zipfile.ZipFile(out_zip, "r") as zf:
            bad = zf.testzip()
            zip_entries = len(zf.namelist())
        if bad is not None:
            raise ValueError(f"fresh_v8_outputs.zip CRC check failed at {bad}")

        summary_path = out_dir_local / "summary.json"
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        highlights = _extract_summary_highlights(summary_data, out_dir_local / "fresh_v8_run.log")
        sha_map = {
            "overlay_zip": actual_local_overlay_sha,
            **{local_p.name: _sha256_file(local_p) for _, local_p in targets},
        }
        report = {
            "ok": True,
            "exit_code": final_rc,
            "name": args.name,
            "account": args.account,
            "session": args.session,
            "tier": tier_used,
            "hardware": hw_desc,
            "eff_threads": eff_threads,
            "ram_limit_mb": int(args.ram_limit_mb),
            "elapsed_s": round(max(0.0, time.monotonic() - t0), 1),
            "zip_entries": zip_entries,
            "zip_crc_ok": True,
            "file_bytes": {local_p.name: local_p.stat().st_size for _, local_p in targets},
            "sha256": sha_map,
            "highlights": highlights,
            "summary_top_keys": sorted(summary_data.keys()) if isinstance(summary_data, dict) else [],
        }
        report_path = out_dir_local / "completion_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        _log("SUMMARY_JSON:" + json.dumps(report))
        return 0
    except Exception as exc:
        _log(f"[FATAL] {type(exc).__name__}: {exc}")
        err_report = {
            "ok": False,
            "name": args.name,
            "account": args.account,
            "session": args.session,
            "error": f"{type(exc).__name__}: {exc}",
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (out_dir_local / "completion_report.json").write_text(json.dumps(err_report, indent=2), encoding="utf-8")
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
