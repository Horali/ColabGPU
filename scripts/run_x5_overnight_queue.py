"""Resilient continuous queue runner for the xscripts5 and anwar Colab accounts.

Design guarantees:
- Uses only the account in --account (xscripts5 or anwar; never main/horalixscripts11).
- Never modifies factory/ core G4/A100/H100 guardrails.
- Never mounts Google Drive.
- In --mode gpu: supports --gpu-tier l4 (L4 >= 20,000 MiB, never T4/CPU; saves CU)
  or --gpu-tier g4 (G4, A100 High-RAM, A100, then H100). Jobs can override via gpu_tier.
  A job may set gpu_tier "t4" (T4 or L4) only when the user allowed a T4 for it.
- In --mode cpu: strictly enforces High-RAM CPU (>= 32 GiB); adopts unused High-RAM CPU if present.
- Uploads the 1.9 GB uint8 base dataset + SHA-256-verified Wave 4B overlay ONCE per warm VM.
- Immediately slices /content/dc2_dev_only (max_moon <= 769, contains_holdout=False).
- Reloads queue JSON before each job so appended jobs run seamlessly on the same warm VM.
- Downloads, CRC-checks (testzip() is None), and JSON-checks every job BEFORE moving to the next.
- Safe under windowless pythonw.exe (sys.stdout is None).
- Stops ONLY its own --session in finally.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import inspect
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
from factory.colab_runner import ColabRunner, ColabRunnerError, is_approved_gpu, make_wsl_runner, win_to_wsl_path
import dev_panel_pack
import run_dc2_concurrent_worker as worker_lib
from run_dc2_concurrent_worker import (
    MAX_CONSECUTIVE_POLL_ERRORS,
    POLL_INTERVAL_S,
    _account_state,
    _adopt_unused_cpu,
    _adopt_unused_gpu,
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
    r"C:\Users\child\.t3\worktrees\CrunchDAO\explore-dc2-r51-top1-4012c2acd92aa761\dist\datacrunch2_top1_r51_w4b.zip"
)
DEFAULT_OVERLAY_SHA256 = "fd6a95f6e3b7a6efb02a8b0bb33ee35952ba0b6ae217e5a9ac7efeb655f6eb0a"
REMOTE_BUNDLE_DIR = "/content/dc2_bundles"
REMOTE_DATA_DIR = "/content/dc2_data"
REMOTE_DEV_ONLY_DIR = "/content/dc2_dev_only"
REMOTE_WORK_DIR = "/content/dc2_w4b"
MAX_JOB_ATTEMPTS = 4
MAX_SETUP_ERRORS = 5


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def _load_queue(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_queue_atomic(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _build_setup_code(
    *,
    remote_base_zip: str,
    remote_overlay_zip: str,
    expected_overlay_sha: str,
    remote_data_dir: str,
    remote_dev_only_dir: str,
    remote_work_dir: str,
) -> str:
    return f"""
import gc, hashlib, importlib.metadata, importlib.util, json, pathlib, shutil, subprocess, sys, zipfile
import numpy as np

base_zip = pathlib.Path({remote_base_zip!r})
overlay_zip = pathlib.Path({remote_overlay_zip!r})
data_dir = pathlib.Path({remote_data_dir!r})
dev_dir = pathlib.Path({remote_dev_only_dir!r})
work_dir = pathlib.Path({remote_work_dir!r})

if not (dev_dir / "meta.json").is_file():
    if not (data_dir / ".verified_uint8_ok").is_file():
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

    dev_dir.mkdir(parents=True, exist_ok=True)
    m = np.load(data_dir / "moons_i32.npy", mmap_mode="r")
    end = int(np.searchsorted(m, 769, side="right"))
    np.save(dev_dir / "moons_i32.npy", np.array(m[:end], copy=True))
    for fn in ("ids_i32.npy", "y_f32.npy", "X_uint8.npy"):
        np.save(dev_dir / fn, np.array(np.load(data_dir / fn, mmap_mode="r")[:end], copy=True))
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    meta.update({{"n_rows": end, "max_moon": 769, "split": "dev", "contains_holdout": False}})
    (dev_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"[data] Created dev-only slice at {{dev_dir}} (n_rows={{end}}, max_moon=769)", flush=True)
dev_meta = json.loads((dev_dir / "meta.json").read_text(encoding="utf-8"))
if int(dev_meta.get("max_moon", 9999)) > 769 or dev_meta.get("contains_holdout", True) is not False:
    raise RuntimeError(f"SAFETY ABORT: invalid dev-only meta.json: {{dev_meta}}")
print(f"[data] Verified dev-only slice (n_rows={{dev_meta.get('n_rows')}}, max_moon={{dev_meta.get('max_moon')}})", flush=True)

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
(work_dir / ".overlay_sha256").write_text(actual_sha, encoding="utf-8")
print(f"[overlay] Verified SHA-256={{actual_sha}} and extracted to {{work_dir}}", flush=True)

to_install = []
try:
    xgb_ver = importlib.metadata.version("xgboost")
    xgb_major = int(xgb_ver.split(".", 1)[0])
except Exception:
    xgb_major = 0
if xgb_major < 2:
    to_install.append("xgboost>=2.0")

for mod_name, pip_name in [
    ("catboost", "catboost"),
    ("lightgbm", "lightgbm"),
    ("threadpoolctl", "threadpoolctl"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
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


def _plain_setup(rzip: str, sha: str, work: str) -> str:
    """Extract the verified ZIP only; for a job that does not use the DEV panel."""
    return (
        "import hashlib, pathlib, shutil, zipfile\n"
        f"z, w = pathlib.Path({rzip!r}), pathlib.Path({work!r})\n"
        f"assert hashlib.sha256(z.read_bytes()).hexdigest() == {sha!r}, 'overlay SHA mismatch'\n"
        "shutil.rmtree(w, ignore_errors=True); w.mkdir(parents=True)\n"
        "zf = zipfile.ZipFile(z)\n"
        "assert all((w / n).resolve().is_relative_to(w.resolve()) for n in zf.namelist())\n"
        "zf.extractall(w); print('SETUP_OK')\n"
    )


def _mark_work_dir(work: str, sha: str) -> str:
    """The worker re-extracts a work dir without these files, which would delete the code of a live job."""
    return (
        f"import pathlib; w = pathlib.Path({work!r}); (w / 'scripts').mkdir(exist_ok=True); "
        f"(w / 'scripts' / 'train_g4_wave4.py').touch(); (w / '.overlay_sha256').write_text({sha!r})"
    )


def _upload_in_parts(runner: ColabRunner, session: str, src: Path, rzip: str, sha: str, worker_id: int, _log) -> None:
    """Send a file in 2 MiB parts: one upload request must end in about 60 s on a slow line."""
    runner._exec_inline(
        session, f"import pathlib; pathlib.Path({REMOTE_BUNDLE_DIR!r}).mkdir(parents=True, exist_ok=True)",
        timeout_s=45.0, retries=3)
    data, step = src.read_bytes(), 2 * 1024 * 1024
    parts = [data[o:o + step] for o in range(0, len(data), step)]
    tmp = DEFAULT_LOGS_DIR / f"side_part_{session}_w{worker_id}.bin"
    for n, part in enumerate(parts):
        rpart = f"{rzip}.{sha[:8]}.p{n:03d}"
        tmp.write_bytes(part)
        for att in range(1, 9):
            try:
                runner._invoke(["upload", "-s", session, win_to_wsl_path(str(tmp)), rpart],
                               use_worker_config=True, timeout_s=120.0, check=True)
                break
            except Exception as exc:
                _log(f"[part upload retry {att}/8] part {n + 1}/{len(parts)} ...{str(exc)[-160:]}")
                if att == 8:
                    raise
                time.sleep(5 * att)
    tmp.unlink(missing_ok=True)
    _log(f"[upload] Sent {len(parts)} parts, {len(data):,} bytes.")
    runner._exec_inline(
        session, f"import pathlib; z = pathlib.Path({rzip!r}); "
        f"ps = [pathlib.Path(f'{{z}}.{sha[:8]}.p{{n:03d}}') for n in range({len(parts)})]; "
        "z.write_bytes(b''.join(p.read_bytes() for p in ps)); [p.unlink() for p in ps]",
        timeout_s=90.0, retries=0)


def _build_launch_code(
    *,
    remote_work_dir: str,
    remote_data_dir: str,
    remote_out_dir: str,
    families: str = "",
    cadence: str = "",
    window: int = 0,
    epochs: int = 0,
    n_seeds: int = 1,
    threads: int = 8,
    use_cuda: bool = False,
    custom_cmd: str | None = None,
) -> str:
    cuda_env = (
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
        if use_cuda
        else "export CUDA_VISIBLE_DEVICES=''"
    )
    if custom_cmd:
        cmd_block = custom_cmd.strip()
    else:
        cuda_flag = "  --cuda \\\n" if use_cuda else ""
        cmd_block = (
            f"python3 -u scripts/train_g4_wave4.py \\\n"
            f"  --data-dir {remote_data_dir} \\\n"
            f"  --out-dir {remote_out_dir} \\\n"
            f"  --families {families} \\\n"
            f"  --cadence {cadence} \\\n"
            f"  --window {window} \\\n"
            f"{cuda_flag}  --epochs {epochs} \\\n"
            f"  --n-seeds {n_seeds} \\\n"
            f"  --threads {threads} \\\n"
            f"  --resume"
        )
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
{cuda_env}
export OPENBLAS_NUM_THREADS={threads}
export OMP_NUM_THREADS={threads}
export MKL_NUM_THREADS={threads}
export BLIS_NUM_THREADS={threads}
export PYTHONUNBUFFERED=1
cd {remote_work_dir}
set +e
{cmd_block}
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


def _is_allowed_l4_or_better(gpu_line: str, *, allow_t4: bool = False) -> tuple[bool, str]:
    low = (gpu_line or "").strip().lower()
    if not low or "no_gpu" in low:
        return False, "no CUDA GPU detected"
    if allow_t4 and re.search(r"\btesla t4\b", low):
        return True, f"{gpu_line.strip()} (T4 allowed for this job)"
    if "t4" in low:
        return False, "T4 is forbidden"
    m_mem = re.search(r"(\d+)\s*mib", low)
    if not m_mem:
        return False, f"could not parse VRAM MiB from {gpu_line!r}"
    mem_mib = int(m_mem.group(1))
    if mem_mib < 20000:
        return False, f"VRAM {mem_mib} MiB < 20000 MiB floor"
    ok_tokens = ("nvidia l4", "rtx pro 6000", "blackwell", "a100", "h100", "h200")
    if re.search(r"\bl4\b", low) or any(tok in low for tok in ok_tokens):
        return True, f"{gpu_line.strip()} ({mem_mib} MiB)"
    return False, f"unapproved GPU {gpu_line!r}"


def _ensure_vm_ready(
    runner: ColabRunner,
    *,
    account: str,
    env_script: str,
    config_wsl: str,
    session: str,
    mode: str,
    gpu_tier: str = "g4",
    cpu_tier: str = "high-mem",
    overlay_zip: Path,
    overlay_sha256: str,
    remote_work_dir: str,
    no_panel: bool = False,
    deadline_mono: float,
    _log,
    _append_raw,
) -> bool:
    """Provision/reuse VM and ensure dev-only dataset + Wave 4B overlay are ready.

    Returns True if a session is provisioned/active (must be stopped in finally).
    """
    smi_probe = (
        "import subprocess\n"
        "r = subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],"
        "capture_output=True,text=True,timeout=15)\n"
        "print('SMI:' + (r.stdout.strip().splitlines()[0] if r.returncode==0 and r.stdout.strip() else 'NO_GPU'))\n"
    )
    cpu_probe = (
        "import os, pathlib\n"
        "kb = int(next(l for l in pathlib.Path('/proc/meminfo').read_text().splitlines() "
        "if l.startswith('MemTotal:')).split()[1])\n"
        "print(f'cpus={os.cpu_count()} ram_gib={kb / (1024 * 1024):.2f}')\n"
    )

    provisioned = False
    backoff_seq = (30.0, 45.0, 60.0) if gpu_tier in ("l4", "t4") and mode == "gpu" else (60.0, 120.0, 180.0)
    gpu_options = (
        (("T4",),)
        if gpu_tier == "t4"
        else (("L4",),)
        if gpu_tier == "l4"
        else (("G4",), ("A100", "--high-mem"), ("A100",), ("H100",))
    )
    attempt = 0

    while True:
        if time.monotonic() >= deadline_mono:
            raise ColabRunnerError("Wall-clock deadline reached while provisioning VM")
        attempt += 1
        try:
            if mode == "gpu":
                gpu, *gpu_flags = gpu_options[(attempt - 1) % len(gpu_options)]
                smi_line = ""
                try:
                    chk = runner._exec_inline(session, smi_probe, timeout_s=60.0, retries=1)
                    for line in reversed((chk.stdout or "").splitlines()):
                        if line.startswith("SMI:"):
                            smi_line = line[4:].strip()
                            break
                    if smi_line and smi_line != "NO_GPU":
                        _log(f"[gpu reuse] Reusing live session {session}: {smi_line}")
                        provisioned = True
                except Exception:
                    smi_line = ""

                if not provisioned:
                    try:
                        adopted = _adopt_unused_gpu(account, env_script, config_wsl, session, gpu)
                    except Exception as exc:
                        _log(f"[gpu adopt warn] {exc}")
                        adopted = {"adopted": False}
                    if adopted.get("adopted"):
                        _log(f"[gpu adopt] Adopted existing {gpu} endpoint={adopted.get('endpoint')} -> {session}")
                        provisioned = True

                if not provisioned:
                    _log(f"[gpu alloc #{attempt}] Requesting {gpu} session '{session}'...")
                    try:
                        runner._invoke(["new", "-s", session, "--gpu", gpu, *gpu_flags], use_worker_config=True, timeout_s=180.0, check=True)
                        provisioned = True
                    except Exception as new_exc:
                        if "timed out" in str(new_exc).lower():
                            try:
                                adopted2 = _adopt_unused_gpu(account, env_script, config_wsl, session, gpu)
                            except Exception as exc2:
                                _log(f"[gpu post-timeout adopt warn] {exc2}")
                                adopted2 = {"adopted": False}
                            if adopted2.get("adopted"):
                                _log(f"[gpu adopt] Recovered timed-out {gpu} endpoint={adopted2.get('endpoint')} -> {session}")
                                provisioned = True
                            else:
                                raise new_exc
                        else:
                            raise new_exc

                smi_line = ""
                chk = runner._exec_inline(session, smi_probe, timeout_s=60.0, retries=1)
                for line in reversed((chk.stdout or "").splitlines()):
                    if line.startswith("SMI:"):
                        smi_line = line[4:].strip()
                        break

                if gpu_tier in ("l4", "t4"):
                    gpu_ok, gpu_detail = _is_allowed_l4_or_better(smi_line, allow_t4=gpu_tier == "t4")
                else:
                    gpu_ok, gpu_detail = is_approved_gpu(smi_line), smi_line
                if not gpu_ok:
                    _log(f"[SAFETY ABORT] Unapproved GPU '{smi_line}' ({gpu_detail}). Stopping '{session}'!")
                    try:
                        runner.stop_session(session)
                    except Exception:
                        pass
                    provisioned = False
                    raise ColabRunnerError(f"SAFETY ABORT: unapproved GPU {smi_line!r} ({gpu_detail})")
                _log(f"[gpu ready] {gpu_detail}")
            else:
                probe_res = None
                try:
                    probe_res = runner._exec_inline(session, cpu_probe, timeout_s=30.0, retries=0)
                    if "ram_gib=" in (probe_res.stdout or ""):
                        _log(f"[cpu reuse] Reusing live session {session}.")
                        provisioned = True
                    else:
                        probe_res = None
                except Exception:
                    probe_res = None

                want_high_mem = cpu_tier != "standard"
                if probe_res is None:
                    adopt_shape = "HIGH_RAM" if want_high_mem else None
                    try:
                        adopted = _adopt_unused_cpu(account, env_script, config_wsl, session, adopt_shape)
                    except Exception as exc:
                        _log(f"[cpu adopt warn] {exc}")
                        adopted = {"adopted": False}
                    if adopted.get("adopted"):
                        _log(f"[cpu adopt] Adopted CPU endpoint={adopted.get('endpoint')} shape={adopted.get('machine_shape')} -> {session}")
                        provisioned = True
                        probe_res = runner._exec_inline(session, cpu_probe, timeout_s=60.0, retries=1)

                if probe_res is None:
                    if cpu_tier == "standard":
                        _log(f"[cpu alloc #{attempt}] Requesting Standard CPU session '{session}'...")
                        runner._invoke(["new", "-s", session], use_worker_config=True, timeout_s=180.0, check=True)
                    elif cpu_tier == "auto":
                        _log(f"[cpu alloc #{attempt}] Requesting High-RAM CPU session '{session}' (auto-fallback to standard on 503)...")
                        try:
                            runner._invoke(["new", "-s", session, "--high-mem"], use_worker_config=True, timeout_s=180.0, check=True)
                        except Exception as hm_exc:
                            if "503" in str(hm_exc):
                                _log(f"[cpu fallback] --high-mem returned 503 on {account}; falling back to Standard CPU...")
                                runner._invoke(["new", "-s", session], use_worker_config=True, timeout_s=180.0, check=True)
                                want_high_mem = False
                            else:
                                raise
                    else:
                        _log(f"[cpu alloc #{attempt}] Requesting High-RAM CPU session '{session}'...")
                        runner._invoke(["new", "-s", session, "--high-mem"], use_worker_config=True, timeout_s=180.0, check=True)
                    provisioned = True
                    probe_res = runner._exec_inline(session, cpu_probe, timeout_s=60.0, retries=1)

                hw_desc = (probe_res.stdout or "").strip()
                _log(f"[cpu ready] {hw_desc}")
                min_ram = 32.0 if (cpu_tier == "high-mem" or (cpu_tier == "auto" and want_high_mem)) else 10.0
                m_ram = re.search(r"ram_gib=([0-9.]+)", hw_desc)
                if not m_ram or float(m_ram.group(1)) < min_ram:
                    _log(f"[SAFETY ABORT] Expected CPU (>={min_ram:.0f} GiB), got {hw_desc!r}. Stopping '{session}'!")
                    try:
                        runner.stop_session(session)
                    except Exception:
                        pass
                    provisioned = False
                    raise ColabRunnerError(f"SAFETY ABORT: {hw_desc!r}")
            break
        except Exception as exc:
            msg = str(exc)
            wait_s = backoff_seq[min(attempt - 1, len(backoff_seq) - 1)]
            _log(f"[alloc retry #{attempt}] {msg[:240]} (sleeping {wait_s:.0f}s)")
            rem = deadline_mono - time.monotonic()
            if rem <= 10.0:
                raise
            time.sleep(min(wait_s, max(5.0, rem - 5.0)))

    # Ensure dev-only dataset and requested overlay exist (skip 1.9 GB base upload on warm VM reuse!)
    expected_sha = overlay_sha256.strip().lower()
    warm_chk = runner._exec_inline(
        session,
        (
            "import json, pathlib\n"
            f"mp = pathlib.Path({REMOTE_DEV_ONLY_DIR!r}) / 'meta.json'\n"
            "meta_ok = False\n"
            "if mp.is_file():\n"
            "    m = json.loads(mp.read_text(encoding='utf-8'))\n"
            "    meta_ok = (int(m.get('max_moon', 9999)) <= 769 and m.get('contains_holdout', True) is False)\n"
            f"wd = pathlib.Path({remote_work_dir!r})\n"
            "train_ok = (wd / 'scripts' / 'train_g4_wave4.py').is_file()\n"
            "sha_p = wd / '.overlay_sha256'\n"
            f"exp_sha = {expected_sha!r}\n"
            "if not train_ok:\n"
            "    w_ok = False\n"
            "elif sha_p.is_file():\n"
            "    w_ok = (sha_p.read_text(encoding='utf-8').strip().lower() == exp_sha)\n"
            "else:\n"
            f"    w_ok = ({remote_work_dir!r} == {REMOTE_WORK_DIR!r} and exp_sha == {DEFAULT_OVERLAY_SHA256!r})\n"
            "print('WARM_JSON:' + json.dumps({'meta_ok': meta_ok, 'w_ok': w_ok}))\n"
        ),
        timeout_s=45.0,
        retries=2,
    )
    warm_info = _parse_marker_json(warm_chk.stdout, "WARM_JSON:")
    meta_ok = bool(warm_info.get("meta_ok")) or no_panel
    w_ok = bool(warm_info.get("w_ok"))
    if meta_ok and w_ok:
        _log(
            f"[warm reuse] {session} already has verified {REMOTE_DEV_ONLY_DIR} and "
            f"{remote_work_dir} (sha={expected_sha[:12]}); skipped upload."
        )
        return provisioned

    if no_panel:
        rzip = f"{REMOTE_BUNDLE_DIR}/{overlay_zip.name}"
        _upload_in_parts(runner, session, overlay_zip, rzip, expected_sha, 0, _log)
        res = runner._exec_inline(session, _plain_setup(rzip, expected_sha, remote_work_dir), timeout_s=120.0, retries=2)
        if "SETUP_OK" not in (res.stdout or ""):
            raise ColabRunnerError("Plain setup did not emit SETUP_OK")
        runner._exec_inline(session, _mark_work_dir(remote_work_dir, expected_sha), timeout_s=45.0, retries=2)
        return provisioned

    runner.install_headless_drive_shim(session, drive_root_rel=None)
    if not meta_ok:
        # 419 MB lossless DEV-only pack instead of the 1.9 GB bundle; 3 MiB parts survive a slow uplink.
        pack = dev_panel_pack.build(DEFAULT_BASE_BUNDLE)
        worker_lib.RESUMABLE_CHUNK_BYTES = 3 * 1024 * 1024
        worker_lib.RESUMABLE_CHUNK_RETRIES = 20
        _resumable_serialized_upload(runner, session, pack, REMOTE_BUNDLE_DIR, _log, session)
        dec = runner._exec_inline(
            session,
            "from __future__ import annotations\n"
            + inspect.getsource(dev_panel_pack.decode)
            + f"\ndecode({f'{REMOTE_BUNDLE_DIR}/{pack.name}'!r}, {REMOTE_DEV_ONLY_DIR!r})\n",
            timeout_s=420.0,
            retries=1,
        )
        _append_raw(dec.stdout)
        if "DEV_PANEL_OK" not in (dec.stdout or ""):
            raise ColabRunnerError("DEV panel decode did not emit DEV_PANEL_OK")
    else:
        _log(
            f"[warm overlay] {session} already has verified {REMOTE_DEV_ONLY_DIR}; "
            f"skipping 1.9 GB base upload and uploading ONLY {overlay_zip.name} -> {remote_work_dir}."
        )
        runner._exec_inline(
            session,
            f"import pathlib; pathlib.Path({REMOTE_BUNDLE_DIR!r}).mkdir(parents=True, exist_ok=True)",
            timeout_s=30.0,
            retries=1,
        )

    remote_base_zip = f"{REMOTE_BUNDLE_DIR}/{DEFAULT_BASE_BUNDLE.name}"
    remote_overlay_zip = f"{REMOTE_BUNDLE_DIR}/{overlay_zip.name}"
    overlay_wsl = win_to_wsl_path(str(overlay_zip))
    ov_ok = False
    ov_err: Exception | None = None
    if overlay_zip.stat().st_size > 2 * 1024 * 1024:
        _upload_in_parts(runner, session, overlay_zip, remote_overlay_zip, expected_sha, 0, _log)
        ov_ok = True
    for att in range(1, 7):
        if ov_ok:
            break
        try:
            runner._invoke(
                ["upload", "-s", session, overlay_wsl, remote_overlay_zip],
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
        session,
        _build_setup_code(
            remote_base_zip=remote_base_zip,
            remote_overlay_zip=remote_overlay_zip,
            expected_overlay_sha=expected_sha,
            remote_data_dir=REMOTE_DATA_DIR,
            remote_dev_only_dir=REMOTE_DEV_ONLY_DIR,
            remote_work_dir=remote_work_dir,
        ),
        timeout_s=420.0,
        retries=2,
    )
    _append_raw(setup_res.stdout)
    if "SETUP_OK" not in (setup_res.stdout or ""):
        raise ColabRunnerError("Setup did not emit SETUP_OK")
    return provisioned


def _verify_local_outputs(out_dir_local: Path, extra_downloads: list[str] | None = None) -> None:
    zpath = out_dir_local / "raw_outputs.zip"
    if not zpath.is_file() or zpath.stat().st_size == 0:
        raise ValueError(f"Missing or empty {zpath}")
    with zipfile.ZipFile(zpath, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ValueError(f"Bad CRC in {zpath.name}: {bad}")
    rep_path = out_dir_local / "benchmark_report.json"
    if not rep_path.is_file() or rep_path.stat().st_size == 0:
        raise ValueError(f"Missing or empty {rep_path}")
    json.loads(rep_path.read_text(encoding="utf-8"))
    for fname in extra_downloads or []:
        ep = out_dir_local / fname
        if not ep.is_file() or ep.stat().st_size == 0:
            raise ValueError(f"Missing or empty extra download {ep}")
        if ep.suffix.lower() == ".json":
            json.loads(ep.read_text(encoding="utf-8"))


CKPT_NAMES = ("checkpoints.tar", "checkpoints.tar.sha256")


def _verified_ckpt_sha(folder: Path) -> str | None:
    """SHA-256 of a local checkpoint pair, or None when the pair is missing or does not match."""
    tar, pin = (folder / n for n in CKPT_NAMES)
    if not tar.is_file() or not pin.is_file():
        return None
    want = (pin.read_text(encoding="ascii", errors="replace").split() or [""])[0].lower()
    return want if len(want) == 64 and _sha256_file(tar) == want else None


def _push_checkpoint(runner: ColabRunner, session: str, job: dict[str, Any], _log) -> None:
    """Give a new attempt the last verified PC copy (own copy first, then import_from)."""
    remote = str(job["checkpoint_import_dir"])
    runner._exec_inline(
        session,
        f"import pathlib, shutil; p = pathlib.Path({remote!r}); shutil.rmtree(p, ignore_errors=True); p.mkdir(parents=True)",
        timeout_s=45.0, retries=2,
    )
    folders = [Path(str(job["local_out_dir"])) / "checkpoint"]
    if job.get("checkpoint_import_from"):
        folders.append(Path(str(job["checkpoint_import_from"])))
    for folder in folders:
        sha = _verified_ckpt_sha(folder)
        if sha is None:
            continue
        for name in CKPT_NAMES:
            for att in range(1, 7):
                try:
                    runner._invoke(
                        ["upload", "-s", session, win_to_wsl_path(str(folder / name)), f"{remote}/{name}"],
                        use_worker_config=True, timeout_s=300.0, check=True,
                    )
                    break
                except Exception as exc:
                    _log(f"[ckpt upload retry {att}/6] {name}: {str(exc)[:140]}")
                    if att == 6:
                        raise
                    time.sleep(5.0 * att)
        _log(f"[ckpt import] Sent verified checkpoint sha={sha} from {folder}")
        return
    if job.get("checkpoint_import_from"):
        raise ColabRunnerError(f"No verified checkpoint to import for {job['name']}")


def _pull_checkpoint(runner: ColabRunner, session: str, job: dict[str, Any], _log) -> str | None:
    """Copy a new remote checkpoint pair to the PC; replace the old pair only after the hash matches."""
    remote = str(job["checkpoint_export"])
    keep = Path(str(job["local_out_dir"])) / "checkpoint"
    res = runner._exec_inline(
        session,
        f"import json, pathlib; p = pathlib.Path({remote!r}) / {CKPT_NAMES[1]!r}; "
        "print('CKPT_JSON:' + json.dumps({'pin': p.read_text() if p.is_file() else ''}))",
        timeout_s=45.0, retries=0,
    )
    pin = (_parse_marker_json(res.stdout, "CKPT_JSON:").get("pin") or "").split()
    have = _verified_ckpt_sha(keep)
    if not pin or pin[0].lower() == have:
        return have
    new = keep.parent / "checkpoint_new"
    new.mkdir(parents=True, exist_ok=True)
    # One download must end in 360 s, so the tar comes in 4 MiB parts. Good parts survive a retry.
    want = pin[0].lower()
    res = runner._exec_inline(
        session,
        "import hashlib, json, pathlib, shutil\n"
        f"r = pathlib.Path({remote!r}); d = pathlib.Path('/content/ckpt_parts4') / {want!r}\n"
        "if not (d / 'ok.json').is_file():\n"
        "    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True); hs = []\n"
        "    with (r / 'checkpoints.tar').open('rb') as f:\n"
        "        while b := f.read(4 * 1024 * 1024):\n"
        "            (d / f'p{len(hs):04d}').write_bytes(b); hs.append(hashlib.sha256(b).hexdigest())\n"
        "    (d / 'ok.json').write_text(json.dumps(hs))\n"
        "print('PARTS_JSON:' + json.dumps({'h': json.loads((d / 'ok.json').read_text())}))\n",
        timeout_s=120.0, retries=1,
    )
    hashes = _parse_marker_json(res.stdout, "PARTS_JSON:")["h"]
    for i, part_sha in enumerate(hashes):
        lp = new / f"{want[:12]}.p{i:04d}"
        for att in range(1, 10):
            if lp.is_file() and _sha256_file(lp) == part_sha:
                break
            try:
                runner._invoke(
                    ["download", "-s", session, f"/content/ckpt_parts4/{want}/p{i:04d}", win_to_wsl_path(str(lp))],
                    use_worker_config=True, timeout_s=150.0, check=True,
                )
            except Exception as exc:
                _log(f"[ckpt part retry {att}/9] {i + 1}/{len(hashes)}: {str(exc)[:120]}")
                time.sleep(5.0)
    with (new / CKPT_NAMES[0]).open("wb") as fh:
        for i in range(len(hashes)):
            fh.write((new / f"{want[:12]}.p{i:04d}").read_bytes())
    (new / CKPT_NAMES[1]).write_text(f"{want}  {CKPT_NAMES[0]}\n", encoding="ascii")
    sha = _verified_ckpt_sha(new)
    if sha is None:
        raise ColabRunnerError("checkpoint pair does not match yet; kept the old copy")
    keep.mkdir(parents=True, exist_ok=True)
    for name in CKPT_NAMES:
        (new / name).replace(keep / name)
    for old in new.glob("*.p[0-9]*"):
        old.unlink()
    _log(f"[ckpt ok] {job['name']} sha={sha} ({(keep / CKPT_NAMES[0]).stat().st_size:,} bytes) verified on the PC")
    return sha


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", choices=("xscripts5", "anwar"), default="xscripts5")
    parser.add_argument("--mode", choices=("gpu", "cpu"), required=True)
    parser.add_argument("--gpu-tier", choices=("l4", "g4"), default="g4")
    parser.add_argument("--cpu-tier", choices=("high-mem", "standard", "auto"), default="auto")
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--queue-file", type=Path, required=True)
    parser.add_argument("--log-name", required=True)
    parser.add_argument("--worker-id", type=int, required=True)
    args = parser.parse_args()

    if not DEFAULT_BASE_BUNDLE.is_file():
        raise FileNotFoundError(f"Base bundle not found: {DEFAULT_BASE_BUNDLE}")
    if not DEFAULT_OVERLAY_ZIP.is_file():
        raise FileNotFoundError(f"Overlay zip not found: {DEFAULT_OVERLAY_ZIP}")
    actual_sha = _sha256_file(DEFAULT_OVERLAY_ZIP)
    if actual_sha != DEFAULT_OVERLAY_SHA256:
        raise ValueError(f"Overlay SHA mismatch: {actual_sha} != {DEFAULT_OVERLAY_SHA256}")
    if not args.queue_file.is_file():
        raise FileNotFoundError(f"Queue file not found: {args.queue_file}")

    env_script, config_wsl = _assert_account_config(args.account, args.config_name)
    job_log = DEFAULT_LOGS_DIR / f"{args.log_name}.log"
    job_log.parent.mkdir(parents=True, exist_ok=True)
    if job_log.exists() and job_log.stat().st_size > 0:
        with job_log.open("a", encoding="utf-8") as fh:
            fh.write("\n" + "=" * 72 + "\n")
    else:
        job_log.write_text("", encoding="utf-8")
    _log, _append_raw = _make_logger(job_log)

    q_init = _load_queue(args.queue_file)
    max_hours = float(q_init.get("max_hours", 12.0))
    cu_cap = float(q_init.get("cu_cap", 150.0 if args.mode == "gpu" else 30.0))
    t0 = time.monotonic()
    deadline_mono = t0 + (max_hours * 3600.0)

    runner = ColabRunner(
        worker_id=args.worker_id,
        command_runner=make_wsl_runner(env_script),
        logs_dir=DEFAULT_LOGS_DIR,
        config_path_override=config_wsl,
    )

    try:
        st0 = _account_state(args.account, env_script)
        start_balance = float(st0["balance"])
    except Exception as exc:
        _log(f"[warn] Initial account_state failed: {exc}")
        start_balance = -1.0

    _log(
        f"[start] account={args.account} mode={args.mode} session={args.session} "
        f"config={args.config_name} max_hours={max_hours} cu_cap={cu_cap} "
        f"start_balance={start_balance:.2f} queue={args.queue_file}"
    )

    provisioned = False
    try:
        while True:
            elapsed_h = (time.monotonic() - t0) / 3600.0
            if time.monotonic() >= deadline_mono:
                _log(f"[STOP] Reached max_hours={max_hours:.2f} (elapsed={elapsed_h:.2f}h).")
                break

            if start_balance > 0.0:
                try:
                    cur_st = _account_state(args.account, env_script)
                    spent = max(0.0, start_balance - float(cur_st["balance"]))
                    if spent >= cu_cap:
                        _log(f"[STOP] Reached cu_cap={cu_cap:.2f} (spent~={spent:.2f}, balance={cur_st['balance']:.2f}).")
                        break
                except Exception as exc:
                    _log(f"[warn] account_state check failed: {exc}")

            q_data = _load_queue(args.queue_file)
            jobs = q_data.get("jobs", [])
            next_idx: int | None = None
            for i, j in enumerate(jobs):
                if j.get("status") in ("pending", "running"):
                    next_idx = i
                    break
            if next_idx is None:
                _log("[COMPLETE] All jobs in queue are done/failed. Shutting down session cleanly.")
                break

            job = jobs[next_idx]
            j_name = str(job["name"])
            j_out_remote = str(job["remote_out_dir"])
            j_out_local = Path(str(job["local_out_dir"]))
            j_overlay_zip = Path(str(job.get("overlay_zip") or DEFAULT_OVERLAY_ZIP))
            j_overlay_sha = str(job.get("overlay_sha256") or DEFAULT_OVERLAY_SHA256).strip().lower()
            j_remote_work_dir = str(job.get("remote_work_dir") or REMOTE_WORK_DIR)
            j_out_local.mkdir(parents=True, exist_ok=True)
            j_attempts = int(job.get("attempts", 0))
            needs = job.get("needs_done")
            if needs and not any(x["name"] == needs and x.get("status") == "done" for x in jobs):
                job["status"], job["last_error"] = "failed", f"Prerequisite {needs} is not done"
                _save_queue_atomic(args.queue_file, q_data)
                _log(f"[JOB SKIP] {j_name}: prerequisite {needs} is not done; marked failed.")
                continue
            if j_attempts >= MAX_JOB_ATTEMPTS:
                job["status"] = "failed"
                job["finished_at"] = _utc_now()
                job["last_error"] = job.get("last_error") or "Exceeded max attempts"
                _save_queue_atomic(args.queue_file, q_data)
                _log(f"[JOB SKIP] {j_name} already at {j_attempts} attempts; marked failed.")
                continue

            job["status"] = "running"
            job["started_at"] = _utc_now()
            job["attempts"] = j_attempts + 1
            _save_queue_atomic(args.queue_file, q_data)
            _log(
                f"\n[JOB START] {j_name} (attempt {job['attempts']}/{MAX_JOB_ATTEMPTS}) "
                f"cadence={job.get('cadence', 'custom')} win={job.get('window', 0)} seeds={job.get('n_seeds', 0)} "
                f"epochs={job.get('epochs', 0)} cuda={bool(job.get('cuda', False))} work_dir={j_remote_work_dir} "
                f"overlay={j_overlay_zip.name} elapsed={elapsed_h:.2f}h"
            )

            launch_tried = False
            try:
                if not j_overlay_zip.is_file():
                    raise FileNotFoundError(f"Job overlay zip not found: {j_overlay_zip}")
                local_ov_sha = _sha256_file(j_overlay_zip)
                if local_ov_sha != j_overlay_sha:
                    raise ValueError(
                        f"Job overlay SHA mismatch for {j_overlay_zip.name}: {local_ov_sha} != {j_overlay_sha}"
                    )
                job_gpu_tier = str(job.get("gpu_tier") or args.gpu_tier).strip().lower()
                if job_gpu_tier not in ("t4", "l4", "g4"):
                    raise ValueError(f"Invalid gpu_tier {job_gpu_tier!r} on {j_name}")
                provisioned = _ensure_vm_ready(
                    runner,
                    account=args.account,
                    env_script=env_script,
                    config_wsl=config_wsl,
                    session=args.session,
                    mode=args.mode,
                    gpu_tier=job_gpu_tier,
                    cpu_tier=args.cpu_tier,
                    overlay_zip=j_overlay_zip,
                    overlay_sha256=j_overlay_sha,
                    remote_work_dir=j_remote_work_dir,
                    no_panel=bool(job.get("no_panel")),
                    deadline_mono=deadline_mono,
                    _log=_log,
                    _append_raw=_append_raw,
                )

                reattach_code = (
                    "import json, pathlib\n"
                    f"od = pathlib.Path({j_out_remote!r})\n"
                    "rc_p, pid_p = od / 'train.rc', od / 'train.pid'\n"
                    "res = {'state': 'none', 'pid': None, 'rc': None}\n"
                    "if rc_p.is_file():\n"
                    "    txt = rc_p.read_text(encoding='utf-8', errors='replace').strip()\n"
                    "    if txt.lstrip('-').isdigit():\n"
                    "        res['rc'] = int(txt)\n"
                    "        res['state'] = 'done' if res['rc'] == 0 else 'failed_rc'\n"
                    "if res['state'] == 'none' and pid_p.is_file():\n"
                    "    pt = pid_p.read_text(encoding='utf-8', errors='replace').strip()\n"
                    "    if pt.isdigit():\n"
                    "        pid = int(pt)\n"
                    "        st_p = pathlib.Path(f'/proc/{pid}/status')\n"
                    "        if st_p.is_file() and 'State:\\tZ' not in st_p.read_text(encoding='utf-8', errors='replace'):\n"
                    "            res['state'] = 'running'\n"
                    "            res['pid'] = pid\n"
                    "print('REATTACH_JSON:' + json.dumps(res))\n"
                )
                reattach = {"state": "none", "pid": None, "rc": None}
                # A resume_only job (set by resume_workers.py) must never launch a second time.
                resume_only = bool(job.get("resume_only"))
                for ra_try in range(20 if resume_only else 1):
                    try:
                        ra_res = runner._exec_inline(args.session, reattach_code, timeout_s=45.0, retries=2)
                        reattach = _parse_marker_json(ra_res.stdout, "REATTACH_JSON:")
                        break
                    except Exception as exc:
                        _log(f"[reattach warn] {j_name}: {exc}")
                        if resume_only:
                            time.sleep(30.0)

                pid: int | None = None
                final_rc: int | None = None
                launch_tried = reattach.get("state") != "none"
                if reattach.get("state") == "done" and reattach.get("rc") == 0:
                    _log(f"[reattach] {j_name} already finished with rc=0; skipping directly to download!")
                    final_rc = 0
                elif reattach.get("state") == "running" and reattach.get("pid") is not None:
                    pid = int(reattach["pid"])
                    _log(f"[reattach] Re-attaching to live remote pid={pid} for {j_name}!")
                elif resume_only:
                    launch_tried = True
                    raise ColabRunnerError("No live process to re-attach to; this job has no retry left")
                else:
                    if job.get("checkpoint_import_dir"):
                        _push_checkpoint(runner, args.session, job, _log)
                    launch_tried = True
                    _log(f"[JOB LAUNCHING] {j_name}")
                    launch_res = runner._exec_inline(
                        args.session,
                        _build_launch_code(
                            remote_work_dir=j_remote_work_dir,
                            remote_data_dir=REMOTE_DEV_ONLY_DIR,
                            remote_out_dir=j_out_remote,
                            families=str(job.get("families", "")),
                            cadence=str(job.get("cadence", "")),
                            window=int(job.get("window", 0)),
                            epochs=int(job.get("epochs", 0)),
                            n_seeds=int(job.get("n_seeds", 1)),
                            threads=int(job.get("threads", 8)),
                            use_cuda=bool(job.get("cuda", False)),
                            custom_cmd=job.get("custom_cmd"),
                        ),
                        timeout_s=90.0,
                        retries=2,
                    )
                    _append_raw(launch_res.stdout)
                    pid = _parse_launched_pid(launch_res.stdout)
                    _log(f"[JOB LAUNCHED] {j_name} pid={pid}")

                offset = 0
                consecutive_errors = 0
                poll_count = 0
                include_gpu = args.mode == "gpu"

                while final_rc is None:
                    if time.monotonic() >= deadline_mono:
                        raise ColabRunnerError(f"Reached max_hours={max_hours} during {j_name}")
                    try:
                        poll_res = runner._exec_inline(
                            args.session,
                            _build_poll_code(j_out_remote, pid, offset, include_gpu),
                            timeout_s=45.0,
                            retries=0,
                        )
                        info = _parse_marker_json(poll_res.stdout, "POLL_JSON:")
                        consecutive_errors = 0
                        poll_count += 1
                    except Exception as exc:
                        consecutive_errors += 1
                        _log(f"[poll warn {consecutive_errors}/{MAX_CONSECUTIVE_POLL_ERRORS}] {j_name}: {str(exc)[:180]}")
                        if consecutive_errors >= MAX_CONSECUTIVE_POLL_ERRORS:
                            raise ColabRunnerError(f"Poll disconnected during {j_name}: {exc}") from exc
                        time.sleep(POLL_INTERVAL_S)
                        continue

                    offset = int(info["offset"])
                    total_size = int(info["total_size"])
                    if info.get("chunk"):
                        _append_raw(info["chunk"])
                    rc = info.get("rc")
                    alive = bool(info.get("alive"))
                    if poll_count == 1 or poll_count % 6 == 0 or rc is not None or not alive:
                        em = (time.monotonic() - t0) / 60.0
                        extra = f"gpu={info.get('gpu')}" if include_gpu else f"load1={info.get('load1')}"
                        _log(
                            f"[status] {j_name} pid={pid} alive={alive} rc={rc} "
                            f"log={offset}/{total_size}B {extra} mem_avail={info.get('mem_avail_gib')}GiB elapsed={em:.1f}m"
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
                            args.session,
                            _build_poll_code(j_out_remote, pid, offset, include_gpu),
                            timeout_s=45.0,
                            retries=1,
                        )
                        info2 = _parse_marker_json(chk2.stdout, "POLL_JSON:")
                        offset = int(info2["offset"])
                        if info2.get("chunk"):
                            _append_raw(info2["chunk"])
                        if info2.get("rc") is not None:
                            final_rc = int(info2["rc"])
                            break
                        raise ColabRunnerError(f"PID {pid} exited without train.rc during {j_name}")
                    if offset < total_size:
                        continue
                    if job.get("checkpoint_export") and poll_count % 4 == 0:
                        try:
                            _pull_checkpoint(runner, args.session, job, _log)
                        except Exception as exc:
                            _log(f"[ckpt warn] {j_name}: {str(exc)[:180]}")
                    time.sleep(POLL_INTERVAL_S)

                if final_rc != 0:
                    raise ColabRunnerError(f"job command rc={final_rc} on {j_name}")

                extra_dls = [str(x) for x in (job.get("extra_downloads") or []) if str(x).strip()]
                dl_pairs = [
                    (f"{j_out_remote}/benchmark_report.json", j_out_local / "benchmark_report.json"),
                    (f"{j_out_remote}/raw_outputs.zip", j_out_local / "raw_outputs.zip"),
                    (f"{j_out_remote}/train.log", j_out_local / "train.log"),
                ] + [(f"{j_out_remote}/{fn}", j_out_local / fn) for fn in extra_dls]
                for rp, lp in dl_pairs:
                    _download_file_with_retries(args.account, env_script, runner, config_wsl, args.session, rp, lp, _log)

                _verify_local_outputs(j_out_local, extra_downloads=extra_dls)
                if job.get("checkpoint_export"):
                    for att in range(1, 6):
                        try:
                            if _pull_checkpoint(runner, args.session, job, _log) is None:
                                raise ColabRunnerError("no final checkpoint pair")
                            break
                        except Exception as exc:
                            _log(f"[ckpt final retry {att}/5] {str(exc)[:180]}")
                            if att == 5:
                                raise
                            time.sleep(15.0)

                q_done = _load_queue(args.queue_file)
                q_done["jobs"][next_idx]["status"] = "done"
                q_done["jobs"][next_idx]["finished_at"] = _utc_now()
                q_done["jobs"][next_idx].pop("last_error", None)
                _save_queue_atomic(args.queue_file, q_done)
                _log(f"[JOB DONE] {j_name} -> CRC & JSON verified at {j_out_local}")

            except Exception as exc:
                err_txt = f"{type(exc).__name__}: {str(exc)[:300]}"
                _log(f"[JOB ERROR] {j_name}: {err_txt}")
                q_err = _load_queue(args.queue_file)
                cur_j = q_err["jobs"][next_idx]
                cur_j["last_error"] = err_txt
                # A setup error (for example a network timeout) must not use up a training attempt.
                setup_errors = int(cur_j.get("setup_errors", 0))
                if not launch_tried and setup_errors < MAX_SETUP_ERRORS:
                    cur_j["setup_errors"] = setup_errors + 1
                    cur_j["attempts"] = max(0, int(cur_j.get("attempts", 1)) - 1)
                    _log(f"[setup error] {j_name} did not launch ({setup_errors + 1}/{MAX_SETUP_ERRORS}); attempt not counted.")
                if int(cur_j.get("attempts", 1)) < MAX_JOB_ATTEMPTS and time.monotonic() < deadline_mono:
                    cur_j["status"] = "pending"
                    _save_queue_atomic(args.queue_file, q_err)
                    _log(f"[JOB RETRY] {j_name} returned to pending (attempt {cur_j['attempts']}/{MAX_JOB_ATTEMPTS}).")
                    if "disconnected" in err_txt.lower() or "without train.rc" in err_txt.lower() or "session" in err_txt.lower():
                        try:
                            runner.stop_session(args.session)
                        except Exception:
                            pass
                        provisioned = False
                    time.sleep(30.0)
                else:
                    cur_j["status"] = "failed"
                    cur_j["finished_at"] = _utc_now()
                    _save_queue_atomic(args.queue_file, q_err)
                    _log(f"[JOB FAILED] {j_name} permanently marked failed.")
        return 0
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
