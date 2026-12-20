"""Idempotent, Wi-Fi-blip-proof remote-nohup Colab GPU wrapper for DataCrunch #2 Round 51 Wave 4.

Runs inside Worker 1's Colab Big-GPU session (H100 80GB or G4 96GB Blackwell) via
``colab exec``. Parameterized by environment variables so Job 1 (``dc2_r51_w4a_gpu_fixed``)
and Job 2 (``dc2_r51_w4b_gpu_wf13``) share one verified driver and reuse ``/content/dc2_data``
without a second 1.8 GB upload.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

EXPECTED_OVERLAY_SHA256 = "6021b8e109deb4cab6df1631b6b38eaea5f60937f75311d3fa29b69ca3064dae"
OVERLAY_ZIP_NAME = "datacrunch2_top1_r51_w4a.zip"
BASE_DATA_ZIP_NAME = "datacrunch2_top1_gpu3.zip"

DATA_DIR = Path("/content/dc2_data")
WORK_DIR = Path("/content/dc2_r51_w4_work")
REQUIRED_DATA_FILES = (
    "X_uint8.npy",
    "y_f32.npy",
    "moons_i32.npy",
    "ids_i32.npy",
    "meta.json",
)

POLL_SECONDS = 5.0
HEARTBEAT_SECONDS = 60.0
READ_CHUNK_BYTES = 65536


def _log(msg: str) -> None:
    print(msg, flush=True)


def _cfg() -> dict[str, str]:
    job_name = os.environ["DC2_W4_JOB_NAME"].strip()
    out_dir = os.environ["DC2_W4_OUT_DIR"].strip()
    families = os.environ["DC2_W4_FAMILIES"].strip()
    cadence = os.environ["DC2_W4_CADENCE"].strip()
    window = os.environ.get("DC2_W4_WINDOW", "0").strip()
    epochs = os.environ.get("DC2_W4_EPOCHS", "10").strip()
    n_seeds = os.environ.get("DC2_W4_SEEDS", "3").strip()
    threads = os.environ.get("DC2_W4_THREADS", "8").strip()
    expected_sha = os.environ.get("DC2_W4_OVERLAY_SHA256", EXPECTED_OVERLAY_SHA256).strip().lower()
    return {
        "job_name": job_name,
        "out_dir": out_dir,
        "families": families,
        "cadence": cadence,
        "window": window,
        "epochs": epochs,
        "n_seeds": n_seeds,
        "threads": threads,
        "expected_sha": expected_sha,
    }


def _verify_and_print_gpu() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("ABORT: CUDA GPU is required for Round 51 Wave 4 GPU jobs.")
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    _log(f"[gpu] {name} | cc={major}.{minor} | vram={total_gb:.1f} GiB")
    if major < 8:
        raise RuntimeError(f"ABORT: Need SM>=8 GPU (H100/G4/A100) for BF16+TF32, got cc={major}.{minor}")
    gc.collect()
    torch.cuda.empty_cache()


def _data_ready() -> bool:
    if not (DATA_DIR / ".verified_uint8_ok").is_file():
        return False
    return all((DATA_DIR / f).is_file() and (DATA_DIR / f).stat().st_size > 0 for f in REQUIRED_DATA_FILES)


def _find_base_data_zip(job_name: str) -> Path | None:
    candidates = [
        Path(f"/content/jobs/{job_name}/{BASE_DATA_ZIP_NAME}"),
        Path(f"/content/jobs/dc2_r51_w4a_gpu_fixed/{BASE_DATA_ZIP_NAME}"),
        Path(f"/content/{BASE_DATA_ZIP_NAME}"),
    ]
    for p in candidates:
        if p.is_file() and p.stat().st_size > 1_000_000_000:
            return p
    return None


def _ensure_data(job_name: str) -> None:
    if _data_ready():
        _log(f"[data] Reusing verified DEV uint8 panel at {DATA_DIR}")
        return

    # Also check if any prior dc2 workspace on the same VM already holds verified data.
    for prior_dir in (
        Path("/content/dc2_gpu1/data"),
        Path("/content/dc2_gpu2/data"),
        Path("/content/dc2_gpu3/data"),
    ):
        if all((prior_dir / f).is_file() and (prior_dir / f).stat().st_size > 0 for f in REQUIRED_DATA_FILES):
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            for f in REQUIRED_DATA_FILES:
                dst = DATA_DIR / f
                if not dst.exists():
                    shutil.copy2(prior_dir / f, dst)
            (DATA_DIR / ".verified_uint8_ok").write_text("reused_prior", encoding="utf-8")
            _log(f"[data] Reused DEV uint8 panel from {prior_dir} -> {DATA_DIR}")
            return

    base_zip = _find_base_data_zip(job_name)
    if base_zip is None:
        raise FileNotFoundError(
            f"Missing base uint8 data at {DATA_DIR} and no {BASE_DATA_ZIP_NAME} found under /content/jobs/."
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(base_zip, "r") as zf:
        manifest = json.loads(zf.read("bundle_manifest.json")) if "bundle_manifest.json" in zf.namelist() else {}
        extracted = 0
        for rel in sorted(zf.namelist()):
            if not rel.startswith("data/") or rel.endswith("/"):
                continue
            fname = Path(rel).name
            dst = (DATA_DIR / fname).resolve()
            if not dst.is_relative_to(DATA_DIR.resolve()):
                raise ValueError(f"Unsafe path in base zip: {rel}")
            with zf.open(rel) as src, dst.open("wb") as out:
                shutil.copyfileobj(src, out)
            if rel in manifest:
                with dst.open("rb") as chk:
                    actual = hashlib.file_digest(chk, "sha256").hexdigest()
                if actual != manifest[rel]:
                    raise ValueError(f"Base data SHA-256 mismatch for {rel}: {actual} != {manifest[rel]}")
            extracted += 1

    for f in REQUIRED_DATA_FILES:
        p = DATA_DIR / f
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Required data file missing after extract: {p}")
    (DATA_DIR / ".verified_uint8_ok").write_text("ok", encoding="utf-8")
    _log(f"[data] Extracted and SHA-256 verified {extracted} data files to {DATA_DIR}")


def _extract_verified_overlay(job_name: str, expected_sha: str) -> None:
    overlay_zip = Path(f"/content/jobs/{job_name}/{OVERLAY_ZIP_NAME}")
    if not overlay_zip.is_file():
        raise FileNotFoundError(f"Missing Round 51 Wave 4 overlay zip: {overlay_zip}")
    with overlay_zip.open("rb") as fh:
        actual_sha = hashlib.file_digest(fh, "sha256").hexdigest().lower()
    if actual_sha != expected_sha:
        raise ValueError(f"Overlay SHA-256 mismatch: {actual_sha} != {expected_sha}")

    marker = WORK_DIR / ".overlay_sha256"
    if marker.is_file() and marker.read_text(encoding="utf-8").strip().lower() == actual_sha:
        _log(f"[overlay] Verified SHA-256={actual_sha[:16]}... already extracted at {WORK_DIR}")
        return

    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(overlay_zip, "r") as zf:
        work_resolved = WORK_DIR.resolve()
        for nm in zf.namelist():
            if nm.endswith("/"):
                continue
            target = (WORK_DIR / nm).resolve()
            if not target.is_relative_to(work_resolved):
                raise ValueError(f"Unsafe path in overlay zip: {nm}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(nm) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    marker.write_text(actual_sha, encoding="utf-8")
    _log(f"[overlay] Verified SHA-256={actual_sha} and extracted to {WORK_DIR}")


def _ensure_dependencies() -> None:
    to_install: list[str] = []

    try:
        tabm_ver = importlib.metadata.version("tabm")
    except importlib.metadata.PackageNotFoundError:
        tabm_ver = None
    if tabm_ver != "0.0.3":
        to_install.append("tabm==0.0.3")

    try:
        xgb_ver = importlib.metadata.version("xgboost")
        xgb_major = int(xgb_ver.split(".", 1)[0])
    except Exception:
        xgb_major = 0
    if xgb_major < 2:
        to_install.append("xgboost>=2.0")

    checks = [
        ("rtdl_num_embeddings", "rtdl_num_embeddings"),
        ("catboost", "catboost"),
        ("lightgbm", "lightgbm"),
        ("threadpoolctl", "threadpoolctl"),
        ("scipy", "scipy"),
        ("sklearn", "scikit-learn"),
        ("torch", "torch"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
    ]
    for mod_name, pip_name in checks:
        if importlib.util.find_spec(mod_name) is None:
            to_install.append(pip_name)

    if to_install:
        _log(f"[pip] Installing missing/pinned packages: {to_install}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *to_install], check=True)
    else:
        _log("[pip] All required Wave 4 GPU packages already present (tabm==0.0.3, xgboost>=2.0).")


def _verify_outputs(out_dir: Path) -> dict:
    out_zip = out_dir / "raw_outputs.zip"
    report_path = out_dir / "benchmark_report.json"
    if not out_zip.is_file() or not report_path.is_file():
        raise FileNotFoundError(f"Expected outputs missing under {out_dir}")
    with zipfile.ZipFile(out_zip, "r") as zf:
        bad = zf.testzip()
        entries = len(zf.namelist())
    if bad is not None:
        raise ValueError(f"raw_outputs.zip CRC check failed at {bad}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        "out_dir": str(out_dir),
        "out_zip_bytes": out_zip.stat().st_size,
        "zip_entries": entries,
        "report_bytes": report_path.stat().st_size,
        "families_count": len(report.get("families", {})) if isinstance(report.get("families"), dict) else None,
    }


def _outputs_already_complete(out_dir: Path) -> bool:
    rc_path = out_dir / "train.rc"
    if not rc_path.is_file():
        return False
    if rc_path.read_text(encoding="utf-8", errors="replace").strip() != "0":
        return False
    try:
        summary = _verify_outputs(out_dir)
    except Exception:
        return False
    _log("[resume] Remote nohup training already completed cleanly.")
    _log("SUMMARY_JSON:" + json.dumps(summary))
    return True


def _running_pid(out_dir: Path) -> int | None:
    pid_path = out_dir / "train.pid"
    if not pid_path.is_file():
        return None
    raw = pid_path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw.isdigit():
        return None
    pid = int(raw)
    return pid if Path(f"/proc/{pid}").exists() else None


def _launch_nohup(cfg: dict[str, str], out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("train.rc", "train.pid", "run.sh"):
        p = out_dir / stale
        if p.exists():
            p.unlink()

    threads = cfg["threads"]
    cmd_args = [
        "python3",
        "scripts/train_g4_wave4.py",
        "--data-dir",
        str(DATA_DIR),
        "--out-dir",
        str(out_dir),
        "--families",
        cfg["families"],
        "--cadence",
        cfg["cadence"],
        "--window",
        cfg["window"],
        "--cuda",
        "--epochs",
        cfg["epochs"],
        "--n-seeds",
        cfg["n_seeds"],
        "--threads",
        threads,
        "--resume",
    ]
    cmd_line = " ".join(shlex.quote(a) for a in cmd_args)
    run_sh = out_dir / "run.sh"
    run_sh.write_text(
        f"""#!/usr/bin/env bash
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS={threads}
export OPENBLAS_NUM_THREADS={threads}
export MKL_NUM_THREADS={threads}
export BLIS_NUM_THREADS={threads}
export PYTHONUNBUFFERED=1
cd {shlex.quote(str(WORK_DIR))}
{cmd_line}
rc=$?
echo "$rc" > {shlex.quote(str(out_dir / "train.rc"))}
exit "$rc"
""",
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
    _log(f"[nohup] Launched detached {cfg['job_name']} pid={proc.pid}")
    return proc.pid


def _gpu_heartbeat_line() -> str:
    smi = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    return smi.stdout.strip().splitlines()[0] if smi.returncode == 0 and smi.stdout.strip() else "n/a"


def _tail_until_done(out_dir: Path, pid: int, start_from_zero: bool) -> int:
    log_path = out_dir / "train.log"
    rc_path = out_dir / "train.rc"
    offset = 0
    if not start_from_zero and log_path.is_file():
        offset = max(0, log_path.stat().st_size - 16384)
    last_emit = time.monotonic()

    while True:
        emitted = False
        if log_path.is_file():
            total = log_path.stat().st_size
            if total > offset:
                with log_path.open("rb") as fh:
                    fh.seek(offset)
                    data = fh.read(READ_CHUNK_BYTES)
                    offset += len(data)
                text = data.decode("utf-8", errors="replace")
                sys.stdout.write(text)
                if not text.endswith("\n"):
                    sys.stdout.write("\n")
                sys.stdout.flush()
                emitted = True
                last_emit = time.monotonic()

        if rc_path.is_file():
            if log_path.is_file() and log_path.stat().st_size > offset:
                continue
            raw_rc = rc_path.read_text(encoding="utf-8", errors="replace").strip()
            rc = int(raw_rc) if raw_rc.lstrip("-").isdigit() else -1
            if rc != 0:
                raise RuntimeError(f"train_g4_wave4.py failed with rc={rc}")
            return rc

        if not Path(f"/proc/{pid}").exists():
            time.sleep(2.0)
            if rc_path.is_file():
                continue
            raise RuntimeError(f"Remote nohup pid={pid} exited without writing train.rc")

        if not emitted and (time.monotonic() - last_emit) >= HEARTBEAT_SECONDS:
            try:
                gpu_stat = _gpu_heartbeat_line()
            except Exception as exc:
                gpu_stat = f"err={exc}"
            _log(f"[heartbeat] pid={pid} log={offset}B gpu={gpu_stat}")
            last_emit = time.monotonic()

        if log_path.is_file() and log_path.stat().st_size > offset:
            continue
        time.sleep(POLL_SECONDS)


def main() -> int:
    cfg = _cfg()
    out_dir = Path(cfg["out_dir"])
    _verify_and_print_gpu()
    if _outputs_already_complete(out_dir):
        return 0

    existing_pid = _running_pid(out_dir)
    if existing_pid is not None:
        _log(f"[resume] Reattaching to running remote nohup pid={existing_pid}...")
        _tail_until_done(out_dir, existing_pid, start_from_zero=False)
    else:
        _ensure_data(cfg["job_name"])
        _extract_verified_overlay(cfg["job_name"], cfg["expected_sha"])
        _ensure_dependencies()
        pid = _launch_nohup(cfg, out_dir)
        _tail_until_done(out_dir, pid, start_from_zero=True)

    summary = _verify_outputs(out_dir)
    _log("SUMMARY_JSON:" + json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
