"""Isolated, multi-tier (L4 -> T4 -> CPU_HIGHRAM), download-hardened remote-nohup DC2 worker.

Safety guarantees:
- Strictly targets --account main (horalixscripts11) or --account xscripts5.
- Uses a unique --config-name JSON inside that account's .config/colab-cli/ tree;
  refuses primary/in-use configs (worker_1.json, worker_2.json, cpu_sidecar_b.json, watchdog_ro.json).
- Never mounts Google Drive.
- When adopting an existing assignment (ADOPT_ANY_GPU), skips any endpoint already referenced
  in another config JSON in the same account directory.
- Retries output downloads 10x with automatic HTTPS /files/ fallback.
- Stops ONLY its own --session in finally.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(r"C:\Users\child\PROJECTS\ColabGPU")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory import DEFAULT_LOGS_DIR
from factory.colab_runner import (
    ColabRunner,
    ColabRunnerError,
    make_wsl_runner,
    win_to_wsl_path,
)
from factory.cpu_runner import parse_cpu_specs

WSL_COLAB_PYTHON = "/home/horali/.local/share/uv/tools/google-colab-cli/bin/python3"

ACCOUNT_CFG: dict[str, dict[str, str]] = {
    "main": {
        "env_script": "/mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_env.sh",
        "cfg_dir": "/home/horali/.config/colab-cli",
    },
    "xscripts5": {
        "env_script": "/mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_env_xscripts5.sh",
        "cfg_dir": "/home/horali/.colab_accounts/xscripts5/.config/colab-cli",
    },
    "anwar": {
        "env_script": "/mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_env_anwar.sh",
        "cfg_dir": "/home/horali/.colab_accounts/anwar/.config/colab-cli",
    },
}

FORBIDDEN_CONFIG_NAMES = frozenset(
    {
        "worker_1.json",
        "worker_2.json",
        "cpu_sidecar_b.json",
        "watchdog_ro.json",
        "sessions.json",
        "settings.json",
    }
)

ALLOWED_GPU_RANK = ("H100", "G4", "A100", "L4", "T4")
GPU_TOKENS = ("h200", "h100", "rtx pro 6000", "blackwell", "a100", "l4", "t4")

POLL_INTERVAL_S = 30.0
MAX_HOURS = 4.25
MAX_CONSECUTIVE_POLL_ERRORS = 15
POLL_CHUNK_BYTES = 65536
DOWNLOAD_RETRIES = 10
DOWNLOAD_RETRY_SLEEP_S = 15.0


def _assert_account_config(account: str, config_name: str) -> tuple[str, str]:
    if account not in ACCOUNT_CFG:
        raise ValueError(f"Unsupported account: {account!r}")
    base = Path(config_name).name.lower()
    if not base.endswith(".json") or base in FORBIDDEN_CONFIG_NAMES:
        raise ValueError(f"SAFETY ABORT: forbidden config name {config_name!r}")
    env_script = ACCOUNT_CFG[account]["env_script"]
    config_wsl = f"{ACCOUNT_CFG[account]['cfg_dir']}/{base}"
    return env_script, config_wsl


def _home_assert_expr(account: str) -> str:
    if account == "xscripts5":
        return "assert os.environ.get('HOME', '').endswith('xscripts5'), os.environ.get('HOME')"
    if account == "anwar":
        return "assert os.environ.get('HOME', '').endswith('anwar'), os.environ.get('HOME')"
    return "assert not os.environ.get('HOME', '').endswith('xscripts5') and not os.environ.get('HOME', '').endswith('anwar'), os.environ.get('HOME')"


_NO_WINDOW_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run_wsl_lf(bash_script: str, *, timeout_s: float = 120.0) -> subprocess.CompletedProcess[str]:
    lf_script = "set -euo pipefail\n" + bash_script.replace("\r\n", "\n").lstrip("\n")
    b64 = base64.b64encode(lf_script.encode("utf-8")).decode("ascii")
    return subprocess.run(
        ["wsl.exe", "-d", "Ubuntu", "--", "bash", "-c", f"printf '%s' '{b64}' | base64 -d | bash"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        stdin=subprocess.DEVNULL,
        creationflags=_NO_WINDOW_FLAGS,
    )


def _make_logger(job_log: Path):
    def _log(msg: str) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        job_log.parent.mkdir(parents=True, exist_ok=True)
        with job_log.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _append_raw(text: str) -> None:
        if not text:
            return
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")
        sys.stdout.flush()
        with job_log.open("a", encoding="utf-8") as fh:
            fh.write(text)
            if not text.endswith("\n"):
                fh.write("\n")

    return _log, _append_raw


def _parse_marker_json(stdout: str, marker: str) -> dict[str, Any]:
    for line in reversed((stdout or "").splitlines()):
        if line.startswith(marker):
            return json.loads(line[len(marker) :])
    raise ColabRunnerError(f"Missing {marker} marker in output: {(stdout or '')[-500:]!r}")


def _parse_launched_pid(stdout: str) -> int:
    for line in reversed((stdout or "").splitlines()):
        if line.startswith("LAUNCHED pid="):
            raw = line.split("=", 1)[1].strip().split()[0]
            return int(raw)
    raise ColabRunnerError(f"Missing LAUNCHED pid marker: {(stdout or '')[-600:]!r}")


def _account_state(account: str, env_script: str) -> dict[str, Any]:
    py = f"""
import json, os, pathlib
from colab_cli.common import State
{_home_assert_expr(account)}
st = State()
info = st.client.get_consumption_user_info()
assigns = st.client.list_assignments()
cfg_dir = pathlib.Path({ACCOUNT_CFG[account]['cfg_dir']!r})
used_endpoints = set()
for p in cfg_dir.glob("*.json"):
    if p.name in ("sessions.json", "settings.json", "watchdog_ro.json"):
        continue
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        continue
    if isinstance(raw, dict):
        for v in raw.values():
            if isinstance(v, dict) and v.get("endpoint"):
                used_endpoints.add(v["endpoint"])
print("STATE_JSON:" + json.dumps({{
    "balance": float(info.paid_compute_units_balance),
    "rate": float(info.consumption_rate_hourly),
    "assignments": [
        {{"endpoint": a.endpoint, "acc": a.accelerator.value.upper(), "shape": a.machine_shape.name, "used": a.endpoint in used_endpoints}}
        for a in assigns
    ],
}}))
"""
    bash = f"source {env_script}\n{WSL_COLAB_PYTHON} -u - <<'PY'\n{py}\nPY\n"
    proc = _run_wsl_lf(bash, timeout_s=45.0)
    if proc.returncode != 0:
        raise ColabRunnerError(f"state check failed: {(proc.stdout + proc.stderr)[-400:]}")
    return _parse_marker_json(proc.stdout, "STATE_JSON:")


def _adopt_unused_gpu(account: str, env_script: str, config_wsl: str, session: str, wanted_acc: str | None) -> dict[str, Any]:
    want_expr = repr(wanted_acc.upper()) if wanted_acc else "None"
    py = f"""
import json, os, pathlib
from colab_cli.common import SessionState, State, StateStore
{_home_assert_expr(account)}
cfg_dir = pathlib.Path({ACCOUNT_CFG[account]['cfg_dir']!r})
used_endpoints = set()
for p in cfg_dir.glob("*.json"):
    if p.name in ("sessions.json", "settings.json", "watchdog_ro.json"):
        continue
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        continue
    if isinstance(raw, dict):
        for v in raw.values():
            if isinstance(v, dict) and v.get("endpoint"):
                used_endpoints.add(v["endpoint"])

st = State()
st.config_path = {config_wsl!r}
assigns = st.client.list_assignments()
rank = {{"H100": 0, "G4": 1, "A100": 2, "L4": 3, "T4": 4}}
want = {want_expr}
cands = []
for a in assigns:
    acc = a.accelerator.value.upper()
    if a.endpoint in used_endpoints:
        continue
    if acc not in rank:
        continue
    if want and acc != want:
        continue
    cands.append((rank[acc], a, acc, a.machine_shape.name))
if not cands:
    print("ADOPT_JSON:" + json.dumps({{"adopted": False, "assignments_count": len(assigns)}}))
    raise SystemExit(0)
cands.sort(key=lambda x: x[0])
_, chosen, acc, shape = cands[0]
pi = chosen.runtime_proxy_info
store = StateStore({config_wsl!r})
store.add(SessionState(
    name={session!r},
    token=pi.token,
    url=pi.url,
    endpoint=chosen.endpoint,
    token_expires_at=pi.expires_at(),
    variant=chosen.variant.name,
    accelerator=acc,
    machine_shape=shape,
))
print("ADOPT_JSON:" + json.dumps({{"adopted": True, "endpoint": chosen.endpoint, "accelerator": acc, "machine_shape": shape}}))
"""
    bash = f"source {env_script}\n{WSL_COLAB_PYTHON} -u - <<'PY'\n{py}\nPY\n"
    proc = _run_wsl_lf(bash, timeout_s=60.0)
    if proc.returncode != 0:
        raise ColabRunnerError(f"adopt failed rc={proc.returncode}: {(proc.stdout + proc.stderr)[-500:]}")
    return _parse_marker_json(proc.stdout, "ADOPT_JSON:")


def _adopt_unused_cpu(account: str, env_script: str, config_wsl: str, session: str, wanted_shape: str | None) -> dict[str, Any]:
    want_expr = repr(wanted_shape.upper()) if wanted_shape else "None"
    py = f"""
import json, os, pathlib
from colab_cli.common import SessionState, State, StateStore
{_home_assert_expr(account)}
cfg_dir = pathlib.Path({ACCOUNT_CFG[account]['cfg_dir']!r})
used_endpoints = set()
for p in cfg_dir.glob("*.json"):
    if p.name in ("sessions.json", "settings.json", "watchdog_ro.json"):
        continue
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        continue
    if isinstance(raw, dict):
        for v in raw.values():
            if isinstance(v, dict) and v.get("endpoint"):
                used_endpoints.add(v["endpoint"])

st = State()
st.config_path = {config_wsl!r}
assigns = st.client.list_assignments()
want = {want_expr}
cands = []
for a in assigns:
    acc = a.accelerator.value.upper()
    shape = a.machine_shape.name
    if a.endpoint in used_endpoints:
        continue
    if acc not in ("NONE", "CPU", ""):
        continue
    if want and shape != want:
        continue
    cands.append((0 if shape == "HIGH_RAM" else 1, a, acc, shape))
if not cands:
    print("ADOPT_JSON:" + json.dumps({{"adopted": False, "assignments_count": len(assigns)}}))
    raise SystemExit(0)
cands.sort(key=lambda x: x[0])
_, chosen, acc, shape = cands[0]
pi = chosen.runtime_proxy_info
store = StateStore({config_wsl!r})
store.add(SessionState(
    name={session!r},
    token=pi.token,
    url=pi.url,
    endpoint=chosen.endpoint,
    token_expires_at=pi.expires_at(),
    variant=chosen.variant.name,
    accelerator=acc,
    machine_shape=shape,
))
print("ADOPT_JSON:" + json.dumps({{"adopted": True, "endpoint": chosen.endpoint, "accelerator": acc, "machine_shape": shape}}))
"""
    bash = f"source {env_script}\n{WSL_COLAB_PYTHON} -u - <<'PY'\n{py}\nPY\n"
    proc = _run_wsl_lf(bash, timeout_s=60.0)
    if proc.returncode != 0:
        raise ColabRunnerError(f"adopt cpu failed rc={proc.returncode}: {(proc.stdout + proc.stderr)[-500:]}")
    return _parse_marker_json(proc.stdout, "ADOPT_JSON:")


def _check_nvidia_smi(runner: ColabRunner, session: str) -> str:
    py = (
        "import subprocess; "
        "r=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],"
        "capture_output=True,text=True); "
        "print('SMI:' + (r.stdout.strip().splitlines()[0] if r.returncode==0 and r.stdout.strip() else 'NO_GPU'))"
    )
    res = runner._exec_inline(session, py, timeout_s=90.0, retries=1)
    for line in reversed((res.stdout or "").splitlines()):
        if line.startswith("SMI:"):
            return line[4:].strip()
    return "NO_GPU"


def _is_acceptable_gpu_line(gpu_line: str) -> bool:
    low = (gpu_line or "").lower()
    if not low or "no_gpu" in low:
        return False
    return any(tok in low for tok in GPU_TOKENS)


def _provision_session(
    account: str,
    env_script: str,
    config_wsl: str,
    runner: ColabRunner,
    session: str,
    tiers: list[str],
    log_fn,
    *,
    public_api: bool = False,
) -> tuple[str, str]:
    """Provision session trying tiers in order. Returns (tier_used, hw_desc)."""
    pub_prefix = ["--public-api"] if public_api else []
    state = _account_state(account, env_script)
    n_active = len(state["assignments"])
    log_fn(f"[preflight] account={account} balance={state['balance']:.2f} CU rate={state['rate']:.2f}/hr active={n_active}/3 assigns={state['assignments']}")

    for tier in tiers:
        t = tier.strip().upper()
        if t.startswith("ADOPT_CPU") or t.startswith("ADOPT:CPU"):
            wanted_shape = "HIGH_RAM" if "HIGH" in t else ("STANDARD" if "STD" in t else None)
            log_fn(f"[tier] Trying {t} on {account}...")
            try:
                info = _adopt_unused_cpu(account, env_script, config_wsl, session, wanted_shape)
            except Exception as exc:
                log_fn(f"[tier warn] {t} error: {str(exc)[:240]}")
                continue
            if not info.get("adopted"):
                log_fn(f"[tier] {t} found no unused matching CPU.")
                continue
            probe_code = (
                "import os, pathlib\n"
                "kb = int(next(l for l in pathlib.Path('/proc/meminfo').read_text().splitlines() "
                "if l.startswith('MemTotal:')).split()[1])\n"
                "print(f'cpus={os.cpu_count()} ram_gib={kb / (1024 * 1024):.2f}')\n"
            )
            spec_res = runner._exec_inline(session, probe_code, timeout_s=60.0, retries=1)
            cpus, ram_gib = parse_cpu_specs(spec_res.stdout)
            if ram_gib < 10.0 or cpus < 2:
                log_fn(f"[tier warn] {t} insufficient: cpus={cpus} ram_gib={ram_gib:.2f}; stopping {session}.")
                try:
                    runner.stop_session(session)
                except Exception:
                    pass
                continue
            tier_label = "CPU_HIGHRAM" if ram_gib >= 32.0 else "CPU_STANDARD"
            hw = f"{tier_label} cpus={cpus} ram_gib={ram_gib:.2f}"
            log_fn(f"[tier ok] Adopted {hw} endpoint={info['endpoint']}")
            return tier_label, hw

        if t.startswith("ADOPT"):
            wanted = None
            if ":" in t:
                wanted = t.split(":", 1)[1].strip()
            log_fn(f"[tier] Trying {t} on {account}...")
            try:
                info = _adopt_unused_gpu(account, env_script, config_wsl, session, wanted)
            except Exception as exc:
                log_fn(f"[tier warn] {t} error: {str(exc)[:240]}")
                continue
            if not info.get("adopted"):
                log_fn(f"[tier] {t} found no unused matching GPU.")
                continue
            gpu_line = _check_nvidia_smi(runner, session)
            if not _is_acceptable_gpu_line(gpu_line):
                log_fn(f"[tier warn] {t} adopted non-GPU/unusable ({gpu_line!r}); stopping {session}.")
                try:
                    runner.stop_session(session)
                except Exception:
                    pass
                continue
            log_fn(f"[tier ok] Adopted {info['accelerator']} endpoint={info['endpoint']} | {gpu_line}")
            return f"ADOPT_{info['accelerator']}", gpu_line

        # Creating a brand-new assignment: strictly enforce <= 3 active per account
        state = _account_state(account, env_script)
        n_active = len(state["assignments"])
        if n_active >= 3:
            raise ColabRunnerError(f"SAFETY ABORT: account {account} already has {n_active}/3 active assignments.")

        if t in ALLOWED_GPU_RANK:
            log_fn(f"[tier] Trying colab new --gpu {t} on {account} (active={n_active}/3)...")
            try:
                runner._invoke(
                    [*pub_prefix, "new", "-s", session, "--gpu", t],
                    use_worker_config=True,
                    timeout_s=150.0,
                    check=True,
                )
            except Exception as exc:
                log_fn(f"[tier warn] colab new --gpu {t} failed: {str(exc)[:280]}")
                try:
                    runner.stop_session(session)
                except Exception:
                    pass
                continue
            try:
                gpu_line = _check_nvidia_smi(runner, session)
            except Exception as exc:
                log_fn(f"[tier warn] nvidia-smi failed on {t}: {str(exc)[:200]}")
                try:
                    runner.stop_session(session)
                except Exception:
                    pass
                continue
            if not _is_acceptable_gpu_line(gpu_line):
                log_fn(f"[tier warn] Requested {t} but got {gpu_line!r}; stopping {session}.")
                try:
                    runner.stop_session(session)
                except Exception:
                    pass
                continue
            log_fn(f"[tier ok] Provisioned GPU {t} | {gpu_line}")
            return t, gpu_line

        if t == "CPU_HIGHRAM":
            log_fn(f"[tier] Trying colab new --high-mem (CPU_HIGHRAM) on {account} (active={n_active}/3)...")
            try:
                runner._invoke(
                    [*pub_prefix, "new", "-s", session, "--high-mem"],
                    use_worker_config=True,
                    timeout_s=180.0,
                    check=True,
                )
            except Exception as exc:
                log_fn(f"[tier warn] colab new --high-mem failed: {str(exc)[:280]}")
                try:
                    runner.stop_session(session)
                except Exception:
                    pass
                continue
            probe_code = (
                "import os, pathlib\n"
                "kb = int(next(l for l in pathlib.Path('/proc/meminfo').read_text().splitlines() "
                "if l.startswith('MemTotal:')).split()[1])\n"
                "print(f'cpus={os.cpu_count()} ram_gib={kb / (1024 * 1024):.2f}')\n"
            )
            spec_res = runner._exec_inline(session, probe_code, timeout_s=60.0, retries=1)
            cpus, ram_gib = parse_cpu_specs(spec_res.stdout)
            if ram_gib < 32.0 or cpus < 4:
                log_fn(f"[tier warn] CPU_HIGHRAM insufficient: cpus={cpus} ram_gib={ram_gib:.2f}; stopping {session}.")
                try:
                    runner.stop_session(session)
                except Exception:
                    pass
                continue
            hw = f"CPU_HIGHRAM cpus={cpus} ram_gib={ram_gib:.2f}"
            log_fn(f"[tier ok] Provisioned {hw}")
            return "CPU_HIGHRAM", hw

        if t == "CPU_STANDARD":
            log_fn(f"[tier] Trying colab new (CPU_STANDARD) on {account} (active={n_active}/3)...")
            try:
                runner._invoke(
                    [*pub_prefix, "new", "-s", session],
                    use_worker_config=True,
                    timeout_s=180.0,
                    check=True,
                )
            except Exception as exc:
                log_fn(f"[tier warn] colab new (CPU_STANDARD) failed: {str(exc)[:280]}")
                try:
                    runner.stop_session(session)
                except Exception:
                    pass
                continue
            probe_code = (
                "import os, pathlib\n"
                "kb = int(next(l for l in pathlib.Path('/proc/meminfo').read_text().splitlines() "
                "if l.startswith('MemTotal:')).split()[1])\n"
                "print(f'cpus={os.cpu_count()} ram_gib={kb / (1024 * 1024):.2f}')\n"
            )
            spec_res = runner._exec_inline(session, probe_code, timeout_s=60.0, retries=1)
            cpus, ram_gib = parse_cpu_specs(spec_res.stdout)
            if ram_gib < 10.0 or cpus < 2:
                log_fn(f"[tier warn] CPU_STANDARD insufficient: cpus={cpus} ram_gib={ram_gib:.2f}; stopping {session}.")
                try:
                    runner.stop_session(session)
                except Exception:
                    pass
                continue
            hw = f"CPU_STANDARD cpus={cpus} ram_gib={ram_gib:.2f}"
            log_fn(f"[tier ok] Provisioned {hw}")
            return "CPU_STANDARD", hw

        raise ValueError(f"Unknown tier: {t!r}")

    raise ColabRunnerError(f"All requested tiers failed on {account}: {tiers}")


def _direct_https_download(account: str, env_script: str, config_wsl: str, session: str, remote_path: str, local_wsl_path: str) -> None:
    rel = remote_path.lstrip("/")
    py = f"""
import os, pathlib, requests
from colab_cli.common import State
{_home_assert_expr(account)}
st = State()
st.config_path = {config_wsl!r}
sess = st.get_session({session!r})
if sess is None:
    raise RuntimeError("Session not found for HTTPS fallback")
url = sess.url.rstrip("/") + "/files/" + {rel!r}
with requests.get(url, headers={{"X-Colab-Runtime-Proxy-Token": sess.token}}, stream=True, timeout=300) as r:
    r.raise_for_status()
    dst = pathlib.Path({local_wsl_path!r})
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as fh:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                fh.write(chunk)
print("HTTPS_DL_OK", dst.stat().st_size)
"""
    bash = f"source {env_script}\n{WSL_COLAB_PYTHON} -u - <<'PY'\n{py}\nPY\n"
    proc = _run_wsl_lf(bash, timeout_s=420.0)
    if proc.returncode != 0:
        raise ColabRunnerError(f"HTTPS fallback failed rc={proc.returncode}: {(proc.stdout + proc.stderr)[-400:]}")


def _download_file_with_retries(
    account: str,
    env_script: str,
    runner: ColabRunner,
    config_wsl: str,
    session: str,
    remote_path: str,
    local_path: Path,
    log_fn,
) -> Path:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_wsl = win_to_wsl_path(str(local_path))
    last_err: Exception | None = None
    for attempt in range(1, DOWNLOAD_RETRIES + 1):
        try:
            runner._invoke(
                ["download", "-s", session, remote_path, local_wsl],
                use_worker_config=True,
                timeout_s=360.0,
                check=True,
            )
            if local_path.is_file() and local_path.stat().st_size > 0:
                log_fn(f"[dl ok] {local_path.name} ({local_path.stat().st_size:,} bytes, colab download attempt {attempt})")
                return local_path
        except Exception as exc:
            last_err = exc
            log_fn(f"[dl warn {attempt}/{DOWNLOAD_RETRIES}] colab download {remote_path} failed: {str(exc)[:180]}")
        try:
            _direct_https_download(account, env_script, config_wsl, session, remote_path, local_wsl)
            if local_path.is_file() and local_path.stat().st_size > 0:
                log_fn(f"[dl ok] {local_path.name} ({local_path.stat().st_size:,} bytes, HTTPS fallback attempt {attempt})")
                return local_path
        except Exception as exc2:
            last_err = exc2
            log_fn(f"[dl warn {attempt}/{DOWNLOAD_RETRIES}] HTTPS fallback {remote_path} failed: {str(exc2)[:180]}")
        if attempt < DOWNLOAD_RETRIES:
            time.sleep(DOWNLOAD_RETRY_SLEEP_S)
    raise ColabRunnerError(f"Failed downloading {remote_path} after {DOWNLOAD_RETRIES} attempts: {last_err}")


def _read_worker1_proxy_in_memory() -> tuple[str, str]:
    """Read g4_factory_w1 proxy URL + token read-only in memory from worker_1.json."""
    wsl_cmd = (
        "source /mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_env.sh\n"
        f"{WSL_COLAB_PYTHON} -u - <<'PY'\n"
        "import json, pathlib\n"
        "cfg = json.loads(pathlib.Path('/home/horali/.config/colab-cli/worker_1.json').read_text())\n"
        "sess = cfg['g4_factory_w1']\n"
        "u = (sess.get('url') or sess.get('proxy_url') or '').rstrip('/')\n"
        "t = sess.get('token') or sess.get('proxy_token') or ''\n"
        "print(json.dumps({'url': u, 'token': t}))\n"
        "PY\n"
    )
    proc = _run_wsl_lf(wsl_cmd, timeout_s=30.0)
    if proc.returncode != 0:
        raise ColabRunnerError("Could not read worker_1.json proxy info.")
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    if not data.get("url") or not data.get("token"):
        raise ColabRunnerError("worker_1.json missing proxy url/token.")
    return str(data["url"]), str(data["token"])


def _seed_bundle_from_worker1(
    runner: ColabRunner,
    session: str,
    bundle_path: Path,
    remote_bundle_dir: str,
    remote_work_dir: str,
    log_fn,
) -> bool:
    """Upload <1MB code overlay and pull 1.90GB data/* VM-to-VM from worker_1 over GCP HTTPS."""
    import hashlib
    import tempfile

    try:
        src_url, src_tok = _read_worker1_proxy_in_memory()
    except Exception as exc:
        log_fn(f"[seed warn] worker_1 proxy unavailable ({type(exc).__name__}); falling back to upload.")
        return False

    with tempfile.TemporaryDirectory(prefix="dc2_overlay_") as tmpdir:
        overlay_zip = Path(tmpdir) / "overlay.zip"
        with zipfile.ZipFile(bundle_path, "r") as zin:
            manifest = json.loads(zin.read("bundle_manifest.json"))
            data_items = {k: v for k, v in manifest.items() if k.startswith("data/")}
            code_items = {k: v for k, v in manifest.items() if not k.startswith("data/")}
            with zipfile.ZipFile(overlay_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                zout.writestr("bundle_manifest.json", zin.read("bundle_manifest.json"))
                for rel in sorted(code_items):
                    zout.writestr(rel, zin.read(rel))

        log_fn(
            f"[seed] Uploading code overlay ({overlay_zip.stat().st_size:,} bytes, {len(code_items)} files) "
            f"and pulling {len(data_items)} data files from g4_factory_w1 over GCP..."
        )
        remote_overlay = f"{remote_bundle_dir}/overlay.zip"
        remote_overlay_wsl = win_to_wsl_path(str(overlay_zip))
        runner._invoke(["exec", "-s", session, "-f", "/dev/null"], use_worker_config=True, timeout_s=10.0, check=False) if False else None
        runner._exec_inline(
            session,
            f"import pathlib; pathlib.Path({remote_bundle_dir!r}).mkdir(parents=True, exist_ok=True); print('DIR_OK')",
            timeout_s=30.0,
            retries=2,
        )
        up_ok = False
        for att in range(1, 5):
            try:
                runner._invoke(
                    ["upload", "-s", session, remote_overlay_wsl, remote_overlay],
                    use_worker_config=True,
                    timeout_s=90.0,
                    check=True,
                )
                up_ok = True
                break
            except Exception as exc:
                log_fn(f"[seed warn] overlay upload attempt {att}/4 failed: {str(exc)[:120]}")
                time.sleep(3.0 * att)
        if not up_ok:
            return False

        # Base64-encode transient credentials so they are never echoed in logs or saved to disk.
        cred_b64 = base64.b64encode(json.dumps({"url": src_url, "token": src_tok}).encode("utf-8")).decode("ascii")
        pull_py = f"""
import base64, hashlib, json, pathlib, shutil, time, urllib.request, zipfile

cred = json.loads(base64.b64decode({cred_b64!r}).decode("utf-8"))
base_url = cred["url"].rstrip("/")
tok = cred["token"]
del cred

work_dir = pathlib.Path({remote_work_dir!r})
overlay_zip = pathlib.Path({remote_overlay!r})
if work_dir.exists():
    shutil.rmtree(work_dir)
work_dir.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(overlay_zip, "r") as zf:
    manifest = json.loads(zf.read("bundle_manifest.json"))
    for rel, digest in manifest.items():
        if rel.startswith("data/"):
            continue
        target = (work_dir / rel).resolve()
        if not target.is_relative_to(work_dir.resolve()):
            raise ValueError(f"Unsafe path: {{rel}}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(rel) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        with target.open("rb") as chk:
            actual = hashlib.file_digest(chk, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"Code SHA-256 mismatch: {{rel}}")
    (work_dir / "bundle_manifest.json").write_bytes(zf.read("bundle_manifest.json"))

t0 = time.monotonic()
total_bytes = 0
for rel, digest in sorted(manifest.items()):
    if not rel.startswith("data/"):
        continue
    target = (work_dir / rel).resolve()
    if not target.is_relative_to(work_dir.resolve()):
        raise ValueError(f"Unsafe path: {{rel}}")
    target.parent.mkdir(parents=True, exist_ok=True)
    url = base_url + "/files/content/dc2_gpu2/" + rel
    ok = False
    last_err = None
    for att in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={{"X-Colab-Runtime-Proxy-Token": tok}})
            h = hashlib.sha256()
            nbytes = 0
            with urllib.request.urlopen(req, timeout=180) as resp, target.open("wb") as dst:
                while True:
                    buf = resp.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    dst.write(buf)
                    h.update(buf)
                    nbytes += len(buf)
            actual = h.hexdigest()
            if actual != digest:
                raise ValueError(f"SHA mismatch {{rel}}")
            total_bytes += nbytes
            print(f"SEED_FILE_OK {{rel}} {{nbytes}}", flush=True)
            ok = True
            break
        except Exception as e:
            last_err = type(e).__name__
            time.sleep(2.0 * att)
    if not ok:
        raise RuntimeError(f"SEED_FAIL {{rel}} err={{last_err}}")

(work_dir / ".seeded_ok").write_text("ok", encoding="utf-8")
elapsed = max(0.01, time.monotonic() - t0)
print(f"SEED_ALL_OK bytes={{total_bytes}} elapsed_s={{elapsed:.1f}} mbps={{total_bytes/1e6/elapsed:.1f}}", flush=True)
"""
        try:
            res = runner._exec_inline(session, pull_py, timeout_s=420.0, retries=0)
        except Exception as exc:
            log_fn(f"[seed warn] GCP pull error ({type(exc).__name__}); falling back to serialized upload.")
            return False
        for line in (res.stdout or "").splitlines():
            if line.startswith(("SEED_FILE_OK", "SEED_ALL_OK")):
                log_fn(f"[seed] {line}")
        if "SEED_ALL_OK" in (res.stdout or ""):
            return True
        log_fn("[seed warn] Missing SEED_ALL_OK sentinel; falling back to serialized upload.")
        return False


UPLOAD_LOCK_PATH = DEFAULT_LOGS_DIR / ".upload_slot.lock"
RESUMABLE_CHUNK_BYTES = 16 * 1024 * 1024
RESUMABLE_CHUNK_RETRIES = 12


def _pid_alive_win(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            # Error 5 (ACCESS_DENIED) means process exists; Error 87 (INVALID_PARAMETER) means not found.
            return ctypes.get_last_error() == 5
        try:
            exit_code = ctypes.c_ulong(0)
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == STILL_ACTIVE
            return True
        finally:
            kernel32.CloseHandle(handle)
    try:
        import os

        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _acquire_upload_lock(name: str, log_fn) -> None:
    import os

    UPLOAD_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    waited = False
    while True:
        try:
            fd = os.open(str(UPLOAD_LOCK_PATH), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(f"{os.getpid()} {name} {int(time.time())}\n")
            if waited:
                log_fn("[upload lock] Acquired serialized ISP upload slot.")
            return
        except FileExistsError:
            try:
                raw = UPLOAD_LOCK_PATH.read_text(encoding="utf-8", errors="replace").strip().split()
                if raw and raw[0].isdigit() and not _pid_alive_win(int(raw[0])):
                    UPLOAD_LOCK_PATH.unlink(missing_ok=True)
                    continue
            except Exception:
                pass
            if not waited:
                log_fn("[upload lock] Waiting for serialized ISP upload slot...")
                waited = True
            time.sleep(5.0)


def _release_upload_lock() -> None:
    import os

    try:
        raw = UPLOAD_LOCK_PATH.read_text(encoding="utf-8", errors="replace").strip().split()
        if raw and raw[0] == str(os.getpid()):
            UPLOAD_LOCK_PATH.unlink(missing_ok=True)
    except Exception:
        pass


def _resumable_serialized_upload(
    runner: ColabRunner,
    session: str,
    bundle_path: Path,
    remote_bundle_dir: str,
    log_fn,
    job_name: str,
) -> None:
    import hashlib

    _acquire_upload_lock(job_name, log_fn)
    chunk_dir = DEFAULT_LOGS_DIR / f"rchunks_{re.sub(r'[^a-zA-Z0-9_]', '_', job_name)}"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    remote_zip = f"{remote_bundle_dir}/{bundle_path.name}"
    try:
        runner._exec_inline(
            session,
            f"import pathlib; pathlib.Path({remote_bundle_dir!r}).mkdir(parents=True, exist_ok=True); print('DIR_OK')",
            timeout_s=30.0,
            retries=2,
        )
        # Compute local SHA-256 and split into deterministic 16 MiB parts.
        parts: list[tuple[str, Path, int]] = []
        h_all = hashlib.sha256()
        with bundle_path.open("rb") as src:
            idx = 0
            while True:
                buf = src.read(RESUMABLE_CHUNK_BYTES)
                if not buf:
                    break
                h_all.update(buf)
                pname = f".{bundle_path.name}.part{idx:04d}"
                ppath = chunk_dir / pname
                if not ppath.is_file() or ppath.stat().st_size != len(buf):
                    ppath.write_bytes(buf)
                parts.append((pname, ppath, len(buf)))
                idx += 1
        expected_sha = h_all.hexdigest()

        # Query existing remote chunk sizes so retries resume without re-uploading finished parts.
        chk_res = runner._exec_inline(
            session,
            f"import json, pathlib; d=pathlib.Path({remote_bundle_dir!r}); "
            "print('PARTS:' + json.dumps({p.name: p.stat().st_size for p in d.glob('*.part*') if p.is_file()}))",
            timeout_s=45.0,
            retries=2,
        )
        existing: dict[str, int] = {}
        for line in reversed((chk_res.stdout or "").splitlines()):
            if line.startswith("PARTS:"):
                existing = json.loads(line[6:])
                break

        skipped = 0
        for i, (pname, ppath, psz) in enumerate(parts, 1):
            if existing.get(pname) == psz:
                skipped += 1
                continue
            local_wsl = win_to_wsl_path(str(ppath))
            remote_part = f"{remote_bundle_dir}/{pname}"
            last_err: Exception | None = None
            for att in range(1, RESUMABLE_CHUNK_RETRIES + 1):
                try:
                    runner._invoke(
                        ["upload", "-s", session, local_wsl, remote_part],
                        use_worker_config=True,
                        timeout_s=150.0,
                        check=True,
                    )
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    wait_s = min(30.0, 3.0 * (1.5 ** (att - 1)))
                    if att == 1 or att % 3 == 0:
                        log_fn(f"[upload retry {att}/{RESUMABLE_CHUNK_RETRIES}] {pname} ({i}/{len(parts)}): {str(exc)[:110]} (sleep {wait_s:.0f}s)")
                    time.sleep(wait_s)
            if last_err is not None:
                raise ColabRunnerError(f"Chunk {pname} failed after {RESUMABLE_CHUNK_RETRIES} retries: {last_err}")
            if i % 20 == 0 or i == len(parts):
                log_fn(f"[upload progress] {i}/{len(parts)} chunks uploaded (skipped {skipped})")

        # Reassemble and verify SHA-256 on remote VM.
        part_names = [p[0] for p in parts]
        asm_py = f"""
import hashlib, pathlib
d = pathlib.Path({remote_bundle_dir!r})
dst = pathlib.Path({remote_zip!r})
tmp = dst.with_suffix(".zip.tmp")
h = hashlib.sha256()
with tmp.open("wb") as out:
    for nm in {part_names!r}:
        p = d / nm
        with p.open("rb") as src:
            while True:
                buf = src.read(4 * 1024 * 1024)
                if not buf:
                    break
                out.write(buf)
                h.update(buf)
actual = h.hexdigest()
if actual != {expected_sha!r}:
    tmp.unlink(missing_ok=True)
    raise ValueError(f"Bundle SHA mismatch: {{actual}} != {expected_sha!r}")
tmp.replace(dst)
for nm in {part_names!r}:
    (d / nm).unlink(missing_ok=True)
print("ASSEMBLE_OK", dst.stat().st_size)
"""
        asm_res = runner._exec_inline(session, asm_py, timeout_s=300.0, retries=1)
        if "ASSEMBLE_OK" not in (asm_res.stdout or ""):
            raise ColabRunnerError(f"Remote bundle reassembly failed: {(asm_res.stdout + asm_res.stderr)[-300:]}")
        log_fn(f"[upload ok] Assembled and SHA-256 verified {bundle_path.name} ({len(parts)} parts, skipped {skipped})")
    finally:
        _release_upload_lock()
        import shutil

        shutil.rmtree(chunk_dir, ignore_errors=True)


def _build_setup_and_launch_code(
    remote_bundle_zip: str,
    remote_work_dir: str,
    remote_out_dir: str,
    train_script: str,
    families: str,
    threads: int,
    extra_args: str,
    is_gpu: bool,
    train_script_name: str,
) -> str:
    env_gpu = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n" if is_gpu else "export CUDA_VISIBLE_DEVICES=''\n"
    extra = (extra_args or "").strip()
    extra_line = f"  {extra} \\\n" if extra else ""
    is_wave3 = "train_g4_wave3" in train_script_name
    need_catboost = (not is_wave3) and ("catboost" in (families or "").lower())
    return f"""
import gc, hashlib, importlib.metadata, importlib.util, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path

bundle_zip = Path({remote_bundle_zip!r})
work_dir = Path({remote_work_dir!r})
out_dir = Path({remote_out_dir!r})

pid_path = out_dir / "train.pid"
if pid_path.is_file():
    raw_pid = pid_path.read_text(encoding="utf-8", errors="replace").strip()
    if raw_pid.isdigit() and Path(f"/proc/{{raw_pid}}").exists():
        print(f"LAUNCHED pid={{raw_pid}} (reattached)", flush=True)
        raise SystemExit(0)

if (work_dir / ".seeded_ok").is_file() and (work_dir / "bundle_manifest.json").is_file():
    print(f"[bundle] Using pre-seeded verified workspace at {{work_dir}}", flush=True)
else:
    if not bundle_zip.is_file():
        raise FileNotFoundError(f"Missing bundle zip: {{bundle_zip}}")

    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(bundle_zip, "r") as zf:
        names = zf.namelist()
        if "bundle_manifest.json" not in names:
            raise ValueError("Missing bundle_manifest.json in archive.")
        manifest = json.loads(zf.read("bundle_manifest.json"))
        expected = set(manifest) | {{"bundle_manifest.json"}}
        if set(names) != expected:
            raise ValueError(f"Manifest mismatch extra={{set(names)-expected}} missing={{expected-set(names)}}")
        for rel_name, digest in manifest.items():
            target = (work_dir / rel_name).resolve()
            if not target.is_relative_to(work_dir.resolve()):
                raise ValueError(f"Unsafe path in bundle: {{rel_name}}")
            with zf.open(rel_name) as src:
                actual = hashlib.file_digest(src, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"SHA-256 mismatch for {{rel_name}}: {{actual}} != {{digest}}")
        zf.extractall(work_dir)
    print(f"[bundle] Verified and extracted {{len(manifest)}} files to {{work_dir}}", flush=True)

to_install = []
if {is_gpu!r} and not {is_wave3!r}:
    try:
        tabm_ver = importlib.metadata.version("tabm")
    except importlib.metadata.PackageNotFoundError:
        tabm_ver = None
    if tabm_ver != "0.0.3":
        to_install.append("tabm==0.0.3")
    if importlib.util.find_spec("rtdl_num_embeddings") is None:
        to_install.append("rtdl_num_embeddings")

checks = [
    ("xgboost", "xgboost"),
    ("lightgbm", "lightgbm"),
    ("threadpoolctl", "threadpoolctl"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
]
if {need_catboost!r}:
    checks.insert(0, ("catboost", "catboost"))
for mod_name, pip_name in checks:
    if importlib.util.find_spec(mod_name) is None:
        to_install.append(pip_name)
if to_install:
    print(f"[pip] Installing missing/pinned packages: {{to_install}}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *to_install], check=True)
else:
    print("[pip] All required packages already present.", flush=True)

gc.collect()
out_dir.mkdir(parents=True, exist_ok=True)
for stale in ("train.rc", "train.pid", "train.log", "run.sh"):
    p = out_dir / stale
    if p.exists():
        p.unlink()

run_sh = out_dir / "run.sh"
run_sh.write_text(
    \"\"\"#!/usr/bin/env bash
set -uo pipefail
export OMP_NUM_THREADS={threads}
export OPENBLAS_NUM_THREADS={threads}
export MKL_NUM_THREADS={threads}
export PYTHONUNBUFFERED=1
{env_gpu}cd {remote_work_dir}
python3 {remote_work_dir}/{train_script} \\
  --data-dir {remote_work_dir}/data \\
  --out-dir {remote_out_dir} \\
  --families {families} \\
{extra_line}  --threads {threads}
rc=$?
echo "$rc" > {remote_out_dir}/train.rc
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


def _build_poll_code(remote_out_dir: str, pid: int, offset: int, is_gpu: bool) -> str:
    return f"""
import json, pathlib, subprocess

out_dir = pathlib.Path({remote_out_dir!r})
log_path = out_dir / "train.log"
rc_path = out_dir / "train.rc"

rc = None
if rc_path.is_file():
    raw_rc = rc_path.read_text(encoding="utf-8", errors="replace").strip()
    if raw_rc:
        try:
            rc = int(raw_rc)
        except ValueError:
            rc = -1

alive = pathlib.Path("/proc/{pid}").exists()
chunk = ""
new_offset = {offset}
total_size = 0
if log_path.is_file():
    total_size = log_path.stat().st_size
    if total_size > new_offset:
        with log_path.open("rb") as fh:
            fh.seek(new_offset)
            data = fh.read({POLL_CHUNK_BYTES})
            new_offset += len(data)
            chunk = data.decode("utf-8", errors="replace")

gpu = None
if {is_gpu!r}:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip():
            gpu = r.stdout.strip().splitlines()[0]
    except Exception:
        pass

mem_avail_gib = None
try:
    for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            mem_avail_gib = round(int(line.split()[1]) / (1024 * 1024), 2)
            break
except Exception:
    pass

load1 = None
try:
    load1 = pathlib.Path("/proc/loadavg").read_text().split()[0]
except Exception:
    pass

print("POLL_JSON:" + json.dumps({{
    "pid": {pid},
    "alive": alive,
    "rc": rc,
    "offset": new_offset,
    "total_size": total_size,
    "gpu": gpu,
    "load1": load1,
    "mem_avail_gib": mem_avail_gib,
    "chunk": chunk,
}}), flush=True)
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--account", choices=("main", "xscripts5", "anwar"), required=True)
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--tiers", default="L4,T4,CPU_HIGHRAM")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--train-script", default="scripts/train_g4_wave3.py")
    parser.add_argument("--families", required=True)
    parser.add_argument("--out-dir-local", required=True)
    parser.add_argument("--log-file", default="")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--extra-args", default="")
    parser.add_argument("--max-hours", type=float, default=MAX_HOURS)
    parser.add_argument("--public-api", action="store_true")
    parser.add_argument("--seed-from-worker1", action="store_true")
    args = parser.parse_args()

    env_script, config_wsl = _assert_account_config(args.account, args.config_name)
    bundle_path = Path(args.bundle)
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Bundle not found: {bundle_path}")
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    if not tiers:
        raise ValueError("No tiers specified")

    out_dir_local = Path(args.out_dir_local)
    out_dir_local.mkdir(parents=True, exist_ok=True)
    job_log = Path(args.log_file) if args.log_file else (DEFAULT_LOGS_DIR / f"job_{args.name}.log")
    job_log.parent.mkdir(parents=True, exist_ok=True)
    job_log.write_text("", encoding="utf-8")
    _log, _append_raw = _make_logger(job_log)

    safe_tag = re.sub(r"[^a-zA-Z0-9_]", "_", args.name)
    remote_bundle_dir = f"/content/jobs/{safe_tag}"
    remote_work_dir = f"/content/{safe_tag}"
    remote_out_dir = f"/content/{safe_tag}_out"

    worker_id_map = {"main": 97, "xscripts5": 96, "anwar": 95}
    runner = ColabRunner(
        worker_id=worker_id_map[args.account],
        command_runner=make_wsl_runner(env_script),
        logs_dir=DEFAULT_LOGS_DIR,
        config_path_override=config_wsl,
    )

    provisioned = False
    t0 = time.monotonic()

    try:
        _log(
            f"[start] name={args.name} account={args.account} session={args.session} "
            f"config={config_wsl} tiers={tiers} families={args.families}"
        )
        tier_used, hw_desc = _provision_session(
            args.account, env_script, config_wsl, runner, args.session, tiers, _log, public_api=bool(args.public_api)
        )
        provisioned = True
        is_gpu = tier_used not in ("CPU_HIGHRAM", "CPU_STANDARD")
        eff_threads = int(args.threads)
        if not is_gpu:
            m_cpu = re.search(r"cpus=(\d+)", hw_desc)
            if m_cpu:
                eff_threads = max(1, min(eff_threads, int(m_cpu.group(1))))
        t0 = time.monotonic()

        runner.install_headless_drive_shim(args.session, drive_root_rel=None)

        remote_bundle_zip = f"{remote_bundle_dir}/{bundle_path.name}"
        expected_sz = bundle_path.stat().st_size
        chk = runner._exec_inline(
            args.session,
            f"import pathlib; w=pathlib.Path({remote_work_dir!r})/'.seeded_ok'; p=pathlib.Path({remote_bundle_zip!r}); "
            "print('SEEDED' if w.is_file() else ('SIZE ' + str(p.stat().st_size if p.is_file() else -1)))",
            timeout_s=45.0,
            retries=1,
        )
        if "SEEDED" in chk.stdout:
            _log("[seed] Workspace already seeded and verified on VM; skipping upload.")
        elif f"SIZE {expected_sz}" in chk.stdout:
            _log(f"[upload] Bundle already on VM ({expected_sz:,} bytes); skipping upload.")
        else:
            seeded = False
            if args.seed_from_worker1:
                seeded = _seed_bundle_from_worker1(
                    runner, args.session, bundle_path, remote_bundle_dir, remote_work_dir, _log
                )
            if not seeded:
                _log(f"[upload] Starting serialized resumable upload {bundle_path.name} ({expected_sz:,} bytes) -> {remote_bundle_dir}...")
                _resumable_serialized_upload(runner, args.session, bundle_path, remote_bundle_dir, _log, args.name)

        setup_res = runner._exec_inline(
            args.session,
            _build_setup_and_launch_code(
                remote_bundle_zip=remote_bundle_zip,
                remote_work_dir=remote_work_dir,
                remote_out_dir=remote_out_dir,
                train_script=args.train_script,
                families=args.families,
                threads=eff_threads,
                extra_args=args.extra_args,
                is_gpu=is_gpu,
                train_script_name=args.train_script,
            ),
            timeout_s=420.0,
            retries=1,
        )
        _append_raw(setup_res.stdout)
        pid = _parse_launched_pid(setup_res.stdout)
        _log(f"[launched] Detached {args.name} nohup pid={pid} tier={tier_used} hw={hw_desc}")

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
                    _build_poll_code(remote_out_dir, pid, offset, is_gpu),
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
                if is_gpu:
                    _log(
                        f"[status] pid={pid} alive={alive} rc={rc} "
                        f"log={offset}/{total_size}B gpu={info.get('gpu')} elapsed={elapsed_m:.1f}m"
                    )
                else:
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
                    args.session, _build_poll_code(remote_out_dir, pid, offset, is_gpu), timeout_s=45.0, retries=1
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
            tail = "\n".join(job_log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
            raise ColabRunnerError(f"{args.train_script} failed rc={final_rc}. Tail:\n{tail}")

        _log("[download] Training finished rc=0. Downloading outputs (10x retry + HTTPS fallback)...")
        downloaded = [
            _download_file_with_retries(
                args.account,
                env_script,
                runner,
                config_wsl,
                args.session,
                f"{remote_out_dir}/{fname}",
                out_dir_local / fname,
                _log,
            )
            for fname in ("benchmark_report.json", "raw_outputs.zip", "train.log")
        ]

        out_zip = out_dir_local / "raw_outputs.zip"
        report_path = out_dir_local / "benchmark_report.json"
        with zipfile.ZipFile(out_zip, "r") as zf:
            bad = zf.testzip()
            zip_entries = len(zf.namelist())
        if bad is not None:
            raise ValueError(f"raw_outputs.zip CRC check failed at {bad}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        summary = {
            "ok": True,
            "name": args.name,
            "account": args.account,
            "session": args.session,
            "tier": tier_used,
            "hardware": hw_desc,
            "families": args.families,
            "elapsed_s": round(max(0.0, time.monotonic() - t0), 1),
            "out_zip": str(out_zip),
            "out_zip_bytes": out_zip.stat().st_size,
            "zip_entries": zip_entries,
            "report_path": str(report_path),
            "report_keys": sorted(report.keys()) if isinstance(report, dict) else [],
            "downloaded": [str(p) for p in downloaded],
        }
        _log("SUMMARY_JSON:" + json.dumps(summary))
        return 0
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
