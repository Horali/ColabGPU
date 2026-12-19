"""Zero-AI 5-minute watchdog for the 24/7 Google Colab G4 factory."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import DEFAULT_DB_PATH, DEFAULT_LOGS_DIR
from .colab_runner import (
    WSL_ADOPT_SCRIPT,
    WSL_COLAB_PYTHON,
    ColabRunner,
    ColabRunnerError,
    default_wsl_runner,
)
from .queue_db import JobRecord, QueueDB

DEFAULT_WATCHDOG_LOG: Path = DEFAULT_LOGS_DIR / "watchdog.log"
DEFAULT_WATCHDOG_STATE: Path = DEFAULT_DB_PATH.parent / "watchdog_state.json"
DEFAULT_PID_FILE: Path = DEFAULT_DB_PATH.parent / "worker_1.pid"

WORKER_1_CONFIG_WSL: str = "/home/horali/.config/colab-cli/worker_1.json"
WATCHDOG_RO_CONFIG_WSL: str = "/home/horali/.config/colab-cli/watchdog_ro.json"
WATCHDOG_RO_SESSION: str = "watchdog_ro"

_FATAL_LOG_MARKERS: tuple[str, ...] = (
    "Traceback",
    "AssertionError",
    "FAILED",
    "[Tier-2 Extract WARN]",
    "[Tier-2 Omni WARN]",
    "[Tier-2 Whisper WARN]",
    "session lost",
    "AUTH BLOCKED",
)

_USAGE_BAL_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", re.I)
_USAGE_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)", re.I)
_USAGE_ASSIGN_RE = re.compile(r"Active assignments:\s*(\d+)", re.I)


def is_pid_alive(pid: int) -> bool:
    """Return True if OS process ``pid`` is currently alive (Windows + POSIX safe)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong(0)
            if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return int(exit_code.value) == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def parse_usage_text(text: str) -> dict[str, Any]:
    """Parse ``colab usage`` stdout into balance, rate, and active assignment count."""
    out: dict[str, Any] = {}
    m_bal = _USAGE_BAL_RE.search(text or "")
    m_rate = _USAGE_RATE_RE.search(text or "")
    m_asg = _USAGE_ASSIGN_RE.search(text or "")
    if m_bal:
        out["balance"] = float(m_bal.group(1))
    if m_rate:
        out["rate"] = float(m_rate.group(1))
    if m_asg:
        out["active_assignments"] = int(m_asg.group(1))
    return out


def default_usage_probe() -> dict[str, Any]:
    """Query ``colab usage`` (`0` CU) via WSL2."""
    runner = ColabRunner(worker_id=1)
    try:
        res = runner.get_usage()
    except ColabRunnerError as exc:
        return {"usage_error": str(exc)}
    if res.returncode != 0:
        return {"usage_error": (res.combined or f"rc={res.returncode}")[:160]}
    parsed = parse_usage_text(res.combined)
    if not parsed:
        return {"usage_error": f"unparsed usage: {res.combined[:120]}"}
    return parsed


def _ensure_watchdog_ro_endpoint() -> str | None:
    """Sync persistent read-only ``watchdog_ro.json`` to ``worker_1.json`` ONLY on endpoint change."""
    py = (
        "import json; from colab_cli.state import StateStore; "
        f"src = StateStore({WORKER_1_CONFIG_WSL!r}).get('g4_factory_w1'); "
        f"ro = StateStore({WATCHDOG_RO_CONFIG_WSL!r}).get({WATCHDOG_RO_SESSION!r}); "
        "ep_src = src.endpoint if src else None; "
        "ep_ro = ro.endpoint if ro else None; "
        "print(json.dumps({'src_ep': ep_src, 'ro_ep': ep_ro, 'needs_clone': bool(ep_src and ep_src != ep_ro)}))"
    )
    res = default_wsl_runner([WSL_COLAB_PYTHON, "-c", py], timeout_s=20.0)
    if res.returncode != 0:
        return None
    info: dict[str, Any] = {}
    for raw in reversed(res.stdout.splitlines()):
        ln = raw.strip()
        if ln.startswith("{") and ln.endswith("}"):
            try:
                info = json.loads(ln)
                break
            except json.JSONDecodeError:
                pass
    src_ep = info.get("src_ep")
    if not src_ep:
        return None
    if info.get("needs_clone"):
        clone_res = default_wsl_runner(
            [
                WSL_COLAB_PYTHON,
                WSL_ADOPT_SCRIPT,
                "--config",
                WATCHDOG_RO_CONFIG_WSL,
                "--session",
                WATCHDOG_RO_SESSION,
                "--clone-from",
                WORKER_1_CONFIG_WSL,
                "--from-session",
                "g4_factory_w1",
            ],
            timeout_s=30.0,
        )
        if clone_res.returncode != 0:
            return None
    return str(src_ep)


def default_remote_probe(job_name: str) -> dict[str, Any]:
    """Run one lightweight stdlib-only probe reusing the persistent ``watchdog_ro`` kernel (`0 MiB` VRAM)."""
    endpoint = _ensure_watchdog_ro_endpoint()
    if not endpoint:
        return {"probe_error": "no_worker1_endpoint"}

    remote_code = (
        "import json, os, pathlib, subprocess, time\n"
        "data = {'gpu_util_pct': None, 'vram_used_mib': None, 'vram_total_mib': None, 'power_w': None, "
        "'cpu_util_pct': None, 'load1': None, 'syn_lines': None, 'ext_lines': None}\n"
        "try:\n"
        "    smi = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,power.draw', "
        "'--format=csv,noheader,nounits'], text=True, timeout=15).strip().splitlines()[0]\n"
        "    parts = [p.strip() for p in smi.split(',')]\n"
        "    if len(parts) >= 4:\n"
        "        data['gpu_util_pct'] = float(parts[0])\n"
        "        data['vram_used_mib'] = float(parts[1])\n"
        "        data['vram_total_mib'] = float(parts[2])\n"
        "        data['power_w'] = float(parts[3])\n"
        "except Exception as exc:\n"
        "    data['smi_error'] = str(exc)\n"
        "try:\n"
        "    def _read_cpu():\n"
        "        vals = [int(x) for x in pathlib.Path('/proc/stat').read_text().splitlines()[0].split()[1:]]\n"
        "        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)\n"
        "        return sum(vals), idle\n"
        "    t1, i1 = _read_cpu()\n"
        "    time.sleep(0.4)\n"
        "    t2, i2 = _read_cpu()\n"
        "    dt = t2 - t1\n"
        "    if dt > 0:\n"
        "        data['cpu_util_pct'] = round(max(0.0, min(100.0, 100.0 * (1.0 - (i2 - i1) / dt))), 1)\n"
        "    data['load1'] = round(float(os.getloadavg()[0]), 2)\n"
        "except Exception:\n"
        "    pass\n"
        f"if {job_name!r} == 'clipmaker_m6_wave1':\n"
        "    syn = pathlib.Path('/content/drive/MyDrive/ClipMaker_ML/m6_viral_scorer/datasets/synthetic_scorecard_tier2.jsonl')\n"
        "    ext = pathlib.Path('/content/drive/MyDrive/ClipMaker_ML/m6_viral_scorer/datasets/tier2_cache/tier2_extracted.jsonl')\n"
        "    if syn.is_file():\n"
        "        with syn.open('rb') as f: data['syn_lines'] = sum(1 for _ in f)\n"
        "    else:\n"
        "        data['syn_lines'] = 0\n"
        "    if ext.is_file():\n"
        "        with ext.open('rb') as f: data['ext_lines'] = sum(1 for _ in f)\n"
        "    else:\n"
        "        data['ext_lines'] = 0\n"
        "print('__WD_JSON__' + json.dumps(data))\n"
    )
    runner = ColabRunner(worker_id=1, config_path_override=WATCHDOG_RO_CONFIG_WSL)
    try:
        res = runner._exec_inline(WATCHDOG_RO_SESSION, remote_code, timeout_s=60.0)
    except ColabRunnerError as exc:
        return {"endpoint": endpoint, "probe_error": str(exc)[:160]}

    out: dict[str, Any] = {"endpoint": endpoint}
    for line in res.stdout.splitlines():
        if "__WD_JSON__" in line:
            try:
                out.update(json.loads(line.split("__WD_JSON__", 1)[1].strip()))
                return out
            except json.JSONDecodeError:
                break
    out["probe_error"] = "missing_wd_json"
    return out


def _current_run_log_slice(job_log: Path) -> tuple[int, str]:
    """Return ``(byte_size, text_from_latest_notebook_run)`` so old pre-restart tracebacks are ignored."""
    if not job_log.is_file():
        return 0, ""
    raw = job_log.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    marker = "[colab] Parsing notebook"
    idx = text.rfind(marker)
    scoped = text[idx:] if idx >= 0 else text
    return len(raw), scoped


def _find_fatal_marker(log_slice: str, *, allow_dl_warn: bool = True) -> str | None:
    lines = log_slice.splitlines()[-60:]
    for ln in lines:
        if allow_dl_warn and "[Tier-2 DL WARN]" in ln:
            continue
        for marker in _FATAL_LOG_MARKERS:
            if marker in ln:
                return marker
    return None


def _load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_state(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(state), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_check(
    *,
    db: QueueDB | None = None,
    pid_file: Path = DEFAULT_PID_FILE,
    logs_dir: Path = DEFAULT_LOGS_DIR,
    log_path: Path = DEFAULT_WATCHDOG_LOG,
    state_path: Path = DEFAULT_WATCHDOG_STATE,
    no_remote: bool = False,
    now_fn: Callable[[], datetime] | None = None,
    pid_alive_fn: Callable[[int], bool] = is_pid_alive,
    usage_probe_fn: Callable[[], dict[str, Any]] = default_usage_probe,
    remote_probe_fn: Callable[[str], dict[str, Any]] = default_remote_probe,
) -> dict[str, Any]:
    """Run one zero-AI health check, append 1 status line to ``watchdog.log``, and return metrics."""
    now = now_fn() if now_fn is not None else datetime.now()
    ts_str = now.strftime("%Y-%m-%d %H:%M")

    qdb = db or QueueDB(DEFAULT_DB_PATH)
    counts = qdb.get_status_summary()["counts"]
    running_jobs: list[JobRecord] = qdb.list_jobs(status="running")
    pending_count = counts.get("pending", 0)
    running_count = counts.get("running", 0)
    active_job = running_jobs[0] if running_jobs else None

    pid_val: int | None = None
    if pid_file.is_file():
        try:
            pid_val = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            pid_val = None
    pid_alive = bool(pid_val and pid_alive_fn(pid_val))

    prev = _load_state(state_path)
    reasons: list[str] = []
    if (running_count > 0 or pending_count > 0) and not pid_alive:
        reasons.append("WORKER_DEAD")

    usage = usage_probe_fn()
    active_assign = usage.get("active_assignments")
    if active_job is not None and active_assign == 0:
        reasons.append("NO_COLAB_VM")

    log_bytes = 0
    log_slice = ""
    fatal_marker: str | None = None
    if active_job is not None:
        _, log_slice = _current_run_log_slice(Path(logs_dir) / f"job_{active_job.name}.log")
        log_bytes = sum(_current_run_log_slice(Path(logs_dir) / f"job_{j.name}.log")[0] for j in running_jobs)
        fatal_marker = _find_fatal_marker(log_slice, allow_dl_warn=True)
        if fatal_marker:
            reasons.append(f"LOG:{fatal_marker}")

    remote: dict[str, Any] = {}
    if active_job is not None and not no_remote and active_assign != 0:
        remote = remote_probe_fn(active_job.name)

    syn_lines = remote.get("syn_lines")
    ext_lines = remote.get("ext_lines")
    gpu_util = remote.get("gpu_util_pct")
    vram_used = remote.get("vram_used_mib")
    vram_total = remote.get("vram_total_mib")
    power_w = remote.get("power_w")
    cpu_util = remote.get("cpu_util_pct")
    prev_silent_cpu = int(prev.get("silent_cpu_checks") or 0)

    consecutive_stalls = 0
    silent_cpu_checks = 0
    if active_job is not None and prev.get("last_job") == active_job.name:
        prev_stalls = int(prev.get("consecutive_stalls") or 0)
        prev_syn = prev.get("last_syn_lines")
        prev_bytes = prev.get("last_log_bytes")
        in_post_extract_cells = "Executing cell 4/" in log_slice or "Executing cell 5/" in log_slice or "Executing cell 6/" in log_slice or "Executing cell 7/" in log_slice
        in_m6_extract_cell = active_job.name == "clipmaker_m6_wave1" and "Executing cell 3/" in log_slice and not in_post_extract_cells

        if in_m6_extract_cell and syn_lines is not None and prev_syn is not None:
            progressed = int(syn_lines) > int(prev_syn)
            silent_cpu_checks = 0
        elif not no_remote and gpu_util is not None and gpu_util > 5.0:
            progressed = True
            silent_cpu_checks = 0
        elif prev_bytes is not None and log_bytes > int(prev_bytes):
            progressed = True
            silent_cpu_checks = 0
        elif not no_remote and cpu_util is not None and float(cpu_util) >= 25.0 and prev_silent_cpu < 6:
            progressed = True
            silent_cpu_checks = prev_silent_cpu + 1
        elif prev_bytes is not None:
            progressed = False
            silent_cpu_checks = prev_silent_cpu
        else:
            progressed = True
            silent_cpu_checks = 0

        consecutive_stalls = 0 if progressed else (prev_stalls + 1)
        if consecutive_stalls >= 2:
            reasons.append("STALLED")

        if vram_used is not None and float(vram_used) <= 0.0 and (
            "Executing cell 3/" in log_slice or "Executing cell 4/" in log_slice or consecutive_stalls >= 1
        ):
            reasons.append("VRAM_ZERO")

    status = "OK" if not reasons else ("BAD " + ",".join(reasons))

    details: list[str] = []
    if active_job is not None:
        details.append(f"job={active_job.name}(+{(len(running_jobs) - 1)}w)" if len(running_jobs) > 1 else f"job={active_job.name}")
    else:
        details.append(f"idle pending={pending_count} done={counts.get('done', 0)}")
    details.append(f"pid={pid_val or 'none'}({'up' if pid_alive else 'down'})")
    if syn_lines is not None:
        details.append(f"syn={syn_lines}")
    if ext_lines is not None:
        details.append(f"ext={ext_lines}")
    if gpu_util is not None and vram_used is not None:
        vram_str = f"{int(vram_used)}/{int(vram_total)}MiB" if vram_total is not None else f"{int(vram_used)}MiB"
        pw_str = f" {power_w:.0f}W" if power_w is not None else ""
        details.append(f"gpu={gpu_util:.0f}% {vram_str}{pw_str}")
    if cpu_util is not None:
        details.append(f"cpu={cpu_util:.0f}%")
    if "balance" in usage:
        rate_str = f"@{usage['rate']:.2f}/h" if "rate" in usage else ""
        details.append(f"cu={usage['balance']:.2f}{rate_str}")
    if remote.get("probe_error"):
        details.append(f"probe={remote['probe_error'][:50]}")
    details.append(f"stalls={consecutive_stalls}")

    line = f"{ts_str} {status} | " + " | ".join(details)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")

    new_state = {
        "last_ts": now.isoformat(timespec="seconds"),
        "last_job": active_job.name if active_job else None,
        "last_syn_lines": syn_lines,
        "last_ext_lines": ext_lines,
        "last_log_bytes": log_bytes,
        "consecutive_stalls": consecutive_stalls,
        "silent_cpu_checks": silent_cpu_checks,
        "last_endpoint": remote.get("endpoint") or prev.get("last_endpoint"),
    }
    _save_state(state_path, new_state)

    return {
        "ok": not reasons,
        "status": status,
        "reasons": reasons,
        "line": line,
        "syn_lines": syn_lines,
        "ext_lines": ext_lines,
        "consecutive_stalls": consecutive_stalls,
        "usage": usage,
        "remote": remote,
    }


def format_summary(
    log_path: Path = DEFAULT_WATCHDOG_LOG,
    *,
    since: str | None = None,
    now_fn: Callable[[], datetime] | None = None,
) -> str:
    """Summarize ``watchdog.log`` cleanly in <= 15 lines (0 WSL calls, 0 AI tokens)."""
    now = now_fn() if now_fn is not None else datetime.now()
    header = f"G4 Watchdog {now.strftime('%Y-%m-%d %H:%M')}" + (f" (since {since})" if since else "")
    if not log_path.is_file():
        return f"{header}\nWATCHDOG: no log yet at {log_path}"

    rows = [ln.strip() for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    if since:
        today = now.strftime("%Y-%m-%d")
        rows = [ln for ln in rows if ln[:10] > today or (ln[:10] == today and ln[11:16] >= since)]

    if not rows:
        return f"{header}\nWATCHDOG: 0 checks in window."

    last = rows[-1]
    stale_tag = ""
    age_str = ""
    try:
        last_dt = datetime.strptime(last[:16], "%Y-%m-%d %H:%M")
        age_m = max(0.0, (now - last_dt).total_seconds() / 60.0)
        age_str = f" ({age_m:.0f} min ago)"
        if age_m > 15.0:
            stale_tag = " STALE"
    except ValueError:
        pass

    bad_rows = [ln for ln in rows if re.search(r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}\s+BAD\b", ln)]
    out = [
        header,
        f"Checks: {len(rows)}, last {last[:16]}{age_str}{stale_tag}, BAD={len(bad_rows)}",
    ]
    if bad_rows:
        out.append("Recent BAD checks:")
        for b in bad_rows[-3:]:
            out.append("  " + b[:150])
    out.append("Latest checks:")
    for ln in rows[-3:]:
        out.append("  " + ln[:150])
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-AI 5-minute Colab G4 factory watchdog.")
    ap.add_argument("--check", action="store_true", help="Run one live check and append to logs/watchdog.log.")
    ap.add_argument("--summary", action="store_true", help="Print a concise summary from logs/watchdog.log (0 WSL calls).")
    ap.add_argument("--since", default=None, help="Filter summary lines for today from HH:MM.")
    ap.add_argument("--no-remote", action="store_true", help="Skip remote kernel probe during --check.")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.summary and not args.check:
        print(format_summary(since=args.since))
        return 0

    res = run_check(no_remote=bool(args.no_remote))
    print(res["line"])
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
