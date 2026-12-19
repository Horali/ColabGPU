"""Pure parsing helpers for ColabGPU dashboard telemetry, progress, exports, and milestones."""

from __future__ import annotations

import json
import os
import re
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .. import FACTORY_ROOT
from ..colab_runner import GPU_CU_RATES
from ..cpu_runner import CPU_HIGHRAM_CU_RATE, DEFAULT_CPU_SESSION
from ..watchdog import parse_usage_text

_WATCHDOG_LINE_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s+(?P<status>OK|BAD)(?:\s+(?P<reasons>[^|]+?))?\s*\|\s*(?P<rest>.+)$"
)
_JOB_FIELD_RE = re.compile(r"^job=(?P<job>[^\s(]+)(?:\(\+(?P<extra>\d+)w\))?$")
_IDLE_FIELD_RE = re.compile(r"^idle(?:\s+pending=(?P<pending>\d+))?(?:\s+done=(?P<done>\d+))?$")
_PID_FIELD_RE = re.compile(r"^pid=(?P<pid>\d+|none)\((?P<state>up|down)\)$")
_GPU_FIELD_RE = re.compile(
    r"^gpu=(?P<pct>[0-9]+(?:\.[0-9]+)?)%\s+(?P<used>[0-9]+(?:\.[0-9]+)?)(?:/(?P<total>[0-9]+(?:\.[0-9]+)?))?MiB(?:\s+(?P<power>[0-9]+(?:\.[0-9]+)?)W)?$"
)
_CPU_FIELD_RE = re.compile(r"^cpu=(?P<pct>[0-9]+(?:\.[0-9]+)?)%$")
_CU_FIELD_RE = re.compile(r"^cu=(?P<bal>[0-9]+(?:\.[0-9]+)?)(?:@(?P<rate>[0-9]+(?:\.[0-9]+)?)/h)?$")
_STALLS_FIELD_RE = re.compile(r"^stalls=(\d+)$")
_SYN_FIELD_RE = re.compile(r"^syn=(\d+)$")
_EXT_FIELD_RE = re.compile(r"^ext=(\d+)$")

_SESSION_LINE_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)\s*\|\s*Hardware:\s*(?P<hw>[^|]+?)\s*\|\s*Shape:\s*(?P<shape>[^|]+?)\s*\|\s*Variant:\s*(?P<variant>.+?)\s*$",
    re.I,
)

_CELL_RE = re.compile(r"\[colab\]\s+Executing cell\s+(\d+)/(\d+)(?:\s*-\s*([^\r\n.]+))?", re.I)
_TIER2_PIPE_RE = re.compile(r"\[Tier-2 Pipeline\]\s+pending=(\d+)", re.I)
_TIER2_PROG_RE = re.compile(
    r"\[Tier-2 Extract\+Omni\]\s+extracted=(\d+)/(\d+)\s+omni_graded=(\d+)(?:.*?dl_err=(\d+))?(?:.*?omni_err=(\d+))?",
    re.I,
)
_OPTUNA_FRAC_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s*Optuna\s*trials?", re.I)
_OPTUNA_TRIAL_RE = re.compile(r"\bTrial\s+(\d+)\s*(?:/\s*(\d+)|finished)\b", re.I)
_SPLIT_FOLD_FRAC_RE = re.compile(r"\b(split|fold)\s+(\d+)\s*/\s*(\d+)\b", re.I)
_CV_FOLD_RE = re.compile(r"\[cv\]\s+Fold\s+(\d+)\s*:", re.I)
_EPOCH_RE = re.compile(r"(?:\bEpoch\s+|\bep=)(\d+)\s*/\s*(\d+)", re.I)
_CU_PROGRESS_RE = re.compile(r"\[CU Progress\][^\r\n]*?progress=([0-9]+(?:\.[0-9]+)?)%", re.I)
_CPU_ENV_RE = re.compile(r"\[env\]\s+DC2_MODE=(\S+).*?cpus=(\d+)", re.I)
_CPU_SPEC_RE = re.compile(r"cpus\s*=\s*(\d+)\s+ram_gib\s*=\s*(\d+(?:\.\d+)?)", re.I)

_ERROR_LINE_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(RuntimeError:\s*.+)$"),
    re.compile(r"\b(AssertionError:\s*.+)$"),
    re.compile(r"\b(CUDA out of memory[^\r\n]*)$", re.I),
    re.compile(r"\b(ValueError:\s*.+)$"),
    re.compile(r"\b(FileNotFoundError:\s*.+)$"),
    re.compile(r"\b(Connection was lost\.?)$", re.I),
)

_DAEMON_LINE_RE = re.compile(r"^\[(?P<ts>[^\]]+)\]\[w(?P<wid>\d+)\]\s*(?P<msg>.+)$")
_EXPORT_LINE_RE = re.compile(
    r"(\[(?:Export|export|Stage 5(?: Gates)?|S5 Neural Done|M6c \+ Export|DONE|oof|ML-4 Done[^\]]*|Synthetic Factory)\][^\r\n]{4,240})"
)
_DONE_BENCH_RE = re.compile(r"\[DONE\]\s*Completed\s+(\d+)\s+([^\r\n.]+?)(?:\s+in\s+([0-9.]+s))?", re.I)

_SESSION_DEFAULTS: dict[str, dict[str, Any]] = {
    "G4": {"cu_rate": GPU_CU_RATES.get("G4", 12.35), "ram_gb": 167.0, "vram_gb": 96.0},
    "H100": {"cu_rate": GPU_CU_RATES.get("H100", 19.0), "ram_gb": 167.0, "vram_gb": 80.0},
    "A100_HIGH": {"cu_rate": GPU_CU_RATES.get("A100", 12.5), "ram_gb": 167.0, "vram_gb": 80.0},
    "A100_STD": {"cu_rate": GPU_CU_RATES.get("A100", 12.5), "ram_gb": 83.5, "vram_gb": 40.0},
    "CPU_HIGH": {"cu_rate": CPU_HIGHRAM_CU_RATE, "ram_gb": 51.0, "cpus": 8},
    "CPU_STD": {"cu_rate": 0.08, "ram_gb": 12.7, "cpus": 2},
}


def resolve_factory_root(explicit: str | Path | None = None, *, base_root: Path | None = None) -> Path:
    """Resolve the live ColabGPU root directory, automatically following git worktrees."""
    if explicit is not None and str(explicit).strip():
        return Path(str(explicit).strip()).expanduser().resolve()

    env_val = os.environ.get("COLABGPU_FACTORY_ROOT", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()

    anchor = (base_root or FACTORY_ROOT).resolve()
    dot_git = anchor / ".git"
    if dot_git.is_file():
        try:
            content = dot_git.read_text(encoding="utf-8", errors="replace").strip()
            if content.lower().startswith("gitdir:"):
                raw_gitdir = content.split(":", 1)[1].strip()
                gitdir = Path(raw_gitdir)
                if not gitdir.is_absolute():
                    gitdir = (anchor / gitdir).resolve()
                else:
                    gitdir = gitdir.resolve()
                # Typical layout: <main_repo>/.git/worktrees/<worktree_name>
                if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
                    return gitdir.parent.parent.parent.resolve()
                commondir_file = gitdir / "commondir"
                if commondir_file.is_file():
                    raw_common = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
                    common_path = Path(raw_common)
                    if not common_path.is_absolute():
                        common_path = (gitdir / common_path).resolve()
                    else:
                        common_path = common_path.resolve()
                    if common_path.name == ".git":
                        return common_path.parent.resolve()
        except OSError:
            pass

        try:
            no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                ["git", "-C", str(anchor), "rev-parse", "--git-common-dir"],
                capture_output=True,
                text=True,
                timeout=3.0,
                stdin=subprocess.DEVNULL,
                creationflags=no_window,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                common = Path(proc.stdout.strip())
                if not common.is_absolute():
                    common = (anchor / common).resolve()
                else:
                    common = common.resolve()
                if common.name == ".git":
                    return common.parent.resolve()
        except (OSError, subprocess.SubprocessError):
            pass

    return anchor


def format_bytes(size_bytes: int | float | None) -> str:
    """Format byte counts concisely (B, KB, MB, GB)."""
    if size_bytes is None:
        return "0 B"
    val = float(max(0.0, size_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.0f} B" if unit == "B" else f"{val:.2f} {unit}" if val < 100 else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{val:.1f} TB"


def parse_iso_utc(value: str | None) -> datetime | None:
    """Parse ISO-8601 timestamps safely into timezone-aware UTC datetimes."""
    if not value:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                dt = datetime.strptime(raw, fmt)
                break
            except ValueError:
                dt = None  # type: ignore[assignment]
        if dt is None:
            return None
    if dt.tzinfo is None:
        return dt.astimezone().astimezone(timezone.utc)
    return dt.astimezone(timezone.utc)


def _float_env(env_vars: Mapping[str, Any], key: str) -> float | None:
    raw = env_vars.get(key)
    if raw is None or raw == "":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0.0 else None


def _int_env(env_vars: Mapping[str, Any], key: str) -> int | None:
    raw = env_vars.get(key)
    if raw is None or raw == "":
        return None
    try:
        val = int(float(raw))
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def parse_watchdog_line(line: str) -> dict[str, Any] | None:
    """Parse one line from ``logs/watchdog.log`` into structured telemetry."""
    clean = (line or "").strip()
    if not clean:
        return None
    m = _WATCHDOG_LINE_RE.match(clean)
    if not m:
        return None

    status = m.group("status")
    reasons_raw = (m.group("reasons") or "").strip()
    reasons = [r.strip() for r in reasons_raw.split(",") if r.strip()] if reasons_raw else []
    parts = [p.strip() for p in m.group("rest").split("|") if p.strip()]

    entry: dict[str, Any] = {
        "ts": m.group("ts"),
        "ok": status == "OK",
        "status": status,
        "reasons": reasons,
        "job": None,
        "extra_workers": 0,
        "idle": False,
        "pending": None,
        "done": None,
        "pid": None,
        "pid_alive": None,
        "syn": None,
        "ext": None,
        "gpu_pct": None,
        "vram_used_mib": None,
        "vram_total_mib": None,
        "power_w": None,
        "cpu_pct": None,
        "cu_balance": None,
        "cu_rate": None,
        "stalls": None,
        "probe_error": None,
        "raw": clean,
    }

    for part in parts:
        if mj := _JOB_FIELD_RE.match(part):
            entry["job"] = mj.group("job")
            entry["extra_workers"] = int(mj.group("extra") or 0)
        elif mi := _IDLE_FIELD_RE.match(part):
            entry["idle"] = True
            if mi.group("pending") is not None:
                entry["pending"] = int(mi.group("pending"))
            if mi.group("done") is not None:
                entry["done"] = int(mi.group("done"))
        elif mp := _PID_FIELD_RE.match(part):
            pid_raw = mp.group("pid")
            entry["pid"] = int(pid_raw) if pid_raw != "none" else None
            entry["pid_alive"] = mp.group("state") == "up"
        elif mg := _GPU_FIELD_RE.match(part):
            entry["gpu_pct"] = float(mg.group("pct"))
            entry["vram_used_mib"] = float(mg.group("used"))
            entry["vram_total_mib"] = float(mg.group("total")) if mg.group("total") else None
            entry["power_w"] = float(mg.group("power")) if mg.group("power") else None
        elif mc := _CPU_FIELD_RE.match(part):
            entry["cpu_pct"] = float(mc.group("pct"))
        elif mcu := _CU_FIELD_RE.match(part):
            entry["cu_balance"] = float(mcu.group("bal"))
            entry["cu_rate"] = float(mcu.group("rate")) if mcu.group("rate") else None
        elif ms := _STALLS_FIELD_RE.match(part):
            entry["stalls"] = int(ms.group(1))
        elif msyn := _SYN_FIELD_RE.match(part):
            entry["syn"] = int(msyn.group(1))
        elif mext := _EXT_FIELD_RE.match(part):
            entry["ext"] = int(mext.group(1))
        elif part.startswith("probe="):
            entry["probe_error"] = part[len("probe=") :].strip()

    return entry


def parse_watchdog_log(path: Path) -> list[dict[str, Any]]:
    """Parse all valid rows from ``watchdog.log``."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    for line in text.splitlines():
        parsed = parse_watchdog_line(line)
        if parsed is not None:
            rows.append(parsed)
    return rows


def parse_colab_sessions_output(text: str) -> list[dict[str, Any]]:
    """Parse read-only ``colab sessions`` output into GPU and CPU runtime descriptors."""
    sessions: list[dict[str, Any]] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        m = _SESSION_LINE_RE.match(line)
        if not m:
            continue
        raw_name = m.group("name").strip()
        endpoint = m.group("endpoint").strip()
        hw_raw = m.group("hw").strip()
        shape = m.group("shape").strip()
        variant = m.group("variant").strip()
        is_cpu = variant.upper() == "CPU" or hw_raw.lower() in ("none", "cpu", "")
        is_highram = "high" in shape.lower()

        if is_cpu:
            name = DEFAULT_CPU_SESSION if raw_name in ("?", "") and is_highram else raw_name
            spec = _SESSION_DEFAULTS["CPU_HIGH" if is_highram else "CPU_STD"]
            sessions.append(
                {
                    "name": name,
                    "endpoint": endpoint,
                    "hardware": "CPU High-RAM" if is_highram else "CPU",
                    "shape": shape,
                    "variant": "CPU",
                    "kind": "cpu",
                    "is_highram": is_highram,
                    "cu_rate": spec["cu_rate"],
                    "default_ram_gb": spec["ram_gb"],
                    "default_cpus": spec["cpus"],
                    "default_vram_gb": 0.0,
                }
            )
            continue

        hw_up = hw_raw.upper()
        if "H100" in hw_up or "H200" in hw_up:
            tier = "H100"
            spec = _SESSION_DEFAULTS["H100"]
        elif "A100" in hw_up:
            tier = "A100"
            spec = _SESSION_DEFAULTS["A100_HIGH" if is_highram else "A100_STD"]
        else:
            tier = "G4"
            spec = _SESSION_DEFAULTS["G4"]

        sessions.append(
            {
                "name": "g4_factory_w1" if raw_name in ("?", "") else raw_name,
                "endpoint": endpoint,
                "hardware": tier,
                "shape": shape,
                "variant": "GPU",
                "kind": "gpu",
                "is_highram": is_highram,
                "cu_rate": spec["cu_rate"],
                "default_ram_gb": spec["ram_gb"],
                "default_cpus": None,
                "default_vram_gb": spec["vram_gb"],
            }
        )
    return sessions


def parse_usage_safe(text: str) -> dict[str, Any]:
    """Wrap ``watchdog.parse_usage_text`` without raising."""
    return parse_usage_text(text or "")


def _find_recent_error(lines: Sequence[str]) -> str | None:
    for raw in reversed(lines[-45:]):
        ln = raw.strip()
        if not ln or "[Tier-2 DL WARN]" in ln:
            continue
        if ln.startswith(("│", "╰", "╭")):
            ln = ln.strip("│╰╭─ ")
        for rx in _ERROR_LINE_RES:
            m = rx.search(ln)
            if m:
                return m.group(1).strip()[:200]
    return None


def parse_job_progress(
    log_text: str,
    env_vars: Mapping[str, Any],
    *,
    max_hours: float,
    total_elapsed_h: float,
    attempt_elapsed_h: float,
    status: str,
) -> dict[str, Any]:
    """Extract active phase, progress fraction, rate, and ETA from a job log."""
    text = log_text or ""
    marker = "[colab] Parsing notebook"
    idx = text.rfind(marker)
    scoped = text[idx:] if idx >= 0 else text
    from_prior_slice = False

    def _has_progress(chunk: str) -> bool:
        return bool(
            _TIER2_PROG_RE.search(chunk)
            or _OPTUNA_FRAC_RE.search(chunk)
            or _OPTUNA_TRIAL_RE.search(chunk)
            or _SPLIT_FOLD_FRAC_RE.search(chunk)
            or _CV_FOLD_RE.search(chunk)
            or _EPOCH_RE.search(chunk)
            or _CU_PROGRESS_RE.search(chunk)
        )

    work_text = scoped
    if idx > 0 and not _has_progress(scoped) and _has_progress(text):
        work_text = text
        from_prior_slice = True

    cell_matches = list(_CELL_RE.finditer(work_text))
    cell_current = int(cell_matches[-1].group(1)) if cell_matches else None
    cell_total = int(cell_matches[-1].group(2)) if cell_matches else None
    cell_name = (cell_matches[-1].group(3) or "").strip() if cell_matches else None
    if not cell_matches and text != work_text:
        all_cells = list(_CELL_RE.finditer(text))
        if all_cells:
            cell_current = int(all_cells[-1].group(1))
            cell_total = int(all_cells[-1].group(2))
            cell_name = (all_cells[-1].group(3) or "").strip()

    tier2_pipe = list(_TIER2_PIPE_RE.finditer(work_text))
    tier2_pending = int(tier2_pipe[-1].group(1)) if tier2_pipe else None

    phase = f"Cell {cell_current}/{cell_total}" if cell_current and cell_total else ("Running" if status == "running" else status.title())
    unit: str | None = None
    source = "time"
    current: float | None = None
    total: float | None = None
    percent = 0.0
    sub_details: list[str] = []

    is_tier2_context = False
    t2_matches = list(_TIER2_PROG_RE.finditer(work_text))
    if t2_matches:
        m = t2_matches[-1]
        extracted = int(m.group(1))
        target = int(m.group(2))
        omni_graded = int(m.group(3))
        dl_err = int(m.group(4)) if m.group(4) is not None else 0
        omni_err = int(m.group(5)) if m.group(5) is not None else 0
        current = float(max(omni_graded, extracted))
        total = float(target if target > 0 else (tier2_pending or _int_env(env_vars, "M6_TIER2_MAX_CLIPS") or max(1, int(current))))
        unit = "clips"
        source = "tier2_clips"
        is_tier2_context = True
        phase = (
            f"Cell {cell_current}/{cell_total} · Tier-2 Extract+Omni"
            if cell_current and cell_total
            else "Tier-2 Extract+Omni"
        )
        sub_details.append(f"omni_graded={omni_graded:,}")
        sub_details.append(f"extracted={extracted:,}")
        if dl_err:
            sub_details.append(f"dl_err={dl_err}")
        if omni_err:
            sub_details.append(f"omni_err={omni_err}")
        if tier2_pending:
            sub_details.append(f"target={tier2_pending:,}")
    elif opt_frac := list(_OPTUNA_FRAC_RE.finditer(work_text)):
        m = opt_frac[-1]
        current = float(m.group(1))
        total = float(m.group(2))
        unit = "trials"
        source = "optuna"
        phase = f"Cell {cell_current}/{cell_total} · Optuna HPO" if cell_current and cell_total else "Optuna HPO"
    elif opt_tr := list(_OPTUNA_TRIAL_RE.finditer(work_text)):
        m = opt_tr[-1]
        current = float(m.group(1))
        denom = int(m.group(2)) if m.group(2) else (_int_env(env_vars, "META_VOL_OPTUNA_TRIALS") or _int_env(env_vars, "DC2_HPO_TRIALS"))
        if denom:
            total = float(denom)
            unit = "trials"
            source = "optuna"
            phase = f"Cell {cell_current}/{cell_total} · Optuna HPO" if cell_current and cell_total else "Optuna HPO"
    elif sf_frac := list(_SPLIT_FOLD_FRAC_RE.finditer(work_text)):
        m = sf_frac[-1]
        kind = m.group(1).lower()
        current = float(m.group(2))
        total = float(m.group(3))
        unit = "splits" if kind == "split" else "folds"
        source = unit
        label = "Split" if kind == "split" else "Fold"
        phase = f"Cell {cell_current}/{cell_total} · {label} {int(current)}/{int(total)}" if cell_current and cell_total else f"{label} {int(current)}/{int(total)}"
    elif cv_folds := list(_CV_FOLD_RE.finditer(work_text)):
        fold_num = int(cv_folds[-1].group(1))
        # Detect 0-indexed vs 1-indexed CV folds cleanly (seen in DataCrunch #2: Fold 0..4)
        all_nums = [int(x.group(1)) for x in cv_folds]
        is_zero_based = 0 in all_nums
        current = float(fold_num + 1 if is_zero_based else fold_num)
        inferred_total = max(5, int(current))
        total = float(inferred_total)
        unit = "folds"
        source = "folds"
        phase = f"Cell {cell_current}/{cell_total} · CV Fold {int(current)}/{inferred_total}" if cell_current and cell_total else f"CV Fold {int(current)}/{inferred_total}"
    elif ep_matches := list(_EPOCH_RE.finditer(work_text)):
        m = ep_matches[-1]
        current = float(m.group(1))
        total = float(m.group(2))
        unit = "epochs"
        source = "epochs"
        phase = f"Cell {cell_current}/{cell_total} · Epoch {int(current)}/{int(total)}" if cell_current and cell_total else f"Epoch {int(current)}/{int(total)}"
    elif cu_prog := list(_CU_PROGRESS_RE.finditer(work_text)):
        percent = max(0.0, min(100.0, float(cu_prog[-1].group(1))))
        current = percent
        total = 100.0
        unit = "%"
        source = "cu_progress"
    elif cell_current and cell_total:
        current = float(cell_current)
        total = float(cell_total)
        unit = "cells"
        source = "cells"

    phase_cap_h = _float_env(env_vars, "M6_TIER2_MAX_HOURS") if is_tier2_context or "M6_TIER2_MAX_HOURS" in env_vars else None
    job_cap_h = float(max_hours) if max_hours and max_hours > 0.0 else None
    effective_cap_h = phase_cap_h if (is_tier2_context and phase_cap_h) else (phase_cap_h or job_cap_h)

    if status == "done":
        percent = 100.0
        if current is None and total is None:
            current, total, unit = 100.0, 100.0, "%"
    elif current is not None and total is not None and total > 0.0:
        percent = max(0.0, min(100.0, (current / total) * 100.0))
    elif effective_cap_h and effective_cap_h > 0.0:
        percent = max(0.0, min(100.0, (total_elapsed_h / effective_cap_h) * 100.0))
        source = "time"
        unit = "hours"
        current = round(total_elapsed_h, 2)
        total = round(effective_cap_h, 2)

    if from_prior_slice:
        sub_details.append("from prior attempt log")

    rate_per_hr: float | None = None
    rate_eta_h: float | None = None
    if status == "running" and source in ("tier2_clips", "optuna", "splits", "folds", "epochs") and current and total and total > current and total_elapsed_h > 0.01:
        rate_per_hr = current / total_elapsed_h
        if rate_per_hr > 0.0:
            rate_eta_h = (total - current) / rate_per_hr

    cap_remaining_h: float | None = None
    if status == "running" and effective_cap_h and effective_cap_h > 0.0:
        cap_remaining_h = max(0.0, effective_cap_h - total_elapsed_h)

    eta_h: float | None = None
    eta_note = ""
    if status == "done":
        eta_h = 0.0
        eta_note = "completed"
    elif rate_eta_h is not None and cap_remaining_h is not None:
        if cap_remaining_h < rate_eta_h:
            eta_h = cap_remaining_h
            cap_label = f"{phase_cap_h:g}h Tier-2 cap" if (phase_cap_h and effective_cap_h == phase_cap_h) else f"{effective_cap_h:g}h cap"
            eta_note = f"to {cap_label} · rate ETA ~{rate_eta_h:.1f}h"
        else:
            eta_h = rate_eta_h
            eta_note = f"at {rate_per_hr:,.0f} {unit}/hr" if rate_per_hr and rate_per_hr >= 10 else f"at {rate_per_hr:.1f} {unit}/hr" if rate_per_hr else ""
    elif rate_eta_h is not None:
        eta_h = rate_eta_h
        eta_note = f"at {rate_per_hr:,.0f} {unit}/hr" if rate_per_hr and rate_per_hr >= 10 else f"at {rate_per_hr:.1f} {unit}/hr" if rate_per_hr else ""
    elif cap_remaining_h is not None:
        eta_h = cap_remaining_h
        cap_label = f"{phase_cap_h:g}h Tier-2 cap" if (phase_cap_h and effective_cap_h == phase_cap_h) else f"{effective_cap_h:g}h max"
        eta_note = f"to {cap_label}"

    # Format display label cleanly
    if source == "tier2_clips" and current is not None and total is not None:
        label = f"{int(current):,} / {int(total):,} clips ({percent:.1f}%)"
    elif source == "optuna" and current is not None and total is not None:
        label = f"{int(current)} / {int(total)} Optuna trials ({percent:.1f}%)"
    elif source in ("splits", "folds") and current is not None and total is not None:
        label = f"{unit.rstrip('s').title()} {int(current)} / {int(total)} ({percent:.1f}%)"
    elif source == "epochs" and current is not None and total is not None:
        label = f"Epoch {int(current)} / {int(total)} ({percent:.1f}%)"
    elif source == "cells" and current is not None and total is not None:
        label = f"Cell {int(current)} / {int(total)} ({percent:.1f}%)"
    elif source == "time" and effective_cap_h:
        label = f"{total_elapsed_h:.1f}h / {effective_cap_h:g}h ({percent:.1f}%)"
    else:
        label = f"{percent:.1f}%"

    lines = text.splitlines()
    recent_error = _find_recent_error(lines) if status == "running" or status == "failed" else None

    return {
        "phase": phase,
        "source": source,
        "unit": unit,
        "current": current,
        "total": total,
        "percent": round(percent, 1),
        "label": label,
        "sub_details": sub_details,
        "cell_current": cell_current,
        "cell_total": cell_total,
        "cell_name": cell_name,
        "total_elapsed_h": round(total_elapsed_h, 2),
        "attempt_elapsed_h": round(attempt_elapsed_h, 2),
        "eta_h": round(eta_h, 2) if eta_h is not None else None,
        "rate_eta_h": round(rate_eta_h, 2) if rate_eta_h is not None else None,
        "cap_remaining_h": round(cap_remaining_h, 2) if cap_remaining_h is not None else None,
        "phase_cap_h": phase_cap_h,
        "job_cap_h": job_cap_h,
        "eta_note": eta_note,
        "rate_per_hr": round(rate_per_hr, 1) if rate_per_hr is not None else None,
        "from_prior_slice": from_prior_slice,
        "recent_error": recent_error,
    }


def inspect_zip_file(path: Path, zip_cache: dict[str, tuple[int, int, dict[str, Any]]]) -> dict[str, Any]:
    """Read ZIP central directory cleanly with mtime/size caching (zero full CRC decompression)."""
    key = str(path)
    try:
        st = path.stat()
    except OSError:
        return {"name": path.name, "size_bytes": 0, "size_human": "0 B", "entry_count": 0, "valid": False}

    cached = zip_cache.get(key)
    if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]

    valid = False
    entry_count = 0
    try:
        with zipfile.ZipFile(path, "r") as zf:
            entry_count = len(zf.infolist())
            valid = True
    except (zipfile.BadZipFile, OSError, ValueError):
        valid = False

    info = {
        "name": path.name,
        "size_bytes": st.st_size,
        "size_human": format_bytes(st.st_size),
        "entry_count": entry_count,
        "valid": valid,
    }
    zip_cache[key] = (st.st_mtime_ns, st.st_size, info)
    return info


def _parse_metric_chips(output_dir: Path, log_tail: str) -> tuple[list[dict[str, str]], str | None]:
    """Extract up to 6 key metric chips and a concise summary highlight from benchmark JSON or log tail."""
    chips: list[dict[str, str]] = []
    seen_labels: set[str] = set()

    def _add(label: str, value: str) -> None:
        if label in seen_labels or len(chips) >= 6:
            return
        seen_labels.add(label)
        chips.append({"label": label, "value": value})

    # 1. DataCrunch / benchmark_report.json
    bench_path = output_dir / "benchmark_report.json"
    if bench_path.is_file():
        try:
            if bench_path.stat().st_size <= 262_144:
                data = json.loads(bench_path.read_text(encoding="utf-8", errors="replace"))
                oof = data.get("oof_ensemble") or {}
                if isinstance(oof, dict):
                    if oof.get("sharpe_ic") is not None:
                        _add("OOF Sharpe IC", f"{float(oof['sharpe_ic']):.4f}")
                    if oof.get("mean_ic") is not None:
                        _add("OOF Mean IC", f"{float(oof['mean_ic']):.4f}")
                    if oof.get("hit_rate") is not None:
                        _add("OOF Hit Rate", f"{float(oof['hit_rate']) * 100:.1f}%")
                hold = data.get("holdout_reduced_local") or {}
                if isinstance(hold, dict):
                    if hold.get("sharpe_ic") is not None:
                        _add("Holdout Sharpe", f"{float(hold['sharpe_ic']):.4f}")
                    if hold.get("mean_ic") is not None:
                        _add("Holdout IC", f"{float(hold['mean_ic']):.4f}")
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass

    # 2. frozen_benchmark.json (compact only)
    frozen_path = output_dir / "unpacked" / "frozen_benchmark.json"
    if frozen_path.is_file() and len(chips) < 6:
        try:
            if frozen_path.stat().st_size <= 65_536:
                fdata = json.loads(frozen_path.read_text(encoding="utf-8", errors="replace"))
                picks = (fdata.get("picks_baselines") or {}).get("frozen_holdout") or {}
                if isinstance(picks, dict):
                    judge = picks.get("judge_score") or {}
                    if isinstance(judge, dict) and judge.get("roc_auc") is not None:
                        _add("Judge AUC", f"{float(judge['roc_auc']):.4f}")
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass

    # 3. Log tail regexes matching real ColabGPU job outputs
    tail = log_tail or ""
    patterns: tuple[tuple[str, str, Any], ...] = (
        ("Val Macro F1", r"val_macro_f1=([0-9.]+)", lambda m: f"{float(m.group(1)):.4f}"),
        ("Anchor Rec", r"anchor_rec=([0-9.]+)", lambda m: f"{float(m.group(1)) * 100:.1f}%"),
        ("FAR", r"\bfar=([0-9.]+)", lambda m: f"{float(m.group(1)) * 100:.2f}%"),
        ("ECE", r"\bECE=([0-9.]+)", lambda m: f"{float(m.group(1)):.4f}"),
        ("Val Brier", r"val_brier=([0-9.]+)", lambda m: f"{float(m.group(1)):.4f}"),
        ("Val Meta", r"val_meta=([+-]?[0-9.]+)", lambda m: m.group(1)),
        ("OOF AUC", r"OOF AUC=([0-9.]+)", lambda m: f"{float(m.group(1)):.4f}"),
        ("ROC +1s", r"ml2_cross_venue\s+\+1s\s*\|\s*ROC=([0-9.]+)", lambda m: f"{float(m.group(1)):.4f}"),
        ("ROC +5s", r"ml2_cross_venue\s+\+5s\s*\|\s*ROC=([0-9.]+)", lambda m: f"{float(m.group(1)):.4f}"),
        ("CPU p50", r"p50=([0-9.]+)\s*ms", lambda m: f"{float(m.group(1)):.2f} ms"),
        ("CPU p95", r"p95=([0-9.]+)\s*ms", lambda m: f"{float(m.group(1)):.2f} ms"),
        ("INT8", r"INT8=([0-9.]+)\s*MB", lambda m: f"{float(m.group(1)):.1f} MB"),
        ("Graded Rows", r"'graded_rows':\s*(\d+)", lambda m: f"{int(m.group(1)):,}"),
        ("Teacher AUC", r"'blind_teacher_hit_flop_auc':\s*([0-9.]+)", lambda m: f"{float(m.group(1)):.4f}"),
        ("Taste Weight", r"'taste_weight':\s*([0-9.]+)", lambda m: m.group(1)),
        ("Bench Runs", r"Completed\s+(\d+)\s+ML-2 benchmark runs", lambda m: f"{int(m.group(1))} runs"),
    )
    for label, rx, fmt in patterns:
        if len(chips) >= 6:
            break
        matches = list(re.finditer(rx, tail))
        if matches:
            try:
                _add(label, fmt(matches[-1]))
            except (ValueError, IndexError):
                pass

    summary_line: str | None = None
    found = list(_EXPORT_LINE_RE.finditer(tail))
    if found:
        summary_line = re.sub(r"\s+", " ", found[-1].group(1)).strip()[:180]
    elif dm := list(_DONE_BENCH_RE.finditer(tail)):
        m = dm[-1]
        summary_line = f"Completed {m.group(1)} {m.group(2)}" + (f" in {m.group(3)}" if m.group(3) else "")

    return chips, summary_line


def extract_export_summary(
    job_name: str,
    output_dir: Path,
    log_text: str,
    zip_cache: dict[str, tuple[int, int, dict[str, Any]]],
) -> dict[str, Any]:
    """Gather verified ZIP list, metric chips, and highlight snippet for one completed job."""
    zips: list[dict[str, Any]] = []
    if output_dir.is_dir():
        candidates: list[Path] = sorted(output_dir.glob("*.zip"))
        bundle_dir = output_dir / "bundle"
        if bundle_dir.is_dir():
            candidates.extend(sorted(bundle_dir.glob("*.zip")))
        seen: set[Path] = set()
        for zp in candidates:
            if zp in seen or not zp.is_file():
                continue
            seen.add(zp)
            zips.append(inspect_zip_file(zp, zip_cache))

    metrics, summary_line = _parse_metric_chips(output_dir, log_text[-65_536:])
    return {
        "job_name": job_name,
        "zips": zips,
        "zip_count": len(zips),
        "all_zips_valid": bool(zips) and all(z["valid"] for z in zips),
        "metrics": metrics,
        "summary_line": summary_line,
    }


def parse_cpu_sidecar_log_specs(log_text: str) -> dict[str, Any]:
    """Extract CPU count / mode / RAM metadata from a CPU sidecar job log."""
    info: dict[str, Any] = {}
    if m := list(_CPU_ENV_RE.finditer(log_text or "")):
        info["mode"] = m[-1].group(1)
        info["cpus"] = int(m[-1].group(2))
    if m := list(_CPU_SPEC_RE.finditer(log_text or "")):
        info["cpus"] = int(m[-1].group(1))
        info["ram_gb"] = float(m[-1].group(2))
    return info


def extract_milestones(
    *,
    running_logs: Mapping[str, str],
    jobs: Sequence[Mapping[str, Any]],
    exports_by_job: Mapping[str, Mapping[str, Any]],
    daemon_tail: str,
    watchdog_rows: Sequence[Mapping[str, Any]],
    cpu_log_name: str | None = None,
    cpu_log_tail: str = "",
    limit: int = 40,
) -> list[dict[str, Any]]:
    """Build a newest-first milestone/activity feed combining live logs, queue, daemon, and watchdog."""
    events: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _push(ts: str | None, kind: str, badge: str, title: str, detail: str, job: str | None = None, dedupe: str = "") -> None:
        key = dedupe or f"{kind}:{job}:{title}:{detail}"
        if key in seen_keys:
            return
        seen_keys.add(key)
        events.append(
            {
                "id": key,
                "ts": ts or "",
                "sort_ts": _sort_key_ts(ts),
                "kind": kind,
                "badge": badge,
                "title": title,
                "detail": detail[:180],
                "job": job,
            }
        )

    # 1. Active job log milestones (clip checkpoints every 250 + latest, cells, folds, trials, exports)
    for job_name, log_text in running_logs.items():
        job_ts = next((j.get("started_at") or "" for j in jobs if j.get("name") == job_name), "")
        t2 = list(_TIER2_PROG_RE.finditer(log_text))
        if t2:
            emitted_buckets: set[int] = set()
            chosen: list[re.Match[str]] = []
            for m in t2:
                ext_val = int(m.group(1))
                bucket = ext_val // 250
                if bucket > 0 and bucket not in emitted_buckets:
                    emitted_buckets.add(bucket)
                    chosen.append(m)
            if not chosen or chosen[-1] is not t2[-1]:
                chosen.append(t2[-1])
            for m in chosen[-6:]:
                ext_val, target_val, omni_val = int(m.group(1)), int(m.group(2)), int(m.group(3))
                pct = (max(ext_val, omni_val) / target_val * 100.0) if target_val else 0.0
                _push(
                    job_ts,
                    "progress",
                    "CLIPS",
                    f"{job_name}: {ext_val:,}/{target_val:,} clips",
                    f"{pct:.1f}% · omni_graded={omni_val:,}",
                    job=job_name,
                    dedupe=f"clips:{job_name}:{ext_val}",
                )
        for cm in list(_CELL_RE.finditer(log_text))[-3:]:
            name_part = f" ({cm.group(3).strip()})" if cm.group(3) else ""
            _push(
                job_ts,
                "cell",
                "CELL",
                f"{job_name}: cell {cm.group(1)}/{cm.group(2)}",
                f"Executing notebook cell{name_part}",
                job=job_name,
                dedupe=f"cell:{job_name}:{cm.group(1)}/{cm.group(2)}",
            )
        for fm in list(_CV_FOLD_RE.finditer(log_text))[-3:]:
            _push(
                job_ts,
                "fold",
                "FOLD",
                f"{job_name}: fold {fm.group(1)}",
                "Cross-validation fold reached",
                job=job_name,
                dedupe=f"fold:{job_name}:{fm.group(1)}",
            )
        for om in list(_OPTUNA_FRAC_RE.finditer(log_text))[-2:]:
            _push(
                job_ts,
                "trial",
                "TRIAL",
                f"{job_name}: {om.group(1)}/{om.group(2)} Optuna trials",
                "Hyperparameter search checkpoint",
                job=job_name,
                dedupe=f"opt:{job_name}:{om.group(1)}",
            )

    # 2. Completed exports from SQLite
    for job in jobs:
        if job.get("status") != "done":
            continue
        name = str(job["name"])
        exp = exports_by_job.get(name) or {}
        zips = exp.get("zips") or []
        zip_note = f"{len(zips)} verified zip(s)" if zips else "completed"
        if zips:
            zip_note = f"{zips[0]['name']} ({zips[0]['size_human']})"
        cu_val = float(job.get("cu_estimate") or 0.0)
        _push(
            job.get("finished_at") or job.get("updated_at"),
            "export",
            "EXPORT",
            f"Finished {name}",
            f"{job.get('project')} · {cu_val:.2f} CU · {zip_note}",
            job=name,
            dedupe=f"done:{name}",
        )

    # 3. Daemon events (starts, completions, errors, packed batches)
    for ln in (daemon_tail or "").splitlines()[-40:]:
        m = _DAEMON_LINE_RE.match(ln.strip())
        if not m:
            continue
        ts, msg = m.group("ts"), m.group("msg").strip()
        if msg.startswith("Starting job"):
            _push(ts, "daemon", "START", "Worker started job", msg, dedupe=f"dm:{ts}:{msg[:40]}")
        elif msg.startswith(("Completed job", "Completed packed job")):
            _push(ts, "export", "DONE", "Worker finished job", msg, dedupe=f"dm:{ts}:{msg[:40]}")
        elif msg.startswith(("Packing ", "Stopping Colab")):
            _push(ts, "daemon", "VM", "VM lifecycle event", msg, dedupe=f"dm:{ts}:{msg[:40]}")
        elif "error ->" in msg.lower():
            _push(ts, "warn", "RETRY", "Worker reported retry/error", msg[:140], dedupe=f"dm:{ts}:{msg[:40]}")

    # 4. CPU sidecar log highlights
    if cpu_log_name and cpu_log_tail:
        specs = parse_cpu_sidecar_log_specs(cpu_log_tail)
        if specs:
            _push(
                "",
                "cpu",
                "CPU",
                f"Sidecar {cpu_log_name}",
                f"mode={specs.get('mode', 'cpu_highram')} · cpus={specs.get('cpus', 8)}",
                job=cpu_log_name,
                dedupe=f"cpu:{cpu_log_name}",
            )

    # 5. Watchdog status transitions (last 80 rows)
    prev_status: str | None = None
    prev_idle: bool | None = None
    for row in watchdog_rows[-80:]:
        cur_status = "OK" if row.get("ok") else "BAD"
        cur_idle = bool(row.get("idle"))
        ts = str(row.get("ts") or "")
        if prev_status is not None and cur_status != prev_status:
            reasons = ", ".join(row.get("reasons") or [])
            badge = "ALERT" if cur_status == "BAD" else "RECOVER"
            kind = "warn" if cur_status == "BAD" else "ok"
            _push(
                ts,
                kind,
                badge,
                f"Watchdog {prev_status} → {cur_status}",
                reasons or str(row.get("job") or "factory"),
                job=row.get("job"),
                dedupe=f"wd:{ts}:{cur_status}:{reasons}",
            )
        elif prev_idle is not None and cur_idle != prev_idle:
            _push(
                ts,
                "daemon",
                "IDLE" if cur_idle else "ACTIVE",
                "Watchdog saw idle queue" if cur_idle else f"Watchdog tracking {row.get('job')}",
                f"cu={row.get('cu_balance') or '?'}",
                job=row.get("job"),
                dedupe=f"wd_idle:{ts}:{cur_idle}",
            )
        prev_status = cur_status
        prev_idle = cur_idle

    events.sort(key=lambda e: e["sort_ts"], reverse=True)
    for ev in events:
        ev.pop("sort_ts", None)
    return events[:limit]


def _sort_key_ts(ts: str | None) -> float:
    dt = parse_iso_utc(ts)
    if dt is None:
        return 0.0
    return dt.timestamp()
