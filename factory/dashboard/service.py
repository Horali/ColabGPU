"""Read-only data service and background WSL poller for the ColabGPU dashboard."""

from __future__ import annotations

import json
import os
import re
import shlex
import sqlite3
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from .. import DEFAULT_CU_CAP
from ..colab_runner import GPU_CU_RATES, WSL_DISTRO, WSL_ENV_SCRIPT
from ..cpu_runner import CPU_HIGHRAM_CU_RATE, DEFAULT_CPU_SESSION
from ..watchdog import WORKER_1_CONFIG_WSL, is_pid_alive
from .parsers import (
    extract_export_summary,
    extract_milestones,
    parse_colab_sessions_output,
    parse_cpu_sidecar_job,
    parse_iso_utc,
    parse_job_progress,
    parse_usage_safe,
    parse_watchdog_log,
)

_MAX_TAIL_READ_BYTES = 262_144
_MAX_PROGRESS_READ_BYTES = 262_144
_MIN_WSL_POLL_INTERVAL_S = 20.0
_WSL_CMD_TIMEOUT_S = 12.0

_CPU_START = re.compile(r"Starting isolated High-RAM CPU session '([^']+)'")
_UPLOAD_PART_RE = re.compile(r"[/\\](chunk_[\w.-]+)[/\\].*?\.part(\d+).*?/content/jobs/([\w.-]+)/")


def _upload_progress(logs_dir: Path, lines: list[str]) -> dict[str, tuple[int, int]]:
    """Match each zero-based part to its own staging folder and remote job."""
    chunks = {}
    for line in lines:
        match = _UPLOAD_PART_RE.search(line)
        if match and " upload " in line:
            folder, index, job = match.groups()
            total = sum(1 for _ in (logs_dir / folder).glob("*.part*"))
            if total:
                chunks[job] = (min(int(index), total), total)
    return chunks


def _probe_uploads(logs_dir: Path) -> dict[str, tuple[int, int]]:
    if os.name != "nt":
        return {}
    no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Get-CimInstance Win32_Process -Filter \"Name='wsl.exe'\" | Select-Object -ExpandProperty CommandLine",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3.0,
            stdin=subprocess.DEVNULL,
            creationflags=no_window,
        )
        if proc.returncode == 0:
            return _upload_progress(logs_dir, proc.stdout.splitlines())
    except (OSError, subprocess.SubprocessError):
        pass
    return {}


def _read_tail_bytes(path: Path, max_bytes: int = _MAX_TAIL_READ_BYTES) -> tuple[str, int]:
    """Read up to the last ``max_bytes`` of a file without loading giant logs into RAM."""
    if not path.is_file():
        return "", 0
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
                raw = fh.read(max_bytes)
                nl = raw.find(b"\n")
                if 0 <= nl < 2048:
                    raw = raw[nl + 1 :]
            else:
                raw = fh.read(size)
        return raw.decode("utf-8", errors="replace"), size
    except OSError:
        return "", 0


def _read_head_and_tail(path: Path, head_bytes: int = 32_768, tail_bytes: int = _MAX_PROGRESS_READ_BYTES) -> tuple[str, int]:
    """Read head + tail for large logs so cell markers & Tier-2 target headers remain visible."""
    if not path.is_file():
        return "", 0
    try:
        size = path.stat().st_size
        if size <= head_bytes + tail_bytes:
            return path.read_bytes().decode("utf-8", errors="replace"), size
        with path.open("rb") as fh:
            head = fh.read(head_bytes)
            fh.seek(max(head_bytes, size - tail_bytes))
            tail = fh.read(tail_bytes)
            nl = tail.find(b"\n")
            if 0 <= nl < 2048:
                tail = tail[nl + 1 :]
        return (head + b"\n" + tail).decode("utf-8", errors="replace"), size
    except OSError:
        return "", 0


def _read_tail_lines(path: Path, tail: int = 200, max_bytes: int = _MAX_TAIL_READ_BYTES) -> tuple[list[str], int]:
    text, size = _read_tail_bytes(path, max_bytes=max_bytes)
    if not text:
        return [], size
    lines = text.splitlines()
    return lines[-max(1, min(1000, int(tail))) :], size


def _read_log_delta(path: Path, offset: int, max_bytes: int = 65_536) -> tuple[list[str], int, bool]:
    """Return ``(new_lines, new_offset, rotated)`` for incremental SSE streaming."""
    if not path.is_file():
        return [], 0, offset > 0
    try:
        size = path.stat().st_size
        if size < offset:
            lines, new_size = _read_tail_lines(path, tail=200)
            return lines, new_size, True
        if size == offset:
            return [], offset, False
        to_read = min(max_bytes, size - offset)
        read_start = max(offset, size - to_read)
        with path.open("rb") as fh:
            fh.seek(read_start)
            raw = fh.read(size - read_start)
        text = raw.decode("utf-8", errors="replace")
        return text.splitlines(), size, (read_start > offset)
    except OSError:
        return [], offset, False


def default_readonly_wsl_probe() -> dict[str, Any]:
    """Run strictly read-only ``colab sessions`` and ``colab usage`` in WSL2 Ubuntu (0 CU)."""
    no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result: dict[str, Any] = {
        "sessions": [],
        "usage": {},
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "error": None,
    }
    errors: list[str] = []

    def _run_ro(subcmd: str) -> str:
        bash = f"source {shlex.quote(WSL_ENV_SCRIPT)} && {subcmd}"
        proc = subprocess.run(
            ["wsl.exe", "-d", WSL_DISTRO, "--", "bash", "-c", bash],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_WSL_CMD_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
            creationflags=no_window,
        )
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:160])
        return proc.stdout or ""

    try:
        sess_out = _run_ro(f"colab --config {shlex.quote(WORKER_1_CONFIG_WSL)} sessions")
        result["sessions"] = parse_colab_sessions_output(sess_out)
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        errors.append(f"sessions: {str(exc)[:100]}")

    try:
        usage_out = _run_ro(f"colab --config {shlex.quote(WORKER_1_CONFIG_WSL)} usage")
        result["usage"] = parse_usage_safe(usage_out)
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        errors.append(f"usage: {str(exc)[:100]}")

    if errors:
        result["error"] = "; ".join(errors)
    return result


class DashboardService:
    """Thread-safe, strictly read-only aggregator over live ColabGPU state."""

    def __init__(
        self,
        factory_root: Path,
        *,
        cu_cap: float = DEFAULT_CU_CAP,
        wsl_poll_interval_s: float = 25.0,
        enable_wsl: bool = True,
        wsl_probe_fn: Callable[[], dict[str, Any]] | None = None,
        upload_chunk_probe_fn: Callable[[Path, str], tuple[int, int] | None] | None = None,
        pid_alive_fn: Callable[[int], bool] = is_pid_alive,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.factory_root = Path(factory_root).resolve()
        self.db_path = self.factory_root / "queue" / "g4_factory.sqlite3"
        self.queue_dir = self.factory_root / "queue"
        self.logs_dir = self.factory_root / "logs"
        self.outputs_dir = self.factory_root / "outputs"
        self.watchdog_log_path = self.logs_dir / "watchdog.log"
        self.watchdog_state_path = self.queue_dir / "watchdog_state.json"

        self.cu_cap = float(cu_cap)
        self.wsl_poll_interval_s = max(_MIN_WSL_POLL_INTERVAL_S, float(wsl_poll_interval_s))
        self.enable_wsl = bool(enable_wsl)
        self._wsl_probe_fn = wsl_probe_fn or default_readonly_wsl_probe
        self._upload_chunk_probe_fn = upload_chunk_probe_fn
        self._pid_alive_fn = pid_alive_fn
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self.started_monotonic = time.monotonic()

        self._lock = threading.Lock()
        self._wsl_cache: dict[str, Any] = {
            "sessions": [],
            "usage": {},
            "updated_at": None,
            "error": None if enable_wsl else "wsl_disabled",
            "source": "watchdog_fallback",
        }
        self._upload_chunks: dict[str, tuple[int, int] | None] = {}
        self._stop_event = threading.Event()
        self._poller_thread: threading.Thread | None = None

        self._wd_cache: tuple[int, int, list[dict[str, Any]]] | None = None
        self._export_cache: dict[str, tuple[tuple[int, int, int, int], dict[str, Any]]] = {}
        self._zip_cache: dict[str, tuple[int, int, dict[str, Any]]] = {}

    def start_background_poller(self) -> None:
        """Start the throttled read-only WSL polling daemon thread if enabled."""
        if not self.enable_wsl or (self._poller_thread and self._poller_thread.is_alive()):
            return
        self._stop_event.clear()
        self._poller_thread = threading.Thread(target=self._poll_loop, name="colabgpu-wsl-poller", daemon=True)
        self._poller_thread.start()

    def stop(self) -> None:
        """Stop the background poller cleanly."""
        self._stop_event.set()
        if self._poller_thread and self._poller_thread.is_alive():
            self._poller_thread.join(timeout=1.5)

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            self.poll_wsl_once()
            if self._stop_event.wait(self.wsl_poll_interval_s):
                break

    def poll_wsl_once(self) -> dict[str, Any]:
        """Run one read-only WSL probe and update the thread-safe cache."""
        try:
            res = self._wsl_probe_fn()
            payload = {
                "sessions": list(res.get("sessions") or []),
                "usage": dict(res.get("usage") or {}),
                "updated_at": res.get("updated_at") or self._now_utc().strftime("%Y-%m-%dT%H:%M:%SZ"),
                "error": res.get("error"),
                "source": "wsl_live" if (res.get("sessions") or res.get("usage")) else "watchdog_fallback",
            }
        except Exception as exc:
            payload = {
                "sessions": [],
                "usage": {},
                "updated_at": self._now_utc().strftime("%Y-%m-%dT%H:%M:%SZ"),
                "error": str(exc)[:160],
                "source": "watchdog_fallback",
            }
        with self._lock:
            # Keep last good usage/sessions if a transient poll errored
            if not payload["sessions"] and payload["error"] and self._wsl_cache.get("sessions"):
                payload["sessions"] = self._wsl_cache["sessions"]
                payload["source"] = "wsl_stale"
            if not payload["usage"] and payload["error"] and self._wsl_cache.get("usage"):
                payload["usage"] = self._wsl_cache["usage"]
            self._wsl_cache = payload
        # Sample all uploads once per background poll, never on HTTP threads.
        chunks = {}
        if payload["sessions"]:
            if self._upload_chunk_probe_fn:
                for path in self._cpu_logs([]).values():
                    name = path.stem[4:]
                    chunks[name] = self._upload_chunk_probe_fn(self.logs_dir, name)
            elif self.enable_wsl:
                chunks = _probe_uploads(self.logs_dir)
        with self._lock:
            self._upload_chunks = chunks
        return dict(payload)

    def _now_utc(self) -> datetime:
        dt = self._now_fn()
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    def _connect_readonly(self) -> sqlite3.Connection | None:
        """Open ``g4_factory.sqlite3`` strictly read-only (`?mode=ro` + `PRAGMA query_only = ON`)."""
        if not self.db_path.is_file():
            return None
        uri = self.db_path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")
        return conn

    def _load_db_state(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float, int]:
        """Return ``(jobs, ledger_rows, total_cu_used, session_count)`` strictly read-only."""
        try:
            conn = self._connect_readonly()
        except sqlite3.Error:
            return [], [], 0.0, 0
        if conn is None:
            return [], [], 0.0, 0

        try:
            job_rows = conn.execute(
                """
                SELECT id, name, project, priority, status, gpu, max_hours, retries, max_retries,
                       cu_estimate, started_at, finished_at, worker_id, last_error, log_path,
                       created_at, updated_at, env_vars
                FROM jobs
                ORDER BY priority ASC, id ASC
                """
            ).fetchall()
            jobs: list[dict[str, Any]] = []
            for r in job_rows:
                try:
                    env_obj = json.loads(r["env_vars"] or "{}")
                    if not isinstance(env_obj, dict):
                        env_obj = {}
                except json.JSONDecodeError:
                    env_obj = {}
                jobs.append(
                    {
                        "id": int(r["id"]),
                        "name": str(r["name"]),
                        "project": str(r["project"]),
                        "priority": int(r["priority"]),
                        "status": str(r["status"]),
                        "gpu": str(r["gpu"]),
                        "max_hours": float(r["max_hours"] or 0.0),
                        "retries": int(r["retries"] or 0),
                        "max_retries": int(r["max_retries"] or 0),
                        "cu_estimate": float(r["cu_estimate"] or 0.0),
                        "started_at": r["started_at"],
                        "finished_at": r["finished_at"],
                        "worker_id": int(r["worker_id"]) if r["worker_id"] is not None else None,
                        "last_error": r["last_error"],
                        "log_path": r["log_path"],
                        "created_at": str(r["created_at"] or ""),
                        "updated_at": str(r["updated_at"] or ""),
                        "env_vars": {str(k): str(v) for k, v in env_obj.items()},
                    }
                )

            ledger_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT id, session_name, worker_id, gpu_type, started_at, stopped_at, estimated_cu, job_name FROM cu_ledger ORDER BY id ASC"
                ).fetchall()
            ]
            total_cu = float(conn.execute("SELECT COALESCE(SUM(estimated_cu), 0.0) FROM cu_ledger").fetchone()[0])
            session_count = int(conn.execute("SELECT COUNT(*) FROM cu_ledger").fetchone()[0])
            return jobs, ledger_rows, total_cu, session_count
        except sqlite3.Error:
            return [], [], 0.0, 0
        finally:
            conn.close()

    def _load_watchdog_rows(self) -> list[dict[str, Any]]:
        if not self.watchdog_log_path.is_file():
            return []
        try:
            st = self.watchdog_log_path.stat()
        except OSError:
            return []
        with self._lock:
            if self._wd_cache and self._wd_cache[0] == st.st_mtime_ns and self._wd_cache[1] == st.st_size:
                return self._wd_cache[2]
        rows = parse_watchdog_log(self.watchdog_log_path)
        with self._lock:
            self._wd_cache = (st.st_mtime_ns, st.st_size, rows)
        return rows

    def _load_watchdog_state(self) -> dict[str, Any]:
        if not self.watchdog_state_path.is_file():
            return {}
        try:
            data = json.loads(self.watchdog_state_path.read_text(encoding="utf-8", errors="replace"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _load_workers(self) -> list[dict[str, Any]]:
        workers: list[dict[str, Any]] = []
        if not self.queue_dir.is_dir():
            return workers
        for pf in sorted(self.queue_dir.glob("worker_*.pid")):
            pid_val: int | None = None
            alive = False
            try:
                raw = pf.read_text(encoding="utf-8", errors="replace").strip()
                pid_val = int(raw) if raw else None
                alive = bool(pid_val and self._pid_alive_fn(pid_val))
            except (OSError, ValueError):
                pid_val = None
            workers.append(
                {
                    "name": pf.stem,
                    "label": pf.stem.replace("_", " ").title(),
                    "pid": pid_val,
                    "alive": alive,
                }
            )
        return workers

    def _job_log_path(self, job: Mapping[str, Any]) -> Path:
        raw_log = job.get("log_path")
        if raw_log:
            cand = Path(str(raw_log))
            if cand.is_file():
                # Only permit reading logs inside this factory's logs dir
                try:
                    if cand.resolve().is_relative_to(self.logs_dir.resolve()):
                        return cand
                except ValueError:
                    pass
        return self.logs_dir / f"job_{job['name']}.log"

    def _cpu_logs(self, jobs: list[dict[str, Any]]) -> dict[str, Path]:
        """Find the latest run per isolated CPU session, newest first."""
        known = {j["name"] for j in jobs}
        paths = [p for p in self.logs_dir.glob("job_*.log") if p.stem[4:] not in known]
        logs = {}
        seen = set()
        for path in sorted(paths, key=lambda p: p.stat().st_mtime_ns, reverse=True):
            try:
                with path.open(encoding="utf-8", errors="replace") as stream:
                    match = _CPU_START.search(stream.read(4096))
                if not match or match[1] in seen:
                    continue
                seen.add(match[1])
                tail, _ = _read_tail_bytes(path, 4096)
                if "Stopped '" not in tail and "Stopping ONLY isolated" not in tail:
                    logs[match[1]] = path
            except OSError:
                continue
        return logs

    def _find_latest_cpu_sidecar_log(self, jobs: list[dict[str, Any]]) -> Path | None:
        if not self.logs_dir.is_dir():
            return None
        known_job_names = {j["name"] for j in jobs}
        candidates: list[Path] = []
        for lf in self.logs_dir.glob("job_*.log"):
            stem = lf.stem[4:]  # strip 'job_'
            low = stem.lower()
            if stem not in known_job_names and ("cpu" in low or "sidecar" in low):
                candidates.append(lf)
        if not candidates:
            return None
        return max(candidates, key=lambda p: p.stat().st_mtime_ns)

    def _resolve_log_source(self, source: str, jobs: list[dict[str, Any]] | None = None) -> tuple[str, str, Path | None]:
        """Resolve a strictly whitelisted log source key into ``(key, label, path)``."""
        key = (source or "active").strip()
        if jobs is None:
            jobs, _, _, _ = self._load_db_state()

        if key == "active":
            running = [j for j in jobs if j["status"] == "running"]
            if running:
                target = self._job_log_path(running[0])
                return "active", f"Active Job · {running[0]['name']}", target
            # Fallback to most recently modified job log
            if self.logs_dir.is_dir():
                jlogs = sorted(self.logs_dir.glob("job_*.log"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
                if jlogs:
                    return "active", f"Latest Job · {jlogs[0].stem[4:]}", jlogs[0]
            return "active", "Active Job", None

        if key == "watchdog":
            return "watchdog", "Watchdog", self.watchdog_log_path if self.watchdog_log_path.is_file() else None

        if key == "worker_1":
            p = self.logs_dir / "daemon_w1.log"
            return "worker_1", "Worker 1 Daemon", p if p.is_file() else None

        if key == "cpu_sidecar":
            p = self._find_latest_cpu_sidecar_log(jobs)
            label = f"CPU Sidecar · {p.stem[4:]}" if p else "CPU Sidecar"
            return "cpu_sidecar", label, p

        if key.startswith("job:"):
            stem = key[4:].strip()
            if not stem or "/" in stem or "\\" in stem or ".." in stem or not all(c.isalnum() or c in "._-" for c in stem):
                raise ValueError(f"Invalid log source: {source!r}")
            p = self.logs_dir / f"job_{stem}.log"
            if p.is_file() and p.resolve().is_relative_to(self.logs_dir.resolve()):
                return key, f"Job · {stem}", p
            raise FileNotFoundError(f"Job log not found: {stem}")

        raise ValueError(f"Unknown log source: {source!r}")

    def list_log_sources(self, jobs: list[dict[str, Any]] | None = None) -> list[dict[str, str]]:
        if jobs is None:
            jobs, _, _, _ = self._load_db_state()
        running = [j for j in jobs if j["status"] == "running"]
        cpu_log = self._find_latest_cpu_sidecar_log(jobs)
        sources = [
            {"id": "active", "label": f"Active Job ({running[0]['name']})" if running else "Active Job", "group": "primary"},
            {"id": "watchdog", "label": "Watchdog", "group": "primary"},
            {"id": "worker_1", "label": "Worker 1", "group": "primary"},
            {"id": "cpu_sidecar", "label": f"CPU Sidecar ({cpu_log.stem[4:]})" if cpu_log else "CPU Sidecar", "group": "primary"},
        ]
        if self.logs_dir.is_dir():
            for lf in sorted(self.logs_dir.glob("job_*.log"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
                stem = lf.stem[4:]
                sources.append({"id": f"job:{stem}", "label": stem, "group": "jobs"})
        return sources

    def get_logs(self, source: str = "active", tail: int = 220) -> dict[str, Any]:
        """Fetch the tail of one whitelisted log source."""
        key, label, path = self._resolve_log_source(source)
        if path is None or not path.is_file():
            return {"source": key, "label": label, "path_name": None, "lines": [], "offset": 0, "exists": False}
        lines, size = _read_tail_lines(path, tail=tail)
        return {
            "source": key,
            "label": label,
            "path_name": path.name,
            "lines": lines,
            "offset": size,
            "exists": True,
        }

    def get_log_delta(self, source: str, offset: int, last_path_name: str | None) -> tuple[str, dict[str, Any]]:
        """Read incremental log updates or emit ``log_init`` if active target switched/rotated."""
        key, label, path = self._resolve_log_source(source)
        if path is None or not path.is_file():
            return "log_init", {"source": key, "label": label, "path_name": None, "lines": [], "offset": 0, "exists": False}
        if last_path_name != path.name:
            lines, size = _read_tail_lines(path, tail=220)
            return "log_init", {
                "source": key,
                "label": label,
                "path_name": path.name,
                "lines": lines,
                "offset": size,
                "exists": True,
            }
        new_lines, new_size, rotated = _read_log_delta(path, offset)
        if rotated:
            lines, size = _read_tail_lines(path, tail=220)
            return "log_init", {
                "source": key,
                "label": label,
                "path_name": path.name,
                "lines": lines,
                "offset": size,
                "exists": True,
            }
        return "log_append", {
            "source": key,
            "label": label,
            "path_name": path.name,
            "lines": new_lines,
            "offset": new_size,
            "exists": True,
        }

    def _compute_job_elapsed_hours(
        self,
        job: Mapping[str, Any],
        ledger_rows: list[dict[str, Any]],
        now_utc: datetime,
    ) -> tuple[float, float, float]:
        """Return ``(total_elapsed_h, attempt_elapsed_h, total_cu_for_job)`` including prior retry ledger rows."""
        started_dt = parse_iso_utc(job.get("started_at"))
        finished_dt = parse_iso_utc(job.get("finished_at"))
        created_dt = parse_iso_utc(job.get("created_at"))
        name = str(job["name"])
        status = str(job["status"])

        if status == "done" and started_dt and finished_dt:
            attempt_h = max(0.0, (finished_dt - started_dt).total_seconds() / 3600.0)
        elif status == "running" and started_dt:
            attempt_h = max(0.0, (now_utc - started_dt).total_seconds() / 3600.0)
        else:
            attempt_h = 0.0

        prior_h = 0.0
        ledger_cu_sum = 0.0
        for row in ledger_rows:
            jname = str(row.get("job_name") or "")
            parts = [p.strip() for p in jname.split("+") if p.strip()]
            if name not in parts:
                continue
            share_cu = float(row.get("estimated_cu") or 0.0) / max(1, len(parts))
            ledger_cu_sum += share_cu
            if status != "running":
                continue
            row_dt = parse_iso_utc(row.get("started_at"))
            if row_dt is None:
                continue
            if created_dt and row_dt < created_dt:
                continue
            if started_dt and row_dt >= started_dt:
                continue
            rate = GPU_CU_RATES.get(str(row.get("gpu_type") or "G4").upper(), 12.35)
            if rate > 0.0:
                prior_h += share_cu / rate

        if status == "running":
            total_h = prior_h + attempt_h
            est_cu = ledger_cu_sum + attempt_h * GPU_CU_RATES.get(str(job.get("gpu") or "G4").upper(), 12.35)
            return total_h, attempt_h, est_cu
        return attempt_h, attempt_h, float(job.get("cu_estimate") or ledger_cu_sum)

    def _get_export_cached(self, job: Mapping[str, Any]) -> dict[str, Any]:
        name = str(job["name"])
        out_dir = self.outputs_dir / name
        log_path = self._job_log_path(job)
        bench_path = out_dir / "benchmark_report.json"

        log_st = log_path.stat() if log_path.is_file() else None
        bench_st = bench_path.stat() if bench_path.is_file() else None
        out_st = out_dir.stat() if out_dir.is_dir() else None
        sig = (
            log_st.st_mtime_ns if log_st else 0,
            log_st.st_size if log_st else 0,
            bench_st.st_mtime_ns if bench_st else 0,
            out_st.st_mtime_ns if out_st else 0,
        )
        with self._lock:
            cached = self._export_cache.get(name)
            if cached and cached[0] == sig:
                return cached[1]
        log_tail, _ = _read_tail_bytes(log_path, max_bytes=65_536)
        summary = extract_export_summary(name, out_dir, log_tail, self._zip_cache)
        with self._lock:
            self._export_cache[name] = (sig, summary)
        return summary

    def _filter_telemetry(self, wd_rows: list[dict[str, Any]], window: str) -> list[dict[str, Any]]:
        clean = (window or "24h").strip().lower()
        if clean not in ("6h", "24h", "all"):
            clean = "24h"
        if clean == "all" or not wd_rows:
            return [r for r in wd_rows if r.get("ts")]
        hours = 6 if clean == "6h" else 24
        now_local = self._now_utc().astimezone()
        cutoff = now_local - timedelta(hours=hours)
        out: list[dict[str, Any]] = []
        for r in wd_rows:
            ts = str(r.get("ts") or "")
            try:
                dt = datetime.strptime(ts, "%Y-%m-%d %H:%M").astimezone()
            except ValueError:
                continue
            if dt >= cutoff:
                out.append(r)
        # If clock skew or old logs yield nothing inside window, return recent slice so chart stays useful
        return out if out else wd_rows[-72:]

    def _telemetry_series(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        def _build(field: str, unit: str) -> dict[str, Any]:
            pts = [{"ts": r["ts"], "v": r[field]} for r in rows if r.get(field) is not None]
            vals = [float(p["v"]) for p in pts]
            return {
                "unit": unit,
                "points": pts,
                "current": vals[-1] if vals else None,
                "min": min(vals) if vals else None,
                "max": max(vals) if vals else None,
                "avg": round(sum(vals) / len(vals), 2) if vals else None,
            }

        return {
            "vram_pct": {"points": [
                {"ts": r["ts"], "v": round(100 * r["vram_used_mib"] / r["vram_total_mib"], 1)}
                for r in rows if r.get("vram_total_mib") and r.get("vram_used_mib") is not None
            ]},
            "cu_rate": _build("cu_rate", "CU/hr"),
            "gpu_pct": _build("gpu_pct", "%"),
            "vram_used_mib": _build("vram_used_mib", "MiB"),
            "power_w": _build("power_w", "W"),
            "cu_balance": _build("cu_balance", "CU"),
            "sample_count": len(rows),
        }

    def _build_cpu_sidecar_state(
        self,
        *,
        active_cpu: Mapping[str, Any] | None,
        cpu_log_path: Path | None,
        cpu_log_text: str,
        now_utc: datetime,
    ) -> dict[str, Any]:
        job_name = cpu_log_path.stem[4:] if cpu_log_path else DEFAULT_CPU_SESSION
        is_active = active_cpu is not None
        default_cpus = int((active_cpu.get("default_cpus") if active_cpu else None) or 8)
        default_ram = float((active_cpu.get("default_ram_gb") if active_cpu else None) or 51.0)
        cu_rate = float((active_cpu.get("cu_rate") if active_cpu else None) or CPU_HIGHRAM_CU_RATE)

        chunk_prog: tuple[int, int] | None = None
        if is_active and cpu_log_path is not None and "Uploading " in cpu_log_text and "Bundle upload complete" not in cpu_log_text and "[status]" not in cpu_log_text:
            with self._lock:
                chunk_prog = self._upload_chunks.get(job_name)

        parsed = parse_cpu_sidecar_job(
            cpu_log_text,
            job_name=job_name,
            active=is_active,
            default_cpus=default_cpus,
            default_ram_gb=default_ram,
            upload_chunk_progress=chunk_prog,
            now_utc=now_utc,
        )

        return {
            "active": is_active,
            "session_name": active_cpu["name"] if active_cpu else DEFAULT_CPU_SESSION,
            "endpoint": active_cpu.get("endpoint") if active_cpu else None,
            "job_name": job_name if cpu_log_path and parsed["phase"] != "Completed" else None,
            "last_job": job_name if cpu_log_path else None,
            "project": parsed["project"],
            "cpus": parsed["cpus"],
            "ram_gb": parsed["ram_gb"],
            "ram_used_gb": parsed["ram_used_gb"],
            "ram_avail_gb": parsed["ram_avail_gb"],
            "ram_pct": parsed["ram_pct"],
            "load1": parsed["load1"],
            "cpu_pct": parsed["cpu_pct"],
            "remote_pid": parsed["remote_pid"],
            "cu_rate": cu_rate,
            "elapsed_h": parsed["elapsed_h"],
            "est_cu": parsed["est_cu"],
            "started_at": parsed["started_at"],
            "phase": parsed["phase"],
            "is_uploading": parsed["is_uploading"],
            "upload_done": parsed["upload_done"],
            "upload_total": parsed["upload_total"],
            "bundle_name": parsed["bundle_name"],
            "last_mode": parsed["mode"],
            "log_available": cpu_log_path is not None,
            "log_source": "cpu_sidecar",
            "progress": parsed["progress"],
        }

    def get_snapshot(self, telemetry_window: str = "24h") -> dict[str, Any]:
        """Return complete dashboard state JSON strictly read-only."""
        now_utc = self._now_utc()
        jobs, ledger_rows, total_cu_used, session_count = self._load_db_state()
        wd_rows = self._load_watchdog_rows()
        wd_state = self._load_watchdog_state()
        workers = self._load_workers()
        with self._lock:
            wsl = dict(self._wsl_cache)

        latest_wd = wd_rows[-1] if wd_rows else None
        latest_gpu_wd = next(
            (r for r in reversed(wd_rows) if r.get("gpu_pct") is not None or r.get("vram_used_mib") is not None),
            None,
        )

        # Watchdog freshness
        wd_age_min: float | None = None
        if latest_wd:
            try:
                wd_dt = datetime.strptime(latest_wd["ts"], "%Y-%m-%d %H:%M").astimezone().astimezone(timezone.utc)
                wd_age_min = round(max(0.0, (now_utc - wd_dt).total_seconds() / 60.0), 1)
            except ValueError:
                pass

        # Sessions (merge WSL live sessions with watchdog GPU telemetry)
        raw_sessions = list(wsl.get("sessions") or [])
        gpu_sessions: list[dict[str, Any]] = []
        cpu_sessions: list[dict[str, Any]] = []
        for s in raw_sessions:
            if s.get("kind") == "cpu":
                cpu_sessions.append(dict(s))
            else:
                gs = dict(s)
                if latest_gpu_wd:
                    gs["gpu_pct"] = latest_gpu_wd.get("gpu_pct")
                    gs["vram_used_mib"] = latest_gpu_wd.get("vram_used_mib")
                    gs["vram_total_mib"] = latest_gpu_wd.get("vram_total_mib") or (gs.get("default_vram_gb", 96.0) * 1024.0)
                    gs["power_w"] = latest_gpu_wd.get("power_w")
                    gs["cpu_pct"] = latest_gpu_wd.get("cpu_pct")
                    gs["telemetry_ts"] = latest_gpu_wd.get("ts")
                gpu_sessions.append(gs)

        # Fallback GPU session from watchdog if WSL hasn't responded yet
        running_jobs_raw = [j for j in jobs if j["status"] == "running"]
        if not gpu_sessions and (running_jobs_raw or (latest_wd and not latest_wd.get("idle") and wd_age_min is not None and wd_age_min <= 20.0)):
            src_wd = latest_gpu_wd or latest_wd
            if src_wd:
                tier = (running_jobs_raw[0]["gpu"] if running_jobs_raw else "G4").upper()
                gpu_sessions.append(
                    {
                        "name": "g4_factory_w1",
                        "endpoint": wd_state.get("last_endpoint") or "watchdog-cached",
                        "hardware": tier,
                        "shape": "Standard",
                        "variant": "GPU",
                        "kind": "gpu",
                        "is_highram": False,
                        "cu_rate": GPU_CU_RATES.get(tier, 12.35),
                        "default_ram_gb": 167.0,
                        "default_vram_gb": 96.0 if tier == "G4" else 80.0,
                        "gpu_pct": src_wd.get("gpu_pct"),
                        "vram_used_mib": src_wd.get("vram_used_mib"),
                        "vram_total_mib": src_wd.get("vram_total_mib") or 97887.0,
                        "power_w": src_wd.get("power_w"),
                        "cpu_pct": src_wd.get("cpu_pct"),
                        "telemetry_ts": src_wd.get("ts"),
                        "from_watchdog": True,
                    }
                )

        # High-RAM CPU sidecar card info
        # Colab lists unnamed endpoints from other configs as "?".
        # The parser gives these the same default name. Use distinct log headers
        # for their local aliases, without guessing which endpoint owns each.
        logs = self._cpu_logs(jobs)
        sidecars = []
        cpu_tails = {}
        names = [cpu["name"] for cpu in cpu_sessions]
        available = [name for name in logs if name not in names]
        for cpu in sorted(cpu_sessions, key=lambda c: c["name"]):
            name = cpu["name"]
            if names.count(name) > 1:
                cpu["endpoint"] = None
            if name == DEFAULT_CPU_SESSION and (name not in logs or any(c["session_name"] == name for c in sidecars)):
                name = available.pop(0) if available else f"CPU {len(sidecars) + 1}"
                cpu["name"] = name
            path = logs.get(name)
            text, size = _read_head_and_tail(path) if path else ("", 0)
            state = self._build_cpu_sidecar_state(
                active_cpu=cpu, cpu_log_path=path, cpu_log_text=text, now_utc=now_utc,
            )
            state["log_bytes"] = size
            if path:
                state["log_source"] = f"job:{path.stem[4:]}"
                cpu_tails[path.stem[4:]] = text[-32_768:]
            sidecars.append(state)
        sidecars.sort(key=lambda c: c["session_name"])

        # Compute Units gauge
        usage = wsl.get("usage") or {}
        cu_balance = usage.get("balance")
        cu_rate = usage.get("rate")
        active_assignments = usage.get("active_assignments")
        cu_source = "wsl_live"
        if cu_balance is None and latest_wd and latest_wd.get("cu_balance") is not None:
            cu_balance = latest_wd["cu_balance"]
            cu_source = "watchdog"
        if cu_rate is None and latest_wd and latest_wd.get("cu_rate") is not None:
            cu_rate = latest_wd["cu_rate"]
        if active_assignments is None:
            active_assignments = len(gpu_sessions) + len(cpu_sessions)
        runway_h = round(float(cu_balance) / float(cu_rate), 1) if (cu_balance is not None and cu_rate and cu_rate > 0) else None
        cu_ledger_pct = round(min(100.0, (total_cu_used / self.cu_cap) * 100.0), 1) if self.cu_cap > 0 else 0.0

        # Active jobs & progress
        active_jobs: list[dict[str, Any]] = []
        running_logs: dict[str, str] = {}
        for job in running_jobs_raw:
            total_h, attempt_h, est_cu = self._compute_job_elapsed_hours(job, ledger_rows, now_utc)
            log_path = self._job_log_path(job)
            log_text, log_bytes = _read_head_and_tail(log_path)
            running_logs[job["name"]] = log_text
            prog = parse_job_progress(
                log_text,
                job["env_vars"],
                max_hours=job["max_hours"],
                total_elapsed_h=total_h,
                attempt_elapsed_h=attempt_h,
                status=job["status"],
            )
            with self._lock:
                upload = self._upload_chunks.get(job["name"])
            if upload and prog["source"] == "time":
                done, total = upload
                prog.update(source="upload", phase="Uploading bundle", unit="chunks",
                            current=done, total=total, percent=round(100 * done / total, 1),
                            label=f"{done} / {total} upload chunks")
            prog["detached"] = bool(
                log_text.rstrip().endswith("Connection was lost.")
                and latest_wd and latest_wd.get("job") == job["name"]
                and wd_age_min is not None and wd_age_min <= 15
                and (latest_wd.get("vram_used_mib") or 0) > 10 * 1024
                and latest_wd.get("stalls") == 0
            )
            active_jobs.append(
                {
                    "id": job["id"],
                    "kind": "gpu",
                    "name": job["name"],
                    "project": job["project"],
                    "priority": job["priority"],
                    "gpu": job["gpu"],
                    "worker_id": job["worker_id"],
                    "worker_label": f"w{job['worker_id'] if job['worker_id'] is not None else 1}",
                    "retries": job["retries"],
                    "max_retries": job["max_retries"],
                    "max_hours": job["max_hours"],
                    "started_at": job["started_at"],
                    "est_cu": round(est_cu, 2),
                    "log_bytes": log_bytes,
                    "log_source": f"job:{job['name']}",
                    "progress": prog,
                }
            )

        for cpu_sidecar in sidecars:
            if not cpu_sidecar["job_name"]:
                continue
            active_jobs.append(
                {
                    "id": cpu_sidecar["session_name"],
                    "kind": "cpu_sidecar",
                    "name": cpu_sidecar["job_name"],
                    "project": cpu_sidecar["project"],
                    "priority": None,
                    "gpu": "CPU High-RAM",
                    "worker_id": None,
                    "worker_label": "Sidecar",
                    "cu_rate": cpu_sidecar["cu_rate"],
                    "retries": 0,
                    "max_retries": 0,
                    "max_hours": 3.0,
                    "started_at": cpu_sidecar["started_at"],
                    "est_cu": round(float(cpu_sidecar["est_cu"]), 2),
                    "log_bytes": cpu_sidecar["log_bytes"],
                    "log_source": cpu_sidecar["log_source"],
                    "progress": cpu_sidecar["progress"],
                    "telemetry": {
                        "cpus": cpu_sidecar["cpus"],
                        "ram_gb": cpu_sidecar["ram_gb"],
                        "ram_used_gb": cpu_sidecar["ram_used_gb"],
                        "ram_avail_gb": cpu_sidecar["ram_avail_gb"],
                        "ram_pct": cpu_sidecar["ram_pct"],
                        "load1": cpu_sidecar["load1"],
                        "cpu_pct": cpu_sidecar["cpu_pct"],
                    },
                }
            )

        # Queue counts & compact rows
        counts = {"pending": 0, "running": 0, "done": 0, "failed": 0, "cancelled": 0}
        queue_rows: list[dict[str, Any]] = []
        exports_by_job: dict[str, dict[str, Any]] = {}
        exports_list: list[dict[str, Any]] = []

        for job in jobs:
            st_key = job["status"] if job["status"] in counts else "pending"
            counts[st_key] += 1
            total_h, _, est_cu = self._compute_job_elapsed_hours(job, ledger_rows, now_utc)
            queue_rows.append(
                {
                    "id": job["id"],
                    "name": job["name"],
                    "project": job["project"],
                    "status": job["status"],
                    "priority": job["priority"],
                    "gpu": job["gpu"],
                    "retries": job["retries"],
                    "max_retries": job["max_retries"],
                    "elapsed_h": round(total_h, 2),
                    "cu_estimate": round(est_cu, 2),
                    "started_at": job["started_at"],
                    "finished_at": job["finished_at"],
                    "log_source": f"job:{job['name']}",
                }
            )
            if job["status"] == "done":
                exp = self._get_export_cached(job)
                exports_by_job[job["name"]] = exp
                exports_list.append(
                    {
                        "id": job["id"],
                        "name": job["name"],
                        "project": job["project"],
                        "gpu": job["gpu"],
                        "finished_at": job["finished_at"],
                        "runtime_h": round(total_h, 2),
                        "cu_spent": round(float(job["cu_estimate"] or est_cu), 2),
                        "log_source": f"job:{job['name']}",
                        **exp,
                    }
                )

        for cpu_sidecar in sidecars:
            if not cpu_sidecar["job_name"]:
                continue
            counts["running"] += 1
            queue_rows.append(
                {
                    "id": cpu_sidecar["session_name"],
                    "name": cpu_sidecar["job_name"],
                    "project": cpu_sidecar["project"],
                    "status": "running",
                    "priority": 0,
                    "gpu": "CPU-HR",
                    "retries": 0,
                    "max_retries": 0,
                    "elapsed_h": cpu_sidecar["elapsed_h"],
                    "cu_estimate": round(float(cpu_sidecar["est_cu"]), 2),
                    "started_at": cpu_sidecar["started_at"],
                    "finished_at": None,
                    "log_source": cpu_sidecar["log_source"],
                    "is_sidecar": True,
                }
            )

        _status_order = {"running": 0, "pending": 1, "failed": 2, "done": 3, "cancelled": 4}
        queue_rows.sort(
            key=lambda r: (
                _status_order.get(str(r.get("status")), 5),
                0 if r.get("is_sidecar") else 1,
                int(r.get("priority") or 999),
                int(r["id"]) if isinstance(r.get("id"), int) else 0,
            )
        )

        # Sort exports newest-first
        exports_list.sort(key=lambda e: e.get("finished_at") or "", reverse=True)

        # Telemetry & milestones
        filtered_wd = self._filter_telemetry(wd_rows, telemetry_window)
        telemetry = {
            "window": telemetry_window if telemetry_window in ("6h", "24h", "all") else "24h",
            **self._telemetry_series(filtered_wd),
        }

        daemon_tail, _ = _read_tail_bytes(self.logs_dir / "daemon_w1.log", max_bytes=32_768)
        milestones = extract_milestones(
            running_logs=running_logs,
            jobs=jobs,
            exports_by_job=exports_by_job,
            daemon_tail=daemon_tail,
            watchdog_rows=wd_rows,
            cpu_logs=cpu_tails,
        )

        return {
            "meta": {
                "generated_at": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "factory_root": str(self.factory_root),
                "read_only": True,
                "db_exists": self.db_path.is_file(),
                "wsl_source": wsl.get("source"),
                "wsl_updated_at": wsl.get("updated_at"),
                "wsl_error": wsl.get("error"),
                "uptime_s": round(max(0.0, time.monotonic() - self.started_monotonic), 1),
            },
            "sessions": gpu_sessions,
            "cpu_sidecars": sidecars,
            "cpu_sidecar": sidecars[0] if sidecars else self._build_cpu_sidecar_state(
                active_cpu=None, cpu_log_path=None, cpu_log_text="", now_utc=now_utc,
            ),
            "cu": {
                "balance": round(float(cu_balance), 2) if cu_balance is not None else None,
                "rate": round(float(cu_rate), 2) if cu_rate is not None else None,
                "active_assignments": active_assignments,
                "runway_h": runway_h,
                "source": cu_source,
                "ledger_used": round(total_cu_used, 2),
                "ledger_cap": round(self.cu_cap, 2),
                "ledger_remaining": round(max(0.0, self.cu_cap - total_cu_used), 2),
                "ledger_pct": cu_ledger_pct,
                "session_records": session_count,
            },
            "workers": workers,
            "watchdog": {
                "ok": latest_wd.get("ok") if latest_wd else None,
                "status": latest_wd.get("status") if latest_wd else "NO_LOG",
                "reasons": latest_wd.get("reasons") if latest_wd else [],
                "ts": latest_wd.get("ts") if latest_wd else None,
                "age_min": wd_age_min,
                "stale": bool(wd_age_min is not None and wd_age_min > 15.0),
                "stalls": latest_wd.get("stalls") if latest_wd else 0,
                "total_checks": len(wd_rows),
                "last_endpoint": wd_state.get("last_endpoint"),
            },
            "active_jobs": active_jobs,
            "queue": {
                "counts": counts,
                "total": sum(counts.values()),
                "jobs": queue_rows,
            },
            "exports": exports_list,
            "telemetry": telemetry,
            "milestones": milestones,
            "log_sources": self.list_log_sources(jobs),
        }
