"""SQLite WAL job queue and CU ledger for the 24/7 G4 Colab factory."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import DEFAULT_DB_PATH

VALID_STATUSES: frozenset[str] = frozenset({"pending", "running", "done", "failed", "cancelled"})
VALID_GPUS: frozenset[str] = frozenset({"G4", "A100", "H100"})

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    project TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 50,
    status TEXT NOT NULL DEFAULT 'pending',
    gpu TEXT NOT NULL DEFAULT 'G4',
    script_path TEXT NOT NULL,
    upload_paths TEXT NOT NULL DEFAULT '[]',
    download_map TEXT NOT NULL DEFAULT '{}',
    env_vars TEXT NOT NULL DEFAULT '{}',
    pip_packages TEXT NOT NULL DEFAULT '[]',
    max_hours REAL NOT NULL DEFAULT 10.0,
    retries INTEGER NOT NULL DEFAULT 0,
    max_retries INTEGER NOT NULL DEFAULT 3,
    cu_estimate REAL NOT NULL DEFAULT 0.0,
    started_at TEXT,
    finished_at TEXT,
    worker_id INTEGER,
    last_error TEXT,
    log_path TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_prio ON jobs (status, priority, id);

CREATE TABLE IF NOT EXISTS cu_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_name TEXT NOT NULL,
    worker_id INTEGER NOT NULL,
    gpu_type TEXT NOT NULL,
    started_at TEXT NOT NULL,
    stopped_at TEXT,
    estimated_cu REAL NOT NULL DEFAULT 0.0,
    job_name TEXT
);
"""


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def job_vram_est_gb(env_vars: Mapping[str, Any]) -> float:
    """Return estimated peak VRAM in GiB for packing (`80.0` safe solo default if unannotated)."""
    try:
        est = float(env_vars.get("COLAB_VRAM_EST_GB", 0) or 0.0)
    except (TypeError, ValueError):
        est = 0.0
    if est > 0.0:
        return est
    try:
        min_vram = float(env_vars.get("COLAB_MIN_VRAM_GB", 0) or 0.0)
    except (TypeError, ValueError):
        min_vram = 0.0
    if min_vram >= 75.0:
        return min_vram
    return 80.0


def job_pack_group(job_name: str, env_vars: Mapping[str, Any]) -> str:
    """Return compatibility pack group identifier (defaults to isolated solo group)."""
    raw = str(env_vars.get("COLAB_PACK_GROUP") or "").strip()
    return raw or f"exclusive:{job_name}"


@dataclass(frozen=True)
class JobRecord:
    """Structured job row loaded from ``jobs``."""

    id: int
    name: str
    project: str
    priority: int
    status: str
    gpu: str
    script_path: str
    upload_paths: tuple[str, ...]
    download_map: dict[str, str]
    env_vars: dict[str, str]
    pip_packages: tuple[str, ...]
    max_hours: float
    retries: int
    max_retries: int
    cu_estimate: float
    started_at: str | None
    finished_at: str | None
    worker_id: int | None
    last_error: str | None
    log_path: str | None
    created_at: str
    updated_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> JobRecord:
        return cls(
            id=int(row["id"]),
            name=str(row["name"]),
            project=str(row["project"]),
            priority=int(row["priority"]),
            status=str(row["status"]),
            gpu=str(row["gpu"]),
            script_path=str(row["script_path"]),
            upload_paths=tuple(str(x) for x in json.loads(row["upload_paths"] or "[]")),
            download_map={str(k): str(v) for k, v in json.loads(row["download_map"] or "{}").items()},
            env_vars={str(k): str(v) for k, v in json.loads(row["env_vars"] or "{}").items()},
            pip_packages=tuple(str(x) for x in json.loads(row["pip_packages"] or "[]")),
            max_hours=float(row["max_hours"]),
            retries=int(row["retries"]),
            max_retries=int(row["max_retries"]),
            cu_estimate=float(row["cu_estimate"]),
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            worker_id=int(row["worker_id"]) if row["worker_id"] is not None else None,
            last_error=row["last_error"],
            log_path=row["log_path"],
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )


class QueueDB:
    """Thread/process-safe SQLite WAL job queue and CU accounting store."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
        return conn

    def init_db(self) -> None:
        """Create tables and indexes if absent."""
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def enqueue_job(
        self,
        *,
        name: str,
        project: str,
        script_path: str,
        priority: int = 50,
        gpu: str = "G4",
        upload_paths: Sequence[str] = (),
        download_map: Mapping[str, str] | None = None,
        env_vars: Mapping[str, str] | None = None,
        pip_packages: Sequence[str] = (),
        max_hours: float = 10.0,
        max_retries: int = 3,
        cu_estimate: float = 0.0,
        replace_if_inactive: bool = False,
    ) -> int:
        """Insert a pending job. Returns job id. Refuses disallowed GPU names."""
        clean_gpu = gpu.strip().upper()
        if clean_gpu not in VALID_GPUS:
            raise ValueError(f"Unsupported GPU '{gpu}'. Only {sorted(VALID_GPUS)} are permitted (never L4/T4).")
        self.init_db()
        now = utc_now_iso()
        up_json = json.dumps(list(upload_paths))
        dl_json = json.dumps(dict(download_map or {}))
        env_json = json.dumps({str(k): str(v) for k, v in (env_vars or {}).items()})
        pip_json = json.dumps(list(pip_packages))

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = conn.execute("SELECT id, status FROM jobs WHERE name = ?", (name,)).fetchone()
                if existing is not None:
                    if not replace_if_inactive or existing["status"] in ("pending", "running"):
                        conn.execute("ROLLBACK;")
                        return int(existing["id"])
                    conn.execute(
                        """
                        UPDATE jobs
                        SET project=?, priority=?, status='pending', gpu=?, script_path=?,
                            upload_paths=?, download_map=?, env_vars=?, pip_packages=?,
                            max_hours=?, retries=0, max_retries=?, cu_estimate=?,
                            started_at=NULL, finished_at=NULL, worker_id=NULL,
                            last_error=NULL, log_path=NULL, updated_at=?
                        WHERE id=?
                        """,
                        (
                            project, int(priority), clean_gpu, str(script_path),
                            up_json, dl_json, env_json, pip_json,
                            float(max_hours), int(max_retries), float(cu_estimate),
                            now, int(existing["id"]),
                        ),
                    )
                    conn.execute("COMMIT;")
                    return int(existing["id"])

                cur = conn.execute(
                    """
                    INSERT INTO jobs (
                        name, project, priority, status, gpu, script_path,
                        upload_paths, download_map, env_vars, pip_packages,
                        max_hours, retries, max_retries, cu_estimate, created_at, updated_at
                    ) VALUES (?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
                    """,
                    (
                        name, project, int(priority), clean_gpu, str(script_path),
                        up_json, dl_json, env_json, pip_json,
                        float(max_hours), int(max_retries), float(cu_estimate), now, now,
                    ),
                )
                job_id = int(cur.lastrowid)
                conn.execute("COMMIT;")
                return job_id
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def claim_next_job(
        self,
        worker_id: int,
        *,
        log_path: str | None = None,
        prefer_low_vram_first: bool = False,
        low_vram_threshold_gb: float = 75.0,
    ) -> JobRecord | None:
        """Atomically claim the highest-priority pending job for ``worker_id``."""
        self.init_db()
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                rows = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE status = 'pending'
                    ORDER BY priority ASC, id ASC
                    """
                ).fetchall()
                if not rows:
                    conn.execute("COMMIT;")
                    return None
                chosen = rows[0]
                if prefer_low_vram_first:
                    for cand in rows:
                        try:
                            env_obj = json.loads(cand["env_vars"] or "{}")
                            req_vram = float(env_obj.get("COLAB_MIN_VRAM_GB", 0) or 0.0)
                        except (TypeError, ValueError, json.JSONDecodeError):
                            req_vram = 0.0
                        if req_vram < float(low_vram_threshold_gb):
                            chosen = cand
                            break
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'running', worker_id = ?, started_at = ?, updated_at = ?,
                        log_path = COALESCE(?, log_path)
                    WHERE id = ? AND status = 'pending'
                    """,
                    (int(worker_id), now, now, log_path, int(chosen["id"])),
                )
                updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (int(chosen["id"]),)).fetchone()
                conn.execute("COMMIT;")
                return JobRecord.from_row(updated) if updated is not None else None
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def claim_compatible_job(
        self,
        worker_id: int,
        *,
        pack_group: str,
        max_vram_gb: float,
        gpu_vram_gb: float | None = None,
        log_path: str | None = None,
    ) -> JobRecord | None:
        """Atomically claim the highest-priority pending job compatible with ``pack_group`` and ``max_vram_gb``."""
        if not pack_group or pack_group.startswith("exclusive:") or float(max_vram_gb) <= 0.0:
            return None
        self.init_db()
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                rows = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE status = 'pending'
                    ORDER BY priority ASC, id ASC
                    """
                ).fetchall()
                chosen = None
                for cand in rows:
                    try:
                        env_obj = json.loads(cand["env_vars"] or "{}")
                        if not isinstance(env_obj, dict):
                            env_obj = {}
                    except (TypeError, ValueError, json.JSONDecodeError):
                        env_obj = {}
                    if job_pack_group(str(cand["name"]), env_obj) != pack_group:
                        continue
                    if job_vram_est_gb(env_obj) > float(max_vram_gb):
                        continue
                    if gpu_vram_gb is not None:
                        try:
                            req_vram = float(env_obj.get("COLAB_MIN_VRAM_GB", 0) or 0.0)
                        except (TypeError, ValueError):
                            req_vram = 0.0
                        if req_vram > float(gpu_vram_gb):
                            continue
                    chosen = cand
                    break

                if chosen is None:
                    conn.execute("COMMIT;")
                    return None

                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'running', worker_id = ?, started_at = ?, updated_at = ?,
                        log_path = COALESCE(?, log_path)
                    WHERE id = ? AND status = 'pending'
                    """,
                    (int(worker_id), now, now, log_path, int(chosen["id"])),
                )
                updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (int(chosen["id"]),)).fetchone()
                conn.execute("COMMIT;")
                return JobRecord.from_row(updated) if updated is not None else None
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def mark_done(self, job_id: int, *, cu_used: float | None = None, log_path: str | None = None) -> None:
        """Mark a running job as completed."""
        self.init_db()
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'done',
                    finished_at = ?,
                    updated_at = ?,
                    cu_estimate = CASE WHEN ? IS NOT NULL THEN ? ELSE cu_estimate END,
                    log_path = COALESCE(?, log_path)
                WHERE id = ?
                """,
                (now, now, cu_used, cu_used, log_path, int(job_id)),
            )

    def mark_failed_or_retry(
        self,
        job_id: int,
        *,
        error: str,
        retryable: bool = True,
        log_path: str | None = None,
    ) -> str:
        """Increment retry count and re-enqueue if retries remain; else mark ``failed``."""
        self.init_db()
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                row = conn.execute("SELECT retries, max_retries FROM jobs WHERE id = ?", (int(job_id),)).fetchone()
                if row is None:
                    conn.execute("COMMIT;")
                    return "missing"
                next_retries = int(row["retries"]) + 1
                max_retries = int(row["max_retries"])
                new_status = "pending" if (retryable and next_retries <= max_retries) else "failed"
                finished = None if new_status == "pending" else now
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, retries = ?, last_error = ?, finished_at = ?,
                        worker_id = NULL, updated_at = ?, log_path = COALESCE(?, log_path)
                    WHERE id = ?
                    """,
                    (new_status, next_retries, error[:2000], finished, now, log_path, int(job_id)),
                )
                conn.execute("COMMIT;")
                return new_status
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def requeue_without_retry_penalty(
        self,
        job_id: int,
        *,
        error: str,
        log_path: str | None = None,
    ) -> None:
        """Return a job to ``pending`` after transient GPU capacity exhaustion without costing a retry."""
        self.init_db()
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'pending',
                    worker_id = NULL,
                    last_error = ?,
                    updated_at = ?,
                    log_path = COALESCE(?, log_path)
                WHERE id = ?
                """,
                (error[:2000], now, log_path, int(job_id)),
            )

    def recover_orphaned_jobs(self, worker_id: int | None = None) -> int:
        """Return stale ``running`` jobs (optionally for one worker) back to ``pending``."""
        self.init_db()
        now = utc_now_iso()
        with self._connect() as conn:
            if worker_id is None:
                cur = conn.execute(
                    "UPDATE jobs SET status='pending', worker_id=NULL, updated_at=?, last_error=COALESCE(last_error, 'recovered_orphan') WHERE status='running'",
                    (now,),
                )
            else:
                cur = conn.execute(
                    "UPDATE jobs SET status='pending', worker_id=NULL, updated_at=?, last_error=COALESCE(last_error, 'recovered_orphan') WHERE status='running' AND worker_id=?",
                    (now, int(worker_id)),
                )
            return int(cur.rowcount)

    def cancel_job(self, name: str) -> bool:
        """Cancel a pending or running job by name."""
        self.init_db()
        now = utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE jobs SET status='cancelled', finished_at=?, updated_at=? WHERE name=? AND status IN ('pending','running')",
                (now, now, name),
            )
            return int(cur.rowcount) > 0

    def record_session_cu(
        self,
        *,
        session_name: str,
        worker_id: int,
        gpu_type: str,
        started_at: str,
        stopped_at: str | None,
        estimated_cu: float,
        job_name: str | None = None,
    ) -> int:
        """Record a Colab VM session's estimated compute-unit burn."""
        self.init_db()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO cu_ledger (
                    session_name, worker_id, gpu_type, started_at, stopped_at, estimated_cu, job_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_name,
                    int(worker_id),
                    gpu_type,
                    started_at,
                    stopped_at,
                    max(0.0, float(estimated_cu)),
                    job_name,
                ),
            )
            return int(cur.lastrowid)

    def total_cu_used(self) -> float:
        """Return cumulative estimated CU recorded in ``cu_ledger``."""
        self.init_db()
        with self._connect() as conn:
            row = conn.execute("SELECT COALESCE(SUM(estimated_cu), 0.0) AS total FROM cu_ledger").fetchone()
            return float(row["total"] if row is not None else 0.0)

    def get_job(self, name: str) -> JobRecord | None:
        """Fetch a single job by unique name."""
        self.init_db()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE name = ?", (name,)).fetchone()
            return JobRecord.from_row(row) if row is not None else None

    def list_jobs(self, status: str | None = None) -> list[JobRecord]:
        """List jobs ordered by priority and id."""
        self.init_db()
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE status = ? ORDER BY priority ASC, id ASC", (status,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM jobs ORDER BY priority ASC, id ASC").fetchall()
            return [JobRecord.from_row(r) for r in rows]

    def get_status_summary(self, cu_cap: float = 1700.0) -> dict[str, Any]:
        """Return queue counts, CU ledger totals, and active jobs."""
        self.init_db()
        with self._connect() as conn:
            counts = {s: 0 for s in sorted(VALID_STATUSES)}
            for row in conn.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall():
                counts[str(row["status"])] = int(row["n"])
            cu_used = float(conn.execute("SELECT COALESCE(SUM(estimated_cu), 0.0) FROM cu_ledger").fetchone()[0])
            session_count = int(conn.execute("SELECT COUNT(*) FROM cu_ledger").fetchone()[0])
            running = [JobRecord.from_row(r) for r in conn.execute("SELECT * FROM jobs WHERE status='running' ORDER BY id").fetchall()]
            pending = [JobRecord.from_row(r) for r in conn.execute("SELECT * FROM jobs WHERE status='pending' ORDER BY priority, id").fetchall()]
        return {
            "counts": counts,
            "cu_used": round(cu_used, 3),
            "cu_cap": float(cu_cap),
            "cu_remaining": round(max(0.0, float(cu_cap) - cu_used), 3),
            "session_records": session_count,
            "running": [
                {"id": j.id, "name": j.name, "project": j.project, "worker_id": j.worker_id, "gpu": j.gpu, "started_at": j.started_at}
                for j in running
            ],
            "pending": [
                {"id": j.id, "name": j.name, "project": j.project, "priority": j.priority, "gpu": j.gpu, "retries": j.retries}
                for j in pending
            ],
        }
