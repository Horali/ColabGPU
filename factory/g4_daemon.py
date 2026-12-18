"""24/7 autonomous Google Colab G4 worker daemon with idle auto-stop and CU cap."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

from . import DEFAULT_CU_CAP, DEFAULT_DB_PATH, DEFAULT_LOGS_DIR
from .colab_runner import (
    ColabAuthError,
    ColabCapacityError,
    ColabRunner,
    ColabRunnerError,
    ColabSessionLostError,
    WrongGpuError,
    estimate_cu_burn,
)
from .data_feeder import DEFAULT_CATALOG_PATH, refill_queue
from .queue_db import JobRecord, QueueDB, utc_now_iso


class G4Daemon:
    """Autonomous worker loop driving one isolated Colab ``G4`` session."""

    def __init__(
        self,
        *,
        worker_id: int = 1,
        cu_cap: float = DEFAULT_CU_CAP,
        idle_stop_min: float = 5.0,
        poll_seconds: float = 60.0,
        capacity_backoff_s: float = 180.0,
        max_capacity_backoff_s: float = 900.0,
        feed_hook: bool = False,
        db: QueueDB | None = None,
        runner: ColabRunner | None = None,
        catalog_path: str | Path = DEFAULT_CATALOG_PATH,
        logs_dir: Path = DEFAULT_LOGS_DIR,
        pid_file: Path | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.worker_id = int(worker_id)
        self.cu_cap = float(cu_cap)
        self.idle_stop_seconds = max(0.0, float(idle_stop_min) * 60.0)
        self.poll_seconds = max(0.0, float(poll_seconds))
        self.capacity_backoff_seconds = max(0.0, float(capacity_backoff_s))
        self.max_capacity_backoff_seconds = max(self.capacity_backoff_seconds, float(max_capacity_backoff_s))
        self.feed_hook = bool(feed_hook)
        self.db = db or QueueDB(DEFAULT_DB_PATH)
        self.logs_dir = Path(logs_dir)
        self.pid_file = Path(pid_file) if pid_file is not None else (self.db.db_path.parent / f"worker_{self.worker_id}.pid")
        self.runner = runner or ColabRunner(worker_id=self.worker_id, logs_dir=self.logs_dir)
        self.catalog_path = Path(catalog_path)
        self._clock = clock
        self._sleep = sleeper

        self.session_name = f"g4_factory_w{self.worker_id}"
        self.daemon_log = self.logs_dir / f"daemon_w{self.worker_id}.log"
        self.vm_active = False
        self.active_gpu_tier = "G4"
        self.idle_since: float | None = None
        self.stop_requested = False
        self.auth_blocked = False
        self._consecutive_capacity_waits = 0

    def _log(self, msg: str) -> None:
        line = f"[{utc_now_iso()}][w{self.worker_id}] {msg}"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        with self.daemon_log.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if sys.stdout is not None:
            try:
                print(line, flush=True)
            except OSError:
                pass

    def _teardown_vm(self, reason: str) -> None:
        if self.vm_active:
            self._log(f"Stopping Colab session '{self.session_name}' ({reason})...")
            try:
                self.runner.stop_session(self.session_name)
            except Exception as exc:
                self._log(f"Warning during stop_session: {exc}")
            finally:
                self.vm_active = False
                self.idle_since = None

    def _maybe_refill_queue(self) -> None:
        if not self.feed_hook:
            return
        pending = self.db.list_jobs(status="pending")
        if len(pending) < 2:
            try:
                items = refill_queue(db=self.db, catalog_path=self.catalog_path)
                enqueued = [i.name for i in items if i.state == "enqueued"]
                if enqueued:
                    self._log(f"Data-feeder enqueued: {', '.join(enqueued)}")
            except Exception as exc:
                self._log(f"Warning in feed-hook: {exc}")

    def _execute_job(self, job: JobRecord) -> None:
        job_log = self.logs_dir / f"job_{job.name}.log"
        drive_root_rel = job.env_vars.get("COLAB_DRIVE_ROOT_REL") or job.env_vars.get("CLIPMAKER_M6_DRIVE_ROOT")
        t_start: float | None = None
        started_iso = utc_now_iso()

        try:
            min_vram_gb = float(job.env_vars.get("COLAB_MIN_VRAM_GB", "0") or 0.0)
            vram_note = f" min_vram_gb={min_vram_gb:.0f}" if min_vram_gb > 0 else ""
            self._log(f"Starting job id={job.id} name='{job.name}' project='{job.project}' gpu={job.gpu}{vram_note}")
            gpu_line, gpu_tier = self.runner.ensure_session(
                self.session_name,
                gpu=job.gpu,
                allow_a100_fallback=True,
                min_vram_gb=min_vram_gb,
            )
            self._consecutive_capacity_waits = 0
            self.vm_active = True
            self.active_gpu_tier = gpu_tier
            t_start = self._clock()
            started_iso = utc_now_iso()
            self._log(f"Verified GPU for '{job.name}': {gpu_line} (tier={gpu_tier})")

            self.runner.install_headless_drive_shim(self.session_name, drive_root_rel=drive_root_rel)
            if job.upload_paths:
                uploaded = self.runner.upload_inputs(
                    self.session_name,
                    job.upload_paths,
                    remote_dir=f"/content/jobs/{job.name}",
                    drive_root_rel=drive_root_rel,
                )
                self._log(f"Uploaded {len(uploaded)} input target(s) for '{job.name}'")

            if job.pip_packages:
                self._log(f"Installing {len(job.pip_packages)} package(s) on '{self.session_name}'")
                self.runner.install_packages(self.session_name, job.pip_packages)

            self.runner.exec_job(
                self.session_name,
                job_name=job.name,
                script_path=job.script_path,
                env_vars=job.env_vars,
                max_hours=job.max_hours,
                log_file=job_log,
            )

            downloaded = self.runner.download_outputs(self.session_name, job.download_map)
            elapsed_s = max(0.0, self._clock() - t_start)
            cu_burn = estimate_cu_burn(gpu_tier, elapsed_s)
            self.db.record_session_cu(
                session_name=self.session_name,
                worker_id=self.worker_id,
                gpu_type=gpu_tier,
                started_at=started_iso,
                stopped_at=None,
                estimated_cu=cu_burn,
                job_name=job.name,
            )
            self.db.mark_done(job.id, cu_used=cu_burn, log_path=str(job_log))
            self._log(
                f"Completed job '{job.name}' in {elapsed_s / 60.0:.1f}m "
                f"(~{cu_burn:.2f} CU, downloaded {len(downloaded)} file(s))."
            )
        except ColabAuthError as exc:
            self._teardown_vm("auth_error")
            self.db.mark_failed_or_retry(job.id, error=str(exc), retryable=True, log_path=str(job_log))
            self.auth_blocked = True
            self.stop_requested = True
            self._log(f"AUTH BLOCKED: {exc}")
        except WrongGpuError as exc:
            self.vm_active = False
            self.idle_since = None
            status = self.db.mark_failed_or_retry(job.id, error=str(exc), retryable=True, log_path=str(job_log))
            self._log(f"WRONG GPU GUARD TRIGGERED -> job '{job.name}' marked {status}: {exc}")
        except FileNotFoundError as exc:
            self.db.mark_failed_or_retry(job.id, error=str(exc), retryable=False, log_path=str(job_log))
            self._log(f"MISSING FILE -> job '{job.name}' failed: {exc}")
        except ColabCapacityError as exc:
            self._teardown_vm("capacity_backoff")
            self.db.requeue_without_retry_penalty(job.id, error=str(exc), log_path=str(job_log))
            wait_s = (
                min(self.max_capacity_backoff_seconds, self.capacity_backoff_seconds * (2 ** min(self._consecutive_capacity_waits, 3)))
                if self.capacity_backoff_seconds > 0
                else 0.0
            )
            self._consecutive_capacity_waits += 1
            self._log(
                f"CAPACITY/503 BACKOFF ({wait_s:.0f}s, wait #{self._consecutive_capacity_waits}, retries unchanged) "
                f"-> job '{job.name}' returned to pending: {exc}"
            )
            self._sleep(wait_s)
        except ColabSessionLostError as exc:
            if t_start is not None:
                elapsed_s = max(0.0, self._clock() - t_start)
                cu_burn = estimate_cu_burn(self.active_gpu_tier, elapsed_s)
                if cu_burn > 0:
                    self.db.record_session_cu(
                        session_name=self.session_name,
                        worker_id=self.worker_id,
                        gpu_type=self.active_gpu_tier,
                        started_at=started_iso,
                        stopped_at=utc_now_iso(),
                        estimated_cu=cu_burn,
                        job_name=job.name,
                    )
            self._teardown_vm("session_lost_recovery")
            status = self.db.mark_failed_or_retry(job.id, error=str(exc), retryable=True, log_path=str(job_log))
            self._log(f"Job '{job.name}' session lost -> {status}: {exc}")
        except (ColabRunnerError, Exception) as exc:
            if t_start is not None:
                elapsed_s = max(0.0, self._clock() - t_start)
                cu_burn = estimate_cu_burn(self.active_gpu_tier, elapsed_s)
                if cu_burn > 0:
                    self.db.record_session_cu(
                        session_name=self.session_name,
                        worker_id=self.worker_id,
                        gpu_type=self.active_gpu_tier,
                        started_at=started_iso,
                        stopped_at=None,
                        estimated_cu=cu_burn,
                        job_name=job.name,
                    )
            status = self.db.mark_failed_or_retry(job.id, error=str(exc), retryable=True, log_path=str(job_log))
            self._log(f"Job '{job.name}' error -> {status} (keeping live VM warm): {exc}")

    def step(self) -> str:
        """Run one scheduler tick. Returns ``'capped'``, ``'worked'``, or ``'idle'``."""
        self.db.init_db()
        used_cu = self.db.total_cu_used()
        if used_cu >= self.cu_cap:
            self._teardown_vm(f"cu_cap_reached:{used_cu:.2f}/{self.cu_cap:.2f}")
            self._log(f"CU cap reached ({used_cu:.2f} >= {self.cu_cap:.2f}). Preserving remaining balance; stopping.")
            self.stop_requested = True
            return "capped"

        self._maybe_refill_queue()
        job = self.db.claim_next_job(
            self.worker_id,
            log_path=str(self.logs_dir),
            prefer_low_vram_first=(self.worker_id >= 2),
        )
        if job is None:
            now = self._clock()
            if self.idle_since is None:
                self.idle_since = now
            if self.vm_active and (now - self.idle_since) >= self.idle_stop_seconds:
                self._teardown_vm(f"idle_{int(self.idle_stop_seconds)}s")
            return "idle"

        self.idle_since = None
        self._execute_job(job)
        return "worked"

    def run_forever(self, *, once: bool = False) -> int:
        """Run daemon loop until stopped, CU-capped, or ``once=True`` finishes."""
        self.db.init_db()
        pid_str = str(os.getpid())
        self.pid_file.parent.mkdir(parents=True, exist_ok=True)
        self.pid_file.write_text(pid_str + "\n", encoding="utf-8")
        self._log(
            f"Daemon worker {self.worker_id} started (pid={pid_str}, cu_cap={self.cu_cap:.1f}, feed_hook={self.feed_hook})"
        )
        recovered = self.db.recover_orphaned_jobs(self.worker_id)
        if recovered:
            self._log(f"Recovered {recovered} orphaned running job(s) back to pending.")

        def _handle_sig(_signum: int, _frame: object) -> None:
            self.stop_requested = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_sig)
            except (ValueError, OSError):
                pass

        try:
            if not once and self.worker_id > 1 and not self.stop_requested:
                self._sleep(15.0)
            while not self.stop_requested:
                outcome = self.step()
                if once or self.stop_requested:
                    break
                if outcome == "idle":
                    self._sleep(self.poll_seconds)
        finally:
            self._teardown_vm("daemon_exit")
            try:
                if self.pid_file.is_file() and self.pid_file.read_text(encoding="utf-8").strip() == pid_str:
                    self.pid_file.unlink(missing_ok=True)
            except OSError:
                pass

        return 2 if self.auth_blocked else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="24/7 Google Colab G4 worker daemon")
    parser.add_argument("--worker-id", type=int, default=1)
    parser.add_argument("--cu-cap", type=float, default=DEFAULT_CU_CAP)
    parser.add_argument("--idle-stop-min", type=float, default=5.0)
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--capacity-backoff-s", type=float, default=180.0)
    parser.add_argument("--max-capacity-backoff-s", type=float, default=900.0)
    parser.add_argument("--feed-hook", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG_PATH))
    args = parser.parse_args(argv)

    daemon = G4Daemon(
        worker_id=args.worker_id,
        cu_cap=args.cu_cap,
        idle_stop_min=args.idle_stop_min,
        poll_seconds=args.poll_seconds,
        capacity_backoff_s=args.capacity_backoff_s,
        max_capacity_backoff_s=args.max_capacity_backoff_s,
        feed_hook=args.feed_hook,
        db=QueueDB(args.db),
        catalog_path=args.catalog,
    )
    return daemon.run_forever(once=args.once)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
