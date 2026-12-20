"""24/7 autonomous Google Colab G4 worker daemon with idle auto-stop and CU cap."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import signal
import sys
import threading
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
    WSL_ENV_SCRIPT,
    WrongGpuError,
    estimate_cu_burn,
    make_wsl_runner,
    parse_nvidia_smi_vram_gb,
)
from .data_feeder import DEFAULT_CATALOG_PATH, refill_queue
from .queue_db import JobRecord, QueueDB, job_pack_group, job_vram_est_gb, utc_now_iso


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
        max_packed_jobs: int = 3,
        vram_budget_gb: float = 80.0,
        pack_stagger_s: float = 25.0,
        feed_hook: bool = False,
        prefer_h100: bool = False,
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
        self.max_packed_jobs = max(1, int(max_packed_jobs))
        self.vram_budget_gb = max(0.0, float(vram_budget_gb))
        self.pack_stagger_s = max(0.0, float(pack_stagger_s))
        self.feed_hook = bool(feed_hook)
        self.prefer_h100 = bool(prefer_h100)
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
        self._log_lock = threading.Lock()

    def _log(self, msg: str) -> None:
        line = f"[{utc_now_iso()}][w{self.worker_id}] {msg}"
        with self._log_lock:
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

    def _run_job_body(
        self,
        slot_job: JobRecord,
        slot_runner: ColabRunner,
        slot_session: str,
    ) -> tuple[Path, list[Path]]:
        """Upload inputs, run job script/notebook, and download outputs inside ``slot_session``."""
        job_log = self.logs_dir / f"job_{slot_job.name}.log"
        drive_root_rel = slot_job.env_vars.get("COLAB_DRIVE_ROOT_REL") or slot_job.env_vars.get("CLIPMAKER_M6_DRIVE_ROOT")
        slot_runner.install_headless_drive_shim(slot_session, drive_root_rel=drive_root_rel)
        if slot_job.upload_paths:
            uploaded = slot_runner.upload_inputs(
                slot_session,
                slot_job.upload_paths,
                remote_dir=f"/content/jobs/{slot_job.name}",
                drive_root_rel=drive_root_rel,
            )
            self._log(f"Uploaded {len(uploaded)} input target(s) for '{slot_job.name}'")

        if slot_job.pip_packages:
            self._log(f"Installing {len(slot_job.pip_packages)} package(s) on '{slot_session}'")
            slot_runner.install_packages(slot_session, slot_job.pip_packages)

        slot_runner.exec_job(
            slot_session,
            job_name=slot_job.name,
            script_path=slot_job.script_path,
            env_vars=slot_job.env_vars,
            max_hours=slot_job.max_hours,
            log_file=job_log,
        )

        downloaded = slot_runner.download_outputs(slot_session, slot_job.download_map)
        return job_log, downloaded

    def _run_packed_batch(
        self,
        batch: list[JobRecord],
        *,
        gpu_tier: str,
        t_start: float,
        started_iso: str,
        seed_group: str,
        used_vram: float,
        effective_budget: float,
    ) -> None:
        """Execute compatible jobs concurrently in isolated Jupyter kernels on one live VM."""
        batch_names = ", ".join(j.name for j in batch)
        self._log(
            f"Packing {len(batch)} jobs on '{self.session_name}' "
            f"(group={seed_group}, est_vram={used_vram:.1f}/{effective_budget:.1f} GB): {batch_names}"
        )

        slots: list[tuple[int, JobRecord, ColabRunner, str, bool]] = [
            (0, batch[0], self.runner, self.session_name, False)
        ]
        for idx, extra in enumerate(batch[1:], start=1):
            try:
                slot_runner, slot_session = self.runner.clone_session_to_slot(self.session_name, slot_id=idx)
                slots.append((idx, extra, slot_runner, slot_session, True))
            except Exception as exc:
                self.db.requeue_without_retry_penalty(
                    extra.id,
                    error=f"slot clone failed: {exc}",
                    log_path=str(self.logs_dir / f"job_{extra.name}.log"),
                )
                self._log(f"Slot clone failed for '{extra.name}' -> returned to pending: {exc}")

        def _run_slot(
            slot_idx: int,
            slot_job: JobRecord,
            slot_runner: ColabRunner,
            slot_session: str,
            is_cloned: bool,
        ) -> tuple[JobRecord, Path, list[Path] | None, Exception | None]:
            slot_log = self.logs_dir / f"job_{slot_job.name}.log"
            try:
                if slot_idx > 0 and self.pack_stagger_s > 0.0:
                    self._sleep(slot_idx * self.pack_stagger_s)
                slot_log, downloaded = self._run_job_body(slot_job, slot_runner, slot_session)
                try:
                    slot_runner.release_kernel_vram(slot_session)
                except Exception as vram_exc:
                    self._log(f"Warning during release_kernel_vram for '{slot_job.name}': {vram_exc}")
                self._log(
                    f"Packed slot {slot_idx} '{slot_job.name}' finished body "
                    f"(downloaded {len(downloaded)} file(s)); awaiting batch completion."
                )
                return slot_job, slot_log, downloaded, None
            except Exception as exc:
                self._log(
                    f"Packed slot {slot_idx} '{slot_job.name}' raised "
                    f"{type(exc).__name__}: {str(exc)[:300]}"
                )
                return slot_job, slot_log, None, exc
            finally:
                if is_cloned:
                    self.runner.cleanup_slot(slot_runner, slot_session)

        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            futures = [pool.submit(_run_slot, *slot_spec) for slot_spec in slots]
            results = [fut.result() for fut in futures]

        elapsed_s = max(0.0, self._clock() - t_start)
        batch_cu = estimate_cu_burn(gpu_tier, elapsed_s)
        active_jobs = [r[0] for r in results]
        self.db.record_session_cu(
            session_name=self.session_name,
            worker_id=self.worker_id,
            gpu_type=gpu_tier,
            started_at=started_iso,
            stopped_at=None,
            estimated_cu=batch_cu,
            job_name="+".join(j.name for j in active_jobs),
        )

        saw_auth = False
        saw_lost = False
        cu_share = batch_cu / len(slots)
        for slot_job, slot_log, downloaded, exc in results:
            if exc is None:
                dl_count = len(downloaded or [])
                self.db.mark_done(slot_job.id, cu_used=cu_share, log_path=str(slot_log))
                self._log(
                    f"Completed packed job '{slot_job.name}' in {elapsed_s / 60.0:.1f}m "
                    f"(~{cu_share:.2f} CU share of {batch_cu:.2f} CU batch, downloaded {dl_count} file(s))."
                )
            elif isinstance(exc, FileNotFoundError):
                self.db.mark_failed_or_retry(slot_job.id, error=str(exc), retryable=False, log_path=str(slot_log))
                self._log(f"MISSING FILE -> packed job '{slot_job.name}' failed: {exc}")
            elif isinstance(exc, ColabAuthError):
                self.db.mark_failed_or_retry(slot_job.id, error=str(exc), retryable=True, log_path=str(slot_log))
                saw_auth = True
                self._log(f"AUTH BLOCKED in packed job '{slot_job.name}': {exc}")
            elif isinstance(exc, ColabSessionLostError):
                status = self.db.mark_failed_or_retry(slot_job.id, error=str(exc), retryable=True, log_path=str(slot_log))
                saw_lost = True
                self._log(f"Packed job '{slot_job.name}' session lost -> {status}: {exc}")
            else:
                status = self.db.mark_failed_or_retry(slot_job.id, error=str(exc), retryable=True, log_path=str(slot_log))
                self._log(f"Packed job '{slot_job.name}' error -> {status} (keeping live VM warm): {exc}")

        if saw_auth:
            self._teardown_vm("auth_error")
            self.auth_blocked = True
            self.stop_requested = True
        elif saw_lost:
            self._teardown_vm("session_lost_recovery")

    def _execute_job(self, job: JobRecord) -> None:
        job_log = self.logs_dir / f"job_{job.name}.log"
        t_start: float | None = None
        started_iso = utc_now_iso()

        try:
            min_vram_gb = float(job.env_vars.get("COLAB_MIN_VRAM_GB", "0") or 0.0)
            use_h100 = (self.prefer_h100 or job.env_vars.get("COLAB_PREFER_H100") == "1") and min_vram_gb < 75.0
            vram_note = f" min_vram_gb={min_vram_gb:.0f}" if min_vram_gb > 0 else ""
            h100_note = " prefer_h100=True" if use_h100 else ""
            self._log(
                f"Starting job id={job.id} name='{job.name}' project='{job.project}' gpu={job.gpu}{vram_note}{h100_note}"
            )
            gpu_line, gpu_tier = self.runner.ensure_session(
                self.session_name,
                gpu=job.gpu,
                allow_a100_fallback=True,
                min_vram_gb=min_vram_gb,
                prefer_h100=use_h100,
            )
            self._consecutive_capacity_waits = 0
            self.vm_active = True
            self.active_gpu_tier = gpu_tier
            t_start = self._clock()
            started_iso = utc_now_iso()
            self._log(f"Verified GPU for '{job.name}': {gpu_line} (tier={gpu_tier})")

            live_vram_gb = parse_nvidia_smi_vram_gb(gpu_line) or 95.0
            effective_budget = min(self.vram_budget_gb, max(0.0, live_vram_gb - 12.0))
            seed_group = job_pack_group(job.name, job.env_vars)
            used_vram = job_vram_est_gb(job.env_vars)
            batch: list[JobRecord] = [job]

            if (
                self.max_packed_jobs > 1
                and not seed_group.startswith("exclusive:")
                and used_vram < effective_budget
            ):
                while len(batch) < self.max_packed_jobs:
                    rem_vram = effective_budget - used_vram
                    if rem_vram <= 0.0:
                        break
                    extra = self.db.claim_compatible_job(
                        self.worker_id,
                        pack_group=seed_group,
                        max_vram_gb=rem_vram,
                        gpu_vram_gb=live_vram_gb,
                        log_path=str(self.logs_dir),
                    )
                    if extra is None:
                        break
                    batch.append(extra)
                    used_vram += job_vram_est_gb(extra.env_vars)

            if len(batch) >= 2:
                self._run_packed_batch(
                    batch,
                    gpu_tier=gpu_tier,
                    t_start=t_start,
                    started_iso=started_iso,
                    seed_group=seed_group,
                    used_vram=used_vram,
                    effective_budget=effective_budget,
                )
                return

            job_log, downloaded = self._run_job_body(job, self.runner, self.session_name)
            try:
                self.runner.release_kernel_vram(self.session_name)
            except Exception as vram_exc:
                self._log(f"Warning during release_kernel_vram for '{job.name}': {vram_exc}")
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
            f"Daemon worker {self.worker_id} started (pid={pid_str}, cu_cap={self.cu_cap:.1f}, "
            f"feed_hook={self.feed_hook}, prefer_h100={self.prefer_h100})"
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
    parser.add_argument("--max-packed-jobs", type=int, default=3)
    parser.add_argument("--vram-budget-gb", type=float, default=80.0)
    parser.add_argument("--pack-stagger-s", type=float, default=25.0)
    parser.add_argument("--feed-hook", action="store_true")
    parser.add_argument("--prefer-h100", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG_PATH))
    parser.add_argument("--env-script", default=WSL_ENV_SCRIPT, help="WSL env script to source before colab commands")
    parser.add_argument("--config-wsl", default=None, help="Optional explicit WSL colab-cli session config JSON path")
    args = parser.parse_args(argv)

    runner = None
    if args.env_script != WSL_ENV_SCRIPT or args.config_wsl:
        runner = ColabRunner(
            worker_id=args.worker_id,
            command_runner=make_wsl_runner(args.env_script),
            logs_dir=DEFAULT_LOGS_DIR,
            config_path_override=args.config_wsl,
        )

    daemon = G4Daemon(
        worker_id=args.worker_id,
        cu_cap=args.cu_cap,
        idle_stop_min=args.idle_stop_min,
        poll_seconds=args.poll_seconds,
        capacity_backoff_s=args.capacity_backoff_s,
        max_capacity_backoff_s=args.max_capacity_backoff_s,
        max_packed_jobs=args.max_packed_jobs,
        vram_budget_gb=args.vram_budget_gb,
        pack_stagger_s=args.pack_stagger_s,
        feed_hook=args.feed_hook,
        prefer_h100=args.prefer_h100,
        db=QueueDB(args.db),
        runner=runner,
        catalog_path=args.catalog,
    )
    return daemon.run_forever(once=args.once)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
