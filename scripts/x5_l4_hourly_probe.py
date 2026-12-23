"""Try once to get an L4 on xscripts5; on success move waiting jobs there and start its worker.

Run hourly by the Scheduled Task ColabGPU-X5-L4-Probe. It does nothing (0 CU) when no job waits
in the anwar queue or when the xscripts5 GPU worker already runs. Only never-active jobs move:
the later half of the pending jobs, at least one. A moved job keeps its place in the anwar queue
with status "moved", because the worker there writes status by list index.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_x5_overnight_queue as q  # noqa: E402

ACCOUNT, SESSION, CONFIG = "xscripts5", "x5_l4_overnight", "x5_overnight_l4.json"
WORKER_TASK = "ColabGPU-X5-GPU"
SRC = q.REPO_ROOT / "queue" / "anwar_l4_queue.json"
DST = q.REPO_ROOT / "queue" / "x5_overnight_l4_queue.json"


def _ps(cmd: str) -> str:
    res = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", cmd],
        capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True,
    )
    return res.stdout.strip()


def _waiting() -> list[int]:
    return [i for i, j in enumerate(q._load_queue(SRC)["jobs"]) if j.get("status") == "pending"]


def main() -> int:
    log, _ = q._make_logger(q.DEFAULT_LOGS_DIR / "x5_l4_probe.log")
    if _ps(f"(Get-ScheduledTask -TaskName {WORKER_TASK}).State") == "Running":
        log("[skip] xscripts5 GPU worker already runs.")
        return 0
    if not _waiting():
        log("[skip] No waiting job in the anwar queue.")
        return 0

    env_script, config_wsl = q._assert_account_config(ACCOUNT, CONFIG)
    runner = q.ColabRunner(
        worker_id=94, command_runner=q.make_wsl_runner(env_script),
        logs_dir=q.DEFAULT_LOGS_DIR, config_path_override=config_wsl,
    )
    log("[probe] Requesting one L4 on xscripts5...")
    got = False
    handed_over = False
    try:
        try:
            runner._invoke(["new", "-s", SESSION, "--gpu", "L4"], use_worker_config=True, timeout_s=180.0, check=True)
            got = True
        except Exception as exc:
            log(f"[probe] {' '.join(str(exc).split())[-160:]}")
            # A timed-out request can still produce a VM: adopt it so that it never idles unseen.
            for wait in (0, 60):
                time.sleep(wait)
                if q._adopt_unused_gpu(ACCOUNT, env_script, config_wsl, SESSION, "L4").get("adopted"):
                    got = True
                    break
        if not got:
            log("[probe] No L4. Next try in about one hour.")
            return 0

        src = q._load_queue(SRC)
        idx = [i for i, j in enumerate(src["jobs"]) if j.get("status") == "pending"]
        idx = idx[len(idx) // 2:]
        if not idx:
            log("[probe] Got an L4, but no job waits now. Stopping it.")
            return 0
        dst = q._load_queue(DST)
        for i in idx:
            job = src["jobs"][i]
            dst["jobs"] = [j for j in dst["jobs"] if j["name"] != job["name"]] + [dict(job)]
            job["status"], job["moved_to"] = "moved", DST.name
        q._save_queue_atomic(SRC, src)
        q._save_queue_atomic(DST, dst)
        _ps(f"Start-ScheduledTask -TaskName {WORKER_TASK}")
        handed_over = True
        log(f"[probe] GOT L4 on xscripts5. Moved {[src['jobs'][i]['name'] for i in idx]} and started {WORKER_TASK}.")
        return 0
    finally:
        if got and not handed_over:
            runner.stop_session(SESSION)
            log("[probe] Stopped the unused L4.")


if __name__ == "__main__":
    raise SystemExit(main())
