"""Start the Colab workers again after a Windows sign-in (task ColabGPU-Resume).

Only queues with a pending or running job start. A job without retries left is only re-attached:
it is never launched a second time. The worker tasks keep their own GPU limits.
  resume_workers.py            wait for the network, repair the queues, start the tasks
  resume_workers.py --dry-run  show the decisions only
"""
import argparse, ctypes, datetime as dt, json, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_x5_overnight_queue as q

# task: (account, config and session file, session, queue and log name)
WORKERS = {
    "ColabGPU-Anwar-L4": ("anwar", "anwar_l4.json", "anwar_l4", "anwar_l4"),
    "ColabGPU-Anwar-CPU1": ("anwar", "anwar_cpu1.json", "anwar_cpu1", "anwar_cpu1"),
    "ColabGPU-Anwar-CPU2": ("anwar", "anwar_cpu2.json", "anwar_cpu2", "anwar_cpu2"),
    "ColabGPU-X5-GPU": ("xscripts5", "x5_overnight_l4.json", "x5_l4_overnight", "x5_overnight_l4"),
}
# task: (worker task, job that must still be open; None = the helper ends by itself when all files are copied)
HELPERS = {"ColabGPU-Anwar-News": ("ColabGPU-Anwar-L4", None),
           "ColabGPU-Anwar-CPU2Side": ("ColabGPU-Anwar-L4", "dc2_r51_w4_x_cpu_live")}
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def plan(jobs, log_text, alive, now):
    """Repair the active jobs in place. Return (start the worker, notes)."""
    notes = []
    for j in jobs:
        if j.get("status") not in ("pending", "running"):
            continue
        name, why = j["name"], None
        launched = re.search(r"\[JOB LAUNCH(ED|ING)\] " + re.escape(name) + r"(\s|$)", log_text) is not None
        if j.get("close_after") and now >= dt.datetime.fromisoformat(j["close_after"]):
            why = f"no result before {j['close_after']}"
        elif int(j.get("attempts", 0)) >= q.MAX_JOB_ATTEMPTS or j.get("resume_only"):
            if j["status"] == "running" and launched:
                if alive:
                    j["attempts"], j["resume_only"] = q.MAX_JOB_ATTEMPTS - 1, True
                    notes.append(f"{name}: re-attach only")
                else:
                    why = "the machine was lost after the launch, and no retry is left"
            elif j["status"] == "running":
                j["attempts"] = q.MAX_JOB_ATTEMPTS - 1
                notes.append(f"{name}: never launched, setup starts again")
        if why:
            j["status"], j["last_error"] = "failed", f"Closed by resume_workers: {why}"
            j["finished_at"] = q._utc_now()
            notes.append(f"{name}: closed, {why}")
    return any(j.get("status") in ("pending", "running") for j in jobs), notes


def ps(cmd):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                       timeout=90, creationflags=NO_WINDOW)
    if r.returncode:
        raise RuntimeError(f"powershell: {r.stderr[:200]}")
    return r.stdout


def busy(task, needle):
    """True when the task runs, is disabled, or a process already uses its queue."""
    out = ps(f"$t=Get-ScheduledTask '{task}' -ErrorAction Stop; 'STATE='+$t.State; 'ARGS='+$t.Actions[0].Arguments; "
             "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | % { 'PROC='+$_.CommandLine }")
    if "--mode gpu" in out.split("PROC=")[0] and "--gpu-tier l4" not in out.split("PROC=")[0]:
        raise RuntimeError(f"{task} does not have --gpu-tier l4")
    return "STATE=Ready" not in out or any(needle in p for p in out.split("PROC=")[1:])


def endpoint(account, config, session):
    f = f"/home/horali/.colab_accounts/{account}/.config/colab-cli/{config}"
    r = subprocess.run(["wsl", "-d", "Ubuntu", "--", "cat", f], capture_output=True, text=True,
                       timeout=60, creationflags=NO_WINDOW)
    if r.returncode:
        return None  # no file: no saved machine
    v = json.loads(r.stdout or "{}").get(session)
    return v.get("endpoint") if isinstance(v, dict) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    dry = ap.parse_args().dry_run
    log, _ = q._make_logger(q.DEFAULT_LOGS_DIR / "resume_workers.log")
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateMutexW(None, False, "Local\\ColabGPU-Resume")
    if ctypes.get_last_error() == 183:
        log("[resume] another copy runs; stop.")
        return 0
    log(f"[resume] start dry={dry}")
    todo, ok, end = dict(WORKERS), set(), time.monotonic() + 2 * 3600
    while todo and time.monotonic() < end:
        for task, (account, config, session, name) in list(todo.items()):
            try:
                path = ROOT / "queue" / f"{name}_queue.json"
                if busy(task, path.name):
                    log(f"[resume] {task}: already runs or is disabled; not touched.")
                    ok.add(task)
                    del todo[task]
                    continue
                data = q._load_queue(path)
                if any(j.get("status") in ("pending", "running") for j in data["jobs"]):
                    env, _ = q._assert_account_config(account, config)
                    live = {a["endpoint"] for a in q._account_state(account, env)["assignments"]}
                    logf = q.DEFAULT_LOGS_DIR / f"{name}.log"
                    text = logf.read_text(encoding="utf-8", errors="replace") if logf.is_file() else ""
                    alive = endpoint(account, config, session) in live
                    start, notes = plan(data["jobs"], text, alive, dt.datetime.now(dt.timezone.utc))
                    log(f"[resume] {task}: machine alive={alive} start={start} {notes}")
                    if not dry:
                        q._save_queue_atomic(path, data)
                        if start:
                            ps(f"Start-ScheduledTask '{task}' -ErrorAction Stop")
                            ok.add(task)
                        elif alive:
                            log(f"[resume] WARNING {task}: no job left, but its machine still runs; stop it by hand.")
                else:
                    log(f"[resume] {task}: no active job.")
                del todo[task]
            except Exception as exc:
                log(f"[resume] {task}: {type(exc).__name__}: {str(exc)[:200]}; try again in 60 s.")
        if todo:
            time.sleep(60)
    for task, (main_task, job) in HELPERS.items():
        data = q._load_queue(ROOT / "queue" / f"{WORKERS[main_task][3]}_queue.json")
        if main_task in ok and (job is None or any(j["name"] == job and j["status"] in ("pending", "running") for j in data["jobs"])) \
                and not busy(task, f"--job {job}" if job else "copy_parts.py"):
            log(f"[resume] {task}: helper for {job}")
            if not dry:
                ps(f"Start-ScheduledTask '{task}' -ErrorAction Stop")
    log(f"[resume] end; not handled: {list(todo) or 'none'}")
    return 1 if todo else 0


if __name__ == "__main__":
    raise SystemExit(main())
