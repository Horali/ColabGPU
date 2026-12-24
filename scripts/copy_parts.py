"""Copy the export parts of a finished domain job (l4_run.json) to the PC until all are there; the VM can run another job."""
import json, sys, time
from pathlib import Path
import run_x5_overnight_queue as q

account, config, session, remote, local, log_name = sys.argv[1:7]
log, _ = q._make_logger(q.DEFAULT_LOGS_DIR / f"{log_name}.log")
env, cfg = q._assert_account_config(account, config)
runner = q.ColabRunner(worker_id=87, command_runner=q.make_wsl_runner(env), logs_dir=q.DEFAULT_LOGS_DIR, config_path_override=cfg)
dst = Path(local)
dst.mkdir(parents=True, exist_ok=True)


def get(name):
    runner._invoke(["download", "-s", session, f"{remote}/{name}", q.win_to_wsl_path(str(dst / name))],
                   use_worker_config=True, timeout_s=360.0, check=True)


fails = 0
while fails < 40:
    try:
        if not (dst / "l4_run.json").is_file():
            get("l4_run.json")
        parts = json.loads((dst / "l4_run.json").read_text(encoding="utf-8"))["parts"]
        todo = [n for n, p in parts.items() if not (dst / n).is_file() or q._sha256_file(dst / n) != p["sha256"]]
        if not todo:
            log(f"[parts] all {len(parts)} parts are on the PC.")
            raise SystemExit(0)
        log(f"[parts] {len(parts) - len(todo)}/{len(parts)} on the PC.")
        # Last part first: the small adapter before the big model.
        for n in sorted(todo, reverse=True)[:5]:
            get(n)
        fails = 0
    except Exception as exc:
        fails += 1
        log(f"[parts warn {fails}/40] {str(exc)[:160]}")
        time.sleep(30)
raise SystemExit(1)
