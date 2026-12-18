"""CLI helpers invoked by g4.ps1 for status, enqueue, auth checks, and session control."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from . import DEFAULT_CU_CAP, DEFAULT_DB_PATH
from .colab_runner import ColabRunner
from .queue_db import QueueDB


def _cmd_status(args: argparse.Namespace) -> int:
    db = QueueDB(args.db)
    summary = db.get_status_summary(cu_cap=args.cu_cap)
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    c = summary["counts"]
    print(
        f"Queue: pending={c['pending']} running={c['running']} done={c['done']} "
        f"failed={c['failed']} cancelled={c['cancelled']}"
    )
    print(
        f"CU Ledger: used={summary['cu_used']:.2f} / cap={summary['cu_cap']:.2f} "
        f"(remaining={summary['cu_remaining']:.2f}, sessions={summary['session_records']})"
    )
    if summary["running"]:
        print("Running jobs:")
        for j in summary["running"]:
            print(f"  - [{j['id']}] w{j['worker_id']} {j['name']} ({j['project']}, {j['gpu']}) started={j['started_at']}")
    if summary["pending"]:
        print("Pending jobs:")
        for j in summary["pending"]:
            print(f"  - [{j['id']}] p={j['priority']} {j['name']} ({j['project']}, {j['gpu']}, retries={j['retries']})")
    return 0


def _cmd_enqueue(args: argparse.Namespace) -> int:
    db = QueueDB(args.db)
    dl_map: dict[str, str] = {}
    for item in args.download:
        if "=" not in item:
            raise ValueError(f"Expected REMOTE=LOCAL_DIR for --download, got: {item!r}")
        remote, local = item.split("=", 1)
        dl_map[remote.strip()] = local.strip()

    env_vars: dict[str, str] = {}
    for item in args.env:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE for --env, got: {item!r}")
        k, v = item.split("=", 1)
        env_vars[k.strip()] = v

    job_id = db.enqueue_job(
        name=args.name,
        project=args.project,
        script_path=args.script,
        priority=args.priority,
        gpu=args.gpu,
        upload_paths=args.upload,
        download_map=dl_map,
        env_vars=env_vars,
        pip_packages=args.pip,
        max_hours=args.max_hours,
        cu_estimate=args.cu_estimate,
        replace_if_inactive=args.replace,
    )
    print(f"Enqueued job id={job_id} name='{args.name}' priority={args.priority} gpu={args.gpu.upper()}")
    return 0


def _cmd_cancel(args: argparse.Namespace) -> int:
    db = QueueDB(args.db)
    ok = db.cancel_job(args.name)
    print(f"Cancelled '{args.name}': {ok}")
    return 0 if ok else 1


def _cmd_colab_probe(args: argparse.Namespace) -> int:
    runner = ColabRunner(worker_id=args.worker_id)
    if args.action == "whoami":
        res = runner.check_whoami()
    elif args.action == "usage":
        res = runner.get_usage()
    elif args.action == "sessions":
        res = runner.list_sessions()
    elif args.action == "test-api":
        res = runner.test_public_api()
    elif args.action == "stop-all":
        for wid in range(1, args.workers + 1):
            w = ColabRunner(worker_id=wid)
            w.stop_session(f"g4_factory_w{wid}")
            w.stop_all_sessions()
        print(f"Stopped Colab sessions across worker configs 1..{args.workers}.")
        return 0
    else:
        raise ValueError(f"Unknown probe action: {args.action}")

    if res.stdout:
        print(res.stdout.rstrip())
    if res.stderr:
        print(res.stderr.rstrip(), file=sys.stderr)
    return res.returncode


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ColabGPU factory CLI")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status")
    p_st.add_argument("--cu-cap", type=float, default=DEFAULT_CU_CAP)
    p_st.add_argument("--json", action="store_true")

    p_enq = sub.add_parser("enqueue")
    p_enq.add_argument("--name", required=True)
    p_enq.add_argument("--project", required=True)
    p_enq.add_argument("--script", required=True)
    p_enq.add_argument("--priority", type=int, default=50)
    p_enq.add_argument("--gpu", default="G4")
    p_enq.add_argument("--upload", action="append", default=[])
    p_enq.add_argument("--download", action="append", default=[], help="REMOTE=LOCAL_DIR")
    p_enq.add_argument("--env", action="append", default=[], help="KEY=VALUE")
    p_enq.add_argument("--pip", action="append", default=[])
    p_enq.add_argument("--max-hours", type=float, default=10.0)
    p_enq.add_argument("--cu-estimate", type=float, default=0.0)
    p_enq.add_argument("--replace", action="store_true")

    p_can = sub.add_parser("cancel")
    p_can.add_argument("name")

    p_probe = sub.add_parser("probe")
    p_probe.add_argument("action", choices=["whoami", "usage", "sessions", "test-api", "stop-all"])
    p_probe.add_argument("--worker-id", type=int, default=1)
    p_probe.add_argument("--workers", type=int, default=2)

    args = parser.parse_args(argv)
    if args.cmd == "status":
        return _cmd_status(args)
    if args.cmd == "enqueue":
        return _cmd_enqueue(args)
    if args.cmd == "cancel":
        return _cmd_cancel(args)
    if args.cmd == "probe":
        return _cmd_colab_probe(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
