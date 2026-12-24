"""Start one queued job early, beside the job that a queue worker already runs on the same VM.

The job stays "pending" in the worker's queue. When the worker reaches it, the worker re-attaches
to the live process, downloads the final files and stops the VM. This helper never requests, adopts
or stops a VM. It waits until the worker has launched its own job (the DEV panel is then on the VM),
starts the side job, and copies each finished oof_* file to <local_out_dir>/partial.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_x5_overnight_queue as q  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("account", "config-name", "session", "queue-file", "worker-log", "job", "log-name"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--worker-id", type=int, required=True)
    a = ap.parse_args()
    log, raw = q._make_logger(q.DEFAULT_LOGS_DIR / f"{a.log_name}.log")
    job = next(j for j in q._load_queue(Path(a.queue_file))["jobs"] if j["name"] == a.job)
    if job["status"] not in ("pending", "running"):
        raise SystemExit(f"{a.job} is {job['status']}, not pending or running")
    out, work, sha = job["remote_out_dir"], job["remote_work_dir"], job["overlay_sha256"].lower()
    ov = Path(job["overlay_zip"])
    if q._sha256_file(ov) != sha:
        raise SystemExit("overlay SHA mismatch")

    log(f"[side] {a.job}: waiting until the worker launches its own job.")
    deadline = time.monotonic() + 12 * 3600
    while True:
        # Only the part after the last worker start counts.
        text = Path(a.worker_log).read_text(encoding="utf-8", errors="replace").rsplit("[start] account=", 1)[-1]
        tail = text.rsplit("[JOB START]", 1)[-1]
        # A worker that re-attaches to a live job writes "[reattach]"; the panel is on the VM then too.
        # When the worker itself runs this job, wait for its launch and only copy files.
        own = tail.lstrip().startswith(f"{a.job} ")
        triggers = ("[gpu ready]", "[cpu ready]") if job.get("no_panel") and not own else ("[JOB LAUNCHED]", "[reattach]")
        if any(t in tail for t in triggers) and "[JOB ERROR]" not in tail:
            break
        if time.monotonic() > deadline:
            raise SystemExit("the worker did not launch in 12 h")
        time.sleep(20)

    env_script, config_wsl = q._assert_account_config(a.account, a.config_name)
    runner = q.ColabRunner(
        worker_id=a.worker_id, command_runner=q.make_wsl_runner(env_script),
        logs_dir=q.DEFAULT_LOGS_DIR, config_path_override=config_wsl,
    )

    def remote(code: str, marker: str, timeout_s: float = 60.0) -> dict:
        return q._parse_marker_json(runner._exec_inline(a.session, code, timeout_s=timeout_s, retries=2).stdout, marker)

    state = remote(
        f"import json, pathlib; o = pathlib.Path({out!r})\n"
        "print('SIDE_JSON:' + json.dumps({'pid': (o/'train.pid').read_text() if (o/'train.pid').is_file() else ''}))",
        "SIDE_JSON:",
    )
    if state["pid"]:
        pid = int(state["pid"])
        log(f"[side] Already started, pid={pid}.")
    else:
        rzip = f"{q.REMOTE_BUNDLE_DIR}/{ov.name}"
        q._upload_in_parts(runner, a.session, ov, rzip, sha, a.worker_id, log)
        res = runner._exec_inline(a.session, q._plain_setup(rzip, sha, work) if job.get("no_panel") else q._build_setup_code(
            remote_base_zip=f"{q.REMOTE_BUNDLE_DIR}/{q.DEFAULT_BASE_BUNDLE.name}", remote_overlay_zip=rzip,
            expected_overlay_sha=sha, remote_data_dir=q.REMOTE_DATA_DIR,
            remote_dev_only_dir=q.REMOTE_DEV_ONLY_DIR, remote_work_dir=work), timeout_s=90.0, retries=3)
        raw(res.stdout)
        if "SETUP_OK" not in (res.stdout or ""):
            raise SystemExit("setup failed")
        runner._exec_inline(a.session, q._mark_work_dir(work, sha), timeout_s=45.0, retries=2)
        res = runner._exec_inline(a.session, q._build_launch_code(
            remote_work_dir=work, remote_data_dir=q.REMOTE_DEV_ONLY_DIR, remote_out_dir=out,
            threads=int(job["threads"]), use_cuda=bool(job["cuda"]), custom_cmd=job["custom_cmd"]),
            timeout_s=90.0, retries=0)
        pid = q._parse_launched_pid(res.stdout)
        log(f"[side] LAUNCHED {a.job} pid={pid}")

    partial = Path(job["local_out_dir"]) / "partial"
    partial.mkdir(parents=True, exist_ok=True)
    offset = errors = polls = 0
    while True:
        try:
            info = remote(q._build_poll_code(out, pid, offset, True), "POLL_JSON:")
            errors = 0
        except Exception as exc:
            errors += 1
            log(f"[side poll warn {errors}/15] {str(exc)[:160]}")
            if errors >= 15:
                raise SystemExit("VM not reachable; the worker keeps the job in its queue")
            time.sleep(60)
            continue
        offset = int(info["offset"])
        if info.get("chunk"):
            raw(info["chunk"])
        if polls % 5 == 0 or info["rc"] is not None or not info["alive"]:
            log(f"[side status] rc={info['rc']} alive={info['alive']} gpu={info['gpu']} "
                f"load1={info['load1']} mem_avail={info['mem_avail_gib']}GiB")
        polls += 1
        try:
            # Only files that did not change for 45 s: a family file can still be in writing.
            files = remote(
                f"import hashlib, json, pathlib, time; o = pathlib.Path({out!r})\n"
                "fs = [p for p in o.glob('oof_*') if time.time() - p.stat().st_mtime > 45]\n"
                "print('FILES_JSON:' + json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in fs}))",
                "FILES_JSON:",
            )
            for name, want in files.items():
                dst = partial / name
                if dst.is_file() and q._sha256_file(dst) == want:
                    continue
                runner._invoke(["download", "-s", a.session, f"{out}/{name}", q.win_to_wsl_path(str(dst))],
                               use_worker_config=True, timeout_s=360.0, check=True)
                ok = q._sha256_file(dst) == want
                log(f"[side copy {'ok' if ok else 'BAD'}] {name} sha={want}")
            if job.get("ack") and info["rc"] is None and files.keys() and all(
                (partial / n).is_file() and q._sha256_file(partial / n) == h for n, h in files.items()
            ):
                # The job waits for this file before it exits, so the worker cannot stop the VM too early.
                remote(f"import pathlib; o = pathlib.Path({out!r}); z = o / 'raw_outputs.zip'\n"
                       f"import time; r = z.is_file() and time.time() - z.stat().st_mtime > 60 and len(list(o.glob('oof_*'))) == {len(files)}\n"
                       "r and (o / 'COPIED').touch(); print('ACK_JSON:{}')", "ACK_JSON:")
        except Exception as exc:
            log(f"[side copy warn] {str(exc)[:160]}")
        if info["rc"] is not None or not info["alive"]:
            log(f"[side] Ended with rc={info['rc']}. The queue worker downloads the final files.")
            return 0
        time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
