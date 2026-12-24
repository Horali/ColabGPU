"""x_live.py <package zip> <data> <job folder>: run the slot X CPU package and offer each new file as oof_* for the side helper.

A restart keeps the first start time and the result folder, so finished folds are not fitted again.
"""
import json, os, shutil, subprocess, sys, tarfile, time, zipfile
from pathlib import Path

LIMIT, PART = 8 * 3600, 20 * 1024 * 1024
pkg, data, o = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out, stamp = o / "result", o / "start_epoch"
if not stamp.is_file():
    stamp.write_text(str(int(time.time())))
start = int(stamp.read_text())
offered = {}


def offer(src, name):
    """Copy a finished file to oof_<name>, in parts of 20 MiB when it is large."""
    if not src.is_file() or offered.get(name) == src.stat().st_mtime_ns:
        return
    size, mt = src.stat().st_size, src.stat().st_mtime_ns
    with open(src, "rb") as f:
        for i in range(max(1, -(-size // PART))):
            tmp = o / "new.tmp"
            tmp.write_bytes(f.read(PART))
            os.replace(tmp, o / (f"oof_{name}" + (f".part{i:03d}" if size > PART else "")))
    offered[name] = mt


def export(final=False):
    for fold in ("F0", "F1", "F2"):
        d = out / fold
        if (d / "train.json").is_file():
            offer(d / "train.json", f"{fold}_train.json")
            t = o / f"{fold}_model.tar"
            if not t.is_file():
                with tarfile.open(o / "model.tmp", "w") as z:
                    z.add(d / "model", "model")
                os.replace(o / "model.tmp", t)
            offer(t, f"{fold}_model.tar")
        if (d / "fold.json").is_file():
            for n in ("predictions.npz", "fold.json", "compare.json"):
                offer(d / n, f"{fold}_{n}")
            offer(d / "logs" / "train.log", f"{fold}_train.log")
    if final:
        for n in ("report.json", "SHA256SUMS.json", "x_cpu_job_result.zip"):
            offer(out / n, n)


left = start + LIMIT - time.time()
print(f"[x_live] start_epoch={start} minutes_left={left / 60:.0f}", flush=True)
rc = 98
if left > 60:
    code = Path("/content/x_live_code")
    if not (code / "job" / "run.py").is_file():
        shutil.rmtree(code, ignore_errors=True)
        with zipfile.ZipFile(pkg) as z:
            z.extractall(code / "job")
    p = subprocess.Popen([sys.executable, str(code / "job" / "run.py"), "--data", data, "--out", str(out)],
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), start_new_session=True)
    while p.poll() is None:
        if time.time() > start + LIMIT:
            os.killpg(p.pid, 9)
            print("[x_live] the 8 h limit is over", flush=True)
        time.sleep(20)
        try:
            export()
        except OSError as exc:
            print("[x_live] export:", exc, flush=True)
    rc = p.returncode
export(final=True)
status = json.dumps({"rc": rc, "minutes": round((time.time() - start) / 60, 1)})
print("[wrapper] rc=%d status=%s" % (rc, status), flush=True)
(o / "job_status.json").write_text(status)
(o / "benchmark_report.json").write_text(json.dumps({"wrapper_stub": "see report.json", "rc": rc}))
with zipfile.ZipFile(o / "raw_outputs.zip", "w") as z:
    z.writestr("WRAPPER_STUB_job_status.json", status)
# Wait up to 1 h until the side helper has copied all files.
for _ in range(240):
    if (o / "COPIED").exists():
        break
    time.sleep(15)
