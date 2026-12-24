"""Keep the result folder of a Wave 4 CPU job safe: tar plus SHA-256 pair for the queue worker.

pack.py loop <out>            copies a settled result folder every 4 minutes
pack.py final <out> <rc> <t0> writes job_status.json and the files that the queue worker expects
"""
import hashlib, json, os, shutil, sys, tarfile, time, zipfile
from pathlib import Path

mode, out = sys.argv[1], Path(sys.argv[2])
res, ck = out / "result", out / "ck"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def files():
    return sorted(p for p in res.rglob("*") if p.is_file())


def snap():
    ck.mkdir(exist_ok=True)
    tmp, tar, pin = ck / "t.tmp", ck / "checkpoints.tar", ck / "checkpoints.tar.sha256"
    with tarfile.open(tmp, "w") as t:
        t.add(res, "result")
        if (out / "job_status.json").is_file():
            t.add(out / "job_status.json", "job_status.json")
    digest = sha(tmp)
    pin.unlink(missing_ok=True)
    os.replace(tmp, tar)
    (ck / "p.tmp").write_text(digest + "  checkpoints.tar", encoding="ascii")
    os.replace(ck / "p.tmp", pin)


if mode == "loop":
    last = None
    while True:
        time.sleep(240)
        try:
            state = [(str(p), p.stat().st_size, p.stat().st_mtime) for p in files()]
            if state and state != last and time.time() - max(s[2] for s in state) > 45:
                snap()
                last = state
        except OSError:
            pass
else:
    rc, t0 = int(sys.argv[3]), int(sys.argv[4])
    res.mkdir(exist_ok=True)
    status = {"rc": rc, "minutes": round((time.time() - t0) / 60, 2),
              "files": {str(p.relative_to(res)): [p.stat().st_size, sha(p)] for p in files()}}
    text = json.dumps(status, indent=1)
    (out / "job_status.json").write_text(text, encoding="utf-8")
    rep, raw = out / "benchmark_report.json", out / "raw_outputs.zip"
    if (res / rep.name).is_file():
        shutil.copyfile(res / rep.name, rep)
    else:
        rep.write_text(json.dumps({"wrapper_stub": "the job wrote no benchmark_report.json", "rc": rc}), encoding="utf-8")
    if (res / raw.name).is_file():
        shutil.copyfile(res / raw.name, raw)
    else:
        with zipfile.ZipFile(raw, "w") as z:
            z.writestr("WRAPPER_STUB_job_status.json", text)
    snap()
    print("[wrapper] rc=%d minutes=%s files=%d tar_bytes=%d" % (rc, status["minutes"], len(status["files"]), (ck / "checkpoints.tar").stat().st_size), flush=True)
