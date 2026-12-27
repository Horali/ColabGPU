"""Headless runner for MoneyLab Episode 2 (v2 + v1) on Colab High-RAM CPU (`moneylab_cpu`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = REPO_ROOT / "logs"
OUT_META_DIR = REPO_ROOT / "outputs" / "moneylab_ep2"

WSL_DISTRO = "Ubuntu"
WSL_ENV_ANWAR = "/mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_env_anwar.sh"
ANWAR_CFG = "/home/horali/.colab_accounts/anwar/.config/colab-cli/moneylab_cpu.json"
SESSION = "moneylab_cpu"

PACKAGE_LOCAL = Path(r"C:\Users\child\PROJECTS\MoneyLab\ends-style-demo\ep2\work\ep2_linux_render.tar.gz")
PACKAGE_SHA256 = "da50f0ab5dd9b11d93083a58f05fc5af5fa8363b09ab2544edcbf23401a90dfa"

REMOTE_WORK = "/content/moneylab_work"
REMOTE_PACKAGE = f"{REMOTE_WORK}/ep2_linux_render.tar.gz"
REMOTE_LOG = "/content/moneylab_ep2_render.log"
REMOTE_STATUS = "/content/moneylab_ep2_status.json"
REMOTE_SCRIPT = "/content/run_moneylab_ep2_remote.sh"

LOCAL_OUT_DIR = Path(r"C:\Users\child\PROJECTS\MoneyLab\ends-style-demo\ep2\output")
OUTPUT_FILES = [
    ("v2", "middle_ages_phone_v2_chatterbox.mp4", 3701),
    ("v1", "middle_ages_phone_v1_ends_vibe.mp4", 3594),
]

UPLOAD_CHUNK_BYTES = 3 * 1024 * 1024  # 3 MiB for slow home uplink
DOWNLOAD_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB for resumable downlink


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        with (LOGS_DIR / "moneylab_ep2.log").open("a", encoding="utf-8") as lf:
            lf.write(line + "\n")
    except Exception:
        pass


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    drive = s[0].lower()
    rest = s[2:].replace("\\", "/").lstrip("/")
    return f"/mnt/{drive}/{rest}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def run_colab(args: list[str], *, timeout_s: float = 300.0, check: bool = True) -> subprocess.CompletedProcess[str]:
    quoted = " ".join(shlex.quote(a) for a in args)
    bash_cmd = f"source {shlex.quote(WSL_ENV_ANWAR)} && colab --config {shlex.quote(ANWAR_CFG)} {quoted}"
    proc = subprocess.run(
        ["wsl", "-d", WSL_DISTRO, "--", "bash", "-c", bash_cmd],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"colab failed (rc={proc.returncode}): {quoted}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def exec_py(code: str, *, timeout_s: float = 120.0, retries: int = 2) -> str:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        suffix=".py",
        prefix="_ml_exec_",
        dir=LOGS_DIR,
        delete=False,
    ) as tf:
        tf.write(code)
        tmp = Path(tf.name)
    try:
        wsl_f = win_to_wsl(tmp)
        last_err: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                proc = run_colab(
                    ["exec", "-s", SESSION, "--timeout", str(int(timeout_s)), "-f", wsl_f],
                    timeout_s=timeout_s + 45.0,
                    check=True,
                )
                return proc.stdout
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    log(f"exec_py attempt {attempt} failed ({exc}); retrying in 5s...")
                    time.sleep(5)
        assert last_err is not None
        raise last_err
    finally:
        tmp.unlink(missing_ok=True)


def parse_json_marker(stdout: str, marker: str = "__JSON__") -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        if marker in line:
            return json.loads(line.split(marker, 1)[1].strip())
    raise RuntimeError(f"Marker {marker} not found in output:\n{stdout}")


def step_probe() -> dict[str, Any]:
    log("Probing moneylab_cpu session and environment...")
    sessions = run_colab(["sessions"], timeout_s=60.0)
    log(f"Sessions:\n{sessions.stdout.strip()}")
    code = f"""
import json, os, pathlib, shutil, subprocess
work = pathlib.Path({REMOTE_WORK!r})
work.mkdir(parents=True, exist_ok=True)
def cmd(c):
    return subprocess.check_output(['bash', '-lc', c], text=True).strip()
info = {{
    'nproc': cmd('nproc'),
    'cpu_max': cmd('cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo none'),
    'node': cmd('node -v'),
    'npm': cmd('npm -v'),
    'ffmpeg': cmd('ffmpeg -version | head -n 1'),
    'df_content': cmd('df -h /content | tail -n 1'),
    'mem_avail_gib': round(int(cmd("awk '/MemAvailable:/ {{print $2}}' /proc/meminfo")) / 1048576.0, 2),
    'has_canvas': (work / 'node_modules' / '@napi-rs' / 'canvas').is_dir(),
    'work_entries': sorted(p.name for p in work.iterdir()),
    'pkg_exists': pathlib.Path({REMOTE_PACKAGE!r}).is_file(),
}}
print('__JSON__' + json.dumps(info))
"""
    out = exec_py(code, timeout_s=90.0)
    info = parse_json_marker(out)
    log(f"VM probe OK: {json.dumps(info)}")
    return info


def step_upload() -> None:
    if not PACKAGE_LOCAL.is_file():
        raise FileNotFoundError(f"Missing package: {PACKAGE_LOCAL}")
    local_sha = sha256_file(PACKAGE_LOCAL)
    if local_sha.lower() != PACKAGE_SHA256.lower():
        raise RuntimeError(f"Local SHA mismatch: {local_sha} != {PACKAGE_SHA256}")
    total_size = PACKAGE_LOCAL.stat().st_size
    log(f"Local package verified: {PACKAGE_LOCAL.name} ({total_size:,} B, sha256={local_sha[:12]}...)")

    # Check if already present and matching SHA-256 on VM
    check_code = f"""
import hashlib, json, pathlib
p = pathlib.Path({REMOTE_PACKAGE!r})
if p.is_file() and p.stat().st_size == {total_size}:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    sha = h.hexdigest()
else:
    sha = ''
# Also list any existing .part files with sizes
parts_dir = pathlib.Path({REMOTE_WORK!r}) / '.upload_parts'
parts_dir.mkdir(parents=True, exist_ok=True)
existing = {{x.name: x.stat().st_size for x in parts_dir.glob('part_*')}}
print('__JSON__' + json.dumps({{'sha': sha, 'existing': existing}}))
"""
    res = parse_json_marker(exec_py(check_code, timeout_s=120.0))
    if res["sha"].lower() == PACKAGE_SHA256.lower():
        log("Remote package already present with exact SHA-256; skipping upload.")
        return

    existing_parts: dict[str, int] = res["existing"]
    n_chunks = (total_size + UPLOAD_CHUNK_BYTES - 1) // UPLOAD_CHUNK_BYTES
    log(f"Uploading in {n_chunks} chunks of {UPLOAD_CHUNK_BYTES // (1024 * 1024)} MiB (already on VM: {len(existing_parts)})...")

    tmp_dir = Path(tempfile.mkdtemp(prefix="_ml_up_", dir=LOGS_DIR))
    t0 = time.time()
    uploaded_bytes = 0
    try:
        with PACKAGE_LOCAL.open("rb") as src:
            for idx in range(n_chunks):
                chunk = src.read(UPLOAD_CHUNK_BYTES)
                part_name = f"part_{idx:04d}"
                remote_part = f"{REMOTE_WORK}/.upload_parts/{part_name}"
                if existing_parts.get(part_name) == len(chunk):
                    continue
                part_local = tmp_dir / part_name
                part_local.write_bytes(chunk)
                try:
                    last_err: Exception | None = None
                    for attempt in range(1, 5):
                        try:
                            run_colab(
                                ["upload", "-s", SESSION, win_to_wsl(part_local), remote_part],
                                timeout_s=300.0,
                                check=True,
                            )
                            last_err = None
                            break
                        except Exception as exc:
                            last_err = exc
                            log(f"Chunk {idx+1}/{n_chunks} attempt {attempt} failed: {exc}")
                            time.sleep(5 * attempt)
                    if last_err is not None:
                        raise last_err
                    uploaded_bytes += len(chunk)
                    elapsed = max(0.1, time.time() - t0)
                    rate_kbps = (uploaded_bytes / 1024.0) / elapsed
                    if (idx + 1) % 5 == 0 or idx == n_chunks - 1 or idx == 0:
                        log(f"Uploaded chunk {idx+1}/{n_chunks} ({(idx+1)*100.0/n_chunks:.1f}%, avg {rate_kbps:.1f} KB/s)")
                finally:
                    part_local.unlink(missing_ok=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    log("Reassembling and verifying SHA-256 on Colab VM...")
    reassemble_code = f"""
import hashlib, json, pathlib, shutil
parts_dir = pathlib.Path({REMOTE_WORK!r}) / '.upload_parts'
dst = pathlib.Path({REMOTE_PACKAGE!r})
h = hashlib.sha256()
with dst.open('wb') as out:
    for idx in range({n_chunks}):
        p = parts_dir / f'part_{{idx:04d}}'
        with p.open('rb') as inp:
            while True:
                b = inp.read(1048576)
                if not b:
                    break
                h.update(b)
                out.write(b)
actual = h.hexdigest()
if actual != {PACKAGE_SHA256!r}:
    dst.unlink(missing_ok=True)
    raise RuntimeError(f'SHA mismatch after reassembly: {{actual}} != {PACKAGE_SHA256}')
shutil.rmtree(parts_dir, ignore_errors=True)
print('__JSON__' + json.dumps({{'sha': actual, 'size': dst.stat().st_size}}))
"""
    reasm = parse_json_marker(exec_py(reassemble_code, timeout_s=180.0))
    log(f"Upload complete and verified on VM: {reasm}")


def step_launch_detached() -> None:
    log("Extracting package and launching detached render (v2 first, then v1)...")
    remote_bash = f"""#!/usr/bin/env bash
set -euo pipefail
cd {REMOTE_WORK}
echo "=== [$(date -u +%FT%TZ)] Extracting package ==="
tar -xzf {REMOTE_PACKAGE}
if [ ! -d node_modules/@napi-rs/canvas ]; then
  echo "=== [$(date -u +%FT%TZ)] Installing npm deps ==="
  npm i
fi
echo "=== [$(date -u +%FT%TZ)] Starting v2 render ==="
t0_v2=$(date +%s)
KEEP_MIX=1 PROCS=8 bash ep2/build.sh v2
rc_v2=$?
t1_v2=$(date +%s)
echo "=== [$(date -u +%FT%TZ)] v2 finished rc=$rc_v2 elapsed=$((t1_v2 - t0_v2))s ==="

echo "=== [$(date -u +%FT%TZ)] Starting v1 render ==="
t0_v1=$(date +%s)
KEEP_MIX=1 PROCS=8 bash ep2/build.sh v1
rc_v1=$?
t1_v1=$(date +%s)
echo "=== [$(date -u +%FT%TZ)] v1 finished rc=$rc_v1 elapsed=$((t1_v1 - t0_v1))s ==="

python3 - << 'PYEOF'
import hashlib, json, pathlib, subprocess, time
out_dir = pathlib.Path({REMOTE_WORK!r}) / 'ep2' / 'output'
files = {{}}
for key, fname in [('v2', 'middle_ages_phone_v2_chatterbox.mp4'), ('v1', 'middle_ages_phone_v1_ends_vibe.mp4')]:
    p = out_dir / fname
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-show_format', '-show_streams', '-of', 'json', str(p)
    ], text=True))
    vstreams = [s for s in probe.get('streams', []) if s.get('codec_type') == 'video']
    astreams = [s for s in probe.get('streams', []) if s.get('codec_type') == 'audio']
    vs = vstreams[0] if vstreams else {{}}
    a_s = astreams[0] if astreams else {{}}
    files[key] = {{
        'name': fname,
        'remote_path': str(p),
        'size': p.stat().st_size,
        'sha256': h.hexdigest(),
        'width': vs.get('width'),
        'height': vs.get('height'),
        'r_frame_rate': vs.get('r_frame_rate'),
        'pix_fmt': vs.get('pix_fmt'),
        'nb_read_frames': vs.get('nb_read_frames'),
        'nb_frames': vs.get('nb_frames'),
        'duration': probe.get('format', {{}}).get('duration'),
        'audio_codec': a_s.get('codec_name'),
        'audio_sample_rate': a_s.get('sample_rate'),
    }}
status = {{
    'state': 'done',
    'rc': 0,
    'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'files': files,
}}
pathlib.Path({REMOTE_STATUS!r}).write_text(json.dumps(status, indent=2))
print('=== ALL DONE ===')
PYEOF
"""
    wrapper_bash = f"""#!/usr/bin/env bash
set +e
bash {REMOTE_SCRIPT} > {REMOTE_LOG} 2>&1
rc=$?
if [ $rc -ne 0 ] && [ ! -f {REMOTE_STATUS} ]; then
  python3 -c "import json, pathlib, time; pathlib.Path({REMOTE_STATUS!r}).write_text(json.dumps({{'state':'failed','rc':$rc,'finished_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}}))"
fi
"""
    launcher_py = f"""
import json, os, pathlib, stat, subprocess, time
script = pathlib.Path({REMOTE_SCRIPT!r})
script.write_text({remote_bash!r}, encoding='utf-8')
script.chmod(0o755)
status_path = pathlib.Path({REMOTE_STATUS!r})
status_path.unlink(missing_ok=True)
wpath = pathlib.Path('/content/run_moneylab_wrapper.sh')
wpath.write_text({wrapper_bash!r}, encoding='utf-8')
wpath.chmod(0o755)
p = subprocess.Popen(
    ['nohup', 'bash', str(wpath)],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
pathlib.Path('/content/moneylab_ep2.pid').write_text(str(p.pid))
time.sleep(2)
alive = pathlib.Path(f'/proc/{{p.pid}}').exists()
print('__JSON__' + json.dumps({{'pid': p.pid, 'alive': alive}}))
"""
    out = parse_json_marker(exec_py(launcher_py, timeout_s=90.0))
    log(f"Detached render started: {out}")


def step_wait(poll_s: int = 30, max_wait_s: int = 5400) -> dict[str, Any]:
    log(f"Monitoring detached render every {poll_s}s (max {max_wait_s}s)...")
    t0 = time.time()
    last_log_size = 0
    while True:
        code = f"""
import json, pathlib, subprocess
st = pathlib.Path({REMOTE_STATUS!r})
lg = pathlib.Path({REMOTE_LOG!r})
pid_f = pathlib.Path('/content/moneylab_ep2.pid')
pid = int(pid_f.read_text().strip()) if pid_f.is_file() else -1
alive = pid > 0 and pathlib.Path(f'/proc/{{pid}}').exists()
tail = ''
lsize = 0
if lg.is_file():
    data = lg.read_bytes()
    lsize = len(data)
    tail = data[-2000:].decode('utf-8', errors='replace')
status = json.loads(st.read_text()) if st.is_file() else None
# Also check running node/ffmpeg processes
procs = subprocess.check_output(['bash', '-lc', 'ps -eo pid,pcpu,pmem,etime,comm | grep -E "node|ffmpeg|build.sh|run_moneylab" | grep -v grep || true'], text=True).strip()
print('__JSON__' + json.dumps({{'alive': alive, 'pid': pid, 'log_size': lsize, 'tail': tail, 'status': status, 'procs': procs}}))
"""
        info = parse_json_marker(exec_py(code, timeout_s=90.0, retries=3))
        elapsed = int(time.time() - t0)
        if info["log_size"] != last_log_size:
            last_log_size = info["log_size"]
            tail_lines = [ln for ln in info["tail"].splitlines() if ln.strip()][-4:]
            log(f"[{elapsed}s] alive={info['alive']} log={last_log_size}B | " + " || ".join(tail_lines))
        else:
            p_summary = info["procs"].replace("\n", " ; ")[:200]
            log(f"[{elapsed}s] alive={info['alive']} log={last_log_size}B procs=[{p_summary}]")

        if info["status"] is not None:
            st = info["status"]
            if st.get("state") != "done" or st.get("rc") != 0:
                log(f"Remote render FAILED:\n{info['tail']}")
                raise RuntimeError(f"Remote render failed: {st}")
            log(f"Remote render DONE cleanly in {elapsed}s!")
            return st

        if not info["alive"]:
            log(f"Detached process exited without status file! Log tail:\n{info['tail']}")
            raise RuntimeError("Detached render exited without writing status file.")

        if time.time() - t0 > max_wait_s:
            raise TimeoutError(f"Timed out waiting for render after {max_wait_s}s")

        time.sleep(poll_s)


def download_chunked_mp4(remote_path: str, local_dest: Path, expected_size: int, expected_sha: str) -> str:
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_out = local_dest.with_suffix(".mp4.tmp")
    part_local_dir = Path(tempfile.mkdtemp(prefix="_ml_dl_", dir=LOGS_DIR))
    n_chunks = (expected_size + DOWNLOAD_CHUNK_BYTES - 1) // DOWNLOAD_CHUNK_BYTES
    log(f"Downloading {local_dest.name} ({expected_size:,} B) in {n_chunks} chunks...")

    # Split on VM first (fast local disk, ~1s)
    split_code = f"""
import json, pathlib, shutil
src = pathlib.Path({remote_path!r})
pdir = pathlib.Path('/content/.dl_parts')
if pdir.exists():
    shutil.rmtree(pdir)
pdir.mkdir(parents=True)
sz = src.stat().st_size
with src.open('rb') as f:
    idx = 0
    while True:
        b = f.read({DOWNLOAD_CHUNK_BYTES})
        if not b:
            break
        (pdir / f'dl_{{idx:04d}}').write_bytes(b)
        idx += 1
print('__JSON__' + json.dumps({{'chunks': idx, 'size': sz}}))
"""
    sinfo = parse_json_marker(exec_py(split_code, timeout_s=180.0))
    assert sinfo["chunks"] == n_chunks and sinfo["size"] == expected_size

    h = hashlib.sha256()
    t0 = time.time()
    dl_bytes = 0
    try:
        with tmp_out.open("wb") as out_f:
            for idx in range(n_chunks):
                r_part = f"/content/.dl_parts/dl_{idx:04d}"
                l_part = part_local_dir / f"dl_{idx:04d}"
                last_err: Exception | None = None
                for attempt in range(1, 5):
                    try:
                        run_colab(
                            ["download", "-s", SESSION, r_part, win_to_wsl(l_part)],
                            timeout_s=300.0,
                            check=True,
                        )
                        last_err = None
                        break
                    except Exception as exc:
                        last_err = exc
                        log(f"Download chunk {idx+1}/{n_chunks} attempt {attempt} failed: {exc}")
                        time.sleep(5 * attempt)
                if last_err is not None:
                    raise last_err
                data = l_part.read_bytes()
                out_f.write(data)
                h.update(data)
                dl_bytes += len(data)
                l_part.unlink(missing_ok=True)
                elapsed = max(0.1, time.time() - t0)
                mbps = (dl_bytes / (1024 * 1024)) / elapsed
                if (idx + 1) % 3 == 0 or idx == n_chunks - 1:
                    log(f"  {local_dest.name}: {idx+1}/{n_chunks} ({dl_bytes/(1024*1024):.1f} MiB, {mbps:.2f} MiB/s)")

        actual_sha = h.hexdigest()
        if actual_sha.lower() != expected_sha.lower():
            tmp_out.unlink(missing_ok=True)
            raise RuntimeError(f"Download SHA mismatch for {local_dest.name}: {actual_sha} != {expected_sha}")
        os.replace(tmp_out, local_dest)
        log(f"Verified & saved {local_dest} (sha256={actual_sha})")
        return actual_sha
    finally:
        shutil.rmtree(part_local_dir, ignore_errors=True)
        # Clean remote temp split dir
        try:
            exec_py("import shutil; shutil.rmtree('/content/.dl_parts', ignore_errors=True)", timeout_s=60.0, retries=1)
        except Exception:
            pass


def step_download(status: dict[str, Any]) -> dict[str, Any]:
    files_meta = status["files"]
    local_results: dict[str, Any] = {}
    # Download v2 first, then v1
    for key, fname, expected_frames in OUTPUT_FILES:
        rmeta = files_meta[key]
        dest = LOCAL_OUT_DIR / fname
        local_sha = download_chunked_mp4(
            rmeta["remote_path"],
            dest,
            int(rmeta["size"]),
            rmeta["sha256"],
        )
        # Local ffprobe verification if ffprobe is installed on Windows
        local_probe = None
        if shutil.which("ffprobe"):
            p = subprocess.run(
                ["ffprobe", "-v", "error", "-count_frames", "-show_format", "-show_streams", "-of", "json", str(dest)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if p.returncode == 0:
                pj = json.loads(p.stdout)
                vs = next((s for s in pj.get("streams", []) if s.get("codec_type") == "video"), {})
                local_probe = {
                    "width": vs.get("width"),
                    "height": vs.get("height"),
                    "r_frame_rate": vs.get("r_frame_rate"),
                    "pix_fmt": vs.get("pix_fmt"),
                    "nb_read_frames": vs.get("nb_read_frames"),
                    "duration": pj.get("format", {}).get("duration"),
                }
        local_results[key] = {
            "local_path": str(dest),
            "size": dest.stat().st_size,
            "remote_sha256": rmeta["sha256"],
            "local_sha256": local_sha,
            "sha256_match": local_sha.lower() == rmeta["sha256"].lower(),
            "expected_frames": expected_frames,
            "remote_probe": rmeta,
            "local_probe": local_probe,
        }
    # Also fetch remote render log for records
    OUT_META_DIR.mkdir(parents=True, exist_ok=True)
    try:
        run_colab(
            ["download", "-s", SESSION, REMOTE_LOG, win_to_wsl(OUT_META_DIR / "remote_render.log")],
            timeout_s=120.0,
            check=False,
        )
    except Exception:
        pass
    summary = {
        "finished_utc": status.get("finished_utc"),
        "results": local_results,
    }
    (OUT_META_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"Saved summary to {OUT_META_DIR / 'summary.json'}")
    return summary


def step_stop() -> dict[str, str]:
    log("Stopping moneylab_cpu session and checking usage...")
    stop_res = run_colab(["stop", "-s", SESSION], timeout_s=120.0, check=False)
    log(f"stop rc={stop_res.returncode}: {stop_res.stdout.strip()} {stop_res.stderr.strip()}")
    sess_res = run_colab(["sessions"], timeout_s=60.0, check=False)
    usage_res = run_colab(["usage"], timeout_s=60.0, check=False)
    log(f"Post-stop sessions: {sess_res.stdout.strip()}")
    log(f"Post-stop usage:\n{usage_res.stdout.strip()}")
    return {
        "sessions": sess_res.stdout.strip(),
        "usage": usage_res.stdout.strip(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--step",
        choices=["probe", "upload", "launch", "wait", "download", "stop", "all"],
        default="all",
    )
    args = parser.parse_args()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_META_DIR.mkdir(parents=True, exist_ok=True)

    if args.step == "probe":
        step_probe()
        return 0
    if args.step == "upload":
        step_upload()
        return 0
    if args.step == "launch":
        step_launch_detached()
        return 0
    if args.step == "wait":
        st = step_wait()
        (OUT_META_DIR / "remote_status.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
        return 0
    if args.step == "download":
        st = json.loads((OUT_META_DIR / "remote_status.json").read_text(encoding="utf-8"))
        step_download(st)
        return 0
    if args.step == "stop":
        step_stop()
        return 0

    # Full end-to-end pipeline
    step_probe()
    step_upload()
    step_launch_detached()
    st = step_wait()
    (OUT_META_DIR / "remote_status.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
    summary = step_download(st)
    stop_info = step_stop()
    summary["post_stop"] = stop_info
    (OUT_META_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("ALL STEPS COMPLETE AND moneylab_cpu STOPPED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
