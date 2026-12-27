"""Reusable headless Colab High-RAM CPU renderer for MoneyLab episodes (zero idle CU leak)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = REPO_ROOT / "logs"

WSL_DISTRO = "Ubuntu"
ACCOUNTS: dict[str, dict[str, str]] = {
    "xscripts5": {
        "env": "/mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_env_xscripts5.sh",
        "cfg": "/home/horali/.colab_accounts/xscripts5/.config/colab-cli/moneylab_cpu.json",
    },
    "anwar": {
        "env": "/mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_env_anwar.sh",
        "cfg": "/home/horali/.colab_accounts/anwar/.config/colab-cli/moneylab_cpu.json",
    },
}
SESSION = "moneylab_cpu"

UPLOAD_CHUNK_BYTES = 3 * 1024 * 1024
DOWNLOAD_CHUNK_BYTES = 16 * 1024 * 1024


class Runner:
    def __init__(self, job_name: str, account_order: list[str]) -> None:
        self.job_name = job_name
        self.account_order = account_order
        self.account: str | None = None
        self.log_path = LOGS_DIR / f"{job_name}.log"
        self.meta_dir = REPO_ROOT / "outputs" / job_name
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)

    def log(self, msg: str) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    @staticmethod
    def win_to_wsl(p: Path) -> str:
        s = str(p.resolve())
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/").lstrip("/")
        return f"/mnt/{drive}/{rest}"

    @staticmethod
    def sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                b = f.read(1024 * 1024)
                if not b:
                    break
                h.update(b)
        return h.hexdigest()

    def run_colab(
        self,
        args: list[str],
        *,
        account: str | None = None,
        timeout_s: float = 300.0,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        acct = account or self.account
        if not acct:
            raise RuntimeError("No active account selected.")
        info = ACCOUNTS[acct]
        quoted = " ".join(shlex.quote(a) for a in args)
        bash_cmd = f"source {shlex.quote(info['env'])} && colab --config {shlex.quote(info['cfg'])} {quoted}"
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
                f"colab ({acct}) failed (rc={proc.returncode}): {quoted}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return proc

    def exec_py(self, code: str, *, timeout_s: float = 120.0, retries: int = 2) -> str:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            suffix=".py",
            prefix=f"_{self.job_name}_",
            dir=LOGS_DIR,
            delete=False,
        ) as tf:
            tf.write(code)
            tmp = Path(tf.name)
        try:
            wsl_f = self.win_to_wsl(tmp)
            last_err: Exception | None = None
            for attempt in range(1, retries + 1):
                try:
                    proc = self.run_colab(
                        ["exec", "-s", SESSION, "--timeout", str(int(timeout_s)), "-f", wsl_f],
                        timeout_s=timeout_s + 45.0,
                        check=True,
                    )
                    return proc.stdout
                except Exception as exc:
                    last_err = exc
                    if attempt < retries:
                        self.log(f"exec_py attempt {attempt} failed ({exc}); retrying in 5s...")
                        time.sleep(5)
            assert last_err is not None
            raise last_err
        finally:
            tmp.unlink(missing_ok=True)

    @staticmethod
    def parse_json_marker(stdout: str, marker: str = "__JSON__") -> dict[str, Any]:
        for line in reversed(stdout.splitlines()):
            if marker in line:
                return json.loads(line.split(marker, 1)[1].strip())
        raise RuntimeError(f"Marker {marker} not found in output:\n{stdout}")

    def boot_high_ram_cpu(self) -> dict[str, Any]:
        last_err: Exception | None = None
        for acct in self.account_order:
            self.log(f"Trying High-RAM CPU session '{SESSION}' on account '{acct}'...")
            try:
                res = self.run_colab(
                    ["new", "-s", SESSION, "--high-mem"],
                    account=acct,
                    timeout_s=180.0,
                    check=True,
                )
                self.account = acct
                self.log(f"Allocated '{SESSION}' on '{acct}': {res.stdout.strip()}")
                break
            except Exception as exc:
                last_err = exc
                self.log(f"Account '{acct}' high-mem allocation failed: {exc}")
                # Ensure no stray session leaked
                try:
                    self.run_colab(["stop", "-s", SESSION], account=acct, timeout_s=60.0, check=False)
                except Exception:
                    pass
        if not self.account:
            raise RuntimeError(f"Could not allocate High-RAM CPU on any account: {last_err}")

        probe_code = """
import json, subprocess
def cmd(c):
    return subprocess.check_output(['bash', '-lc', c], text=True).strip()
info = {
    'nproc': cmd('nproc'),
    'cpu_max': cmd('cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo none'),
    'node': cmd('node -v 2>/dev/null || echo missing'),
    'npm': cmd('npm -v 2>/dev/null || echo missing'),
    'ffmpeg': cmd('ffmpeg -version 2>/dev/null | head -n 1 || echo missing'),
    'df_content': cmd('df -h /content | tail -n 1'),
    'mem_avail_gib': round(int(cmd("awk '/MemAvailable:/ {print $2}' /proc/meminfo")) / 1048576.0, 2),
}
print('__JSON__' + json.dumps(info))
"""
        info = self.parse_json_marker(self.exec_py(probe_code, timeout_s=90.0))
        info["account"] = self.account
        self.log(f"VM probe OK: {json.dumps(info)}")
        if int(info["nproc"]) < 8:
            raise RuntimeError(f"Expected >= 8 vCPUs, got {info['nproc']}")
        return info

    def upload_package(self, local_pkg: Path, expected_sha: str, remote_dir: str) -> str:
        if not local_pkg.is_file():
            raise FileNotFoundError(f"Package not found: {local_pkg}")
        actual_local = self.sha256_file(local_pkg)
        if actual_local.lower() != expected_sha.lower():
            raise RuntimeError(f"Local SHA mismatch: {actual_local} != {expected_sha}")
        total_size = local_pkg.stat().st_size
        remote_pkg = f"{remote_dir.rstrip('/')}/{local_pkg.name}"
        self.log(f"Local package verified: {local_pkg.name} ({total_size:,} B, sha256={actual_local[:12]}...)")

        self.exec_py(
            f"import pathlib; pathlib.Path({remote_dir!r} + '/.upload_parts').mkdir(parents=True, exist_ok=True)",
            timeout_s=60.0,
        )

        n_chunks = (total_size + UPLOAD_CHUNK_BYTES - 1) // UPLOAD_CHUNK_BYTES
        self.log(f"Uploading {local_pkg.name} in {n_chunks} chunks of {UPLOAD_CHUNK_BYTES // (1024*1024)} MiB...")
        tmp_dir = Path(tempfile.mkdtemp(prefix="_ml_up_", dir=LOGS_DIR))
        t0 = time.time()
        uploaded = 0
        try:
            with local_pkg.open("rb") as src:
                for idx in range(n_chunks):
                    chunk = src.read(UPLOAD_CHUNK_BYTES)
                    part_name = f"part_{idx:04d}"
                    remote_part = f"{remote_dir.rstrip('/')}/.upload_parts/{part_name}"
                    part_local = tmp_dir / part_name
                    part_local.write_bytes(chunk)
                    try:
                        last_err: Exception | None = None
                        for attempt in range(1, 5):
                            try:
                                self.run_colab(
                                    ["upload", "-s", SESSION, self.win_to_wsl(part_local), remote_part],
                                    timeout_s=300.0,
                                    check=True,
                                )
                                last_err = None
                                break
                            except Exception as exc:
                                last_err = exc
                                self.log(f"Upload chunk {idx+1}/{n_chunks} attempt {attempt} failed: {exc}")
                                time.sleep(4 * attempt)
                        if last_err is not None:
                            raise last_err
                        uploaded += len(chunk)
                        rate = (uploaded / 1024.0) / max(0.1, time.time() - t0)
                        self.log(f"Uploaded chunk {idx+1}/{n_chunks} ({uploaded/(1024*1024):.1f} MiB, avg {rate:.1f} KB/s)")
                    finally:
                        part_local.unlink(missing_ok=True)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        reasm_code = f"""
import hashlib, json, pathlib, shutil
pdir = pathlib.Path({remote_dir!r}) / '.upload_parts'
dst = pathlib.Path({remote_pkg!r})
h = hashlib.sha256()
with dst.open('wb') as out:
    for idx in range({n_chunks}):
        p = pdir / f'part_{{idx:04d}}'
        with p.open('rb') as inp:
            while True:
                b = inp.read(1048576)
                if not b:
                    break
                h.update(b)
                out.write(b)
actual = h.hexdigest()
if actual.lower() != {expected_sha.lower()!r}:
    dst.unlink(missing_ok=True)
    raise RuntimeError(f'Remote SHA mismatch: {{actual}} != {expected_sha}')
shutil.rmtree(pdir, ignore_errors=True)
print('__JSON__' + json.dumps({{'sha': actual, 'size': dst.stat().st_size}}))
"""
        res = self.parse_json_marker(self.exec_py(reasm_code, timeout_s=120.0))
        self.log(f"Upload verified on VM: {res}")
        return remote_pkg

    def run_detached_build(
        self,
        remote_dir: str,
        remote_pkg: str,
        targets: list[str],
        outputs: list[tuple[str, str, int]],
        procs: int = 8,
    ) -> dict[str, Any]:
        remote_log = f"/content/{self.job_name}.log"
        remote_status = f"/content/{self.job_name}_status.json"
        remote_script = f"/content/{self.job_name}_run.sh"
        remote_wrapper = f"/content/{self.job_name}_wrapper.sh"
        remote_pid = f"/content/{self.job_name}.pid"

        build_lines = []
        for t in targets:
            build_lines.append(f'echo "=== [$(date -u +%FT%TZ)] Starting {t} render ==="')
            build_lines.append(f"t0=$(date +%s)")
            build_lines.append(f"KEEP_MIX=1 PROCS={procs} bash ep2/build.sh {shlex.quote(t)}")
            build_lines.append(f"rc=$?")
            build_lines.append(f"t1=$(date +%s)")
            build_lines.append(f'echo "=== [$(date -u +%FT%TZ)] {t} finished rc=$rc elapsed=$((t1 - t0))s ==="')
        build_block = "\n".join(build_lines)

        outputs_py = [(k, fn) for k, fn, _ in outputs]
        remote_bash = f"""#!/usr/bin/env bash
set -euo pipefail
mkdir -p {shlex.quote(remote_dir)}
cd {shlex.quote(remote_dir)}
echo "=== [$(date -u +%FT%TZ)] Extracting {os.path.basename(remote_pkg)} ==="
tar -xzf {shlex.quote(remote_pkg)}
if [ ! -d node_modules/@napi-rs/canvas ]; then
  echo "=== [$(date -u +%FT%TZ)] Installing npm deps ==="
  npm i
fi
{build_block}

python3 - << 'PYEOF'
import hashlib, json, pathlib, subprocess, time
out_dir = pathlib.Path({remote_dir!r}) / 'ep2' / 'output'
files = {{}}
for key, fname in {outputs_py!r}:
    p = out_dir / fname
    if not p.is_file():
        raise FileNotFoundError(f'Missing output MP4: {{p}}')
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
pathlib.Path({remote_status!r}).write_text(json.dumps(status, indent=2))
print('=== ALL DONE ===')
PYEOF
"""
        wrapper_bash = f"""#!/usr/bin/env bash
set +e
bash {remote_script} > {remote_log} 2>&1
rc=$?
if [ $rc -ne 0 ] && [ ! -f {remote_status} ]; then
  python3 -c "import json, pathlib, time; pathlib.Path({remote_status!r}).write_text(json.dumps({{'state':'failed','rc':$rc,'finished_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}}))"
fi
"""
        launch_py = f"""
import json, pathlib, subprocess, time
s = pathlib.Path({remote_script!r})
s.write_text({remote_bash!r}, encoding='utf-8')
s.chmod(0o755)
w = pathlib.Path({remote_wrapper!r})
w.write_text({wrapper_bash!r}, encoding='utf-8')
w.chmod(0o755)
pathlib.Path({remote_status!r}).unlink(missing_ok=True)
p = subprocess.Popen(
    ['nohup', 'bash', str(w)],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
pathlib.Path({remote_pid!r}).write_text(str(p.pid))
time.sleep(2)
alive = pathlib.Path(f'/proc/{{p.pid}}').exists()
print('__JSON__' + json.dumps({{'pid': p.pid, 'alive': alive}}))
"""
        launch_info = self.parse_json_marker(self.exec_py(launch_py, timeout_s=90.0))
        self.log(f"Detached render launched: {launch_info}")

        # Poll every 15s (short job)
        t0 = time.time()
        last_sz = -1
        while True:
            poll_py = f"""
import json, pathlib, subprocess
st = pathlib.Path({remote_status!r})
lg = pathlib.Path({remote_log!r})
pid_f = pathlib.Path({remote_pid!r})
pid = int(pid_f.read_text().strip()) if pid_f.is_file() else -1
alive = pid > 0 and pathlib.Path(f'/proc/{{pid}}').exists()
tail = ''
lsize = 0
if lg.is_file():
    data = lg.read_bytes()
    lsize = len(data)
    tail = data[-2500:].decode('utf-8', errors='replace')
status = json.loads(st.read_text()) if st.is_file() else None
procs = subprocess.check_output(['bash', '-lc', 'ps -eo pid,pcpu,pmem,etime,comm | grep -E "npm|node|ffmpeg|build.sh" | grep -v grep || true'], text=True).strip()
print('__JSON__' + json.dumps({{'alive': alive, 'log_size': lsize, 'tail': tail, 'status': status, 'procs': procs}}))
"""
            info = self.parse_json_marker(self.exec_py(poll_py, timeout_s=90.0, retries=3))
            elapsed = int(time.time() - t0)
            if info["log_size"] != last_sz:
                last_sz = info["log_size"]
                lines = [ln for ln in info["tail"].splitlines() if ln.strip()][-4:]
                self.log(f"[{elapsed}s] alive={info['alive']} log={last_sz}B | " + " || ".join(lines))
            else:
                ps = info["procs"].replace("\n", " ; ")[:180]
                self.log(f"[{elapsed}s] alive={info['alive']} log={last_sz}B procs=[{ps}]")

            if info["status"] is not None:
                st = info["status"]
                if st.get("state") != "done" or st.get("rc") != 0:
                    self.log(f"Render FAILED. Full tail:\n{info['tail']}")
                    raise RuntimeError(f"Remote render failed: {st}")
                self.log(f"Render DONE cleanly in {elapsed}s!")
                # Save remote render log
                try:
                    self.run_colab(
                        ["download", "-s", SESSION, remote_log, self.win_to_wsl(self.meta_dir / "remote_render.log")],
                        timeout_s=120.0,
                        check=False,
                    )
                except Exception:
                    pass
                return st

            if not info["alive"]:
                self.log(f"Detached render exited without status! Tail:\n{info['tail']}")
                raise RuntimeError("Detached render exited without status file.")
            if elapsed > 3600:
                raise TimeoutError("Render timed out after 3600s")
            time.sleep(15)

    def download_mp4(self, remote_path: str, local_dest: Path, expected_size: int, expected_sha: str) -> str:
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = local_dest.with_suffix(".mp4.tmp")
        part_local_dir = Path(tempfile.mkdtemp(prefix="_ml_dl_", dir=LOGS_DIR))
        n_chunks = (expected_size + DOWNLOAD_CHUNK_BYTES - 1) // DOWNLOAD_CHUNK_BYTES
        self.log(f"Downloading {local_dest.name} ({expected_size:,} B) in {n_chunks} chunks...")

        split_py = f"""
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
        sinfo = self.parse_json_marker(self.exec_py(split_py, timeout_s=120.0))
        assert sinfo["chunks"] == n_chunks and sinfo["size"] == expected_size

        h = hashlib.sha256()
        t0 = time.time()
        dl = 0
        try:
            with tmp_out.open("wb") as out_f:
                for idx in range(n_chunks):
                    r_part = f"/content/.dl_parts/dl_{idx:04d}"
                    l_part = part_local_dir / f"dl_{idx:04d}"
                    last_err: Exception | None = None
                    for attempt in range(1, 5):
                        try:
                            self.run_colab(
                                ["download", "-s", SESSION, r_part, self.win_to_wsl(l_part)],
                                timeout_s=300.0,
                                check=True,
                            )
                            last_err = None
                            break
                        except Exception as exc:
                            last_err = exc
                            self.log(f"Download chunk {idx+1}/{n_chunks} attempt {attempt} failed: {exc}")
                            time.sleep(4 * attempt)
                    if last_err is not None:
                        raise last_err
                    data = l_part.read_bytes()
                    out_f.write(data)
                    h.update(data)
                    dl += len(data)
                    l_part.unlink(missing_ok=True)
                    mbps = (dl / (1024 * 1024)) / max(0.1, time.time() - t0)
                    self.log(f"  {local_dest.name}: {idx+1}/{n_chunks} ({dl/(1024*1024):.1f} MiB, {mbps:.2f} MiB/s)")

            actual_sha = h.hexdigest()
            if actual_sha.lower() != expected_sha.lower():
                tmp_out.unlink(missing_ok=True)
                raise RuntimeError(f"Download SHA mismatch: {actual_sha} != {expected_sha}")
            os.replace(tmp_out, local_dest)
            self.log(f"Verified & saved {local_dest} (sha256={actual_sha})")
            return actual_sha
        finally:
            shutil.rmtree(part_local_dir, ignore_errors=True)
            try:
                self.exec_py("import shutil; shutil.rmtree('/content/.dl_parts', ignore_errors=True)", timeout_s=60.0, retries=1)
            except Exception:
                pass

    def stop_session(self) -> dict[str, str]:
        if not self.account:
            return {}
        self.log(f"Stopping '{SESSION}' on '{self.account}'...")
        stop_res = self.run_colab(["stop", "-s", SESSION], timeout_s=120.0, check=False)
        self.log(f"stop rc={stop_res.returncode}: {stop_res.stdout.strip()} {stop_res.stderr.strip()}")
        sess_res = self.run_colab(["sessions"], timeout_s=60.0, check=False)
        usage_res = self.run_colab(["usage"], timeout_s=60.0, check=False)
        self.log(f"Post-stop sessions ({self.account}): {sess_res.stdout.strip()}")
        self.log(f"Post-stop usage ({self.account}):\n{usage_res.stdout.strip()}")
        return {
            "account": self.account,
            "sessions": sess_res.stdout.strip(),
            "usage": usage_res.stdout.strip(),
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-name", required=True)
    ap.add_argument("--package", required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--remote-dir", required=True)
    ap.add_argument("--local-out-dir", required=True)
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--outputs", nargs="+", required=True, help="key:filename:expected_frames")
    ap.add_argument("--accounts", nargs="+", default=["xscripts5", "anwar"])
    ap.add_argument("--procs", type=int, default=8)
    args = ap.parse_args()

    parsed_outputs: list[tuple[str, str, int]] = []
    for item in args.outputs:
        k, fn, nf = item.split(":", 2)
        parsed_outputs.append((k, fn, int(nf)))

    runner = Runner(args.job_name, args.accounts)
    stop_info: dict[str, str] = {}
    try:
        vm_info = runner.boot_high_ram_cpu()
        remote_pkg = runner.upload_package(Path(args.package), args.sha256, args.remote_dir)
        status = runner.run_detached_build(args.remote_dir, remote_pkg, args.targets, parsed_outputs, procs=args.procs)

        local_out_dir = Path(args.local_out_dir)
        results: dict[str, Any] = {}
        for key, fname, expected_frames in parsed_outputs:
            rmeta = status["files"][key]
            dest = local_out_dir / fname
            local_sha = runner.download_mp4(rmeta["remote_path"], dest, int(rmeta["size"]), rmeta["sha256"])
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
                    as_ = next((s for s in pj.get("streams", []) if s.get("codec_type") == "audio"), {})
                    local_probe = {
                        "width": vs.get("width"),
                        "height": vs.get("height"),
                        "r_frame_rate": vs.get("r_frame_rate"),
                        "pix_fmt": vs.get("pix_fmt"),
                        "nb_read_frames": vs.get("nb_read_frames"),
                        "duration": pj.get("format", {}).get("duration"),
                        "audio_codec": as_.get("codec_name"),
                        "audio_sample_rate": as_.get("sample_rate"),
                    }
            results[key] = {
                "local_path": str(dest),
                "size": dest.stat().st_size,
                "remote_sha256": rmeta["sha256"],
                "local_sha256": local_sha,
                "sha256_match": local_sha.lower() == rmeta["sha256"].lower(),
                "expected_frames": expected_frames,
                "remote_probe": rmeta,
                "local_probe": local_probe,
            }
    finally:
        stop_info = runner.stop_session()

    summary = {
        "job_name": args.job_name,
        "vm_info": vm_info,
        "finished_utc": status.get("finished_utc"),
        "results": results,
        "post_stop": stop_info,
    }
    (runner.meta_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    runner.log(f"ALL COMPLETE. Summary saved to {runner.meta_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
