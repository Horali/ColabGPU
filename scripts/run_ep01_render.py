"""Headless Colab High-RAM CPU runner for Terribly Unprepared Episode 1 (8 vCPU, no GPU).

Phases:
  --phase setup-test : Boot High-RAM CPU (xscripts5 -> anwar), verify >=8 vCPU & >=25 GiB free disk,
                       upload & SHA-verify pack, extract to /content/ep01, npm i, run 2s TEST build,
                       and HOLD before Step 5 full build.
  --phase full-build : Optionally upload a newer pack (preserving node_modules/), run 2s test,
                       run Step 5 full build detached with live progress & 1.5 CU hard guard,
                       download & SHA-verify output MP4, and ALWAYS stop runtime in finally.
  --phase stop       : Stop moneylab_cpu session on selected account(s) and print usage proof.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = REPO_ROOT / "logs"
OUT_META = REPO_ROOT / "outputs" / "terribly_unprepared_ep01"
STATE_PATH = OUT_META / "ep01_state.json"

WSL_DISTRO = "Ubuntu"
SESSION = "moneylab_cpu"
REMOTE_DIR = "/content/ep01"
REMOTE_PACK = "/content/ep01_render_pack.tar.gz"
DEFAULT_OUTPUT_REL = "output/ep01_middle_ages_phone_1080p24.mp4"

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

UPLOAD_CHUNK_BYTES = 2 * 1024 * 1024    # 2 MiB chunks
DOWNLOAD_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB chunks
PARALLEL_XFER = 4


class Ep01Runner:
    def __init__(self, account: str | None = None) -> None:
        self.account = account
        self.log_path = LOGS_DIR / "terribly_unprepared_ep01.log"
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        OUT_META.mkdir(parents=True, exist_ok=True)

    def log(self, msg: str) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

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
            for b in iter(lambda: f.read(1024 * 1024), b""):
                h.update(b)
        return h.hexdigest()

    @staticmethod
    def parse_cu_balance(usage_text: str) -> float | None:
        m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", usage_text)
        return float(m.group(1)) if m else None

    def run_wsl_bash(self, bash_cmd: str, *, timeout_s: float = 300.0, check: bool = True) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            ["wsl", "-d", WSL_DISTRO, "--", "bash", "-c", bash_cmd],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        if check and proc.returncode != 0:
            raise RuntimeError(f"WSL command failed rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        return proc

    def run_colab(
        self,
        args: list[str],
        *,
        account: str | None = None,
        timeout_s: float = 240.0,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        acct = account or self.account
        if not acct:
            raise RuntimeError("No active account")
        info = ACCOUNTS[acct]
        quoted = " ".join(shlex.quote(a) for a in args)
        bash_cmd = f"source {shlex.quote(info['env'])} && colab --config {shlex.quote(info['cfg'])} {quoted}"
        return self.run_wsl_bash(bash_cmd, timeout_s=timeout_s, check=check)

    def exec_py(self, code: str, *, timeout_s: float = 120.0, retries: int = 2) -> str:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            suffix=".py",
            prefix="_ep01_",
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
                        timeout_s=timeout_s + 60.0,
                        check=True,
                    )
                    return proc.stdout
                except Exception as exc:
                    last_err = exc
                    if attempt < retries:
                        self.log(f"exec_py attempt {attempt} failed: {exc}; retrying in 5s...")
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

    def get_usage(self, account: str | None = None) -> tuple[str, float | None]:
        out = self.run_colab(["usage"], account=account, timeout_s=60.0, check=False).stdout.strip()
        return out, self.parse_cu_balance(out)

    def boot_high_ram_cpu(self, account_order: list[str]) -> dict[str, Any]:
        last_err: Exception | None = None
        cu_start: float | None = None
        for acct in account_order:
            _, pre_bal = self.get_usage(account=acct)
            self.log(f"Trying High-RAM CPU '{SESSION}' on '{acct}' (pre-balance={pre_bal} CU)...")
            try:
                res = self.run_colab(["new", "-s", SESSION, "--high-mem"], account=acct, timeout_s=180.0, check=True)
                self.account = acct
                cu_start = pre_bal
                self.log(f"Allocated '{SESSION}' on '{acct}': {res.stdout.strip()}")
                break
            except Exception as exc:
                last_err = exc
                self.log(f"High-RAM CPU failed on '{acct}': {exc}")
                self.run_colab(["stop", "-s", SESSION], account=acct, timeout_s=60.0, check=False)

        if not self.account:
            raise RuntimeError(f"Could not allocate High-RAM CPU on any account: {last_err}")

        sess_out = self.run_colab(["sessions"], timeout_s=60.0, check=False).stdout.strip()
        usage_out, bal_now = self.get_usage()
        probe_code = """
import json, shutil, socket, subprocess
def cmd(c):
    return subprocess.check_output(['bash', '-lc', c], text=True).strip()
du = shutil.disk_usage('/content')
info = {
    'hostname': socket.gethostname(),
    'nproc': int(cmd('nproc')),
    'cpu_max': cmd('cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo none'),
    'mem_avail_gib': round(int(cmd("awk '/MemAvailable:/ {print $2}' /proc/meminfo")) / 1048576.0, 2),
    'disk_free_gib': round(du.free / (1024**3), 2),
    'node': cmd('node -v 2>/dev/null || echo missing'),
    'npm': cmd('npm -v 2>/dev/null || echo missing'),
    'ffmpeg': cmd('ffmpeg -version 2>/dev/null | head -n 1 || echo missing'),
    'gpu_present': bool(cmd('command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null || true')),
}
print('__JSON__' + json.dumps(info))
"""
        vm = self.parse_json_marker(self.exec_py(probe_code, timeout_s=90.0))
        self.log(f"VM probe OK: {json.dumps(vm)}")
        if vm["gpu_present"]:
            self.stop_session()
            raise RuntimeError("Unexpected GPU present; High-RAM CPU only required")
        if vm["nproc"] < 8:
            self.stop_session()
            raise RuntimeError(f"Expected >= 8 vCPUs, got {vm['nproc']}")
        if vm["disk_free_gib"] < 25.0:
            self.stop_session()
            raise RuntimeError(f"Expected >= 25 GiB free disk in /content, got {vm['disk_free_gib']} GiB")
        return {
            "account": self.account,
            "session": SESSION,
            "sessions_table": sess_out,
            "usage_at_launch": usage_out,
            "cu_start": cu_start if cu_start is not None else bal_now,
            "vm": vm,
        }

    def upload_pack_fast(self, local_pack: Path, expected_sha: str, remote_pack: str = REMOTE_PACK) -> dict[str, Any]:
        """Upload large pack in 2 MiB chunks inside a single WSL bash loop to avoid per-chunk WSL overhead."""
        if not local_pack.is_file():
            raise FileNotFoundError(f"Missing pack: {local_pack}")
        actual = self.sha256_file(local_pack)
        if actual.lower() != expected_sha.lower():
            raise RuntimeError(f"Local SHA mismatch: {actual} != {expected_sha}")
        total_size = local_pack.stat().st_size
        n_chunks = (total_size + UPLOAD_CHUNK_BYTES - 1) // UPLOAD_CHUNK_BYTES
        self.log(f"Uploading {local_pack.name} ({total_size:,} B, sha={actual[:12]}...) in {n_chunks} x {UPLOAD_CHUNK_BYTES // (1024*1024)} MiB chunks...")

        self.exec_py(
            "import pathlib, shutil; p = pathlib.Path('/content/.up_ep01'); shutil.rmtree(p, ignore_errors=True); p.mkdir(parents=True)",
            timeout_s=60.0,
        )

        # Run split + colab upload loop inside ONE WSL process for maximum speed & stability.
        assert self.account is not None
        info = ACCOUNTS[self.account]
        wsl_src = self.win_to_wsl(local_pack)
        upload_script = f"""#!/usr/bin/env bash
set -euo pipefail
source {shlex.quote(info['env'])}
export CFG={shlex.quote(info['cfg'])}
TMPD=$(mktemp -d /tmp/ep01_up_XXXXXX)
trap 'rm -rf "$TMPD"' EXIT
split -b {UPLOAD_CHUNK_BYTES} -d -a 4 {shlex.quote(wsl_src)} "$TMPD/part_"
export TOTAL=$(ls -1 "$TMPD"/part_* | wc -l)
export T0=$(date +%s)
upload_one() {{
  local f="$1"
  local bn
  bn=$(basename "$f")
  for attempt in 1 2 3 4 5; do
    if colab --config "$CFG" upload -s {SESSION} "$f" "/content/.up_ep01/$bn" >/dev/null 2>&1; then
      echo "[wsl-up] done $bn ($(( $(date +%s) - T0 ))s)"
      return 0
    fi
    echo "[wsl-up] retry $attempt for $bn" >&2
    sleep $((attempt * 3))
  done
  echo "[wsl-up] FAILED on $bn" >&2
  return 1
}}
export -f upload_one
ls -1 "$TMPD"/part_* | xargs -P {PARALLEL_XFER} -I {{}} bash -c 'upload_one "$1"' _ {{}}
echo "[wsl-up] all $TOTAL chunks uploaded in $(( $(date +%s) - T0 ))s"
"""
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            suffix=".sh",
            prefix="_ep01_up_",
            dir=LOGS_DIR,
            delete=False,
        ) as tf:
            tf.write(upload_script)
            sh_tmp = Path(tf.name)
        try:
            proc = self.run_wsl_bash(f"bash {shlex.quote(self.win_to_wsl(sh_tmp))}", timeout_s=1800.0, check=True)
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            self.log(lines[-1] if lines else "[wsl-up] upload finished")
        finally:
            sh_tmp.unlink(missing_ok=True)

        reasm_py = f"""
import hashlib, json, pathlib, shutil
pdir = pathlib.Path('/content/.up_ep01')
parts = sorted(pdir.glob('part_*'))
dst = pathlib.Path({remote_pack!r})
h = hashlib.sha256()
with dst.open('wb') as out:
    for p in parts:
        b = p.read_bytes()
        h.update(b)
        out.write(b)
actual = h.hexdigest()
if actual.lower() != {expected_sha.lower()!r}:
    dst.unlink(missing_ok=True)
    raise RuntimeError(f'Remote SHA mismatch: {{actual}} != {expected_sha}')
shutil.rmtree(pdir, ignore_errors=True)
print('__JSON__' + json.dumps({{'remote_pack': str(dst), 'size': dst.stat().st_size, 'sha256': actual, 'parts': len(parts)}}))
"""
        res = self.parse_json_marker(self.exec_py(reasm_py, timeout_s=120.0))
        self.log(f"Pack reassembled & SHA-256 verified on VM: {res}")
        return res

    def extract_install_and_smoke_test(self, remote_pack: str = REMOTE_PACK, preserve_node_modules: bool = False) -> dict[str, Any]:
        setup_sh = f"""#!/usr/bin/env bash
set -euo pipefail
mkdir -p {REMOTE_DIR}
if [ "{1 if preserve_node_modules else 0}" -eq 1 ] && [ -d "{REMOTE_DIR}/node_modules" ]; then
  mv "{REMOTE_DIR}/node_modules" /content/.ep01_node_modules_cache
  rm -rf "{REMOTE_DIR}"
  mkdir -p "{REMOTE_DIR}"
  tar -xzf {shlex.quote(remote_pack)} -C {REMOTE_DIR}
  mv /content/.ep01_node_modules_cache "{REMOTE_DIR}/node_modules"
else
  rm -rf "{REMOTE_DIR}"
  mkdir -p "{REMOTE_DIR}"
  tar -xzf {shlex.quote(remote_pack)} -C {REMOTE_DIR}
fi
cd {REMOTE_DIR}
if [ ! -d node_modules/@napi-rs/canvas ]; then
  echo "=== Installing npm deps ==="
  npm i
fi
echo "=== Running 2s smoke test (TEST=13885,13933) ==="
t0=$(date +%s)
TEST=13885,13933 KEEP_MIX=1 PROCS=$(nproc) OUT=work/test.mp4 bash build.sh
t1=$(date +%s)
echo "=== Smoke test finished in $((t1 - t0))s ==="
"""
        run_py = f"""
import json, pathlib, shutil, subprocess, time
s = pathlib.Path('/content/ep01_setup_test.sh')
s.write_text({setup_sh!r}, encoding='utf-8')
s.chmod(0o755)
t0 = time.time()
p = subprocess.run(['bash', str(s)], capture_output=True, text=True)
dt = round(time.time() - t0, 2)
out_mp4 = pathlib.Path({REMOTE_DIR!r}) / 'work' / 'test.mp4'
probe = None
if p.returncode == 0 and out_mp4.is_file():
    probe = subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_packets',
        '-show_entries', 'stream=codec_name,width,height,r_frame_rate,nb_read_packets,duration',
        '-of', 'csv=p=0', str(out_mp4)
    ], text=True).strip()
du = shutil.disk_usage('/content')
res = {{
    'rc': p.returncode,
    'elapsed_s': dt,
    'test_mp4_exists': out_mp4.is_file(),
    'test_mp4_size': out_mp4.stat().st_size if out_mp4.is_file() else 0,
    'ffprobe': probe,
    'disk_free_gib': round(du.free / (1024**3), 2),
    'stdout_tail': p.stdout[-2500:],
    'stderr_tail': p.stderr[-1500:],
}}
print('__JSON__' + json.dumps(res))
"""
        res = self.parse_json_marker(self.exec_py(run_py, timeout_s=600.0))
        self.log(f"Setup + 2s test result: rc={res['rc']}, elapsed={res['elapsed_s']}s, free={res['disk_free_gib']} GiB, probe={res['ffprobe']}")
        if res["rc"] != 0 or not res["test_mp4_exists"]:
            raise RuntimeError(f"Setup/2s test failed:\nSTDOUT:\n{res['stdout_tail']}\nSTDERR:\n{res['stderr_tail']}")
        return res

    def run_full_build(self, cu_start: float | None, max_cu: float = 1.5) -> dict[str, Any]:
        remote_log = f"{REMOTE_DIR}/work/build.log"
        remote_status = "/content/ep01_full_status.json"
        remote_pid = "/content/ep01_full.pid"
        remote_out = f"{REMOTE_DIR}/{DEFAULT_OUTPUT_REL}"

        wrapper_sh = f"""#!/usr/bin/env bash
set +e
unset TEST OUT
cd {REMOTE_DIR}
mkdir -p work output
rm -f {remote_status} work/test.mp4
t0=$(date +%s)
KEEP_MIX=1 PROCS=$(nproc) bash build.sh > work/build.log 2>&1
rc=$?
t1=$(date +%s)
elapsed=$((t1 - t0))
python3 - "$rc" "$elapsed" << 'PYEOF'
import hashlib, json, pathlib, subprocess, sys, time
rc = int(sys.argv[1])
elapsed = int(sys.argv[2])
out = pathlib.Path({remote_out!r})
st = {{
    'state': 'done' if (rc == 0 and out.is_file()) else 'failed',
    'rc': rc,
    'elapsed_s': elapsed,
    'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
}}
if rc == 0 and out.is_file():
    h = hashlib.sha256()
    with out.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    st['remote_path'] = str(out)
    st['size'] = out.stat().st_size
    st['sha256'] = h.hexdigest()
    st['ffprobe_csv'] = subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_packets',
        '-show_entries', 'stream=codec_name,width,height,r_frame_rate,nb_read_packets,duration,channels,sample_rate',
        '-of', 'csv=p=0', str(out)
    ], text=True).strip()
pathlib.Path({remote_status!r}).write_text(json.dumps(st, indent=2), encoding='utf-8')
PYEOF
"""
        launch_py = f"""
import json, pathlib, subprocess, time
w = pathlib.Path('/content/ep01_full_wrapper.sh')
w.write_text({wrapper_sh!r}, encoding='utf-8')
w.chmod(0o755)
p = subprocess.Popen(
    ['nohup', 'bash', str(w)],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
pathlib.Path({remote_pid!r}).write_text(str(p.pid), encoding='utf-8')
time.sleep(2)
alive = pathlib.Path(f'/proc/{{p.pid}}').exists()
print('__JSON__' + json.dumps({{'pid': p.pid, 'alive': alive, 'launched_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}}))
"""
        linfo = self.parse_json_marker(self.exec_py(launch_py, timeout_s=90.0))
        self.log(f"Step 5 full build launched: {linfo}")

        t0 = time.time()
        last_sz = -1
        last_cu_check = 0.0
        while True:
            poll_py = f"""
import json, pathlib, shutil
st_f = pathlib.Path({remote_status!r})
lg_f = pathlib.Path({remote_log!r})
pid_f = pathlib.Path({remote_pid!r})
pid = int(pid_f.read_text().strip()) if pid_f.is_file() else -1
alive = pid > 0 and pathlib.Path(f'/proc/{{pid}}').exists()
lsize = lg_f.stat().st_size if lg_f.is_file() else 0
tail_lines = lg_f.read_text(encoding='utf-8', errors='replace').splitlines()[-30:] if lg_f.is_file() else []
st = json.loads(st_f.read_text()) if st_f.is_file() else None
du = shutil.disk_usage('/content')
print('__JSON__' + json.dumps({{'alive': alive, 'log_size': lsize, 'tail_lines': tail_lines, 'status': st, 'disk_free_gib': round(du.free/(1024**3), 2)}}))
"""
            info = self.parse_json_marker(self.exec_py(poll_py, timeout_s=90.0, retries=3))
            elapsed = int(time.time() - t0)
            if info["log_size"] != last_sz:
                last_sz = info["log_size"]
                preview = " || ".join(ln for ln in info["tail_lines"][-4:] if ln.strip())
                self.log(f"[{elapsed}s] alive={info['alive']} free={info['disk_free_gib']}GiB log={last_sz}B | {preview}")
            else:
                self.log(f"[{elapsed}s] alive={info['alive']} free={info['disk_free_gib']}GiB log={last_sz}B (rendering...)")

            if info["status"] is not None:
                st = info["status"]
                (OUT_META / "build_log_tail30.txt").write_text("\n".join(info["tail_lines"]), encoding="utf-8")
                if st.get("state") != "done" or st.get("rc") != 0:
                    raise RuntimeError("Step 5 full build FAILED.\nLast 30 lines of work/build.log:\n" + "\n".join(info["tail_lines"]))
                self.log(f"Step 5 full build DONE in {st['elapsed_s']}s! size={st['size']:,} B sha={st['sha256']}")
                return st

            if not info["alive"]:
                (OUT_META / "build_log_tail30.txt").write_text("\n".join(info["tail_lines"]), encoding="utf-8")
                raise RuntimeError("Full build process exited without status.\nLast 30 lines of work/build.log:\n" + "\n".join(info["tail_lines"]))

            # Budget check every 5 minutes against 1.5 CU cap.
            if time.time() - last_cu_check >= 300.0:
                last_cu_check = time.time()
                _, cur_bal = self.get_usage()
                if cu_start is not None and cur_bal is not None:
                    spent = round(cu_start - cur_bal, 3)
                    self.log(f"CU budget check: start={cu_start}, now={cur_bal}, spent={spent} / {max_cu} CU")
                    if spent >= max_cu:
                        (OUT_META / "build_log_tail30.txt").write_text("\n".join(info["tail_lines"]), encoding="utf-8")
                        raise RuntimeError(f"CU budget cap exceeded: spent {spent} CU >= {max_cu} CU limit. Stopping runtime.")

            time.sleep(30)

    def download_mp4_fast(self, remote_path: str, local_dest: Path, expected_size: int, expected_sha: str) -> str:
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = local_dest.with_suffix(".mp4.tmp")
        self.log(f"Splitting & downloading {local_dest.name} ({expected_size:,} B) in {DOWNLOAD_CHUNK_BYTES // (1024*1024)} MiB chunks...")

        split_py = f"""
import json, pathlib, shutil
src = pathlib.Path({remote_path!r})
pdir = pathlib.Path('/content/.dl_ep01')
shutil.rmtree(pdir, ignore_errors=True)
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
        n_chunks = int(sinfo["chunks"])
        assert int(sinfo["size"]) == expected_size

        assert self.account is not None
        info = ACCOUNTS[self.account]
        wsl_dest_tmp = self.win_to_wsl(tmp_out)
        dl_script = f"""#!/usr/bin/env bash
set -euo pipefail
source {shlex.quote(info['env'])}
export CFG={shlex.quote(info['cfg'])}
export TMPD=$(mktemp -d /tmp/ep01_dl_XXXXXX)
trap 'rm -rf "$TMPD"' EXIT
export T0=$(date +%s)
dl_one() {{
  local idx="$1"
  local tag
  tag=$(printf "dl_%04d" "$idx")
  for attempt in 1 2 3 4 5; do
    if colab --config "$CFG" download -s {SESSION} "/content/.dl_ep01/$tag" "$TMPD/$tag" >/dev/null 2>&1; then
      echo "[wsl-dl] done $tag ($(( $(date +%s) - T0 ))s)"
      return 0
    fi
    echo "[wsl-dl] retry $attempt for $tag" >&2
    sleep $((attempt * 3))
  done
  echo "[wsl-dl] FAILED on $tag" >&2
  return 1
}}
export -f dl_one
seq 0 $(( {n_chunks} - 1 )) | xargs -P {PARALLEL_XFER} -I {{}} bash -c 'dl_one "$1"' _ {{}}
: > {shlex.quote(wsl_dest_tmp)}
for idx in $(seq 0 $(( {n_chunks} - 1 ))); do
  tag=$(printf "dl_%04d" "$idx")
  cat "$TMPD/$tag" >> {shlex.quote(wsl_dest_tmp)}
  rm -f "$TMPD/$tag"
done
echo "[wsl-dl] all {n_chunks} chunks downloaded & assembled in $(( $(date +%s) - T0 ))s"
"""
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            suffix=".sh",
            prefix="_ep01_dl_",
            dir=LOGS_DIR,
            delete=False,
        ) as tf:
            tf.write(dl_script)
            sh_tmp = Path(tf.name)
        try:
            proc = self.run_wsl_bash(f"bash {shlex.quote(self.win_to_wsl(sh_tmp))}", timeout_s=3600.0, check=True)
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            self.log(lines[-1] if lines else "[wsl-dl] download finished")
        finally:
            sh_tmp.unlink(missing_ok=True)
            try:
                self.exec_py("import shutil; shutil.rmtree('/content/.dl_ep01', ignore_errors=True)", timeout_s=60.0, retries=1)
            except Exception:
                pass

        actual_sha = self.sha256_file(tmp_out)
        if actual_sha.lower() != expected_sha.lower():
            tmp_out.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded MP4 SHA mismatch: {actual_sha} != {expected_sha}")
        os.replace(tmp_out, local_dest)
        self.log(f"Verified & saved {local_dest} (sha256={actual_sha})")
        return actual_sha

    def stop_session(self) -> dict[str, Any]:
        if not self.account:
            return {}
        self.log(f"Stopping '{SESSION}' on '{self.account}'...")
        stop_res = self.run_colab(["stop", "-s", SESSION], timeout_s=120.0, check=False)
        sess_res = self.run_colab(["sessions"], timeout_s=60.0, check=False)
        usage_out, bal_end = self.get_usage()
        self.log(f"stop rc={stop_res.returncode}: {stop_res.stdout.strip()} {stop_res.stderr.strip()}")
        self.log(f"Post-stop sessions ({self.account}): {sess_res.stdout.strip()}")
        self.log(f"Post-stop usage ({self.account}):\n{usage_out}")
        return {
            "account": self.account,
            "stop_rc": stop_res.returncode,
            "stop_stdout": stop_res.stdout.strip(),
            "sessions": sess_res.stdout.strip(),
            "usage": usage_out,
            "cu_end": bal_end,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["setup-test", "full-build", "download-only", "stop"], required=True)
    ap.add_argument("--pack", default=r"C:\Users\child\PROJECTS\TerriblyUnprepared\episodes\ep01-middle-ages-phone-10m\work\ep01_render_pack.tar.gz")
    ap.add_argument("--sha256", default="")
    ap.add_argument("--local-out", default=r"C:\Users\child\PROJECTS\TerriblyUnprepared\episodes\ep01-middle-ages-phone-10m\output\ep01_middle_ages_phone_1080p24.mp4")
    ap.add_argument("--accounts", nargs="+", default=["xscripts5", "anwar"])
    ap.add_argument("--max-cu", type=float, default=1.5)
    ap.add_argument("--reupload", action="store_true")
    ap.add_argument("--cu-start", type=float, default=None)
    args = ap.parse_args()

    if args.phase == "stop":
        for acct in args.accounts:
            r = Ep01Runner(account=acct)
            print(json.dumps(r.stop_session(), indent=2))
        return 0

    if args.phase == "download-only":
        acct = args.accounts[0]
        runner = Ep01Runner(account=acct)
        stop_info: dict[str, Any] = {}
        try:
            st_py = """
import json, pathlib
st_f = pathlib.Path('/content/ep01_full_status.json')
st = json.loads(st_f.read_text()) if st_f.is_file() else None
print('__JSON__' + json.dumps({'status': st}))
"""
            build_st = runner.parse_json_marker(runner.exec_py(st_py, timeout_s=90.0))["status"]
            if not build_st or build_st.get("state") != "done" or build_st.get("rc") != 0:
                raise RuntimeError(f"Remote build not done: {build_st}")
            local_dest = Path(args.local_out)
            local_sha = runner.download_mp4_fast(build_st["remote_path"], local_dest, int(build_st["size"]), build_st["sha256"])
            try:
                runner.run_colab(["download", "-s", SESSION, f"{REMOTE_DIR}/work/build.log", runner.win_to_wsl(OUT_META / "remote_build.log")], timeout_s=120.0, check=False)
            except Exception:
                pass
        finally:
            stop_info = runner.stop_session()

        cu_end = stop_info.get("cu_end")
        cu_used = round(args.cu_start - cu_end, 3) if (args.cu_start is not None and cu_end is not None) else None
        summary = {
            "account": runner.account,
            "local_path": str(local_dest),
            "size_bytes": local_dest.stat().st_size,
            "remote_sha256": build_st["sha256"],
            "local_sha256": local_sha,
            "sha256_match": local_sha.lower() == build_st["sha256"].lower(),
            "elapsed_s": build_st["elapsed_s"],
            "ffprobe_csv": build_st["ffprobe_csv"],
            "cu_start": args.cu_start,
            "cu_end": cu_end,
            "cu_used": cu_used,
            "post_stop": stop_info,
        }
        (OUT_META / "final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("__FULL_BUILD_DONE__")
        print(json.dumps(summary, indent=2))
        return 0

    if args.phase == "setup-test":
        if not args.sha256:
            raise ValueError("--sha256 required for setup-test")
        runner = Ep01Runner()
        try:
            boot = runner.boot_high_ram_cpu(args.accounts)
            up = runner.upload_pack_fast(Path(args.pack), args.sha256)
            test_res = runner.extract_install_and_smoke_test(REMOTE_PACK, preserve_node_modules=False)
        except Exception:
            runner.stop_session()
            raise
        usage_after, bal_after = runner.get_usage()
        state = {
            "phase": "setup-test-complete-holding-step5",
            "boot": boot,
            "upload": up,
            "smoke_test": test_res,
            "usage_after_setup": usage_after,
            "cu_after_setup": bal_after,
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print("__SETUP_TEST_DONE__")
        print(json.dumps(state, indent=2))
        return 0

    # phase == "full-build"
    state = json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.is_file() else {}
    acct = state.get("boot", {}).get("account")
    cu_start = state.get("boot", {}).get("cu_start")
    runner = Ep01Runner(account=acct)
    stop_info: dict[str, Any] = {}
    try:
        if not acct:
            boot = runner.boot_high_ram_cpu(args.accounts)
            cu_start = boot.get("cu_start")
            args.reupload = True
        if args.reupload:
            if not args.sha256:
                raise ValueError("--sha256 required when re-uploading pack")
            runner.upload_pack_fast(Path(args.pack), args.sha256)
            runner.extract_install_and_smoke_test(REMOTE_PACK, preserve_node_modules=bool(acct))
        build_st = runner.run_full_build(cu_start=cu_start, max_cu=args.max_cu)
        local_dest = Path(args.local_out)
        local_sha = runner.download_mp4_fast(build_st["remote_path"], local_dest, int(build_st["size"]), build_st["sha256"])
        # Save remote build.log locally too for records
        try:
            runner.run_colab(["download", "-s", SESSION, f"{REMOTE_DIR}/work/build.log", runner.win_to_wsl(OUT_META / "remote_build.log")], timeout_s=120.0, check=False)
        except Exception:
            pass
    finally:
        stop_info = runner.stop_session()

    cu_end = stop_info.get("cu_end")
    cu_used = round(cu_start - cu_end, 3) if (cu_start is not None and cu_end is not None) else None
    summary = {
        "account": runner.account,
        "local_path": str(local_dest),
        "size_bytes": local_dest.stat().st_size,
        "remote_sha256": build_st["sha256"],
        "local_sha256": local_sha,
        "sha256_match": local_sha.lower() == build_st["sha256"].lower(),
        "elapsed_s": build_st["elapsed_s"],
        "ffprobe_csv": build_st["ffprobe_csv"],
        "cu_start": cu_start,
        "cu_end": cu_end,
        "cu_used": cu_used,
        "post_stop": stop_info,
    }
    (OUT_META / "final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("__FULL_BUILD_DONE__")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
