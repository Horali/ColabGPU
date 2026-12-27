"""Reusable headless Colab L4 GPU job runner (xscripts5-first, anwar fallback, guaranteed auto-stop)."""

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
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = REPO_ROOT / "logs"

WSL_DISTRO = "Ubuntu"
ACCOUNTS: dict[str, dict[str, str]] = {
    "xscripts5": {
        "env": "/mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_env_xscripts5.sh",
        "cfg": "/home/horali/.colab_accounts/xscripts5/.config/colab-cli/l4_job.json",
    },
    "anwar": {
        "env": "/mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_env_anwar.sh",
        "cfg": "/home/horali/.colab_accounts/anwar/.config/colab-cli/l4_job.json",
    },
    "main": {
        "env": "/mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_env.sh",
        "cfg": "/home/horali/.config/colab-cli/l4_job.json",
    },
}
SESSION = "l4_job"


class L4Runner:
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
            for b in iter(lambda: f.read(1024 * 1024), b""):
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
        bash_cmd = f"export COLAB_CLI_REQUEST_TIMEOUT=140 && source {shlex.quote(info['env'])} && colab --config {shlex.quote(info['cfg'])} {quoted}"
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

    def boot_gpu(self, gpu_tiers: list[str], *, allow_t4: bool = False) -> dict[str, Any]:
        last_err: Exception | None = None
        chosen_tier: str | None = None
        for tier in gpu_tiers:
            for acct in self.account_order:
                self.log(f"Trying {tier} GPU session '{SESSION}' on account '{acct}'...")
                try:
                    res = self.run_colab(
                        ["new", "-s", SESSION, "--gpu", tier],
                        account=acct,
                        timeout_s=160.0,
                        check=True,
                    )
                    self.account = acct
                    chosen_tier = tier
                    self.log(f"Allocated {tier} '{SESSION}' on '{acct}': {res.stdout.strip()}")
                    break
                except Exception as exc:
                    last_err = exc
                    self.log(f"Account '{acct}' {tier} allocation failed: {exc}")
                    try:
                        self.run_colab(["stop", "-s", SESSION], account=acct, timeout_s=60.0, check=False)
                    except Exception:
                        pass
            if self.account:
                break
        if not self.account:
            raise RuntimeError(f"Could not allocate any GPU ({gpu_tiers}) on any account: {last_err}")

        probe_code = """
import json, subprocess, torch
def cmd(c):
    return subprocess.check_output(['bash', '-lc', c], text=True).strip()
gpu_smi = cmd('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader')
info = {
    'gpu_smi': gpu_smi,
    'cuda_available': bool(torch.cuda.is_available()),
    'bf16_supported': bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
    'torch_device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE',
    'nproc': cmd('nproc'),
    'df_content': cmd('df -h /content | tail -n 1'),
    'ffmpeg': cmd('ffmpeg -version 2>/dev/null | head -n 1 || echo missing'),
    'python': cmd('python3 --version'),
}
print('__JSON__' + json.dumps(info))
"""
        info = self.parse_json_marker(self.exec_py(probe_code, timeout_s=90.0))
        info["account"] = self.account
        info["requested_tier"] = chosen_tier
        self.log(f"GPU probe OK: {json.dumps(info)}")
        low = info["gpu_smi"].lower()
        ok_tokens = ("l4", "a100", "rtx pro 6000", "blackwell", "g4", "h100", "h200")
        if allow_t4:
            ok_tokens = ok_tokens + ("t4",)
        if not info["cuda_available"] or not any(tok in low for tok in ok_tokens):
            raise RuntimeError(f"Unapproved GPU assigned: {info['gpu_smi']}")
        return info

    def upload_zip(self, local_zip: Path, expected_sha: str, remote_dir: str) -> str:
        if not local_zip.is_file():
            raise FileNotFoundError(f"Missing ZIP: {local_zip}")
        actual = self.sha256_file(local_zip)
        if actual.lower() != expected_sha.lower():
            raise RuntimeError(f"Local ZIP SHA mismatch: {actual} != {expected_sha}")
        remote_zip = f"{remote_dir.rstrip('/')}/{local_zip.name}"
        self.exec_py(f"import pathlib; pathlib.Path({remote_dir!r}).mkdir(parents=True, exist_ok=True)", timeout_s=60.0)
        self.run_colab(["upload", "-s", SESSION, self.win_to_wsl(local_zip), remote_zip], timeout_s=300.0, check=True)
        ver = self.parse_json_marker(
            self.exec_py(
                f"import hashlib, json, pathlib; p=pathlib.Path({remote_zip!r}); print('__JSON__'+json.dumps({{'sha':hashlib.sha256(p.read_bytes()).hexdigest(),'size':p.stat().st_size}}))",
                timeout_s=60.0,
            )
        )
        if ver["sha"].lower() != expected_sha.lower():
            raise RuntimeError(f"Remote ZIP SHA mismatch: {ver['sha']} != {expected_sha}")
        self.log(f"Uploaded and verified {remote_zip} ({ver['size']} B, sha256={ver['sha'][:12]}...)")
        return remote_zip

    def run_detached(
        self,
        remote_dir: str,
        remote_zip: str,
        entry_cmd: str,
        remote_out_zip: str,
        *,
        fp16_patch_py: str = "",
    ) -> dict[str, Any]:
        remote_log = f"/content/{self.job_name}.log"
        remote_status = f"/content/{self.job_name}_status.json"
        remote_script = f"/content/{self.job_name}_run.sh"
        remote_wrapper = f"/content/{self.job_name}_wrapper.sh"
        remote_pid = f"/content/{self.job_name}.pid"

        patch_line = ""
        if fp16_patch_py:
            patch_line = f"sed -i 's/torch\\.bfloat16/torch.float16/g' {shlex.quote(fp16_patch_py)}"

        remote_bash = f"""#!/usr/bin/env bash
set -euo pipefail
mkdir -p {shlex.quote(remote_dir)}
cd {shlex.quote(remote_dir)}
unzip -o {shlex.quote(remote_zip)}
{patch_line}
python3 -c "import soundfile" 2>/dev/null || python3 -m pip install -q soundfile
{entry_cmd}
python3 - << 'PYEOF'
import hashlib, json, pathlib, time, zipfile
p = pathlib.Path({remote_out_zip!r})
if not p.is_file():
    raise FileNotFoundError(f'Missing expected output ZIP: {{p}}')
with zipfile.ZipFile(p, 'r') as zf:
    bad = zf.testzip()
    if bad is not None:
        raise RuntimeError(f'Corrupt zip entry: {{bad}}')
    entries = [{{'name': zi.filename, 'size': zi.file_size}} for zi in zf.infolist()]
h = hashlib.sha256()
with p.open('rb') as f:
    for b in iter(lambda: f.read(1048576), b''):
        h.update(b)
status = {{
    'state': 'done',
    'rc': 0,
    'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'remote_out_zip': str(p),
    'size': p.stat().st_size,
    'sha256': h.hexdigest(),
    'entries': entries,
}}
pathlib.Path({remote_status!r}).write_text(json.dumps(status, indent=2))
print('=== REMOTE VERIFY OK ===')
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
        linfo = self.parse_json_marker(self.exec_py(launch_py, timeout_s=90.0))
        self.log(f"Detached job started: {linfo}")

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
    tail = data[-3000:].decode('utf-8', errors='replace')
status = json.loads(st.read_text()) if st.is_file() else None
gpu = subprocess.check_output(['bash', '-lc', 'nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || true'], text=True).strip()
print('__JSON__' + json.dumps({{'alive': alive, 'log_size': lsize, 'tail': tail, 'status': status, 'gpu': gpu}}))
"""
            info = self.parse_json_marker(self.exec_py(poll_py, timeout_s=90.0, retries=3))
            elapsed = int(time.time() - t0)
            if info["log_size"] != last_sz:
                last_sz = info["log_size"]
                lines = [ln for ln in info["tail"].splitlines() if ln.strip()][-4:]
                self.log(f"[{elapsed}s] alive={info['alive']} gpu=[{info['gpu']}] log={last_sz}B | " + " || ".join(lines))
            else:
                self.log(f"[{elapsed}s] alive={info['alive']} gpu=[{info['gpu']}] log={last_sz}B")

            if info["status"] is not None:
                # Always grab remote log
                try:
                    self.run_colab(
                        ["download", "-s", SESSION, remote_log, self.win_to_wsl(self.meta_dir / "remote_run.log")],
                        timeout_s=120.0,
                        check=False,
                    )
                except Exception:
                    pass
                st = info["status"]
                if st.get("state") != "done" or st.get("rc") != 0:
                    self.log(f"Remote job FAILED. Tail:\n{info['tail']}")
                    raise RuntimeError(f"Remote job failed: {st}")
                self.log(f"Remote job DONE cleanly in {elapsed}s! Output size={st['size']:,} B, entries={len(st['entries'])}")
                return st

            if not info["alive"]:
                try:
                    self.run_colab(
                        ["download", "-s", SESSION, remote_log, self.win_to_wsl(self.meta_dir / "remote_run.log")],
                        timeout_s=120.0,
                        check=False,
                    )
                except Exception:
                    pass
                self.log(f"Detached job exited without status! Tail:\n{info['tail']}")
                raise RuntimeError("Detached job exited without status file.")
            if elapsed > 2400:
                raise TimeoutError("Timed out after 2400s")
            time.sleep(20)

    def download_and_verify_zip(self, remote_zip: str, local_dest: Path, expected_sha: str) -> dict[str, Any]:
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = local_dest.with_suffix(".zip.tmp")
        self.log(f"Downloading {remote_zip} -> {local_dest}...")
        last_err: Exception | None = None
        for attempt in range(1, 5):
            try:
                self.run_colab(["download", "-s", SESSION, remote_zip, self.win_to_wsl(tmp_dest)], timeout_s=600.0, check=True)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                self.log(f"Download attempt {attempt} failed: {exc}")
                time.sleep(5 * attempt)
        if last_err is not None:
            raise last_err
        local_sha = self.sha256_file(tmp_dest)
        if local_sha.lower() != expected_sha.lower():
            tmp_dest.unlink(missing_ok=True)
            raise RuntimeError(f"Download SHA mismatch: {local_sha} != {expected_sha}")
        with zipfile.ZipFile(tmp_dest, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                tmp_dest.unlink(missing_ok=True)
                raise RuntimeError(f"Local corrupt zip entry: {bad}")
            entries = [{"name": zi.filename, "size": zi.file_size} for zi in zf.infolist()]
        os.replace(tmp_dest, local_dest)
        self.log(f"Verified & saved {local_dest} ({local_dest.stat().st_size:,} B, sha256={local_sha}, {len(entries)} files)")
        return {
            "local_path": str(local_dest),
            "size": local_dest.stat().st_size,
            "sha256": local_sha,
            "sha256_match": True,
            "entries": entries,
        }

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
    ap.add_argument("--zip", required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--remote-dir", required=True)
    ap.add_argument("--entry-cmd", required=True)
    ap.add_argument("--remote-out-zip", required=True)
    ap.add_argument("--local-out-zip", required=True)
    ap.add_argument("--accounts", nargs="+", default=["xscripts5", "anwar", "main"])
    ap.add_argument("--gpu-tiers", nargs="+", default=["L4", "A100", "G4", "H100"])
    ap.add_argument("--allow-t4", action="store_true")
    ap.add_argument("--fp16-patch-file", default="")
    args = ap.parse_args()

    runner = L4Runner(args.job_name, args.accounts)
    vm_info: dict[str, Any] = {}
    status: dict[str, Any] = {}
    dl_info: dict[str, Any] = {}
    stop_info: dict[str, str] = {}
    try:
        vm_info = runner.boot_gpu(args.gpu_tiers, allow_t4=args.allow_t4)
        rzip = runner.upload_zip(Path(args.zip), args.sha256, args.remote_dir)
        patch_target = args.fp16_patch_file if (args.fp16_patch_file and "t4" in vm_info.get("gpu_smi", "").lower()) else ""
        status = runner.run_detached(args.remote_dir, rzip, args.entry_cmd, args.remote_out_zip, fp16_patch_py=patch_target)
        dl_info = runner.download_and_verify_zip(args.remote_out_zip, Path(args.local_out_zip), status["sha256"])
    finally:
        stop_info = runner.stop_session()

    summary = {
        "job_name": args.job_name,
        "vm_info": vm_info,
        "status": status,
        "download": dl_info,
        "post_stop": stop_info,
    }
    (runner.meta_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    runner.log(f"ALL COMPLETE. Summary saved to {runner.meta_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
