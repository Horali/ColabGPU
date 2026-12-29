"""Headless private Colab CPU runner for wx-censored-20261230 (CPU only, zero GPU, zero idle CU).

Phases:
  --phase launch : Allocate private Colab CPU (xscripts5 first, then anwar), upload & SHA-verify
                   the filtered Jun-Sep bundle, launch pytest + experiment detached, write
                   launch_receipt.json with authentic Colab session/endpoint metadata.
  --phase finish : Wait for remote job completion, download & SHA-verify all outputs, ALWAYS stop
                   the Colab session in finally, capture post-stop sessions + usage proof, and
                   write final_run_receipt.json.
  --phase stop   : Emergency/manual stop of any wx_cpu session on xscripts5 and anwar.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = REPO_ROOT / "logs"
OUT_DIR = REPO_ROOT / "outputs" / "wx_censored_20261230"
JOB_ID = "wx-censored-20261230"
SESSION = "wx_cpu"
REMOTE_DIR = "/content/wx_censored_20261230"

WSL_DISTRO = "Ubuntu"
ACCOUNTS: dict[str, dict[str, str]] = {
    "xscripts5": {
        "env": "/mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_env_xscripts5.sh",
        "cfg": "/home/horali/.colab_accounts/xscripts5/.config/colab-cli/wx_cpu.json",
    },
    "anwar": {
        "env": "/mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_env_anwar.sh",
        "cfg": "/home/horali/.colab_accounts/anwar/.config/colab-cli/wx_cpu.json",
    },
}


class ColabCPURunner:
    def __init__(self, account: str | None = None) -> None:
        self.account = account
        self.log_path = LOGS_DIR / f"{JOB_ID}.log"
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        OUT_DIR.mkdir(parents=True, exist_ok=True)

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
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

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
            raise RuntimeError("No account selected")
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
                f"colab ({acct}) failed rc={proc.returncode}: {quoted}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return proc

    def exec_py(self, code: str, *, timeout_s: float = 120.0, retries: int = 2) -> str:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            suffix=".py",
            prefix=f"_{JOB_ID}_",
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
                        self.log(f"exec_py attempt {attempt} failed: {exc}; retrying...")
                        time.sleep(4)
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

    def boot_cpu(self, account_order: list[str]) -> dict[str, Any]:
        # Strictly CPU only — NO paid GPU. Prefer standard CPU first, then high-mem CPU.
        attempts: list[tuple[str, list[str], str]] = []
        for acct in account_order:
            attempts.append((acct, ["new", "-s", SESSION], "standard_cpu"))
            attempts.append((acct, ["new", "-s", SESSION, "--high-mem"], "high_mem_cpu"))

        last_err: Exception | None = None
        alloc_stdout = ""
        tier = ""
        for acct, cmd, tier_name in attempts:
            self.log(f"Trying Colab CPU ({tier_name}) on account '{acct}'...")
            try:
                res = self.run_colab(cmd, account=acct, timeout_s=180.0, check=True)
                self.account = acct
                alloc_stdout = res.stdout.strip()
                tier = tier_name
                self.log(f"Allocated '{SESSION}' ({tier_name}) on '{acct}': {alloc_stdout}")
                break
            except Exception as exc:
                last_err = exc
                self.log(f"Allocation failed ({acct}/{tier_name}): {exc}")
                self.run_colab(["stop", "-s", SESSION], account=acct, timeout_s=60.0, check=False)

        if not self.account:
            raise RuntimeError(f"Could not allocate private Colab CPU: {last_err}")

        # Capture authentic Colab session metadata and VM hardware/software facts.
        sess_out = self.run_colab(["sessions"], timeout_s=60.0, check=False).stdout.strip()
        usage_out = self.run_colab(["usage"], timeout_s=60.0, check=False).stdout.strip()
        cfg_json_proc = subprocess.run(
            ["wsl", "-d", WSL_DISTRO, "--", "bash", "-c", f"cat {shlex.quote(ACCOUNTS[self.account]['cfg'])} 2>/dev/null || echo '{{}}'"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30.0,
        )
        cfg_endpoint = ""
        try:
            cfg_data = json.loads(cfg_json_proc.stdout)
            sess_entry = cfg_data.get("sessions", {}).get(SESSION, {})
            cfg_endpoint = str(sess_entry.get("endpoint") or sess_entry.get("runtime_id") or "")
        except Exception:
            pass

        probe_code = """
import json, platform, socket, subprocess, sys
def cmd(c):
    return subprocess.check_output(['bash', '-lc', c], text=True).strip()
info = {
    'hostname': socket.gethostname(),
    'platform': platform.platform(),
    'python': sys.version.split()[0],
    'nproc': cmd('nproc'),
    'mem_total_gib': round(int(cmd("awk '/MemTotal:/ {print $2}' /proc/meminfo")) / 1048576.0, 2),
    'gpu_present': bool(cmd('command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null || true')),
    'pkgs': {},
}
for pkg in ['numpy', 'pandas', 'scipy', 'pyarrow', 'pytest']:
    try:
        m = __import__(pkg)
        info['pkgs'][pkg] = getattr(m, '__version__', 'installed')
    except Exception:
        info['pkgs'][pkg] = 'missing'
print('__JSON__' + json.dumps(info))
"""
        vm_info = self.parse_json_marker(self.exec_py(probe_code, timeout_s=90.0))
        if vm_info.get("gpu_present"):
            self.stop_session()
            raise RuntimeError("Unexpected GPU attached; policy requires CPU only")

        return {
            "account": self.account,
            "session_name": SESSION,
            "tier": tier,
            "endpoint": cfg_endpoint,
            "alloc_stdout": alloc_stdout,
            "sessions_table": sess_out,
            "usage_at_launch": usage_out,
            "vm": vm_info,
        }

    def upload_bundle(self, bundle_zip: Path, expected_sha: str) -> str:
        actual = self.sha256_file(bundle_zip)
        if actual.lower() != expected_sha.lower():
            raise RuntimeError(f"Local bundle SHA mismatch: {actual} != {expected_sha}")
        remote_zip = f"{REMOTE_DIR}/{bundle_zip.name}"
        raw = bundle_zip.read_bytes()
        chunk_size = 200 * 1024
        n_chunks = (len(raw) + chunk_size - 1) // chunk_size
        self.log(f"Uploading {bundle_zip.name} ({len(raw):,} B) in {n_chunks} chunks of {chunk_size // 1024} KB...")
        self.exec_py(
            f"import pathlib; pathlib.Path({REMOTE_DIR!r} + '/.up').mkdir(parents=True, exist_ok=True)",
            timeout_s=60.0,
        )
        import base64

        for idx in range(n_chunks):
            chunk = raw[idx * chunk_size : (idx + 1) * chunk_size]
            b64 = base64.b64encode(chunk).decode("ascii")
            part_path = f"{REMOTE_DIR}/.up/part_{idx:04d}"
            write_py = (
                "import base64, pathlib\n"
                f"pathlib.Path({part_path!r}).write_bytes(base64.b64decode({b64!r}))\n"
                f"print('__JSON__' + '{{\"part\": {idx}, \"bytes\": {len(chunk)}}}')\n"
            )
            self.parse_json_marker(self.exec_py(write_py, timeout_s=90.0, retries=3))
            self.log(f"  Uploaded chunk {idx + 1}/{n_chunks} ({len(chunk):,} B)")

        verify_code = f"""
import hashlib, json, pathlib, shutil
pdir = pathlib.Path({REMOTE_DIR!r}) / '.up'
dst = pathlib.Path({remote_zip!r})
h = hashlib.sha256()
with dst.open('wb') as out:
    for idx in range({n_chunks}):
        b = (pdir / f'part_{{idx:04d}}').read_bytes()
        h.update(b)
        out.write(b)
shutil.rmtree(pdir, ignore_errors=True)
actual = h.hexdigest()
if actual.lower() != {expected_sha.lower()!r}:
    dst.unlink(missing_ok=True)
    raise RuntimeError(f'Remote SHA mismatch: {{actual}} != {expected_sha}')
print('__JSON__' + json.dumps({{'remote_zip': str(dst), 'size': dst.stat().st_size, 'sha256': actual}}))
"""
        v = self.parse_json_marker(self.exec_py(verify_code, timeout_s=90.0))
        self.log(f"Bundle uploaded & verified on Colab CPU: {v}")
        return remote_zip

    def launch_remote_job(self, remote_zip: str) -> dict[str, Any]:
        remote_script = f"{REMOTE_DIR}/run_job.sh"
        remote_wrapper = f"{REMOTE_DIR}/wrapper.sh"
        remote_log = f"{REMOTE_DIR}/remote_run.log"
        remote_status = f"{REMOTE_DIR}/job_status.json"
        remote_pid = f"{REMOTE_DIR}/job.pid"

        job_sh = f"""#!/usr/bin/env bash
set -euo pipefail
cd {shlex.quote(REMOTE_DIR)}
echo "=== [$(date -u +%FT%TZ)] Extracting bundle ==="
unzip -o {shlex.quote(remote_zip)}
python3 - << 'PYCHECK'
import importlib.util, subprocess, sys
missing = [p for p in ['numpy', 'pandas', 'scipy', 'pyarrow', 'pytest'] if importlib.util.find_spec(p) is None]
if missing:
    print('Installing missing packages:', missing, flush=True)
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])
PYCHECK
echo "=== [$(date -u +%FT%TZ)] Running pytest verification suite ==="
WX_SNAPSHOT_DIR="{REMOTE_DIR}/snapshot" pytest -v test_wx_censored.py | tee "{REMOTE_DIR}/pytest_output.txt"
echo "=== [$(date -u +%FT%TZ)] Running predeclared censored-likelihood experiment ==="
python3 wx_censored_experiment.py --snapshot-dir "{REMOTE_DIR}/snapshot" --out-dir "{REMOTE_DIR}/out"
echo "=== [$(date -u +%FT%TZ)] Packing verified outputs ==="
python3 - << 'PYDONE'
import hashlib, json, pathlib, time, zipfile
root = pathlib.Path({REMOTE_DIR!r})
out = root / 'out'
files = [
    out / 'results.json',
    out / 'coverage_by_city.csv',
    out / 'paired_by_date.csv',
    root / 'pytest_output.txt',
    root / 'remote_run.log',
]
out_zip = root / 'wx_censored_20261230_results.zip'
hashes = {{}}
with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for f in files:
        if not f.is_file():
            raise FileNotFoundError(f'Missing output: {{f}}')
        hashes[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
        zf.write(f, f.name)
zip_sha = hashlib.sha256(out_zip.read_bytes()).hexdigest()
status = {{
    'state': 'done',
    'rc': 0,
    'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'results_zip': str(out_zip),
    'results_zip_size': out_zip.stat().st_size,
    'results_zip_sha256': zip_sha,
    'file_hashes': hashes,
}}
(root / 'job_status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
print('=== ALL DONE ===')
PYDONE
"""
        wrapper_sh = f"""#!/usr/bin/env bash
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
s.write_text({job_sh!r}, encoding='utf-8')
s.chmod(0o755)
w = pathlib.Path({remote_wrapper!r})
w.write_text({wrapper_sh!r}, encoding='utf-8')
w.chmod(0o755)
pathlib.Path({remote_status!r}).unlink(missing_ok=True)
p = subprocess.Popen(
    ['nohup', 'bash', str(w)],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
pathlib.Path({remote_pid!r}).write_text(str(p.pid), encoding='utf-8')
time.sleep(1.5)
alive = pathlib.Path(f'/proc/{{p.pid}}').exists()
print('__JSON__' + json.dumps({{'pid': p.pid, 'alive': alive, 'launched_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}}))
"""
        info = self.parse_json_marker(self.exec_py(launch_py, timeout_s=90.0))
        self.log(f"Remote detached job launched: {info}")
        return info

    def wait_and_download(self) -> dict[str, Any]:
        remote_log = f"{REMOTE_DIR}/remote_run.log"
        remote_status = f"{REMOTE_DIR}/job_status.json"
        remote_pid = f"{REMOTE_DIR}/job.pid"

        t0 = time.time()
        status: dict[str, Any] | None = None
        while True:
            poll_py = f"""
import json, pathlib
st = pathlib.Path({remote_status!r})
lg = pathlib.Path({remote_log!r})
pf = pathlib.Path({remote_pid!r})
pid = int(pf.read_text().strip()) if pf.is_file() else -1
alive = pid > 0 and pathlib.Path(f'/proc/{{pid}}').exists()
tail = lg.read_bytes()[-3000:].decode('utf-8', errors='replace') if lg.is_file() else ''
status = json.loads(st.read_text()) if st.is_file() else None
print('__JSON__' + json.dumps({{'alive': alive, 'status': status, 'tail': tail}}))
"""
            info = self.parse_json_marker(self.exec_py(poll_py, timeout_s=90.0, retries=3))
            elapsed = int(time.time() - t0)
            last_lines = [ln for ln in info["tail"].splitlines() if ln.strip()][-3:]
            self.log(f"[{elapsed}s] alive={info['alive']} | " + " || ".join(last_lines))
            if info["status"] is not None:
                status = info["status"]
                if status.get("state") != "done" or status.get("rc") != 0:
                    self.log(f"Remote job FAILED:\n{info['tail']}")
                    raise RuntimeError(f"Remote job failed: {status}\nTAIL:\n{info['tail']}")
                break
            if not info["alive"]:
                self.log(f"Remote job exited without status:\n{info['tail']}")
                raise RuntimeError(f"Remote job exited without status.\nTAIL:\n{info['tail']}")
            if elapsed > 1200:
                raise TimeoutError("Remote job exceeded 1200s")
            time.sleep(8)

        assert status is not None
        local_zip = OUT_DIR / "wx_censored_20261230_results.zip"
        try:
            self.run_colab(
                ["download", "-s", SESSION, status["results_zip"], self.win_to_wsl(local_zip)],
                timeout_s=180.0,
                check=True,
            )
        except Exception as exc:
            self.log(f"colab download failed ({exc}); falling back to base64 exec_py transfer...")
            dl_py = (
                "import base64, json, pathlib\n"
                f"b = pathlib.Path({status['results_zip']!r}).read_bytes()\n"
                "print('__JSON__' + json.dumps({'b64': base64.b64encode(b).decode('ascii')}))\n"
            )
            import base64

            res_b64 = self.parse_json_marker(self.exec_py(dl_py, timeout_s=120.0, retries=3))["b64"]
            local_zip.write_bytes(base64.b64decode(res_b64))
        local_sha = self.sha256_file(local_zip)
        if local_sha.lower() != status["results_zip_sha256"].lower():
            raise RuntimeError(f"Downloaded zip SHA mismatch: {local_sha} != {status['results_zip_sha256']}")

        import zipfile

        extract_dir = OUT_DIR / "results"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(local_zip, "r") as zf:
            zf.extractall(extract_dir)

        verified_files: dict[str, dict[str, Any]] = {}
        for fname, expected_fsha in status["file_hashes"].items():
            fp = extract_dir / fname
            actual_fsha = self.sha256_file(fp)
            if actual_fsha.lower() != expected_fsha.lower():
                raise RuntimeError(f"Extracted file SHA mismatch for {fname}: {actual_fsha} != {expected_fsha}")
            verified_files[fname] = {
                "path": str(fp),
                "size_bytes": fp.stat().st_size,
                "sha256": actual_fsha,
            }

        self.log(f"Downloaded & SHA-256 verified results zip ({local_zip.stat().st_size:,} B, sha256={local_sha[:12]}...)")
        return {
            "remote_status": status,
            "local_zip": str(local_zip),
            "local_zip_sha256": local_sha,
            "verified_files": verified_files,
        }

    def stop_session(self) -> dict[str, Any]:
        if not self.account:
            return {}
        self.log(f"Stopping Colab CPU session '{SESSION}' on '{self.account}'...")
        stop_res = self.run_colab(["stop", "-s", SESSION], timeout_s=120.0, check=False)
        sess_res = self.run_colab(["sessions"], timeout_s=60.0, check=False)
        usage_res = self.run_colab(["usage"], timeout_s=60.0, check=False)
        # Also confirm no stray session on default config for the same account.
        info = ACCOUNTS[self.account]
        def_sess = subprocess.run(
            ["wsl", "-d", WSL_DISTRO, "--", "bash", "-c", f"source {shlex.quote(info['env'])} && colab sessions && colab usage"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60.0,
        )
        self.log(f"stop rc={stop_res.returncode}: {stop_res.stdout.strip()} {stop_res.stderr.strip()}")
        self.log(f"Post-stop sessions ({self.account}): {sess_res.stdout.strip()}")
        self.log(f"Post-stop usage ({self.account}):\n{usage_res.stdout.strip()}")
        return {
            "account": self.account,
            "stop_rc": stop_res.returncode,
            "stop_stdout": stop_res.stdout.strip(),
            "sessions": sess_res.stdout.strip(),
            "usage": usage_res.stdout.strip(),
            "default_check": def_sess.stdout.strip(),
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["launch", "finish", "run_all", "stop"], required=True)
    ap.add_argument("--accounts", nargs="+", default=["xscripts5", "anwar"])
    args = ap.parse_args()

    receipt_path = OUT_DIR / "launch_receipt.json"
    final_path = OUT_DIR / "final_run_receipt.json"

    if args.phase == "stop":
        for acct in args.accounts:
            r = ColabCPURunner(account=acct)
            print(json.dumps(r.stop_session(), indent=2))
        return 0

    if args.phase == "run_all":
        manifest = json.loads((OUT_DIR / "snapshot_manifest.json").read_text(encoding="utf-8"))
        bundle_zip = Path(manifest["bundle_zip"]["path"])
        bundle_sha = manifest["bundle_zip"]["sha256"]

        runner = ColabCPURunner()
        stop_info: dict[str, Any] = {}
        dl_info: dict[str, Any] = {}
        receipt: dict[str, Any] = {}
        try:
            boot_info = runner.boot_cpu(args.accounts)
            remote_zip = runner.upload_bundle(bundle_zip, bundle_sha)
            launch_info = runner.launch_remote_job(remote_zip)
            receipt = {
                "job_id": JOB_ID,
                "boot": boot_info,
                "bundle_sha256": bundle_sha,
                "bundle_size_bytes": manifest["bundle_zip"]["size_bytes"],
                "remote_zip": remote_zip,
                "launch": launch_info,
            }
            receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            dl_info = runner.wait_and_download()
        finally:
            stop_info = runner.stop_session()

        final = {
            "job_id": JOB_ID,
            "launch_receipt": receipt,
            "download": dl_info,
            "post_stop": stop_info,
        }
        final_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
        print("__FINAL_RECEIPT__")
        print(json.dumps(final, indent=2))
        return 0

    if args.phase == "launch":
        manifest = json.loads((OUT_DIR / "snapshot_manifest.json").read_text(encoding="utf-8"))
        bundle_zip = Path(manifest["bundle_zip"]["path"])
        bundle_sha = manifest["bundle_zip"]["sha256"]

        runner = ColabCPURunner()
        try:
            boot_info = runner.boot_cpu(args.accounts)
            remote_zip = runner.upload_bundle(bundle_zip, bundle_sha)
            launch_info = runner.launch_remote_job(remote_zip)
        except Exception:
            runner.stop_session()
            raise

        receipt = {
            "job_id": JOB_ID,
            "boot": boot_info,
            "bundle_sha256": bundle_sha,
            "bundle_size_bytes": manifest["bundle_zip"]["size_bytes"],
            "remote_zip": remote_zip,
            "launch": launch_info,
        }
        receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print("__LAUNCH_RECEIPT__")
        print(json.dumps(receipt, indent=2))
        return 0

    # phase == "finish"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    runner = ColabCPURunner(account=receipt["boot"]["account"])
    stop_info: dict[str, Any] = {}
    dl_info: dict[str, Any] = {}
    try:
        dl_info = runner.wait_and_download()
    finally:
        stop_info = runner.stop_session()

    final = {
        "job_id": JOB_ID,
        "launch_receipt": receipt,
        "download": dl_info,
        "post_stop": stop_info,
    }
    final_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("__FINAL_RECEIPT__")
    print(json.dumps(final, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
