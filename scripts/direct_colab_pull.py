"""Resumable direct binary HTTPS download from an active Colab Jupyter proxy (/files/ endpoint).

Verifies per-16 MiB-part SHA-256s against the remote VM so already-downloaded parts in .directtmp
are reused (zero wasted bandwidth), auto-refreshes the Colab proxy JWT on expiry, verifies full-file
SHA-256, atomically saves the final MP4, and stops the Colab session immediately on success.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shlex
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import requests

ENV_SH = "/mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_env_anwar.sh"
CFG_PATH = "/home/horali/.colab_accounts/anwar/.config/colab-cli/moneylab_cpu.json"
SESSION = "moneylab_cpu"
REMOTE_MP4 = "/content/ep01/output/ep01_middle_ages_phone_1080p24.mp4"
REMOTE_REL = "files/content/ep01/output/ep01_middle_ages_phone_1080p24.mp4"
EXPECTED_SIZE = 704790331
EXPECTED_SHA = "aa6291c56a0228880af1de0ac29bfe7ab6bf8333cb7c26c5a5c8db2d9b3e2365"
PART_SIZE = 16 * 1024 * 1024

OUT_PATH = Path("/mnt/c/Users/child/PROJECTS/TerriblyUnprepared/episodes/ep01-middle-ages-phone-10m/output/ep01_middle_ages_phone_1080p24.mp4")
TMP_PATH = OUT_PATH.with_suffix(".mp4.directtmp")


def run_colab(args: list[str], timeout_s: float = 120.0) -> str:
    quoted = " ".join(shlex.quote(a) for a in args)
    cmd = f"source {shlex.quote(ENV_SH)} && colab --config {shlex.quote(CFG_PATH)} {quoted}"
    p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout_s)
    if p.returncode != 0:
        raise RuntimeError(f"colab {quoted} failed rc={p.returncode}\n{p.stdout}\n{p.stderr}")
    return p.stdout


def load_url_token(refresh: bool = False) -> tuple[str, str]:
    if refresh:
        run_colab(["ls", "-s", SESSION, "/content/ep01/output"], timeout_s=60.0)
    cfg = json.loads(Path(CFG_PATH).read_text(encoding="utf-8"))
    sess = cfg.get(SESSION) or cfg.get("sessions", {}).get(SESSION)
    if not sess:
        raise RuntimeError(f"Session {SESSION} not found")
    return sess["url"].rstrip("/"), sess["token"]


def get_remote_part_hashes() -> list[str]:
    code = f"""
import hashlib, json, pathlib
p = pathlib.Path({REMOTE_MP4!r})
assert p.stat().st_size == {EXPECTED_SIZE}
hashes = []
with p.open('rb') as f:
    while True:
        b = f.read({PART_SIZE})
        if not b:
            break
        hashes.append(hashlib.sha256(b).hexdigest())
print('__HASHES__' + json.dumps(hashes))
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", dir="/tmp", delete=False) as tf:
        tf.write(code)
        tmp = tf.name
    try:
        out = run_colab(["exec", "-s", SESSION, "--timeout", "90", "-f", tmp], timeout_s=120.0)
        for ln in reversed(out.splitlines()):
            if "__HASHES__" in ln:
                return json.loads(ln.split("__HASHES__", 1)[1].strip())
        raise RuntimeError(f"No __HASHES__ in output:\n{out}")
    finally:
        Path(tmp).unlink(missing_ok=True)


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Refresh JWT token first so we have a fresh ~1-hour window.
    base, tok = load_url_token(refresh=True)
    remote_hashes = get_remote_part_hashes()
    n_parts = len(remote_hashes)

    ranges: list[tuple[int, int, int]] = []
    pos = 0
    for idx in range(n_parts):
        end = min(pos + PART_SIZE - 1, EXPECTED_SIZE - 1)
        ranges.append((idx, pos, end))
        pos = end + 1

    # Inspect existing .directtmp to reuse already-verified 16 MiB parts!
    if not TMP_PATH.is_file() or TMP_PATH.stat().st_size != EXPECTED_SIZE:
        with TMP_PATH.open("wb") as f:
            f.truncate(EXPECTED_SIZE)

    missing: list[tuple[int, int, int, str]] = []
    reused = 0
    with TMP_PATH.open("rb") as f:
        for idx, start, end in ranges:
            f.seek(start)
            data = f.read(end - start + 1)
            if hashlib.sha256(data).hexdigest() == remote_hashes[idx]:
                reused += 1
            else:
                missing.append((idx, start, end, remote_hashes[idx]))

    print(f"Resumable check: {reused}/{n_parts} parts ALREADY verified on disk; {len(missing)} parts ({len(missing)*16} MiB max) left to download!", flush=True)

    tok_lock = threading.Lock()
    state = {"base": base, "tok": tok}

    def refresh_token_safe() -> tuple[str, str]:
        with tok_lock:
            b, t = load_url_token(refresh=True)
            state["base"], state["tok"] = b, t
            print("  Refreshed Colab runtime proxy JWT token.", flush=True)
            return b, t

    t0 = time.time()
    done_bytes = 0
    done_parts = 0

    def fetch_part(item: tuple[int, int, int, str]) -> int:
        idx, start, end, exp_part_sha = item
        expected_len = end - start + 1
        for attempt in range(1, 8):
            with tok_lock:
                cur_base, cur_tok = state["base"], state["tok"]
            url = f"{cur_base}/{REMOTE_REL}"
            params = {"authuser": "0", "colab-runtime-proxy-token": cur_tok}
            try:
                with requests.get(
                    url,
                    params=params,
                    headers={"Range": f"bytes={start}-{end}"},
                    stream=True,
                    timeout=(30, 120),
                ) as resp:
                    if resp.status_code in (401, 403, 404):
                        refresh_token_safe()
                        continue
                    resp.raise_for_status()
                    buf = bytearray()
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            buf.extend(chunk)
                    if len(buf) != expected_len:
                        raise IOError(f"Short read on part {idx}: {len(buf)} != {expected_len}")
                    if hashlib.sha256(buf).hexdigest() != exp_part_sha:
                        raise IOError(f"Part {idx} SHA mismatch")
                    with TMP_PATH.open("r+b") as wf:
                        wf.seek(start)
                        wf.write(buf)
                    return expected_len
            except Exception as exc:
                print(f"  part {idx} attempt {attempt} failed: {exc}", flush=True)
                time.sleep(2 * attempt)
        raise RuntimeError(f"Part {idx} failed after 7 attempts")

    if missing:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(fetch_part, item) for item in missing]
            for fut in concurrent.futures.as_completed(futs):
                n = fut.result()
                done_bytes += n
                done_parts += 1
                dt = max(0.1, time.time() - t0)
                mbps = (done_bytes / (1024 * 1024)) / dt
                print(f"  downloaded {done_parts}/{len(missing)} remaining parts ({done_bytes/(1024*1024):.1f} MiB, {mbps:.2f} MiB/s)", flush=True)

    # Full-file SHA-256 verification
    h = hashlib.sha256()
    with TMP_PATH.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    actual_sha = h.hexdigest()
    if actual_sha.lower() != EXPECTED_SHA.lower():
        raise RuntimeError(f"Final SHA mismatch: {actual_sha} != {EXPECTED_SHA}")

    os.replace(TMP_PATH, OUT_PATH)
    print(f"VERIFIED & SAVED: {OUT_PATH} ({OUT_PATH.stat().st_size:,} B, sha256={actual_sha})", flush=True)

    # Immediately stop the Colab runtime now that the verified MP4 is safely on disk!
    stop_out = run_colab(["stop", "-s", SESSION], timeout_s=120.0)
    sess_out = run_colab(["sessions"], timeout_s=60.0)
    usage_out = run_colab(["usage"], timeout_s=60.0)
    result = {
        "ok": True,
        "local_path": str(OUT_PATH),
        "size_bytes": OUT_PATH.stat().st_size,
        "sha256": actual_sha,
        "reused_parts": reused,
        "downloaded_parts": len(missing),
        "download_s": round(time.time() - t0, 2),
        "stop_stdout": stop_out.strip(),
        "post_stop_sessions": sess_out.strip(),
        "post_stop_usage": usage_out.strip(),
    }
    print("__RESUMABLE_PULL_DONE__")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
