"""Run an MLCompetitions domain-model bundle on a 24 GB L4 without changing the bundle.

Differences from the original G4/H100 run, all applied at run time and written to l4_run.json:
  - the ">= 70 GB, no L4" guard accepts an L4 (the owner made L4 the default GPU on 2026-12-23);
  - google.colab.drive.mount is a no-op, so the real Google Drive is never touched;
  - gradient checkpointing is on for DeBERTa when --ckpt is given (same maths, less memory);
  - --fp32 loads DeBERTa in float32 (autocast stays bf16): with bf16 weights, a 1.2e-5 learning rate
    is below the rounding step of most weights, so the encoder would hardly train.
Batch sizes, learning rates, epochs, seeds, folds and quality gates stay as in the bundle.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
import traceback
import types
import zipfile
from pathlib import Path

JOBS = {
    "news": ("fin_news_shock_base", "colab_train_fin_news.py", "domain_fin_news_shock_base_v1"),
    "forecast": ("forecasting_base", "colab_train_forecasting.py", "domain_forecasting_base_v1"),
}
SMALL = 30 * 1024 * 1024
PART = 24 * 1024 * 1024


def sha(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=JOBS, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt", action="store_true")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--mem-fraction", type=float, default=0.0, help="cap for tests beside another GPU job")
    ap.add_argument("rest", nargs="*", help="arguments for the original entry point, after --")
    a = ap.parse_args()
    pkg, entry, job = JOBS[a.job]
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    Path("/content/drive/MyDrive").mkdir(parents=True, exist_ok=True)
    try:
        import google.colab.drive as gd
    except Exception:
        gd = types.ModuleType("google.colab.drive")
        sys.modules["google.colab.drive"] = gd
    gd.mount = lambda *_, **__: print("[l4] drive.mount skipped", flush=True)
    os.environ["COLAB_GPU"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("USE_TF", "0")

    src = a.out / "src"
    shutil.rmtree(src, ignore_errors=True)
    with zipfile.ZipFile(a.bundle) as z:
        if z.testzip() is not None:
            raise SystemExit("bad bundle")
        for n in z.namelist():
            if not (src / n).resolve().is_relative_to(src.resolve()):
                raise SystemExit(f"unsafe path {n}")
        z.extractall(src, [n for n in z.namelist() if n.startswith("domain_models/") and n.endswith(".py")])
    sys.path.insert(0, str(src))

    import logging

    import torch
    from domain_models.common import colab_runtime as rt

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if a.mem_fraction:
        torch.cuda.set_per_process_memory_fraction(a.mem_fraction)

    def l4_profile(*, strict_colab_guard: bool = True):
        p = torch.cuda.get_device_properties(0)
        gb = round(p.total_memory / 1024**3, 2)
        if "l4" not in p.name.lower() or gb < 20 or not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"this wrapper is for an L4, found {p.name} {gb} GB")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        return rt.GPUProfile(name=p.name, tier="L4", vram_gb=gb, bf16_supported=True, tf32_supported=True)

    rt.detect_gpu_profile = l4_profile
    rt.GPU_CU_RATES["L4"] = 2.73

    import transformers

    seen = {"deberta": 0}
    load = transformers.AutoModel.from_pretrained

    def from_pretrained(name, *args, **kw):
        if a.fp32 and "deberta" in str(name).lower():
            kw["torch_dtype"] = torch.float32
        m = load(name, *args, **kw)
        if a.ckpt and "deberta" in str(name).lower():
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            seen["deberta"] += 1
        print(f"[l4] {time.time() - t0:.0f}s loaded {name}", flush=True)
        return m

    transformers.AutoModel.from_pretrained = from_pretrained

    # Step counter: one line per 500 optimizer steps shows the real speed.
    n = {"s": 0, "t": time.time()}
    step = torch.optim.AdamW.step

    def counted(self, *args, **kw):
        r = step(self, *args, **kw)
        n["s"] += 1
        if n["s"] in (20, 100) or n["s"] % 500 == 0:
            print(f"[l4] {time.time() - t0:.0f}s opt_steps={n['s']} peak_gb={torch.cuda.max_memory_reserved() / 1024**3:.1f}", flush=True)
        return r

    torch.optim.AdamW.step = counted

    spec = importlib.util.spec_from_file_location("domain_entry", src / "domain_models" / pkg / entry)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    err = ""
    try:
        rc = int(mod.main(["--bundle", str(a.bundle), *a.rest]) or 0)
    except BaseException as exc:  # keep and export whatever was trained
        traceback.print_exc()
        err, rc = f"{type(exc).__name__}: {exc}"[:1500], 1

    root = Path("/content/drive/MyDrive/MLCompetitions_ML") / job
    ck = root / "checkpoints" / job
    files = [p for p in sorted(ck.rglob("*")) if p.is_file() and "_clean_export_stage" not in p.parts] if ck.is_dir() else []
    index = {p.relative_to(ck).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in files}
    info = dict(job=job, rc=rc, error=err, args=vars(a) | {"bundle": str(a.bundle), "out": str(a.out)}, deberta_weights="float32" if a.fp32 or a.job == "news" else "bfloat16",
                bundle_sha256=sha(a.bundle), gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                transformers=transformers.__version__, deberta_ckpt_loads=seen["deberta"],
                peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 1024**3, 2),
                seconds=round(time.time() - t0), files=index, parts={})
    big = [p for p in files if p.stat().st_size > SMALL]
    for k, p in enumerate(big):
        rel = p.relative_to(ck).as_posix()
        with open(p, "rb") as f:
            for i, chunk in enumerate(iter(lambda: f.read(PART), b"")):
                q = a.out / f"oof_part_{k:02d}_{i:04d}.bin"
                q.write_bytes(chunk)
                info["parts"][q.name] = dict(file=rel, index=i, sha256=hashlib.sha256(chunk).hexdigest())
    (a.out / "l4_run.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    rep = next((p for p in files if p.name == "benchmark_report.json"), None)
    (a.out / "benchmark_report.json").write_text(
        rep.read_text(encoding="utf-8") if rep else json.dumps({"status": "no report", "rc": rc, "error": err}), encoding="utf-8")
    with zipfile.ZipFile(a.out / "raw_outputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            if p.stat().st_size <= SMALL:
                z.write(p, p.relative_to(ck).as_posix())
        z.write(a.out / "l4_run.json", "l4_run.json")
    print(f"[l4] rc={rc} files={len(files)} parts={len(info['parts'])} seconds={info['seconds']} {err}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
