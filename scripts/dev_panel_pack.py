"""Lossless small copy of the DEV-only DataCrunch #2 panel (moons <= 769, no holdout).

The normal base bundle stores 1.9 GB of uint8 codes without compression. This pack holds only the
DEV slice, xz-compressed in column order (about 4 times smaller), so a slow home uplink can feed a
new VM sooner. The VM decodes it and checks the SHA-256 of every array before it writes meta.json.
"""

from __future__ import annotations

import hashlib
import io
import json
import lzma
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROWS = 16384
MAX_MOON = 769
PACK_PATH = Path(__file__).resolve().parents[1] / "data" / "dc2_dev_panel_v1.zip"


def _xz_block(args: tuple[str, int, int]) -> bytes:
    path, lo, hi = args
    x = np.load(path, mmap_mode="r")
    return lzma.compress(np.array(x[lo:hi]).T.tobytes(), preset=6)


def build(base_bundle: Path, out: Path = PACK_PATH, workers: int = 14) -> Path:
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    x_path = out.parent / "_full_X_uint8.npy"
    with zipfile.ZipFile(base_bundle) as z:
        small = {n: np.load(io.BytesIO(z.read(f"data/{n}"))) for n in ("moons_i32.npy", "ids_i32.npy", "y_f32.npy")}
        meta = json.loads(z.read("data/meta.json"))
        with z.open("data/X_uint8.npy") as src, x_path.open("wb") as dst:
            while buf := src.read(1 << 24):
                dst.write(buf)
    end = int(np.searchsorted(small["moons_i32.npy"], MAX_MOON, side="right"))
    meta.update({"n_rows": end, "max_moon": MAX_MOON, "split": "dev", "contains_holdout": False})
    x = np.load(x_path, mmap_mode="r")
    h = hashlib.sha256()
    for lo in range(0, end, ROWS):
        h.update(np.array(x[lo:min(end, lo + ROWS)]).tobytes())
    manifest = {"rows_per_block": ROWS, "shape": [end, int(x.shape[1])], "sha256": {"X_uint8.npy": h.hexdigest()}}
    tmp = out.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zo:
        for n, a in small.items():
            a = a[:end]
            manifest["sha256"][n] = hashlib.sha256(a.tobytes()).hexdigest()
            buf = io.BytesIO()
            np.save(buf, a)
            zo.writestr(n + ".xz", lzma.compress(buf.getvalue(), preset=6))
        jobs = [(str(x_path), lo, min(end, lo + ROWS)) for lo in range(0, end, ROWS)]
        with ProcessPoolExecutor(workers) as ex:
            for i, blob in enumerate(ex.map(_xz_block, jobs)):
                zo.writestr(f"x/{i:04d}.xz", blob)
        manifest["blocks"] = len(jobs)
        zo.writestr("meta.json", json.dumps(meta))
        zo.writestr("manifest.json", json.dumps(manifest))
    del x
    tmp.replace(out)
    x_path.unlink()
    return out


def decode(pack: str, dev_dir: str) -> None:
    """Runs on the VM (its source is sent there); needs only numpy."""
    import hashlib, io, json, lzma, os, pathlib, zipfile
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np

    out = pathlib.Path(dev_dir)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(pack) as z:
        man = json.loads(z.read("manifest.json"))
        n, f = man["shape"]
        step = man["rows_per_block"]
        blobs = [z.read(f"x/{i:04d}.xz") for i in range(man["blocks"])]
        x = np.empty((n, f), dtype=np.uint8)

        def one(i):
            lo, hi = i * step, min(n, (i + 1) * step)
            x[lo:hi] = np.frombuffer(lzma.decompress(blobs[i]), dtype=np.uint8).reshape(f, hi - lo).T

        with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
            list(ex.map(one, range(len(blobs))))
        arrays = {"X_uint8.npy": x}
        for nm in ("moons_i32.npy", "ids_i32.npy", "y_f32.npy"):
            arrays[nm] = np.load(io.BytesIO(lzma.decompress(z.read(nm + ".xz"))))
        for nm, a in arrays.items():
            if hashlib.sha256(memoryview(a).cast("B")).hexdigest() != man["sha256"][nm]:
                raise ValueError(f"DEV panel SHA mismatch: {nm}")
            np.save(out / nm, a)
        meta = z.read("meta.json")
    m = json.loads(meta)
    if m["max_moon"] != 769 or m["contains_holdout"] is not False or int(arrays["moons_i32.npy"].max()) > 769:
        raise ValueError("DEV panel is not DEV-only")
    (out / "meta.json").write_bytes(meta)
    print("DEV_PANEL_OK", x.shape, flush=True)


if __name__ == "__main__":
    import sys

    p = build(Path(sys.argv[1]))
    print(p, p.stat().st_size)
