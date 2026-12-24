"""Add the Wave 4 jobs of the lead to the queues (batch 1: four CPU runs; batch 2: CPU, T4 and six L4 runs).

enqueue.py [name ...] adds only the named jobs; without names it adds each job that is not in its queue file.
"""
import base64, hashlib, json, sys, tarfile, zipfile
from pathlib import Path

R = Path(__file__).resolve().parents[2]
SRC = Path(r"C:\Users\child\.t3\worktrees\CrunchDAO\explore-dc2-r51-top1-4012c2acd92aa761\outputs\r51_w4_colab")
THREAD = "mcp:launch:6bd415728f8c510377c83361ddf3d10d33d0f2f5ad99e30217f47446840c94bf"
PACK = base64.b64encode((R / "scripts/w4_cpu/pack.py").read_bytes()).decode()
GUARD = base64.b64encode((R / "scripts/w4_cpu/ram_guard.py").read_bytes()).decode()
PY312 = "numpy==1.26.4 scipy==1.13.1 scikit-learn==1.5.2 joblib==1.4.2 threadpoolctl==3.5.0 psutil==6.1.1"
PYL = "numpy==1.26.4 pandas==2.2.3 lightgbm==4.6.0 psutil==6.1.1"
D = "/content/dc2_dev_only"
TRIAL10 = "c6eb4c2ee3fb784f5c2be41f4d64b0d213df7b9445994fa3babda86c57f51928"
JOBS = [
    ("anwar_cpu1", "dc2_r51_w4_d06_f01", r"d06\d06.zip", "af147867fa9b287d293275629dad40e378c8bf7eb71e2801f56966a043bb096f", PY312, "20700s", 1,
     f"$V /content/w4zip/d06.zip --data {D} --out $R"),
    ("anwar_cpu2", "dc2_r51_w4_ex_lgb_2tick", r"early_trees_p1\early_trees_p1_v2.zip", "cb37200b313b8d75224485c06d4a1958a9099dbb3f38385706711b855db5f895", "", "7200s", 2,
     f"$V run.py --arm EX-LGB --data {D} --out $R"),
    ("anwar_cpu2", "dc2_r51_w4_ex_xgb_2tick", r"early_trees_p1\early_trees_p1_v2.zip", "cb37200b313b8d75224485c06d4a1958a9099dbb3f38385706711b855db5f895", "", "7200s", 2,
     f"$V run.py --arm EX-XGB --data {D} --out $R"),
    ("anwar_cpu2", "dc2_r51_w4_l_original_2tick", r"l_original_2tick_v2\l_two_tick_v2.zip", "4aa33e3462e7e1cb9fa2c31288c411359626fc2d430183904cc6c2d92daff916", PYL, "5400s", 2,
     f"$V -B /content/w4zip/l_two_tick_v2.zip --data {D} --out $R"),
    ("anwar_cpu1", "dc2_r51_w4_trial10_cpu", r"trial10_cpu_first_anchor_v2\trial10_cpu.zip", TRIAL10,
     "numpy==1.26.4 pandas==2.2.3 psutil==6.1.1; torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu", "20700s", 2,
     f"$V -B /content/w4zip/trial10_cpu.zip --sha256 {TRIAL10} --data {D} --out $R"),
]

OUT4 = SRC.parent
CP = "77d8f027d63bb175d8571ed7b8fdadbcdd6e065763c1d352f483c5c5853f58e3"
QF1 = "1bce7b8517f2208b98529df75d2c9c1fc43436c353191d2d40b31d3b72847b07"
XC = "c26ba5806aeb6d68d9896e5c091e564c96cce8ed020bfd6321c806764ea63547"
XT = "da168c320df5c72018cc9e1a7dcb93e3a669bc856a417331119c34f51e20a71e"
PYG = "numpy==1.26.4{}; torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124"
BUNDLE = R / "outputs" / "_w4_cpu" / "q_f1_with_state.zip"


def unpack(zpath, sha, folder):
    """Clean code folder; the worker's own work dir holds extra marker files."""
    return (f'echo "{sha}  {zpath}" | sha256sum -c - || exit 91\nmkdir -p /content/{folder}_$T0 && '
            f"python3 -m zipfile -e {zpath} /content/{folder}_$T0 && cd /content/{folder}_$T0 || exit 95")


def q_bundle():
    """One ZIP with the operator ZIP and the model state; the worker sends it in small parts."""
    items = [(SRC / r"q_f1_public_cont_p1\Q_F1_cpu_operator_v1.zip", QF1), (OUT4 / r"r51_w4_qx_qreplay\transport_m303.zip", CP)]
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BUNDLE, "w", zipfile.ZIP_STORED) as z:
        for f, sha in items:
            data = f.read_bytes()
            assert hashlib.sha256(data).hexdigest() == sha, f
            z.writestr(zipfile.ZipInfo(f.name, (2026, 12, 24, 0, 0, 0)), data)
    return hashlib.sha256(BUNDLE.read_bytes()).hexdigest()


def l4_job(name, sha, extra_args="", pins="", rel=None):
    return ("anwar_l4", f"dc2_r51_w4_{name}_f01", rel or rf"{name}\{name}.zip", sha, PYG.format(pins), "20690", 2,
            f"$V /content/w4zip/{name}.zip --data {D} --out $R{extra_args}",
            {"cuda": True, "gpu_tier": "l4", "attempts": 3})


def batch2():
    w = "/content/code_dc2_r51_w4_q_f1_cont"
    return [
        ("anwar_cpu2", "dc2_r51_w4_q_f1_cont", str(BUNDLE), q_bundle(), "", "-k 20s 120m", 2,
         f"$V run.py run --data {D} --checkpoint {w}/transport_m303.zip --sha {CP} "
         "--tip fd8603af2858a1f193bf80e7b9f5ac7a158463f093cd725a8d6a390f757bbaa4 --out $R --through 386",
         {"no_panel": True, "attempts": 3, "pre": f'echo "{CP}  {w}/transport_m303.zip" | sha256sum -c - || exit 91\n'
          + unpack(f"{w}/Q_F1_cpu_operator_v1.zip", QF1, "q_f1_code")}),
        ("anwar_cpu2", "dc2_r51_w4_fixed_x_f0_cpu", r"fixed_x_f0_cpu_p1\fixed_x_F0_cpu_v1.zip", XC, "", "-k 30s 180m", 2,
         f"$V run.py --fold F0 --data {D} --out $R",
         {"attempts": 3, "pre": unpack("/content/w4zip/fixed_x_F0_cpu_v1.zip", XC, "x_cpu_code")}),
        ("x5_overnight_l4", "dc2_r51_w4_fixed_x_f0_t4", r"fixed_x_f0_t4_p1\fixed_x_F0_T4_v1.zip", XT, "", "-k 30s 170m", 2,
         f"$V run_t4.py --data {D} --out $R",
         {"cuda": True, "gpu_tier": "t4", "attempts": 3,
          "pre": "export NVIDIA_TF32_OVERRIDE=0\n" + unpack("/content/w4zip/fixed_x_F0_T4_v1.zip", XT, "x_t4_code")}),
        l4_job("wkexp01", "0dab73dea3ff2b356a45ed1fb7b0c256d6e0bd9918a3cc197048f0f9c56feafc"),
        l4_job("a4_feature_tokens01", "db7e7d2b8a0842aa37c2381dafcf22e9eafa5394c9a138a56c09ad6dda416e92",
               ' --issued-sha db7e7d2b8a0842aa37c2381dafcf22e9eafa5394c9a138a56c09ad6dda416e92 --start-utc "$START"'),
        l4_job("xport01", "d478ff5f48357985c3a4653c0e62bca5706af93bb2b126f562c09e92bb9bf534"),
        l4_job("pcond01", "c872a501a3e69179d9284fc5539104533bce75c774b87b9528f05e182f5af76e"),
        l4_job("baglaw01", "f2596e4db8510a2d2d765e07d82a6ce0cd646e13830be3e2bd9ee79b5a4b06f2"),
        l4_job("episode01", "d6af19a8db7b3cd89b01e734ce86dec54298a2afcce9b18187b65fc636b296a7", ' --start-utc "$START"',
               " threadpoolctl==3.5.0", str(OUT4 / r"r51_w4_a4_episodic_adapter\episode01.zip")),
    ]


RESTORE = "440652fb749e0e8df0d94dfdbe5052cc400b3f976311b3196584d78ad2f5cb72"
XH = "aaeac47e736e9f34fa33c895e9bddfc45f5a781217509522f9600711c633614f"
XH0 = "c507c843fe5f8711a558e27d4c142a98ccfdb2c355c8497f1313292318ae0d0a"
XCK = "44e4d5a73f122fba2769680ed76a216ccd2f0b6d6b278aec9e043a992825a75e"
PARITY = "79ac8ccb0f81bf29e789f4f81604f609a1146394b89b0fe42f8ab19197a43573"
QSCALE = "80b9e4f6038a9d8e60d539f9aa145d6a66a11b53ea69de744cecf27e1dab56af"
RESTORE_IN = {"premodel.json": "a257095a63112cf841080c7af95c1cf00823a1e60f0d51284bd4a56de5c68f0a",
              "pred_133_145.npz": "00da524c866ec497a746305dc165990949324d5b75229cb3e5441ededbd5eb45",
              "model/manifest.json": "ea695010df193066a6a95ab476410f274c79f99f92a253f8f4265d3c07510d5e",
              "model/rg_133/progress.json": "def8fae935ca72c507e8252e23744a70979d9059a7f4dfa37ac878f52864bfeb"}


def restore_bundle():
    """The restore ZIP plus the saved trial10 result from the PC copy; every file must have its known hash."""
    out = R / "outputs" / "_w4_cpu" / "trial10_restore_with_state.zip"
    with tarfile.open(R / "outputs/dc2_r51_w4_trial10_cpu/checkpoint/checkpoints.tar") as t:
        data = {m.name.removeprefix("result/"): t.extractfile(m).read()
                for m in t if m.isfile() and m.name.startswith("result/")}
    sha = {k: hashlib.sha256(v).hexdigest() for k, v in data.items()}
    seeds = json.loads(data["model/manifest.json"])["files"]
    assert sha == RESTORE_IN | {f"model/rg_133/seed_{k}.npz": v for k, v in seeds.items()}, sha
    code = (SRC / r"trial10_cpu_restore_ea695010\restore_ea695010.zip").read_bytes()
    assert hashlib.sha256(code).hexdigest() == RESTORE
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for name, blob in [("restore_ea695010.zip", code)] + [(f"saved/{k}", v) for k, v in sorted(data.items())]:
            z.writestr(zipfile.ZipInfo(name, (2026, 12, 24, 0, 0, 0)), blob)
    return str(out), hashlib.sha256(out.read_bytes()).hexdigest()


def x_import_bundle():
    """The fixed X code ZIP plus the model ZIP from the PC copy, for the restore check in request.md."""
    out = R / "outputs" / "_w4_cpu" / "fixed_x_import_with_state.zip"
    with tarfile.open(R / "outputs/dc2_r51_w4_fixed_x_f0_cpu/checkpoint/checkpoints.tar") as t:
        state = t.extractfile("result/cpu_checkpoint.zip").read()
    code = (SRC / r"fixed_x_f0_cpu_p1\fixed_x_F0_cpu_v1.zip").read_bytes()
    assert hashlib.sha256(state).hexdigest() == XCK and hashlib.sha256(code).hexdigest() == XC
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for name, blob in (("fixed_x_F0_cpu_v1.zip", code), ("cpu_checkpoint.zip", state)):
            z.writestr(zipfile.ZipInfo(name, (2026, 12, 24, 0, 0, 0)), blob)
    return str(out), hashlib.sha256(out.read_bytes()).hexdigest()


def batch3():
    w = "/content/code_dc2_r51_w4_trial10_restore"
    wx = "/content/code_dc2_r51_w4_fixed_x_f0_cpu_import"
    return [("anwar_cpu2", "dc2_r51_w4_trial10_restore", *restore_bundle(), JOBS[-1][4], "900s", 2,
             f"$V -B {w}/restore_ea695010.zip --sha256 {RESTORE} --saved-manifest {w}/saved/model/manifest.json --data {D} --out $R",
             {"no_panel": True, "attempts": 3,
              "pre": f'echo "{RESTORE}  {w}/restore_ea695010.zip" | sha256sum -c - || exit 91\ncat /proc/loadavg'}),
            ("anwar_cpu2", "dc2_r51_w4_q_scale_synthetic", r"q_scale_synthetic_cpu\q_scale_synthetic_cpu.zip", QSCALE, "", "7200s", 2,
             "$V -B run.py --out $R",
             {"no_panel": True, "attempts": 3,
              "pre": "export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2\n"
              "$V -c 'import numpy, pandas, scipy, psutil, threadpoolctl' || exit 92\ncat /proc/loadavg; free -m\n"
              + unpack("/content/w4zip/q_scale_synthetic_cpu.zip", QSCALE, "q_scale_code")}),
            ("anwar_cpu2", "dc2_r51_w4_trial10_parity364", r"trial10_cpu_declared364_parallel_parity\declared364_parallel_parity.zip", PARITY,
             JOBS[-1][4], "-k 20s 1800s", 2,
             f"$V -B probe.py --kit /content/w4zip/declared364_parallel_parity.zip --sha256 {PARITY} --out $R",
             {"no_panel": True, "attempts": 3,
              "pre": "export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2\ncat /proc/loadavg; free -m\n"
              + unpack("/content/w4zip/declared364_parallel_parity.zip", PARITY, "parity364_code")
              + f"\necho {GUARD} | base64 -d > $O/ram_guard.py\npython3 $O/ram_guard.py probe.py 8 &"}),
            ("anwar_cpu2", "dc2_r51_w4_fixed_x_f0_cpu_import", *x_import_bundle(), "", "-k 30s 45m", 2,
             f"$V run.py --fold F0 --data {D} --out $R --import-checkpoint {wx}/cpu_checkpoint.zip --checkpoint-sha {XCK}",
             {"no_panel": True, "attempts": 3, "pre": unpack(f"{wx}/fixed_x_F0_cpu_v1.zip", XC, "x_import_code")})]


def x_heads():
    """T4 research run: the code ZIP plus the earlier F0 model in one bundle."""
    out = R / "outputs" / "_w4_cpu" / "x_heads_with_f0.zip"
    items = [(SRC / r"xhweak_f01_t4\x_heads_f01_t4.zip", XH), (OUT4 / r"r51_w4_returns\fixed_x_f0_t4\result\t4_checkpoint.zip", XH0)]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for f, sha in items:
            data = f.read_bytes()
            assert hashlib.sha256(data).hexdigest() == sha, f
            z.writestr(zipfile.ZipInfo(f.name, (2026, 12, 24, 0, 0, 0)), data)
    w = "/content/code_dc2_r51_x_heads_f01_t4"
    script = base64.b64encode((R / "scripts/w4_cpu/x_heads_t4.sh").read_bytes().replace(b"\r\n", b"\n")).decode()
    return [("x5_overnight_l4", "dc2_r51_x_heads_f01_t4", str(out), hashlib.sha256(out.read_bytes()).hexdigest(), "", "-k 60s 12060s", 2,
             f"bash $O/x_heads_t4.sh {w}/x_heads_f01_t4.zip {w}/t4_checkpoint.zip {D} $R",
             {"cuda": True, "gpu_tier": "t4", "attempts": 3,
              "pre": f'export NVIDIA_TF32_OVERRIDE=0\necho {script} | base64 -d > $O/x_heads_t4.sh\n'
              f'echo "{XH}  {w}/x_heads_f01_t4.zip" | sha256sum -c - || exit 91\necho "{XH0}  {w}/t4_checkpoint.zip" | sha256sum -c - || exit 91'})]


def x_heads_resume():
    """Finish the lost F1 export of run2 (no fit). Two jobs, so that the export is on the PC before verify starts."""
    code = (SRC / r"xhweak_f01_t4\x_heads_f01_t4.zip").read_bytes()
    assert hashlib.sha256(code).hexdigest() == XH
    script = (R / "scripts/w4_cpu/x_heads_resume.sh").read_bytes().replace(b"\r\n", b"\n")
    saved = R / "outputs" / "dc2_r51_x_heads_f01_t4_run2" / "result" / "run"
    jobs = []
    for mode in ("resume", "verify"):
        name = f"dc2_r51_x_heads_f01_t4_{mode}"
        out, w = R / "outputs" / "_w4_cpu" / f"x_heads_{mode}.zip", f"/content/code_{name}"
        files = [("x_heads_f01_t4.zip", code), ("x_heads_resume.sh", script)]
        if mode == "resume":
            files += [(f"run/{f.name}", f.read_bytes()) for f in sorted(saved.iterdir())]
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for n, data in files:
                z.writestr(zipfile.ZipInfo(n, (2026, 12, 25, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
        opt = {"cuda": True, "gpu_tier": "t4", "attempts": 3, "close_after": "2026-12-25T04:27:00+07:00",
               "pre": f'export NVIDIA_TF32_OVERRIDE=0\necho "{XH}  {w}/x_heads_f01_t4.zip" | sha256sum -c - || exit 91'}
        if mode == "verify":
            opt["needs_done"] = "dc2_r51_x_heads_f01_t4_resume"
        jobs.append(("x5_overnight_l4", name, str(out), hashlib.sha256(out.read_bytes()).hexdigest(), "", "-k 60s 12060s", 2,
                     f"bash {w}/x_heads_resume.sh {mode} {w}/x_heads_f01_t4.zip {D} $R {w}/run", opt))
    return jobs


def x_live():
    """Live-bot slot X on the 12 vCPU L4 machine. Restarts are allowed; the result folder must stay."""
    name, zname = "dc2_r51_w4_x_cpu_live", "x_cpu_job_v1.zip"
    sha = "13b208d8d0d38a124589b2f93cccecae34b10c330da1d5f292ef7d797c2ae829"
    code = base64.b64encode((R / "scripts/w4_cpu/x_live.py").read_bytes().replace(b"\r\n", b"\n")).decode()
    z = f"/content/dc2_bundles/{zname}"
    cmd = (f'(\nO=/content/out_{name}\necho "{sha}  {z}" | sha256sum -c - || exit 91\n'
           f"echo {code} | base64 -d > $O/x_live.py\npython3 -u $O/x_live.py {z} {D} $O\nexit 0\n)")
    return [("anwar_l4", name, str(OUT4 / "r51_w4_x_cpu_job" / zname), sha, "", "", 8, "", {"custom_cmd": cmd, "ack": True})]


def hold():
    """Keep CPU2 (with its DEV data) for new packages: ends after 4 h or when /content/stop_hold exists."""
    out = R / "outputs" / "_w4_cpu" / "hold.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        z.writestr(zipfile.ZipInfo("hold.txt", (2026, 12, 24, 0, 0, 0)), "keep the machine ready\n")
    return [("anwar_cpu2", "cpu2_hold_1224", str(out), hashlib.sha256(out.read_bytes()).hexdigest(), "", "14500s", 2,
             "bash -c 'for i in $(seq 480); do [ -e /content/stop_hold ] && break; sleep 30; done'",
             {"no_panel": True, "attempts": 3})]


def command(name, zname, sha, pins, limit, run, bundle_dir, pre=""):
    out = f"/content/out_{name}"
    venv = f"/content/venv_{name}"
    env = (f"[ -x {venv}/bin/python ] || uv venv -q --python 3.12 {venv}\n"
           + "".join(f"uv pip install -q --python {venv}/bin/python {p.strip()} || exit 94\n" for p in pins.split(";"))
           + f"V={venv}/bin/python") if pins else "V=python3"
    peak = ("import resource,subprocess,sys; r=subprocess.call(sys.argv[1:]); print('[peak] largest_process_rss_gib=%.2f' "
            "% (resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1048576), flush=True); sys.exit(r)")
    return f"""(
O={out}; R=$O/result; T0=$(date +%s)
date -u +"[time] start %FT%TZ"
[ -f $O/start_utc ] || date -u +%Y-%m-%dT%H:%M:%SZ > $O/start_utc
START=$(cat $O/start_utc); echo "[start_utc] $START"
[ -d $R ] && mv $R $R.old.$T0
echo {PACK} | base64 -d > $O/pack.py
mkdir -p /content/w4zip && cp {bundle_dir}/{zname} /content/w4zip/
echo "{sha}  /content/w4zip/{zname}" | sha256sum -c - || exit 91
{env}
$V -c "import sys,platform; print('[python]', sys.version, platform.machine())" || exit 92
{pre}
python3 $O/pack.py loop $O &
L=$!
rc=0
python3 -c "{peak}" timeout {limit} {run} || rc=$?
kill $L 2>/dev/null
python3 $O/pack.py final $O $rc $T0 || exit 93
date -u +"[time] end %FT%TZ"
exit 0
)"""


def main():
    sys.path.insert(0, str(R / "scripts"))
    import run_x5_overnight_queue as q
    for queue, name, rel, sha, pins, limit, threads, run, *more in JOBS + batch2() + batch3() + x_heads() + x_heads_resume() + x_live() + hold():
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        opt = dict(more[0]) if more else {}
        pre = opt.pop("pre", "")
        z = SRC / rel  # an absolute rel replaces SRC
        assert hashlib.sha256(z.read_bytes()).hexdigest() == sha, rel
        path = R / "queue" / f"{queue}_queue.json"
        data = q._load_queue(path)
        if any(j["name"] == name for j in data["jobs"]):
            print("exists", name)
            continue
        data["jobs"].append({
            "name": name, "cadence": "w4_cpu", "window": 128, "epochs": 0, "n_seeds": 0, "threads": threads, "cuda": False,
            "remote_out_dir": f"/content/out_{name}", "local_out_dir": str(R / "outputs" / name),
            "overlay_zip": str(z), "overlay_sha256": sha, "remote_work_dir": f"/content/code_{name}",
            "custom_cmd": command(name, z.name, sha, pins, limit, run, q.REMOTE_BUNDLE_DIR, pre),
            "extra_downloads": ["job_status.json"], "checkpoint_export": f"/content/out_{name}/ck",
            "reply_thread": THREAD, "status": "pending", "attempts": 0, **opt})
        if "custom_cmd" in opt:  # an own wrapper: no result tar
            del data["jobs"][-1]["checkpoint_export"]
        q._save_queue_atomic(path, data)
        print("queued", queue, name)


if __name__ == "__main__":
    main()
