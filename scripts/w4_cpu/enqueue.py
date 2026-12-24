"""Add the Wave 4 CPU jobs (D06, EX-LGB, EX-XGB, original L) to the two anwar CPU queues."""
import base64, hashlib, json, os, sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
SRC = Path(r"C:\Users\child\.t3\worktrees\CrunchDAO\explore-dc2-r51-top1-4012c2acd92aa761\outputs\r51_w4_colab")
THREAD = "mcp:launch:6bd415728f8c510377c83361ddf3d10d33d0f2f5ad99e30217f47446840c94bf"
PACK = base64.b64encode((R / "scripts/w4_cpu/pack.py").read_bytes()).decode()
PY312 = "numpy==1.26.4 scipy==1.13.1 scikit-learn==1.5.2 joblib==1.4.2 threadpoolctl==3.5.0 psutil==6.1.1"
PYL = "numpy==1.26.4 pandas==2.2.3 lightgbm==4.6.0 psutil==6.1.1"
D = "/content/dc2_dev_only"
JOBS = [
    ("anwar_cpu1", "dc2_r51_w4_d06_f01", r"d06\d06.zip", "af147867fa9b287d293275629dad40e378c8bf7eb71e2801f56966a043bb096f", PY312, 20700, 1,
     f"$V /content/w4zip/d06.zip --data {D} --out $R"),
    ("anwar_cpu2", "dc2_r51_w4_ex_lgb_2tick", r"early_trees_p1\early_trees_p1_v2.zip", "cb37200b313b8d75224485c06d4a1958a9099dbb3f38385706711b855db5f895", "", 7200, 2,
     f"$V run.py --arm EX-LGB --data {D} --out $R"),
    ("anwar_cpu2", "dc2_r51_w4_ex_xgb_2tick", r"early_trees_p1\early_trees_p1_v2.zip", "cb37200b313b8d75224485c06d4a1958a9099dbb3f38385706711b855db5f895", "", 7200, 2,
     f"$V run.py --arm EX-XGB --data {D} --out $R"),
    ("anwar_cpu2", "dc2_r51_w4_l_original_2tick", r"l_original_2tick_v2\l_two_tick_v2.zip", "4aa33e3462e7e1cb9fa2c31288c411359626fc2d430183904cc6c2d92daff916", PYL, 5400, 2,
     f"$V -B /content/w4zip/l_two_tick_v2.zip --data {D} --out $R"),
]


def command(name, zname, sha, pins, limit, run, bundle_dir):
    out = f"/content/out_{name}"
    venv = f"/content/venv_{name}"
    env = (f"[ -x {venv}/bin/python ] || uv venv -q --python 3.12 {venv}\n"
           f"uv pip install -q --python {venv}/bin/python {pins}\nV={venv}/bin/python") if pins else "V=python3"
    peak = ("import resource,subprocess,sys; r=subprocess.call(sys.argv[1:]); print('[peak] largest_process_rss_gib=%.2f' "
            "% (resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1048576), flush=True); sys.exit(r)")
    return f"""(
O={out}; R=$O/result; T0=$(date +%s)
date -u +"[time] start %FT%TZ"
[ -d $R ] && mv $R $R.old.$T0
echo {PACK} | base64 -d > $O/pack.py
mkdir -p /content/w4zip && cp {bundle_dir}/{zname} /content/w4zip/
echo "{sha}  /content/w4zip/{zname}" | sha256sum -c - || exit 91
{env}
$V -c "import sys,platform; print('[python]', sys.version, platform.machine())" || exit 92
python3 $O/pack.py loop $O &
L=$!
rc=0
python3 -c "{peak}" timeout {limit}s {run} || rc=$?
kill $L 2>/dev/null
python3 $O/pack.py final $O $rc $T0 || exit 93
date -u +"[time] end %FT%TZ"
exit 0
)"""


def main():
    sys.path.insert(0, str(R / "scripts"))
    import run_x5_overnight_queue as q
    for queue, name, rel, sha, pins, limit, threads, run in JOBS:
        z = SRC / rel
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
            "custom_cmd": command(name, z.name, sha, pins, limit, run, q.REMOTE_BUNDLE_DIR),
            "extra_downloads": ["job_status.json"], "checkpoint_export": f"/content/out_{name}/ck",
            "reply_thread": THREAD, "status": "pending", "attempts": 0})
        q._save_queue_atomic(path, data)
        print("queued", queue, name)


if __name__ == "__main__":
    main()
