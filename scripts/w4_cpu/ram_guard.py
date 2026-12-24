"""Stop a job when the RSS sum of its process tree is too high: ram_guard.py <text in the command line> <GiB>."""
import os, sys, time

import psutil

key, cap = sys.argv[1], float(sys.argv[2]) * 1024**3
seen, top, begin = False, 0, time.time()
while True:
    roots = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        cmd = p.info["cmdline"] or []
        if p.info["pid"] != os.getpid() and "python" in os.path.basename(cmd[0] if cmd else "") and any(c.endswith(key) for c in cmd[1:4]):
            roots.append(p)
    if not roots:
        if seen or time.time() - begin > 300:
            print("[ram_guard] end, peak_tree_rss_gib=%.2f" % (top / 1024**3), flush=True)
            break
        time.sleep(0.5)
        continue
    seen, tree, total = True, {}, 0
    for r in roots:
        try:
            tree.update({q.pid: q for q in [r] + r.children(recursive=True)})
        except psutil.Error:
            pass
    for q in tree.values():
        try:
            total += q.memory_info().rss
        except psutil.Error:
            pass
    top = max(top, total)
    if total > cap:
        print("[ram_guard] STOP: tree RSS %.2f GiB is above the limit" % (total / 1024**3), flush=True)
        for q in tree.values():
            try:
                q.kill()
            except psutil.Error:
                pass
    time.sleep(1)
