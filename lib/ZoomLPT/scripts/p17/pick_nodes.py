#!/usr/bin/env python3
"""IC-fast 3: pick the N least-loaded NUMA nodes (CPU busy fraction over 1 s from /proc/stat), never the excluded ones (default 6 = the GPU stage).
usage: pick_nodes.py N [exclude,list]  -> prints e.g. 7,8,9,10 (sorted)"""
import sys, time, glob, re
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
excl = {int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "6").split(",") if x}
def cpus(spec):
    out = []
    for part in spec.strip().split(","):
        if "-" in part: a, b = map(int, part.split("-")); out += range(a, b + 1)
        elif part: out.append(int(part))
    return out
nodes = {int(re.search(r"node(\d+)$", d).group(1)): cpus(open(d + "/cpulist").read()) for d in glob.glob("/sys/devices/system/node/node[0-9]*")}
def snap():
    s = {}
    for l in open("/proc/stat"):
        if l.startswith("cpu") and l[3].isdigit():
            f = l.split(); v = list(map(int, f[1:])); s[int(f[0][3:])] = (sum(v), v[3] + v[4])
    return s
a = snap(); time.sleep(1.0); b = snap()
busy = {}
for n, cl in nodes.items():
    tot = sum(b[c][0] - a[c][0] for c in cl if c in a); idle = sum(b[c][1] - a[c][1] for c in cl if c in a)
    busy[n] = 1 - idle / tot if tot > 0 else 1.0
cand = sorted((n for n in nodes if n not in excl), key=lambda n: (round(busy[n], 2), n))
print(",".join(map(str, sorted(cand[:N]))))
