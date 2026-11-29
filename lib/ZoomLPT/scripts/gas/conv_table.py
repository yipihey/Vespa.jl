# conv_table.py <metrics_dir> run1 run2 ...  -- interpolate the conv_analyze.jl metrics of each run (log-linear in n_H,max between its snapshots) to matched n_H,max = 1e4, 1e5, 1e6; print a markdown table.
import sys, csv, numpy as np
D = sys.argv[1]; runs = sys.argv[2:]
cols = ["z","T_core","xH2_core","xHD_core","M_B","M_over_MBE","lamJdx_core","vbulk1","vmean1","vbulk4","rho10"]
def load(r):
    rows = list(csv.DictReader(open(f"{D}/{r}_metrics.csv")))
    rows = [x for x in rows if x["file"].endswith(".jls")]
    rows.sort(key=lambda x: float(x["nHmax"])); return rows
print("| run | n_H | " + " | ".join(cols) + " |"); print("|" + "---|" * (len(cols) + 2))
for r in runs:
    rows = load(r); nh = np.log10([float(x["nHmax"]) for x in rows])
    for tgt in (4, 5, 6):
        if tgt > nh.max() or tgt < nh.min(): print(f"| {r} | 1e{tgt} | n/a |"); continue
        vals = []
        for c in cols:
            y = np.array([float(x[c]) for x in rows])
            ly = np.log10(y) if c not in ("z",) and (y > 0).all() else y
            v = np.interp(tgt, nh, ly); vals.append(v if c == "z" else 10 ** v if (y > 0).all() else v)
        print(f"| {r} | 1e{tgt} | " + " | ".join(("%.4f" % v if c == "z" else "%.3g" % v) for c, v in zip(cols, vals)) + " |")
