import csv, re, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
here = "/home/tabel/Projects/Vespa.jl/reports/zoomlpt/"
d = {}
for r in csv.DictReader(open(here + "lmax_curves.csv")):
    d.setdefault((r['case'], float(r['rho'])), {})[int(r['L'])] = float(r['err'])
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
cases = [("a_pointmass_V1", "(a) point mass, V = 4πd³/3"), ("b_clumpy", "(b) clumpy far zone, 1e5 elements"), ("c_jittered", "(c) jittered uniform shell")]
cols = plt.cm.viridis(np.linspace(0, 0.9, 9))
for a, (c, t) in zip(ax, cases):
    for k, rho in enumerate(sorted({r for (cc, r) in d if cc == c})):
        e = d[(c, rho)]; L = sorted(e); a.semilogy(L, [max(e[l], 1e-16) for l in L], color=cols[k], label=f"{rho:.2f}")
    a.axhline(1e-3, color="r", ls="--", lw=1); a.set_title(t, fontsize=9); a.set_xlabel("l_max"); a.set_ylim(1e-8, 10)
ax[0].set_ylabel("max |Δg| / (R_N/3)"); ax[2].legend(title="R_N/d_min", fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(here + "T0_lmax_curves.png", dpi=130)

rows = []
for ln in open(sys.argv[1] if len(sys.argv) > 1 else "/zpool/nvme/data/tabel_scratch/zoomlpt/wpA/tt.out"):
    if re.match(r"\| \d+ \|", ln): rows.append([float(x) for x in ln.strip().strip("|").split("|")])
A = np.array(rows); N = A[:, 0]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
names = ["Cheb in D", "Cheb in ln D", "Cubic in D", "Cubic in ln D"]
for j in range(4):
    ax[0].semilogy(N, A[:, 1 + j], "o-", label=names[j]); ax[1].semilogy(N, A[:, 5 + j], "o-", label=names[j])
for a, t in zip(ax, ["a_lm, l=1..20 (per-l block)", "g at |x| = 0.8 R_S"]):
    a.set_title(t, fontsize=9); a.set_xlabel("number of nodes N"); a.set_ylim(1e-15, 1)
ax[0].set_ylabel("max relative interpolation error"); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(here + "T0_timetable_err.png", dpi=130)

# effective mass M_eff for rule err = M (L+2) rho^(L-1)/(1-rho)
for c in ("a_pointmass_V1", "b_clumpy", "c_jittered"):
    ms = []
    for rho in sorted({r for (cc, r) in d if cc == c}):
        e = d[(c, rho)]
        for L in range(6, 80):
            if 1e-9 < e[L] < 1e-3 and L > 8:
                ms.append(e[L] * (1 - rho) / ((L + 2) * rho ** (L - 1)))
    print(c, "M_eff median %.3g  range %.3g..%.3g" % (np.median(ms), min(ms), max(ms)) if ms else "none")
