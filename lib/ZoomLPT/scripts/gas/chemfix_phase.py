#!/usr/bin/env python3
# chemfix_phase.py OUT.jpg -- phase track (T, x_H2 of the densest cell, and z) vs n_H,max for the chemistry-fix run, the old-chemistry control and the historical J64 run (steps.csv of each).
import sys, csv, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
W = "/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3"
runs = [("OLD chem (control, same code)", f"{W}/chemfix/Cold/Cold/steps.csv", "C0"), ("NEW chem", f"{W}/chemfix/C/C/steps.csv", "C3"), ("old pipeline s2_j64f450 (restart z=22)", f"{W}/s2_j64f450/s2_j64f450/steps.csv", "C1")]
def nbar(z): return 0.76 * (0.0488911 * 0.6766**2 * 1.8785e-29) * (1 + z)**3 / 1.6735e-24
fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.2), dpi=100); out = {}
for lab, fn, col in runs:
    rows = [r for r in csv.DictReader(open(fn)) if float(r["rhomax_over_mean"]) > 0]
    z = np.array([float(r["z"]) for r in rows]); nh = np.array([float(r["rhomax_over_mean"]) for r in rows]) * nbar(z)
    T = np.array([float(r["T_at_rhomax"]) for r in rows]); x = np.array([float(r["xH2_at_rhomax"]) for r in rows])
    ax[0].loglog(nh, T, color=col, lw=1.2, label=lab); ax[1].loglog(nh, x, color=col, lw=1.2); ax[2].semilogx(nh, z, color=col, lw=1.2)
    o = np.argsort(nh); out[lab] = {t: (np.interp(np.log10(t), np.log10(nh[o]), z[o]), np.interp(np.log10(t), np.log10(nh[o]), T[o]), np.interp(np.log10(t), np.log10(nh[o]), x[o])) for t in (1e2, 1e3, 1e4, 1e5, 1e6) if nh.max() >= t}
ax[0].set_xlabel(r"$n_{H,max}$ [cm$^{-3}$]"); ax[0].set_ylabel("T of the densest cell [K]"); ax[1].set_xlabel(r"$n_{H,max}$"); ax[1].set_ylabel(r"$x_{H_2}$ of the densest cell"); ax[2].set_xlabel(r"$n_{H,max}$"); ax[2].set_ylabel("z")
ax[0].legend(fontsize=7); [a.grid(alpha=0.2) for a in ax]; fig.tight_layout(); fig.savefig(sys.argv[1] + ".png")
Image.open(sys.argv[1] + ".png").convert("RGB").save(sys.argv[1], quality=88)
import os; os.remove(sys.argv[1] + ".png")
print("| n_H,max | " + " | ".join(f"{l.split(' (')[0]} z / T / x_H2" for l in out) + " |"); print("|---|" + "---|" * len(out))
for t in (1e2, 1e3, 1e4, 1e5, 1e6):
    print(f"| {t:g} | " + " | ".join((f"{o[t][0]:.3f} / {o[t][1]:.0f} / {o[t][2]:.2e}" if t in o else "-") for o in out.values()) + " |")
