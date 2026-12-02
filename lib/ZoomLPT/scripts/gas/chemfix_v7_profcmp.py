#!/usr/bin/env python3
# chemfix_v7_profcmp.py OUT.jpg LABEL_A DIR_A LABEL_B DIR_B -- side-by-side radial profiles (A solid, B dashed) from chemfix_z22_profiles.py CSVs profile_peak.csv in DIR_A / DIR_B:
# n_H, T, x_H2, gas + DM enclosed mass, M_gas/M_BE, v_r, v_rot (+ v_circ).  Radii in pc proper about the density peak.  Grey bands = below the finest cell of the run.
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
out, la, da, lb, db = sys.argv[1:6]
def ld(d): return np.genfromtxt(f"{d}/profile_peak.csv", delimiter=",", names=True, skip_header=1)
A, B = ld(da), ld(db); fig, ax = plt.subplots(2, 4, figsize=(15, 7.2), dpi=100); ax = ax.ravel()
def pl(i, key, yl, log=True, sym=False):
    for a, lab, ls, c in ((A, la, "-", "C0"), (B, lb, "--", "C3")):
        r = a["r_mid"]; y = a[key]; k = (a["ncell"] > 0) & np.isfinite(y) & ((y > 0) if log else True)
        ax[i].plot(r[k], y[k], ls, color=c, label=lab)
    ax[i].set_xscale("log"); ax[i].set_ylabel(yl, fontsize=9)
    if log: ax[i].set_yscale("log")
    if sym: ax[i].set_yscale("symlog", linthresh=0.3)
    ax[i].set_xlim(1e-2, 1e3)
pl(0, "nH", r"$n_H$ (mass-wtd) [cm$^{-3}$]"); pl(1, "T", "T (mass-wtd) [K]"); pl(2, "xH2", r"$x_{H_2}$")
for lab, a, ls, c in ((la, A, "-", "C0"), (lb, B, "--", "C3")):
    r = a["r_mid"]; k = a["Mdm_in"] > 0
    ax[3].plot(r, a["Mgas_in"], ls, color=c, label=lab + " gas"); ax[3].plot(r[k], a["Mdm_in"][k], ls, color=c, alpha=0.5, lw=2.5, label=lab + " DM")
ax[3].set_xscale("log"); ax[3].set_yscale("log"); ax[3].set_ylabel(r"enclosed mass [M$_\odot$]", fontsize=9); ax[3].set_xlim(1e-2, 1e3); ax[3].legend(fontsize=6)
pl(4, "Mgas_over_MBE", r"$M_{gas}/M_{BE}$ (shell $T,\rho$)"); ax[4].axhline(1, color="0.5", ls=":")
pl(5, "vr", r"$v_r$ [km/s] (+out)", log=False, sym=True); pl(6, "vrot", r"$v_{rot}$ [km/s]")
pl(7, "vcirc", r"$v_{circ}$ [km/s]")
for i in range(8):
    ax[i].tick_params(labelsize=7); ax[i].set_xlabel("r [pc proper]", fontsize=8)
    for a, c in ((A, "C0"), (B, "C3")): ax[i].axvline(np.nanmin(a["dxmin_pc"]), color=c, ls=":", lw=0.8)
ax[0].legend(fontsize=8); fig.suptitle(f"{la} (solid) vs {lb} (dashed): profiles about the density peak; dotted verticals = finest cell", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(out + ".png"); Image.open(out + ".png").convert("RGB").save(out, quality=90); import os; os.remove(out + ".png"); print("wrote", out)
