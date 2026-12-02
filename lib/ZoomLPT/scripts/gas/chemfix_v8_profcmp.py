#!/usr/bin/env python3
# chemfix_v8_profcmp.py OUT.jpg LABEL1 DIR1 LABEL2 DIR2 [LABEL3 DIR3 ...] -- overlay radial profiles of several runs (chemfix_z22_profiles.py CSVs profile_peak.csv; first run solid/thick, others dashed/dotted):
# n_H, T, x_H2, x_HD, enclosed gas (+DM, faint), M_gas/M_BE, v_r, v_rot, DM density (gas dashed grey is omitted; DM solid, open markers where fewer than 100 tier-0 particles are enclosed), N_t0(<r), v_circ.
# Prints for each run: smallest radius at which DM density is trusted and the radius where enclosed tier-0 count < 100 (and < 1000).  Radii proper pc about the density peak.
import sys, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
out = sys.argv[1]; runs = list(zip(sys.argv[2::2], sys.argv[3::2]))
ld = lambda d: np.genfromtxt(f"{d}/profile_peak.csv", delimiter=",", names=True, skip_header=1)
D = [(lab, ld(d)) for lab, d in runs]; sty = [("-", "C0", 1.8), ("--", "C3", 1.4), (":", "C2", 1.6), ("-.", "C1", 1.2)]
fig, ax = plt.subplots(3, 4, figsize=(12.8, 9.4), dpi=100); ax = ax.ravel()
def pl(i, key, yl, log=True, sym=False):
    for (lab, a), (ls, c, lw) in zip(D, sty):
        r = a["r_mid"]; y = a[key]; k = (a["ncell"] > 0) & np.isfinite(y) & ((y > 0) if log else True)
        ax[i].plot(r[k], y[k], ls, color=c, lw=lw, label=lab)
    ax[i].set_xscale("log"); ax[i].set_ylabel(yl, fontsize=8)
    if log: ax[i].set_yscale("log")
    if sym: ax[i].set_yscale("symlog", linthresh=0.3)
pl(0, "nH", r"$n_H$ (mass-wtd) [cm$^{-3}$]"); pl(1, "T", "T (mass-wtd) [K]"); pl(2, "xH2", r"$x_{H_2}$"); pl(3, "xHD", r"$x_{HD}$")
ax[3].axhspan(1e-8, 1e-7, color="0.85", zorder=0); ax[3].text(0.02, 0.03, "grey: critical $x_{HD}$ 1e-8..1e-7", transform=ax[3].transAxes, fontsize=6)
for (lab, a), (ls, c, lw) in zip(D, sty):
    r = a["r_mid"]; k = a["Mdm_in"] > 0
    ax[4].plot(r, a["Mgas_in"], ls, color=c, lw=lw, label=lab + " gas"); ax[4].plot(r[k], a["Mdm_in"][k], ls, color=c, alpha=0.45, lw=lw + 1.2)
ax[4].set_xscale("log"); ax[4].set_yscale("log"); ax[4].set_ylabel(r"enclosed gas (dark) / DM (faint) [M$_\odot$]", fontsize=8)
pl(5, "Mgas_over_MBE", r"$M_{gas}/M_{BE}$"); ax[5].axhline(1, color="0.5", ls=":")
pl(6, "vr", r"$v_r$ [km/s] (+out)", log=False, sym=True); pl(7, "vrot", r"$v_{rot}$ [km/s]")
for (lab, a), (ls, c, lw) in zip(D, sty):   # DM density
    r = a["r_mid"]; k = (a["rho_dm"] > 0); good = k & (a["N_t0_in"] >= 100)
    ax[8].plot(r[k], a["rho_dm"][k], ls, color=c, lw=lw, alpha=0.35); ax[8].plot(r[good], a["rho_dm"][good], ls, color=c, lw=lw, label=lab)
    j = np.where(a["N_t0_in"] >= 100)[0]; j1 = np.where(a["N_t0_in"] >= 1000)[0]
    rs = a["r_hi"][j[0]] if len(j) else np.nan; rs1 = a["r_hi"][j1[0]] if len(j1) else np.nan
    fin = r[k][0] if k.any() else np.nan; mp = a["Mdm_in"][a["N_t0_in"] > 0]
    print(f"{lab}: DM density first non-empty shell r={fin:.3g} pc; enclosed tier-0 N(<r)>=100 from r={rs:.3g} pc, >=1000 from r={rs1:.3g} pc; N_t0(<1 pc)={np.interp(1.0, a['r_hi'], a['N_t0_in']):.3g}  N_t0(<10 pc)={np.interp(10.0, a['r_hi'], a['N_t0_in']):.3g}")
ax[8].set_xscale("log"); ax[8].set_yscale("log"); ax[8].set_ylabel(r"$\rho_{DM}$ (shell, all tiers) [M$_\odot$ pc$^{-3}$]" + "\nfaint: <100 particles enclosed", fontsize=7)
pl(9, "N_t0_in", r"$N_{tier0}(<r)$"); ax[9].axhline(100, color="0.5", ls=":"); pl(10, "vcirc", r"$v_{circ}$ [km/s]"); pl(11, "ncell", "cells per shell")
for i in range(12):
    ax[i].tick_params(labelsize=7); ax[i].set_xlabel("r [pc proper]", fontsize=8); ax[i].set_xlim(1e-2, 1e3)
    for (lab, a), (ls, c, lw) in zip(D, sty): ax[i].axvline(np.nanmin(a["dxmin_pc"]), color=c, ls=":", lw=0.7)
ax[0].legend(fontsize=7); fig.suptitle("profiles about the density peak; dotted verticals = finest cell of each run", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(out + ".png"); Image.open(out + ".png").convert("RGB").save(out, quality=90); os.remove(out + ".png"); print("wrote", out)
