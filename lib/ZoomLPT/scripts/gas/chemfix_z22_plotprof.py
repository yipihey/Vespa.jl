#!/usr/bin/env python3
# chemfix_z22_plotprof.py DIR LABEL OUT.jpg -- 3x4 panel figure of DIR/profile_LABEL.csv (+ tcool_LABEL.csv from chemfix_z22_tcool.jl); 1 and 10 m_DM enclosed-gas radii marked (vertical lines),
# radii below 1 finest cell (dxmin) are shaded (not resolved).  x_e is not stored in the snapshots and is therefore not shown.
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
d, lab, out = sys.argv[1:4]; hd = open(f"{d}/profile_{lab}.csv").readline(); a = np.genfromtxt(f"{d}/profile_{lab}.csv", delimiter=",", names=True, skip_header=1)
tc = np.genfromtxt(f"{d}/tcool_{lab}.csv", delimiter=",", names=True); r1, r10, mdm, dxm = np.load(f"{d}/marks_{lab}.npy"); r = a["r_mid"]; ok = a["ncell"] > 0
fig, ax = plt.subplots(3, 4, figsize=(12.8, 9.4), dpi=100, sharex=True); ax = ax.ravel()
def pl(i, y, yl, log=True, extra=None):
    k = ok & np.isfinite(y) & ((y > 0) if log else True); ax[i].plot(r[k], y[k], "k-")
    ax[i].set_xscale("log"); ax[i].set_ylabel(yl, fontsize=8); ax[i].axvspan(1e-3, dxm, color="0.85")
    if log: ax[i].set_yscale("log")
    for rr, c in ((r1, "C3"), (r10, "C0")): ax[i].axvline(rr, color=c, ls="--", lw=1)
    if extra: extra(ax[i])
pl(0, a["nH"], r"$n_H$ (mass-wtd) [cm$^{-3}$]"); pl(1, a["T"], "T (mass-wtd) [K]"); pl(2, a["xH2"], r"$x_{H_2}$ (mass frac.)"); pl(3, a["xHD"], r"$x_{HD}$ (mass frac.)")
def two(ax_): 
    k = a["rho_dm"] > 0; ax_.plot(r[k], a["rho_dm"][k], "C1-", label="DM"); ax_.legend(fontsize=7)
pl(4, a["rho_gas"], r"$\rho$ [M$_\odot$ pc$^{-3}$]", extra=two); ax[4].lines[0].set_label("gas")
def two2(ax_):
    k = a["Mdm_in"] > 0; ax_.plot(r[k], a["Mdm_in"][k], "C1-", label="DM"); ax_.legend(fontsize=7)
pl(5, a["Mgas_in"], r"enclosed mass [M$_\odot$]", extra=two2)
pl(6, a["Mgas_in_mDM"], r"$M_{gas}(<r)/m_{DM}$"); ax[6].axhline(1, color="C3", ls=":"); ax[6].axhline(10, color="C0", ls=":")
pl(7, a["N_t0_in"], "tier-0 DM particles enclosed")
pl(8, a["Mgas_over_MBE"], r"$M_{gas}/M_{BE}(r)$ (shell $T,\rho$)"); ax[8].axhline(1, color="0.5", ls=":")
pl(9, np.interp(r, tc["r_mid"][np.isfinite(tc["tcool_over_tff"])], tc["tcool_over_tff"][np.isfinite(tc["tcool_over_tff"])]), r"$t_{cool}/t_{ff}$ (x$_e$=2.2e-4 assumed)"); ax[9].axhline(1, color="0.5", ls=":")
def vv(ax_):
    k = ok; ax_.plot(r[k], a["vcirc"][k], "C2-", label=r"$v_{circ}$"); ax_.plot(r[k], a["vrot"][k], "C4-", label=r"$v_{rot}$"); ax_.legend(fontsize=7)
pl(10, a["vr"], "v [km/s]", log=False, extra=vv); ax[10].lines[0].set_label(r"$v_r$ (+out)"); ax[10].legend(fontsize=7); ax[10].set_yscale("symlog", linthresh=0.3)
def two3(ax_): k = np.isfinite(a["dxmean_pc"]) & ok; ax_.plot(r[k], a["dxmean_pc"][k], "C1-", label="mean"); ax_.plot(r, r, "0.6", ls=":", label="dx=r"); ax_.legend(fontsize=7)
pl(11, a["dxmin_pc"], "finest cell size in shell [pc]", extra=two3)
for i in (8, 9, 10, 11): ax[i].set_xlabel("r [pc proper]", fontsize=8)
for x_ in ax: x_.tick_params(labelsize=7); x_.set_xlim(1e-2, r.max() * 1.2)
fig.suptitle(f"C5 z=22 (snap z={hd.split()[1][2:]}), profiles about the {lab}; red/blue dashed: enclosed gas = 1 / 10 m_DM at {r1:.3g} / {r10:.3g} pc (m_DM={mdm:.1f} Msun); grey: r < finest cell {dxm:.3g} pc; x_e not stored", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(out + ".png", dpi=100); Image.open(out + ".png").convert("RGB").save(out, quality=90); import os; os.remove(out + ".png"); print("wrote", out)
