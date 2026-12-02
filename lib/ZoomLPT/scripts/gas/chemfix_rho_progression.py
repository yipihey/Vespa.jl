#!/usr/bin/env python3
# chemfix_rho_progression.py OUT.jpg PROFDIR... -- 4-panel progression of rho_gas, rho_DM, rho_DM/rho_gas, enclosed masses from chemfix_z22_profiles.py outputs (profile_peak.csv, marks_peak.npy). Dotted DM where <100 tier-0 particles enclosed.
import sys, re, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
out, dirs = sys.argv[1], sys.argv[2:]
runs = []
for d in dirs:
    D = np.genfromtxt(f"{d}/profile_peak.csv", delimiter=",", names=True, skip_header=1)
    z = float(re.search(r"z=([\d.]+)", open(f"{d}/profile_peak.csv").readline()).group(1))
    runs.append((D["nH"].max(), z, D, np.load(f"{d}/marks_peak.npy")[3]))
runs.sort(key=lambda t: t[0]); cm = plt.cm.viridis(np.linspace(0.0, 0.92, len(runs)))
fig, ax = plt.subplots(2, 2, figsize=(12.6, 9.6), dpi=100); ax = ax.ravel()
def lab(nh, z): return f"$n_H$={nh:.1e}, z={z:.2f}"
for (nh, z, D, dxm), c in zip(runs, cm):
    r = D["r_mid"]; rg = D["rho_gas"]; rd = D["rho_dm"]; ok = lambda y: y > 0
    ax[0].loglog(r[ok(rg)], rg[ok(rg)], color=c, lw=1.6, label=lab(nh, z))
    lo = D["N_t0_in"] < 100
    for m, ls in ((~lo | np.r_[False, ~lo[:-1]], "-"), (lo, ":")):
        y = np.where(m & ok(rd), rd, np.nan); ax[1].loglog(r, y, color=c, ls=ls, lw=1.6)
    ratio = np.where(ok(rg) & ok(rd), rd / np.where(rg > 0, rg, 1), np.nan)
    ax[2].loglog(r, ratio, color=c, lw=1.6)
    ax[3].loglog(r, np.where(D["Mgas_in"] > 0, D["Mgas_in"], np.nan), color=c, lw=1.6)
    ax[3].loglog(r, np.where(D["Mdm_in"] > 0, D["Mdm_in"], np.nan), color=c, lw=1.6, ls="--")
    for a in ax: a.plot([dxm], [0], marker="|", ms=9, mew=2, color=c, transform=a.get_xaxis_transform(), clip_on=False)
tt = ["gas density", "DM density (dotted: <100 tier-0 particles enclosed)", r"$\rho_{DM}/\rho_{gas}$", "enclosed mass (solid gas, dashed DM)"]
yl = [r"$\rho_{gas}$ [M$_\odot$ pc$^{-3}$]", r"$\rho_{DM}$ [M$_\odot$ pc$^{-3}$]", r"$\rho_{DM}/\rho_{gas}$", r"$M(<r)$ [M$_\odot$]"]
for a, t, y in zip(ax, tt, yl):
    a.set_xlim(0.01, 300); a.set_xlabel("r [proper pc]"); a.set_ylabel(y); a.set_title(t, fontsize=10); a.grid(alpha=0.2, which="both")
ax[0].set_ylim(1e-3, None); ax[1].set_ylim(1e-3, None); ax[0].legend(fontsize=8, frameon=False, loc="upper right")
fig.suptitle("L28e: profiles about the gas density peak (ticks on x axis: finest cell size)", fontsize=11)
fig.tight_layout(); fig.savefig(out, pil_kwargs={"quality": 92})
