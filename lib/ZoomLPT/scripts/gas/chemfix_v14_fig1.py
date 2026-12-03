#!/usr/bin/env python3
# chemfix_v14_fig1.py [OUT.jpg] -- Figure 1 of section 20: radial profiles about the gas density peak of the 12 L28 snapshots (n_H,max 1e3 -> 1e9), one coloured curve per snapshot.  CPU only.
# Panels: rho_gas | rho_DM (dotted where < 100 DM particles enclosed) | M_gas, M_DM(<r) | T (+T_CMB) | x_H2, x_HD | v_rot/v_circ, -v_r/v_circ | rho_DM/rho_gas (+cosmic) | M_gas(<r)/M_BE | -v_r [km/s].
# Tick = finest cell of the snapshot.  L28g snapshots: gas curves only at r > 0.02 pc (Float32 block-origin bug).  Levels: P = AMR + 19.
import sys, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from chemfix_v14_common import *
out = sys.argv[1] if len(sys.argv) > 1 else V14 + "/L28_evolution_profiles.jpg"
cm = plt.get_cmap("viridis"); cols = [cm(0.02 + 0.9 * i / (len(SNAPS) - 1)) for i in range(len(SNAPS))]
fig, axs = plt.subplots(3, 3, figsize=(12.8, 10.6), sharex=True); ax = axs.ravel(); plt.rcParams.update({"font.size": 8})
RHO2NH = 6.77e-23 * XH / mH       # Msun/pc^3 -> n_H [cm^-3]
fbs = None
for (lab, nmax, zz, run, rtrust), col in zip(SNAPS, cols):
    R = profile(lab); S = shells(R); r = S["r"]; dxm = R["dxmin"]; fbc = (1 - R["fb"]) / R["fb"]
    gok = (r > 0.5 * dxm) & (r > rtrust); name = f"{pretty(nmax)}  z={zz:.3f}"
    mg = lambda y: np.where(gok, y, np.nan)
    def tick(a, y):         # finest-cell tick on the curve
        k = np.argmin(abs(r - dxm)); 
        if gok[k] and np.isfinite(y[k]) and y[k] > 0: a.plot([r[k]], [y[k]], marker="|", ms=9, mew=1.5, color=col)
    def line(a, y, **kw): a.plot(r, mg(y), color=col, lw=1.2, **kw); tick(a, mg(y))
    line(ax[0], S["rho_g"], label=name)
    rd = S["rho_d"].copy(); ok = S["Nenc"] >= 100; rd[S["Nsh"] == 0] = np.nan
    ax[1].plot(r, np.where(ok, rd, np.nan), color=col, lw=1.2); ax[1].plot(r, np.where(~ok | (np.arange(len(r)) == np.argmax(ok)), rd, np.nan), color=col, lw=1.0, ls=":")
    ax[2].plot(r, mg(S["Mg"]), color=col, lw=1.2); tick(ax[2], mg(S["Mg"])); ax[2].plot(r, np.where(S["Md"] > 0, S["Md"], np.nan), color=col, lw=1.0, ls="--")
    line(ax[3], R["T"]); line(ax[4], R["x2"]); ax[4].plot(r, mg(R["xhd"]), color=col, lw=1.0, ls="--")
    vc = np.sqrt(G * (S["Mg"] + S["Md"]) / r)
    line(ax[5], R["vrot"] / vc); ax[5].plot(r, mg(np.where(-R["vr"] > 0, -R["vr"] / vc, np.nan)), color=col, lw=1.0, ls="--")
    rat = S["rho_d"] / S["rho_g"]; rat[(S["Nsh"] == 0)] = np.nan; ax[6].plot(r, np.where(ok, mg(rat), np.nan), color=col, lw=1.2); ax[6].plot(r, np.where(~ok, mg(rat), np.nan), color=col, lw=1.0, ls=":"); tick(ax[6], mg(rat))
    rho_cgs = S["rho_g"] * 6.77e-23; MBE = 1.18 * (R["cs"] * 1e5)**3 / (Gc**1.5 * np.sqrt(rho_cgs)) / Msun; line(ax[7], S["Mg"] / MBE)
    ax[8].plot(r, mg(np.where(-R["vr"] > 0, -R["vr"], np.nan)), color=col, lw=1.2); tick(ax[8], mg(np.where(-R["vr"] > 0, -R["vr"], np.nan)))
    fbs = fbc; Tcmb = 2.725 * (1 + zz)
ax[3].axhline(Tcmb, color="k", lw=0.8, ls="-.", alpha=0.6); ax[3].text(0.12, Tcmb * 0.8, "T_CMB(z) = 62 K", fontsize=7)
ax[6].axhline(fbs, color="k", lw=0.8, ls="-.", alpha=0.6); ax[6].text(2e-1, fbs * 0.72, f"cosmic (1-f_b)/f_b = {fbs:.2f}", fontsize=7)
ax[7].axhline(1, color="k", lw=0.8, ls="-.", alpha=0.6); ax[5].axhline(1, color="k", lw=0.5, ls=":", alpha=0.4)
for a in (ax[1], ax[2], ax[6]): a.axvline(0.0154, color="0.5", lw=0.6, ls=":")      # DM deposit cell P36 (AMR 17)
ax[1].text(0.0165, 0.04, "P36 cell\n0.0154 pc", transform=ax[1].get_xaxis_transform(), fontsize=6.5, color="0.35", va="bottom")
ttl = ["$\\rho_{gas}$ [M$_\\odot$ pc$^{-3}$]", "$\\rho_{DM}$ [M$_\\odot$ pc$^{-3}$]  (dotted: < 100 DM enclosed)", "M(<r) [M$_\\odot$]: gas solid, DM dashed", "T [K]  (mass-weighted)", "x$_{H2}$ solid, x$_{HD}$ dashed (mass fractions)", "$v_{rot}/v_{circ}$ solid, $-v_r/v_{circ}$ dashed", "$\\rho_{DM}/\\rho_{gas}$", "$M_{gas}(<r)/M_{BE}$ (shell $\\rho$, T)", "infall speed $-v_r$ [km/s]"]
for a, t in zip(ax, ttl): a.set_title(t, fontsize=8.5); a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e-3, 300); a.grid(alpha=0.2, which="major"); a.tick_params(labelsize=7.5)
sec = ax[0].secondary_yaxis("right", functions=(lambda y: y * RHO2NH, lambda y: y / RHO2NH)); sec.set_ylabel("n$_H$ [cm$^{-3}$]", fontsize=7.5); sec.tick_params(labelsize=7)
ax[3].set_ylim(30, 4000); ax[5].set_ylim(1e-3, 3); ax[0].set_ylim(1e-3, None); ax[1].set_ylim(1e1, 3e6 * 1e1)
for a in axs[2]: a.set_xlabel("r  [pc proper]")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=6, fontsize=8, frameon=False, title="n$_{H,max}$ [cm$^{-3}$] and z of each snapshot;  '|' = finest cell (AMR 22-25 = P41-P44);  L28g (3e5-3e6) gas curves cut at 0.02 pc", title_fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(out, dpi=100, pil_kwargs={"quality": 90}); print("wrote", out)
