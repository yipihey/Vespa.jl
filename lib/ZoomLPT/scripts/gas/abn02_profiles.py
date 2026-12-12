#!/usr/bin/env python3
# abn02_profiles.py <prof_dir> <out_prefix> -- ABN02 Fig.2-style radial profiles from core_profiles.jl "__peak.csv" files (one curve per snapshot).
import sys, glob, re, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.integrate import quad
pdir, outp = sys.argv[1], sys.argv[2]
Om, h = 0.3085, 0.6766; H0 = 100 * h * 1.0227e-12   # 1/yr per (km/s/Mpc): 1 km/s/Mpc = 1.0227e-12 /yr
Hz = lambda z: H0 * np.sqrt(Om * (1 + z) ** 3 + 1 - Om)
tz = lambda z1, z2: quad(lambda z: 1 / ((1 + z) * Hz(z)), z1, z2, epsabs=1e-3, epsrel=1e-12)[0]   # yr between z1<z2 (flat LCDM, no radiation)
G = 6.674e-8; mH = 1.6735e-24; Msun = 1.989e33; kB = 1.380649e-16; pc = 3.0857e18
fs = sorted(glob.glob(pdir + "/*__snap_nH*__peak.csv"), key=lambda f: float(re.search(r"nH([0-9e+.]+)_z", f).group(1)))
D = []
for f in fs:
    hd = dict(t.split("=") for t in open(f).readline()[1:].split()); d = np.genfromtxt(f, delimiter=",", names=True, skip_header=1)
    D.append((float(hd["nHmax"]), float(hd["z"]), float(hd["dxmin_pc"]), d))
zf = D[-1][1]
cm = plt.cm.viridis_r if False else plt.cm.plasma
fig, ax = plt.subplots(3, 2, figsize=(8.0, 9.6), sharex=True); axs = ax.ravel()
R200 = 178.3
summ = []
for i, (nHm, z, dxm, d) in enumerate(D):
    c = cm(0.9 * i / max(1, len(D) - 1)); dt = tz(zf, z) if z > zf else 0.0
    lab = rf"$n_{{\rm H,max}}=10^{{{np.log10(nHm):.1f}}}$, $-${dt:,.0f} yr" if dt > 0 else rf"$n_{{\rm H,max}}=10^{{{np.log10(nHm):.1f}}}$, final"
    r = d["r_mid"]; m = (r > 2 * dxm) & (d["Mgas_in"] > 0)
    nH = d["nH"]; T = d["T"]; cs = d["cs"]; rho = nH * mH / 0.76
    MBE = 1.18 * (cs * 1e5) ** 3 / (G ** 1.5 * np.sqrt(rho)) / Msun
    kw = dict(color=c, lw=1.3, label=lab)
    axs[0].loglog(r[m], nH[m], **kw)
    axs[1].loglog(r[m], d["Mgas_in"][m], **kw); md = m & (d["Mdm_in"] > 10 * 0.0484)      # DM shown only where >10 particles are enclosed
    if i in (0, len(D) - 1) and md.any(): axs[1].loglog(r[md], d["Mdm_in"][md], color=c, lw=0.9, ls="--")
    axs[2].loglog(r[m], T[m], **kw)
    axs[3].loglog(r[m], d["xH2"][m], **kw)
    axs[4].semilogx(r[m], d["vr"][m], **kw)
    if i in (0, len(D) - 1): axs[4].semilogx(r[m], -cs[m], color=c, lw=0.9, ls=":")
    axs[5].loglog(r[m], (d["Mgas_in"] / MBE)[m], **kw)
    j = np.where(m)[0][0] if m.any() else 0
    summ.append((nHm, dt, r[j], nH[j], T[j], d["xH2"][j], d["vr"][j], cs[j], d["Mgas_in"][m][-1] if False else d["Mgas_in"][np.where(m)[0][0]]))
tl = ["A", "B", "C", "D", "E", "F"]
yl = [r"$n_{\rm H}$ [cm$^{-3}$]", r"$M_{\rm enc}$ [M$_\odot$]", r"$T$ [K]", r"$x_{\rm H_2}$", r"$v_r$ [km s$^{-1}$]", r"$M_{\rm gas,enc}/M_{\rm BE}$"]
for a, t, y in zip(axs, tl, yl):
    a.set_ylabel(y); a.text(0.04, 0.93, t, transform=a.transAxes, fontsize=13, fontweight="bold", va="top")
    a.axvline(R200, color="0.5", lw=0.7, ls="-.", zorder=0); a.set_xlim(1e-4 * 0.8, 1e3); a.grid(alpha=0.2, which="major")
axs[0].set_ylim(1e-1, 1e11)
axs[4].axhline(0, color="k", lw=0.4); axs[4].set_ylim(-3.5, 1.5)
axs[5].axhline(1, color="k", lw=0.5, ls=":"); axs[5].set_ylim(1e-4, 1e3)
axs[0].text(R200 * 0.85, 3e10, r"$R_{200}$", rotation=90, fontsize=8, color="0.35", ha="right", va="top")
axs[1].plot([], [], color="0.3", ls="--", lw=0.8, label="dark matter (particles; first, last)"); axs[1].plot([], [], color="0.3", label="gas")
axs[4].plot([], [], color="0.3", ls=":", lw=0.9, label=r"$-c_s$ (first, last)")
axs[4].legend(handles=axs[4].lines[-1:], fontsize=7, loc="lower left", frameon=False); axs[1].legend(handles=axs[1].lines[-2:], fontsize=7, loc="lower right", frameon=False)
for a in axs[4:]: a.set_xlabel("radius [pc, proper]")
for k in (0, 1):
    s = axs[k].secondary_xaxis("top", functions=(lambda x: x * 206265.0, lambda x: x / 206265.0)); s.set_xlabel("radius [AU]", fontsize=9); s.tick_params(labelsize=8)
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.995), columnspacing=1.0, handlelength=1.6)
fig.subplots_adjust(left=0.10, right=0.975, bottom=0.05, top=0.885, hspace=0.08, wspace=0.34)
fig.savefig(outp + ".png", dpi=200); fig.savefig(outp + ".pdf")
np.savetxt(outp + "_summary.txt", np.array(summ), header="nHmax  dt_before_final_yr  r_innermost_pc  nH  T  xH2  vr_kms  cs_kms  Mgas_enc_innermost", fmt="%.4e")
print(open(outp + "_summary.txt").read())
