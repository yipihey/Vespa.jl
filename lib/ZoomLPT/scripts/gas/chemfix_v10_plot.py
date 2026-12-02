#!/usr/bin/env python3
# chemfix_v10_plot.py CHEMFIXDIR OUTDIR -- figures for what supports the L28g core: profiles (v10/core_*.csv), energy budget (core_*.json), cooling (cool_*.csv), n_H,max(t) of L28e vs L28g from steps.csv.
# Needs core_{L28g,L28e}_{1e+06,3e+06}.csv/json and cool_*.csv from chemfix_v10_core.py.  Writes OUTDIR/{profiles,budget,cooling,collapse_rate}.jpg (<=1280 px) and prints the collapse-rate table.
import sys, os, json, csv, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
D, OUT = sys.argv[1:3]; V = f"{D}/v10"; runs = [("L28g_1e+06", "L28g 1e6", "C0", "-"), ("L28g_3e+06", "L28g 3e6", "C3", "-"), ("L28e_1e+06", "L28e 1e6", "C0", "--"), ("L28e_3e+06", "L28e 3e6", "C3", "--")]
ld = lambda p: np.genfromtxt(p, delimiter=",", comments="#"); core = {k: ld(f"{V}/core_{k}.csv") for k, *_ in runs}; cool = {k: ld(f"{V}/cool_{k}.csv") for k, *_ in runs}
js = {k: json.load(open(f"{V}/core_{k}.json")) for k, *_ in runs}
def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=100); im = Image.open(f"{OUT}/{name}.png").convert("RGB"); assert im.size[0] <= 1280; im.save(f"{OUT}/{name}.jpg", quality=90); os.remove(f"{OUT}/{name}.png"); print("wrote", name, im.size)
# columns in core csv: 0 r_lo 1 r_hi 2 r_mid 3 nH 4 T 5 Mg 6 Md 7 Mg/MBE 8 cs2/GM_r 9 j 10 vrot/vc 11 vr/vff 12 sig3D 13 sig1D/vc 14 vr 15 vrot 16 cs 17 vc 18 sigr 19 Tstd
fig, axs = plt.subplots(3, 4, figsize=(12.8, 9.0), dpi=100, gridspec_kw=dict(left=0.055, right=0.99, top=0.93, bottom=0.07, wspace=0.32, hspace=0.32))
pan = [(3, "n_H [cm$^{-3}$]", "log"), (4, "T [K]", "log"), (5, "M$_{gas}$(<r) [M$_\\odot$]", "log"), (6, "M$_{DM}$(<r) [M$_\\odot$]", "log"), (7, "M$_{gas}$ / M$_{BE}$ (shell)", "log"), (8, "c$_s^2$ / (G M$_{tot}$/r)", "log"),
       (10, "v$_{rot}$ / v$_{circ}$", "log"), (9, "j(r) [km/s pc]", "log"), (13, "$\\sigma_{1D,turb}$ / v$_{circ}$", "log"), (11, "v$_r$ / v$_{ff}$  (v$_{ff}$=$\\sqrt{2}$v$_{circ}$)", "lin"), (14, "<v$_r$> [km/s]", "lin"), (16, "c$_s$, v$_{circ}$ (dash) [km/s]", "log")]
for ax, (col, lab, sc) in zip(axs.flat, pan):
    for k, nm, c, ls in runs:
        a = core[k]; ax.plot(a[:, 2], a[:, col] if col != 14 else a[:, col], color=c, ls=ls, label=nm)
        if col == 16: ax.plot(a[:, 2], a[:, 17], color=c, ls=":", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log" if sc == "log" else "linear"); ax.set_xlabel("r [pc]", fontsize=8); ax.set_title(lab, fontsize=9); ax.tick_params(labelsize=7); ax.grid(alpha=0.2); ax.set_xlim(0.003, 20)
    if col == 4:
        for k, nm, c, ls in runs[:1]: ax.axhline(2.725 * (1 + js[k]["z"]), color="k", lw=0.8, ls=":"); ax.text(0.004, 2.725 * (1 + js[k]["z"]) * 1.05, "T$_{CMB}$", fontsize=7)
    if col in (7, 8, 10, 13): ax.axhline(1, color="k", lw=0.6, ls=":")
    if col == 11: ax.axhline(0, color="k", lw=0.6, ls=":"); ax.axhline(-1, color="k", lw=0.6, ls=":"); ax.set_ylim(-1.2, 0.3)
    if col == 8: ax.set_ylim(1e-3, 1e2)
    if col == 10 or col == 13: ax.set_ylim(1e-3, 3)
    if col == 7: ax.set_ylim(1e-6, 1e3)
axs[0, 0].legend(fontsize=7)
fig.suptitle("L28g vs L28e core profiles about the density peak (solid L28g, dashed L28e; blue = n_H,max 1e6, red = 3e6)", fontsize=10); save(fig, "profiles")
# ---- energy budget
fig, axs = plt.subplots(1, 3, figsize=(12.8, 4.4), dpi=100, gridspec_kw=dict(left=0.06, right=0.99, top=0.88, bottom=0.2, wspace=0.28))
keys = ["nH>10000", "nH>100000", "nH>1e+06"]; kn = {}
for k in js:
    for kk in js[k]:
        if kk.startswith("nH>"): kn.setdefault(float(kk[3:]), kk)
thr = sorted(kn)
for ax, t in zip(axs, thr):
    comps = [("virial_th", "thermal", "C1"), ("virial_rot", "rotation", "C2"), ("virial_tur", "turbulence", "C4"), ("virial_inf", "infall", "C5")]; x = np.arange(len(runs)); bot = np.zeros(len(runs))
    for ck, cn, cc in comps:
        v = np.array([js[r[0]].get(kn[t], {}).get(ck, np.nan) for r in runs]); ax.bar(x, v, bottom=bot, color=cc, label=cn); bot += np.nan_to_num(v)
    ax.axhline(1, color="k", lw=1, ls="--"); ax.set_xticks(x); ax.set_xticklabels([r[1] for r in runs], fontsize=8); ax.set_title(f"core n_H > {t:g}: 2K/|W| (spherical W, gas+DM)", fontsize=9); ax.set_ylabel("2K / |W|", fontsize=8)
    for i, r in enumerate(runs): ax.text(i, bot[i], f"{bot[i]:.2f}", ha="center", va="bottom", fontsize=8)
axs[0].legend(fontsize=7); save(fig, "budget")
# ---- cooling (cool csv cols: 0 lo 1 hi 2 rmid 3 nH 4 T 5 LamH2 6 LamHD 7 LamOth 8 LamAll 9 tcool/tff 10 xH2 11 xHD 12 eth/nH 13 tff 14 ntot/nH 15 Gam 16 tcomp)
fig, axs = plt.subplots(2, 3, figsize=(12.8, 7.2), dpi=100, gridspec_kw=dict(left=0.06, right=0.99, top=0.92, bottom=0.08, wspace=0.28, hspace=0.32))
for k, nm, c, ls in runs:
    a = cool[k]; r = a[:, 2]
    axs[0, 0].plot(r, a[:, 9], color=c, ls=ls, label=nm); axs[0, 1].plot(r, a[:, 4], color=c, ls=ls); axs[0, 2].plot(r, a[:, 11] / np.maximum(a[:, 10], 1e-30) * 1.0, color=c, ls=ls)
    axs[1, 0].plot(r, np.abs(a[:, 5]), color=c, ls=ls); axs[1, 1].plot(r, np.abs(a[:, 6]), color=c, ls=ls); axs[1, 2].plot(r, a[:, 16] / a[:, 13], color=c, ls=ls)
axs[0, 0].axhline(1, color="k", ls=":"); axs[0, 0].set_title("t$_{cool}$ / t$_{ff}$ (median per shell, gas density)", fontsize=9); axs[0, 0].legend(fontsize=7)
axs[0, 1].axhline(2.725 * (1 + js[runs[0][0]]["z"]), color="k", ls=":"); axs[0, 1].set_title("T [K] (dotted T$_{CMB}$)", fontsize=9); axs[0, 2].set_title("x$_{HD}$ / x$_{H2}$", fontsize=9)
axs[1, 0].set_title("$\\Lambda_{H2}$ per n$_H^2$ [erg cm$^3$/s], net cooling", fontsize=9); axs[1, 1].set_title("$\\Lambda_{HD}$ per n$_H^2$ [erg cm$^3$/s] (|.|)", fontsize=9); axs[1, 2].set_title("t$_{comp}$ / t$_{ff}$, t$_{comp}$ = 1/(-div v) (inf = no net compression)", fontsize=9)
for ax in axs.flat: ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.003, 3); ax.set_xlabel("r [pc]", fontsize=8); ax.tick_params(labelsize=7); ax.grid(alpha=0.2)
axs[0, 1].set_yscale("log"); save(fig, "cooling")
# ---- collapse rate from steps.csv
def steps(r):
    rows = list(csv.DictReader(open(f"{D}/{r}/{r}/steps.csv"))); z = np.array([float(x["z"]) for x in rows]); rm = np.array([float(x["rhomax_over_mean"]) for x in rows]); return z, rm
Om, h = 0.3084961, 0.6766; nHm0 = 0.002316665915141789; z0 = 22.02933363746346
def tcos(z):   # cosmic time [yr], flat LCDM + radiation (Omega_r h^2 = 4.15e-5)
    zz = np.logspace(np.log10(max(z, 1e-3)), 6, 4000); Orad = 4.15e-5 / h**2; E = np.sqrt(Om * (1 + zz)**3 + Orad * (1 + zz)**4 + (1 - Om - Orad)); f = 1 / ((1 + zz) * E); return abs(np.trapz(f, zz)) * 9.778e9 / h
fig, axs = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=100, gridspec_kw=dict(left=0.07, right=0.99, top=0.9, bottom=0.12, wspace=0.25)); tab = {}
for r, c in (("L28e", "C2"), ("L28g", "C3")):
    z, rm = steps(r); ok = rm > 0; z, rm = z[ok], rm[ok]; nh = rm * nHm0 * ((1 + z) / (1 + z0))**3; t = np.array([tcos(x) for x in z]) / 1e3   # kyr
    
    nr = np.maximum.accumulate(nh); tt = t - t[0]; axs[0].plot(tt, nr, "o-", color=c, ms=3, label=r)
    def t_at(n): return np.interp(np.log(n), np.log(nr), tt)
    tff_of = lambda n: np.sqrt(3 * np.pi / (32 * 6.674e-8 * n * 1.6735e-24 / 0.76)) / 3.156e10
    for n1, n2 in [(1e4, 1e5), (1e5, 1e6), (1e6, 3e6)]:
        if nr.max() >= n2: dt = t_at(n2) - t_at(n1); print(f"{r}: nHmax {n1:g}->{n2:g}: dt = {dt:.1f} kyr = {dt/tff_of(n1):.1f} t_ff(n1) (t_ff={tff_of(n1):.1f} kyr, t_ff(n2)={tff_of(n2):.1f})")
    ng = np.logspace(np.log10(max(nr[0], 2e4)), np.log10(nr.max()), 40); tau = np.gradient(t_at(ng), np.log(ng)); axs[1].plot(ng, tau / tff_of(ng), "-", color=c, label=r)
    print(r, "z", z[0], "->", z[-1], "nHmax", nh[0], "->", nh[-1], "elapsed kyr", t[-1] - t[0])
axs[0].set_yscale("log"); axs[0].set_xlabel("t - t(z=22.059) [kyr]"); axs[0].set_ylabel("n_H,max [cm$^{-3}$] (steps.csv)"); axs[0].legend(); axs[0].grid(alpha=0.3); axs[0].set_title("n_H,max(t): L28e vs L28g (from L28d z=22.06)", fontsize=9)
axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlabel("n_H,max"); axs[1].set_ylabel("e-fold time of n_H,max / t_ff(n_H,max)"); axs[1].grid(alpha=0.3); axs[1].legend(); axs[1].axhline(1, color="k", ls=":"); axs[1].set_title("collapse-rate slowness: tau / t_ff", fontsize=9)
save(fig, "collapse_rate")
