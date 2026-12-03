#!/usr/bin/env python3
# chemfix_v13_plot.py OUTDIR -- figures + markdown summary table for section 19 from the chemfix_v13_core.py products (summary_*.json, core_*.csv, nbin_*.csv).
# Writes OUTDIR/img/{thermal,channels,profiles,budget}.jpg (<=1280 px) and prints the per-snapshot table.  CPU only.
import sys, os, json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from chemfix_v13_common import *
V = sys.argv[1]; labs = ["5e+06", "1e+07", "3e+07", "1e+08", "3e+08", "1e+09"]; Rr = {l: json.load(open(f"{V}/summary_{l}.json")) for l in labs}
ld = lambda p: np.genfromtxt(p, delimiter=",", comments="#"); core = {l: ld(f"{V}/core_{l}.csv") for l in labs}; nb = {l: ld(f"{V}/nbin_{l}.csv") for l in labs}; cm = plt.get_cmap("viridis"); col = {l: cm(i / 5.5) for i, l in enumerate(labs)}
def save(fig, name):
    p = f"{V}/img/{name}"; fig.savefig(p + ".png", dpi=100); im = Image.open(p + ".png").convert("RGB"); assert im.size[0] <= 1280; im.save(p + ".jpg", quality=90); os.remove(p + ".png"); print("wrote", name, im.size)
def style(fig):
    for a in fig.axes: a.tick_params(labelsize=8); a.grid(alpha=0.2)
# ---- thermal: T(n), xH2(n), xHD(n), t_cool/t_ff
fig, ax = plt.subplots(2, 2, figsize=(12.8, 8.2), dpi=100, gridspec_kw=dict(left=0.07, right=0.98, top=0.94, bottom=0.07, wspace=0.22, hspace=0.28))
for l in labs:
    a = nb[l]; ax[0, 0].plot(a[:, 0], a[:, 3], color=col[l], label=f"n_Hmax={Rr[l]['nHmax']:.1e}"); ax[0, 0].fill_between(a[:, 0], a[:, 16 + 1], a[:, 17 + 1], color=col[l], alpha=0.12)
    ax[0, 1].plot(a[:, 0], a[:, 5], color=col[l]); ax[1, 0].plot(a[:, 0], a[:, 6], color=col[l]); ax[1, 1].plot(a[:, 0], a[:, 15], color=col[l])
ax[0, 0].axhline(2.725 * 22.78, color="k", ls=":"); ax[0, 0].set_ylabel("T [K] (mass-weighted, band 16-84%)"); ax[0, 1].set_ylabel("x_H2 (mass fraction)"); ax[1, 0].set_ylabel("x_HD"); ax[1, 1].set_ylabel("median t_cool / t_ff"); ax[1, 1].axhline(1, color="k", ls=":")
for a_ in ax.flat: a_.set_xscale("log"); a_.set_xlabel("n_H [cm$^{-3}$]")
for a_ in ax[0, 1], ax[1, 0], ax[1, 1]: a_.set_yscale("log")
ax[1, 1].set_ylim(0.03, 100); ax[0, 0].legend(fontsize=7); fig.suptitle("L28h/i: temperature, molecules and cooling time of all gas within 3 pc, per n_H bin (x_e from a free-fall recombination model)", fontsize=10); style(fig); save(fig, "thermal")
# ---- channels at the 1e8, 3e8, 1e9 snapshots: per n_H^2 cooling channels and heating
fig, ax = plt.subplots(1, 3, figsize=(12.8, 4.6), dpi=100, gridspec_kw=dict(left=0.06, right=0.99, top=0.88, bottom=0.12, wspace=0.22))
for a_, l in zip(ax, ("1e+08", "3e+08", "1e+09")):
    a = nb[l]; n = a[:, 0]
    for c_, nm, kw in ((7, "H2 cooling", dict(color="C0")), (8, "HD cooling (CMB-corrected)", dict(color="C1")), (9, "other (e- recomb., Compton)", dict(color="C7", ls=":")), (10, "total cooling", dict(color="k")), (11, "3-body H2 formation heating", dict(color="C3")), (12, "(same, no n/(n+1e8) factor)", dict(color="C3", ls="--")), (14, "compressional heating (n_Hmax contraction rate)", dict(color="C2"))):
        a_.plot(n, np.abs(a[:, c_]), label=nm, **kw)
    a_.set_xscale("log"); a_.set_yscale("log"); a_.set_xlabel("n_H [cm$^{-3}$]"); a_.set_ylim(1e-38, 1e-31); a_.set_title(f"snapshot n_Hmax = {Rr[l]['nHmax']:.1e}", fontsize=9); a_.set_xlim(1e3, None)
ax[0].set_ylabel("erg cm$^3$ s$^{-1}$ per n_H$^2$"); ax[0].legend(fontsize=6); fig.suptitle("cooling channels vs chemical + compressional heating (rates per n_H^2)", fontsize=10); style(fig); save(fig, "channels")
# ---- profiles
fig, ax = plt.subplots(2, 3, figsize=(12.8, 7.6), dpi=100, gridspec_kw=dict(left=0.065, right=0.99, top=0.93, bottom=0.07, wspace=0.27, hspace=0.3))
for l in labs:
    a = core[l]; r = a[:, 2]; lab = f"{Rr[l]['nHmax']:.0e}"
    ax[0, 0].plot(r, a[:, 3], color=col[l], label=lab); ax[0, 1].plot(r, a[:, 9], color=col[l]); ax[0, 2].plot(r, a[:, 10], color=col[l]); ax[1, 0].plot(r, a[:, 4], color=col[l])
    ax[1, 1].plot(r, a[:, 20], color=col[l]); ax[1, 1].plot(r, np.where(a[:, 24] > 0, a[:, 24], np.nan), color=col[l], ls="--", lw=0.8); ax[1, 2].plot(r, a[:, 5] / np.maximum(a[:, 6], 1e-9) if False else a[:, 6] / a[:, 5], color=col[l])
ax[0, 0].set_ylabel("n_H [cm$^{-3}$]"); ax[0, 1].set_ylabel("j(r) = |<r x v>| [km/s pc]"); ax[0, 2].set_ylabel("v_rot / v_c"); ax[1, 0].set_ylabel("T [K]"); ax[1, 1].set_ylabel("rho_gas (solid), rho_DM (dashed) [Msun/pc$^3$]"); ax[1, 2].set_ylabel("M_DM(<r) / M_gas(<r)")
for a_ in ax.flat: a_.set_xscale("log"); a_.set_yscale("log"); a_.set_xlabel("r [pc]"); a_.set_xlim(1e-4, 10)
ax[0, 2].set_ylim(1e-2, 3); ax[0, 0].legend(title="n_Hmax", fontsize=7); fig.suptitle("L28h/i shell profiles about the density peak (DM unresolved inside ~0.03 pc: m_DM = 0.024 Msun, Float32 positions)", fontsize=10); style(fig); save(fig, "profiles")
# ---- budget
fig, ax = plt.subplots(1, 3, figsize=(12.8, 4.4), dpi=100, gridspec_kw=dict(left=0.06, right=0.99, top=0.88, bottom=0.14, wspace=0.28)); x = np.arange(6); B = lambda k: np.array([Rr[l]["budget"][k] for l in labs])
bot = np.zeros(6)
for k, nm, c_ in (("virial_th", "thermal", "C3"), ("virial_rot", "rotation", "C0"), ("virial_tur", "turbulence", "C2"), ("virial_inf", "infall", "C1")): ax[0].bar(x, B(k), bottom=bot, label=nm, color=c_); bot += B(k)
ax[0].plot(x, B("virial_all_pair"), "k_", ms=18, label="total, pairwise W_gas"); ax[0].axhline(1, color="k", lw=0.6, ls=":"); ax[0].set_ylabel("2K / |W|"); ax[0].legend(fontsize=7)
ax[1].semilogy(x, [Rr[l]["M_core"] for l in labs], "o-", label="M(>n_max/10) [Msun]"); ax[1].semilogy(x, [Rr[l]["r90"] * 100 for l in labs], "s-", label="r_90 x 100 [pc]"); ax[1].semilogy(x, [Rr[l]["lamJ_pc"] * 100 for l in labs], "^--", label="lambda_J x 100 [pc]"); ax[1].legend(fontsize=7)
ax[2].plot(x, [Rr[l]["T_core"] for l in labs], "o-", label="T core [K]"); ax[2].axhline(2.725 * 22.8, color="k", ls=":"); ax[2].set_ylabel("T [K]"); a3 = ax[2].twinx(); a3.semilogy(x, [Rr[l]["xH2_core"] for l in labs], "s-", color="C2"); a3.set_ylabel("x_H2", color="C2")
for a_ in ax: a_.set_xticks(x); a_.set_xticklabels([f"{Rr[l]['nHmax']:.0e}" for l in labs], fontsize=8); a_.set_xlabel("snapshot n_H,max")
fig.suptitle("core (n > n_max/10): virial budget, size, T and x_H2", fontsize=10); style(fig); save(fig, "budget")
# ---- table
def dmtxt(R):
    d = R['dm']; e = d['ratio_Mdm_Mgas_r90_extrap']
    return f"{d['ratio_Mdm_Mgas_r90_particles']:.2f} (N={d['Ndm_r90']})" if d['Ndm_r90'] >= 20 else f"{e['s=1']:.2f}-{e['s=2']:.2f} (N={d['Ndm_r90']}, s=1..2 extrap.)"
print("| n_Hmax | z | t-t(1e5) kyr | M(>n/10) Msun | r90 / r_half [pc] | lamJ [pc] | T [K] | xH2 | xHD | 2K/W th / rot / tur / all | pairwise all | clumps 0.1 / 0.01 (bound) | M_DM/M_gas (<r90) | vrot/vc @r90 |")
for l in labs:
    R = Rr[l]; b = R["budget"]; cl = R["clumps"]
    print(f"| {R['nHmax']:.2e} | {R['z']:.4f} | {R['t_since_1e5_kyr']:.0f} | {R['M_core']:.2f} | {R['r90']:.4f} / {R['r_half']:.4f} | {R['lamJ_pc']:.4f} | {R['T_core']:.0f} | {R['xH2_core']:.4f} | {R['xHD_core']:.1e} | {b['virial_th']:.2f} / {b['virial_rot']:.2f} / {b['virial_tur']:.2f} / {b['virial_all']:.2f} | {b['virial_all_pair']:.2f} | "
          f"{cl['0.1']['n_total']} ({cl['0.1']['n_bound']}) / {cl['0.01']['n_total']} ({cl['0.01']['n_bound']}) | {dmtxt(R)} | {R['vrot_over_vc_r90']:.2f} |")
