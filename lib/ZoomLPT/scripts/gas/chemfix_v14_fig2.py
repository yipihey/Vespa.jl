#!/usr/bin/env python3
# chemfix_v14_fig2.py [OUT.jpg] -- Figure 2 of section 20: adiabatic-contraction check of the DM response to the collapsing gas.  CPU only.
# CENTRE: the DM shrinking-sphere centre of each snapshot (DM and gas profiles both about it); the gas peak of the 1e3 snapshot is a broad maximum 0.19 pc off the DM centre.
# Initial state t0 = the n_H,max = 1e3 snapshot (as requested) and, as a second reference, the 1e5 snapshot (the DM inside 0.1 pc relaxes between 1e3 and 1e4 while the gas is < 1 % of the mass, so 1e3 is not a clean "initial" state).
# For each later snapshot the contracted DM profile is predicted from the MEASURED gas M_b,f(<r):
#  Blumenthal et al. 1986 (1986ApJ...301...27B):   r_i [M_DM,i(r_i) + M_b,i(r_i)]  = r_f [M_DM,i(r_i) + M_b,f(r_f)],              M_DM,f(<r_f) = M_DM,i(<r_i)
#  Gnedin et al. 2004 (2004ApJ...616...16G):        r_i [M_DM,i(rb_i) + M_b,i(rb_i)] = r_f [M_DM,i(rb_i) + M_b,f(rb_f)],   rb(r) = A r_vir (r/r_vir)^w, A = 1.6, w = 0.8 (orbit-averaged radius), M_DM,f(<r_f) = M_DM,i(<r_i)
# (rb_i = rb(r_i), rb_f = rb(r_f)).  r_vir = r_200m of the t0 snapshot (gas + DM).  Noise: Poisson 1/sqrt(N_enc) of the measured and of the initial particle counts.  Writes adiabatic_table.csv, adiabatic_break.csv.
import sys, os, csv, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from chemfix_v14_common import *
out = sys.argv[1] if len(sys.argv) > 1 else V14 + "/L28_adiabatic_contraction.jpg"
A_G, W_G = 1.6, 0.8; SOFT, P36, QRMS = 0.0079, 0.0154, 0.0045
Rr = {s[0]: profile(s[0]) for s in SNAPS}; allc = [s[0] for s in SNAPS]; zl = {s[0]: s[2] for s in SNAPS}
r, _, _, _ = enclosed(Rr["1e+03"], "c")
ENC = {l: enclosed(Rr[l], "c")[1:] for l in allc}          # (Mg, Md, Nd) on the FINE edges
interp_M = lambda x, xs, ys: np.interp(np.log(x), np.log(xs), ys, left=0.0)
tmyr = {l: (float(t_of_a(1 / (1 + zl[l]))) - float(t_of_a(1 / (1 + zl["1e+03"])))) / 1e6 for l in allc}
rho_m = Rr["1e+03"]["Om"] * 2.775366e11 * Rr["1e+03"]["h"]**2 * (1 + zl["1e+03"])**3 / 1e18
def rvir_of(l):
    Mg, Md, _ = ENC[l]; rho_in = (Mg + Md) / (4 / 3 * np.pi * r**3); k = np.nonzero(rho_in >= 200 * rho_m)[0].max() + 1; return r[k], (Mg + Md)[k]
class Pred:
    def __init__(self, t0):
        self.t0 = t0; self.Mg0, self.Md0, self.N0 = ENC[t0]; self.rvir, self.M200 = rvir_of(t0); self.cache = {}
    def predict(self, lab, model, eps=0.0):
        if (lab, model, eps) in self.cache: return self.cache[(lab, model, eps)]
        Mgf = ENC[lab][0] * (r**3 / (r**2 + eps**2)**1.5 if eps > 0 else 1.0);   # eps > 0: the gas mass the DM force can feel, Plummer-smoothed (diagnostic)
        rf = np.full(len(r), np.nan); rv = self.rvir; rb = lambda x: A_G * rv * (x / rv)**W_G
        for j, ri in enumerate(r):
            if model == "B": Mdi = self.Md0[j]; tgt = ri * (Mdi + self.Mg0[j]); G_ = r * (Mdi + Mgf)
            else: rbi = rb(ri); Mdi = interp_M(rbi, r, self.Md0); tgt = ri * (Mdi + interp_M(rbi, r, self.Mg0)); G_ = r * (Mdi + interp_M(rb(r), r, Mgf))
            if tgt <= G_[0] or tgt > G_[-1]: continue
            rf[j] = np.interp(tgt, G_, r)
        ok = np.isfinite(rf); o = np.argsort(rf[ok]); res = (rf[ok][o], np.maximum.accumulate(self.Md0[ok][o])); self.cache[(lab, model, eps)] = res; return res
    def M(self, lab, model, rq, eps=0.0):
        rf, Mp = self.predict(lab, model, eps); return np.interp(np.log(rq), np.log(rf), Mp, left=np.nan, right=np.nan)
P3, P5 = Pred("1e+03"), Pred("1e+05")
print(f"r_200m(1e3) = {P3.rvir:.1f} pc, M_200m = {P3.M200:.3g} Msun (rho_m = {rho_m:.3g} Msun/pc3); r_200m(1e5) = {P5.rvir:.1f} pc")
cm = plt.get_cmap("viridis"); col = {l: cm(0.02 + 0.9 * i / (len(SNAPS) - 1)) for i, l in enumerate(allc)}
EDG = EDGES; V = 4 / 3 * np.pi * (EDG[1:]**3 - EDG[:-1]**3); rm = np.sqrt(EDG[1:] * EDG[:-1])
at_edges = lambda M: interp_M(EDG, r, M)
def nanz(a): return np.where(a > 0, a, np.nan)
fig, axs = plt.subplots(3, 3, figsize=(12.8, 11.0)); ax = axs.ravel(); plt.rcParams.update({"font.size": 8})
sel3 = [l for l in ("1e+05", "3e+06", "1e+07", "1e+08", "1e+09")]; sel5 = ["1e+06", "3e+06", "1e+07", "1e+08", "1e+09"]
def ratio_panels(P, sel, a_M, a_rho):
    Nref = at_edges(P.N0); Nsh0 = np.diff(Nref)
    for lab in sel:
        Mg, Md, Nd = ENC[lab]; c = col[lab]; Mme = at_edges(Md)
        for model, ls in (("B", "-"), ("G", "--")):
            Mpe = P.M(lab, model, EDG); rho_p = np.diff(Mpe) / V; Nsh = np.diff(at_edges(Nd))
            a_M.plot(EDG[1:], Mme[1:] / Mpe[1:], color=c, ls=ls, lw=1.2, label=(pretty(Rr[lab]["nHmax"]) if model == "B" else None))
            a_rho.plot(rm, np.where(Nsh >= 3, np.diff(Mme) / V / rho_p, np.nan), color=c, ls=ls, lw=1.2)
    a_M.fill_between(EDG[1:], 1 - 2 / np.sqrt(np.maximum(Nref[1:], 1)), 1 + 2 / np.sqrt(np.maximum(Nref[1:], 1)), color="0.82", lw=0)
    a_rho.fill_between(rm, 1 - 2 / np.sqrt(np.maximum(Nsh0, 1)), 1 + 2 / np.sqrt(np.maximum(Nsh0, 1)), color="0.82", lw=0)
    for a in (a_M, a_rho): a.axhline(1, color="k", lw=0.6); a.set_ylim(0.5, 4.0); a.set_yscale("log"); a.set_yticks([0.5, 0.7, 1, 1.5, 2, 3, 4]); a.set_yticklabels(["0.5", "0.7", "1", "1.5", "2", "3", "4"]); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
# ---- (0) rho_DM, (1) M_DM, both with predictions from t0 = 1e3
for lab in sel3:
    Mg, Md, Nd = ENC[lab]; c = col[lab]; Mme = at_edges(Md); Nm = at_edges(Nd)
    for model, ls in (("B", "--"), ("G", "-.")):
        Mpe = P3.M(lab, model, EDG); ax[0].plot(rm, nanz(np.diff(Mpe) / V), color=c, ls=ls, lw=1.0); ax[1].plot(EDG[1:], nanz(Mpe[1:]), color=c, ls=ls, lw=1.0)
    ax[0].plot(rm, nanz(np.where(np.diff(Nm) > 0, np.diff(Mme) / V, np.nan)), color=c, lw=1.5, label=pretty(Rr[lab]["nHmax"])); ax[1].plot(EDG[1:], nanz(Mme[1:]), color=c, lw=1.5)
Mm0 = at_edges(P3.Md0); ax[0].plot(rm, nanz(np.diff(Mm0) / V), color="k", lw=1.6, label="1e3 (initial)"); ax[1].plot(EDG[1:], nanz(Mm0[1:]), color="k", lw=1.6)
ax[0].plot(rm, 0.0242 / V, color="0.5", lw=0.8, ls=":"); ax[0].text(0.35, 0.0242 / V[np.searchsorted(rm, 0.35)] * 1.6, "1 particle / shell", fontsize=6.5, color="0.4", rotation=-38)
ax[1].plot(EDG[1:], 0.0242 * np.ones(len(rm)), color="0.5", lw=0.8, ls=":"); ax[1].text(3e-3, 0.03, "1 particle", fontsize=6.5, color="0.4")
ratio_panels(P3, sel3, ax[2], ax[6]); ratio_panels(P5, sel5, ax[5], ax[7])
# ---- fixed-radius history: relative to 1e3 (ax[3]) and to 1e5 (ax[4])
rfix = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]; cr = plt.get_cmap("plasma")
for a_, P in ((ax[3], P3), (ax[4], P5)):
    labs = [l for l in allc if tmyr[l] > tmyr[P.t0]]
    for q, rq in enumerate(rfix):
        cc = cr(0.05 + 0.8 * q / (len(rfix) - 1)); m0 = interp_M(rq, r, P.Md0); ts = np.array([tmyr[l] - tmyr[P.t0] for l in labs]); n0 = interp_M(rq, r, P.N0)
        ys = np.array([interp_M(rq, r, ENC[l][1]) / m0 for l in labs]); es = np.array([np.sqrt(1 / max(interp_M(rq, r, ENC[l][2]), 1) + 1 / max(n0, 1)) for l in labs]) * ys
        a_.errorbar(ts, ys, yerr=es, color=cc, lw=1.3, marker="o", ms=2.2, capsize=1.2, label=f"r = {rq:g} pc ({n0:.0f})")
        a_.plot(ts, [P.M(l, "B", np.array([rq]))[0] / m0 for l in labs], color=cc, ls="--", lw=0.9); a_.plot(ts, [P.M(l, "G", np.array([rq]))[0] / m0 for l in labs], color=cc, ls="-.", lw=0.9)
    a_.axhline(1, color="k", lw=0.6); a_.set_yscale("log"); a_.set_ylim(0.8, 8); a_.set_yticks([1, 2, 3, 5, 8]); a_.set_yticklabels(["1", "2", "3", "5", "8"]); a_.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a_.set_xlabel(f"t - t(n_H,max = {pretty(Rr[P.t0]['nHmax'])})  [Myr]")
ax[3].legend(fontsize=6.5, frameon=False, loc="upper left", title="radius (particles at t0)", title_fontsize=6.5)
# ---- gas/DM mass ratio
for lab in sel3[:1] + sel5:
    Mg, Md, _ = ENC[lab]; ax[8].plot(EDG[1:], at_edges(Mg)[1:] / np.maximum(at_edges(Md)[1:], 1e-9), color=col[lab], lw=1.3)
ax[8].axhline(1, color="k", lw=0.6)
# ---- decoration
for k in (0, 1, 2, 5, 6, 7, 8):
    a = ax[k]; a.axvline(SOFT, color="r", lw=0.7, ls=":"); a.axvline(P36, color="0.45", lw=0.7, ls=":"); a.axvspan(1e-4, QRMS, color="0.85", alpha=0.6, lw=0)
    a.set_xscale("log"); a.set_xlim(2e-3, 300); a.grid(alpha=0.2); a.set_xlabel("r  [pc proper, about the DM centre]")
ax[0].text(SOFT * 0.93, 0.5, "softening 0.008", rotation=90, ha="right", va="center", transform=ax[0].get_xaxis_transform(), fontsize=6.5, color="r"); ax[0].text(P36 * 1.07, 0.5, "P36 cell 0.0154", rotation=90, va="center", transform=ax[0].get_xaxis_transform(), fontsize=6.5, color="0.4")
ax[0].text(0.55, 0.9, "grey band: Float32 position quantisation\n(rms 0.002-0.0045 pc)", fontsize=6.5, color="0.4", va="top", transform=ax[0].transAxes)
ax[0].set_yscale("log"); ax[0].set_ylim(1e-2, 1e7); ax[1].set_yscale("log"); ax[1].set_ylim(1e-2, 3e6); ax[8].set_yscale("log"); ax[8].set_ylim(1e-3, 1e2)
T = {0: "$\\rho_{DM}(r)$: measured; pred. from 1e3 B dashed, G dash-dot", 1: "$M_{DM}(<r)$ (same line styles)", 2: "$M_{DM}$ measured / predicted from 1e3 (B solid, G dashed)",
     3: "$M_{DM}(<r,t)/M_{DM}(<r,t_0)$, $t_0$ = 1e3; pred. dashed B, dash-dot G", 4: "same, $t_0$ = 1e5 snapshot", 5: "$M_{DM}(<r)$ measured / predicted from 1e5 (B solid, G dashed)",
     6: "$\\rho_{DM}$ measured / predicted from 1e3 (B solid, G dashed)", 7: "$\\rho_{DM}$ measured / predicted from 1e5", 8: "$M_{gas}(<r)/M_{DM}(<r)$ (about the DM centre)"}
for k, t in T.items(): ax[k].set_title(t, fontsize=8)
ax[0].legend(title="n_H,max", fontsize=6.5, title_fontsize=6.5, frameon=False, loc="lower left", ncol=2); ax[5].legend(title="n_H,max", fontsize=6.5, title_fontsize=6.5, frameon=False, loc="upper right", ncol=2)
ax[2].text(0.03, 0.04, "grey band: 2 sigma Poisson of the\ninitial enclosed particle count", transform=ax[2].transAxes, fontsize=6.5, color="0.4")
fig.tight_layout(); fig.savefig(out, dpi=100, pil_kwargs={"quality": 90}); print("wrote", out)
# ---- tables
with open(V14 + "/adiabatic_table.csv", "w") as f:
    w = csv.writer(f); w.writerow(["t0", "nHmax", "t_Myr", "r_pc", "N_enc", "Mdm_meas", "Mdm_t0", "Mdm_blum", "Mdm_gned", "meas/t0", "meas/blum", "meas/gned", "Mgas/Mdm"])
    for P in (P3, P5):
        for lab in [l for l in allc if tmyr[l] > tmyr[P.t0]]:
            Mg, Md, Nd = ENC[lab]
            for rq in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
                m = interp_M(rq, r, Md); m0 = interp_M(rq, r, P.Md0); pb = P.M(lab, "B", np.array([rq]))[0]; pg = P.M(lab, "G", np.array([rq]))[0]
                w.writerow([P.t0, lab, f"{tmyr[lab]:.3f}", rq, int(interp_M(rq, r, Nd)), f"{m:.4g}", f"{m0:.4g}", f"{pb:.4g}", f"{pg:.4g}", f"{m / m0:.3f}", f"{m / pb:.3f}", f"{m / pg:.3f}", f"{interp_M(rq, r, Mg) / m:.3g}"])
# breakdown radius: scanning inward from 3 pc on the FINE grid, first r where |M_meas/M_pred - 1| > max(0.25, 2 sigma) at two consecutive points (sigma Poisson of measured + initial counts)
with open(V14 + "/adiabatic_break.csv", "w") as f:
    w = csv.writer(f); w.writerow(["t0", "model", "nHmax", "r_break_pc", "ratio_there", "N_enc", "Mgas/Mdm", "rho_dm_Msun_pc3", "rho_gas_Msun_pc3", "nH_cm3", "dens_slope_dm"])
    for P in (P3, P5):
        for model in ("B", "G"):
            for lab in [l for l in allc if tmyr[l] > tmyr[P.t0] and l not in ("1e+04",)]:
                Mg, Md, Nd = ENC[lab]; Mp = P.M(lab, model, r); rat = Md / Mp; sg = np.sqrt(1 / np.maximum(Nd, 1) + 1 / np.maximum(P.N0, 1)); bad = np.abs(rat - 1) > np.maximum(0.25, 2 * sg); bad &= np.isfinite(rat)
                j0 = np.nonzero(r <= 3)[0].max(); rb = np.nan; jb = None
                for j in range(j0, 1, -1):
                    if bad[j] and bad[j - 1]: jb = j; break
                if jb is None: w.writerow([P.t0, model, lab, "none", "", "", "", "", "", "", ""]); continue
                S = shells(Rr[lab], "c"); k = np.argmin(abs(S["r"] - r[jb])); sl = -np.log(S["rho_d"][min(k + 1, len(S["r"]) - 1)] / S["rho_d"][max(k - 1, 0)]) / np.log(S["r"][min(k + 1, len(S["r"]) - 1)] / S["r"][max(k - 1, 0)])
                w.writerow([P.t0, model, lab, f"{r[jb]:.4f}", f"{rat[jb]:.3f}", int(Nd[jb]), f"{Mg[jb] / Md[jb]:.3g}", f"{S['rho_d'][k]:.4g}", f"{S['rho_g'][k]:.4g}", f"{S['rho_g'][k] * 30.8:.4g}", f"{sl:.2f}"])
print("wrote tables")
# ---- diagnostic: Blumenthal prediction from 1e5 with the gas mass smoothed on the force-resolution scale (Plummer eps) -- does the measured DM then agree?
with open(V14 + "/adiabatic_eps.csv", "w") as f:
    w = csv.writer(f); w.writerow(["nHmax", "r_pc", "N_enc", "Mdm_meas", "Mdm_blum(eps=0)", "Mdm_blum(eps=0.0079)", "Mdm_blum(eps=0.0154)", "Mdm_blum(eps=0.03)", "meas/B0", "meas/B0.0079", "meas/B0.0154", "meas/B0.03"])
    for lab in ("1e+07", "1e+08", "1e+09"):
        for rq in (0.01, 0.02, 0.03, 0.05, 0.1, 0.3):
            m = interp_M(rq, r, ENC[lab][1]); ps = [P5.M(lab, "B", np.array([rq]), e)[0] for e in (0.0, 0.0079, 0.0154, 0.03)]
            w.writerow([lab, rq, int(interp_M(rq, r, ENC[lab][2]))] + [f"{m:.4g}"] + [f"{p:.4g}" for p in ps] + [f"{m / p:.3f}" for p in ps])
print("wrote eps table")
