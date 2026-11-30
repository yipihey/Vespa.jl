#!/usr/bin/env python3
# core_measures.py <profile_dir> <out_md> <out_jpg> : resolution-robust core measures from core_profiles.jl CSVs (collapse_convergence.md section 9).  CPU only.
import sys, glob, os, re, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
pdir, outmd, outjpg = sys.argv[1:4]
G = 6.674e-8; mH = 1.6735e-24; XH = 0.76; Msun = 1.989e33; pc = 3.0857e18; yr = 3.15576e7
def load(fn):
    hd = open(fn).readline(); kv = dict(t.split("=") for t in hd[1:].split())
    a = np.genfromtxt(fn, delimiter=",", names=True, skip_header=1)
    keep = a["r_lo"] > 2 * float(kv["dxmin_pc"])      # shells thicker than 2 finest cells
    return {k: float(v.split(",")[0]) for k, v in kv.items()}, a[keep]
def cross_down(r, y, thr):          # OUTERMOST radius where the shell-mean y falls below thr (y>thr inside it), log-interp; nan if y[0] < thr
    if y[0] < thr: return np.nan
    ab = np.where(y >= thr)[0]; i0 = ab[-1] + 1
    for i in range(i0, i0 + 1):
        if i >= len(r): return np.nan
        if y[i] < thr:
            f = (np.log(y[i-1]) - np.log(thr)) / (np.log(y[i-1]) - np.log(y[i])); return np.exp(np.log(r[i-1]) + f * (np.log(r[i]) - np.log(r[i-1])))
    return np.nan
def lint(x, xs, ys): return np.exp(np.interp(np.log(x), np.log(xs), np.log(ys))) if np.isfinite(x) else np.nan
def measures(hd, a):
    r = a["r_hi"]; rm = a["r_mid"]; nH = a["nH"]; M = a["Mgas_in"]; rho = nH * mH / XH; cs = a["cs"] * 1e5
    MBE = 1.18 * cs**3 / (G**1.5 * np.sqrt(rho)) / Msun; ratio = M / MBE
    out = {"nHmax": hd["nHmax"], "z": hd["z"], "dxmin": hd["dxmin_pc"]}
    cm = r < 30.0; out["ratio_core"] = ratio[cm].max(); out["rratio_core"] = r[cm][np.argmax(ratio[cm])]; out["Mratio_core"] = M[cm][np.argmax(ratio[cm])]
    for rr in (0.1, 1.0, 10.0, 100.0): out["M_%g" % rr] = lint(rr, r, M)
    ok = ratio > 1
    if ok.any():
        i = np.argmax(ok)
        if i == 0: r1 = r[0]
        else:
            f = (0 - np.log(ratio[i-1])) / (np.log(ratio[i]) - np.log(ratio[i-1])); r1 = np.exp(np.log(r[i-1]) + f * (np.log(r[i]) - np.log(r[i-1])))
        j = len(ok) - 1 - np.argmax(ok[::-1]); r2 = r[j] if j == len(ok) - 1 else r[j]
        out.update(r1=r1, M1=lint(r1, r, M), r2=r2, M2=M[j], rmax_ratio=ratio.max())
    else: out.update(r1=np.nan, M1=np.nan, r2=np.nan, M2=np.nan, rmax_ratio=ratio.max())
    out["ratio_max"] = ratio.max()
    for thr, nm in ((1e3, "3"), (1e4, "4"), (1e5, "5")):
        rt = cross_down(rm, nH, thr); out["rt" + nm] = rt; out["Mt" + nm] = lint(rt, r, M)
    w2 = (nH > 10) & (nH < 1e3); out["slope_fix"] = np.polyfit(np.log(rm[w2]), np.log(nH[w2]), 1)[0] if w2.sum() >= 3 else np.nan
    out["vr_fix"] = np.median(a["vr"][w2]) if w2.sum() >= 3 else np.nan
    w = (nH > 0.01 * hd["nHmax"]) & (nH < 0.2 * hd["nHmax"])
    if w.sum() >= 3:
        out["slope"] = np.polyfit(np.log(rm[w]), np.log(nH[w]), 1)[0]; out["vr_win"] = np.median(a["vr"][w]); out["vrot_win"] = np.median(a["vrot"][w])
    else: out["slope"] = out["vr_win"] = out["vrot_win"] = np.nan
    mdot = 4 * np.pi * (rm * pc)**2 * rho * np.abs(a["vr"]) * 1e5 * yr / Msun   # Msun/yr
    out["mdot_r1"] = lint(out["r1"], rm, mdot) if np.isfinite(out["r1"]) else np.nan
    out["mdot_t4"] = lint(out["rt4"], rm, mdot); out["mdot_t5"] = lint(out["rt5"], rm, mdot)
    out["mdot_win"] = np.median(mdot[w]) if w.sum() >= 3 else np.nan
    def mwin(rr): k = (rm > rr / 3) & (rm < rr * 3); return np.median(mdot[k]) if k.sum() else np.nan     # median over [r/3, 3r] (shell v_r is noisy at the 2x level)
    for rr in (0.1, 1.0, 10.0): out["mdot_%g" % rr] = mwin(rr)
    out["vr_r1"] = lint(out["r1"], rm, np.abs(a["vr"])) if np.isfinite(out["r1"]) else np.nan
    out["cs_r1"] = lint(out["r1"], rm, a["cs"]) if np.isfinite(out["r1"]) else np.nan
    out["_prof"] = dict(rm=rm, nH=nH, T=a["T"], xH2=a["xH2"], M=M, Mdm=a["Mdm_in"], vr=a["vr"], vrot=a["vrot"], cs=a["cs"], ratio=ratio, r_hi=r, mdot=mdot)
    return out
runs = {}
for fn in sorted(glob.glob(pdir + "/*.csv")):
    run, snap, cen = os.path.basename(fn)[:-4].split("__"); hd, a = load(fn); m = measures(hd, a)
    nom = re.search(r"nH(\de\+\d\d)", snap).group(1); runs[(run, nom, cen)] = m
LAB = {"hf_j32f450": "J32 f450 c18", "s2_j64f450": "J64 f450 c18", "s3_j128": "J128 c19", "hf_c18_nh1e7": "J32 default c18", "s3_c19_j32": "J32 default c19"}
ORDER = ["hf_j32f450", "s2_j64f450", "s3_j128", "hf_c18_nh1e7", "s3_c19_j32"]
if os.environ.get("CM_RUNS"):       # "run:label,run:label": restrict to / add runs (e.g. the chemistry-fix comparison, collapse_convergence.md section 10)
    ORDER = []
    for kv in os.environ["CM_RUNS"].split(","): k, v = kv.split(":", 1); LAB[k] = v; ORDER.append(k)
f = lambda x, p="%.3g": ("-" if not np.isfinite(x) else p % x)
L = []
CEN = [("peak", "peak"), ("com0.1", "gas COM within 0.1 pc"), ("com1", "gas COM within 1 pc")]
for cen, cname in CEN:
    if not any(k[2] == cen for k in runs): continue
    L.append(f"\n**Centre = {cname}.**\n")
    L.append("| run | n_H,max | z | M(<0.1pc) | M(<1pc) | M(<10pc) | M(<100pc) | Mt3 | Mt4 | Mt5 | max M/M_BE (r<30pc) at r [pc] | r1 [pc] / M(<r1) | slope (n 10-1e3) | slope (0.01-0.2 n_max) | v_r(n 10-1e3) | Mdot(0.1pc) | Mdot(1pc) | Mdot(10pc) | Mdot(r1) |"); L.append("|" + "---|" * 19)
    for nom in ("1e+04", "1e+05", "1e+06", "1e+07"):
        for run in ORDER:
            m = runs.get((run, nom, cen))
            if m is None: continue
            L.append(f"| {LAB[run]} | {m['nHmax']:.2e} | {m['z']:.3f} | {f(m['M_0.1'])} | {f(m['M_1'])} | {f(m['M_10'])} | {f(m['M_100'])} | {f(m['Mt3'])} | {f(m['Mt4'])} | {f(m['Mt5'])} | {f(m['ratio_core'],'%.3f')} at {f(m['rratio_core'],'%.2g')} | {f(m['r1'],'%.0f')} / {f(m['M1'])} | {f(m['slope_fix'],'%.2f')} | {f(m['slope'],'%.2f')} | {f(m['vr_fix'],'%.2f')} | {f(m['mdot_0.1'])} | {f(m['mdot_1'])} | {f(m['mdot_10'])} | {f(m['mdot_r1'])} |")
open(outmd, "w").write("\n".join(L) + "\n"); print("\n".join(L))
# figure: nH,max ~ 1e6 snapshots, all resolutions (centre = peak), proper pc
cols = {"hf_j32f450": "#1f77b4", "s2_j64f450": "#ff7f0e", "s3_j128": "#2ca02c", "hf_c18_nh1e7": "#9467bd", "s3_c19_j32": "#d62728"}
for _i, _r in enumerate(ORDER): cols.setdefault(_r, ["#ff7f0e", "#d62728", "#1f77b4"][_i % 3])
fig, ax = plt.subplots(2, 4, figsize=(12.8, 6.6), dpi=100)
keys = [("nH", r"$n_H$ [cm$^{-3}$]", True), ("T", "T [K]", True), ("xH2", r"$x_{H_2}$", True), ("M", r"$M_{gas}(<r)$ [M$_\odot$]", True), ("vr", r"$v_r$ [km/s]", False), ("vrot", r"$v_{rot}$ [km/s]", False), ("cs", r"$c_s$ [km/s]", True), ("ratio", r"$M_{gas}/M_{BE}$", True)]
for k, (key, yl, lg) in enumerate(keys):
    a_ = ax.flat[k]
    for run in ORDER:
        m = runs.get((run, "1e+06", "peak"))
        if m is None: continue
        p = m["_prof"]; y = p[key]; x = p["r_hi"] if key in ("M", "ratio") else p["rm"]
        a_.plot(x, y, color=cols[run], lw=1.3, label=LAB[run] + (f" ({m['nHmax']:.1e})"))
        if key == "M": a_.plot(x, p["Mdm"], color=cols[run], lw=0.8, ls=":")
        if key == "ratio" and np.isfinite(m["r1"]): a_.axvline(m["r1"], color=cols[run], lw=0.6, ls="--")
    a_.set_xscale("log"); a_.set_xlabel("r [proper pc]"); a_.set_ylabel(yl)
    if lg: a_.set_yscale("log")
    if key == "vr": a_.set_yscale("symlog", linthresh=1)
    if key == "ratio": a_.axhline(1, color="k", lw=0.5)
    a_.set_xlim(0.01, 3000); a_.grid(alpha=0.2)
ax.flat[0].legend(fontsize=6.5); ax.flat[3].text(0.03, 0.9, "dotted: DM", transform=ax.flat[3].transAxes, fontsize=7)
fig.suptitle(r"First-star collapse at matched $n_{H,max}\approx10^6$: spherical profiles about the density peak (dashed in last panel: $r_1$)", fontsize=9)
fig.tight_layout(); fig.savefig(outjpg.replace(".jpg", ".png")); 
from PIL import Image; Image.open(outjpg.replace(".jpg", ".png")).convert("RGB").save(outjpg, quality=88); os.remove(outjpg.replace(".jpg", ".png"))
