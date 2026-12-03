#!/usr/bin/env python3
# chemfix_v13_proj.py NPZ OUTDIR LABEL [MULTS=10,100] -- clean rho^2-weighted projections (n_H, T, x_H2; no overlays) about the density peak at widths MULT x the local gas Jeans length (chemfix_v13_common.core_state), 5 views:
# along x, y, z, face-on and edge-on w.r.t. the angular momentum of the n_H > 0.01 n_H,max gas (about its COM and bulk velocity).  Depth = width.  Exact box-overlap (area-weighted) deposit of the cell footprints, depth clipped to the window.
# Colour range 1-99.9 percentile of the central 60% of each row (outer pixels clip).  Output <=1280 px JPEG OUTDIR/LABEL_proj_{10,100}lJ.jpg.  Also grid-artifact test: periodic modulation of the core (n > 0.1 n_max) mass histogram along x,y,z at the finest cell size -> OUTDIR/artifact_LABEL.json.  CPU only.
import sys, os, json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from chemfix_v13_common import *
npz, out, label = sys.argv[1:4]; mults = [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "10,100").split(",")]
d = np.load(npz); nmax, Tj, x2j, lam = core_state(d); z = float(d["z"]); Xa = d["X"]; dxa = d["dx"]; nHa = d["nH"]; Ta = d["T"]; x2a = d["x2"]; Va = d["V"]; gma = d["gm"]; dxmin = dxa.min()
sL = nHa > 0.01 * nmax; m = gma[sL]; cm = (m[:, None] * Xa[sL]).sum(0) / m.sum(); vb = (m[:, None] * Va[sL]).sum(0) / m.sum(); Lv = (m[:, None] * np.cross(Xa[sL] - cm, Va[sL] - vb)).sum(0); Lh = Lv / np.linalg.norm(Lv)
u1 = np.cross(Lh, [1, 0, 0] if abs(Lh[0]) < 0.9 else [0, 1, 0]); u1 /= np.linalg.norm(u1); u2 = np.cross(Lh, u1); E = np.eye(3)
views = [("along x", E[1], E[2], E[0]), ("along y", E[0], E[2], E[1]), ("along z", E[0], E[1], E[2]), ("face-on (along L)", u1, u2, Lh), ("edge-on (L up)", u1, Lh, u2)]
print(f"{label}: z={z:.4f} nHmax={nmax:.3e} lamJ={lam:.4g} pc dxmin={dxmin:.3g} pc  L-hat={np.round(Lh,3)}  L.x,y,z={np.round(np.abs(Lh),2)}")
# ---- grid-artifact test: autocorrelation of the high-pass-filtered mass histogram along each axis (periodic sheet stacks give a peak at lags >= 2 bins)
core = nHa > 0.1 * nmax; art = dict(Lh=Lh.tolist(), lamJ=lam)
for k, ax in enumerate("xyz"):   # projected core mass along the axis, each cell's mass spread uniformly over its own extent (a centre-only histogram would just show the AMR cell comb)
    w = 4 * np.sqrt((gma[core] * Xa[core, k]**2).sum() / gma[core].sum()) + 8 * dxmin; nbn = min(int(2 * w / dxmin), 4000); bw = 2 * w / nbn; xc = Xa[core, k]; hw = dxa[core] / 2; mm_ = gma[core]
    s_ = np.clip(np.round((xc - hw + w) / bw).astype(int), 0, nbn); e_ = np.clip(np.maximum(np.round((xc + hw + w) / bw).astype(int), s_ + 1), 0, nbn); okc = e_ > s_
    diff = np.bincount(s_[okc], weights=(mm_ / (e_ - s_))[okc], minlength=nbn + 1) - np.bincount(e_[okc], weights=(mm_ / (e_ - s_))[okc], minlength=nbn + 1); h = np.cumsum(diff)[:nbn]
    sm = np.convolve(h, np.ones(9) / 9, mode="same"); hp = (h - sm)[8:-8] / np.maximum(sm[8:-8].mean(), 1e-30); ac = np.correlate(hp, hp, "full")[len(hp) - 1:] / (hp**2).sum()
    lags = np.arange(len(ac)); okl = (lags >= 3) & (lags <= 60); kk = np.argmax(ac[okl]); art[ax] = dict(max_ac=float(ac[okl][kk]), lag_bins=int(lags[okl][kk]), lag_pc=float(lags[okl][kk] * bw), binw_pc=float(bw), rms_hp=float(np.sqrt((hp**2).mean())))
print("grid-artifact autocorrelation (max over lags 3-60 bins, 0 = none):", {a: (round(art[a]["max_ac"], 3), art[a]["lag_bins"]) for a in "xyz"}); json.dump(art, open(f"{out}/artifact_{label}.json", "w"), indent=1)
def project(w, e1, e2, e3, npx, X, dx, nH, T, x2):
    # exact box-overlap (area) deposit of every cell footprint onto the pixels it touches, depth overlap clipped to the window; pixel value = sum(w v A) / sum(w A), w = n_H^2 * depth overlap.
    p = w / npx; a1 = X @ e1; a2 = X @ e2; a3 = X @ e3; h = w / 2
    mk = (np.abs(a3) - dx / 2 < h) & (np.abs(a1) - dx / 2 < h) & (np.abs(a2) - dx / 2 < h); i = np.where(mk)[0]
    ov = np.minimum(a3[i] + dx[i] / 2, h) - np.maximum(a3[i] - dx[i] / 2, -h); wd = dx[i] / p; lo1 = (a1[i] + h) / p - wd / 2; lo2 = (a2[i] + h) / p - wd / 2
    i0 = np.floor(lo1).astype(int); j0 = np.floor(lo2).astype(int); n1 = np.floor(lo1 + wd).astype(int) - i0 + 1; n2 = np.floor(lo2 + wd).astype(int) - j0 + 1
    wb = nH[i]**2 * ov; acc = [np.zeros(npx * npx) for _ in range(4)]; vals = [np.ones(len(i)), nH[i], T[i], x2[i]]
    def deposit(sub):          # cells `sub` (indices into i): loop over the pixel offsets they can touch
        for a in range(int(n1[sub].max())):
            ox = np.clip(np.minimum(lo1[sub] + wd[sub], i0[sub] + a + 1) - np.maximum(lo1[sub], i0[sub] + a), 0, None)
            for b in range(int(n2[sub].max())):
                ii = i0[sub] + a; jj = j0[sub] + b; g = (a < n1[sub]) & (b < n2[sub]) & (ii >= 0) & (ii < npx) & (jj >= 0) & (jj < npx)
                oy = np.clip(np.minimum(lo2[sub] + wd[sub], j0[sub] + b + 1) - np.maximum(lo2[sub], j0[sub] + b), 0, None); wgt = (wb[sub] * ox * oy)[g]; k = (jj * npx + ii)[g]
                for q in range(4): acc[q] += np.bincount(k, weights=wgt * vals[q][sub][g], minlength=npx * npx)
    cnt = np.maximum(n1, n2)
    for lo_c, hi_c in ((0, 2), (2, 4), (4, 8), (8, 16), (16, 10**9)):      # group by footprint size so the big-cell offset loops only run over the few big cells
        sub = np.where((cnt > lo_c) & (cnt <= hi_c))[0]
        if len(sub): deposit(sub)
    with np.errstate(divide="ignore", invalid="ignore"): return [(acc[q] / acc[0]).reshape(npx, npx) for q in (1, 2, 3)]
nice = lambda l: next(x for x in [10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5] if x <= l)
rowsd = [(r"log $\langle n_H\rangle_{\rho^2}$ [cm$^{-3}$]", "viridis"), (r"log $\langle T\rangle_{\rho^2}$ [K]", "inferno"), (r"log $\langle x_{H_2}\rangle_{\rho^2}$", "cividis")]
for mlt in mults:
    w = mlt * lam; npx = int(min(512, np.ceil(w / dxmin))); half = 0.5 * w * 1.8; sel = np.all(np.abs(Xa) - dxa[:, None] / 2 < half, axis=1)
    X, dx, nH, T, x2 = Xa[sel], dxa[sel], nHa[sel], Ta[sel], x2a[sel]; P = [project(w, e1, e2, e3, npx, X, dx, nH, T, x2) for _, e1, e2, e3 in views]
    fig, axs = plt.subplots(3, 5, figsize=(12.8, 8.3), dpi=100, gridspec_kw=dict(left=0.01, right=0.915, top=0.92, bottom=0.05, wspace=0.03, hspace=0.04))
    for r in range(3):
        with np.errstate(divide="ignore", invalid="ignore"): li = [np.log10(np.where(P[a][r] > 0, P[a][r], np.nan)) for a in range(5)]
        cen = slice(int(0.2 * npx), int(0.8 * npx)); fin = np.concatenate([x[cen, cen][np.isfinite(x[cen, cen])] for x in li]); lo_, hi_ = np.percentile(fin, [1, 99.9]); hi_ = max(hi_, lo_ + 1e-3); cmap = plt.get_cmap(rowsd[r][1]).copy(); cmap.set_bad("0.8")
        for a in range(5):
            ax = axs[r, a]; im = ax.imshow(li[a], origin="lower", extent=[-w / 2, w / 2] * 2, cmap=cmap, vmin=lo_, vmax=hi_, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
            Lb = nice(0.3 * w); ax.plot([-0.42 * w, -0.42 * w + Lb], [-0.42 * w] * 2, "w-", lw=3); ax.text(-0.42 * w, -0.40 * w, f"{Lb:g} pc", color="w", fontsize=8, va="bottom")
            if r == 0: ax.set_title(views[a][0], fontsize=9)
        cax = fig.add_axes([0.93, 0.05 + (2 - r) * 0.295, 0.012, 0.26]); cb = fig.colorbar(im, cax=cax); cb.set_label(rowsd[r][0], fontsize=7); cb.ax.tick_params(labelsize=7)
    fig.suptitle(f"L28 n_H,max={nmax:.2e}  z={z:.4f}: rho^2-weighted projections, width = depth = {mlt:g} lambda_J = {w:.3g} pc (lambda_J = {lam:.3g} pc), centred on the density peak", fontsize=9, y=0.975)
    fig.text(0.01, 0.003, f"finest cell {dxmin:.3g} pc, {npx} px ({w / npx:.3g} pc/px); face/edge-on from L of n_H > 0.01 n_H,max gas; colour range 1-99.9 percentile of the central 60% per row (outer pixels clip)", fontsize=7, va="bottom")
    name = f"{out}/{label}_proj_{mlt:g}lJ"; fig.savefig(name + ".png", dpi=100); plt.close(fig); im_ = Image.open(name + ".png").convert("RGB"); assert im_.size[0] <= 1280; im_.save(name + ".jpg", quality=90); os.remove(name + ".png"); print("wrote", name + ".jpg", im_.size)
