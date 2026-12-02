#!/usr/bin/env python3
# chemfix_v10_proj.py SNAP.h5 OUTDIR LABEL [WIDTHS=0.5,0.1] -- clean rho^2-weighted projections (n_H, T) about the density peak (attr cpeak), 5 views: along x, y, z, face-on and edge-on w.r.t. the
# angular momentum of the n_H>1e5 gas (about its own COM and bulk velocity).  Depth = width.  Nearest-neighbour splatting of cells (footprint = dx, depth overlap clipped to the window), as chemfix_v5_clean.py.
# Edge-on: image axes (u1, L-hat), line of sight u2 in the disk plane.  Colour range 1-99.9 percentile per row shared over the 5 views.  Output <=1280 px JPEG.  CPU only.
import sys, os, h5py, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
snap, out, label = sys.argv[1:4]; widths = [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0.5,0.1").split(",")]
f = h5py.File(snap, "r"); A = dict(f.attrs); L, z = A["L"], A["z"]; PC = L * 1e6 / (A["h"] * (1 + z)); c = np.array(A["cpeak"]); w1 = lambda d: d - np.round(d); kms = 100 * L * (1 + z)
Mu = A["Omega_m"] * 2.775366e11 * L**3 / A["h"]; n = f["g_x"].shape[0]; keep = np.zeros(n, bool)
CH = 20_000_000
for s in range(0, n, CH):
    ok = np.ones(min(CH, n - s), bool)
    for i, a in enumerate("xyz"): ok &= np.abs(w1(f["g_" + a][s:s + CH] - c[i])) * PC < 2.0
    keep[s:s + CH] = ok
ig = np.nonzero(keep)[0]
X = np.stack([w1(f["g_" + a][:][ig] - c[k]) * PC for k, a in enumerate("xyz")], 1); dx = f["g_dx"][:][ig] * PC; rho = f["g_rho"][:][ig]; nH = A["nHm"] * rho; T = f["g_T"][:][ig]
V = np.stack([f["g_v" + a][:][ig] * kms for a in "xyz"], 1); gm = A["fb"] * rho * (dx / PC)**3 * Mu; dxmin = dx.min(); w2 = nH**2
s = nH > 1e5; m = gm[s]; cm = (m[:, None] * X[s]).sum(0) / m.sum(); vb = (m[:, None] * V[s]).sum(0) / m.sum(); Lv = (m[:, None] * np.cross(X[s] - cm, V[s] - vb)).sum(0); Lh = Lv / np.linalg.norm(Lv)
u1 = np.cross(Lh, [1, 0, 0] if abs(Lh[0]) < 0.9 else [0, 1, 0]); u1 /= np.linalg.norm(u1); u2 = np.cross(Lh, u1)
E = np.eye(3)
views = [("along x", E[1], E[2], E[0]), ("along y", E[0], E[2], E[1]), ("along z", E[0], E[1], E[2]), ("face-on (along L)", u1, u2, Lh), ("edge-on (L up)", u1, Lh, u2)]
print(f"{label}: z={z:.4f} nHmax={nH.max():.3e} dxmin={dxmin:.4g} pc  L-hat={Lh}  cells {len(ig)}")
def project(w, e1, e2, e3, npx):
    p = w / npx; a1 = X @ e1; a2 = X @ e2; a3 = X @ e3; h = w / 2
    mk = (np.abs(a3) - dx / 2 < h) & (np.abs(a1) - dx / 2 < h) & (np.abs(a2) - dx / 2 < h); i = np.where(mk)[0]
    ov = np.minimum(a3[i] + dx[i] / 2, h) - np.maximum(a3[i] - dx[i] / 2, -h)
    l1 = np.round((a1[i] - dx[i] / 2 + h) / p).astype(int); l2 = np.round((a2[i] - dx[i] / 2 + h) / p).astype(int)
    c1 = np.maximum(1, np.round((a1[i] + dx[i] / 2 + h) / p).astype(int) - l1); c2 = np.maximum(1, np.round((a2[i] + dx[i] / 2 + h) / p).astype(int) - l2)
    wgt = w2[i] * ov * (dx[i] / p)**2 / (c1 * c2); acc = [np.zeros(npx * npx) for _ in range(3)]; vals = [np.ones(len(i)), nH[i], T[i]]
    for a in range(int(c1.max())):
        for b in range(int(c2.max())):
            g = (a < c1) & (b < c2); ii = l1 + a; jj = l2 + b; g &= (ii >= 0) & (ii < npx) & (jj >= 0) & (jj < npx); k = jj[g] * npx + ii[g]
            for q in range(3): acc[q] += np.bincount(k, weights=(wgt * vals[q])[g], minlength=npx * npx)
    with np.errstate(divide="ignore", invalid="ignore"): return [(acc[q] / acc[0]).reshape(npx, npx) for q in (1, 2)]
nice = lambda l: next(x for x in [1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001] if x <= l)
rowsd = [(r"log $\langle n_H\rangle_{\rho^2}$ [cm$^{-3}$]", "viridis"), (r"log $\langle T\rangle_{\rho^2}$ [K]", "inferno")]
for w in widths:
    npx = int(min(512, np.ceil(w / dxmin))); P = [project(w, e1, e2, e3, npx) for _, e1, e2, e3 in views]
    fig, axs = plt.subplots(2, 5, figsize=(12.8, 5.9), dpi=100, gridspec_kw=dict(left=0.01, right=0.93, top=0.90, bottom=0.07, wspace=0.03, hspace=0.04))
    for r in range(2):
        with np.errstate(divide="ignore", invalid="ignore"): li = [np.log10(np.where(P[a][r] > 0, P[a][r], np.nan)) for a in range(5)]
        fin = np.concatenate([x[np.isfinite(x)] for x in li]); lo_, hi_ = np.percentile(fin, [1, 99.9]); hi_ = max(hi_, lo_ + 1e-3); cmap = plt.get_cmap(rowsd[r][1]).copy(); cmap.set_bad("0.8")
        for a in range(5):
            ax = axs[r, a]; im = ax.imshow(li[a], origin="lower", extent=[-w / 2, w / 2] * 2, cmap=cmap, vmin=lo_, vmax=hi_, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
            Lb = nice(0.3 * w); ax.plot([-0.42 * w, -0.42 * w + Lb], [-0.42 * w] * 2, "w-", lw=3); ax.text(-0.42 * w, -0.40 * w, f"{Lb:g} pc", color="w", fontsize=8, va="bottom")
            if r == 0: ax.set_title(views[a][0], fontsize=9)
        cax = fig.add_axes([0.945, 0.07 + (1 - r) * 0.4, 0.012, 0.36]); cb = fig.colorbar(im, cax=cax); cb.set_label(rowsd[r][0], fontsize=7); cb.ax.tick_params(labelsize=7)
    fig.suptitle(f"{label}  z={z:.3f}  n_H,max={nH.max():.2e}: rho^2-weighted projections, width = depth = {w:g} pc, centred on the density peak", fontsize=9, y=0.975)
    fig.text(0.01, 0.003, f"finest cell {dxmin:.3g} pc, {npx} px ({w / npx:.3g} pc/px); face/edge-on from L of n_H>1e5 gas; colour range 1-99.9 percentile per row", fontsize=7, va="bottom")
    name = f"{out}/{label}_proj_w{w:g}pc"; fig.savefig(name + ".png", dpi=100); plt.close(fig); im_ = Image.open(name + ".png").convert("RGB"); assert im_.size[0] <= 1280; im_.save(name + ".jpg", quality=90); os.remove(name + ".png"); print("wrote", name + ".jpg", im_.size)
