#!/usr/bin/env python3
# chemfix_z22_proj.py TAG SNAP.h5 OUTDIR CX CY CZ -- clean (no overlay) rho^2-weighted projections of n_H, T, x_H2 along x,y,z, depth = width, centred on (CX,CY,CZ) [box units],
# widths Z22_W (default 4400,1310,131,13.1 pc proper), nearest-neighbour splatting as in chemfix_v5_clean.py; plus DM column-density maps (all particles, mass-weighted) at Z22_WDM (1310,4400).
import sys, os, h5py, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
tag, snap, out = sys.argv[1:4]; cen = np.array(sys.argv[4:7], float)
f = h5py.File(snap, "r"); A = dict(f.attrs); L = A["L"]; PC = L * 1e6 / (A["h"] * (1 + A["z"]))
gx = np.c_[f["g_x"][:], f["g_y"][:], f["g_z"][:]]; dx = f["g_dx"][:]; rho = f["g_rho"][:]; nH = A["nHm"] * rho; T = f["g_T"][:]; xH2 = f["g_xH2"][:]; r2 = nH**2
dxmin_pc = dx.min() * PC
def project(w, ax, npx):
    a1, a2 = [a for a in range(3) if a != ax]; half = w / 2 / PC; p = w / npx / PC; lo = cen - half; hi = cen + half
    m = (gx[:, ax] + dx / 2 > lo[ax]) & (gx[:, ax] - dx / 2 < hi[ax]) & (gx[:, a1] + dx / 2 > lo[a1]) & (gx[:, a1] - dx / 2 < hi[a1]) & (gx[:, a2] + dx / 2 > lo[a2]) & (gx[:, a2] - dx / 2 < hi[a2])
    i = np.where(m)[0]; ov = np.minimum(gx[i, ax] + dx[i] / 2, hi[ax]) - np.maximum(gx[i, ax] - dx[i] / 2, lo[ax])
    l1 = np.round((gx[i, a1] - dx[i] / 2 - lo[a1]) / p).astype(int); l2 = np.round((gx[i, a2] - dx[i] / 2 - lo[a2]) / p).astype(int)
    c1 = np.maximum(1, np.round((gx[i, a1] + dx[i] / 2 - lo[a1]) / p).astype(int) - l1); c2 = np.maximum(1, np.round((gx[i, a2] + dx[i] / 2 - lo[a2]) / p).astype(int) - l2)
    wgt = r2[i] * ov * (dx[i] / p) ** 2 / (c1 * c2); acc = [np.zeros(npx * npx) for _ in range(4)]; vals = [np.ones(len(i)), nH[i], T[i], xH2[i]]
    for a in range(int(c1.max())):
        for b in range(int(c2.max())):
            g = (a < c1) & (b < c2); ii = l1 + a; jj = l2 + b; g &= (ii >= 0) & (ii < npx) & (jj >= 0) & (jj < npx)
            k = jj[g] * npx + ii[g]
            for q in range(4): acc[q] += np.bincount(k, weights=(wgt * vals[q])[g], minlength=npx * npx)
    with np.errstate(divide="ignore", invalid="ignore"): return [(acc[q] / acc[0]).reshape(npx, npx) for q in (1, 2, 3)], a1, a2
def nice(l): return next(x for x in [1000, 500, 200, 100, 50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01] if x <= l)
anames = ["x", "y", "z"]; rows = [(r"log $\langle n_H\rangle_{\rho^2}$ [cm$^{-3}$]", "viridis"), (r"log $\langle T\rangle_{\rho^2}$ [K]", "inferno"), (r"log $\langle x_{H_2}\rangle_{\rho^2}$", "cividis")]
def save(fig, name):
    fig.savefig(name + ".png", dpi=100); plt.close(fig); im_ = Image.open(name + ".png").convert("RGB"); im_.save(name + ".jpg", quality=90); os.remove(name + ".png"); print("wrote", name + ".jpg", im_.size, flush=True)
def figure(w, npx, name, title):
    P = [project(w, a, npx) for a in range(3)]
    fig, axs = plt.subplots(3, 3, figsize=(11.6, 10.3), dpi=100, gridspec_kw=dict(left=0.02, right=0.88, top=0.93, bottom=0.07, wspace=0.03, hspace=0.05))
    for r in range(3):
        li = []
        for a in range(3):
            with np.errstate(divide="ignore", invalid="ignore"): li.append(np.log10(np.where(P[a][0][r] > 0, P[a][0][r], np.nan)))
        fin = np.concatenate([x[np.isfinite(x)] for x in li]); lo_, hi_ = np.percentile(fin, [1, 99.9]) if fin.size else (0, 1)
        if hi_ <= lo_: hi_ = lo_ + 1e-3
        cmap = plt.get_cmap(rows[r][1]).copy(); cmap.set_bad("0.8")
        for a in range(3):
            ax = axs[r, a]; im = ax.imshow(li[a], origin="lower", extent=[-w / 2, w / 2] * 2, cmap=cmap, vmin=lo_, vmax=hi_, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([]); Lb = nice(0.3 * w)
            ax.plot([-0.42 * w, -0.42 * w + Lb], [-0.42 * w] * 2, "w-", lw=3); ax.text(-0.42 * w, -0.40 * w, f"{Lb:g} pc", color="w", fontsize=9, va="bottom")
            if r == 0: ax.set_title(f"along {anames[a]} (axes {anames[P[a][1]]},{anames[P[a][2]]})", fontsize=9)
        cb = fig.colorbar(im, ax=axs[r, :], fraction=0.02, pad=0.01); cb.set_label(rows[r][0], fontsize=8)
    fig.suptitle(title, fontsize=9, y=0.985); fig.text(0.02, 0.012, f"finest gas cell = {dxmin_pc:.4g} pc (level {int(f['g_l'][:].max())}); image grid {npx}x{npx} px = {w / npx:.4g} pc/px, nearest neighbour; grey = no gas cell; colour range 1-99.9 percentile (per row, shared by the 3 axes)", fontsize=7, va="bottom")
    save(fig, name)
px = [f["p" + a][:] for a in "xyz"]; Vp = f["V"][:] * A["Omega_m"] * 2.775366e11 / A["h"]
def dm_figure(w, npx, name, title):
    fig, axs = plt.subplots(1, 3, figsize=(11.6, 4.3), dpi=100, gridspec_kw=dict(left=0.02, right=0.9, top=0.88, bottom=0.04, wspace=0.03)); ims = []
    for ax_ in range(3):
        a1, a2 = [a for a in range(3) if a != ax_]; half = w / 2 / PC; s = []
        d = [((px[i] - cen[i] + 0.5) % 1.0 - 0.5) for i in range(3)]; m = (np.abs(d[ax_]) < half) & (np.abs(d[a1]) < half) & (np.abs(d[a2]) < half)
        H = np.histogram2d(d[a2][m] * PC, d[a1][m] * PC, bins=npx, range=[[-w / 2, w / 2]] * 2, weights=Vp[m])[0] / (w / npx) ** 2   # Msun/pc^2
        with np.errstate(divide="ignore"): li = np.log10(np.where(H > 0, H, np.nan))
        ims.append((li, a1, a2))
    fin = np.concatenate([x[0][np.isfinite(x[0])] for x in ims]); lo_, hi_ = np.percentile(fin, [1, 99.9])
    cmap = plt.get_cmap("magma").copy(); cmap.set_bad("0.8")
    for a, (li, a1, a2) in enumerate(ims):
        ax = axs[a]; im = ax.imshow(li, origin="lower", extent=[-w / 2, w / 2] * 2, cmap=cmap, vmin=lo_, vmax=hi_, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); Lb = nice(0.3 * w)
        ax.plot([-0.42 * w, -0.42 * w + Lb], [-0.42 * w] * 2, "w-", lw=3); ax.text(-0.42 * w, -0.40 * w, f"{Lb:g} pc", color="w", fontsize=9, va="bottom"); ax.set_title(f"DM, along {anames[a]}", fontsize=9)
    cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01); cb.set_label(r"log $\Sigma_{DM}$ [M$_\odot$ pc$^{-2}$]", fontsize=8)
    fig.suptitle(title, fontsize=9, y=0.98); save(fig, name)
hdr = f"{tag} z={A['z']:.3f} n_H,max={A['nHmax']:.2e}: rho^2-weighted projections, depth = width"
for w in [float(x) for x in os.environ.get("Z22_W", "4400,1310,131,13.1").split(",") if x]:
    figure(w, 512, f"{out}/{tag}_proj_w{w:g}pc", hdr + f", width {w:g} pc, centred on the host halo")
for w in [float(x) for x in os.environ.get("Z22_WDM", "1310,4400").split(",")]:
    dm_figure(w, 160, f"{out}/{tag}_dm_w{w:g}pc", f"{tag} z={A['z']:.3f}: DM column density (all tiers, 160 px), depth = width, width {w:g} pc, centred on the host halo")
