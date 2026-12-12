#!/usr/bin/env python3
# abn02_zoom.py <proj.h5> <out_prefix> -- ABN02 Fig.1-style 6-panel zoom sequence (density-weighted projections from abn02_proj.jl): <n_H> and <T>.
import sys, h5py, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
f = h5py.File(sys.argv[1], "r"); outp = sys.argv[2]; W = f.attrs["widths_pc"]; P = len(W)
def wlab(w): return f"{w/1000:g} kpc" if w >= 1000 else (f"{w:g} pc" if w >= 1 else f"{w:g} pc ({w*206265:,.0f} AU)" if w < 0.5 else f"{w:g} pc")
def nice(w): return max([x for x in (1000, 500, 200, 100, 50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001) if x <= w / 3.0] or [w / 4])
def blab(w): return f"{w:g} pc" if w >= 1 else f"{w:g} pc"
def slab(w): return f"depth {wlab(w)}"
def fig(key, label, cmap, outname, fixed=None, logv=True):
    F = plt.figure(figsize=(10.5, 7.5)); gs = F.add_gridspec(4, 3, height_ratios=[1, 0.045, 1, 0.045], left=0.02, right=0.975, top=0.99, bottom=0.06, wspace=0.10, hspace=0.30)
    axs = [F.add_subplot(gs[2 * (p // 3), p % 3]) for p in range(P)]; caxs = [F.add_subplot(gs[2 * (p // 3) + 1, p % 3]) for p in range(P)]
    for p in range(P):
        a = axs[p]; g = f[f"p{p+1}"]; im = np.array(g[key], dtype=float); cov = np.array(g["depth_frac"])
        im = np.where(np.isfinite(im) & (im > 0), im, np.nan); v = np.log10(im) if logv else im
        if fixed is not None: lo, hi = fixed
        else: lo, hi = np.nanpercentile(v, 1), np.nanpercentile(v, 99.9); lo = np.floor(lo * 2) / 2; hi = np.ceil(hi * 2) / 2
        cmo = plt.get_cmap(cmap).copy(); cmo.set_bad("0.25")
        s = a.imshow(v, origin="lower", extent=(-W[p] / 2, W[p] / 2, -W[p] / 2, W[p] / 2), cmap=cmo, vmin=lo, vmax=hi, interpolation="bilinear")
        a.set_xticks([]); a.set_yticks([])
        if p < P - 1:
            q = W[p + 1] / 2; a.add_patch(Rectangle((-q, -q), 2 * q, 2 * q, fill=False, ec="w", lw=1.0))
        sb = nice(W[p]); x0 = -W[p] / 2 * 0.86; y0 = -W[p] / 2 * 0.86
        a.plot([x0, x0 + sb], [y0, y0], color="w", lw=2.2, solid_capstyle="butt"); a.text(x0 + sb / 2, y0 + W[p] * 0.02, blab(sb), color="w", ha="center", va="bottom", fontsize=9)
        a.text(0.04, 0.95, "ABCDEF"[p], color="w", fontsize=15, fontweight="bold", transform=a.transAxes, va="top")
        a.text(0.96, 0.95, f"{wlab(W[p])}", color="w", fontsize=10, transform=a.transAxes, va="top", ha="right")
        cb = F.colorbar(s, cax=caxs[p], orientation="horizontal"); cb.ax.tick_params(labelsize=8); cb.ax.xaxis.set_major_locator(plt.MultipleLocator(1.0 if hi - lo > 4 else 0.5)); cb.set_label(label, fontsize=9)
        if cov.min() < 0.9: print(f"panel {p+1}: min depth coverage {cov.min():.2f}")
    F.savefig(outp + outname + ".png", dpi=200); F.savefig(outp + outname + ".pdf"); plt.close(F)
fig("nH", r"$\log\,\langle n_{\rm H}\rangle_m$ [cm$^{-3}$]", "viridis", "_density")
fig("T", r"$\log\,\langle T\rangle_m$ [K]", "inferno", "_temperature")
fig("xH2", r"$\log\,\langle x_{\rm H_2}\rangle_m$", "cividis", "_xH2")
