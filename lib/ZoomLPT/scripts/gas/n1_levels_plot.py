# n1_levels_plot.py <lev.h5> <outprefix> <tag> -- per zoom: 3 planes x (AMR level [discrete], lamJ/dx, log nH) + boundary overlays (Jeans region, GAS_TGTR sphere, tier-0 envelope, level-cap contour)
import sys, h5py, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import ListedColormap, BoundaryNorm
from PIL import Image
f = h5py.File(sys.argv[1], "r"); out = sys.argv[2]; TAG = sys.argv[3]; A = f.attrs
planes = A["planes"]; W = A["widths_kpch"]; cap = int(A["lcap"])
names = ["x-slice (y,z)", "y-slice (x,z)", "z-slice (x,y)"]
geo = [("reg_off", "reg_R", "c", "Jeans region (GAS_JRAD)"), ("tgt_off", "tgt_R", "m", "target sphere (GAS_TGTR)"), (None, "env_R", "y", "tier-0 envelope")]
for zi, w in enumerate(W, 1):
    lv = [f[f"z{zi}/p{p}/level"][...] for p in (1, 2, 3)]
    lmin = max(min(int(l[l >= 0].min()) for l in lv), 0); lmax = cap + (1 if any((l == cap).any() for l in lv) else 0)
    lmax = max(max(int(l.max()) for l in lv), cap); levs = list(range(lmin, lmax + 1))
    cm = ListedColormap(plt.get_cmap("turbo")(np.linspace(0.05, 0.95, len(levs)))); norm = BoundaryNorm(np.arange(lmin - .5, lmax + 1.5), cm.N)
    rows = [("level", "AMR level", cm, norm), ("ljd", r"$\lambda_J/\Delta x$ (log)", "RdYlBu", None), ("nH", r"log $n_H$ [cm$^{-3}$]", "viridis", None)]
    fig, axs = plt.subplots(3, 3, figsize=(9.4, 9.6), dpi=100, gridspec_kw=dict(left=0.04, right=0.9, top=0.92, bottom=0.025, wspace=0.04, hspace=0.07))
    for ri, (key, lab, cmap, nrm) in enumerate(rows):
        for pi in range(3):
            ax = axs[ri, pi]; img = f[f"z{zi}/p{pi+1}/{key}"][...].astype(float)
            if key == "level": img = np.ma.masked_less(img, 0); im = ax.imshow(img, origin="lower", extent=[-w/2, w/2, -w/2, w/2], cmap=cmap, norm=nrm, interpolation="nearest")
            elif key == "ljd":
                im = ax.imshow(np.log10(img), origin="lower", extent=[-w/2, w/2, -w/2, w/2], cmap=cmap, vmin=np.log10(8), vmax=np.log10(128), interpolation="nearest")
                ax.contour(np.log10(img), levels=[np.log10(32)], extent=[-w/2, w/2, -w/2, w/2], colors="k", linewidths=1.0, origin="lower")
            else: im = ax.imshow(np.log10(np.where(img > 0, img, np.nan)), origin="lower", extent=[-w/2, w/2, -w/2, w/2], cmap=cmap, interpolation="nearest")
            h, v, n = planes[:, pi] - 1
            ax.contour((lv[pi] >= cap).astype(float), levels=[0.5], extent=[-w/2, w/2, -w/2, w/2], colors="w", linewidths=1.2, origin="lower")   # level-cap boundary
            ax.plot([0], [0], marker="+", color="w", ms=10, mew=1.2)
            for ko, kr, col, lbl in geo:
                o = np.array(A[ko]) if ko else np.array(A["reg_off"]); R = float(A[kr]); dn = o[n]; rr = np.sqrt(max(R**2 - dn**2, 0.0))
                if rr > 0: ax.add_patch(Circle((o[h], o[v]), rr, fill=False, ec=col, lw=1.5))
            ax.set_xlim(-w/2, w/2); ax.set_ylim(-w/2, w/2); ax.set_xticks([]); ax.set_yticks([])
            if ri == 0: ax.set_title(names[pi], fontsize=11)
            Lb = next(l for l in [100, 50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01] if l <= 0.3 * w)
            ax.plot([-0.42 * w, -0.42 * w + Lb], [-0.42 * w] * 2, "w-", lw=3); ax.text(-0.42 * w, -0.40 * w, f"{Lb:g} ckpc/h", color="w", fontsize=8, bbox=dict(fc="k", ec="none", alpha=0.5, pad=1))
        cb = fig.colorbar(im, ax=axs[ri, :], fraction=0.015, pad=0.01); cb.set_label(lab, fontsize=9)
        if key == "level": cb.set_ticks(levs)
        if key == "ljd": cb.set_ticks(np.log10([8, 16, 32, 64, 128])); cb.set_ticklabels(["8", "16", "32", "64", "128"])
    d = lambda ko, kr: float(A[kr]) - np.linalg.norm(np.array(A[ko]))
    fig.suptitle(f"{TAG}  z={A['z']:.3f}  n_H,max={A['nHmax']:.2e};  slice {w:g} ckpc/h through densest cell (+).  white = level-{cap} (cap) boundary, black = $\\lambda_J/\\Delta x$=32\n"
                 f"edge distances from core: Jeans region {d('reg_off','reg_R'):.1f}, target sphere {d('tgt_off','tgt_R'):.1f}, tier-0 env {float(A['env_R']) - np.linalg.norm(np.array(A['reg_off'])):.1f} ckpc/h (circles cyan/magenta/yellow; off-frame when > w/2)", fontsize=8, y=0.995)
    fn = f"{out}_zoom{zi}_{w:g}kpch.png"; fig.savefig(fn, dpi=100); Image.open(fn).convert("RGB").save(fn[:-4] + ".jpg", quality=85); plt.close(fig)
    import os; os.remove(fn)
print("done")
