# c9d_plot_pc.py <slices.h5> <outprefix> [TAG]  -- as c9d_plot.py but all lengths in PROPER pc; rows nH,T,xH2,xHD,|v|; per-zoom nH ranges;
# the deepest zoom overlays AMR level-change boundaries (colour = finer level) and a level legend.  JPEG <= 1280 px.
import sys, h5py, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image
f = h5py.File(sys.argv[1], "r"); out = sys.argv[2]; TAG = sys.argv[3] if len(sys.argv) > 3 else "n2"; A = f.attrs
PC = A["R200_pkpc"] / A["R200_ckpch"] * 1000.0        # proper pc per comoving kpc/h = 1000/(h(1+z))
NH = [(-2.5, 0.0), (-1.5, 1.5), (0.5, 3.5), (1.5, 6.0)]
rows = [("nH", r"log $n_H$ [cm$^{-3}$]", "viridis", None), ("T", "log T [K]", "inferno", (1.0, 4.0)), ("xH2", r"log $x_{H_2}$", "cividis", (-7.0, -2.0)),
        ("xHD", r"log $x_{HD}$", "magma", (-10.0, -5.0)), ("vmag", r"log $|v_{gas}|$ [km/s]", "plasma", (0.5, 1.5))]
planes = A["planes"]; W = A["widths_kpch"]; off = np.array(A["dm_centre_offset_kpch"]); R200 = A["R200_ckpch"]; dxl = A["dx_levels_kpch"]; lev = A["levels"]
names = ["x-slice (y,z)", "y-slice (x,z)", "z-slice (x,y)"]
def nice(l): return next(x for x in [1000, 500, 200, 100, 50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05] if x <= l)
for zi, wc in enumerate(W, 1):
    w = wc * PC
    fig, axs = plt.subplots(5, 3, figsize=(9.4, 12.6), dpi=100, gridspec_kw=dict(left=0.04, right=0.93, top=0.93, bottom=0.025, wspace=0.04, hspace=0.07))
    for ri, (key, lab, cm, rng) in enumerate(rows):
        lo, hi = NH[zi-1] if key == "nH" else rng
        for pi in range(3):
            ax = axs[ri, pi]; img = f[f"z{zi}/p{pi+1}/{key}"][...]
            with np.errstate(divide="ignore", invalid="ignore"): li = np.log10(np.where(img > 0, img, np.nan))
            cmap = plt.get_cmap(cm).copy(); cmap.set_bad("0.85")
            im = ax.imshow(li, origin="lower", extent=[-w/2, w/2, -w/2, w/2], cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            h, v, n = planes[:, pi] - 1
            ax.set_xticks([]); ax.set_yticks([])
            if ri == 0: ax.set_title(names[pi], fontsize=11)
            cx, cy, dn = off[h]*PC, off[v]*PC, off[n]*PC
            ax.plot([cx], [cy], marker="+", color="w", ms=14, mew=1.5); ax.plot([0], [0], marker="o", mfc="none", mec="w", ms=6, mew=1)
            rr = np.sqrt(max((R200*PC)**2 - dn**2, 0.0))
            if rr > 0: ax.add_patch(Circle((cx, cy), rr, fill=False, ec="w", ls="--", lw=1.2))
            if zi == 4:   # AMR level boundaries
                L = f[f"z{zi}/p{pi+1}/level"][...].astype(float); xs = np.linspace(-w/2, w/2, L.shape[1])
                lv = sorted(set(np.unique(L).astype(int)) - {-1})
                cols = plt.get_cmap("tab10")
                for k, l in enumerate(lv[1:]):
                    ax.contour(xs, xs, (L >= l).astype(float), levels=[0.5], colors=[cols(k)], linewidths=1.0)
            ax.set_xlim(-w/2, w/2); ax.set_ylim(-w/2, w/2)
            Lb = nice(0.3 * w); ax.plot([-0.42*w, -0.42*w + Lb], [-0.42*w]*2, "w-", lw=3)
            ax.text(-0.42*w, -0.40*w, f"{Lb:g} pc", color="w", fontsize=9, va="bottom", bbox=dict(fc="k", ec="none", alpha=0.5, pad=1))
        cb = fig.colorbar(im, ax=axs[ri, :], fraction=0.015, pad=0.01); cb.set_label(lab + f"  [{lo:g}..{hi:g}]", fontsize=9)
    sub = f"slice width {w:.3g} pc proper ({wc:g} ckpc/h) centred on the densest cell;  + = DM centre, dashed = $R_{{200}}$"
    if zi == 4:
        l0 = int(lev[-1]); sub += f"\ncontours: AMR level boundaries (colours tab10, levels {', '.join(str(int(l)) for l in lev if l >= 15)}); finest cell = {dxl[-1]*PC:.4f} pc (level {l0}), {wc/dxl[-1]:.0f} finest cells across"
    fig.suptitle(f"{TAG}  z = {A['z']:.3f}   $n_{{H,max}}$ = {A['nHmax']:.2e} cm$^{{-3}}$   $M_{{200m}}$ = {A['M200_msun']:.2e} M$_\\odot$   $R_{{200}}$ = {R200*PC:.1f} pc (proper)\n" + sub, fontsize=8, y=0.992)
    wp = f"{w:.3g}pc"; png = f"{out}_zoom{zi}_{wp}.png"; fig.savefig(png, dpi=100); plt.close(fig)
    im_ = Image.open(png).convert("RGB"); im_.thumbnail((1280, 1280)); im_.save(png[:-3] + "jpg", quality=88)
    import os; os.remove(png)
print("PC per ckpc/h", PC)
