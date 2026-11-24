# c9d_plot.py <slices.h5> <outprefix>   -- one figure per zoom: 3 planes (x,y,z slices through the densest cell) x 4 rows (log n_H, log T, log x_H2, log x_HD)
import sys, h5py, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
f = h5py.File(sys.argv[1], "r"); out = sys.argv[2]; TAG = sys.argv[3] if len(sys.argv) > 3 else "c9d"; A = f.attrs
rows = [("nH", r"log $n_H$ [cm$^{-3}$]", "viridis", tuple(float(v) for v in __import__("os").environ.get("NH_RANGE", "-1,5.5").split(","))), ("T", "log T [K]", "inferno", (1.0, 4.0)),
        ("xH2", r"log $x_{H_2}$", "cividis", (-7.0, -2.0)), ("xHD", r"log $x_{HD}$", "magma", (-13.0, -6.0))]
if "vmag" in f["z1/p1"]: rows.append(("vmag", r"log $|v_{gas}|$ [km/s] (in the frame)", "plasma", (-1.0, 1.5)))
planes = A["planes"]; W = A["widths_kpch"]; vbc = np.array(A["vbc"]); off = np.array(A["dm_centre_offset_kpch"]); R200 = A["R200_ckpch"]
names = ["x-slice (y,z)", "y-slice (x,z)", "z-slice (x,y)"]
NHR = [tuple(float(v) for v in r.split(",")) for r in __import__("os").environ["NH_RANGES"].split(";")] if "NH_RANGES" in __import__("os").environ else None  # per-zoom log nH ranges "lo,hi;lo,hi;lo,hi"
SUF = __import__("os").environ.get("OUT_SUFFIX", "")
for zi, w in enumerate(W, 1):
    if NHR: rows[0] = rows[0][:3] + (NHR[zi-1],)
    fig, axs = plt.subplots(len(rows), 3, figsize=(9.4, min(3.15 * len(rows), 12.6)), dpi=100, gridspec_kw=dict(left=0.04, right=0.93, top=0.93, bottom=0.025, wspace=0.04, hspace=0.07))
    for ri, (key, lab, cm, (lo, hi)) in enumerate(rows):
        for pi in range(3):
            ax = axs[ri, pi]; img = f[f"z{zi}/p{pi+1}/{key}"][...]
            with np.errstate(divide="ignore", invalid="ignore"): li = np.log10(np.where(img > 0, img, np.nan))
            cmap = plt.get_cmap(cm).copy(); cmap.set_bad("0.85")
            im = ax.imshow(li, origin="lower", extent=[-w/2, w/2, -w/2, w/2], cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            h, v, n = planes[:, pi] - 1
            ax.set_xticks([]); ax.set_yticks([])
            if ri == 0: ax.set_title(names[pi], fontsize=11)
            # DM centre + R200 circle (sphere cut by the plane)
            cx, cy, dn = off[h], off[v], off[n]
            ax.plot([cx], [cy], marker="+", color="w", ms=14, mew=1.5)
            ax.plot([0], [0], marker="o", mfc="none", mec="w", ms=6, mew=1)
            rr = np.sqrt(max(R200**2 - dn**2, 0.0))
            if rr > 0: ax.add_patch(Circle((cx, cy), rr, fill=False, ec="w", ls="--", lw=1.2))
            ax.set_xlim(-w/2, w/2); ax.set_ylim(-w/2, w/2)
            # v_bc arrow (projected, unit length 0.16 w)
            vp = np.array([vbc[h], vbc[v]]); nv = np.linalg.norm(vp)
            if nv > 0.05 * np.linalg.norm(vbc):
                d = vp / np.linalg.norm(vbc) * 0.2 * w; x0, y0 = -0.38 * w, 0.38 * w - (0 if d[1] > 0 else 0)
                ax.annotate("", xy=(x0 + d[0], y0 + d[1]), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="w", lw=2))
                if ri == 0 and pi == 0: ax.text(x0, y0 + 0.04 * w, r"$v_{bc}$", color="w", fontsize=10)
            # scale bar
            L = [100, 50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005]; Lb = next(l for l in L if l <= 0.3 * w)
            ax.plot([-0.42 * w, -0.42 * w + Lb], [-0.42 * w] * 2, "w-", lw=3)
            ax.text(-0.42 * w, -0.40 * w, f"{Lb:g} ckpc/h", color="w", fontsize=9, va="bottom", bbox=dict(fc="k", ec="none", alpha=0.5, pad=1))
        cb = fig.colorbar(im, ax=axs[ri, :], fraction=0.015, pad=0.01); cb.set_label(lab + f"  [fixed {lo:g}..{hi:g}]", fontsize=9)
    fig.suptitle(f"{TAG}  z = {A['z']:.3f}   $n_{{H,max}}$ = {A['nHmax']:.2e} cm$^{{-3}}$   $M_{{200m}}$ = {A['M200_msun']:.2e} M$_\\odot$   $R_{{200}}$ = {R200:.3f} ckpc/h ({A['R200_pkpc']:.3f} pkpc)\n"
                 f"slice width {w:g} ckpc/h centred on the densest cell;  + = DM centre, dashed = $R_{{200}}$, arrow = $v_{{bc}}$ direction (|v_bc|={A['vbc_now']:.2f} km/s)", fontsize=8, y=0.992)
    fig.savefig(f"{out}_zoom{zi}_{w:g}kpch{SUF}.png", dpi=100); 
    from PIL import Image
    Image.open(f"{out}_zoom{zi}_{w:g}kpch{SUF}.png").convert("RGB").save(f"{out}_zoom{zi}_{w:g}kpch{SUF}.jpg", quality=85); plt.close(fig)
print("done")
