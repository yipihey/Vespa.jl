# t3_dmproj.py <dm.h5 (t3_dmproj_dump.jl)> <slices.h5 (c9d_slices.jl)> <outprefix>
# DM surface-density projections through CUBES (depth = width) centred on the densest gas cell, 3 axes x 3 zoom widths (20, 2, 0.2 ckpc/h), mass-weighted with tier masses.
# Deposit: adaptive SPH-like smoothing -- each particle spread with a 2D cubic-spline kernel (support radius = distance to its 32nd nearest neighbour in 3D, floored at 1.5 px;
# ZOOM-specific cube members only; kernel mass kept whole, spill outside the panel is lost); particles whose support < 1.5 px (the dense/bulk case) use plain CIC.
import sys, h5py, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.spatial import cKDTree
from PIL import Image
NB = 32; NPX = 400
d = h5py.File(sys.argv[1], "r"); s = h5py.File(sys.argv[2], "r"); out = sys.argv[3]; A = s.attrs
L = d.attrs["L"] * 1000.0; cp = np.array(d.attrs["cpeak"]); h = d.attrs["h"]
P = np.stack([d["px"][...], d["py"][...], d["pz"][...]], 1); M = d["mass"][...]
planes = np.array(A["planes"]) - 1; W = A["widths_kpch"]; off = np.array(A["dm_centre_offset_kpch"]); R200 = A["R200_ckpch"]; vbc = np.array(A["vbc"])
rel = (((P - cp + 0.5) % 1.0) - 0.5) * L                      # comoving kpc/h relative to the densest gas cell
tree = cKDTree(rel)
RNG = [tuple(float(v) for v in r.split(",")) for r in __import__("os").environ.get("SIG_RANGES", "").split(";")] if __import__("os").environ.get("SIG_RANGES") else None
def cs2d(q):                                                  # 2D cubic spline, support q=r/H<1 -> normalised 1/(pi H^2)*...
    q = 2 * q; return np.where(q < 1, 1 - 1.5*q**2 + 0.75*q**3, np.where(q < 2, 0.25*(2 - q)**3, 0.0))
KN = 40 / (7 * np.pi)                                         # integral of the above over the plane in units of (H/2)^2 -> normalised below numerically
def splat(x, y, m, hs, w):
    pix = w / NPX; img = np.zeros((NPX, NPX)); gx = (x + w/2) / pix - 0.5; gy = (y + w/2) / pix - 0.5
    hp = hs / pix; small = hp < 1.5
    # CIC
    xs, ys, ms = gx[small], gy[small], m[small]; i0 = np.floor(xs).astype(int); j0 = np.floor(ys).astype(int); fx = xs - i0; fy = ys - j0
    for di, wx in ((0, 1 - fx), (1, fx)):
        for dj, wy in ((0, 1 - fy), (1, fy)):
            ii = i0 + di; jj = j0 + dj; ok = (ii >= 0) & (ii < NPX) & (jj >= 0) & (jj < NPX)
            np.add.at(img, (jj[ok], ii[ok]), (ms * wx * wy)[ok])
    for k in np.where(~small)[0]:
        r = hp[k]; ri = int(np.ceil(r)); ic = int(round(gx[k])); jc = int(round(gy[k]))
        a0, a1 = max(ic - ri, 0), min(ic + ri + 1, NPX); b0, b1 = max(jc - ri, 0), min(jc + ri + 1, NPX)
        if a0 >= a1 or b0 >= b1: continue
        X, Y = np.meshgrid(np.arange(a0, a1), np.arange(b0, b1)); q = np.hypot(X - gx[k], Y - gy[k]) / r
        ker = cs2d(q); sm = ker.sum()
        if sm > 0:                                            # normalise over the FULL (unclipped) kernel footprint so spill outside the panel is lost, not renormalised
            XX, YY = np.meshgrid(np.arange(-ri - 1, ri + 2), np.arange(-ri - 1, ri + 2)); full = cs2d(np.hypot(XX - (gx[k]-round(gx[k])), YY - (gy[k]-round(gy[k]))) / r).sum()
            img[b0:b1, a0:a1] += m[k] * ker / full
    return img / pix**2                                       # Msun per (ckpc/h)^2
names = ["x-projection (y,z)", "y-projection (x,z)", "z-projection (x,y)"]
for zi, w in enumerate(W, 1):
    sel = np.where(np.all(np.abs(rel) < w/2, axis=1))[0]; N = len(sel)
    dk, _ = tree.query(rel[sel], k=NB + 1); hs = np.maximum(dk[:, -1], 1.5 * w / NPX)   # support radius = 32-NN distance
    imgs = []
    for pi in range(3):
        hh, vv, nn = planes[pi]; imgs.append(splat(rel[sel, hh], rel[sel, vv], M[sel], hs, w))
    allv = np.concatenate([im[im > 0].ravel() for im in imgs]); lo, hi = np.percentile(np.log10(allv), [2, 99.8])
    print(f"zoom{zi} w={w} N={N} Mcube={M[sel].sum():.3e} Msun  log Sigma pct2/99.8 = {lo:.2f} {hi:.2f}  min/med/max h_sm = {hs.min():.4f} {np.median(hs):.4f} {hs.max():.4f} ckpc/h  CICfrac={(hs/(w/NPX) < 1.5).mean():.2f}", flush=True)
    if RNG: lo, hi = RNG[zi-1]
    else: lo, hi = np.floor(lo*2)/2, np.ceil(hi*2)/2
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.6), dpi=100, gridspec_kw=dict(left=0.01, right=0.92, top=0.86, bottom=0.01, wspace=0.03))
    for pi in range(3):
        ax = axs[pi]; img = imgs[pi]; hh, vv, nn = planes[pi]
        with np.errstate(divide="ignore"): li = np.log10(np.where(img > 0, img, np.nan))
        cm = plt.get_cmap("magma").copy(); cm.set_bad("k")
        im = ax.imshow(li, origin="lower", extent=[-w/2, w/2, -w/2, w/2], cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(names[pi], fontsize=11)
        cx, cy = off[hh], off[vv]
        ax.plot([cx], [cy], marker="+", color="c", ms=14, mew=1.5); ax.plot([0], [0], marker="o", mfc="none", mec="w", ms=6, mew=1)
        ax.add_patch(Circle((cx, cy), R200, fill=False, ec="c", ls="--", lw=1.2))
        vp = np.array([vbc[hh], vbc[vv]])
        if np.linalg.norm(vp) > 0.05 * np.linalg.norm(vbc):
            dd = vp / np.linalg.norm(vbc) * 0.2 * w; x0, y0 = -0.38 * w, 0.38 * w
            ax.annotate("", xy=(x0 + dd[0], y0 + dd[1]), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="w", lw=2))
            if pi == 0: ax.text(x0, y0 + 0.04 * w, r"$v_{bc}$", color="w", fontsize=10)
        for Lb in [100, 50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02]:
            if Lb <= 0.3 * w: break
        ax.plot([-0.42*w, -0.42*w + Lb], [-0.42*w]*2, "w-", lw=3); ax.text(-0.42*w, -0.40*w, f"{Lb:g} ckpc/h", color="w", fontsize=9, va="bottom", bbox=dict(fc="k", ec="none", alpha=0.5, pad=1))
        ax.set_xlim(-w/2, w/2); ax.set_ylim(-w/2, w/2)
        ax.text(0.97, 0.03, f"N = {N}", transform=ax.transAxes, color="w", fontsize=10, ha="right", va="bottom", bbox=dict(fc="k", ec="none", alpha=0.5, pad=1))
    cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01); cb.set_label(r"log $\Sigma_{DM}$ [M$_\odot$ (ckpc/h)$^{-2}$]  (range %.1f..%.1f)" % (lo, hi), fontsize=9)
    fig.suptitle(f"t3  z = {A['z']:.1f}  DM projection through a {w:g}$^3$ (ckpc/h)$^3$ cube on the densest gas cell, tier-mass weighted, "
                 + ("CIC" if (hs/(w/NPX) < 1.5).all() else f"CIC + adaptive {NB}-NN cubic-spline smoothing") + "\n"
                 f"$M_{{cube}}$ = {M[sel].sum():.3e} M$_\\odot$;  cyan + = DM centre, dashed = $R_{{200}}$ = {R200:.3f} ckpc/h, arrow = $v_{{bc}}$ direction;  white o = gas peak", fontsize=9, y=0.985)
    fn = f"{out}_zoom{zi}"; fig.savefig(fn + ".png", dpi=100); plt.close(fig)
    Image.open(fn + ".png").convert("RGB").save(fn + ".jpg", quality=88)
