#!/usr/bin/env python3
# chemfix_v2_figs.py TAG SNAP.h5 HALOS.npy OUTDIR HOSTCENTRE_x,y,z  -- slices centred on the host halo (R200 dashed), tracker core_c, run-time-plot DM centre, neighbour halos; wide zoom; DM projection.  Proper pc, JPEG <= 1280 px.  CPU only.
import os, sys, h5py, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image
tag, snap, halos, out, hc = sys.argv[1:6]; hc = np.array([float(v) for v in hc.split(",")])
OLDC = {"1e6": [0.48697265809860774, 0.5051186459076, 0.5046232587473404], "1e7": [0.48697907836348914, 0.5051135086902866, 0.5046095682515039]}.get(tag.split("_")[-1]) if tag.startswith("C_") else None   # run-C plot centre (orange ^); only drawn for run C
f = h5py.File(snap, "r"); A = dict(f.attrs); L = A["L"]; PC = L * 1e6 / (A["h"] * (1 + A["z"])); cp = np.array(A["cpeak"]); core = np.array(A["core_c"])
H = np.load(halos); H = H[np.isfinite(H[:, 5])]                      # cols: d_gas, nFoF, cx, cy, cz, R200[pc], M200, N200, comp0..5, d_core
host = H[np.argmin(np.linalg.norm(H[:, 2:5] - hc, axis=1))]; Rh = host[5]; Mh = host[6]
gx = np.c_[f["g_x"][:], f["g_y"][:], f["g_z"][:]]; gdx = f["g_dx"][:]; gl = f["g_l"][:]; nH = A["nHm"] * f["g_rho"][:]; T = f["g_T"][:]; xH2 = f["g_xH2"][:]
keyf = lambda i, j, k: i.astype(np.int64) + (j.astype(np.int64) << 21) + (k.astype(np.int64) << 42)
lv = {}
for l in np.unique(gl)[::-1]:
    m = np.where(gl == l)[0]; dx = gdx[m[0]]; k = keyf(*(np.floor(gx[m, a] / dx).astype(np.int64) for a in range(3))); o = np.argsort(k); lv[l] = (dx, k[o], m[o])
def sample(P):
    idx = -np.ones(len(P), int)
    for l, (dx, k, m) in lv.items():
        kk = keyf(*(np.floor(P[:, a] / dx).astype(np.int64) for a in range(3))); pos = np.clip(np.searchsorted(k, kk), 0, len(k) - 1); ok = (k[pos] == kk) & (idx < 0); idx[ok] = m[pos[ok]]
    return idx
rows = [("nH", nH, r"log $n_H$ [cm$^{-3}$]", "viridis", None), ("T", T, "log T [K]", "inferno", (1.0, 4.0)), ("xH2", xH2, r"log $x_{H_2}$", "cividis", (-7.0, -2.0))]
NHR = [(-3, 0.5), (-2.5, 1.5), (-1, 3.5), (0.5, 5.5), (1.5, 6.5)]
widths = [float(w) for w in os.environ.get('FIG_WIDTHS', '13100,1310,131,13.1,1.31').split(',')];  # FIG_WIDTHS=1310 -> only that panel; FIG_NODM=1 skips the DM projection
names = ["x-slice (y,z)", "y-slice (x,z)", "z-slice (x,y)"]; planes = [(1, 2, 0), (0, 2, 1), (0, 1, 2)]
def nice(l): return next(x for x in [10000, 5000, 2000, 1000, 500, 200, 100, 50, 20, 10, 5, 2, 1, 0.5, 0.2] if x <= l)
OLDTXT = f";  orange ^ = DM centre of the previous plots ({np.linalg.norm(np.array(OLDC)-host[2:5])*PC:.0f} pc)" if OLDC is not None else ''
sub_neigh = H[(H[:, 6] > 2e5) & (np.linalg.norm(H[:, 2:5] - hc, axis=1) * PC > 1.0)]
for zi, w in enumerate(widths, 1):
    cen = hc if w >= 131.0 else cp; npx = 400; us = (np.arange(npx) + 0.5) / npx * w - w / 2
    fig, axs = plt.subplots(3, 3, figsize=(9.4, 9.6), dpi=100, gridspec_kw=dict(left=0.04, right=0.92, top=0.88, bottom=0.02, wspace=0.04, hspace=0.07))
    for pi, (a1, a2, an) in enumerate(planes):
        U, Vv = np.meshgrid(us / PC, us / PC); P = np.tile(cen, (npx * npx, 1)); P[:, a1] += U.ravel(); P[:, a2] += Vv.ravel(); idx = sample(P).reshape(npx, npx)
        for ri, (key, arr, lab, cm, rng) in enumerate(rows):
            ax = axs[ri, pi]; img = np.where(idx >= 0, arr[np.maximum(idx, 0)], np.nan)
            with np.errstate(divide="ignore", invalid="ignore"): li = np.log10(np.where(img > 0, img, np.nan))
            lo, hi = NHR[min(range(5), key=lambda q: abs(np.log10(w / [13100, 1310, 131, 13.1, 1.31][q])))] if key == "nH" else rng; cmap = plt.get_cmap(cm).copy(); cmap.set_bad("0.8")
            im = ax.imshow(li, origin="lower", extent=[-w / 2, w / 2, -w / 2, w / 2], cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            def rel(p): return (p[a1] - cen[a1]) * PC, (p[a2] - cen[a2]) * PC, (p[an] - cen[an]) * PC
            def circ(c, R, **kw):
                x_, y_, d_ = rel(c)
                if abs(d_) < R: ax.add_patch(Circle((x_, y_), np.sqrt(R * R - d_ * d_), fill=False, **kw))
            circ(host[2:5], Rh, ec="w", ls="--", lw=1.3)
            for nb in sub_neigh: circ(nb[2:5], nb[5], ec="yellow", ls=":", lw=0.9)
            x_, y_, _ = rel(host[2:5]); ax.plot([x_], [y_], "+", color="w", ms=14, mew=1.6)
            x_, y_, _ = rel(cp); ax.plot([x_], [y_], "o", mfc="none", mec="r", ms=7, mew=1.2)
            x_, y_, _ = rel(core); ax.plot([x_], [y_], "x", color="magenta", ms=10, mew=2)
            if OLDC is not None: x_, y_, _ = rel(OLDC); ax.plot([x_], [y_], "^", mfc="none", mec="orange", ms=9, mew=1.5)
            ax.set_xlim(-w / 2, w / 2); ax.set_ylim(-w / 2, w / 2); ax.set_xticks([]); ax.set_yticks([])
            Lb = nice(0.3 * w); ax.plot([-0.42 * w, -0.42 * w + Lb], [-0.42 * w] * 2, "w-", lw=3); ax.text(-0.42 * w, -0.40 * w, f"{Lb:g} pc", color="w", fontsize=8, va="bottom", bbox=dict(fc="k", ec="none", alpha=0.5, pad=1))
            if ri == 0: ax.set_title(names[pi], fontsize=10)
            if pi == 2: cb = fig.colorbar(im, ax=axs[ri, :], fraction=0.015, pad=0.01); cb.set_label(lab + f" [{lo:g}..{hi:g}]", fontsize=8)
    cname = "host-halo centre" if w >= 131.0 else "densest gas cell"
    fig.suptitle(f"{tag}  z={A['z']:.3f}  n_H,max={A['nHmax']:.2e}  width {w:g} pc proper, centred on the {cname}\nwhite + / dashed = host halo centre / R200 = {Rh:.0f} pc (M200m = {Mh:.2e} Msun);  red o = densest gas cell ({np.linalg.norm(cp-host[2:5])*PC:.0f} pc from +)\n"
                 f"magenta x = tracker core_c ({np.linalg.norm(core-host[2:5])*PC:.0f} pc from +){OLDTXT}\nyellow dotted = other halos M200m>2e5 (n_H > 1e4 only at the host in run C; check the 131 pc view for other runs);  grey = outside the gas dump (+-{A['SNAPR']*L*1e6/(A['h']*(1+A['z']))/1e3:.1f} kpc)", fontsize=7, y=0.998)
    fn = f"{out}/{tag}_slices_w{w:g}pc"; fig.savefig(fn + ".png", dpi=100); plt.close(fig)
    Image.open(fn + ".png").convert("RGB").save(fn + ".jpg", quality=88); import os; os.remove(fn + ".png")
if os.environ.get('FIG_NODM'): sys.exit(0)
# ---- DM projection of the widest region (13.1 kpc proper, host-centred) ----
px = np.c_[f["px"][:], f["py"][:], f["pz"][:]]; V = f["V"][:] / A["fc"]; Vm = f["V"][:].min(); tier = np.rint(np.log(f["V"][:] / Vm) / np.log(8)).astype(int)
Mp = V * A["Omega_m"] * 2.775366e11 / A["h"]; W = 13100.0; half = W / 2 / PC; sel = np.all(np.abs(px - hc) < half, axis=1); xs = (px[sel] - hc) * PC; ms = Mp[sel]; ts = tier[sel]
edges = np.linspace(-W / 2, W / 2, 1025); pa = (W / 1024) ** 2
fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.9), dpi=100, constrained_layout=True)
for k, (a1, a2, ttl) in enumerate([(0, 1, "x-y"), (0, 2, "x-z")]):
    Hh, _, _ = np.histogram2d(xs[:, a1], xs[:, a2], bins=[edges, edges], weights=ms); ax = axs[k]
    im = ax.imshow(np.log10(np.maximum(Hh.T / pa, 1e-2)), origin="lower", extent=[-W / 2, W / 2, -W / 2, W / 2], cmap="magma", vmin=0.0, vmax=2.5)
    fig.colorbar(im, ax=ax, shrink=0.75).set_label(r"log $\Sigma_{DM}$ [Msun/pc$^2$ proper]", fontsize=8); ax.set_title(f"DM projection ({ttl}), all tiers, depth {W:.0f} pc", fontsize=9)
    for hh in H[(H[:, 6] > 1e5)]:
        c = (hh[2:5] - hc) * PC; ax.add_patch(Circle((c[a1], c[a2]), hh[5], fill=False, ec="cyan" if hh is host else "w", lw=0.5, ls="-"))
    ax.add_patch(Circle(((host[2:5] - hc)[a1] * PC, (host[2:5] - hc)[a2] * PC), Rh * 1.0, fill=False, ec="lime", lw=1.2, ls="--"))
    for p, st in ((cp, dict(marker="o", mfc="none", mec="r", ms=9)), (core, dict(marker="x", color="cyan", ms=10, mew=2)), (np.array(OLDC), dict(marker="^", mfc="none", mec="orange", ms=9))):
        c = (p - hc) * PC; ax.plot([c[a1]], [c[a2]], ls="none", **st)
    ax.set_box_aspect(1); ax.set_xticks([]); ax.set_yticks([]); ax.plot([-W * 0.45, -W * 0.45 + 2000], [-W * 0.45] * 2, "w-", lw=3); ax.text(-W * 0.45, -W * 0.43, "2000 pc", color="w", fontsize=8)
tf = np.zeros((1024, 1024)); tt = np.zeros((1024, 1024)); Ht, _, _ = np.histogram2d(xs[:, 0], xs[:, 1], bins=[edges, edges], weights=ms); Hc, _, _ = np.histogram2d(xs[:, 0], xs[:, 1], bins=[edges, edges], weights=ms * (ts > 0))
im = axs[2].imshow((Hc / np.maximum(Ht, 1e-9)).T, origin="lower", extent=[-W / 2, W / 2, -W / 2, W / 2], cmap="viridis", vmin=0, vmax=1); fig.colorbar(im, ax=axs[2], shrink=0.75).set_label("mass fraction from tiers >= 1 (contamination)", fontsize=8)
axs[2].set_title("tier>=1 (coarse particle) mass fraction (x-y)", fontsize=9); axs[2].set_box_aspect(1); axs[2].set_xticks([]); axs[2].set_yticks([])
fig.suptitle(f"{tag} z={A['z']:.3f}: DM, 13.1 kpc proper, centred on the host halo (lime dashed = R200 {Rh:.0f} pc, M200m {Mh:.2e} Msun)\nwhite circles = halos M200m>1e5 (R200); red o = densest gas; cyan x = tracker core_c; orange ^ = DM centre of the previous plots", fontsize=8)
fn = f"{out}/{tag}_dm_w13100pc"; fig.savefig(fn + ".png", dpi=100); plt.close(fig); Image.open(fn + ".png").convert("RGB").save(fn + ".jpg", quality=88); os.remove(fn + ".png")
print("done", tag, "host", host[:8])
