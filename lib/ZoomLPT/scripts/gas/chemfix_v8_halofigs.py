#!/usr/bin/env python3
# chemfix_v8_halofigs.py SNAP.h5 TAG OUTDIR [cx cy cz R200_PC] -- halo-scale figures, only scale bar + R200 dashed circle on the images.
#  slices_w{W}pc_{tag}.jpg : point-sampled thin slices (the leaf cell containing each pixel centre, i.e. one cell thick at the local level) of n_H, T, x_H2 along x,y,z through the centre
#  proj_w{W}pc_{tag}.jpg   : projections, depth = width: Sigma_DM (NGP on the voxel grid, then Gaussian-smoothed 1.5 px), Sigma_gas (cell mass deposited exactly into voxels / large cells point-sampled), ratio (log, colour centred on fc/fb)
# DM mass per particle = V*Mfac/L^3 (DM only);  gas mass = fb*rho*dx^3*Mfac.  CPU only, single process.
import sys, os, h5py, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.ndimage import gaussian_filter
from PIL import Image
snap, tag, out = sys.argv[1:4]
cen = np.array([float(v) for v in sys.argv[4:7]]) if len(sys.argv) > 6 else np.array([0.48963737, 0.50448719, 0.49694459]); R200 = float(sys.argv[7]) if len(sys.argv) > 7 else 162.72
WIDTHS = [float(v) for v in os.environ.get("FIG_W", "1310,400").split(",")]; NPX = int(os.environ.get("FIG_NPX", "400")); NSL = int(os.environ.get("FIG_NSL", "420"))
f = h5py.File(snap, "r"); A = dict(f.attrs); L = A["L"]; h = A["h"]; PC = L * 1e6 / (h * (1 + A["z"])); fb = A["fb"]; fc = A["fc"]; Mfac = L**3 * A["Omega_m"] * 2.775366e11 / h
gx = np.c_[f["g_x"][:], f["g_y"][:], f["g_z"][:]]; dxg = f["g_dx"][:]; lev = f["g_l"][:]; rho = f["g_rho"][:]; T = f["g_T"][:]; xH2 = f["g_xH2"][:]; nH = A["nHm"] * rho
assert np.allclose(dxg * 2.0 ** (lev + 7), 1.0), "dx != 2^-(l+7) (NB=128 base grid)"
SPAN = 0.0075; MK = 1 << 20   # keys are relative to cen - SPAN (keeps 3x20 bits for N up to 2^25)
tabs = {}
def keyof(ij, ioff):
    j = ij - ioff; ok = ((j >= 0) & (j < MK)).all(1); return (j[:, 0] * MK + j[:, 1]) * MK + j[:, 2], ok
for l in np.unique(lev):
    N = 2 ** (int(l) + 7); ioff = np.floor((cen - SPAN) * N).astype(np.int64); i = np.where(lev == l)[0]; ij = np.floor(gx[i] * N).astype(np.int64); key, ok = keyof(ij, ioff); i = i[ok]; key = key[ok]; o = np.argsort(key); tabs[int(l)] = (key[o], i[o], N, ioff)
def lookup(p, levels):    # -> index of the leaf cell containing p (-1 if none), searching the given levels
    idx = np.full(len(p), -1, dtype=np.int64)
    for l in sorted(levels, reverse=True):
        k, ii, N, ioff = tabs[l]; todo = np.where(idx < 0)[0]
        if not len(todo) or not len(k): continue
        key, ok0 = keyof(np.floor(p[todo] * N).astype(np.int64), ioff); pos = np.minimum(np.searchsorted(k, key), len(k) - 1); ok = (k[pos] == key) & ok0; idx[todo[ok]] = ii[pos[ok]]
    return idx
def nice(l): return next(x for x in [500, 200, 100, 50, 20, 10, 5, 2, 1] if x <= l)
def decorate(ax, w):
    ax.set_xticks([]); ax.set_yticks([]); Lb = nice(0.25 * w); ax.plot([-0.44 * w, -0.44 * w + Lb], [-0.44 * w] * 2, "w-", lw=3); ax.text(-0.44 * w + Lb / 2, -0.43 * w, f"{Lb:g} pc", color="w", fontsize=8, ha="center", va="bottom")
    t = np.linspace(0, 2 * np.pi, 200); ax.plot(R200 * np.cos(t), R200 * np.sin(t), "w--", lw=1, dashes=(4, 3))
def save(fig, name):
    fig.savefig(name + ".png", dpi=100); im = Image.open(name + ".png").convert("RGB"); assert max(im.size) <= 1280; im.save(name + ".jpg", quality=90); os.remove(name + ".png"); print("wrote", name + ".jpg", im.size, flush=True)
an = "xyz"
def slices(w):
    ax_ = np.linspace(-w / 2, w / 2, NSL + 1); ax_ = 0.5 * (ax_[1:] + ax_[:-1]); U, Vv = np.meshgrid(ax_, ax_); fields = [(nH, r"log $n_H$ [cm$^{-3}$]", "viridis"), (T, "log T [K]", "inferno"), (xH2, r"log $x_{H_2}$", "cividis")]
    data = [[None] * 3 for _ in fields]; lv = []
    for a in range(3):
        a1, a2 = [b for b in range(3) if b != a]; p = np.zeros((NSL * NSL, 3)); p[:, a] = cen[a]; p[:, a1] = cen[a1] + U.ravel() / PC; p[:, a2] = cen[a2] + Vv.ravel() / PC
        idx = lookup(p, tabs.keys()); lv.append(np.where(idx >= 0, lev[np.maximum(idx, 0)], -1).reshape(NSL, NSL))
        for r, (q, _, _) in enumerate(fields):
            with np.errstate(divide="ignore"): data[r][a] = np.where(idx >= 0, np.log10(np.maximum(q[np.maximum(idx, 0)], 1e-300)), np.nan).reshape(NSL, NSL)
    fig, axs = plt.subplots(3, 3, figsize=(12.8, 11.2), dpi=100, gridspec_kw=dict(left=0.01, right=0.9, top=0.97, bottom=0.01, wspace=0.02, hspace=0.03))
    for r, (_, lab, cm) in enumerate(fields):
        fin = np.concatenate([data[r][a][np.isfinite(data[r][a])] for a in range(3)]); lo, hi = np.percentile(fin, [0.3, 99.95])
        for a in range(3):
            im = axs[r, a].imshow(data[r][a], origin="lower", extent=[-w / 2, w / 2] * 2, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest"); decorate(axs[r, a], w)
        cb = fig.colorbar(im, ax=axs[r, :], fraction=0.025, pad=0.01); cb.set_label(lab, fontsize=9)
    save(fig, f"{out}/{tag}_slices_w{w:g}pc"); plt.close(fig)
    print(f"  slice w={w:g}: pixel {w/NSL:.3g} pc; median leaf level on the centre plane (x) {int(np.median(lv[0][lv[0]>=0]))}")
# DM particles (loaded once)
px = f["px"]; DM = None
def load_dm(wmax):
    global DM
    hw = wmax / 2 / PC * 1.001; out_ = []
    for s in range(0, len(px), 20_000_000):
        x = np.c_[f["px"][s:s+20_000_000], f["py"][s:s+20_000_000], f["pz"][s:s+20_000_000]]; V = f["V"][s:s+20_000_000]; m = (np.abs(x - cen) < hw).all(1); out_.append((x[m], (V[m] / L**3 * Mfac)))
    DM = (np.concatenate([o[0] for o in out_]), np.concatenate([o[1] for o in out_])); print(f"  DM particles in the {wmax:g} pc cube: {len(DM[1])}, mass {DM[1].sum():.4e} Msun", flush=True)
def proj(w):
    n = NPX; vox = w / n / PC; lo = cen - w / 2 / PC; hi = cen + w / 2 / PC
    # DM voxel mass (NGP)
    x, m = DM; i = np.floor((x - lo) / vox).astype(np.int64); ok = ((i >= 0) & (i < n)).all(1); Md = np.bincount(((i[ok, 0] * n + i[ok, 1]) * n + i[ok, 2]), weights=m[ok], minlength=n**3).reshape(n, n, n)
    # gas voxel mass: cells with dx<=vox deposited exactly (by centre), larger cells point-sampled at voxel centres
    Mg = np.zeros(n**3); small = dxg <= vox * 1.0000001; s = np.where(small)[0]; i = np.floor((gx[s] - lo) / vox).astype(np.int64); ok = ((i >= 0) & (i < n)).all(1)
    Mg += np.bincount(((i[ok, 0] * n + i[ok, 1]) * n + i[ok, 2]), weights=(fb * rho[s] * dxg[s] ** 3 * Mfac)[ok], minlength=n**3)
    Mg = Mg.reshape(n, n, n); big = [int(l) for l in tabs if 2.0 ** -(l + 7) > vox]; c1 = (np.arange(n) + 0.5) * vox; G1, G2 = np.meshgrid(c1, c1, indexing="ij")
    for k in range(n):
        p = np.c_[G1.ravel() + lo[0], G2.ravel() + lo[1], np.full(n * n, lo[2] + c1[k])]; idx = lookup(p, big); ok = idx >= 0
        Mg.reshape(n, n, n)[:, :, k].ravel()[ok]  # (view no-op)
        tmp = np.zeros(n * n); tmp[ok] = fb * rho[idx[ok]] * vox**3 * Mfac; Mg[:, :, k] += tmp.reshape(n, n)
    Mg_tot_win = Mg.sum(); print(f"  w={w:g}: window gas mass {Mg_tot_win:.4e}, DM mass {Md.sum():.4e} Msun (cube); ratio {Md.sum()/Mg_tot_win:.2f} (cosmic {fc/fb:.2f})", flush=True)
    pix = (w / n) ** 2; fig, axs = plt.subplots(3, 3, figsize=(12.8, 11.2), dpi=100, gridspec_kw=dict(left=0.01, right=0.9, top=0.97, bottom=0.01, wspace=0.02, hspace=0.03))
    S = [[None] * 3 for _ in range(3)]
    for a in range(3):
        sd = gaussian_filter(Md.sum(a), 1.5) / pix; sg = gaussian_filter(Mg.sum(a), 1.5) / pix      # Msun/pc^2; array axes are (a1,a2): transpose so a1 is x
        S[0][a] = sd.T; S[1][a] = sg.T; S[2][a] = (sd / np.maximum(sg, 1e-30)).T
    for r, (lab, cm) in enumerate([(r"log $\Sigma_{DM}$ [M$_\odot$ pc$^{-2}$]", "magma"), (r"log $\Sigma_{gas}$ [M$_\odot$ pc$^{-2}$]", "viridis"), (r"log $\Sigma_{DM}/\Sigma_{gas}$   (centre = cosmic $\Omega_c/\Omega_b$ = %.2f)" % (fc / fb), "RdBu_r")]):
        L10 = [np.log10(np.maximum(S[r][a], 1e-30)) for a in range(3)]
        if r < 2:
            fin = np.concatenate([q.ravel() for q in L10]); lo_, hi_ = np.percentile(fin, [1, 99.9]); norm = None
        else:
            lo_, hi_ = None, None; norm = TwoSlopeNorm(vcenter=np.log10(fc / fb), vmin=np.log10(fc / fb) - 0.8, vmax=np.log10(fc / fb) + 0.8)
        for a in range(3):
            im = axs[r, a].imshow(L10[a], origin="lower", extent=[-w / 2, w / 2] * 2, cmap=cm, vmin=lo_, vmax=hi_, norm=norm, interpolation="nearest"); decorate(axs[r, a], w)
        cb = fig.colorbar(im, ax=axs[r, :], fraction=0.025, pad=0.01); cb.set_label(lab, fontsize=9)
    save(fig, f"{out}/{tag}_proj_w{w:g}pc"); plt.close(fig)
mode = os.environ.get("FIG_MODE", "both")
for w in WIDTHS:
    if mode in ("both", "slices"): slices(w)
if mode in ("both", "proj"):
    load_dm(max(WIDTHS))
    for w in WIDTHS: proj(w)
