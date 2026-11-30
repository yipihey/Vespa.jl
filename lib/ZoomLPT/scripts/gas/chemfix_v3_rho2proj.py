#!/usr/bin/env python3
# chemfix_v3_rho2proj.py TAG SNAP.h5 HALOS.npy OUTDIR -- rho^2-weighted projections of <n_H> and <T> along x,y,z, host-centred, widths 1310,131,13.1,1.31 pc (depth = width)
# (+ 13.1 kpc if the dump covers it), R200 dashed, labelled 3D clumps (FoF of cells n_H>1e4).  Cell splatting, CPU only.
import sys, os, h5py, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image
tag, snap, halos, out = sys.argv[1:5]
f = h5py.File(snap, "r"); A = dict(f.attrs); L = A["L"]; PC = L * 1e6 / (A["h"] * (1 + A["z"]))
H = np.load(halos); H = H[np.isfinite(H[:, 5])]; host = H[0]; hc = host[2:5]; Rh = host[5]; Mh = host[6]
gx = np.c_[f["g_x"][:], f["g_y"][:], f["g_z"][:]]; dx = f["g_dx"][:]; gl = f["g_l"][:]; rho = f["g_rho"][:]; nH = A["nHm"] * rho; T = f["g_T"][:]
Mb = A["fb"] * A["Omega_m"] * 2.775366e11 / A["h"] * L**3
mcell = rho * dx**3 * Mb                       # Msun (rho in units of the mean baryon density; dx box units)
r2 = nH**2; dxp = dx * PC
rdump = A["SNAPR"] * PC
# ---- clumps: FoF of cells n_H>1e4 (link if centre distance < 0.75 (dx_i+dx_j)) ----
sel = np.where(nH > 1e4)[0]; tr = cKDTree(gx[sel]); pr = tr.query_pairs(1.0 * dx[sel].max() * 1.5, output_type="ndarray")
d = np.linalg.norm(gx[sel][pr[:, 0]] - gx[sel][pr[:, 1]], axis=1); ok = d < 0.75 * (dx[sel][pr[:, 0]] + dx[sel][pr[:, 1]]); pr = pr[ok]
nc, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(sel),) * 2), directed=False)
clumps = []
for c in range(nc):
    m = sel[lab == c]; Mg = mcell[m].sum()
    if Mg < 1e-3: continue                      # ignore tiny fragments (< 1e-3 Msun)
    ip = m[np.argmax(nH[m])]; clumps.append(dict(pos=gx[ip], nHpk=nH[ip], T=(T[m] * mcell[m]).sum() / Mg, M=Mg, ncell=len(m), d=np.linalg.norm(gx[ip] - hc) * PC))
clumps.sort(key=lambda c: -c["M"]); clumps = clumps[:12]
with open(f"{out}/{tag}_clumps.txt", "w") as fo:
    for i, c in enumerate(clumps, 1):
        s = f"{tag} clump {i}: n_H,peak {c['nHpk']:.3e} cm-3, T(mass-wt) {c['T']:.0f} K, M_gas(n_H>1e4) {c['M']:.3g} Msun, {c['ncell']} cells, {c['d']:.1f} pc from host centre"; print(s); fo.write(s + "\n")
# ---- splat ----
def project(cen, w, ax, npx=512):
    a1, a2 = [a for a in range(3) if a != ax]; half = w / 2 / PC; p = w / npx / PC
    lo = cen - half; hi = cen + half
    ov = np.minimum(gx[:, ax] + dx / 2, hi[ax]) - np.maximum(gx[:, ax] - dx / 2, lo[ax])
    m = (ov > 0) & (gx[:, a1] + dx / 2 > lo[a1]) & (gx[:, a1] - dx / 2 < hi[a1]) & (gx[:, a2] + dx / 2 > lo[a2]) & (gx[:, a2] - dx / 2 < hi[a2])
    idx = np.where(m)[0]; N = np.zeros((npx, npx)); D = np.zeros((npx, npx)); NT = np.zeros((npx, npx)); NM = np.zeros((npx, npx))
    i = idx; e1 = [(gx[i, a] - dx[i] / 2 - lo[a]) / p for a in (a1, a2)]; e2 = [(gx[i, a] + dx[i] / 2 - lo[a]) / p for a in (a1, a2)]
    lo1 = np.round(e1[0]).astype(int); lo2 = np.round(e1[1]).astype(int); c1 = np.maximum(1, np.round(e2[0]).astype(int) - lo1); c2 = np.maximum(1, np.round(e2[1]).astype(int) - lo2)
    wgt = r2[i] * ov[i] * (dx[i] / p) ** 2 / (c1 * c2)          # area-conserving
    for a in range(int(c1.max())):
        for b in range(int(c2.max())):
            g = (a < c1) & (b < c2); ii = lo1 + a; jj = lo2 + b; g &= (ii >= 0) & (ii < npx) & (jj >= 0) & (jj < npx)
            np.add.at(D, (jj[g], ii[g]), wgt[g]); np.add.at(N, (jj[g], ii[g]), (wgt * nH[i])[g]); np.add.at(NT, (jj[g], ii[g]), (wgt * T[i])[g])
    with np.errstate(divide="ignore", invalid="ignore"): return N / D, NT / D, a1, a2
def nice(l): return next(x for x in [10000, 5000, 2000, 1000, 500, 200, 100, 50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1] if x <= l)
widths = [13100.0, 1310.0, 131.0, 13.1, 1.31]; anames = ["x", "y", "z"]
for w in widths:
    if w / 2 > rdump * 0.999 and w > 13000: print(f"width {w:g} pc: dump only covers +-{rdump:.0f} pc (SNAPR) -> using {2*rdump:.0f} pc"); w = 2 * rdump
    cen = hc if w >= 131.0 else clumps[0]["pos"]; fig, axs = plt.subplots(2, 3, figsize=(9.4, 6.9), dpi=100, gridspec_kw=dict(left=0.03, right=0.9, top=0.89, bottom=0.02, wspace=0.04, hspace=0.07))
    for ax_i in range(3):
        mN, mT, a1, a2 = project(cen, w, ax_i)
        for r, (img, lab_, cm, rng) in enumerate([(mN, r"log $\langle n_H\rangle_{\rho^2}$ [cm$^{-3}$]", "viridis", None), (mT, r"log $\langle T\rangle_{\rho^2}$ [K]", "inferno", (1.8, 3.8))]):
            ax = axs[r, ax_i]
            with np.errstate(divide="ignore", invalid="ignore"): li = np.log10(np.where(img > 0, img, np.nan))
            if rng is None:
                fin = li[np.isfinite(li)]; rng = (np.floor(np.percentile(fin, 2) * 2) / 2, np.ceil(np.nanmax(fin) * 2) / 2) if fin.size else (0, 1)
            cmap = plt.get_cmap(cm).copy(); cmap.set_bad("0.8")
            im = ax.imshow(li, origin="lower", extent=[-w / 2, w / 2, -w / 2, w / 2], cmap=cmap, vmin=rng[0], vmax=rng[1], interpolation="nearest")
            dcen = lambda p: ((p[a1] - cen[a1]) * PC, (p[a2] - cen[a2]) * PC, (p[ax_i] - cen[ax_i]) * PC)
            if r == 0 or True:
                hx, hy, _ = dcen(hc); ax.add_patch(Circle((hx, hy), Rh, fill=False, ec="w", ls="--", lw=1.2)); ax.plot([hx], [hy], "+", color="w", ms=10, mew=1.3)
            for i, c in enumerate(clumps, 1):
                x_, y_, z_ = dcen(c["pos"])
                if abs(x_) < w / 2 and abs(y_) < w / 2 and abs(z_) < w / 2:
                    ax.plot([x_], [y_], "o", mfc="none", mec="cyan" if r == 0 else "w", ms=7, mew=1)
                    ax.text(x_ + 0.02 * w, y_ + 0.02 * w, str(i) if w > 5 else f"{i}: {c['nHpk']:.1e}/{c['T']:.0f}K/{c['M']:.2g}", color="cyan", fontsize=9 if w > 5 else 6.5, fontweight="bold", bbox=dict(fc="k", ec="none", alpha=0.5, pad=0.5))   # narrow views: n_H,peak [cm-3] / T [K] / M [Msun]
            ax.set_xlim(-w / 2, w / 2); ax.set_ylim(-w / 2, w / 2); ax.set_xticks([]); ax.set_yticks([])
            Lb = nice(0.3 * w); ax.plot([-0.42 * w, -0.42 * w + Lb], [-0.42 * w] * 2, "w-", lw=3); ax.text(-0.42 * w, -0.40 * w, f"{Lb:g} pc", color="w", fontsize=8, va="bottom", bbox=dict(fc="k", ec="none", alpha=0.5, pad=1))
            if r == 0: ax.set_title(f"along {anames[ax_i]} (axes {anames[a1]},{anames[a2]})", fontsize=9)
            if ax_i == 2: cb = fig.colorbar(im, ax=axs[r, :], fraction=0.015, pad=0.01); cb.set_label(lab_ + f" [{rng[0]:g}..{rng[1]:g}]", fontsize=8)
    cname = 'host halo' if w >= 131.0 else 'most massive n_H>1e4 clump (%.0f pc from the host centre)' % clumps[0]['d']
    cl = "; ".join(f"{i}: n={c['nHpk']:.1e}, T={c['T']:.0f}, M={c['M']:.2g}" for i, c in enumerate(clumps[:3], 1)) + "\n" + "; ".join(f"{i}: n={c['nHpk']:.1e}, T={c['T']:.0f}, M={c['M']:.2g}" for i, c in enumerate(clumps[3:6], 4))
    fig.suptitle(f"{tag} z={A['z']:.3f} n_H,max={A['nHmax']:.2e}: rho^2-weighted projections, width = depth = {w:g} pc proper, centred on the {cname}\nwhite + / dashed = host centre / R200 = {Rh:.0f} pc (M200m {Mh:.2e} Msun); cyan numbers = clumps (n_H>1e4 FoF), top 6 by gas mass (n_H,peak cm-3, T K, M Msun):\n{cl}", fontsize=6.5, y=0.998)
    fn = f"{out}/{tag}_rho2proj_w{w:g}pc"; fig.savefig(fn + ".png", dpi=100); plt.close(fig); Image.open(fn + ".png").convert("RGB").save(fn + ".jpg", quality=88); os.remove(fn + ".png"); print("wrote", fn + ".jpg")
