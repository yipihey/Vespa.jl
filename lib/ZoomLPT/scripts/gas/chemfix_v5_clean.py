#!/usr/bin/env python3
# chemfix_v5_clean.py TAG SNAP.h5 OUTDIR MODE -- overlay-free rho^2-weighted projections of n_H, T, x_H2 along x,y,z (depth = width), nearest-neighbour cell splatting.
# Only a scale bar + colourbars on the image; caption (finest cell size, cells per clump diameter) sits below the panels.  Clumps = FoF of n_H>1e4 as in chemfix_v3_rho2proj.py.
# MODE: wide  -> widths 131,13.1,4 pc, 512 px, centred on COM of n_H>1e5 gas, colour range = 1..99.9 percentile of the projected values (per width and row, shared by the 3 axes)
#       zoom  -> widths ZW (default 2,1,0.5,0.25 pc; env FIG_ZW) at the finest-cell resolution (npx = width/dx_min), same centre
#       clump -> 0.25 pc panel on each of the 3 most massive clumps' density peak
import sys, os, h5py, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image
tag, snap, out, mode = sys.argv[1:5]
f = h5py.File(snap, "r"); A = dict(f.attrs); L = A["L"]; PC = L * 1e6 / (A["h"] * (1 + A["z"]))
gx = np.c_[f["g_x"][:], f["g_y"][:], f["g_z"][:]]; dx = f["g_dx"][:]; rho = f["g_rho"][:]; nH = A["nHm"] * rho; T = f["g_T"][:]; xH2 = f["g_xH2"][:]
Mb = A["fb"] * A["Omega_m"] * 2.775366e11 / A["h"] * L**3; mcell = rho * dx**3 * Mb; r2 = nH**2
dxmin = dx.min(); dxmin_pc = dxmin * PC
# centre: mass-weighted COM of n_H>1e5 gas
s5 = nH > 1e5; cen = (gx[s5] * mcell[s5, None]).sum(0) / mcell[s5].sum()
# clumps (FoF n_H>1e4)
sel = np.where(nH > 1e4)[0]; tr = cKDTree(gx[sel]); pr = tr.query_pairs(1.5 * dx[sel].max(), output_type="ndarray")
d = np.linalg.norm(gx[sel][pr[:, 0]] - gx[sel][pr[:, 1]], axis=1); pr = pr[d < 0.75 * (dx[sel][pr[:, 0]] + dx[sel][pr[:, 1]])]
nc, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(sel),) * 2), directed=False)
Mc = np.bincount(lab, weights=mcell[sel], minlength=nc); order = np.argsort(-Mc)[:3]; clumps = []
for c in order:
    m = sel[lab == c]; ip = m[np.argmax(nH[m])]; m5 = m[nH[m] > 1e5]
    deq = lambda mm: (6 * (dx[mm] ** 3).sum() / np.pi) ** (1 / 3) * PC if len(mm) else 0.0   # volume-equivalent diameter [pc]
    clumps.append(dict(pos=gx[ip], nHpk=nH[ip], M=Mc[c], d4=deq(m), d5=deq(m5), T=(T[m] * mcell[m]).sum() / mcell[m].sum()))
print(f"{tag}: z={A['z']:.3f} finest dx={dxmin_pc:.4g} pc; centre (box)={cen}")
for i, c in enumerate(clumps, 1):
    c["n4"] = c["d4"] / dxmin_pc; c["n5"] = c["d5"] / dxmin_pc
    print(f"clump {i}: nHpk {c['nHpk']:.2e} M {c['M']:.3g} Msun  d_eq(n>1e4)={c['d4']:.4f} pc = {c['n4']:.1f} cells;  d_eq(n>1e5)={c['d5']:.4f} pc = {c['n5']:.1f} cells")
capt = f"finest cell = {dxmin_pc:.4g} pc (level {int(f['g_l'][:].max())}).  Cells per clump diameter (volume-equivalent, finest-cell units), n_H>1e4 / n_H>1e5 gas: " + "; ".join(f"clump {i}: {c['n4']:.0f} / {c['n5']:.0f}" for i, c in enumerate(clumps, 1))

def project(cen, w, ax, npx):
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
def nice(l): return next(x for x in [100, 50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01] if x <= l)
anames = ["x", "y", "z"]; rows = [(r"log $\langle n_H\rangle_{\rho^2}$ [cm$^{-3}$]", "viridis"), (r"log $\langle T\rangle_{\rho^2}$ [K]", "inferno"), (r"log $\langle x_{H_2}\rangle_{\rho^2}$", "cividis")]
def figure(cen, w, npx, name, title):
    P = [project(cen, w, a, npx) for a in range(3)]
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
    fig.suptitle(title, fontsize=9, y=0.985); fig.text(0.02, 0.012, capt + f"\nimage grid {npx}x{npx} px = {w / npx:.4g} pc/px, nearest neighbour; colour range 1-99.9 percentile of the projected values (per row, shared by the 3 axes)", fontsize=7, va="bottom", wrap=True)
    fig.savefig(name + ".png", dpi=100); plt.close(fig); im_ = Image.open(name + ".png").convert("RGB"); im_.save(name + ".jpg", quality=90); os.remove(name + ".png"); print("wrote", name + ".jpg", im_.size)
hdr = f"{tag} z={A['z']:.3f} n_H,max={A['nHmax']:.2e}: rho^2-weighted projections, depth = width"
if mode == "wide":
    for w in [float(x) for x in os.environ.get("FIG_WW", "131,13.1,4").split(",")]: figure(cen, w, 512, f"{out}/{tag}_clean_w{w:g}pc", hdr + f", width {w:g} pc, centred on the COM of n_H>1e5 gas")
elif mode == "zoom":
    for w in [float(x) for x in os.environ.get("FIG_ZW", "2,1,0.5,0.25").split(",")]:
        npx = int(np.ceil(w / dxmin_pc)); figure(cen, w, npx, f"{out}/{tag}_zoom_w{w:g}pc", hdr + f", width {w:g} pc, centred on the COM of n_H>1e5 gas")
elif mode == "clump":
    for i, c in enumerate(clumps, 1):
        npx = int(np.ceil(0.25 / dxmin_pc)); figure(c["pos"], 0.25, npx, f"{out}/{tag}_clump{i}_w0.25pc", hdr + f", width 0.25 pc, centred on the peak of clump {i} (n_H,peak {c['nHpk']:.2e}, M(n>1e4) {c['M']:.3g} Msun)")
