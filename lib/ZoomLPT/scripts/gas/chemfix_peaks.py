#!/usr/bin/env python3
# chemfix_peaks.py OUTDIR -- (a) n_H,max and T of the densest cell vs step (steps.csv; per-step peak position is NOT logged), (b) positions of the densest cell and of every separate n_H>1e4 gas component in the
# snapshots n_H,max = 1e3..1e7 relative to the host halo centre (SO centre of the densest-gas halo), (c) max gas n_H inside every neighbour halo of M200m > 1e5 inside the gas dump.  CPU only.
import sys, csv, glob, h5py, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image
W = "/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix"; out = sys.argv[1]
snaps = [("1e+03", 1e3), ("1e+04", 1e4), ("1e+05", 1e5), ("3e+05", 3e5), ("1e6", 1e6), ("3e+06", 3e6), ("1e+07", 1e7)]
def nbar(z): return 0.76 * (0.0488911 * 0.6766**2 * 1.8785e-29) * (1 + z)**3 / 1.6735e-24
fig, ax = plt.subplots(1, 3, figsize=(12.8, 4.4), dpi=100)
for lab, fn, col in (("NEW chem", f"{W}/C/C/steps.csv", "C3"), ("OLD chem", f"{W}/Cold/Cold/steps.csv", "C0")):
    R = [r for r in csv.DictReader(open(fn)) if float(r["rhomax_over_mean"]) > 0]; z = np.array([float(r["z"]) for r in R]); st = np.array([int(r["step"]) for r in R]); nh = np.array([float(r["rhomax_over_mean"]) for r in R]) * nbar(z); T = np.array([float(r["T_at_rhomax"]) for r in R])
    m = nh > 1e5; ax[0].semilogy(st[m], nh[m], ".-", color=col, ms=3, lw=0.8, label=lab); ax[1].plot(st[m], T[m], ".-", color=col, ms=3, lw=0.8)
ax[0].set_xlabel("step (logged every 20 steps)"); ax[0].set_ylabel(r"$n_{H,max}$ [cm$^{-3}$]"); ax[1].set_xlabel("step"); ax[1].set_ylabel("T of the densest cell [K]"); ax[0].legend(fontsize=8)
cols = plt.get_cmap("viridis")
for k, (tg, th) in enumerate(snaps):
    f = h5py.File(glob.glob(f"{W}/v2/C_{tg}.h5")[0], "r"); A = dict(f.attrs); L = A["L"]; PC = L * 1e6 / (A["h"] * (1 + A["z"]))
    if k == 0: ref = np.array(A["cpeak"])
    gx = np.c_[f["g_x"][:], f["g_y"][:], f["g_z"][:]]; dx = f["g_dx"][:]; nH = A["nHm"] * f["g_rho"][:]; T = f["g_T"][:]
    sel = np.where(nH > min(1e4, 0.3 * nH.max()))[0]; s = gx[sel]; ds = dx[sel]; tr = cKDTree(s); pr = tr.query_pairs(2.0 * ds.max(), output_type="ndarray")
    okp = np.all(np.abs(s[pr[:, 0]] - s[pr[:, 1]]) <= 1.0001 * (ds[pr[:, 0]] + ds[pr[:, 1]])[:, None] / 2, axis=1); pr = pr[okp]
    g = coo_matrix((np.ones(len(pr), np.int8), (pr[:, 0], pr[:, 1])), shape=(len(sel), len(sel))); nc, cl = connected_components(g, directed=False)
    pk = []
    for c in range(nc):
        m = np.where(cl == c)[0]; i = m[np.argmax(nH[sel][m])]; pk.append((s[i], nH[sel][i], len(m)))
    pk.sort(key=lambda t: -t[1]); P = np.array([(p[0] - ref) * PC for p in pk]); NN = np.array([p[1] for p in pk])
    print(f"n_H,max {A['nHmax']:.2e} z={A['z']:.4f}: {nc} separate n_H>1e4 components; peaks (rel. to the 1e3 peak, pc) / n_H: " + "; ".join(f"({q[0]:.2f},{q[1]:.2f},{q[2]:.2f}) {n:.1e}" for q, n in zip(P[:6], NN[:6])))
    ax[2].scatter(P[:, 0], P[:, 1], s=8 + 12 * np.log10(NN / 1e4) ** 2, color=cols(k / 6), alpha=0.7, label=f"{th:g}")
    # (c) neighbours
    if tg == "1e6" or tg == "1e+07":
        Hn = np.load(f"{W}/v2/C_{'1e6' if tg=='1e6' else '1e7'}.halos.npy") if glob.glob(f"{W}/v2/C_{'1e6' if tg=='1e6' else '1e7'}.halos.npy") else None
        if Hn is not None:
            Hn = Hn[np.isfinite(Hn[:, 5])]
            for h in Hn[(Hn[:, 6] > 1e5) & (np.abs(Hn[:, 2:5] - ref).max(axis=1) < A["SNAPR"] - 0.0005)]:
                m = np.linalg.norm(gx - h[2:5], axis=1) * PC < h[5]
                print(f"   [{tg}] halo M200m {h[6]:.2e} R200 {h[5]:.0f} pc, {np.linalg.norm(h[2:5]-ref)*PC:.0f} pc from the peak: {m.sum()} gas cells in R200, max n_H {nH[m].max() if m.any() else float('nan'):.3g}")
ax[2].set_xlabel("x offset [pc proper]"); ax[2].set_ylabel("y offset [pc proper]"); ax[2].legend(fontsize=6, title=r"$n_{H,max}$ snapshot", title_fontsize=6, ncol=2); ax[2].set_title("sites with n_H>1e4 (size ~ n_H)", fontsize=9)
ax[0].set_title("densest-cell n_H vs step", fontsize=9); ax[1].set_title("T of the densest cell vs step", fontsize=9); [a.grid(alpha=0.2) for a in ax]
fig.tight_layout(); fig.savefig(out + "/peak_sites.png"); Image.open(out + "/peak_sites.png").convert("RGB").save(out + "/peak_sites.jpg", quality=88)
import os; os.remove(out + "/peak_sites.png")
