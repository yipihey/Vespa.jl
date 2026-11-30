#!/usr/bin/env python3
# chemfix_v3_estimate.py SNAP.h5 HALOS.npy -- static estimate of leaf cells / blocks / GPU memory for DM(+gas)-criterion settings at the C snapshot epoch.  CPU only.
# Model: each tier-0 particle samples volume 1/n_p (kNN k=32 density); its level = deepest chain of passed tests  u > fc*NREF*8^(l-lstat)*2^(3 e (l-lstat))  (l>lstat) with u = fc*delta_cdm + gmw*fb*rho_gas,
# max'ed with the Jeans level read from the nearest gas leaf cell (od>450: actual level kept); + shift s (nbuf dilation / nesting / hysteresis), calibrated on the actual run.
import sys, h5py, numpy as np
from scipy.spatial import cKDTree
f = h5py.File(sys.argv[1], "r"); A = dict(f.attrs); fc = A["fc"]; fb = A["fb"]; L = A["L"]; lstat = 5; dx0 = L / 112
V = f["V"][:]; Vm = V.min(); sel = np.where(V < 2 * Vm)[0]; rng = np.random.default_rng(2); NS = 3_000_000; ss = rng.choice(sel, NS, replace=False); wgt = len(sel) / NS
px = np.c_[f["px"][:], f["py"][:], f["pz"][:]][sel]; tr = cKDTree(px); xs = np.c_[f["px"][:], f["py"][:], f["pz"][:]][ss]
d, _ = tr.query(xs, k=33, workers=16); rk = d[:, -1]; n_p = 32 / (4 * np.pi / 3 * rk**3)         # particles per (Mpc/h)^3-box-unit^3 ... box units
dcdm = n_p * Vm / L**3                                                                          # n_p per box-unit^3; Vm in (Mpc/h)^3 => delta_c = n_p * Vm / L^3
volp = wgt / n_p * L**3                                                                          # Mpc^3/h^3 represented by each sample
gx = np.c_[f["g_x"][:], f["g_y"][:], f["g_z"][:]]; gl = f["g_l"][:].astype(int); rho = f["g_rho"][:]
gt = cKDTree(gx); dg, ig = gt.query(xs, workers=16); indump = dg < 3 * f["g_dx"][:][ig]
rg = np.where(indump, rho[ig], dcdm); jeans = indump & (rg > 450)      # Jeans-refined gas (od>450): its mesh is set by the Jeans criterion, kept fixed (excluded from the DM-driven extra)
def lpred(NREF, gmw, e):
    u = fc * dcdm + gmw * fb * rg; ln = np.full(len(u), lstat)
    for l in range(lstat, 18):
        thr = fc * NREF * 8.0 ** (l - lstat) * (2.0 ** (3 * e * (l - lstat)) if l > lstat else 1.0)
        ln[(u > thr) & (ln == l)] = l + 1
    return ln
SH = 1                                              # actual mesh sits ~1 level deeper than the smooth-density DM prediction (nbuf=2 dilation, B=8 blocks, nesting, history): fig. in the audit
def eff(ln): return np.where(ln > lstat, np.minimum(ln + SH, 18), 6)           # l = 6 floor: the whole tier-0 patch is >= L6 in the run (static + dilation)
act = {5: 10229440, 6: 10231872, 7: 2527936, 8: 615936, 9: 215616, 10: 153664, 11: 153664, 12: 153664, 13: 148672, 14: 187968, 15: 190272, 16: 211392, 17: 248064, 18: 51200}
actt = sum(act.values()); BLK0 = 67210; lb = eff(lpred(32, 0, 0.0)); ok = ~jeans
def memgib(blocks): return 3.7 + 2.77e-4 * blocks     # in-use GiB; fit to the run: 12.7-13.7 at 33k blocks, 22.6 at 67-69k (peak pool 33.3 GiB = 1.47 x in-use)
print("Model: baseline = run C (NREF32 gmw0 e0, actual mesh at step 340, 30.3 M leaf cells, 67.2 k blocks, 22.5 GiB in use, 33.3 GiB peak pool); scenarios add the cells of the DM-driven extra levels,")
print("extra cells = sum_samples vol_p (1/dx_ln^3 - 1/dx_lb^3) for ln>lb (never coarsened), Jeans-refined gas fixed, 448 leaf cells per block.  Samples: 3 M of 15.6 M tier-0 particles (kNN k=32 density, volume 1/n).  Accuracy: factor ~2 (see notes).")
print("setting                                   extra leaf [M]   total leaf [M]   blocks [k]   in-use [GiB]   peak pool [GiB]   mean L-extra of the DM-flagged volume")
for name, (N, g, e) in {"baseline NREF32 gmw0 e0 (run C)": (32, 0, 0.0), "NREF4 gmw1 e0": (4, 1, 0.0), "NREF8 gmw0 e-0.2": (8, 0, -0.2), "NREF4 gmw0 e-0.3": (4, 0, -0.3), "NREF8 gmw1 e-0.2": (8, 1, -0.2), "NREF16 gmw0 e-0.2": (16, 0, -0.2), "NREF8 gmw0 e-0.1": (8, 0, -0.1), "NREF16 gmw0 e-0.3": (16, 0, -0.3), "NREF32 gmw0 e-0.3": (32, 0, -0.3), "NREF16 gmw0 e-0.25": (16, 0, -0.25), "NREF32 gmw0 e-0.4": (32, 0, -0.4)}.items():
    ln = np.maximum(eff(lpred(N, g, e)), lb); m = ok & (ln > lb)
    ex = (volp[m] * (8.0 ** ln[m] - 8.0 ** lb[m]) / dx0**3).sum(); blocks = BLK0 + ex / 448; tot = actt + ex
    print(f"{name:40s} {ex/1e6:10.1f} {tot/1e6:14.1f} {blocks/1e3:11.1f} {memgib(blocks):12.1f} {1.47*memgib(blocks):14.1f}   {np.average(ln[m]-lb[m]) if m.any() else 0:.2f}")
