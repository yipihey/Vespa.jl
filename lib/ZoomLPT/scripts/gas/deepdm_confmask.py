#!/usr/bin/env python3
# deepdm_confmask.py SNAP.h5 HALOS.npy Q.h5 OUT.h5 [HOSTROW] [K=3] [DIL=2] -- confinement mask for BlockAMR conf_lmin (run_gas.jl GAS_CONFMASK).
# Same selection as deepdm_lagrangian.py: tier-0 particles within K*R200 of the host; their Lagrangian cells (tier-0 lattice dx = 1/1024 Mpc/h in q) dilated by DIL cells; the mask is ALL tier-0
# particles whose q cell lies in the dilated set.  Writes OUT.h5 dataset 'idx' = 0-based indices into the snapshot particle arrays (= the run's particle order).  CPU only.
import sys, h5py, numpy as np
from scipy.ndimage import binary_dilation
snap, halos, qf, out = sys.argv[1:5]
row = int(sys.argv[5]) if len(sys.argv) > 5 else 0; K = float(sys.argv[6]) if len(sys.argv) > 6 else 3.0; DIL = int(sys.argv[7]) if len(sys.argv) > 7 else 2
f = h5py.File(snap, "r"); A = dict(f.attrs); H = np.load(halos)[row]; hc = H[2:5]; R200 = H[5]; PC = A["L"] * 1e6 / (A["h"] * (1 + A["z"]))
V = f["V"][:]; tier = np.rint(np.log(V / V.min()) / np.log(8)).astype(int); t0 = tier == 0
x = np.c_[f["px"][:], f["py"][:], f["pz"][:]].astype(float); q = h5py.File(qf, "r")["q"][:].astype(float) * 1e3
dx = 1000.0 / 1024
d = np.linalg.norm(x - hc, axis=1) * PC; sel = np.where((d < K * R200) & t0)[0]
c0 = np.rint((q[t0] - q[sel].min(0)) / dx).astype(int); lo = np.rint((q[sel] - q[sel].min(0)) / dx).astype(int)
pad = DIL + 2; shp = np.maximum(lo.max(0), 0) + 2 * pad + 1
m = np.zeros(shp, bool); m[lo[:, 0] + pad, lo[:, 1] + pad, lo[:, 2] + pad] = True
m = binary_dilation(m, structure=np.ones((3, 3, 3), bool), iterations=DIL)
ci = c0 + pad; ok = np.all((ci >= 0) & (ci < shp), axis=1); ids0 = np.where(t0)[0]; keep = np.zeros(len(ids0), bool)
keep[ok] = m[ci[ok, 0], ci[ok, 1], ci[ok, 2]]
idx = ids0[keep].astype(np.int64)
with h5py.File(out, "w") as g:
    g["idx"] = idx; g.attrs.update(dict(K=K, dil=DIL, nsel=len(sel), nmark=len(idx), ntier0=int(t0.sum()), R200_pc=R200, snap=snap))
print(f"{snap}: {len(sel)} tier-0 within {K} R200 -> {len(idx)} marked after dilation {DIL} ({len(idx)/t0.sum():.2e} of tier-0) -> {out}")
