#!/usr/bin/env python3
# chemfix_v3_contam.py SNAP.h5 HALOS.npy -- nearest tier>=1 particle to the host centre, tier>=1 mass fraction within 1,2,3 R200, particle masses.  CPU.
import sys, h5py, numpy as np
from scipy.spatial import cKDTree
f = h5py.File(sys.argv[1], "r"); A = dict(f.attrs); PC = A["L"] * 1e6 / (A["h"] * (1 + A["z"])); H = np.load(sys.argv[2]); H = H[np.isfinite(H[:, 5])]; hc = H[0, 2:5]; R = H[0, 5]
V = f["V"][:]; Vm = V.min(); tier = np.rint(np.log(V / Vm) / np.log(8)).astype(int); Mu = A["Omega_m"] * 2.775366e11 / A["h"]; m = V * Mu
x = np.c_[f["px"][:], f["py"][:], f["pz"][:]]
print(f"{sys.argv[1]} R200={R:.1f} pc; particle masses per tier [Msun, CDM]: " + ", ".join(f"t{t}: {m[tier==t][0]:.4g} (N={np.sum(tier==t)})" for t in np.unique(tier)))
hi = tier >= 1; d = np.linalg.norm(x[hi] - hc, axis=1) * PC; i = np.argmin(d)
print(f"  nearest tier>=1 particle: {d[i]:.0f} pc proper = {d[i]/R:.2f} R200 (tier {tier[hi][i]}, m = {m[hi][i]:.4g} Msun)")
dall = np.linalg.norm(x - hc, axis=1) * PC
for k in (1, 2, 3, 5, 10):
    s = dall < k * R; M = m[s].sum(); Mh = m[s & hi].sum()
    print(f"  within {k:2d} R200 ({k*R:.0f} pc): N={s.sum()}, tier>=1: N={np.sum(s&hi)} mass {Mh:.3g} Msun = {Mh/M:.2e} of the CDM mass ({M:.3g})")
