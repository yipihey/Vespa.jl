#!/usr/bin/env python3
# chemfix_v7_so.py SNAP.h5 [...] -- spherical-overdensity (200 rho_bar,m) halo about the densest gas cell: shrinking-sphere centre (all particles, volume-weighted) started at the gas peak, R200/M200m, offset of the peak
# from the SO centre.  Same SO definition as chemfix_host.py / chemfix_halos.py, without needing the Lagrangian q file.  Writes the SO centre.  CPU.
import sys, h5py, numpy as np
from scipy.spatial import cKDTree
for fn in sys.argv[1:]:
    f = h5py.File(fn); A = dict(f.attrs); L = A["L"]; h = A["h"]; z = A["z"]; PC = L * 1e6 / (h * (1 + z))
    x = np.c_[f["px"][:], f["py"][:], f["pz"][:]]; V = f["V"][:]; Vall = V / A["fc"]; tree = cKDTree(x); cp = np.array(A["cpeak"]); c = cp.copy(); r = 0.002
    for _ in range(80):
        ii = tree.query_ball_point(c, r)
        if len(ii) < 50 or r < 2e-6: break
        w = Vall[ii]; c = (x[ii] * w[:, None]).sum(0) / w.sum(); r *= 0.93
    idx = np.array(tree.query_ball_point(c, 0.004)); dr = np.linalg.norm(x[idx] - c, axis=1); o = np.argsort(dr); dr = dr[o]; idx = idx[o]
    cm = np.cumsum(Vall[idx]) / L**3; rho = cm / (4 * np.pi / 3 * np.maximum(dr, 1e-12) ** 3); n = np.arange(1, len(dr) + 1)
    ab = np.where((n > 50) & (rho >= 200))[0]; bl = np.where((n > 50) & (rho < 200))[0]; bl = bl[bl > ab[0]]; N = bl[0] if len(bl) else len(dr)
    R = dr[N - 1]; M = cm[N - 1] * L**3 * A["Omega_m"] * 2.775366e11 / h; d = np.linalg.norm(c - cp) * PC
    print(f"{fn}: z={z:.4f} nHmax={A['nHmax']:.3e}: SO centre {np.round(c,5)}; R200 {R*PC:.1f} pc; M200m {M:.4e} Msun; N200 {N}; densest gas {d:.1f} pc = {d/(R*PC):.3f} R200 from the centre; peak at {np.round(cp,6)}")
