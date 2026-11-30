#!/usr/bin/env python3
# chemfix_host.py SNAP.h5 q.h5 -- SO halo around the densest gas cell + Lagrangian origin (ic.q) of its particles; where the original target (smallest |q|) particles are.  CPU only.
import sys, h5py, numpy as np
from scipy.spatial import cKDTree
f = h5py.File(sys.argv[1]); A = dict(f.attrs); L = A["L"]; h = A["h"]; z = A["z"]; PC = L * 1e6 / (h * (1 + z))
x = np.c_[f["px"][:], f["py"][:], f["pz"][:]]; V = f["V"][:]; Vall = V / A["fc"]; Q = h5py.File(sys.argv[2]); q = Q["q"][:]; t = Q["tier"][:]; rq = np.linalg.norm(q, axis=1)
tree = cKDTree(x); c = np.array(A["cpeak"]); r = 0.002
for _ in range(80):
    ii = tree.query_ball_point(c, r)
    if len(ii) < 50 or r < 2e-6: break
    w = Vall[ii]; c = (x[ii] * w[:, None]).sum(0) / w.sum(); r *= 0.93
idx = np.array(tree.query_ball_point(c, 0.004)); dr = np.linalg.norm(x[idx] - c, axis=1); o = np.argsort(dr); dr = dr[o]; idx = idx[o]
cm = np.cumsum(Vall[idx]) / L**3; rho = cm / (4 * np.pi / 3 * np.maximum(dr, 1e-12) ** 3); n = np.arange(1, len(dr) + 1)
ab = np.where((n > 50) & (rho >= 200))[0]; bl = np.where((n > 50) & (rho < 200))[0]; bl = bl[bl > ab[0]]; N = bl[0] if len(bl) else len(dr); R = dr[N - 1]
Mu = A["Omega_m"] * 2.775366e11 / h; M = cm[N - 1] * L**3 * Mu; m = idx[:N]
print(f"{sys.argv[1]} z={z:.4f} nHmax={A['nHmax']:.3e}: SO halo around densest gas: centre {c} (d from peak {np.linalg.norm(c-A['cpeak'])*PC:.1f} pc), R200 {R*PC:.1f} pc, M200m {M:.3e} Msun, N200 {N}, tier mass fractions {np.round(np.bincount(t[m],weights=Vall[m],minlength=6)/Vall[m].sum(),3)}")
print(f"  Lagrangian |q| of its particles [ckpc/h] 5/50/95%: {np.round(np.percentile(rq[m]*1000,[5,50,95]),1)}; q-centroid [ckpc/h] {np.round(q[m].mean(0)*1000,1)} (|.| {np.linalg.norm(q[m].mean(0))*1000:.1f}); target patch R_L = 57.5 ckpc/h")
print(f"  tracker core_c {A['core_c']}: {np.linalg.norm(np.array(A['core_c'])-c)*PC:.0f} pc from the halo centre")
for nm, k in (("1606 smallest-|q|", 1606), ("10000 smallest-|q|", 10000)):
    i0 = np.where(t == 0)[0]; T = i0[np.argsort(rq[i0])[:k]]; xt = x[T]; med = np.median(xt, 0); d = np.linalg.norm(xt - c, axis=1) * PC
    print(f"  {nm} tier-0 particles (original target centre): median {np.linalg.norm(med-c)*PC:.0f} pc from the halo centre; within R200 of it: {(d<R*PC).sum()} ({100*(d<R*PC).mean():.1f} %); within 3 R200: {(d<3*R*PC).mean()*100:.1f} %")
