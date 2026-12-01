#!/usr/bin/env python3
# deepdm_lagrangian.py SNAP.h5 HALOS.npy Q.h5 [HOSTROW] -- Lagrangian region (q) of the tier-0 particles within k R200 (k=1,2,3) of the host halo:
# N, mass, centroid, bounding sphere, r99, min-volume ellipsoid (Khachiyan), convex hull, q-grid mask volume (cell = tier-0 lattice dx=1/1024 Mpc/h), dilated by 1, 2 cells.
# Also writes the occupied-cell Eulerian set (3 R200) for deepdm_blocks.py.  CPU only.  Units: q in kpc/h (comoving), volumes in (kpc/h)^3.
import sys, h5py, numpy as np
from scipy.spatial import ConvexHull
from scipy.ndimage import binary_dilation
f = h5py.File(sys.argv[1], "r"); A = dict(f.attrs); H = np.load(sys.argv[2]); row = int(sys.argv[4]) if len(sys.argv) > 4 else 0
Hh = H[row]; hc = Hh[2:5]; R200 = Hh[5]; L = A["L"]; h = A["h"]; z = A["z"]; PC = L * 1e6 / (h * (1 + z)); Om = A["Omega_m"]; fc = A["fc"]
V = f["V"][:]; tier = np.rint(np.log(V / V.min()) / np.log(8)).astype(int); x = np.c_[f["px"][:], f["py"][:], f["pz"][:]].astype(float)
q = h5py.File(sys.argv[3], "r")["q"][:].astype(float) * 1e3                      # ckpc/h
dx = 1000.0 / 1024; mDM = V.min() / 1 * Om * fc * 0 + V.min() / fc * Om * 2.775366e11 / h * fc   # DM mass of a tier-0 particle (= V*rho_m,DM) [Msun]
mtot = V.min() / fc * Om * 2.775366e11 / h                                              # total-matter mass per particle (halo-finder convention)
t0 = tier == 0; r_q = np.linalg.norm(q, axis=1)
Npatch = np.sum(t0 & (r_q < 57.5)); Vpatch57 = Npatch * dx**3; Vt0 = t0.sum() * dx**3
print(f"{sys.argv[1]}: z={z:.4f} host row {row} R200={R200*1:.1f} pc  M200m={Hh[6]:.4g}  m_DM(t0)={mDM:.2f} Msun, m_tot={mtot:.2f}; tier-0 N={t0.sum()} V={Vt0:.4g} (kpc/h)^3 (r_eq={ (3*Vt0/4/np.pi)**(1/3):.1f} kpc/h); |q|<57.5: N={Npatch} V={Vpatch57:.4g}")
d = np.linalg.norm(x - hc, axis=1) * PC

def khachiyan(P, tol=1e-4, itmax=500):
    n, dim = P.shape; Q = np.vstack([P.T, np.ones(n)]); u = np.ones(n) / n
    for _ in range(itmax):
        X = Q @ (u[:, None] * Q.T); M = np.einsum("ij,ji->i", Q.T @ np.linalg.inv(X), Q); j = np.argmax(M); step = (M[j] - dim - 1) / ((dim + 1) * (M[j] - 1))
        nu = (1 - step) * u; nu[j] += step
        if np.linalg.norm(nu - u) < tol: u = nu; break
        u = nu
    c = P.T @ u; A_ = np.linalg.inv(P.T @ (u[:, None] * P) - np.outer(c, c)) / dim; ev = np.linalg.eigvalsh(A_); ax = 1 / np.sqrt(ev)
    return c, ax, 4 / 3 * np.pi * np.prod(ax)

rows = []
for k in (1, 2, 3):
    s = np.where((d < k * R200) & t0)[0]; Q = q[s]; N = len(s); c = Q.mean(0); rr = np.linalg.norm(Q - c, axis=1)
    hull = ConvexHull(Q); ec, ax, Vell = khachiyan(Q[hull.vertices])
    idx = np.rint((Q - Q.min(0)) / dx).astype(int) + 4; shp = idx.max(0) + 5; m = np.zeros(shp, bool); m[idx[:, 0], idx[:, 1], idx[:, 2]] = True; vols = [m.sum() * dx**3]
    for it in (1, 2): vols.append(binary_dilation(m, structure=np.ones((3, 3, 3), bool), iterations=it).sum() * dx**3)
    row_ = dict(k=k, N=N, Mdm=N * mDM, Mtot=N * mtot, c=c, rmax=rr.max(), r99=np.percentile(rr, 99), ell=ax, Vell=Vell, Vhull=hull.volume, Vm0=vols[0], Vm1=vols[1], Vm2=vols[2], ext=Q.max(0) - Q.min(0), rcen=np.linalg.norm(c))
    rows.append(row_)
    print(f"k={k} R200: N={N} Mdm={N*mDM:.4g} Mtot={N*mtot:.4g} Msun | q centroid {np.round(c,2)} kpc/h (|c|={np.linalg.norm(c):.1f}) | bbox {np.round(row_['ext'],1)} | Rbound={rr.max():.2f} r99={row_['r99']:.2f} kpc/h | ellipsoid axes {np.round(np.sort(ax)[::-1],2)} V={Vell:.4g} | hull V={hull.volume:.4g} | mask V={vols[0]:.4g} dil1={vols[1]:.4g} dil2={vols[2]:.4g}")
    print(f"      fraction of tier-0 patch (V={Vt0:.3g}) / |q|<57.5 sphere (V={Vpatch57:.3g}): hull {hull.volume/Vt0:.2e}/{hull.volume/Vpatch57:.2e}; mask {vols[0]/Vt0:.2e}/{vols[0]/Vpatch57:.2e}; dil1 {vols[1]/Vt0:.2e}/{vols[1]/Vpatch57:.2e}; dil2 {vols[2]/Vt0:.2e}/{vols[2]/Vpatch57:.2e}; mass frac of tier-0 {N/t0.sum():.2e}")
    np.save(sys.argv[1].replace(".h5", f"_lag{k}.q.npy"), Q.astype(np.float32))
    np.save(sys.argv[1].replace(".h5", f"_lag{k}.idx.npy"), s.astype(np.int64))
