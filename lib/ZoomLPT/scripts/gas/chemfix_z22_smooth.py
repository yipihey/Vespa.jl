#!/usr/bin/env python3
# chemfix_z22_smooth.py SNAP.h5 OUTDIR CX CY CZ -- DM force-smoothing scale: radius r_s at which the gas mass within a sphere of radius r around a typical tier-0 particle
# (median over tier-0 particles within RSEL=10 pc of the gas peak (CX,CY,CZ)) equals m_DM.  Gas cells (cubes) are sampled by NSUB^3 equal-mass sub-points each (cells within RMAX of the peak).
# Prints r_s [pc proper], the matching AMR level (cell size = r_s, level-18 cell = 0.0078125 pc at this box) and percentiles over the particles.
import sys, os, h5py, numpy as np
from scipy.spatial import cKDTree
snap, out = sys.argv[1:3]; c = np.array(sys.argv[3:6], float); f = h5py.File(snap, "r"); A = dict(f.attrs); L = A["L"]; PC = L * 1e6 / (A["h"] * (1 + A["z"]))
Mu = A["Omega_m"] * 2.775366e11 * L**3 / A["h"]; w1 = lambda d: d - np.round(d); RSEL = float(os.environ.get("Z22_RSEL", "10")); RMAX = RSEL + 12.0; NSUB = 3; NPART = int(os.environ.get('Z22_NPART', '400'))
gx = np.c_[f["g_x"][:], f["g_y"][:], f["g_z"][:]]; dx = f["g_dx"][:]; gm = A["fb"] * f["g_rho"][:] * dx**3 * Mu
sel = np.where(np.linalg.norm(w1(gx - c), axis=1) * PC < RMAX + 2)[0]; print("cells within", RMAX + 2, "pc:", len(sel), "finest dx", dx.min() * PC)
off = (np.arange(NSUB) + 0.5) / NSUB - 0.5; O = np.array(np.meshgrid(off, off, off, indexing="ij")).reshape(3, -1).T
P = (gx[sel][:, None, :] + dx[sel][:, None, None] * O[None]).reshape(-1, 3); W = np.repeat(gm[sel] / NSUB**3, NSUB**3)
Pp = c + w1(P - c); tree = cKDTree(Pp * PC)
V = f["V"][:]; t0 = V < 1.5 * V.min(); mdm = V[t0][0] * A["Omega_m"] * 2.775366e11 / A["h"]
px = np.c_[f["px"][:][t0], f["py"][:][t0], f["pz"][:][t0]]; dp = np.linalg.norm(w1(px - c), axis=1) * PC; ip = np.where(dp < RSEL)[0]; ntot = len(ip); ip = np.random.default_rng(1).choice(ip, min(NPART, ntot), replace=False); X = (c + w1(px[ip] - c)) * PC
print(f"tier-0 particles within {RSEL} pc of the peak: {ntot} (random subsample {len(ip)}); m_DM = {mdm:.3f} Msun")
rg = 10 ** np.arange(-1.0, 1.01, 0.05); Mloc = np.zeros((len(ip), len(rg)))
for j, r in enumerate(rg):
    for k, nb in enumerate(tree.query_ball_point(X, r, workers=8)): Mloc[k, j] = W[nb].sum() if len(nb) else 0.0
def cross(m, thr):
    i = np.where(m >= thr)[0]
    if not len(i): return np.nan
    i = i[0]
    return rg[0] if i == 0 else np.exp(np.interp(np.log(thr), np.log(np.maximum(m[i-1:i+1], 1e-30)), np.log(rg[i-1:i+1])))
med = np.median(Mloc, axis=0); rs = cross(med, mdm); lev = lambda r: 18 - np.log2(r / 0.0078125)
print(f"MEDIAN: r_s(M_gas(<r)=m_DM) = {rs:.4g} pc proper -> AMR level (cell size = r_s) {lev(rs):.2f}")
for q in (16, 84): print(f"  p{q} of the particles: r_s = {cross(np.percentile(Mloc, q, axis=0), mdm):.4g} pc (level {lev(cross(np.percentile(Mloc, q, axis=0), mdm)):.2f})")
rsp = np.array([cross(Mloc[k], mdm) for k in range(len(ip))]); print(f"  per-particle r_s: median {np.nanmedian(rsp):.4g}, p16 {np.nanpercentile(rsp, 16):.4g}, p84 {np.nanpercentile(rsp, 84):.4g}, min {np.nanmin(rsp):.4g}")
print(f"  distances of the selected particles from the peak: median {np.median(dp[ip]):.2f} pc;  for r_s/2 (2 cells per r_s) level {lev(rs/2):.2f}")
np.savetxt(f"{out}/smooth_localmass.csv", np.c_[rg, med, np.percentile(Mloc, 16, axis=0), np.percentile(Mloc, 84, axis=0)], delimiter=",", header=f"m_DM={mdm:.3f} r_s_median={rs:.5g}\nr_pc,Mgas_med,Mgas_p16,Mgas_p84")
