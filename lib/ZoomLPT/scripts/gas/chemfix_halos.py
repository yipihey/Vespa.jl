#!/usr/bin/env python3
# chemfix_halos.py SNAP.h5 OUT.npz -- tier-0 FoF (b=0.2) + spherical overdensity (M200m, all tiers, "DM carries all matter") of every halo within 20 kpc proper of the densest gas;
# gas density maxima n_H > 1e4 (connected components of leaf cells).  SNAP.h5 from chemfix_dump.jl.  CPU only.
import sys, h5py, numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
f = h5py.File(sys.argv[1], "r"); A = dict(f.attrs); L = A["L"]; h = A["h"]; z = A["z"]
PCbox = L * 1e6 / (h * (1 + z))                              # pc proper per box unit (L in Mpc/h)
x = np.c_[f["px"][:], f["py"][:], f["pz"][:]]; V = f["V"][:]; Vm = V.min(); tier = np.rint(np.log(V / Vm) / np.log(8)).astype(int)
Mpart = V / A["fc"] * A["Omega_m"] * 2.775366e11 / h          # Msun (physical h removed)
cp = A["cpeak"]
d_box = (Vm / L**3) ** (1 / 3) if False else (Vm) ** (1 / 3) / L   # tier-0 mean spacing, box units (V in (Mpc/h)^3)
t0 = np.where(tier == 0)[0]; X0 = x[t0]
tree0 = cKDTree(X0); pairs = tree0.query_pairs(0.2 * d_box, output_type="ndarray")
n0 = len(t0); g = coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n0, n0)); ng, lab = connected_components(g, directed=False)
cnt = np.bincount(lab, minlength=ng); keep = np.where(cnt >= 100)[0]
sys.stdout.reconfigure(line_buffering=True); print(f"{sys.argv[1]}: z={z:.4f} tier-0 spacing {d_box*L*1e3:.4f} ckpc/h, FoF groups N>=100: {len(keep)}; PC/box {PCbox:.4g}")
treeA = cKDTree(x); rhobar_fac = 1.0 / L**3        # rho/rhobar = sum(V/fc)/L^3 / (4pi/3 r^3)
Vall = V / A["fc"]
out = []; done = []   # (centre, R200 box) of halos already found: later FoF fragments inside one are skipped
for gi in sorted(keep, key=lambda g: -cnt[g]):
    mem = np.where(lab == gi)[0]; c = X0[mem].mean(0)
    if any(np.linalg.norm(c - dc) < max(dr_, 3 * d_box) for dc, dr_ in done): continue
    # shrinking sphere on all particles, start 4 x FoF rms radius
    rms = np.sqrt(((X0[mem] - c) ** 2).sum(1).mean()); r = max(4 * rms, 20 * d_box)
    for _ in range(60):
        idx = treeA.query_ball_point(c, r)
        if len(idx) < 50: break
        w = Vall[idx]; c = (x[idx] * w[:, None]).sum(0) / w.sum(); r *= 0.9
        if r < 3 * d_box: break
    rmax = min(0.01, max(10 * rms, 60 * d_box)); idx = np.array(treeA.query_ball_point(c, rmax)); dr = np.linalg.norm(x[idx] - c, axis=1); o = np.argsort(dr); dr = dr[o]; idx = idx[o]
    cm = np.cumsum(Vall[idx]) * rhobar_fac; rho = cm / (4 * np.pi / 3 * np.maximum(dr, 1e-12) ** 3)
    n = np.arange(1, len(dr) + 1); ok = n > 50; j = np.where(ok & (rho < 200))[0]
    # outermost sensible: first crossing below 200 after having been above
    if not ok.any() or not (rho[ok] >= 200).any(): R200 = np.nan; M200 = np.nan; N200 = 0; comp = np.zeros(6)
    else:
        above = np.where(ok & (rho >= 200))[0]; first_below = j[j > above[0]]
        N200 = (first_below[0] if len(first_below) else len(dr)); R200 = dr[N200 - 1]; M200 = cm[N200 - 1] * L**3 * A["Omega_m"] * 2.775366e11 / h
        comp = np.bincount(tier[idx[:N200]], weights=Mpart[idx[:N200]] , minlength=6) / Mpart[idx[:N200]].sum()
    if any(np.linalg.norm(c - dc) < 0.5 * dr_ for dc, dr_ in done): continue
    dpk = np.linalg.norm(c - cp) * PCbox; done.append((c, R200 if np.isfinite(R200) else 3 * d_box))
    out.append((dpk, len(mem), c, R200 * PCbox, M200, N200, comp, np.linalg.norm(c - A["core_c"]) * PCbox))
out.sort(key=lambda t: t[0])
print("FoF/SO halos, sorted by distance to the densest gas cell (proper pc); R200 proper pc; M200m Msun; comp = mass fraction by tier 0..5 inside R200")
rows = []
for dpk, nf, c, R, M, N, comp, dco in out:
    if dpk > 20e3: continue
    print(f"  d_gas={dpk:9.1f} pc  N_FoF={nf:7d} centre=({c[0]:.5f},{c[1]:.5f},{c[2]:.5f})  R200={R:8.1f} pc  M200m={M:.3e}  N200={N:6d}  tier0 frac={comp[0]:.3f} t1={comp[1]:.3f} t>=2={comp[2:].sum():.3f}  d(core_c)={dco:.0f} pc")
    rows.append([dpk, nf, *c, R, M, N, *comp, dco])
np.save(sys.argv[2] + ".halos.npy", np.array(rows))
print("tracker core_c to peak: %.1f pc;  SO centre of the tracked core (tracker core.c) offset" % (np.linalg.norm(cp - A["core_c"]) * PCbox))
# ---- gas maxima ----
gx = np.c_[f["g_x"][:], f["g_y"][:], f["g_z"][:]]; dx = f["g_dx"][:]; nH = A["nHm"] * f["g_rho"][:]; T = f["g_T"][:]; lev = f["g_l"][:]
Mu = A["Omega_m"] * 2.775366e11 * L**3 / h; gm = A["fb"] * f["g_rho"][:] * dx**3 * Mu
sel = np.where(nH > 1e4)[0]; print(f"gas cells n_H>1e4: {len(sel)}")
if len(sel):
    s = gx[sel]; ds = dx[sel]; tr = cKDTree(s); pr = tr.query_pairs(2.0 * ds.max(), output_type="ndarray")
    ok = np.all(np.abs(s[pr[:, 0]] - s[pr[:, 1]]) <= 1.0001 * (ds[pr[:, 0]] + ds[pr[:, 1]])[:, None] / 2, axis=1); pr = pr[ok]
    ns = len(sel); gg = coo_matrix((np.ones(len(pr), np.int8), (pr[:, 0], pr[:, 1])), shape=(ns, ns)); nc, cl = connected_components(gg, directed=False)
    halos = np.array(rows)
    for k in range(nc):
        m = np.where(cl == k)[0]; ip = m[np.argmax(nH[sel][m])]; pk = s[ip]; Mc = gm[sel][m].sum()
        hd = "-"
        if len(halos): j = np.argmin(np.linalg.norm(halos[:, 2:5] - pk, axis=1)); hd = f"nearest halo centre {np.linalg.norm(halos[j,2:5]-pk)*PCbox:.0f} pc (M200m {halos[j,6]:.2e}, R200 {halos[j,5]:.0f} pc)"
        print(f"  gas obj {k}: {len(m)} cells, peak n_H {nH[sel][ip]:.3e} T {T[sel][ip]:.0f} at ({pk[0]:.6f},{pk[1]:.6f},{pk[2]:.6f}) lev {lev[sel][ip]}, M_gas(n>1e4) {Mc:.3g} Msun; d_peak {np.linalg.norm(pk-cp)*PCbox:.2f} pc; {hd}")
    # local maxima among the densest cells (>=0.3 n_max): distinct sites?
    top = np.argsort(-nH)[:3000]; pk = gx[top]; 
    print("top-cell spread: cells with n_H > 0.3 n_max:", (nH > 0.3 * nH.max()).sum(), " max sep from peak [pc]: %.3f" % (np.linalg.norm(gx[nH > 0.3 * nH.max()] - gx[np.argmax(nH)], axis=1).max() * PCbox))
# ---- the tracker's core: tier-0 particles within 3 ckpc/h of core_c (the run's DM-centre; median of the fixed original-target particle set) ----
cc = A["core_c"]; idx = np.array(treeA.query_ball_point(cc, 3.0 / (L * 1e3))); print(f"tracker core_c: {len(idx)} particles within 3 ckpc/h (run log: n=1606); local rho/rhobar(<3 ckpc/h) = {Vall[idx].sum()/L**3/(4*np.pi/3*(3.0/(L*1e3))**3):.1f}")
c = cc.copy(); r = 3.0 / (L * 1e3)
for _ in range(80):
    ii = treeA.query_ball_point(c, r)
    if len(ii) < 50: break
    w = Vall[ii]; c = (x[ii] * w[:, None]).sum(0) / w.sum(); r *= 0.95
print(f"  shrinking-sphere centre from core_c: {c}  moved {np.linalg.norm(c-cc)*PCbox:.0f} pc, final r {r*PCbox:.1f} pc; dist to densest gas {np.linalg.norm(c-cp)*PCbox:.0f} pc")
