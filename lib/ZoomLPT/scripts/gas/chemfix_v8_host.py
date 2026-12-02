#!/usr/bin/env python3
# chemfix_v8_host.py SNAP.h5 [RSEARCH_PC=300] -- memory-lean host-halo measurement for runs with >1e8 particles (chemfix_halos.py's tier-0 FoF query_pairs needs >250 GB there):
# shrinking-sphere centre (all particles, V-weighted) started at the densest gas cell, then spherical overdensity M200m (rho_mean = total matter, "DM carries all matter", same convention as chemfix_halos.py),
# R200 (first crossing below 200 rhobar after >50 particles), offset of the densest gas from the SO centre, tier composition inside R200 and the nearest tier>=1 particle to the centre
# (contamination).  Also the same SO measured about the densest-gas cell directly.  CPU, single process.
import sys, h5py, numpy as np
from scipy.spatial import cKDTree
f = h5py.File(sys.argv[1], "r"); A = dict(f.attrs); L = A["L"]; h = A["h"]; z = A["z"]; PC = L * 1e6 / (h * (1 + z)); rs = float(sys.argv[2]) if len(sys.argv) > 2 else 300.0
x = np.c_[f["px"][:], f["py"][:], f["pz"][:]]; V = f["V"][:]; Vm = V.min(); tier = np.rint(np.log(V / Vm) / np.log(8)).astype(np.int8); Vall = V / A["fc"]; cp = A["cpeak"]
Mfac = L**3 * A["Omega_m"] * 2.775366e11 / h          # Msun per unit of sum(Vall)/L^3
print(f"{sys.argv[1]}: z={z:.4f} N={len(V)} tiers {np.bincount(tier).tolist()}; tier-0 particle mass (total matter) {Vall.min()/L**3*Mfac:.4g} Msun; PC/box {PC:.5g}", flush=True)
tree = cKDTree(x, leafsize=32, balanced_tree=False, compact_nodes=False)
def so(c, label):
    idx = np.array(tree.query_ball_point(c, rs / PC)); dr = np.linalg.norm(x[idx] - c, axis=1); o = np.argsort(dr); dr = dr[o]; idx = idx[o]
    cm = np.cumsum(Vall[idx]) / L**3; rho = cm / (4 * np.pi / 3 * np.maximum(dr, 1e-12) ** 3); n = np.arange(1, len(dr) + 1); ok = n > 50
    above = np.where(ok & (rho >= 200))[0]; below = np.where(ok & (rho < 200))[0]; below = below[below > above[0]] if len(above) else below
    if not len(above) or not len(below): print(f"  {label}: no R200 within {rs} pc (search sphere too small or no halo)"); return None
    N = below[0]; R = dr[N - 1]; M = cm[N - 1] * Mfac; comp = np.bincount(tier[idx[:N]], weights=Vall[idx[:N]], minlength=10); comp = comp / comp.sum()
    print(f"  {label}: centre box ({c[0]:.7f},{c[1]:.7f},{c[2]:.7f}) R200={R*PC:.2f} pc  M200m={M:.4e} Msun  N200={N}  mass fraction by tier 0..9: " + " ".join(f"{q:.2e}" for q in comp))
    return dict(c=c, R=R, M=M, N=N, idx=idx[:N], dr=dr[:N])
# shrinking sphere from the densest gas cell
c = np.array(cp); r = 150.0 / PC
for _ in range(200):
    ii = np.array(tree.query_ball_point(c, r))
    if len(ii) < 1000: break
    w = Vall[ii]; cn = (x[ii] * w[:, None]).sum(0) / w.sum(); c = cn; r *= 0.97
    if r * PC < 3: break
print(f"shrinking sphere centre {c}, final r {r*PC:.2f} pc ({len(ii)} particles); offset of densest gas cell from it: {np.linalg.norm(c-cp)*PC:.2f} pc", flush=True)
H = so(c, "SO about shrinking-sphere centre"); H0 = so(np.array(cp), "SO about densest gas cell")
# gas centre of mass and offset
gx = np.c_[f["g_x"][:], f["g_y"][:], f["g_z"][:]]; dx = f["g_dx"][:]; rho = f["g_rho"][:]; gm = A["fb"] * rho * dx**3 * Mfac
if H:
    d = np.linalg.norm(gx - H["c"], axis=1); Mg = gm[d < H["R"]].sum(); print(f"  M_gas(<R200) = {Mg:.4e} Msun ({Mg/H['M']:.3f} of M200m; cosmic f_b = {A['fb']:.3f}); densest-gas offset from SO centre = {np.linalg.norm(np.array(cp)-H['c'])*PC:.2f} pc = {np.linalg.norm(np.array(cp)-H['c'])/H['R']:.4f} R200")
    t1 = np.where(tier >= 1)[0]; t1tree = cKDTree(x[t1], leafsize=32, balanced_tree=False, compact_nodes=False); dn, jn = t1tree.query(H["c"]); dn0, jn0 = t1tree.query(np.array(cp))
    print(f"  CONTAMINATION: nearest tier>=1 particle to the SO centre: {dn*PC:.2f} pc = {dn/H['R']:.3f} R200 (tier {tier[t1[jn]]}); to the densest gas cell: {dn0*PC:.2f} pc;  tier>=1 particles inside R200: {(tier[H['idx']]>=1).sum()}, mass fraction {1-np.bincount(tier[H['idx']],weights=Vall[H['idx']],minlength=10)[0]/Vall[H['idx']].sum():.3e}")
    for t in range(1, 10):
        m = t1[tier[t1] == t]
        if len(m): print(f"    tier {t}: nearest to SO centre {np.linalg.norm(x[m]-H['c'],axis=1).min()*PC:.2f} pc (N total {len(m)})")
