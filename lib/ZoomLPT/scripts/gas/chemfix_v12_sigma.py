#!/usr/bin/env python3
# chemfix_v12_sigma.py OUT.csv CKPT.h5 SNAP.h5  -- measured DM velocity dispersion profile (checkpoint, Float64 positions + velocities) against the isotropic/anisotropic Jeans prediction for the total
# (DM + gas) potential and against the gas (snapshot of the same lineage, nearest in time).  CPU only.
# Centre: DM-mass shrinking sphere (2 -> 0.15 pc, 8 iterations) started at the gas peak; frame velocity: DM mean inside 0.3 pc.  Per shell (8/decade 0.0125-3 pc):
#   N, sig_r, sig_t (1D tangential), beta = 1 - sig_t^2/sig_r^2, sig1 = sqrt((sig_r^2 + 2 sig_t^2)/3), vc = sqrt(G Mtot/r), sig_J = Jeans sigma_r for the measured beta (constant over +-1 shell, DM + gas mass),
#   gas: sig_g1 = 1D rms about the shell's mass-weighted mean (turbulence + net motion), vrot_g = mass-weighted azimuthal speed about the gas angular-momentum axis, cs = adiabatic sound speed.
import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from chemfix_v12_common import *
out, ck, sp = sys.argv[1:4]
f = h5py.File(ck, "r"); A = dict(f.attrs); pos = np.array([f[k][:] for k in "xyz"]).T; vel = np.array([f["v" + k][:] for k in "xyz"]).T; m = f["m"][:] / 64.0
S = Snap(sp); zc = A["z"]; print(f"ckpt z={zc:.4f} snapshot z={S.z:.4f} (dt = {1e3*(t_myr(S.z)-t_myr(zc)):.1f} kyr) n_Hmax(snap) = {S.nHmax:.3g}")
# the ckpt dump is relative to the cpeak of its own snapshot: both must be the same file
assert np.allclose(A["cpeak"], S.cpeak), "ckpt dump and snapshot must share the centre"
c = np.zeros(3)
for rad in [2.0, 1.0, 0.6, 0.4, 0.3, 0.25, 0.2, 0.15]:
    s = np.sqrt(((pos - c)**2).sum(1)) < rad; c = (pos[s] * m[s, None]).sum(0) / m[s].sum()
print(f"DM-centroid offset from the gas peak: {np.sqrt((c**2).sum()):.4f} pc  ({c})")
pos = pos - c; r = np.sqrt((pos**2).sum(1)); core = r < 0.3; vb = (vel[core] * m[core, None]).sum(0) / m[core].sum(); vel = vel - vb
S.gpos = S.gpos - c; S.gr = np.sqrt((S.gpos**2).sum(1)); S.pos = S.pos - c; S.r = np.sqrt((S.pos**2).sum(1))
gcore = (S.gnH > 1e5) & (S.gr < 1.0); vgb = (S.gv[gcore] * S.gm[gcore, None]).sum(0) / S.gm[gcore].sum()
print(f"DM bulk velocity (r<0.3) {vb} km/s ; gas n_H>1e5 mean velocity {vgb} km/s  (difference {np.sqrt(((vb-vgb)**2).sum()):.3f} km/s)")
rg = 10 ** np.arange(np.log10(0.01), np.log10(12.0), 1 / 40)
o = np.argsort(r); cs_ = np.concatenate([[0], np.cumsum(m[o])]); Md = cs_[np.searchsorted(r[o], rg, side="right")]; Mg = S.gas_enc(rg); Mt = Md + Mg
edges = 10 ** np.arange(np.log10(0.0100), np.log10(3.0) + 1e-9, 1 / 8); rc = np.sqrt(edges[1:] * edges[:-1])
rhat = pos / np.maximum(r, 1e-9)[:, None]; vr = (vel * rhat).sum(1); vt2 = (vel**2).sum(1) - vr**2
from scipy.ndimage import gaussian_filter1d
lM = gaussian_filter1d(np.log(np.maximum(Md, 0.0242)), 6.0, mode="nearest"); sl = np.gradient(lM, np.log(rg)); rho_s = np.exp(lM) * np.clip(sl, 0.3, 3.0) / (4 * np.pi * rg**3)
# gas angular momentum axis (n_H > 1e5)
Lg = np.cross(S.gpos[gcore], S.gv[gcore] - vgb) * S.gm[gcore, None]; Lax = Lg.sum(0) / np.linalg.norm(Lg.sum(0))
hdr = "r,N,sig_r,sig_t,beta,sig1,vc,vc_dm,sig_J,sig_J_beta,sig_g1,vrot_g,cs,vr_g,M_dm,M_gas"; rows = []
for k in range(len(rc)):
    lo, hi = edges[k], edges[k + 1]; s = (r >= lo) & (r < hi); N = int(s.sum()); rr = rc[k]
    sr = np.sqrt(np.mean(vr[s]**2)); st = np.sqrt(np.mean(vt2[s]) / 2); beta = 1 - st**2 / sr**2; s1 = np.sqrt((sr**2 + 2 * st**2) / 3)
    Mt_r = np.interp(rr, rg, Mt); vc = np.sqrt(G * Mt_r / rr); vcd = np.sqrt(G * np.interp(rr, rg, Md) / rr)
    bj = float(np.clip(beta, -0.5, 0.5)); sJ = np.sqrt(np.interp(rr, rg, jeans_sr2(rg, rho_s, Mt, 0.0))); sJb = np.sqrt(np.interp(rr, rg, jeans_sr2(rg, rho_s, Mt, bj)))
    sg = (S.gr >= lo) & (S.gr < hi); w = S.gm[sg]
    if w.sum() > 0:
        gv = S.gv[sg]; mu = (gv * w[:, None]).sum(0) / w.sum(); sg1 = np.sqrt((((gv - mu)**2).sum(1) * w).sum() / w.sum() / 3)
        ph = np.cross(Lax[None], S.gpos[sg]); ph /= np.maximum(np.linalg.norm(ph, axis=1), 1e-12)[:, None]; vrot = (((gv - vgb) * ph).sum(1) * w).sum() / w.sum()
        gr_ = S.gpos[sg] / np.maximum(S.gr[sg], 1e-9)[:, None]; vrg = (((gv - vgb) * gr_).sum(1) * w).sum() / w.sum()
        T = (S.gT[sg] * w).sum() / w.sum(); cs = np.sqrt(5 / 3 * KB_MH * T / 1.22)
    else: sg1 = vrot = cs = vrg = np.nan
    rows.append([rr, N, sr, st, beta, s1, vc, vcd, sJ, sJb, sg1, vrot, cs, vrg, np.interp(rr, rg, Md), np.interp(rr, rg, Mg)])
with open(out, "w") as fo:
    fo.write(hdr + "\n"); [fo.write(",".join(f"{x:.6g}" for x in rw) + "\n") for rw in rows]
print(hdr); [print(" ".join(f"{x:9.4g}" for x in rw)) for rw in rows]
