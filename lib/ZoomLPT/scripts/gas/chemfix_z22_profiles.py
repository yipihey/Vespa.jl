#!/usr/bin/env python3
# chemfix_z22_profiles.py SNAP.h5 OUTDIR CX CY CZ [LABEL] -- spherical radial profiles about one centre (box units) of a chemfix_dump.jl HDF5 (needs g_vx..g_xHD from the extended dump), CPU only.
# Writes OUTDIR/profile_LABEL.csv (log bins 0.01 pc .. 2 R200 proper) + prints the 1 m_DM / 10 m_DM enclosed-gas radii.  R200 from env Z22_R200 (pc proper).
# Columns: r_lo r_hi r_mid nH(mass-wtd) T xH2 xHD rho_gas rho_dm(Msun/pc^3) Mgas_in Mdm_in Mtot_in N_t0_in Mgas_in/mDM ratio_BE vr vrot vcirc dxmin dxmean ncell
# x_e is NOT stored in the run snapshots (only rho,T,xH2,xHD,v) so it cannot be profiled.  DM velocities are not stored either (v_circ from enclosed gas+DM mass).
import sys, os, h5py, numpy as np
G = 6.674e-8; mH = 1.6735e-24; kB = 1.380649e-16; Msun = 1.989e33; pc = 3.0857e18
snap, out, cx, cy, cz = sys.argv[1], sys.argv[2], *map(float, sys.argv[3:6]); label = sys.argv[6] if len(sys.argv) > 6 else "c"
f = h5py.File(snap, "r"); A = dict(f.attrs); L = A["L"]; h = A["h"]; z = A["z"]; PC = L * 1e6 / (h * (1 + z)); R200 = float(os.environ.get("Z22_R200", "3000"))
Mu = A["Omega_m"] * 2.775366e11 * L**3 / h; c = np.array([cx, cy, cz]); w1 = lambda d: d - np.round(d)
gx = [f["g_x"][:], f["g_y"][:], f["g_z"][:]]; dx = f["g_dx"][:]; rho = f["g_rho"][:]; gm = A["fb"] * rho * dx**3 * Mu; nH = A["nHm"] * rho
T = f["g_T"][:]; x2 = f["g_xH2"][:]; xhd = f["g_xHD"][:]; kms = 100 * L * (1 + z); v = [f["g_v" + a][:] * kms for a in "xyz"]
d = [w1(gx[i] - c[i]) * PC for i in range(3)]; r = np.sqrt(d[0]**2 + d[1]**2 + d[2]**2)
rb = float(os.environ.get("Z22_RB", "0.5")); sb = r < rb
if not sb.any(): sb = r <= np.sort(r)[50]
vb = [(gm[sb] * v[i][sb]).sum() / gm[sb].sum() for i in range(3)]
rr = np.maximum(r, 1e-12); ux = [d[i] / rr for i in range(3)]; vv = [v[i] - vb[i] for i in range(3)]
vr = sum(ux[i] * vv[i] for i in range(3)); cr = [ux[1]*vv[2]-ux[2]*vv[1], ux[2]*vv[0]-ux[0]*vv[2], ux[0]*vv[1]-ux[1]*vv[0]]
V = f["V"][:]; Vm = V.min(); t0 = V < 1.5 * Vm; mdm = V * A["Omega_m"] * 2.775366e11 / h; mDM0 = mdm[t0][0]
px = [f["p" + a][:] for a in "xyz"]; pr = np.sqrt(sum((w1(px[i] - c[i]) * PC)**2 for i in range(3)))
edges = 10 ** np.arange(-2.0, np.log10(2 * R200) + 1e-9, 1 / 12); nb = len(edges) - 1
def hist(rv, w): return np.histogram(rv, bins=edges, weights=w)[0]
M = hist(r, gm); mw = lambda q: hist(r, gm * q) / np.maximum(M, 1e-300)
MnH = mw(nH); MT = mw(T); Mx2 = mw(x2); Mxhd = mw(xhd); Mvr = mw(vr); Mrx = hist(r, gm * cr[0]); Mry = hist(r, gm * cr[1]); Mrz = hist(r, gm * cr[2])
vrot = np.sqrt(Mrx**2 + Mry**2 + Mrz**2) / np.maximum(M, 1e-300)
Vsh = 4 * np.pi / 3 * (edges[1:]**3 - edges[:-1]**3); rho_g = M / Vsh; rho_d = hist(pr, mdm) / Vsh
o = np.argsort(r); cg = np.cumsum(gm[o]); rs = r[o]; od = np.argsort(pr); cd = np.cumsum(mdm[od]); ps = pr[od]
enc = lambda cs, rs_, xx: np.where(np.searchsorted(rs_, xx, side="right") == 0, 0.0, cs[np.maximum(np.searchsorted(rs_, xx, side="right") - 1, 0)])
Mg = enc(cg, rs, edges[1:]); Md = enc(cd, ps, edges[1:])
t0r = np.sort(pr[t0]); Nt0 = np.searchsorted(t0r, edges[1:], side="right")
# finest cell size per bin
bi = np.clip(np.searchsorted(edges, r, side="right") - 1, -1, nb); okb = (bi >= 0) & (bi < nb)
ncell = np.bincount(bi[okb], minlength=nb); dxmin = np.full(nb, np.inf)
np.minimum.at(dxmin, bi[okb], dx[okb] * PC); dxmin[~np.isfinite(dxmin)] = np.nan
dxmean = hist(r, dx * PC) / np.maximum(ncell, 1)
rm = np.sqrt(edges[:-1] * edges[1:]); rh = edges[1:]
cs = np.sqrt(kB * MT / (1.22 * mH)); rho_cgs = MnH * mH / 0.76
MBE = 1.18 * cs**3 / (G**1.5 * np.sqrt(np.maximum(rho_cgs, 1e-40))) / Msun
vc = np.sqrt(G * (Mg + Md) * Msun / (rh * pc)) / 1e5
with np.errstate(all="ignore"):
    hdr = "r_lo,r_hi,r_mid,nH,T,xH2,xHD,rho_gas,rho_dm,Mgas_in,Mdm_in,N_t0_in,Mgas_in_mDM,Mgas_over_MBE,vr,vrot,vcirc,vrot_over_vcirc,dxmin_pc,dxmean_pc,ncell,rho_gas_cgs,cs_kms"
    cols = [edges[:-1], edges[1:], rm, MnH, MT, Mx2, Mxhd, rho_g, rho_d, Mg, Md, Nt0, Mg / mDM0, Mg / MBE, Mvr, vrot, vc, vrot / vc, dxmin, dxmean, ncell, rho_g * Msun / pc**3, cs / 1e5]
    np.savetxt(f"{out}/profile_{label}.csv", np.array(cols).T, delimiter=",", header=f"z={z:.5f} mDM={mDM0:.3f} R200={R200:.1f} PC={PC:.5g} vb={vb[0]:.3f},{vb[1]:.3f},{vb[2]:.3f} RB={rb}\n" + hdr, comments="# ", fmt="%.6g")
    def rx(thr):
        i = np.where(Mg >= thr * mDM0)[0]
        if not len(i): return np.nan
        i = i[0]
        if i == 0: return edges[1]
        fr = (np.log(thr * mDM0) - np.log(Mg[i-1])) / (np.log(Mg[i]) - np.log(Mg[i-1])) if Mg[i-1] > 0 else 1.0
        return np.exp(np.log(edges[i]) + fr * (np.log(edges[i+1]) - np.log(edges[i])))
    r1, r10 = rx(1), rx(10)
    print(f"{label}: z={z:.4f} mDM(tier0)={mDM0:.3f} Msun; centre box={c}; bulk v within {rb} pc = {vb}; Mgas(<r)=1 mDM at r={r1:.4g} pc, =10 mDM at r={r10:.4g} pc; finest dx={dx.min()*PC:.4g} pc")
    np.save(f"{out}/marks_{label}.npy", np.array([r1, r10, mDM0, dx.min() * PC]))
