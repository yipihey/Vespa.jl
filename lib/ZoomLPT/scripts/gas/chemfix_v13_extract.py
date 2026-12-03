#!/usr/bin/env python3
# chemfix_v13_extract.py SNAP.h5 OUT.npz [RCUT_pc=20] -- cut gas leaf cells and DM particles within RCUT (proper pc, periodic) of the density peak (attr cpeak) of a chemfix_dump.jl HDF5.
# Positions are Float64 box coordinates minus the peak, wrapped, times PC (proper pc per box unit).  Velocities km/s (peculiar, 100 L (1+z) factor as chemfix_v10_core.py).  CPU only.
import sys, h5py, numpy as np
snap, out = sys.argv[1:3]; RCUT = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
f = h5py.File(snap, "r"); A = dict(f.attrs); L, h, z = A["L"], A["h"], A["z"]; PC = L * 1e6 / (h * (1 + z)); c = np.array(A["cpeak"]); w1 = lambda d: d - np.round(d); kms = 100 * L * (1 + z)
Mu = A["Omega_m"] * 2.775366e11 * L**3 / h
def sel(keys):
    idx = []; n = f[keys[0]].shape[0]; CH = 20_000_000
    for s in range(0, n, CH):
        ok = np.ones(min(CH, n - s), bool)
        for i, k in enumerate(keys): ok &= np.abs(w1(f[k][s:s + CH] - c[i])) * PC < RCUT
        idx.append(np.nonzero(ok)[0] + s)
    return np.concatenate(idx)
ig = sel(["g_x", "g_y", "g_z"]); ip = sel(["px", "py", "pz"])
X = np.stack([w1(f["g_" + a][:][ig] - c[k]) * PC for k, a in enumerate("xyz")], 1); dx = f["g_dx"][:][ig] * PC; rho = f["g_rho"][:][ig]
V = np.stack([f["g_v" + a][:][ig] * kms for a in "xyz"], 1)
Vp = f["V"][:][ip]; P = np.stack([w1(f["p" + a][:][ip] - c[k]) * PC for k, a in enumerate("xyz")], 1)
np.savez(out, X=X, dx=dx, nH=A["nHm"] * rho, T=f["g_T"][:][ig], x2=f["g_xH2"][:][ig], xhd=f["g_xHD"][:][ig], V=V, gm=A["fb"] * rho * (dx / PC)**3 * Mu, P=P, mdm=Vp * A["Omega_m"] * 2.775366e11 / h,
         z=z, PC=PC, nHmax=A["nHmax"], step=A["step"], cpeak=c, fb=A["fb"], Vp_min=Vp.min())
print(out, "cells", len(ig), "particles", len(ip), "dxmin pc", dx.min(), "mdm min", (Vp * A["Omega_m"] * 2.775366e11 / h).min())
