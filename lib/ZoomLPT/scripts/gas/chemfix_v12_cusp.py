#!/usr/bin/env python3
# CENTRE=dm (default) recentres on the DM shrinking-sphere centre (4 pc -> 0.3 pc; C5b 12 -> 3 pc); CENTRE=gas keeps the densest gas cell.
# chemfix_v12_cusp.py OUT.csv LABEL=SNAP.h5 ... -- DM density profile about the densest gas cell for chemfix_v12_snapdump.jl dumps (L28*) and for chemfix_dump.jl dumps (any file with px/py/pz/V, e.g. v7/C5b_1e+06.h5; detected by key "px").
# rho_dm(r) in 8 shells/decade (0.01-24 pc), N per shell, log-log slope over 0.03-0.3, 0.3-3, 3-24 pc (least squares in shells with N >= 20), M_gas/M_dm(<r) where gas cells are present.  CPU only.
import sys, os, numpy as np, h5py
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from chemfix_v12_common import *
out = sys.argv[1]; edges = 10 ** np.arange(-2, np.log10(24.0) + 1e-9, 1 / 8); rc = np.sqrt(edges[1:] * edges[:-1]); rows = []; slopes = []
w1 = lambda d: d - np.round(d)
for arg in sys.argv[2:]:
    lab, path = arg.split("=", 1); f = h5py.File(path, "r"); A = dict(f.attrs)
    if "px" in f:       # chemfix_dump.jl: Float64 box positions of all particles, V in (Mpc/h)^3
        z = A["z"]; PC = A["L"] * 1e6 / (A["h"] * (1 + z)); c = np.array(A["cpeak"]); h = A["h"]
        cube = 30.0 / PC; ok = np.ones(f["px"].shape[0], bool)
        P = [f[k][:] for k in ("px", "py", "pz")]
        for i in range(3): ok &= np.abs(w1(P[i] - c[i])) < cube
        pos = np.array([w1(P[i][ok] - c[i]) * PC for i in range(3)]).T; m = f["V"][:][ok] * A["Omega_m"] * 2.775366e11 / h; nH = A["nHmax"]
        if os.environ.get("CENTRE", "dm") == "dm": cd_ = shrink_centre(pos, m, 12.0, 3.0, 30); print(f"   {lab}: DM shrinking-sphere centre {np.sqrt((cd_**2).sum()):.3f} pc from the densest gas cell"); pos = pos - cd_
        rg = np.sqrt((np.array([w1(f["g_" + k][:] - c[i]) * PC for i, k in enumerate("xyz")])**2).sum(0)); gm = A["fb"] * f["g_rho"][:] * (f["g_dx"][:])**3 * A["Omega_m"] * 2.775366e11 * A["L"]**3 / h
    else:
        S = Snap(path, rmax=30.0)
        if os.environ.get("CENTRE", "dm") == "dm": c = shrink_centre(S.pos, S.m, 4.0, 0.3); print(f"   {lab}: DM shrinking-sphere centre {np.sqrt((c**2).sum()):.3f} pc from the densest gas cell"); recentre(S, c)
        pos, m = S.pos, S.m; z = S.z; nH = S.nHmax; rg = S.gr; gm = S.gm
    r = np.sqrt((pos**2).sum(1)); N = np.histogram(r, edges)[0]; M = np.histogram(r, edges, weights=m)[0]; vol = 4 / 3 * np.pi * (edges[1:]**3 - edges[:-1]**3); rho = M / vol
    Mg = np.histogram(rg, edges, weights=gm)[0]; Mdm_c = np.cumsum(M); Mg_c = np.cumsum(Mg)
    sl = []
    for lo, hi in ((0.03, 0.3), (0.3, 3.0), (3.0, 24.0)):
        s = (rc >= lo) & (rc <= hi) & (N >= 20); sl.append(-np.polyfit(np.log(rc[s]), np.log(rho[s]), 1)[0] if s.sum() >= 3 else np.nan)
    print(f"{lab}: z={z:.4f} n_Hmax={nH:.3g} m_min={m.min():.4g} Msun  slopes -dlnrho/dlnr: 0.03-0.3 pc {sl[0]:.2f}  0.3-3 pc {sl[1]:.2f}  3-24 pc {sl[2]:.2f}", flush=True)
    for k in range(len(rc)): rows.append([lab, z, nH, rc[k], N[k], rho[k], Mdm_c[k], Mg_c[k]])
    slopes.append((lab, nH, *sl))
with open(out, "w") as fo:
    fo.write("label,z,nHmax,r,N,rho_dm,Mdm_enc,Mgas_enc\n"); [fo.write(",".join(x if isinstance(x, str) else f"{x:.6g}" for x in r) + "\n") for r in rows]
print("wrote", out)
