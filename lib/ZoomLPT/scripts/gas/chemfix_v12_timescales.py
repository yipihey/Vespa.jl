#!/usr/bin/env python3
# chemfix_v12_timescales.py OUT.csv SNAP.h5 [SNAP.h5 ...]  -- diagnostic timescales vs radius for a tier-0 DM particle (m = 0.024 Msun) in the L28 gas runs.  CPU only (workers <= 16).
# Per snapshot and radius shell (8/decade, 0.0125-3 pc, centre = densest gas cell):
#   rho_dm, rho_g (shell mean) and rho_g_dm (gas density at the DM particles' positions, nearest-cell-centre), Mtot = M_dm + M_gas, v_c, sig1 (1D isotropic Jeans dispersion of the DM),
#   cs (mass-weighted adiabatic sound speed, mu = 1.22, gamma = 5/3), Mach = sqrt(3) sig1 / cs,
#   t_DF = v^3 / (4 pi G^2 m rho_g I)  with the Ostriker (1999, ApJ 513, 252) linear-theory I(M):  M < 1: I = 0.5 ln((1+M)/(1-M)) - M ;  M > 1: I = 0.5 ln(1 - M^-2) + ln(r_max/r_min),
#   r_min = max(G m / v^2, EPS), r_max = r (local radius); v = sqrt(3) sig1.  (I is floored at 0.1 to keep the formula defined where r ~ EPS.)  t_E = t_DF / 2 is the e-folding time of the kinetic energy.
#   t_rel = 0.34 sig1^3 / (G^2 m rho_dm lnL) (local two-body relaxation time, Binney & Tremaine 2008 eq. 1.32 form, lnL = ln(r / max(G m/sig1^2, EPS))).  The textbook N/(8 ln N) t_cross is NOT used: it assumes a self-gravitating
#   system (sig^2 ~ G M/r), whereas inside 0.1 pc the DM has sig1 = 2 km/s >> v_c (column vc_over_sig1 = 0.3-0.5): the particles are passers-by of a hot, shallow core, and the rate is set by the local rho_dm and sig1.
#   sig1 = isotropic Jeans dispersion in the total (DM + gas) potential, validated against the measured checkpoint dispersions to 5-10 % (chemfix_v12_sigma.py).
#   t_ff = sqrt(3 pi / (32 G rho_tot)), rho_tot = 3 Mtot / (4 pi r^3) (mean inside r).
import sys, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from chemfix_v12_common import *
out = sys.argv[1]; rows = []; hdr = "snap,z,t_Myr,nHmax,r,N_dm,rho_dm,rho_g,rho_g_dm,Mdm,Mgas,vc,sig1,cs,Mach,lnL_df,I,t_DF_Myr,t_DF_dm_Myr,t_rel_Myr,vc_over_sig1,t_ff_Myr"
edges = 10 ** np.arange(np.log10(0.0100), np.log10(3.0) + 1e-9, 1 / 8); rc = np.sqrt(edges[1:] * edges[:-1])
def ostriker_I(M, lnL):
    I = np.where(M < 1, 0.5 * np.log((1 + np.minimum(M, 0.999999)) / (1 - np.minimum(M, 0.999999))) - M, 0.5 * np.log(np.maximum(1 - 1 / np.maximum(M, 1.0000001)**2, 1e-12)) + lnL)
    return np.maximum(I, 0.1)
tprev = None
for path in sys.argv[2:]:
    S = Snap(path); t = t_myr(S.z); lab = path.split("/")[-1].replace(".h5", "")
    rg = 10 ** np.arange(np.log10(0.01), np.log10(14.0), 1 / 40); Md = S.dm_enc(rg); Mg = S.gas_enc(rg); Mt = Md + Mg
    # smooth DM density from the enclosed mass: rho = M/(4 pi r^3) dlnM/dlnr with ln M smoothed over 0.15 dex (the 0.01-0.03 pc range holds only O(10-100) particles)
    from scipy.ndimage import gaussian_filter1d
    lM = gaussian_filter1d(np.log(np.maximum(Md, 0.0242)), 6.0, mode="nearest"); sl = np.gradient(lM, np.log(rg))
    rho_s = np.exp(lM) * np.clip(sl, 0.3, 3.0) / (4 * np.pi * rg**3)
    sr2 = jeans_sr2(rg, rho_s, Mt, 0.0)
    tree = cKDTree(S.gpos); sel = S.r < 3.2; dd, ii = tree.query(S.pos[sel], workers=16); rhog_at = S.rhog[ii]; rsel = S.r[sel]
    for k in range(len(rc)):
        lo, hi = edges[k], edges[k + 1]; r = rc[k]
        sd = (S.r >= lo) & (S.r < hi); N = int(sd.sum()); sm = (rsel >= lo) & (rsel < hi)
        vol = 4 / 3 * np.pi * (hi**3 - lo**3); rho_dm = S.m[sd].sum() / vol
        sg = (S.gr >= lo) & (S.gr < hi); rho_g = S.gm[sg].sum() / vol      # cells are assigned by centre: noisy at r ~ dx but the DF is computed from the more robust rho_g_dm too
        rho_g_dm = rhog_at[sm].mean() if sm.any() else np.nan
        Mt_r = np.interp(r, rg, Mt); Md_r = np.interp(r, rg, Md); Mg_r = np.interp(r, rg, Mg); vc = np.sqrt(G * Mt_r / r)
        sig1 = np.sqrt(np.interp(r, rg, sr2)); T_w = np.average(S.gT[sg], weights=S.gm[sg]) if sg.any() and S.gm[sg].sum() > 0 else np.nan
        cs = np.sqrt(5 / 3 * KB_MH * T_w / 1.22) if np.isfinite(T_w) else np.nan
        m = 0.0242; v = np.sqrt(3) * sig1; Mach = v / cs; rmin = max(G * m / v**2, EPS); lnL = np.log(max(r / rmin, 1.0001)); I = float(ostriker_I(np.array(Mach), lnL))
        tdf = v**3 / (4 * np.pi * G**2 * m * rho_g_dm * I) * MYR; tdf_s = v**3 / (4 * np.pi * G**2 * m * rho_g * I) * MYR if rho_g > 0 else np.nan
        lnLd = np.log(max(r / max(G * m / sig1**2, EPS), 1.0001)); trel = 0.34 * sig1**3 / (G**2 * m * rho_dm * lnLd) * MYR
        tff = np.sqrt(3 * np.pi / (32 * G * (3 * Mt_r / (4 * np.pi * r**3)))) * MYR
        rows.append([lab, S.z, t, S.nHmax, r, N, rho_dm, rho_g, rho_g_dm, Md_r, Mg_r, vc, sig1, cs, Mach, lnL, I, tdf, tdf_s, trel, vc / sig1, tff])
    print(f"{lab}: z={S.z:.4f} t={t:.4f} Myr n_Hmax={S.nHmax:.3g}" + (f"  dt to previous = {1e3*(t-tprev):.1f} kyr" if tprev else ""), flush=True); tprev = t
with open(out, "w") as f:
    f.write(hdr + "\n")
    for r in rows: f.write(",".join(str(x) if isinstance(x, str) else f"{x:.6g}" for x in r) + "\n")
print("wrote", out)
