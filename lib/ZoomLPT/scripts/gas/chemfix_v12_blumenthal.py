#!/usr/bin/env python3
# chemfix_v12_blumenthal.py OUT.csv REF.h5 SNAP.h5 [SNAP.h5 ...] -- positions-only adiabatic-contraction test between snapshots of one run (no velocities needed), centred on the DM shrinking-sphere centre of each snapshot.
# (E) Eulerian: Blumenthal et al. 1986 (ApJ 301, 27): r_i M_i(r_i) = r_f [M_dm,i(<r_i) + M_gas,f(<r_f)], DM shell mass conserved.  For every r_i the predicted final radius r_f gives the predicted enclosed DM mass M_dm,i(<r_i) at r_f;
#     R = M_dm,f(<r_f) / M_dm,i(<r_i).  R = 1: pure adiabatic contraction; R > 1: the DM is MORE concentrated than adiabatic contraction predicts (energy loss to the gas / dissipation); R < 1: less (non-circular orbits, which
#     Blumenthal over-estimates, Gnedin et al. 2004 ApJ 616, 16; or heating).  The CONTROL is R at r_f = 1-3 pc, where the gas is a few % of the DM mass and the pure halo growth sets the baseline.
# (A Lagrangian version -- the same particles by global index, <ln r_f M_f(r_f)/(r_i M_i(r_i))> per bin -- was tried and DROPPED: the DM has sigma_1D = 2 km/s > v_c inside 0.1 pc and orbital times of 0.1-4 Myr at 0.3-2 pc, i.e.
#  comparable to the snapshot spacing, so binned-by-r_i ensembles regress to the mean (median r_f/r_i = 1.6 at 0.03-0.05 pc, 2 at 2-3 pc even with no gas).  Positions alone cannot give per-particle invariants; see chemfix_v12_actions.py.)
# Total enclosed mass = DM particles + gas cells (cell-constant) about the same centre.  CPU only.
import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from chemfix_v12_common import *
out = sys.argv[1]; ref = Snap(sys.argv[2], rmax=12.0); cref = shrink_centre(ref.pos, ref.m, 4.0, 0.3); recentre(ref, cref)
rg = 10 ** np.arange(np.log10(0.01), np.log10(10.0), 1 / 50)
Mdi = ref.dm_enc(rg); Mgi = ref.gas_enc(rg); Mti = Mdi + Mgi; pos_i = dict(zip(ref.idx, range(len(ref.idx)))); lines = ["pair,mode,rlo,rhi,rf,N_dm_enc,R,se,rf_over_ri"]
rbins = np.array([0.03, 0.05, 0.08, 0.13, 0.2, 0.32, 0.5, 0.8, 1.3, 2.0, 3.2])
print(f"reference {sys.argv[2]}: z={ref.z:.4f} t={t_myr(ref.z):.3f} Myr, centre offset {np.sqrt((cref**2).sum()):.3f} pc")
for path in sys.argv[3:]:
    S = Snap(path, rmax=12.0); c = shrink_centre(S.pos, S.m, 4.0, 0.3); recentre(S, c); lab = f"{S.nHmax:.2g}"
    Mdf = S.dm_enc(rg); Mgf = S.gas_enc(rg); dt = t_myr(S.z) - t_myr(ref.z)
    print(f"{path}: z={S.z:.4f} dt={dt*1e3:.0f} kyr n_Hmax={S.nHmax:.3g} centre offset {np.sqrt((c**2).sum()):.3f} pc ; M_gas/M_dm(<0.1 pc) ref {np.interp(0.1, rg, Mgi)/np.interp(0.1, rg, Mdi):.3f} -> {np.interp(0.1, rg, Mgf)/np.interp(0.1, rg, Mdf):.3f}", flush=True)
    # (E)
    for lo, hi in zip(rbins[:-1], rbins[1:]):
        ri = np.sqrt(lo * hi); Mdm_i = np.interp(ri, rg, Mdi); Ii = ri * np.interp(ri, rg, Mti)
        g = lambda rf: rf * (Mdm_i + np.interp(rf, rg, Mgf)) - Ii
        a, b = 0.2 * ri, 2.0 * ri
        for _ in range(60):
            mid = 0.5 * (a + b); (a, b) = (a, mid) if g(a) * g(mid) <= 0 else (mid, b)
        rf = 0.5 * (a + b); R = np.interp(rf, rg, Mdf) / Mdm_i
        Npart = Mdm_i / 0.0242; se = R / np.sqrt(max(Npart, 1))
        lines.append(f"{lab},E,{lo},{hi},{rf:.5g},{int(Npart)},{R:.5f},{se:.5f},{rf/ri:.4f}")
open(out, "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
