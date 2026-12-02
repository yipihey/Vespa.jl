#!/usr/bin/env python3
# chemfix_v12_summary.py TS.csv [TS2.csv ...] -- digest of chemfix_v12_timescales.py: t_DF, t_rel, t_ff at fixed radii per snapshot, and the cumulative fractional loss a particle sitting at fixed r would suffer between the first and last
# snapshot of a lineage, d ln v = -dt / t_DF (momentum) and dE/E = 2 d ln v (kinetic), integrated by the trapezoid rule in time.  Upper-bound style: the particle is assumed to stay at r in the local gas.
import sys, numpy as np
rows = []
for p in sys.argv[1:]:
    d = np.genfromtxt(p, delimiter=",", names=True, dtype=None, encoding=None)
    for s in dict.fromkeys(d["snap"]):
        m = d["snap"] == s; rows.append((s, d["t_Myr"][m][0], d["nHmax"][m][0], d["r"][m], d["t_DF_Myr"][m], d["t_DF_dm_Myr"][m], d["t_rel_Myr"][m], d["t_ff_Myr"][m], d["Mach"][m], d["rho_g_dm"][m], d["Mgas"][m], d["Mdm"][m]))
rows.sort(key=lambda x: x[1])
rsel = [0.0205, 0.0365, 0.0649, 0.1155, 0.2054, 0.4870]
print("snapshot, n_Hmax, t[Myr]:  t_DF [Myr] (gas density at the DM particle) at r =", rsel)
for s, t, nh, r, tdf, tdfs, trel, tff, mach, rg, mg, md in rows:
    ii = [int(np.argmin(abs(r - x))) for x in rsel]
    print(f"{s:28s} {nh:9.3g} {t:8.3f}  t_DF " + " ".join(f"{tdf[i]:9.3g}" for i in ii) + "   | t_rel " + " ".join(f"{trel[i]:8.3g}" for i in ii) + "   | t_ff " + " ".join(f"{tff[i]:6.3g}" for i in ii))
for lin in (("L28e", [x for x in rows if x[0].startswith("L28e") and x[2] > 5e3]), ("L28g/h", [x for x in rows if (x[0].startswith("L28g") or x[0].startswith("L28h")) and x[2] > 5e3])):
    nm, R = lin
    if len(R) < 2: continue
    t = np.array([x[1] for x in R]); print(f"{nm}: {len(R)} snapshots, n_Hmax {R[0][2]:.2g} -> {R[-1][2]:.2g}, elapsed {1e3*(t[-1]-t[0]):.0f} kyr")
    for rr in rsel:
        inv = np.array([1.0 / x[4][int(np.argmin(abs(x[3] - rr)))] if np.isfinite(x[4][int(np.argmin(abs(x[3] - rr)))]) else 0.0 for x in R])
        dlnv = np.trapz(inv, t); print(f"   r = {rr:6.4f} pc: integral dt/t_DF = {dlnv:.4f}  -> kinetic-energy loss <= {2*dlnv*100:.2f} %  (t_DF now = {1/inv[-1] if inv[-1]>0 else np.inf:.3g} Myr)")
