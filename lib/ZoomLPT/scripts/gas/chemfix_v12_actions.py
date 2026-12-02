#!/usr/bin/env python3
# chemfix_v12_actions.py OUT.csv CK_A.h5 SNAPGAS_A1.h5 SNAPGAS_A2.h5 CK_B.h5 SNAPGAS_B1.h5 SNAPGAS_B2.h5 -- direct test for artificial dissipation of tier-0 DM: follow the SAME particles (global index) between two
# checkpoints of one lineage (L28g ckpt_0745 z=21.8892 -> L28h ckpt z=21.8727) and compare their actions J_r, L in the spherical total (DM + gas) potential at each epoch.
# Under adiabatic contraction (slowly deepening potential) J_r and L are conserved per particle (statistically for the non-spherical, time-dependent real potential); drag against the radiating gas
# lowers them (dlnJ/dt ~ -1/t_DF).  The gas enclosed mass at each ckpt epoch is interpolated in time between the two gas snapshots SNAPGAS_*1 (earlier) and *2 (later) that bracket it.
# Frame: per epoch DM shrinking-sphere centre and mean velocity of r < 0.3 pc.  Bins: guiding radius r_g (L_c(r_g) = J_r + L at epoch A) and (second column set) of the geometric mean of the two epochs' J_tot, which removes
# the regression-to-the-mean selection bias.  Control = bins at 1-3 pc where the gas mass is <1% of the DM mass.
# Also written: the potential variants "DMonly" (gas mass dropped from the potential at both epochs).  CPU only (numpy, <=16 threads).
import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from chemfix_v12_common import *
out = sys.argv[1]; ckA, gA1, gA2, ckB, gB1, gB2 = sys.argv[2:8]
rg = 10 ** np.arange(np.log10(0.01), np.log10(10.0), 1 / 300)       # 300 pts / decade
def load_epoch(ck, g1, g2, tag):
    f = h5py.File(ck, "r"); A = dict(f.attrs); pos = np.array([f[k][:] for k in "xyz"]).T; vel = np.array([f["v" + k][:] for k in "xyz"]).T; m = f["m"][:] / 64.0; idx = f["idx"][:]
    c = np.zeros(3)
    for rad in [2.0, 1.0, 0.6, 0.4, 0.3, 0.25, 0.2, 0.15]:
        s = np.sqrt(((pos - c)**2).sum(1)) < rad; c = (pos[s] * m[s, None]).sum(0) / m[s].sum()
    pos = pos - c; r = np.sqrt((pos**2).sum(1)); core = r < 0.3; vel = vel - (vel[core] * m[core, None]).sum(0) / m[core].sum()
    o = np.argsort(r); cs_ = np.concatenate([[0], np.cumsum(m[o])]); Md = cs_[np.searchsorted(r[o], rg, side="right")]
    S1 = Snap(g1); S2 = Snap(g2); t = t_myr(A["z"]); t1 = t_myr(S1.z); t2 = t_myr(S2.z); w = (t - t1) / (t2 - t1)
    Mg = (1 - w) * S1.gas_enc(rg) + w * S2.gas_enc(rg)
    print(f"{tag}: ckpt z={A['z']:.4f} t={t:.4f} Myr ; gas snapshots z={S1.z:.4f}/{S2.z:.4f}, weight {w:.2f} ; DM centre offset from gas peak {np.sqrt((c**2).sum()):.4f} pc ; M_dm/M_gas(<0.1 pc) = {np.interp(0.1, rg, Md):.1f}/{np.interp(0.1, rg, Mg):.1f}", flush=True)
    return dict(idx=idx, pos=pos, vel=vel, r=r, m=m, Md=Md, Mg=Mg, t=t, z=A["z"])
def actions(E, rr, v, pos, Mt):
    """J_r, L, E in the spherical potential from the enclosed mass Mt(rg)"""
    Phi = spherical_phi(rg, Mt); phi_i = np.interp(np.log(rr), np.log(rg), Phi); L = np.sqrt(((np.cross(pos, v))**2).sum(1)); En = 0.5 * (v**2).sum(1) + phi_i
    Jr = np.full(len(rr), np.nan); lr = np.log(rg)
    for s in range(0, len(rr), 20000):
        sl = slice(s, s + 20000); f = 2 * (En[sl, None] - Phi[None, :]) - L[sl, None]**2 / rg[None, :]**2; P = f > 0; ii = np.searchsorted(rg, rr[sl]).clip(1, len(rg) - 2)
        K = np.arange(len(rg))[None, :]; lastneg = np.maximum.accumulate(np.where(~P, K, -1), axis=1); nextneg = np.minimum.accumulate(np.where(~P, K, len(rg))[:, ::-1], axis=1)[:, ::-1]
        lo = lastneg[np.arange(len(ii)), ii]; hi = nextneg[np.arange(len(ii)), ii]
        ok = (lo >= 0) & (hi < len(rg))                                       # turning points inside the grid (r_apo < 10 pc)
        integ = np.sqrt(np.maximum(f, 0)) * rg[None, :]                       # per d ln r
        inside = (K > lo[:, None]) & (K < hi[:, None]); Jr[sl] = np.where(ok, (integ * inside).sum(1) * (lr[1] - lr[0]) / np.pi, np.nan)
    return Jr, L, En
EA = load_epoch(ckA, gA1, gA2, "epoch A"); EB = load_epoch(ckB, gB1, gB2, "epoch B"); dt = EB["t"] - EA["t"]; print(f"elapsed {dt*1e3:.1f} kyr")
common, ia, ib = np.intersect1d(EA["idx"], EB["idx"], return_indices=True); print("common particles", len(common))
res = {}
for var in ("total", "DMonly"):
    out_v = []
    for E in (EA, EB):
        Mt = E["Md"] + (E["Mg"] if var == "total" else 0.0)
        sel = E["r"] < 6.0
        Jr, L, En = actions(None, E["r"][sel], E["vel"][sel], E["pos"][sel], Mt)
        full = [np.full(len(E["r"]), np.nan) for _ in range(3)]
        for a_, b_ in zip(full, (Jr, L, En)): a_[sel] = b_
        # guiding radius r_g: L_c(r_g) = J_r + L
        Lc = np.sqrt(G * Mt * rg); Jt = full[0] + full[1]; rgd = np.exp(np.interp(Jt, Lc, np.log(rg)))
        out_v.append(dict(Jr=full[0], L=full[1], E=full[2], Jt=Jt, rgd=rgd, Mt=Mt))
    res[var] = out_v
bins = np.array([0.03, 0.05, 0.08, 0.13, 0.2, 0.32, 0.5, 0.8, 1.3, 2.0, 3.2])
lines = ["variant,bins_by,rlo,rhi,N,Mg_over_Mdm_at_r,dlnJt_mean,dlnJt_se,dlnJt_med,dlnL_mean,dlnL_se,Jr_mean_kms_pc,dE_mean_kms2"]
for var in ("total", "DMonly"):
    A_, B_ = res[var]
    JtA, JtB = A_["Jt"][ia], B_["Jt"][ib]; LA, LB = A_["L"][ia], B_["L"][ib]; JrA, JrB = A_["Jr"][ia], B_["Jr"][ib]; EAv, EBv = A_["E"][ia], B_["E"][ib]
    good = np.isfinite(JtA) & np.isfinite(JtB) & (JtA > 0) & (JtB > 0) & (LA > 0) & (LB > 0)
    for by in ("A", "geo"):
        if by == "A": key = A_["rgd"][ia]
        else:
            Lc = np.sqrt(G * (A_["Mt"]) * rg); Jg = np.sqrt(JtA * JtB); key = np.exp(np.interp(Jg, Lc, np.log(rg)))
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = good & (key >= lo) & (key < hi); n = int(s.sum())
            if n < 30: continue
            d = np.log(JtB[s] / JtA[s]); dl = np.log(LB[s] / LA[s]); gasr = np.interp(np.sqrt(lo * hi), rg, EA["Mg"]) / np.interp(np.sqrt(lo * hi), rg, EA["Md"])
            lines.append(f"{var},{by},{lo},{hi},{n},{gasr:.4f},{d.mean():.5f},{d.std()/np.sqrt(n):.5f},{np.median(d):.5f},{dl.mean():.5f},{dl.std()/np.sqrt(n):.5f},{JrA[s].mean():.4g},{(EBv[s]-EAv[s]).mean():.4g}")
open(out, "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
