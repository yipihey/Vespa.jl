#!/usr/bin/env python3
"""n1_halos_h5.py <snap.h5> [cx cy cz Mpc/h in xrel frame (optional seed)] : DM-only run snapshot -> variable-b FoF + SO M200m of the biggest halo near the centre,
tier census (contamination), Lagrangian region (qrel) of the SO members, vs the planned fine region (R_f about q_target)."""
import sys, numpy as np, h5py
from scipy.spatial import cKDTree
import scipy.sparse as sp, scipy.sparse.csgraph as cg
f = h5py.File(sys.argv[1]); z = f.attrs['z']; RL = f.attrs['R_L']
P = f['xrel'][:].astype(np.float64); V = f['V'][:]; tier = f['tier'][:]; q = f['qrel'][:].astype(np.float64)
rho_m = 0.3084961 * 2.775366e11; mass = V * rho_m
tier_d = 0.0009765625 * 2.0 ** np.arange(6)
print('z=%.3f N=%d tier counts %s ; m_p(tier0) = %.2f Msun/h (expect 79.7)' % (z, len(P), np.bincount(tier).tolist(), mass[tier == 0][0]))
c_seed = np.array(sys.argv[2:5], float) if len(sys.argv) >= 5 else np.zeros(3)
sel = np.where(np.linalg.norm(P - c_seed, axis=1) < 0.3)[0]; ts = tier[sel]
trs = [cKDTree(P[sel[ts == k]]) for k in range(6)]; ids_k = [np.where(ts == k)[0] for k in range(6)]
rows = []; cols = []
for k in range(6):
    p = trs[k].query_pairs(0.2 * tier_d[k], output_type='ndarray'); rows.append(ids_k[k][p[:, 0]]); cols.append(ids_k[k][p[:, 1]])
    for j in range(k):
        if len(ids_k[k]) == 0 or len(ids_k[j]) == 0: continue
        sdm = trs[k].sparse_distance_matrix(trs[j], 0.2 * tier_d[k], output_type='coo_matrix'); rows.append(ids_k[k][sdm.row]); cols.append(ids_k[j][sdm.col])
rows = np.concatenate(rows); cols = np.concatenate(cols)
nc, lab = cg.connected_components(sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(sel), len(sel))), directed=False)
mlab = np.bincount(lab, weights=mass[sel]); big = np.argsort(mlab)[::-1][:3]
tree = cKDTree(P)
for lb in big:
    mem = sel[lab == lb]; c = np.median(P[mem], 0)
    for _ in range(20):
        d = np.linalg.norm(P[mem] - c, axis=1); c = P[mem][d <= np.percentile(d, 50)].mean(0)
    idx = np.array(tree.query_ball_point(c, 0.08)); r = np.linalg.norm(P[idx] - c, axis=1); o = np.argsort(r); r = r[o]; idx = idx[o]
    cm = np.cumsum(mass[idx]); dens = cm / (4 * np.pi / 3 * np.maximum(r, 1e-7) ** 3) / rho_m
    ok = np.where(dens[20:] >= 200)[0]
    if len(ok) == 0: continue
    i = ok[-1] + 20; ids = idx[:i + 1]; tc = np.bincount(tier[ids], minlength=6); tm = np.array([mass[ids][tier[ids] == k].sum() for k in range(6)])
    qq = q[ids]; qc = np.average(qq, 0, weights=mass[ids]); qr = np.linalg.norm(qq - qc, axis=1)
    print('FoF M=%.2e centre(xrel)=%s  M200m=%.3e Msun/h R200m=%.2f ckpc/h  N by tier %s  mass frac by tier %s' % (mlab[lb], np.round(c, 4), cm[i], r[i] * 1e3, tc.tolist(), np.round(tm / cm[i], 4).tolist()))
    print('   Lagr centre %s ; |q-qc| pct 50/90/99/100 %s Mpc/h ; planned fine region R_f = 0.15 about q_ref = 0 (the new target): members outside it: %.2e (max |q-q_t| %.4f)' % (np.round(qc, 4), np.round(np.percentile(qr, [50, 90, 99, 100]), 4), (np.linalg.norm(qq - np.zeros(3), axis=1) > 0.15).mean(), np.linalg.norm(qq - np.zeros(3), axis=1).max()))
    # contamination: coarse particles (tier>=1) within 2 R200 are legitimately tier-1 only if the Lagrangian region reaches there
    print('   particles within R200: tier>=2 mass fraction %.4f ; within 2 R200 tier>=1 count %d' % (tm[2:].sum() / cm[i], int((tier[np.array(tree.query_ball_point(c, 2 * r[i]))] >= 1).sum())))
