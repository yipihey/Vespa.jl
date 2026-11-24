#!/usr/bin/env python3
"""n1_halos.py <snapprefix> : FoF (tier-0 DM, b=0.2 dx0) + spherical-overdensity M200m around the FoF density peaks; tier census,
Lagrangian region from ics.h5 qrel for the members.  Output: printed table + <prefix>_halo.npz"""
import sys, numpy as np, h5py
from scipy.spatial import cKDTree
pre = sys.argv[1]
W = '/zpool/nvme/data/tabel_scratch/deepzoom/gas/prep25z10n6/'
m = open(pre+'_meta.txt').read().split('\n')
z, a, L, Om, h, RL = map(float, m[0].split()); cont = np.array(m[1].split()[:3], float); core = np.array(m[2].split(), float)
P = np.stack([np.fromfile(pre+'_p'+c+'.f32', 'f4') for c in 'xyz'], 1).astype(np.float64) * L   # Mpc/h comoving
V = np.fromfile(pre+'_V.f32', 'f4').astype(np.float64)
tier = h5py.File(W+'ics_tiers.h5')['tier'][:]
rho_m = Om * 2.775366e11
mass = V * rho_m   # V in (Mpc/h)^3? check against tier-0 mass
print('z=%.3f tier counts' % z, np.bincount(tier), ' particle mass tier0 %.2f tier5 %.3e Msun/h' % (mass[tier == 0].mean(), mass[tier == 5].mean()))
mass = mass / (1 - 0.0) / 0.8415179316691523   # V*rho_m is the DM mass: total (DM+gas) matter mass = / f_c
tier_d = np.array([0.00048828125 * 2**k for k in range(6)])
c_mid = 0.5 * (core * L + cont * L); RSEL = 0.3
sel = np.where(np.linalg.norm(P - c_mid, axis=1) < RSEL)[0]; ts = tier[sel]
print('FoF candidates', len(sel), np.bincount(ts))
# variable-b FoF: link i,j if |dx| < 0.2 max(d_tier_i, d_tier_j) (tier spacing = Lagrangian mean separation)
import scipy.sparse as sp, scipy.sparse.csgraph as cg
trs = [cKDTree(P[sel[ts == k]]) for k in range(6)]; ids_k = [np.where(ts == k)[0] for k in range(6)]
rows = []; cols = []
for k in range(6):
    p = trs[k].query_pairs(0.2 * tier_d[k], output_type='ndarray'); rows.append(ids_k[k][p[:, 0]]); cols.append(ids_k[k][p[:, 1]])
    for j in range(k):
        if len(ids_k[k]) == 0 or len(ids_k[j]) == 0: continue
        sdm = trs[k].sparse_distance_matrix(trs[j], 0.2 * tier_d[k], output_type='coo_matrix')
        rows.append(ids_k[k][sdm.row]); cols.append(ids_k[j][sdm.col])
rows = np.concatenate(rows); cols = np.concatenate(cols)
g = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(sel), len(sel)))
nc, lab = cg.connected_components(g, directed=False)
# FoF size ranked by mass
mlab = np.bincount(lab, weights=mass[sel]); big = np.argsort(mlab)[::-1][:4]
t0 = sel
alltree = cKDTree(P)
out = []
for lb in big:
    mem = sel[lab == lb]
    if len(mem) < 100: continue
    # centre = shrinking-sphere on FoF members (densest 10 % about median)
    c = np.median(P[mem], 0)
    for _ in range(20):
        d = np.linalg.norm(P[mem] - c, axis=1); ssel = d <= np.percentile(d, 50)
        c = P[mem][ssel].mean(0)
    # SO M200m on all particles
    idx = np.array(alltree.query_ball_point(c, 0.08))
    r = np.linalg.norm(P[idx] - c, axis=1); o = np.argsort(r); r = r[o]; idx = idx[o]
    cm = np.cumsum(mass[idx]); dens = cm / (4*np.pi/3 * np.maximum(r, 1e-7)**3) / rho_m
    ok = np.where(dens[20:] >= 200)[0]
    if len(ok) == 0: continue
    i = ok[-1] + 20; R200 = r[i]; M200 = cm[i]; ids = idx[:i+1]
    tc = np.bincount(tier[ids], minlength=6); tm = np.array([mass[ids][tier[ids] == k].sum() for k in range(6)])
    # Lagrangian region of all particles in R200 and of FoF members
    qrel = h5py.File(W+'ics.h5')['qrel']
    ids_s = np.sort(ids); q = qrel[ids_s.tolist()] if len(ids_s) < 5e5 else qrel[:][ids_s]
    qc = np.average(q, 0, weights=mass[ids_s]); qr = np.linalg.norm(q - qc, axis=1)
    pc = np.percentile(qr, [50, 90, 99, 100]); print('   Lagr |q-qc| percentiles 50/90/99/100 = %s ; R_L(M200m)=%.4f ; core tier-0 members q_c=%s' % (np.round(pc, 4), (3*M200/(4*np.pi*rho_m))**(1/3), np.round(q[tier[ids_s]==0].mean(0) if (tier[ids_s]==0).any() else qc, 4)))
    # tier-0-only extent
    print('FoF %d: N_fof=%d (M_fof=%.2e) centre(box)=%s  d_core=%.1f ckpc/h d_cont=%.1f ckpc/h' % (lb, len(mem), mlab[lb], c/L, 1e3*np.linalg.norm(c-core*L), 1e3*np.linalg.norm(c-cont*L)))
    print('   M200m=%.3e Msun/h R200m=%.2f ckpc/h N(by tier)=%s massfrac by tier=%s' % (M200, R200*1e3, tc.tolist(), np.round(tm/M200, 4).tolist()))
    print('   Lagr: qrel centre (mean) %s  rms-radius %.4f max|q-qc| %.4f  max |q| (about q_ref) %.4f (Mpc/h; R_L=%.5f)' % (np.round(qc, 5), np.sqrt((qr**2).mean()), qr.max(), np.abs(q).max(), RL))
    out.append(dict(c=c, M200=M200, R200=R200, qc=qc, qmax=qr.max(), tc=tc, ids=ids_s))
np.savez(pre+'_halo.npz', **{'c%d' % i: o['c'] for i, o in enumerate(out)}, **{'qc%d' % i: o['qc'] for i, o in enumerate(out)}, ids0=out[0]['ids'] if out else [])
