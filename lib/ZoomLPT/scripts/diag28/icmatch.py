# diag28: coincident-lattice-point comparison of tier-0 ICs between levels.  python3 -I icmatch.py   (CPU only)
# psi_L(q) at the Lagrangian points shared by levels (coarser lattice subset of the finer): rms(psi_{L+1}-psi_L) and of p, in the core r < 0.4 R_L.
import sys, h5py, numpy as np
from scipy.spatial import cKDTree
RL = 0.012623640761905568; B = '/zpool/nvme/data/tabel_scratch/deepzoom/'
F = {26: 'kc/k049', 27: 'p17/prep_fast', 28: 'p18/prep2'}
def load(p, rmax=0.4 * RL):
    f = h5py.File(B + p + '/ics.h5', 'r'); n = f['V'].shape[0]; xc = f.attrs['x_c0_rel']; lmax = f.attrs['levelmax']; lev = f['level']; Q = []; P = []; X = []
    for s in range(0, n, 50_000_000):
        e = min(n, s + 50_000_000)
        if lev[e - 1] != lmax: continue
        q = f['qrel'][s:e]; i = np.nonzero((q ** 2).sum(1) < rmax ** 2)[0]
        if len(i) == 0: continue
        Q.append(q[i].astype(np.float64)); X.append(f['xrel'][s:e][i].astype(np.float64) + xc - Q[-1]); P.append(f['prel'][s:e][i].astype(np.float64))
    return np.concatenate(Q), np.concatenate(X), np.concatenate(P)
D = {l: load(p) for l, p in F.items()}
for l in D: print(l, len(D[l][0]), flush=True)
def cmp(a, b):
    # children of coarse point (level a) among level b points (cell-centred nesting): ratio of spacings 2^(b-a), children = those within the parent cell; use radius sqrt(3)/2 * d_a * ... via kd-tree ball query
    qa, xa, pa = D[a]; qb, xb, pb = D[b]; da = 6.103515625e-5 * 2.0 ** (28 - a); db = da / 2.0 ** (b - a)
    tree = cKDTree(qb); sel = np.nonzero((qa ** 2).sum(1) < (0.3 * RL) ** 2)[0][:6000]
    # children: level-b points inside the cube of side da around the parent (max-norm)
    out = []; outp = []
    for i in sel:
        idx = tree.query_ball_point(qa[i], r=da * 0.5 * np.sqrt(3) * 1.001)
        idx = [k for k in idx if np.all(np.abs(qb[k] - qa[i]) <= 0.5 * da * 1.001)]
        if len(idx) != (2 ** (b - a)) ** 3: continue
        out.append(xa[i] - xb[idx].mean(0)); outp.append(pa[i] - pb[idx].mean(0))
    out = np.array(out); outp = np.array(outp); o = out - out.mean(0)
    print(f'L{a} parent vs mean of L{b} children: n {len(out)}, bulk {np.round(out.mean(0),7)}, rms(dpsi-bulk) {np.sqrt((o**2).sum(1).mean()):.4e}, rms(dp) {np.sqrt((outp**2).sum(1).mean()):.4e}, in units of d_a {da:.3e}', flush=True)
cmp(26, 27); cmp(27, 28)
