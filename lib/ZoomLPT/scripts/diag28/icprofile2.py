# diag28: inner-core structure of the tier-0 ICs.  python3 -I icprofile.py ics.h5
# per shell in r = |q| (R_L = 0.0126): N, mean radial psi (-> delta_L(<r) ~ -3<psi_r>/r) and the scatter of psi about the shell's own mean vector (bulk removed): small-scale power.
import sys, h5py, numpy as np
f = h5py.File(sys.argv[1], 'r'); RL = 0.012623640761905568; n = f['V'].shape[0]; xc = f.attrs['x_c0_rel']; lmax = f.attrs['levelmax']; lev = f['level']; ch = 50_000_000
edges = np.arange(0, 0.61, 0.05) * RL; nb = len(edges) - 1
SP = np.zeros(nb); N = np.zeros(nb); SR = np.zeros(nb); SV = np.zeros((nb, 3)); S2 = np.zeros(nb); SQ = np.zeros(nb)
for s in range(0, n, ch):
    e = min(n, s + ch)
    if lev[e - 1] != lmax: continue
    q = f['qrel'][s:e]; r = np.sqrt((q ** 2).sum(1)); idx = np.nonzero(r < edges[-1])[0]
    if len(idx) == 0: continue
    q = q[idx]; r = r[idx]; psi = (f['xrel'][s:e][idx] + xc - q).astype(np.float64); b = np.digitize(r, edges) - 1
    pr = (psi * q).sum(1) / r; pp = (f["prel"][s:e][idx].astype(np.float64) * q).sum(1) / r
    for i in range(nb):
        k = b == i
        N[i] += k.sum(); SR[i] += pr[k].sum(); SP[i] += pp[k].sum(); SV[i] += psi[k].sum(0); S2[i] += (psi[k] ** 2).sum()
print(sys.argv[1].split('/')[-2], 'n_tier0 (r<0.6 R_L):', int(N.sum()))
for i in range(nb):
    rm = 0.5 * (edges[i] + edges[i + 1]); mv = SV[i] / N[i]; sc = np.sqrt(max(S2[i] / N[i] - (mv ** 2).sum(), 0))
    print('r/RL %.3f N %9d  -3<psi_r>/r %.5f  -3<p_r>/r %.6e  rms %.4e' % (rm / RL, N[i], -3 * SR[i] / N[i] / rm, -3 * SP[i] / N[i] / rm, sc))
