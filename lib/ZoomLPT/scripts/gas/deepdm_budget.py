#!/usr/bin/env python3
# deepdm_budget.py Q_NPY [Q_NPY ...] -- particle budget of new nested tiers confined to a Lagrangian mask (deepdm_lagrangian.py *_lagK.q.npy, kpc/h).
# Finest tier region R_0 = q-grid mask (lattice dx0 = 1/1024 Mpc/h = 0.9766 kpc/h) dilated by S cells (S = 1, 2: safety); tier j (spacing d0*2^j) region R_j = R_{j-1} + b*d_j (b = 1, 2 coarse cells of tier j).
# Count of tier j = V(R_j \ R_{j-1}) / d_j^3 for the new tiers; the outermost new tier replaces the L24 tier-0 particles inside its region (V(R_top)/dx0^3 removed).  V(D) = volume within distance D of the mask:
# EDT on a 4x up-sampled grid, cubic fit in D (0.5..6 kpc/h), evaluated at the tier buffers.  CPU only.
import sys, numpy as np
from scipy.ndimage import distance_transform_edt, binary_dilation
dx0 = 1000.0 / 1024; UP = 4; mDM24 = 99.17; fc = 0.8415
def vol_curve(Q, S):
    idx = np.rint((Q - Q.min(0)) / dx0).astype(int); pad = 12; m = np.zeros(idx.max(0) + 1 + 2 * pad, bool); m[tuple((idx + pad).T)] = True
    if S: m = binary_dilation(m, structure=np.ones((3, 3, 3), bool), iterations=S)
    mu = m.repeat(UP, 0).repeat(UP, 1).repeat(UP, 2); d = distance_transform_edt(~mu) * dx0 / UP; vox = (dx0 / UP)**3
    Ds = np.array([0.5, 1, 1.5, 2, 3, 4, 6]); Vs = np.array([(d <= D).sum() * vox for D in Ds]); V0 = m.sum() * dx0**3
    c = np.polyfit(Ds, Vs - V0, 3); c[-1] = 0; return V0, (lambda D: V0 + np.polyval(c, D)), Vs, Ds
print("| set | safety S | b | finest L | V0 [kpc^3/h^3] | " + " | ".join(f"N(L{l})" for l in range(29, 24, -1)) + " | removed L24 | net new N | m_DM [Msun] |")
for fn in sys.argv[1:]:
    Q = np.load(fn).astype(float)
    for S in (1, 2):
        V0, V, Vs, Ds = vol_curve(Q, S)
        for b in (1, 2):
            for Lf in (29, 28):
                n = Lf - 24; row = []; Rprev = V0; D = 0.0; tot = 0.0; N = {}
                N[Lf] = V0 / (dx0 / 2**n)**3
                for j in range(1, n + 1):
                    L = Lf - j; dj = dx0 / 2**(L - 24); D += b * dj; Rj = V(D); N[L] = (Rj - Rprev) / dj**3; Rprev = Rj
                rem = Rprev / dx0**3; net = sum(N.values()) - rem
                print(f"| {fn.split('_')[-1].replace('.q.npy','')} | {S} | {b} | {Lf} | {V0:.4g} | " + " | ".join(f"{N.get(l, 0):.3g}" for l in range(29, 24, -1)) + f" | {rem:.3g} | {net:.3g} | {mDM24/8**n:.3g} |")
