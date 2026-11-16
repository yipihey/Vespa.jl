# P14: relaxation indicators of the main halo at each full snapshot: virial ratio 2K/|W| (+ surface-pressure-free estimate, sample-based W), centre offset (shrinking-sphere centre vs centre of mass inside R200),
# axis ratios, from p14_analysis.json (centres, R200m) and the snapshots (xrel, prel, V, tier).  Units: positions comoving h^-1Mpc, masses Msun/h, p = a^2 dx/dt in units of H0 = 100h km/s/(Mpc/h).
#   ~/.local/share/anaconda3/bin/python3 virial14.py <rundir with snap_z*.h5> <analysis dir with p14_analysis.json>
import sys, os, json, glob, numpy as np, h5py
from scipy.spatial import cKDTree
rd, od = sys.argv[1:3]
A = json.load(open(os.path.join(od, "p14_analysis.json")))
Om = 0.3099; hh = 0.67742; RHOM = 2.77536627e11 * Om; G = 4.30091e-9     # Mpc (km/s)^2 / Msun
rng = np.random.default_rng(1)
res = {}
for key, a in sorted(A["snapshots"].items(), key=lambda kv: -kv[1]["z"]):
    if not a.get("R200m"): continue
    with h5py.File(os.path.join(rd, key), "r") as h:
        x = np.array(h["xrel"], dtype=np.float64); p = np.array(h["prel"], dtype=np.float64); V = np.array(h["V"]); atom = float(h.attrs["a"])
    if x.shape[0] == 3 and x.shape[1] != 3: x = x.T; p = p.T
    c = np.array(a["centre"]); R = a["R200m"]; d = np.linalg.norm(x - c, axis=1); m = d < R
    w = V[m] * RHOM / hh                                       # Msun (true)
    vel = p[m] / atom * 100.0                                  # peculiar velocity, km/s: v = p/a (p = a^2 dx/dt, x in h^-1Mpc, H0 = 100h km/s/Mpc)
    vcm = np.average(vel, axis=0, weights=w)
    K = 0.5 * np.sum(w * np.sum((vel - vcm) ** 2, axis=1))     # Msun (km/s)^2
    xm = x[m]; ns = min(len(xm), 40000); idx = rng.choice(len(xm), ns, replace=False)
    # potential energy from the subsample (pairs, softened at 0.05 mean spacing of the sample), scaled by (N/ns)^2; physical separation = a x / h
    xs = xm[idx] * atom / hh; ws = w[idx] * (len(xm) / ns)
    eps = 0.02 * (4 / 3 * np.pi * (R * atom / hh) ** 3 / ns) ** (1 / 3) * 0 + 0.01 * R * atom / hh
    W = 0.0
    for i0 in range(0, ns, 2000):
        dd = np.linalg.norm(xs[i0:i0 + 2000, None, :] - xs[None, :, :], axis=2)
        inv = 1.0 / np.sqrt(dd ** 2 + eps ** 2); np.fill_diagonal(inv[:, i0:i0 + 2000], 0.0) if False else None
        for k in range(inv.shape[0]): inv[k, i0 + k] = 0.0
        W += np.sum(ws[i0:i0 + 2000, None] * ws[None, :] * inv)
    W = -0.5 * G * W
    cm = np.average(xm, axis=0, weights=V[m]); off = np.linalg.norm(cm - c) / R
    res[key] = dict(z=a["z"], N200=int(m.sum()), M200_Msun=float(w.sum()), virial_2K_over_W=float(2 * K / abs(W)), K=float(K), W=float(W), centre_offset_over_R200=float(off), sigma_1d_kms=float(np.sqrt(2 * K / w.sum() / 3)))
    print("%s z=%.2f N200=%d  2K/|W| = %.3f  centre offset = %.3f R200  sigma1D = %.1f km/s" % (key, a["z"], m.sum(), res[key]["virial_2K_over_W"], off, res[key]["sigma_1d_kms"]))
json.dump(res, open(os.path.join(od, "p14_virial.json"), "w"), indent=1)
