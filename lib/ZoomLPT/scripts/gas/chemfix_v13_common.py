# chemfix_v13_common.py -- helpers shared by the chemfix_v13_* scripts (section 19): cosmic time, the L28d->g->h->i step lineage, Jeans length.
import numpy as np, os
D = "/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix"
G = 4.30091e-3; Gc = 6.674e-8; mH = 1.6735e-24; kB = 1.380649e-16; Msun = 1.989e33; pc = 3.0857e18; XH = 0.76
H0, Om, Or = 67.66, 0.3084961, 9.0e-5
def t_of_a(a):
    """cosmic age [yr] at scale factor a (flat LCDM + radiation)."""
    aa = np.exp(np.linspace(np.log(1e-8), np.log(np.atleast_1d(a).max() * 1.0000001), 20000)); E = np.sqrt(Om * aa**-3 + Or * aa**-4 + (1 - Om - Or))
    f = 1 / (aa * E); t = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(aa))]) * 977.8e9 / H0   # 1/H0 = 977.8/h Gyr
    return np.interp(a, aa, t)
def lineage():
    """steps of L28d -> L28g -> L28h -> L28i, each run truncated where the next one restarts. Returns dict of arrays incl. t_yr, nHmax."""
    cols = None; rows = []; prev_a0 = None; chain = []
    for r in ("L28d", "L28g", "L28h", "L28i"):
        a = np.genfromtxt(f"{D}/{r}/{r}/steps.csv", delimiter=",", names=True); chain.append((r, a))
    out = []
    for k, (r, a) in enumerate(chain):
        if k + 1 < len(chain): a = a[a["a"] < chain[k + 1][1]["a"][0]]
        out.append(a)
    s = {n: np.concatenate([a[n] for a in out]) for n in out[0].dtype.names}; s["run"] = np.concatenate([[k] * len(a) for k, a in enumerate(out)])
    s["nHm"] = 1.8967e-7 * (1 + s["z"])**3; s["nHmax"] = s["rhomax_over_mean"] * s["nHm"]; s["t_yr"] = t_of_a(s["a"]); return s
def jeans_pc(nH, T, x2=0.0):
    """gas Jeans length sqrt(pi k T / (G mu mH rho)) [pc], rho = nH mH / 0.76, mu = 1/(0.82 - x2/2)."""
    mu = 1 / (0.82 - x2 / 2); rho = nH * mH / XH
    return np.sqrt(np.pi * kB * T / (Gc * mu * mH * rho)) / pc
def core_state(d):
    """(nHmax, T of the n_H>0.5 nHmax gas, x_H2, lambda_J[pc]) of an extract npz."""
    nH = d["nH"]; s = nH > 0.5 * nH.max(); w = d["gm"][s]; T = (w * d["T"][s]).sum() / w.sum(); x2 = (w * d["x2"][s]).sum() / w.sum(); n = (w * nH[s]).sum() / w.sum()
    return nH.max(), T, x2, jeans_pc(n, T, x2)
