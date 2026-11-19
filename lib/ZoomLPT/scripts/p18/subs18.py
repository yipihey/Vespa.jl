#!/usr/bin/env python3
# P18 copy of p17/subs17.py with SUBS_ONLY_C (subsample census only).
# P17b: substructure census of analyze16.py (kNN-density watershed + iterative unbinding against the group's own potential), re-run with a
# CONTROLLED smoothing: the P16 census uses k = 32 density neighbours / 16 watershed neighbours at every resolution, i.e. a smoothing MASS
# that is 8x smaller per particle level.  Here: (a) k = 32/16 (= analyze16), (b) k scaled to a fixed smoothing mass (k = 32 * m_ref/m_p),
# (c) a random 1/f subsample (masses x f) with k = 32/16 (= the sampling of the coarser level).  Same functions as analyze16.py (exec'd from it).
#   ~/.local/share/anaconda3/bin/python3 subs17.py <prep dir> <snapshot.h5> <analysis json> <snapshot key> <finest cell kpc/h> <m_ref/m_p> <out json>
import sys, os, json, numpy as np, h5py, tomllib
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
wd, snap, aj, key, hfin, fac, oj = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]) * 1e-3, int(sys.argv[6]), sys.argv[7]
src = open(os.path.join(os.path.dirname(__file__), "..", "p16", "analyze16.py")).read()
head = src[src.index("Om = 0.3099"):src.index("ics = h5py.File")]                       # constants, Hz, Omz
body = src[src.index("def potential"):src.index("def profile")] + src[src.index("def substructure"):src.index("res = {")]
body = body.replace("def substructure(x, v, w, c, R200, a, z, eps, nmin=20):", "def substructure(x, v, w, c, R200, a, z, eps, nmin=20, k=32):")
body = body.replace("t.query(X, k=32, workers=16)", "t.query(X, k=k, workers=16)").replace("* 32 / (4 / 3", "* k / (4 / 3").replace("nb = ik[:, :16]", "nb = ik[:, :k // 2]")
cfg = tomllib.load(open(os.path.join(wd, "run.toml"), "rb")); d0 = cfg["dx_fine"]
G = 4.30091e-9; rng = np.random.default_rng(16)
exec(head); exec(body)
A = json.load(open(aj))["snapshots"][key]; c = np.array(A["centre"]); R200 = A["R200m"]
with h5py.File(snap, "r") as h:
    z = float(h.attrs["z"]); a = float(h.attrs["a"]); x = np.array(h["xrel"]); pr = np.array(h["prel"]); V = np.array(h["V"])
if x.shape[0] == 3 and x.shape[1] != 3: x = x.T; pr = pr.T
x = x.astype(np.float64); pr = pr.astype(np.float64)
m = np.linalg.norm(x - c, axis=1) < 1.05 * R200; x, pr, w = x[m], pr[m], V[m] * RHOM
eps = 0.5 * hfin * a / hh; out = {"z": z, "key": key, "N_inR": int((np.linalg.norm(x - c, axis=1) < R200).sum()), "runs": {}}
def census(tag, x, pr, w, k):
    subs, nb, nmain = substructure(x, pr / a * 100.0, w, c, R200, a, z, eps, k=k)
    M = np.array([s["M_Msun"] for s in subs]); mp = np.median(w) / hh
    r = dict(k=k, m_p=float(mp), n_basins=nb, n_ge32p=int(sum(s["N"] >= 32 for s in subs)), n_ge=[int((M >= q).sum()) for q in (60, 200, 500, 1500)],
             largest=float(M.max()) if len(M) else 0.0, masses=sorted(M.tolist(), reverse=True)[:30])
    out["runs"][tag] = r; print("%-28s k=%4d m_p %.3f Msun basins %7d bound>=32p %3d >=60/200/500/1500 Msun %s largest %.0f" % (tag, k, mp, nb, r["n_ge32p"], r["n_ge"], r["largest"]), flush=True)
# P18: SUBS_ONLY_C=1 runs only the subsample census (c): at level 28 (3.5e7 members) the full-sampling k=32 / k=32*fac censuses take hours
ONLYC = os.environ.get("SUBS_ONLY_C", "0") == "1"
ONLYC or census("a: k=32 (analyze16)", x, pr, w, 32)
if fac > 1:
    ONLYC or census("b: k=32*%d (fixed smoothing mass)" % fac, x, pr, w, 32 * fac)
    i = rng.random(len(x)) < 1.0 / fac
    census("c: 1/%d subsample, k=32" % fac, x[i], pr[i], w[i] * fac, 32)
json.dump(out, open(oj, "w"), indent=1)
