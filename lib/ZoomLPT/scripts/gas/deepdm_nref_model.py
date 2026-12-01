#!/usr/bin/env python3
# deepdm_nref_model.py SNAP.h5 LAG3_IDX.npy LEVELS.csv STEP KAPPA -- DM-driven block counts per level (NGP of the tier-0 particles in level-l cells; flagged if n >= KAPPA*NREF*2^(e (l-5)); NBUF=2 nesting
# dilation, parents) for (NREF, e) variants, total and inside E (3 R200 set dilated by 2 level-5 cells).  Validates against levels.csv (actual run NREF/e given by VALID="NREF:e").  CPU only.
import sys, os, h5py, numpy as np, pandas as pd
from scipy.ndimage import binary_dilation
N = 112; B = 8; LST = 5; NB = 2
f = h5py.File(sys.argv[1], "r"); sidx = np.load(sys.argv[2]); kap = float(sys.argv[5].split(',')[0]); V = f["V"][:]; t0 = np.where(V == V.min())[0]
X = np.c_[f["px"][:][t0], f["py"][:][t0], f["pz"][:][t0]].astype(np.float64); xs = np.c_[f["px"][:][sidx], f["py"][:][sidx], f["pz"][:][sidx]].astype(np.float64)
lev = pd.read_csv(sys.argv[3]); lv = lev[lev.step == lev.step.unique()[np.argmin(abs(lev.step.unique() - int(sys.argv[4])))]].set_index("l")
i5 = np.floor(xs * N * 2**LST).astype(np.int64); lo = i5.min(0) - 4; sh = i5.max(0) - lo + 5; m5 = np.zeros(sh, bool); m5[tuple((i5 - lo).T)] = True; m5 = binary_dilation(m5, structure=np.ones((3, 3, 3), bool), iterations=2)
def inE(idx, l):
    a = (idx >> (l - LST)) - lo; ok = np.all((a >= 0) & (a < sh), axis=1); r = np.zeros(len(idx), bool); r[ok] = m5[tuple(a[ok].T)]; return r
def ukeys(idx):
    mn = idx.min(0); a = idx - mn; mx = a.max(0) + 1; k = (a[:, 0] * mx[1] + a[:, 1]) * mx[2] + a[:, 2]; return k, mn, mx
cells = {}; LMAX = int(os.environ.get("LMAX", "10"))
for l in range(LST + 1, LMAX + 1):                        # cell counts n per level-l cell (NGP)
    idx = np.floor(X * N * 2**l).astype(np.int64); k, mn, mx = ukeys(idx); u, c = np.unique(k, return_counts=True)
    ci = np.zeros((len(u), 3), np.int64); ci[:, 2] = u % mx[2]; ci[:, 1] = (u // mx[2]) % mx[1]; ci[:, 0] = u // (mx[1] * mx[2]); ci += mn; cells[l] = (ci, c)
off = np.array([(a, b, c) for a in (-NB, 0, NB) for b in (-NB, 0, NB) for c in (-NB, 0, NB)])
OFS = 1 << 20
def pk(b): return ((b[:, 0] + OFS) << 42) | ((b[:, 1] + OFS) << 21) | (b[:, 2] + OFS)
def upk(k): return np.stack([(k >> 42) - OFS, ((k >> 21) & (OFS * 2 - 1)) - OFS, (k & (OFS * 2 - 1)) - OFS], 1)
def blocks(NREF, e):
    global kap
    out = {}; child = np.zeros(0, np.int64)
    for l in range(LMAX, LST, -1):
        ci, c = cells[l]; thr = kap * NREF * 2.0 ** (e * (l - LST)); fl = ci[c >= thr]
        ks = [pk((fl + o) // B) for o in off] if len(fl) else []
        ks.append(pk(upk(child) >> 1) if len(child) else np.zeros(0, np.int64)); bk = np.unique(np.concatenate(ks)) if ks else np.zeros(0, np.int64)
        child = bk; bb = upk(bk); ins = np.zeros(len(bk), bool)
        for dz in (0, B - 1):
            for dy in (0, B - 1):
                for dx in (0, B - 1): ins |= inE(bb * B + np.array([dx, dy, dz]), l)
        out[l] = (len(bk), int(ins.sum()))
    return out
val = os.environ.get("VALID", "24:-0.3").split(":"); act = {l: int(lv.loc[l, "nblk"]) for l in range(LST + 1, LMAX + 1)}
best = None
for kap in [float(k) for k in sys.argv[5].split(",")]:
    vn = blocks(float(val[0]), float(val[1])); err = np.mean([abs(np.log(max(vn[l][0], 1) / act[l])) for l in vn])
    print(f"kappa={kap}: " + " ".join(f"l{l}:{vn[l][0]}/{act[l]}" for l in sorted(vn)) + f" mean|ln(model/actual)|={err:.2f}", flush=True)
    if best is None or err < best[0]: best = (err, kap)
kap = best[1]; print(f"{sys.argv[1]}: kappa = {kap} (NGP count threshold n >= kappa*NREF*2^(e(l-5)); validation NREF={val[0]} e={val[1]})")
print("variant table: NREF e | blocks in E per level 6..%d | sum in E | sum total (model) | total incl. calibration x(actual/model at validation)" % LMAX)
for NREF in (24, 8, 3, 1):
    for e in (-0.3, -0.6):
        o = blocks(NREF, e); print(f"NREF={NREF} e={e}: " + " ".join(f"{o[l][1]}" for l in range(LST + 1, LMAX + 1)) + f" | inE {sum(v[1] for v in o.values())} | tot {sum(v[0] for v in o.values())}", flush=True)
