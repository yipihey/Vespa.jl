#!/usr/bin/env python3
# deepdm_blocks.py SNAP.h5 LAG3_IDX.npy LEVELS.csv STEP [BUF5=2]  (LAG3_IDX = particle indices of the 3 R200 set, deepdm_lagrangian.py; positions are taken from SNAP.h5, so a set defined at one snapshot can be placed at another) -- AMR blocks / leaf cells per level outside the Eulerian region E occupied by the 3 R200 Lagrangian set.
# E = level-5 cells (0.977 kpc/h) occupied by the set's particles, dilated by BUF5 cells (cube).  Snapshot leaf cells exist only inside SNAPR (+-35 kpc/h) of the densest cell: blocks / cells
# outside E are (total from levels.csv at STEP) - (inside E counted from the snapshot).  Blocks = B=8 cell blocks (alignment: idx//8), leaf blocks + parents of finer blocks.  CPU only.
import sys, h5py, numpy as np, pandas as pd
from scipy.ndimage import binary_dilation
N = 112; B = 8; LST = 5
f = h5py.File(sys.argv[1], "r"); A = dict(f.attrs); sidx = np.load(sys.argv[2]); xs = np.c_[f["px"][:][sidx], f["py"][:][sidx], f["pz"][:][sidx]].astype(np.float64); step = int(sys.argv[4]); buf = int(sys.argv[5]) if len(sys.argv) > 5 else 2
lev = pd.read_csv(sys.argv[3]); ss = np.array(sorted(lev.step.unique())); s0 = ss[np.argmin(abs(ss - step))]; lv = lev[lev.step == s0].set_index("l")
g = {k: f["g_" + k][:] for k in ("x", "y", "z", "l")}
# region E on the level-5 grid
i5 = np.floor(xs * N * 2**LST).astype(np.int64); lo = i5.min(0) - buf - 2; sh = i5.max(0) - lo + buf + 3
m5 = np.zeros(sh, bool); m5[tuple((i5 - lo).T)] = True; m5 = binary_dilation(m5, structure=np.ones((3, 3, 3), bool), iterations=buf)
dx5 = 3500.0 / (N * 2**LST); VE = m5.sum() * dx5**3
print(f"{sys.argv[1]} z={A['z']:.4f} step {int(A['step'])} (levels.csv step {s0}); E: level-5 cells of the 3 R200 set (N={len(xs)}) dilated by {buf}: {m5.sum()} cells = {VE:.4g} (kpc/h)^3 (equiv. sphere radius {(3*VE/4/np.pi)**(1/3):.1f} kpc/h), bbox {(sh*dx5).round(1)} kpc/h")
def inside(idx, l):                       # idx: (n,3) int cell indices at level l >= 5
    a = (idx >> (l - LST)) - lo; ok = np.all((a >= 0) & (a < sh), axis=1); r = np.zeros(len(idx), bool); r[ok] = m5[tuple(a[ok].T)]; return r
res = {}; childblk = None; levels = sorted(set(g["l"].tolist())); win_cells = {}
for l in sorted(levels, reverse=True):
    s = g["l"] == l; hl = 2.0**-l
    idx = np.rint(np.c_[g["x"][s], g["y"][s], g["z"][s]] * N / hl - 0.5).astype(np.int64); ins = inside(idx, l)
    bk = idx // B; allk = bk; allf = ins
    if childblk is not None: allk = np.vstack([bk, childblk[0] >> 1]); allf = np.concatenate([ins, childblk[1]])
    # unique blocks, flagged inside if ANY member cell (or child block) is inside E
    key = (allk[:, 0] - allk[:, 0].min()) * 0 + 0; mn = allk.min(0); a = allk - mn; mx = a.max(0) + 1; kk = (a[:, 0] * mx[1] + a[:, 1]) * mx[2] + a[:, 2]
    u, inv = np.unique(kk, return_inverse=True); fin = np.zeros(len(u), bool); np.logical_or.at(fin, inv, allf)
    ub = np.zeros((len(u), 3), np.int64); ub[:, 2] = u % mx[2]; ub[:, 1] = (u // mx[2]) % mx[1]; ub[:, 0] = u // (mx[1] * mx[2]); ub += mn
    childblk = (ub, fin)
    res[l] = dict(nwin_cells=int(s.sum()), nin_cells=int(ins.sum()), nwin_blk=len(u), nin_blk=int(fin.sum()))
rows = []; BK = 0
print("| l | dx kpc/h | blocks total | blocks in E | blocks outside E | out frac | leaf total | leaf in E | leaf outside | out frac | window blocks (cov.) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
tb = to = tc = tco = 0
for l in range(0, int(lv.index.max()) + 1):
    nb = int(lv.loc[l, "nblk"]); nc = int(lv.loc[l, "nleaf"]); r = res.get(l); ib = r["nin_blk"] if r else 0; ic = r["nin_cells"] if r else 0
    if l <= LST - 1: ib = nb if False else ib
    ib = min(ib, nb); ic = min(ic, nc)
    print(f"| {l} | {3500.0/(N*2**l):.4g} | {nb} | {ib} | {nb-ib} | {(nb-ib)/nb:.3f} | {nc} | {ic} | {nc-ic} | {(nc-ic)/nc:.3f} | {r['nwin_blk'] if r else 0} |")
    tb += nb; to += nb - ib; tc += nc; tco += nc - ic
print(f"| all | | {tb} | {tb-to} | {to} | {to/tb:.3f} | {tc} | {tc-tco} | {tco} | {tco/tc:.3f} | |")
