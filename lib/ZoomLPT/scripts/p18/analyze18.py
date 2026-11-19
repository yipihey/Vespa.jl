# P18 copy of p16/analyze16.py: FOF_SUB=f (FoF on a 1/f random subsample of the tier-0 particles near the seed, link 0.2 d0 f^(1/3): at level 28 the
# full FoF had > 2^31 links in the dense centre; the FoF only seeds the shrinking-sphere centre, all other quantities use every particle), SKIP_SUBS=1
# (no k = 32 census: the fixed-smoothing-mass census is subs18.py).
# P16 analysis of one run: main halo at every full snapshot (snap_z*.h5, snap_Mcross.h5): FoF (tier 0, b = 0.2 d_0) seeded by the Lagrangian core,
# shrinking-sphere centre, M_200m / R_200m (all particles, analyze14.so_index), contamination (tier >= 1 within 1/2/3 R_200, nearest coarse in R_200),
# members' Lagrangian reach |q - q_c| / R_L, relaxation (centre offset, 2K/|W|, shape), density profile + Power et al. (2003) radius, substructure census
# (kNN-density watershed + iterative unbinding), halo_track.csv history and the 1e6 Msun crossing.  numpy/scipy/h5py (anaconda python).
#   ~/.local/share/anaconda3/bin/python3 analyze16.py <prep dir (run.toml, ics.h5)> <run dir> <out json> [finest cell kpc/h]
import sys, os, json, glob, tomllib, numpy as np, h5py
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
wd, rd, oj = sys.argv[1:4]; hfin = float(sys.argv[4]) * 1e-3 if len(sys.argv) > 4 else None
cfg = tomllib.load(open(os.path.join(wd, "run.toml"), "rb")); RL = cfg["R_L"]; Rf = cfg["R_f"]; d0 = cfg["dx_fine"]
Om = 0.3099; hh = 0.67742; RHOM = 2.77536627e11 * Om; G = 4.30091e-9           # P14 conventions; G in Mpc (km/s)^2 / Msun
mp0 = RHOM * d0 ** 3                                                             # Msun/h
rng = np.random.default_rng(16)
def Hz(z): Or = 4.18e-5 / hh ** 2 * 1.6925; return 100 * hh * np.sqrt(Om * (1 + z) ** 3 + Or * (1 + z) ** 4 + (1 - Om - Or))
def Omz(z): return Om * (1 + z) ** 3 / (Hz(z) / (100 * hh)) ** 2
ics = h5py.File(os.path.join(wd, "ics.h5"), "r"); QC = np.array(cfg["target_centre"]) - np.array(ics.attrs["q_ref"]); ics.close()

def fof(x, link, minn=32):
    t = cKDTree(x); pr = t.query_pairs(link, output_type="ndarray"); n = len(x)
    g = coo_matrix((np.ones(len(pr), dtype=np.int8), (pr[:, 0], pr[:, 1])), shape=(n, n)); nc, lab = connected_components(g, directed=False)
    sz = np.bincount(lab); return lab, sz
def shrinking_sphere(x, w, c0, r0, frac=0.9, nmin=200):
    c = c0.copy(); r = r0
    for _ in range(300):
        d = np.linalg.norm(x - c, axis=1); m = d < r
        if m.sum() < nmin: break
        c = np.average(x[m], axis=0, weights=w[m]); r *= frac
    return c
def so_index(rho, D, nmin=200):
    r = rho[nmin:]
    if len(r) == 0 or not (r >= D).any(): return None
    j0 = int(np.argmax(r >= D)); below = np.where(r[j0:] < D)[0]
    return nmin + j0 + (int(below[0]) - 1 if len(below) else len(r) - j0 - 1)
def shape(x, w, c, r, niter=40):
    q = np.array([1.0, 1.0]); R = np.eye(3)
    for _ in range(niter):
        y = (x - c) @ R; s = y[:, 0] ** 2 + (y[:, 1] / q[0]) ** 2 + (y[:, 2] / q[1]) ** 2; m = s < r ** 2
        if m.sum() < 100: return None
        dq = x[m] - c; wt = w[m] / np.maximum(s[m], 1e-12)
        S = (dq.T * wt) @ dq / wt.sum(); ev, evec = np.linalg.eigh(S); o = np.argsort(ev)[::-1]; ev = ev[o]; R = evec[:, o]
        qn = np.sqrt(ev[1:] / ev[0])
        if np.max(np.abs(qn - q)) < 1e-4: q = qn; break
        q = qn
    return dict(b_a=float(q[0]), c_a=float(q[1]), T=float((1 - q[0] ** 2) / max(1 - q[1] ** 2, 1e-9)))
def potential(xs, ws, xt, eps, nsrc=20000):
    """phi at targets xt (physical Mpc) from sources (xs, ws Msun); sources subsampled to nsrc (mass-rescaled); (km/s)^2"""
    if len(xs) > nsrc:
        i = rng.choice(len(xs), nsrc, replace=False); ws = ws[i] * (ws.sum() / ws[i].sum()); xs = xs[i]
    phi = np.zeros(len(xt))
    for i0 in range(0, len(xt), 2000):
        dd = cdist(xt[i0:i0 + 2000], xs); phi[i0:i0 + 2000] = -G * (ws[None, :] / np.sqrt(dd ** 2 + eps ** 2)).sum(1)
    return phi
def profile(d, w, edges):
    m, _ = np.histogram(d, edges, weights=w); n, _ = np.histogram(d, edges)
    vol = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3); return m / vol / RHOM, n
EDGES = np.geomspace(0.01e-3, 20e-3, 49)                                         # common comoving radial bins (h^-1 Mpc) for the cross-run comparison

def substructure(x, v, w, c, R200, a, z, eps, nmin=20):
    """kNN density (k=32) watershed (each particle -> densest of its 16 nearest neighbours) on the particles within R200, then iterative unbinding of every
    basin except the one holding the centre against its OWN potential (Hubble flow included); returns the self-bound groups with >= nmin particles"""
    d = np.linalg.norm(x - c, axis=1); m = d < R200; X = x[m]; Vv = v[m]; Wm = w[m]; n = len(X)
    t = cKDTree(X); dk, ik = t.query(X, k=32, workers=16); rho = Wm.sum() / n * 32 / (4 / 3 * np.pi * dk[:, -1] ** 3)
    nb = ik[:, :16]; up = nb[np.arange(n), np.argmax(rho[nb], axis=1)]
    root = up.copy()
    for _ in range(64):
        nr = root[root]
        if np.array_equal(nr, root): break
        root = nr
    ids, inv, cnt = np.unique(root, return_inverse=True, return_counts=True)
    main = inv[np.argmin(np.linalg.norm(X - c, axis=1))]
    Hp = Hz(z); out = []
    xp = X * a / hh; vp = Vv + Hp * (X - c) * a / hh                             # physical Mpc, km/s (peculiar + Hubble about the halo centre)
    for g in np.where(cnt >= nmin)[0]:
        if g == main: continue
        sel = np.where(inv == g)[0]
        for _ in range(30):
            if len(sel) < nmin: break
            phi = potential(xp[sel], Wm[sel] / hh, xp[sel], eps)
            vc = np.average(vp[sel], axis=0, weights=Wm[sel]); E = 0.5 * np.sum((vp[sel] - vc) ** 2, axis=1) + phi
            keep = E < 0
            if keep.all(): break
            if keep.sum() < nmin: sel = sel[keep]; break
            sel = sel[keep]
        if len(sel) >= nmin:
            cs = X[sel[np.argmax(rho[sel])]]
            out.append(dict(N=int(len(sel)), M_Msun=float(Wm[sel].sum() / hh), r_over_R200=float(np.linalg.norm(cs - c) / R200), basin_N=int(cnt[g])))
    return sorted(out, key=lambda q: -q["M_Msun"]), int(len(ids)), int(cnt[main])

res = {"prep": wd, "run": rd, "R_L": RL, "R_f": Rf, "mp0_hMsun": mp0, "snapshots": {}}
snaps = sorted(glob.glob(os.path.join(rd, "snap_z*.h5")) + glob.glob(os.path.join(rd, "snap_Mcross.h5")), key=lambda p: -float(h5py.File(p, "r").attrs["z"]))
for p in snaps:
    with h5py.File(p, "r") as h:
        z = float(h.attrs["z"]); a = float(h.attrs["a"]); x = np.array(h["xrel"], dtype=np.float64); pr = np.array(h["prel"], dtype=np.float64)
        V = np.array(h["V"]); tier = np.array(h["tier"]); q = np.array(h["qrel"], dtype=np.float64)
    if x.shape[0] == 3 and x.shape[1] != 3: x = x.T; pr = pr.T; q = q.T
    w = V * RHOM; qn = np.linalg.norm(q - QC, axis=1)
    core = (tier == 0) & (qn < RL); c0 = np.median(x[core], axis=0)
    near = np.where((np.linalg.norm(x - c0, axis=1) < 0.012) & (tier == 0))[0]
    FSUB = int(os.environ.get("FOF_SUB", "1"))
    if FSUB > 1: near = near[np.random.default_rng(18).random(len(near)) < 1.0 / FSUB]
    lab, sz = fof(x[near], 0.2 * d0 * FSUB ** (1 / 3))
    cl = lab[np.isin(near, np.where(core)[0])]; gp = np.bincount(cl).argmax(); mem = near[lab == gp]
    out = dict(z=z, a=a, fof_N=int(sz[gp]), fof_M_Msun=float(sz[gp] * mp0 / hh))
    if len(mem) < 200: res["snapshots"][os.path.basename(p)] = out; print("%s z=%.2f: no halo (FoF %d)" % (os.path.basename(p), z, len(mem))); continue
    cm0 = np.average(x[mem], axis=0); c = shrinking_sphere(x[mem], w[mem], cm0, np.max(np.linalg.norm(x[mem] - cm0, axis=1)))
    d = np.linalg.norm(x - c, axis=1); o = np.argsort(d); ds = d[o]; cmm = np.cumsum(w[o]); rho = cmm / (4 / 3 * np.pi * np.maximum(ds, 1e-12) ** 3) / RHOM
    i = so_index(rho, 200.0)
    if i is None: res["snapshots"][os.path.basename(p)] = out; print("%s z=%.2f: no SO halo" % (os.path.basename(p), z)); continue
    R200 = float(ds[i]); M200 = float(cmm[i] / hh); inR = d < R200
    out.update(centre=c.tolist(), R200m=R200, M200m_Msun=M200, N200=int(inR.sum()), N200_tier0=int((inR & (tier == 0)).sum()))
    for f, nm in ((1, "R200"), (2, "2R200"), (3, "3R200")): out["ncoarse_" + nm] = int(((tier >= 1) & (d < f * R200)).sum())
    out["nearest_coarse_over_R200"] = float(d[tier >= 1].min() / R200)
    qm = qn[inR] / RL; out["members_q_RL"] = dict(p50=float(np.percentile(qm, 50)), p99=float(np.percentile(qm, 99)), p999=float(np.percentile(qm, 99.9)), max=float(qm.max()), max_over_Rf=float(qn[inR].max() / Rf))
    # relaxation
    cmR = np.average(x[inR], axis=0, weights=w[inR]); out["centre_offset_over_R200"] = float(np.linalg.norm(cmR - c) / R200)
    vel = pr[inR] / a * 100.0; wm = w[inR] / hh; vcm = np.average(vel, axis=0, weights=wm); K = 0.5 * np.sum(wm * np.sum((vel - vcm) ** 2, axis=1))
    xs = x[inR] * a / hh; ns = min(len(xs), 30000); ii = rng.choice(len(xs), ns, replace=False); eps_v = 0.01 * R200 * a / hh
    phs = potential(xs, wm, xs[ii], eps_v); W = 0.5 * np.sum(wm[ii] * phs) * (len(xs) / ns)
    out["virial_2K_over_W"] = float(2 * K / abs(W)); out["sigma1d_kms"] = float(np.sqrt(2 * K / wm.sum() / 3))
    out["shape_R200"] = shape(x, w, c, R200); out["shape_0.5R200"] = shape(x, w, c, 0.5 * R200)
    # profile (common bins) + Power et al. radius (kappa = 0.6, as halo14.py)
    rp, npb = profile(d, w, EDGES); rc = np.sqrt(EDGES[1:] * EDGES[:-1])
    Menc = np.interp(rc, ds, cmm); Nenc = np.interp(rc, ds, np.arange(1, len(ds) + 1)); Delta = Menc / (4 / 3 * np.pi * rc ** 3) / RHOM
    kap = np.sqrt(200) / 8 * Nenc / np.log(np.maximum(Nenc, 2)) * (Delta * Omz(z)) ** -0.5; okk = np.where(kap >= 0.6)[0]
    out["r_power_hMpc"] = float(rc[okk[0]]) if len(okk) else None
    out["profile"] = dict(r=rc.tolist(), rho_over_rhom=rp.tolist(), n=npb.tolist())
    # substructure
    eps_s = 0.5 * (hfin if hfin else d0) * a / hh
    if os.environ.get("SKIP_SUBS", "0") == "1": res["snapshots"][os.path.basename(p)] = out; print("%s z=%.3f: M200m %.4e Msun N200 %d R200 %.3f kpc/h | coarse %d/%d/%d nearest %.2f R200 | |q|/R_L p99 %.2f p99.9 %.2f max %.2f | off %.3f 2K/|W| %.2f | r_P %.4f kpc/h" % (os.path.basename(p), z, M200, out["N200"], R200 * 1e3, out["ncoarse_R200"], out["ncoarse_2R200"], out["ncoarse_3R200"], out["nearest_coarse_over_R200"], out["members_q_RL"]["p99"], out["members_q_RL"]["p999"], out["members_q_RL"]["max"], out["centre_offset_over_R200"], out["virial_2K_over_W"], (out["r_power_hMpc"] or float("nan")) * 1e3), flush=True); continue
    subs, nbasin, nmain = substructure(x, pr / a * 100.0, w, c, R200, a, z, eps_s)
    out["substructure"] = dict(n_basins=nbasin, main_basin_N=nmain, groups=subs[:50], n_bound_ge20=len(subs), n_bound_ge32=sum(s["N"] >= 32 for s in subs),
                               n_bound_ge_1p5e3Msun=sum(s["M_Msun"] >= 1.5e3 for s in subs), mass_frac_bound_subs=float(sum(s["M_Msun"] for s in subs) / M200))
    res["snapshots"][os.path.basename(p)] = out
    print("%s z=%.3f: M200m %.4e Msun N200 %d R200 %.3f kpc/h | coarse in R200/2R200/3R200 %d/%d/%d nearest %.2f R200 | members |q|/R_L p99 %.2f p99.9 %.2f max %.2f | off %.3f 2K/|W| %.2f c/a %s | r_P %s kpc/h | subs >=32: %d, >=1.5e3 Msun: %d (largest %s)" % (
        os.path.basename(p), z, M200, out["N200"], R200 * 1e3, out["ncoarse_R200"], out["ncoarse_2R200"], out["ncoarse_3R200"], out["nearest_coarse_over_R200"], out["members_q_RL"]["p99"], out["members_q_RL"]["p999"],
        out["members_q_RL"]["max"], out["centre_offset_over_R200"], out["virial_2K_over_W"], None if out["shape_R200"] is None else round(out["shape_R200"]["c_a"], 3),
        None if out["r_power_hMpc"] is None else round(out["r_power_hMpc"] * 1e3, 4), out["substructure"]["n_bound_ge32"], out["substructure"]["n_bound_ge_1p5e3Msun"],
        "%.3e" % subs[0]["M_Msun"] if subs else None), flush=True)
# tracker history + crossing
tr = np.genfromtxt(os.path.join(rd, "halo_track.csv"), delimiter=",", names=True)
Mt = tr["M200_hMsun_V"] * RHOM / hh
res["track"] = dict(z=tr["z"].tolist(), M200_Msun=Mt.tolist(), N200=tr["N200"].tolist(), ncoarse_R200=tr["ncoarse_R200"].tolist(), mindist_coarse=tr["mindist_coarse_over_R200"].tolist())
ok = np.where(Mt >= 1e6)[0]
if len(ok):
    k = ok[0]; zc = tr["z"][k]
    if k > 0 and np.isfinite(Mt[k - 1]) and Mt[k - 1] > 0: zc = float(np.interp(6.0, np.log10([Mt[k - 1], Mt[k]]), [tr["z"][k - 1], tr["z"][k]]))
    res["crossing_track"] = dict(z_interp=float(zc), z_first=float(tr["z"][k]), N200=int(tr["N200"][k]), step=int(tr["step"][k]), ncoarse=int(tr["ncoarse_R200"][k]))
    print("crossing (tracker): first M200m >= 1e6 at step %d z = %.4f (interpolated z = %.4f), N200 = %d, coarse in R200 = %d" % (tr["step"][k], tr["z"][k], zc, tr["N200"][k], tr["ncoarse_R200"][k]))
print("tracker: max coarse within R200 over all tracked steps = %d ; min nearest-coarse = %.2f R200" % (np.nanmax(tr["ncoarse_R200"]), np.nanmin(np.where(tr["mindist_coarse_over_R200"] > 0, tr["mindist_coarse_over_R200"], np.inf))))
json.dump(res, open(oj, "w"), indent=1, default=float)
