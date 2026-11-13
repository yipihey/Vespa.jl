# P12 (pilot 2) analysis: collapsed objects at z = 35, 30, 28 (FoF on all tiers, mass-weighted density peaks, inertia axes), Lagrangian region of the main object
# (|q| percentiles, convex hull, bounding ellipsoid, tiers), linear tide at q_c, proposed production fine regions.
#   /home/tabel/.local/share/anaconda3/bin/python3 analyze_p12.py <run1 dir> <tag> <outdir> [dgrowth.csv]
import sys, os, json, glob, tomllib, numpy as np, h5py
from scipy.spatial import cKDTree, ConvexHull
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
wd, tag, od = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(od, exist_ok=True)
dgfile = sys.argv[4] if len(sys.argv) > 4 else os.path.join(wd, "dgrowth.csv")
run = os.path.join(wd, tag)
cfg = tomllib.load(open(os.path.join(wd, "run.toml"), "rb")); RL = cfg["R_L"]; d0 = cfg["tier_d"][0]; RT = cfg["R_T"]; Om = cfg["Omega_m"]; tier_d = np.array(cfg["tier_d"]); J = cfg["J"]
RHO = 2.77536627e11 * Om                       # comoving mean matter density [Msun/h / (Mpc/h)^3]
BLINK = 0.2
with h5py.File(os.path.join(wd, 'ics.h5'), 'r') as _h: QREF = np.array(_h.attrs['q_ref'])
QC = np.array(cfg['target_centre']) - QREF          # the target point in q_ref-relative coordinates (MUSIC's finest patch centre is quantised, so q_ref != target)
print('q_c - q_ref [R_L]:', QC / RL)
out = {}

def load(z):
    f = os.path.join(run, "snap_z%03d.h5" % z)
    with h5py.File(f, "r") as h:
        d = dict(x=np.array(h["xrel"], dtype=np.float64), q=np.array(h["qrel"], dtype=np.float64) - QC, V=np.array(h["V"]), tier=np.array(h["tier"]).astype(np.int8), z=float(h.attrs["z"]))
    return d

def fof_all_tiers(x, tier, V, roi_idx, b=BLINK):
    """FoF over particles roi_idx; pair (i, j) linked if |xi - xj| < b * min(d_tier(i), d_tier(j)) (resolution-aware linking: the finer spacing of the pair)."""
    n = len(roi_idx); xs = x[roi_idx]; ts = tier[roi_idx]; rows = []; cols = []
    trees = {}
    for j in range(J):
        s = np.where(ts == j)[0]
        if len(s): trees[j] = (s, cKDTree(xs[s]))
    for a in trees:
        for c in trees:
            if c < a: continue
            sa, ta = trees[a]; sc, tc = trees[c]
            r = b * tier_d[a]                            # link length of the FINER tier of the pair (the coarse tier's spacing would link whole tier-0 neighbourhoods)
            pr = ta.query_ball_tree(tc, r) if False else None
            if a == c:
                p = ta.query_pairs(r, output_type="ndarray")
                if len(p): rows.append(sa[p[:, 0]]); cols.append(sa[p[:, 1]])
            else:
                m = ta.sparse_distance_matrix(tc, r, output_type="coo_matrix")
                if m.nnz: rows.append(sa[m.row]); cols.append(sc[m.col])
    lab = np.arange(n, dtype=np.int64)
    # chunked union of the pair list (the pair count at z <= 35 exceeds scipy's int32 index range): merge chunk by chunk on the current labels
    for r_, c_ in zip(rows, cols):
        for i0 in range(0, len(r_), 300_000_000):
            a = lab[r_[i0:i0 + 300_000_000]]; b = lab[c_[i0:i0 + 300_000_000]]; m = a != b
            if not m.any(): continue
            key = np.unique(np.minimum(a[m], b[m]) * n + np.maximum(a[m], b[m])); ea = (key // n).astype(np.int32); eb = (key % n).astype(np.int32)
            comp = connected_components(coo_matrix((np.ones(len(ea), dtype=np.int8), (ea, eb)), shape=(n, n)), directed=False)[1]
            lab = comp[lab].astype(np.int64)
    lab = np.unique(lab, return_inverse=True)[1]
    return lab

def knn_density(x, V, idx, k=32):
    """mass-weighted kNN density / rho_m (particle mass = V * rho_m) at the particles idx, neighbours among idx."""
    t = cKDTree(x[idx]); d, ii = t.query(x[idx], k=k + 1)
    m = V[idx][ii].sum(axis=1); r = d[:, -1]
    return m / (4 * np.pi / 3 * np.maximum(r, 1e-30) ** 3)

def inertia_axes(x, w, c=None):
    c = np.average(x, axis=0, weights=w) if c is None else c
    p = x - c; I = (p * w[:, None]).T @ p / w.sum(); ev, evec = np.linalg.eigh(I)
    ev = np.sqrt(np.maximum(ev, 0))[::-1]; evec = evec[:, ::-1]                # descending: long, middle, short axis
    return c, ev, evec

def mvee(P, tol=1e-5, maxit=20000):
    """Khachiyan minimum-volume enclosing ellipsoid of points P (n,3): returns centre, A (x-c)^T A (x-c) <= 1."""
    n, d = P.shape; Q = np.vstack([P.T, np.ones(n)]); u = np.ones(n) / n
    for _ in range(maxit):
        X = (Q * u) @ Q.T; M = np.einsum("ji,ji->i", np.linalg.solve(X, Q), Q)
        j = np.argmax(M); step = (M[j] - d - 1) / ((d + 1) * (M[j] - 1)); nu = (1 - step) * u; nu[j] += step
        if np.linalg.norm(nu - u) < tol: u = nu; break
        u = nu
    c = P.T @ u; A = np.linalg.inv((P.T * u) @ P - np.outer(c, c)) / d
    return c, A

def ellipsoid_axes(A):
    ev, evec = np.linalg.eigh(A); a = 1 / np.sqrt(ev); o = np.argsort(-a)
    return a[o], evec[:, o]

def cube_corners(q, d):
    s = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)])
    return (q[:, None, :] + d[:, None, None] * s[None]).reshape(-1, 3)

def pct(v, p=(50, 90, 99, 100)):
    return np.percentile(v, p).tolist()

def wpct(v, w, p=(50, 90, 99, 100)):
    o = np.argsort(v); cw = np.cumsum(w[o]) / w.sum(); return [float(v[o][min(np.searchsorted(cw, pp / 100), len(v) - 1)]) for pp in p]

# ---------------------------------------------------------------- objects and Lagrangian region
res = {}
REUSE = os.environ.get('P12_REUSE_OBJECTS') == '1' and os.path.exists(os.path.join(od, 'p12_partial.json'))
if REUSE: res = {int(k): v for k, v in json.load(open(os.path.join(od, 'p12_partial.json')))['objects'].items()}
for zz in ((28, 30, 35) if not REUSE else ()):
    if not os.path.exists(os.path.join(run, "snap_z%03d.h5" % zz)): continue
    S = load(zz); x, q, V, tier = S["x"], S["q"], S["V"], S["tier"]
    core = np.where((tier == 0) & (np.linalg.norm(q, axis=1) < 4 * RL))[0]
    cm = np.median(x[core], axis=0)
    # region of interest for FoF / peaks: 1500 R_L about the core median; (the collapse draws from the whole Lagrangian region, the fine tiers all lie inside)
    roi = np.where(np.linalg.norm(x - cm, axis=1) < 300 * RL)[0]
    lab = fof_all_tiers(x, tier, V, roi); cnt = np.bincount(lab); mass = np.bincount(lab, weights=V[roi]) * RHO
    order = np.argsort(-mass)
    groups = []
    for gi in order[:6]:
        mem = roi[lab == gi]; n0 = int((tier[mem] == 0).sum())
        c, ev, evec = inertia_axes(x[mem], V[mem])
        groups.append(dict(n=int(len(mem)), n_tier0=n0, mass_Msun_h=float(mass[gi]), tiers=np.bincount(tier[mem], minlength=J).tolist(), centre_RL=(c / RL).tolist(), axes_RL=(ev / RL).tolist(),
                           n_core=int(np.isin(core, mem).sum())))
    # which group holds the Lagrangian core?
    gcore = np.bincount(lab[np.searchsorted(roi, core[np.isin(core, roi)])], minlength=len(cnt)) if len(core) else np.zeros(len(cnt))
    gmain = int(np.argmax(gcore)) if gcore.max() > 0 else int(order[0])
    mem = roi[lab == gmain]
    # mass-weighted density peaks: V-weighted histogram (0.5 R_L cells, +-60 R_L about the main group's centre of mass), Gaussian-smoothed (sigma 1 cell), local maxima
    cg = np.average(x[mem], axis=0, weights=V[mem])
    hb = 0.5 * RL; nb = 240; lo = cg - 60 * RL
    sel = roi[(np.abs(x[roi] - cg) < 60 * RL).all(axis=1)]
    ix = np.floor((x[sel] - lo) / hb).astype(np.int64); ok = ((ix >= 0) & (ix < nb)).all(axis=1); ix = ix[ok]; sel = sel[ok]
    flat = (ix[:, 0] * nb + ix[:, 1]) * nb + ix[:, 2]
    grid = np.bincount(flat, weights=V[sel], minlength=nb ** 3).reshape(nb, nb, nb) / hb ** 3        # density / rho_m
    from scipy.ndimage import gaussian_filter, maximum_filter
    gs = gaussian_filter(grid, 1.0); mx = (gs == maximum_filter(gs, size=9)) & (gs > 0)
    pk = np.argwhere(mx); pv = gs[mx]; o_ = np.argsort(-pv)[:5]
    peaks = [(None, float(pv[i]), lo + (pk[i] + 0.5) * hb) for i in o_]
    cpk = peaks[0][2]
    # refine the centre: mass-weighted mean of the particles within 2 R_L of the peak, iterate
    for rad in (4 * RL, 2 * RL, 1 * RL):
        m = np.linalg.norm(x[sel] - cpk, axis=1) < rad
        if m.sum() > 8: cpk = np.average(x[sel][m], axis=0, weights=V[sel][m])
    peaks[0] = (None, peaks[0][1], cpk)
    # ---- apertures
    rr_all = np.linalg.norm(x - cpk, axis=1)
    ap = {}
    for rmul in (1, 3, 10):
        idx = np.where(rr_all < rmul * RL)[0]
        if len(idx) < 5: ap[str(rmul)] = dict(n=int(len(idx))); continue
        qq = q[idx]; w = V[idx]; qn = np.linalg.norm(qq, axis=1) / RL
        # convex hull of the union of the particles' Lagrangian cells: hull of the cube corners of the outermost particles in the whitened metric (top 150k; the rest lies inside, checked on a random subset)
        cov = np.cov(qq.T); Wm = np.linalg.cholesky(np.linalg.inv(cov)); wr = np.linalg.norm((qq - qq.mean(0)) @ Wm, axis=1)
        top = np.argsort(-wr)[:150000]
        pts = cube_corners(qq[top], tier_d[tier[idx]][top])
        try:
            hull = ConvexHull(pts); hv = hull.volume / RL ** 3; hvert = pts[hull.vertices]
            chk = qq[np.random.default_rng(1).choice(len(qq), min(len(qq), 20000), replace=False)]
            inside = np.all(hull.equations[:, :3] @ chk.T + hull.equations[:, 3:4] <= 1e-9 * RL, axis=0).mean()
        except Exception as e:
            hv = float("nan"); hvert = pts; inside = float("nan")
        c_e, A = mvee(hvert)
        ax, ev_ = ellipsoid_axes(A)
        try: hv_c = ConvexHull(qq[top]).volume / RL ** 3
        except Exception: hv_c = float("nan")
        qm = np.average(qq, axis=0, weights=w)
        ap[str(rmul)] = dict(n=int(len(idx)), mass_frac_by_tier=(np.bincount(tier[idx], weights=w, minlength=J) / w.sum()).round(4).tolist(), n_by_tier=np.bincount(tier[idx], minlength=J).tolist(),
                             mass_RL3=float(w.sum() / RL ** 3), mass_Msun_h=float(w.sum() * RHO),
                             q_abs_pct_count=pct(qn), q_abs_pct_mass=wpct(qn, w), qmean_RL=(qm / RL).tolist(),
                             q_abs_about_mean_pct=pct(np.linalg.norm(qq - qm, axis=1) / RL), q_abs_about_mean_pct_mass=wpct(np.linalg.norm(qq - qm, axis=1) / RL, w),
                             hull_volume_RL3_with_cells=float(hv), hull_volume_RL3_centres=float(hv_c), hull_check_frac_inside=float(inside), ell_centre_RL=(c_e / RL).tolist(), ell_axes_RL=(ax / RL).tolist(), ell_dirs=ev_.T.tolist(),
                             ell_volume_RL3=float(4 * np.pi / 3 * np.prod(ax) / RL ** 3),
                             coarse_mass_frac=float(w[tier[idx] >= 1].sum() / w.sum()), coarse_count_frac=float((tier[idx] >= 1).mean()),
                             tier_gt_fine_mass_frac=float(w[tier[idx] >= 2].sum() / w.sum()))
        sub = idx if len(idx) <= 400000 else np.union1d(np.sort(np.random.default_rng(2).choice(idx, 400000, replace=False)), idx[tier[idx] >= 1][:300000])
        np.savez_compressed(os.path.join(od, "traced_z%03d_r%d.npz" % (zz, rmul)), q=q[sub].astype(np.float32), r=rr_all[sub].astype(np.float32), tier=tier[sub], V=V[sub], ids=sub, x=(x[sub] - cpk).astype(np.float32), n_total=len(idx))
    # inertia axes of the dense part (within 10 R_L of the peak) and of the whole FoF group
    m10 = rr_all < 10 * RL
    c10, ev10, evec10 = inertia_axes(x[m10], V[m10], cpk)
    c3, ev3, evec3 = inertia_axes(x[rr_all < 3 * RL], V[rr_all < 3 * RL], cpk)
    cg_, evg, evecg = inertia_axes(x[mem], V[mem])
    # contamination of the FoF group: tier>=1 fraction
    res[zz] = dict(z=S["z"], n_roi=int(len(roi)), groups=groups, main_group_index=int(gmain), main_group=dict(n=int(len(mem)), mass_Msun_h=float(mass[gmain]), tiers=np.bincount(tier[mem], minlength=J).tolist(),
                   coarse_mass_frac=float(V[mem][tier[mem] >= 1].sum() / V[mem].sum()), axes_RL=(evg / RL).tolist(), dirs=evecg.T.tolist()),
                   peaks=[dict(x_RL=(c_ / RL).tolist(), rho_over_rhom_smoothed=float(r)) for _, r, c_ in peaks], centre_RL=(cpk / RL).tolist(),
                   core_median_RL=(cm / RL).tolist(), n_core=int(len(core)), apertures=ap,
                   inertia_r10=dict(axes_RL=(ev10 / RL).tolist(), dirs=evec10.T.tolist()), inertia_r3=dict(axes_RL=(ev3 / RL).tolist(), dirs=evec3.T.tolist()))
    print("z=%d: main group n=%d M=%.3e Msun/h tiers %s ; peak rho/rho_m %.0f at %s R_L ; r10 axes %s ; aperture n %s" % (zz, len(mem), mass[gmain], np.bincount(tier[mem], minlength=J).tolist()[:5], peaks[0][1], np.round(cpk / RL, 1),
          np.round(ev10 / RL, 2), {k: v.get("n") for k, v in ap.items()}), flush=True)
    json.dump({'objects': res}, open(os.path.join(od, 'p12_partial.json'), 'w'), default=float)
    del S, x, q, V, tier
out["objects"] = res

# ---------------------------------------------------------------- linear tide at q_c from the ICs (displacement gradient)
with h5py.File(os.path.join(wd, "ics.h5"), "r") as h:
    qi = np.array(h["qrel"]) - QC; xi = np.array(h["xrel"]); Vi = np.array(h["V"]); xc0 = np.array(h.attrs["x_c0_rel"])
# the ICs' tier assignment: use ics_tiers.h5
with h5py.File(os.path.join(wd, "ics_tiers.h5"), "r") as h: tier_i = np.array(h["tier"])
psi = xc0[None, :] + xi - qi                                        # comoving displacement at a_start relative to q_ref (frame offset only adds a uniform vector)
tide = {}
for rad in (10, 30, 100, 200):
    m = np.linalg.norm(qi, axis=1) < rad * RL
    A = np.hstack([qi[m], np.ones((m.sum(), 1))]); W = np.sqrt(Vi[m])[:, None]
    coef, *_ = np.linalg.lstsq(A * W, psi[m] * W, rcond=None)            # psi_i = G_ij q_j + c_i  (coef[j, i] = G_ij)
    G = coef[:3].T; Gs = 0.5 * (G + G.T); mu, ev = np.linalg.eigh(-Gs)   # -dpsi/dq: positive eigenvalue = collapsing axis (ZA: det(1 - D mu) = 0)
    mu = mu[::-1]; ev = ev[:, ::-1]
    tide[rad] = dict(mu_a_start=mu.tolist(), dirs=ev.T.tolist(), n=int(m.sum()), antisym=float(np.linalg.norm(0.5 * (G - G.T)) / np.linalg.norm(Gs)))
out["tide"] = tide
print("tide eigenvalues at a_start (-dpsi/dq):", {r: np.round(t["mu_a_start"], 6).tolist() for r, t in tide.items()})
# ZA collapse redshift per axis: D(z)/D(a_start) * mu_i = 1
if os.path.exists(dgfile):
    dg = np.genfromtxt(dgfile, delimiter=",", names=True); zg, Dg = dg["z"][::-1], dg["D_over_Dstart"][::-1]
    zc = {}
    for rad, t in tide.items():
        zc[rad] = [float(np.interp(1.0 / m, Dg, zg)) if m > 0 else None for m in t["mu_a_start"]]
    out["za_collapse_z"] = zc
    print("ZA collapse z per axis (descending mu):", zc)

# ---------------------------------------------------------------- sheet orientation vs tide
orient = {}
for zz, r in res.items():
    nrm = np.array(r["inertia_r10"]["dirs"])[2]                       # shortest axis of the dense part (sheet normal)
    nrm3 = np.array(r["inertia_r3"]["dirs"])[2]; nlong = np.array(r["inertia_r10"]["dirs"])[0]; ngrp = np.array(r["main_group"]["dirs"])[2]
    o = {}
    for rad, t in tide.items():
        E = np.array(t["dirs"])
        o[rad] = dict(normal_r10_vs_tide=[float(abs(nrm @ E[k])) for k in range(3)], normal_r3_vs_tide=[float(abs(nrm3 @ E[k])) for k in range(3)], normal_group_vs_tide=[float(abs(ngrp @ E[k])) for k in range(3)],
                      long_axis_vs_tide=[float(abs(nlong @ E[k])) for k in range(3)])
    orient[zz] = o
out["orientation"] = orient
# Lagrangian-space orientation of the traced region ellipsoid vs the tide
for zz, r in res.items():
    for k, a in r["apertures"].items():
        if "ell_dirs" in a:
            D = np.array(a["ell_dirs"]); T = np.array(tide[100]["dirs"])
            a["ell_dirs_vs_tide100"] = [[float(abs(D[i] @ T[j])) for j in range(3)] for i in range(3)]

# ---------------------------------------------------------------- collapse history from the fine (tier-0) snapshots
hist = []
files = [f for f in sorted(glob.glob(os.path.join(run, "fine_z*.h5")), reverse=True) if int(float(os.path.basename(f)[6:11])) % 4 == 0 or int(float(os.path.basename(f)[6:11])) in (30, 34, 70)]
for f in files:
    with h5py.File(f, "r") as h:
        z = float(h.attrs["z"]); x = np.array(h["xrel"], dtype=np.float64); ids = np.array(h["ids"])
    hist.append((z, f))
# (tier 0 ids index the particle list; the core = tier-0 particles with |q| < 4 R_L)
with h5py.File(os.path.join(run, "snap_z028.h5"), "r") as h: qall = np.array(h["qrel"], dtype=np.float64) - QC; tall = np.array(h["tier"]); Vall = np.array(h["V"])
corei = np.where((tall == 0) & (np.linalg.norm(qall, axis=1) < 4 * RL))[0]
m0 = RHO * np.median(Vall[tall == 0])
rows = []
for z, f in hist:
    with h5py.File(f, "r") as h: x0 = np.array(h["xrel"], dtype=np.float64); ids = np.array(h["ids"])
    pos = np.searchsorted(ids, corei); xc = np.median(x0[pos], axis=0)
    # tier-0 FoF (b = 0.2 d0) group containing the most core particles
    near = np.where(np.linalg.norm(x0 - xc, axis=1) < 60 * RL)[0]; xn = x0[near]; pos_n = np.searchsorted(near, pos[np.isin(pos, near)])
    t = cKDTree(xn); n = len(xn)
    pr = t.query_pairs(BLINK * d0, output_type="ndarray") if z > 46 else np.zeros((0, 2), dtype=np.int64)
    if len(pr):
        lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)), directed=False)[1]
    else: lab = np.arange(n)
    cnt = np.bincount(lab); gl = np.bincount(lab[pos_n], minlength=len(cnt)); gm = int(np.argmax(gl)); big = int(cnt.max())
    dk = t.query(x0[pos[np.isin(pos, near)]], k=33)[0][:, -1]; rhopk = 32 * (1.0) / (4 * np.pi / 3 * dk ** 3) * d0 ** 3           # 32-NN density / rho_m (tier-0 particles have V = d0^3)
    rows.append(dict(z=z, n_group_core=int(cnt[gm]), n_core_in_group=int(gl[gm]), n_max_group=big, rho32_core_max=float(rhopk.max()), rho32_core_med=float(np.median(rhopk)), core_rms_RL=float(np.sqrt(((x0[pos] - xc) ** 2).sum(1).mean()) / RL)))
    print("z=%.0f core-group n=%d (core particles in it %d / %d) max group %d  rho32 max %.1f med %.1f core rms %.1f R_L" % (z, cnt[gm], gl[gm], len(corei), big, rhopk.max(), np.median(rhopk), rows[-1]["core_rms_RL"]), flush=True)
out["history"] = rows
json.dump(out, open(os.path.join(od, "p12_analysis.json"), "w"), indent=1, default=float)
print("wrote", os.path.join(od, "p12_analysis.json"))
