# P13c analysis of the run: halo finding (FoF on tier 0, b = 0.2 d_0), centre, M_FoF / M_200 history, contamination, density profile + slope + NFW/Einasto fits + Power et al. (2003) radius,
# shape, environment, Lagrangian region (actual vs predicted), collapse redshift.  numpy/scipy/h5py (anaconda python).
#   ~/.local/share/anaconda3/bin/python3 analyze13c.py <rundir (with run.toml, ics.h5)> <run subdir (snapshots)> <outdir>
import sys, os, json, glob, tomllib, numpy as np, h5py
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import least_squares
wd, rd, od = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(od, exist_ok=True)
cfg = tomllib.load(open(os.path.join(wd, "run.toml"), "rb")); RL = cfg["R_L"]; Om = 0.3099; hh = 0.67742
RHOC = 2.77536627e11; RHOM = RHOC * Om                      # h^2 Msun/Mpc^3 comoving mean matter density
d0 = cfg["dx_fine"]; mp0 = RHOM * d0 ** 3                   # Msun/h
G_ = 4.30091e-9                                             # Mpc (km/s)^2 / Msun
def Hz(z):                                                  # km/s/Mpc, flat LCDM + radiation (Omega_r = 9.2e-5 h-independent approx via 4.18e-5/h^2 * 1.6925)
    Or = 4.18e-5 / hh ** 2 * 1.6925
    return 100 * hh * np.sqrt(Om * (1 + z) ** 3 + Or * (1 + z) ** 4 + (1 - Om - Or))
def rho_crit_phys(z): return 3 * Hz(z) ** 2 / (8 * np.pi * G_) / hh ** 2 * 1e0 / 1e0     # Msun/Mpc^3 physical -> h^2 units below
# work in comoving (Mpc/h) and Msun/h: critical density in h^2 Msun/Mpc^3 PHYSICAL = RHOC * (H/H0)^2; comoving-equivalent mean matter density RHOM
def E2(z): return (Hz(z) / (100 * hh)) ** 2
def Omz(z): return Om * (1 + z) ** 3 / E2(z)

def fof(x, link, minn=20):
    """friends-of-friends of points x (n,3) with linking length `link`; returns labels (-1 for unlinked/small) and group sizes"""
    t = cKDTree(x); cnt = t.query_ball_point(x, link, return_length=True, workers=16)
    sel = np.where(cnt >= 2)[0]
    if len(sel) == 0: return np.full(len(x), -1), []
    ts = cKDTree(x[sel]); pr = ts.query_pairs(link, output_type="ndarray")
    n = len(sel); g = coo_matrix((np.ones(len(pr), dtype=np.int8), (pr[:, 0], pr[:, 1])), shape=(n, n))
    nc, lab = connected_components(g, directed=False)
    sz = np.bincount(lab); big = np.where(sz >= minn)[0]; remap = -np.ones(nc, dtype=int); remap[big] = np.arange(len(big))
    labels = np.full(len(x), -1); labels[sel] = remap[lab]
    return labels, sz[big]

def shrinking_sphere(x, w, c0, r0, frac=0.9, nmin=200):
    c = c0.copy(); r = r0
    for _ in range(200):
        d = np.linalg.norm(x - c, axis=1); m = d < r
        if m.sum() < nmin: break
        c = np.average(x[m], axis=0, weights=w[m]); r *= frac
    return c, r

def so_index(rho, D, nmin=200):
    """spherical-overdensity index: the FIRST index >= nmin (enclosed particles) at which the mean enclosed density drops below D after having been above it (robust to neighbours at larger radius); None if never above"""
    r = rho[nmin:]
    if len(r) == 0 or not (r >= D).any(): return None
    j0 = int(np.argmax(r >= D)); below = np.where(r[j0:] < D)[0]
    return nmin + j0 + (int(below[0]) - 1 if len(below) else len(r) - j0 - 1)

def load_snap(path, tier0_only=False):
    with h5py.File(path, "r") as h:
        a = dict(h.attrs); out = dict(z=float(a["z"]), a=float(a["a"]), xrel=np.array(h["xrel"], dtype=np.float64), ids=np.array(h["ids"]))
        if "V" in h: out.update(V=np.array(h["V"]), tier=np.array(h["tier"]), qrel=np.array(h["qrel"], dtype=np.float64), prel=np.array(h["prel"], dtype=np.float32))
    return out

# initial conditions: Lagrangian geometry
ics = h5py.File(os.path.join(wd, "ics.h5"), "r"); qi = np.array(ics["qrel"], dtype=np.float64); Vi = np.array(ics["V"]); tier_i = np.array(h5py.File(cfg["tiers"], "r")["tier"])
tg = tomllib.load(open(os.path.join(wd, "..", "target13c.toml"), "rb")) if os.path.exists(os.path.join(wd, "..", "target13c.toml")) else {}
QREF = np.array(ics.attrs["q_ref"]); QC = np.array(cfg["target_centre"]) - QREF
q_t = qi - QC                                                # Lagrangian position relative to the target centre q_c
R_p = tg.get("R_p_hMpc", RL); rows = []
J = cfg["J"]; r_out = np.array(cfg["tier_rout"]); R_f = cfg["R_f"]
print("target: R_L %.3f kpc/h, R_f %.2f kpc/h, particles %d, q_ref - q_c = %s kpc/h" % (RL * 1e3, R_f * 1e3, len(qi), np.round(-QC * 1e3, 3)))
res = {"R_L": RL, "R_f": R_f, "mp0": mp0, "snapshots": {}, "fine": {}}
# the finder's patch particles: tier 0 with Lagrangian |q - q_c| < R_p
patch = np.where((tier_i == 0) & (np.linalg.norm(q_t, axis=1) < R_p))[0]
print("finder patch (R_p = %.3f kpc/h): %d tier-0 particles, mass %.3e Msun/h" % (R_p * 1e3, len(patch), len(patch) * mp0))
res["patch_particles"] = int(len(patch)); res["patch_mass_hMsun"] = float(len(patch) * mp0)

def analyse_full(path):
    s = load_snap(path); z = s["z"]; x = s["xrel"]; V = s["V"]; tier = s["tier"]; w = V * RHOM         # Msun/h
    t0 = np.where(tier == 0)[0]; x0 = x[t0]
    link = 0.2 * d0
    lab, sz = fof(x0, link, minn=32)
    if len(sz) == 0: return {"z": z, "nfof": 0}
    order = np.argsort(-sz); main = order[0]
    # main halo = the group containing the densest region of the finder patch
    pc = np.median(x[patch], axis=0)
    labp = lab[np.searchsorted(t0, patch)] if True else None
    cnt = np.bincount(labp[labp >= 0], minlength=len(sz)); gp = int(np.argmax(cnt)) if cnt.max() > 0 else int(main)
    mem = t0[lab == gp]; ctr0 = np.average(x[mem], axis=0)
    c, rs = shrinking_sphere(x[mem], w[mem], ctr0, np.max(np.linalg.norm(x[mem] - ctr0, axis=1)))
    # spherical overdensity with ALL particles
    d = np.linalg.norm(x - c, axis=1); o = np.argsort(d); ds = d[o]; cm = np.cumsum(w[o]); rho = cm / (4 / 3 * np.pi * np.maximum(ds, 1e-12) ** 3) / RHOM
    out = {"z": z, "a": s["a"], "nfof": int(len(sz)), "fof_N": int(sz[gp]), "fof_M_hMsun": float(sz[gp] * mp0), "fof_M_Msun": float(sz[gp] * mp0 / hh), "fof_largest_N": int(sz[main]), "centre": c.tolist(), "centre_shrink_final_r": float(rs)}
    for lbl, Dl in (("200m", 200.0), ("178m", 178.0), ("200c", 200.0 / Omz(z))):
        i = so_index(rho, Dl)
        if i is None: out["R" + lbl] = None; continue
        out["R" + lbl] = float(ds[i]); out["M" + lbl + "_hMsun"] = float(cm[i]); out["M" + lbl + "_Msun"] = float(cm[i] / hh)
    R200 = out.get("R200m")
    if R200:
        for f, nm in ((1.0, "R200"), (2.0, "2R200"), (3.0, "3R200")):
            m = (tier >= 1) & (d < f * R200); out["ncoarse_" + nm] = int(m.sum()); out["mcoarse_" + nm + "_hMsun"] = float(w[m].sum())
        out["ntier_in_R200"] = [int(((tier == j) & (d < R200)).sum()) for j in range(J)]
        out["min_dist_coarse_over_R200"] = float(d[tier >= 1].min() / R200)
        out["N_in_R200"] = int((d < R200).sum()); out["mass_frac_coarse_in_R200"] = float(w[(tier >= 1) & (d < R200)].sum() / max(w[d < R200].sum(), 1e-30))
    out["min_dist_coarse_kpc"] = float(d[tier >= 1].min() * 1e3)
    return out, dict(x=x, w=w, tier=tier, c=c, d=d, s=s, mem=mem, lab=lab, t0=t0, sz=sz, gp=gp)

full = sorted(glob.glob(os.path.join(rd, "snap_z*.h5")), reverse=True)
store = {}
for p in full:
    r = analyse_full(p)
    if isinstance(r, dict): res["snapshots"][os.path.basename(p)] = r; continue
    out, st = r; res["snapshots"][os.path.basename(p)] = out; store[os.path.basename(p)] = st
    print("%s z=%.2f: FoF main N=%d M=%.3e Msun (all FoF groups >=32: %d); R200m=%s M200m=%s Msun; coarse within R200/2R200: %s/%s; min coarse dist %.2f kpc/h (%.2f R200)" % (
          os.path.basename(p), out["z"], out["fof_N"], out["fof_M_Msun"], out["nfof"], ("%.3f kpc/h" % (out["R200m"] * 1e3)) if out.get("R200m") else None, ("%.3e" % out["M200m_Msun"]) if out.get("R200m") else None,
          out.get("ncoarse_R200"), out.get("ncoarse_2R200"), out["min_dist_coarse_kpc"], out.get("min_dist_coarse_over_R200", np.nan)))

# fine (tier-0 only) snapshots: mass history, collapse redshift of the finder patch
fine = sorted(glob.glob(os.path.join(rd, "fine_z*.h5")), reverse=True)
hist = []
tier0_ids = np.where(tier_i == 0)[0]
for p in sorted(set(fine), key=lambda q: -float(h5py.File(q, "r").attrs["z"])):
    with h5py.File(p, "r") as h:
        z = float(h.attrs["z"]); ids = np.array(h["ids"]); x = np.array(h["xrel"], dtype=np.float64)
        if "tier" in h:                                     # full snapshot: take tier 0
            m0 = np.array(h["tier"]) == 0; x = x[:, m0] if x.shape[0] == 3 else x[m0]; ids = ids[m0]
    if x.shape[0] == 3 and x.shape[1] != 3: x = x.T
    if x.shape[0] != len(ids): x = x.T
    lab, sz = fof(x, 0.2 * d0, minn=32)
    if len(sz) == 0: hist.append(dict(z=z, N=0)); continue
    pos_in = np.searchsorted(ids, patch) if False else None
    # location of patch particles: ids are sorted tier-0 ids == tier0_ids order; patch ids subset
    idx = {int(v): k for k, v in enumerate(ids)}
    kp = np.array([idx[int(i)] for i in patch if int(i) in idx])
    labp = lab[kp]; cnt = np.bincount(labp[labp >= 0], minlength=len(sz)); gp = int(np.argmax(cnt)) if cnt.max() > 0 else int(np.argmax(sz))
    mem = np.where(lab == gp)[0]; w = np.full(len(x), mp0)
    c, rs = shrinking_sphere(x[mem], w[mem], np.average(x[mem], axis=0), np.max(np.linalg.norm(x[mem] - np.average(x[mem], axis=0), axis=1)))
    # M200 from tier-0 particles (valid while uncontaminated; checked at the full snapshots)
    d = np.linalg.norm(x - c, axis=1); o = np.argsort(d); ds = d[o]; cm = np.arange(1, len(ds) + 1) * mp0; rho = cm / (4 / 3 * np.pi * np.maximum(ds, 1e-12) ** 3) / RHOM
    i = so_index(rho, 200.0); M200 = cm[i] if i is not None else np.nan; R200 = ds[i] if i is not None else np.nan
    # collapse of the finder patch: 50 % mass radius of the patch particles about their own centre
    xp = x[kp]; cp, _ = shrinking_sphere(xp, np.ones(len(xp)), np.median(xp, axis=0), 2 * np.max(np.linalg.norm(xp - np.median(xp, axis=0), axis=1)), frac=0.9, nmin=len(xp) // 4)
    dp = np.sort(np.linalg.norm(xp - cp, axis=1)); rh = dp[len(dp) // 2]; rho_h = 0.5 * len(dp) * mp0 / (4 / 3 * np.pi * rh ** 3) / RHOM
    hist.append(dict(z=z, N=int(sz[gp]), M_fof_Msun=float(sz[gp] * mp0 / hh), M200_Msun=float(M200 / hh), R200=float(R200), centre=c.tolist(), patch_rh=float(rh), patch_rho_h=float(rho_h), nfof=int(len(sz)), largest_N=int(sz.max())))
    print("fine z=%.2f: FoF main N=%d (largest %d) M_FoF=%.3e M200=%.3e  patch r_h=%.3f kpc/h  mean density inside r_h = %.1f rho_m" % (z, sz[gp], sz.max(), sz[gp] * mp0 / hh, M200 / hh, rh * 1e3, rho_h))
res["history"] = sorted(hist, key=lambda q: -q["z"])
# collapse redshift of the patch: first (highest) z at which the density inside the patch half-mass radius reaches 178 rho_m
zs = np.array([h["z"] for h in res["history"]]); rr = np.array([h.get("patch_rho_h", np.nan) for h in res["history"]])
zc = np.nan
for i in range(len(zs) - 1):
    if rr[i] < 178 <= rr[i + 1]: zc = float(np.interp(np.log(178), np.log([rr[i], rr[i + 1]]), [zs[i], zs[i + 1]])); break
res["z_collapse_patch_178"] = zc
Nf = np.array([h.get("N", 0) for h in res["history"]]); zf = zs[np.argmax(Nf >= 100)] if (Nf >= 100).any() else np.nan
res["z_first_fof_100"] = float(zf); res["z_first_fof_32"] = float(zs[np.argmax(Nf >= 32)]) if (Nf >= 32).any() else None
print("collapse z of the finder patch (half-mass density = 178 rho_m): %s ; first FoF >= 100 particles: %s" % (zc, zf))
json.dump(res, open(os.path.join(od, "p13c_analysis.json"), "w"), indent=1, default=float)
import pickle; pickle.dump({k: dict(c=v["c"]) for k, v in store.items()}, open(os.path.join(od, "centres.pkl"), "wb"))
