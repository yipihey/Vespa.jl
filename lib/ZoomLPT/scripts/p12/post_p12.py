# P12 post-processing: tide at several radii + correct ZA collapse redshifts, dense-structure geometry, sheet/tide orientation, proposed production fine regions with particle counts.
#   python3 post_p12.py <run1 dir> <analysis dir> [layouts.csv]
import sys, os, json, h5py, tomllib, numpy as np
wd, an = sys.argv[1], sys.argv[2]; lay = sys.argv[3] if len(sys.argv) > 3 else None
cfg = tomllib.load(open(os.path.join(wd, "run.toml"), "rb")); RL = cfg["R_L"]; L = 1024.0; Om = cfg["Omega_m"]; RHO = 2.77536627e11 * Om
A = json.load(open(os.path.join(an, "p12_analysis.json"))); obj = A["objects"]
dg = np.genfromtxt(os.path.join(wd, "dgrowth.csv"), delimiter=",", names=True); zg, Dg = dg["z"], dg["D_over_Dstart"]     # z descending, D ascending
def z_of_D(D): return float(np.interp(D, Dg, zg)) if D <= Dg[-1] and D >= Dg[0] else (float("nan") if D < Dg[0] else float("nan"))
with h5py.File(os.path.join(wd, "ics.h5"), "r") as h:
    qi = np.array(h["qrel"]); xi = np.array(h["xrel"]); Vi = np.array(h["V"]); xc0 = np.array(h.attrs["x_c0_rel"]); QREF = np.array(h.attrs["q_ref"])
QC = np.array(cfg["target_centre"]) - QREF; qi = qi - QC
psi = xc0[None, :] + xi - qi
out = {"tide": {}}
for rad in (1.5, 3, 6, 10, 30, 100, 200):
    m = np.linalg.norm(qi, axis=1) < rad * RL
    if m.sum() < 30: continue
    Am = np.hstack([qi[m], np.ones((m.sum(), 1))]); W = np.sqrt(Vi[m])[:, None]
    coef = np.linalg.lstsq(Am * W, psi[m] * W, rcond=None)[0]; G = coef[:3].T; Gs = 0.5 * (G + G.T)
    mu, ev = np.linalg.eigh(-Gs); mu = mu[::-1]; ev = ev[:, ::-1]
    out["tide"][rad] = dict(n=int(m.sum()), mu=mu.tolist(), dirs=ev.T.tolist(), trace=float(mu.sum()), z_ZA=[z_of_D(1 / x) if x > 0 else None for x in mu], z_sph_collapse=z_of_D(1.686 / mu.sum()) if mu.sum() > 0 else None)
    print("tide r<=%.1f R_L (n=%d): mu = %s  trace %.4f  ZA collapse z per axis %s ; spherical (delta_c=1.686 on the trace) z = %s" % (rad, m.sum(), np.round(mu, 4), mu.sum(), np.round([z_of_D(1 / x) for x in mu if x > 0], 1), out["tide"][rad]["z_sph_collapse"]))
# dense-structure geometry from the snapshots: mass in cells with rho > thr (0.5 R_L histogram, +-60 R_L about the peak)
out["dense"] = {}
for zz in (35, 30, 28):
    with h5py.File(os.path.join(wd, "prim", "snap_z%03d.h5" % zz), "r") as h:
        x = np.array(h["xrel"], dtype=np.float64); V = np.array(h["V"])
    c = np.array(obj[str(zz)]["centre_RL"]) * RL; half = 60 * RL
    m = (np.abs(x - c) < half).all(axis=1); p = x[m] - c; v = V[m]
    hb = 0.5 * RL; nb = 240; ix = np.floor((p + half) / hb).astype(int); ok = ((ix >= 0) & (ix < nb)).all(axis=1); ix = ix[ok]; p = p[ok]; v = v[ok]
    flat = (ix[:, 0] * nb + ix[:, 1]) * nb + ix[:, 2]; grid = np.bincount(flat, weights=v, minlength=nb ** 3) / hb ** 3
    dens = grid[flat]
    res = {}
    for thr in (30, 100, 300, 1000):
        s = dens > thr
        if s.sum() < 100: continue
        cc = np.average(p[s], axis=0, weights=v[s]); d = p[s] - cc; I = (d * v[s, None]).T @ d / v[s].sum(); ev, evec = np.linalg.eigh(I)
        res[thr] = dict(mass_RL3=float(v[s].sum() / RL ** 3), mass_Msun_h=float(v[s].sum() * RHO), axes_RL=(np.sqrt(ev[::-1]) / RL).tolist(), dirs=evec[:, ::-1].T.tolist(), n=int(s.sum()))
    out["dense"][zz] = res
    print("z=%d dense-structure inertia axes [R_L] (rho>thr): %s" % (zz, {t: np.round(r["axes_RL"], 1).tolist() for t, r in res.items()}))
# Lagrangian fractions: of the particles / mass within 10 R_L (and 1 R_L) of the density peak at z, the fraction with |q - q_c| < R
out["lagfrac"] = {}
Rl = (9, 18, 36, 72, 115, 150, 200, 300, 400, 530)
for zz in (35, 30, 28):
    with h5py.File(os.path.join(wd, "prim", "snap_z%03d.h5" % zz), "r") as h:
        x = np.array(h["xrel"], dtype=np.float64); q = np.array(h["qrel"], dtype=np.float64) - QC; V = np.array(h["V"]); tier = np.array(h["tier"])
    c = np.array(obj[str(zz)]["centre_RL"]) * RL; r = np.linalg.norm(x - c, axis=1); qn = np.linalg.norm(q, axis=1) / RL
    rec = {}
    for ra in (1, 3, 10):
        m = r < ra * RL; w = V[m]
        rec[ra] = dict(count_frac=[float((qn[m] < R).mean()) for R in Rl], mass_frac=[float(w[qn[m] < R].sum() / w.sum()) for R in Rl], tier0_mass_frac=float(w[tier[m] == 0].sum() / w.sum()))
    # and the converse: the fraction of the fine tier (R_f = 115 R_L) mass that ends within 10 R_L of the peak
    f0 = tier == 0; rec["tier0_in_10RL_frac"] = float((r[f0] < 10 * RL).mean()); rec["tier0_in_30RL_frac"] = float((r[f0] < 30 * RL).mean()); rec["tier0_in_100RL_frac"] = float((r[f0] < 100 * RL).mean())
    out["lagfrac"][zz] = rec
    print("z=%d: fraction of the mass within 10 R_L of the peak with |q| < %s R_L: %s ; tier-0 particles ending within 10/30/100 R_L: %.2f/%.2f/%.2f" % (zz, Rl, np.round(rec[10]["mass_frac"], 2).tolist(), rec["tier0_in_10RL_frac"], rec["tier0_in_30RL_frac"], rec["tier0_in_100RL_frac"]))
# orientation: normal of the dense structure (shortest axis) vs tide eigenvectors (radius 100 and 3 R_L); also the FoF-group pancake normal
out["orient"] = {}
for zz in (35, 30, 28):
    d = out["dense"][zz]; thr = 100 if 100 in d else max(d); nrm = np.array(d[thr]["dirs"])[2]; lng = np.array(d[thr]["dirs"])[0]
    gn = np.array(obj[str(zz)]["main_group"]["dirs"])[2]
    o = {}
    for rad in (3, 10, 100):
        E = np.array(out["tide"][rad]["dirs"]); o[rad] = dict(dense_normal=[abs(float(nrm @ E[k])) for k in range(3)], group_normal=[abs(float(gn @ E[k])) for k in range(3)], dense_long=[abs(float(lng @ E[k])) for k in range(3)])
    out["orient"][zz] = o
    print("z=%d |cos(angle)| of sheet normal (rho>%d) with tide eigvecs (e1 = most collapsing): r100 %s ; r10 %s ; r3 %s ; FoF-group normal vs r100 %s" % (zz, thr, np.round(o[100]["dense_normal"], 2), np.round(o[10]["dense_normal"], 2), np.round(o[3]["dense_normal"], 2), np.round(o[100]["group_normal"], 2)))
# Lagrangian ellipsoid orientation vs tide
for zz in (28,):
    for k, a in obj[str(zz)]["apertures"].items():
        D = np.array(a["ell_dirs"]); E = np.array(out["tide"][100]["dirs"])
        print("z=28 r<=%s R_L: Lagrangian bounding ellipsoid axes %s R_L ; |cos| with tide(100) eigvecs:\n%s" % (k, np.round(a["ell_axes_RL"], 0), np.round(np.abs(D @ E.T), 2)))
# ------------------------------------------------------------ production regions
nreq = (2, 4, 8, 20); Lrl = L / (RL / 1.0)       # box in R_L units (in Mpc/h: L / R_L)
Lrl = L / RL
def nact(n): lm = int(np.ceil(np.log2(Lrl * n - 1e-9))); return lm, 2.0 ** lm / Lrl
BUF = 1.2
regions = []
for zz in (28, 30, 35):
    for k in ("3", "10"):
        a = obj[str(zz)]["apertures"][k]
        pc, pm = a["q_abs_pct_count"], a["q_abs_pct_mass"]
        ell = np.array(a["ell_axes_RL"])
        regions.append(dict(z=zz, aperture=k, n_part=a["n"], R99_count=pc[2], R100_count=pc[3], R90_mass=pm[1], R99_mass=pm[2], R100_mass=pm[3], ell_axes=ell.tolist(), ell_V=4 * np.pi / 3 * np.prod(ell), hull_V=a["hull_volume_RL3_with_cells"]))
out["regions"] = regions
prim = [r for r in regions if r["z"] == 28 and r["aperture"] == "10"][0]
# union over the three outputs of the r<=10 R_L apertures is represented by the largest (max over z) of each statistic
mx = lambda key: max(r[key] for r in regions if r["aperture"] == "10")
cands = {"sphere_R99_count (z=28, r<=10)": (prim["R99_count"] * BUF, "sphere"), "sphere_R100_count": (prim["R100_count"] * BUF, "sphere"), "sphere_R99_mass": (prim["R99_mass"] * BUF, "sphere"), "sphere_R100_mass": (prim["R100_mass"] * BUF, "sphere"),
         "ellipsoid (MVEE incl. cells, max over z)": (None, "ell"), "convex hull (max over z)": (None, "hull")}
tab = []
for name, (R, kind) in cands.items():
    if kind == "sphere": V = 4 * np.pi / 3 * R ** 3; Re = R
    elif kind == "ell": V = BUF ** 3 * mx("ell_V"); ax = max(np.array(r["ell_axes"]).max() for r in regions if r["aperture"] == "10") * BUF; Re = ax
    else: V = BUF ** 3 * mx("hull_V"); Re = max(np.array(r["ell_axes"]).max() for r in regions if r["aperture"] == "10") * BUF * 1.0
    row = dict(name=name, V_RL3=float(V), R_enclosing=float(Re))
    for n in nreq:
        lm, na = nact(n); row["N_fine_%d" % n] = float(V * na ** 3); row["lmax_%d" % n] = lm; row["n_actual_%d" % n] = na
    tab.append(row)
out["production"] = tab
for r in tab:
    print("%-42s V = %.3e R_L^3  R_enc = %.0f R_L : " % (r["name"], r["V_RL3"], r["R_enclosing"]) + "  ".join("n=%d(l%d,%.2f/R_L): %.2e" % (n, r["lmax_%d" % n], r["n_actual_%d" % n], r["N_fine_%d" % n]) for n in nreq))
json.dump(out, open(os.path.join(an, "p12_post.json"), "w"), indent=1, default=float)
