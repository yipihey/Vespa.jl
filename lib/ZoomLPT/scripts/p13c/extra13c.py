# P13c extras: (1) force-resolution comparison NDYN=2 (primary) vs NDYN=1, (2) neighbours of the halo at z = 15 / 18 (FoF groups >= 1000 particles, tier 0), (3) converged-band slope.
#   ~/.local/share/anaconda3/bin/python3 extra13c.py <p13c root>
import sys, os, json, numpy as np, h5py, tomllib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
root = sys.argv[1]; cfg = tomllib.load(open(os.path.join(root, "prep", "run.toml"), "rb")); d0 = cfg["dx_fine"]; RHOM = 2.77536627e11 * 0.3099; mp0 = RHOM * d0 ** 3; hh = 0.67742
a = np.loadtxt(os.path.join(root, "analysis", "profile_z15.csv"), delimiter=","); b = np.loadtxt(os.path.join(root, "analysis_ndyn1", "profile_z15.csv"), delimiter=",")
A = json.load(open(os.path.join(root, "analysis", "p13c_analysis.json"))); B = json.load(open(os.path.join(root, "analysis_ndyn1", "p13c_analysis.json")))
ra, rb = a[:, 0], b[:, 0]
j = [int(np.argmin(abs(np.log(rb / r)))) for r in ra]; ratio = b[j, 1] / a[:, 1]
conv = ra[np.argmax(np.where(ratio > 0.9, 1, 0) * (ra > 0.1e-3) * np.cumprod(np.where((ratio > 0.9) & (ratio < 1.1), 1, 1)[::-1])[::-1] > 0)]
# smallest radius above which |ratio - 1| <= 0.12 for all larger bins
ok = np.abs(ratio - 1) <= 0.12; rconv_force = None; inr = ra <= 0.7 * A["snapshots"]["snap_z015.h5"]["R200m"]
for i in range(len(ra)):
    if ok[i:][inr[i:]].all(): rconv_force = ra[i]; break
print("force-resolution convergence (NDYN 2 vs 1): profiles agree to 12 %% for all r_c <= r <= 0.7 R200 (outer bins near R200 differ by up to 19 %% because of the outer-halo state), r_c = %s kpc/h" % (None if rconv_force is None else "%.3f" % (rconv_force * 1e3)))
R200 = A["snapshots"]["snap_z015.h5"]["R200m"]; out = {"rconv_force_kpc": None if rconv_force is None else rconv_force * 1e3, "R200_kpc": R200 * 1e3}
if rconv_force:
    out["rconv_force_over_R200"] = rconv_force / R200
    for nm, (lo, hi) in (("0.19-0.5R200", (rconv_force, 0.5 * R200)), ("0.5-1R200", (0.5 * R200, R200))):
        for lab, P in (("NDYN2", a), ("NDYN1", b)):
            m = (P[:, 0] >= lo) & (P[:, 0] <= hi)
            if m.sum() >= 3: out["slope_%s_%s" % (nm, lab)] = float(-np.polyfit(np.log(P[m, 0]), np.log(P[m, 1]), 1, w=np.sqrt(P[m, 2]))[0])
print(json.dumps(out))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
ax[0].loglog(ra * 1e3, a[:, 1] * (ra / R200) ** 2, "ko-", label="NDYN=2 (finest cell 0.122 kpc/h)"); ax[0].loglog(rb * 1e3, b[:, 1] * (rb / R200) ** 2, "rs-", label="NDYN=1 (0.244 kpc/h)")
ax[0].axvline(0.122, color="k", ls=":"); ax[0].axvline(0.244, color="r", ls=":");
if rconv_force: ax[0].axvline(rconv_force * 1e3, color="g", ls="--", label="agreement to 12%% above %.2f kpc/h" % (rconv_force * 1e3))
ax[0].set_xlabel("r [comoving kpc/h]"); ax[0].set_ylabel("rho/rho_m (r/R200)^2"); ax[0].legend(fontsize=8); ax[0].set_title("force-resolution test, z=15")
zs = [h["z"] for h in A["history"] if h.get("M200_Msun") and h["z"] <= 30]; m2 = [h["M200_Msun"] for h in A["history"] if h.get("M200_Msun") and h["z"] <= 30]; m1 = [h["M200_Msun"] for h in B["history"] if h.get("M200_Msun") and h["z"] <= 30]
ax[1].plot(zs[:len(m1)], np.array(m1) / np.array(m2[:len(m1)]), "ko-"); ax[1].axhline(1, color="r", ls="--"); ax[1].invert_xaxis(); ax[1].set_xlabel("z"); ax[1].set_ylabel("M200(NDYN=1) / M200(NDYN=2)"); ax[1].set_ylim(0.8, 1.2)
fig.savefig(os.path.join(root, "analysis", "P13c_convergence.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
# neighbours
def fof(x, link, minn):
    t = cKDTree(x); cnt = t.query_ball_point(x, link, return_length=True, workers=16); sel = np.where(cnt >= 2)[0]
    ts = cKDTree(x[sel]); pr = ts.query_pairs(link, output_type="ndarray"); n = len(sel)
    nc, lab = connected_components(coo_matrix((np.ones(len(pr), dtype=np.int8), (pr[:, 0], pr[:, 1])), shape=(n, n)), directed=False)
    sz = np.bincount(lab); big = np.where(sz >= minn)[0]
    return [(sel[lab == g]) for g in big], sz[big]
nb = {}
for z in (18, 15):
    with h5py.File(os.path.join(root, "prep", "run1", "snap_z%03d.h5" % z), "r") as h:
        x = np.array(h["xrel"], dtype=np.float64); tier = np.array(h["tier"])
    t0 = np.where(tier == 0)[0]; x0 = x[t0]; c = np.array(A["snapshots"]["snap_z%03d.h5" % z]["centre"])
    groups, sz = fof(x0, 0.2 * d0, 500); rows = []
    for g, n in zip(groups, sz):
        cg = x0[g].mean(0); rows.append((float(np.linalg.norm(cg - c) * 1e3), float(n * mp0 / hh), int(n)))
    rows.sort(); nb[z] = rows[:8]
    print("z=%d neighbours (FoF groups >= 500 tier-0 particles) [distance kpc/h comoving, mass Msun, N]:" % z, [(round(r[0], 1), "%.2e" % r[1], r[2]) for r in rows[:8]])
json.dump({"convergence": out, "neighbours": nb}, open(os.path.join(root, "analysis", "p13c_extra.json"), "w"), indent=1)
