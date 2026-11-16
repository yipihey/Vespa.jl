# P14 extras: (1) force-resolution comparison NDYN=2 (B1, finest cell 0.122 kpc/h) vs NDYN=1 (B2, 0.244) of the density profile at z = zsel, (2) neighbours (FoF groups >= 500 tier-0 particles) at z = 15, 12, 10, (3) M200 ratio history.
#   ~/.local/share/anaconda3/bin/python3 extra14.py <p14 dir> <zsel=10>      (expects p14/analysisB1, p14/analysisB2 with p14_analysis.json + profile_z<zsel>.csv, p14/snapsB1)
import sys, os, json, numpy as np, h5py, tomllib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
root = sys.argv[1]; zsel = int(sys.argv[2]) if len(sys.argv) > 2 else 10
cfg = tomllib.load(open(os.path.join(root, "prep", "run.toml"), "rb")); d0 = cfg["dx_fine"]; RHOM = 2.77536627e11 * 0.3099; mp0 = RHOM * d0 ** 3; hh = 0.67742
a = np.loadtxt(os.path.join(root, "analysisB1", "profile_z%d.csv" % zsel), delimiter=","); b = np.loadtxt(os.path.join(root, "analysisB2", "profile_z%d.csv" % zsel), delimiter=",")
A = json.load(open(os.path.join(root, "analysisB1", "p14_analysis.json"))); B = json.load(open(os.path.join(root, "analysisB2", "p14_analysis.json")))
key = "snap_z%03d.h5" % zsel; R200 = A["snapshots"][key]["R200m"]
ra, rb = a[:, 0], b[:, 0]
j = [int(np.argmin(abs(np.log(rb / r)))) for r in ra]; ratio = b[j, 1] / a[:, 1]
ok = np.abs(ratio - 1) <= 0.12; rconv_force = None; inr = ra <= 0.7 * R200
for i in range(len(ra)):
    if ok[i:][inr[i:]].all(): rconv_force = ra[i]; break
out = {"zsel": zsel, "R200_kpc": R200 * 1e3, "rconv_force_kpc": None if rconv_force is None else rconv_force * 1e3}
if rconv_force:
    out["rconv_force_over_R200"] = rconv_force / R200
    for nm, (lo, hi) in (("conv-0.5R200", (rconv_force, 0.5 * R200)), ("0.5-1R200", (0.5 * R200, R200))):
        for lab, P in (("NDYN2", a), ("NDYN1", b)):
            m = (P[:, 0] >= lo) & (P[:, 0] <= hi)
            if m.sum() >= 3: out["slope_%s_%s" % (nm, lab)] = float(-np.polyfit(np.log(P[m, 0]), np.log(P[m, 1]), 1, w=np.sqrt(P[m, 2]))[0])
out["ratio_by_radius_kpc"] = {("%.3f" % (r * 1e3)): float(q) for r, q in zip(ra, ratio)}
print("force-resolution convergence at z=%d: agreement to 12%% for all %s <= r <= 0.7 R200: r_c = %s kpc/h (R200 = %.3f)" % (zsel, "r_c", None if rconv_force is None else "%.3f" % (rconv_force * 1e3), R200 * 1e3))
print(json.dumps({k: v for k, v in out.items() if k != "ratio_by_radius_kpc"}))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
ax[0].loglog(ra * 1e3, a[:, 1] * (ra / R200) ** 2, "ko-", label="NDYN=2 (finest cell 0.122 kpc/h)"); ax[0].loglog(rb * 1e3, b[:, 1] * (rb / R200) ** 2, "rs-", label="NDYN=1 (0.244 kpc/h)")
ax[0].axvline(0.122, color="k", ls=":"); ax[0].axvline(0.244, color="r", ls=":")
if rconv_force: ax[0].axvline(rconv_force * 1e3, color="g", ls="--", label="agreement to 12%% above %.2f kpc/h" % (rconv_force * 1e3))
ax[0].set_xlabel("r [comoving kpc/h]"); ax[0].set_ylabel("rho/rho_m (r/R200)^2"); ax[0].legend(fontsize=8); ax[0].set_title("force-resolution test, z=%d" % zsel)
zs = [h["z"] for h in A["history"] if h.get("M200_Msun")]; m2 = {round(h["z"], 3): h["M200_Msun"] for h in A["history"] if h.get("M200_Msun")}; m1 = {round(h["z"], 3): h["M200_Msun"] for h in B["history"] if h.get("M200_Msun")}
zz = sorted(set(m1) & set(m2), reverse=True); out["M200_ratio_NDYN1_over_NDYN2"] = {str(z): m1[z] / m2[z] for z in zz}
ax[1].plot(zz, [m1[z] / m2[z] for z in zz], "ko-"); ax[1].axhline(1, color="r", ls="--"); ax[1].invert_xaxis(); ax[1].set_xlabel("z"); ax[1].set_ylabel("M200(NDYN=1) / M200(NDYN=2)"); ax[1].set_ylim(0.8, 1.2)
fig.savefig(os.path.join(root, "analysisB1", "P14_convergence_z%d.png" % zsel), dpi=130, bbox_inches="tight"); plt.close(fig)
def fof(x, link, minn):
    t = cKDTree(x); cnt = t.query_ball_point(x, link, return_length=True, workers=16); sel = np.where(cnt >= 2)[0]
    ts = cKDTree(x[sel]); pr = ts.query_pairs(link, output_type="ndarray"); n = len(sel)
    nc, lab = connected_components(coo_matrix((np.ones(len(pr), dtype=np.int8), (pr[:, 0], pr[:, 1])), shape=(n, n)), directed=False)
    sz = np.bincount(lab); big = np.where(sz >= minn)[0]
    return [(sel[lab == g]) for g in big], sz[big]
nb = {}
for z in (15, 12, 10):
    k = "snap_z%03d.h5" % z
    if k not in A["snapshots"] or not A["snapshots"][k].get("centre"): continue
    with h5py.File(os.path.join(root, "snapsB1", k), "r") as h:
        x = np.array(h["xrel"], dtype=np.float64); tier = np.array(h["tier"])
    if x.shape[0] == 3 and x.shape[1] != 3: x = x.T
    t0 = np.where(tier == 0)[0]; x0 = x[t0]; c = np.array(A["snapshots"][k]["centre"])
    groups, sz = fof(x0, 0.2 * d0, 500); rows = []
    for g, n in zip(groups, sz):
        cg = x0[g].mean(0); rows.append((float(np.linalg.norm(cg - c) * 1e3), float(n * mp0 / hh), int(n)))
    rows.sort(); nb[z] = rows[:8]
    print("z=%d neighbours (FoF groups >= 500 tier-0 particles) [distance kpc/h comoving, mass Msun, N]:" % z, [(round(r[0], 1), "%.2e" % r[1], r[2]) for r in rows[:8]])
json.dump({"convergence": out, "neighbours": nb}, open(os.path.join(root, "analysisB1", "p14_extra.json"), "w"), indent=1)
