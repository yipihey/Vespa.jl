# P15: (1) force-resolution convergence of the z = zsel profile of the larger-R_f run: NDYN = 0 (finest cell 0.488 kpc/h) vs NDYN = 1 (0.244 kpc/h); (2) M_200m / R_200 / contamination of the larger-R_f run vs P14 B1 (NDYN = 2) and B2 (NDYN = 1)
# at z = 15, 12, 10 and the M_200m history; figure P15_compare.png.
#   python3 cmp15.py <p15 dir> <p14 dir> [zsel=10]
import sys, os, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P15, P14 = sys.argv[1:3]; zsel = int(sys.argv[3]) if len(sys.argv) > 3 else 10
N1 = json.load(open(P15 + "/analysis_N1/p14_analysis.json")); B1 = json.load(open(P14 + "/analysisB1/p14_analysis.json")); B2 = json.load(open(P14 + "/analysisB2/p14_analysis.json"))
out = {"snapshots": {}}
for z in (15, 12, 10):
    k = "snap_z%03d.h5" % z; row = {}
    for nm, A in (("P15_N1", N1), ("P14_B1", B1), ("P14_B2", B2)):
        a = A["snapshots"].get(k)
        if a and a.get("M200m_Msun"): row[nm] = dict(M200=a["M200m_Msun"], R200_kpc=a["R200m"] * 1e3, N200=a["N_in_R200"], ncoarse_R200=a.get("ncoarse_R200"), ncoarse_2R200=a.get("ncoarse_2R200"), ncoarse_3R200=a.get("ncoarse_3R200"), mind_coarse_R200=a.get("min_dist_coarse_over_R200"))
    if "P15_N1" in row:
        for ref in ("P14_B1", "P14_B2"):
            if ref in row: row["M200_ratio_N1_over_" + ref] = row["P15_N1"]["M200"] / row[ref]["M200"]
    out["snapshots"][z] = row
    print("z=%d" % z, json.dumps(row, default=float))
f0 = P15 + "/analysis_N0/profile_z%d.csv" % zsel
if os.path.exists(f0):
    a = np.loadtxt(P15 + "/analysis_N1/profile_z%d.csv" % zsel, delimiter=","); b = np.loadtxt(f0, delimiter=","); R200 = N1["snapshots"]["snap_z%03d.h5" % zsel]["R200m"]
    ra, rb = a[:, 0], b[:, 0]; j = [int(np.argmin(abs(np.log(rb / r)))) for r in ra]; ratio = b[j, 1] / a[:, 1]
    ok = np.abs(ratio - 1) <= 0.12; inr = ra <= 0.7 * R200; rc = None
    for i in range(len(ra)):
        if ok[i:][inr[i:]].all(): rc = ra[i]; break
    out["convergence"] = {"zsel": zsel, "R200_kpc": R200 * 1e3, "rconv_force_kpc": None if rc is None else rc * 1e3, "rconv_force_over_R200": None if rc is None else rc / R200,
                          "ratio_N0_over_N1_by_radius_kpc": {("%.3f" % (r * 1e3)): float(q) for r, q in zip(ra, ratio)}}
    if rc:
        for nm, (lo, hi) in (("conv-0.5R200", (rc, 0.5 * R200)), ("0.5-1R200", (0.5 * R200, R200))):
            for lab, Pp in (("N1", a), ("N0", b)):
                m = (Pp[:, 0] >= lo) & (Pp[:, 0] <= hi)
                if m.sum() >= 3: out["convergence"]["slope_%s_%s" % (nm, lab)] = float(-np.polyfit(np.log(Pp[m, 0]), np.log(Pp[m, 1]), 1, w=np.sqrt(Pp[m, 2]))[0])
    print("convergence NDYN=0 vs 1 at z=%d: agreement to 12%% for r in [%s, 0.7 R200], R200 = %.3f kpc/h" % (zsel, "none" if rc is None else "%.3f kpc/h = %.2f R200" % (rc * 1e3, rc / R200), R200 * 1e3))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].loglog(ra * 1e3, a[:, 1] * (ra / R200) ** 2, "ko-", label="NDYN=1 (0.244 kpc/h)"); ax[0].loglog(rb * 1e3, b[:, 1] * (rb / R200) ** 2, "bs-", label="NDYN=0 (0.488 kpc/h)")
    ax[0].axvline(0.244, color="k", ls=":"); ax[0].axvline(0.488, color="b", ls=":")
    if rc: ax[0].axvline(rc * 1e3, color="g", ls="--", label="agreement to 12%% above %.2f kpc/h" % (rc * 1e3))
    ax[0].set_xlabel("r [comoving kpc/h]"); ax[0].set_ylabel("rho/rho_m (r/R200)^2"); ax[0].legend(fontsize=8); ax[0].set_title("larger R_f: force-resolution test, z=%d" % zsel)
    ax[0].figure.tight_layout()
else:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6)); print("no NDYN=0 profile yet")
for nm, A, st in (("P15 N1 (R_f 4.68 R_L, NDYN 1)", N1, "ko-"), ("P14 B1 (3.6 R_L, NDYN 2)", B1, "r^--"), ("P14 B2 (3.6 R_L, NDYN 1)", B2, "gs--")):
    h = [(x["z"], x["M200_Msun"]) for x in A.get("history", []) if x.get("M200_Msun")]
    if h: ax[1].semilogy([x[0] for x in h], [x[1] for x in h], st, ms=3, label=nm)
ax[1].invert_xaxis(); ax[1].set_xlabel("z"); ax[1].set_ylabel("M_200m [Msun]"); ax[1].legend(fontsize=8); ax[1].set_title("M_200m history")
fig.savefig(P15 + "/analysis_N1/P15_compare.png", dpi=130, bbox_inches="tight"); json.dump(out, open(P15 + "/analysis_N1/p15_compare.json", "w"), indent=1, default=float)
