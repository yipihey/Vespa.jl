# P15 N2: Lagrangian reach of the particles inside R_200 / 2 R_200 / 3 R_200 of the halo at z = 10 in the larger-R_f run, relative to R_f; and which tier >= 1 particles are nearest.
#   python3 check15.py <prep dir> <run dir> <analysis json> [z=10]
import numpy as np, h5py, json, tomllib, sys
P, R, J = sys.argv[1:4]; z = int(sys.argv[4]) if len(sys.argv) > 4 else 10
cfg = tomllib.load(open(P + "/run.toml", "rb")); RL = cfg["R_L"]; Rf = cfg["R_f"]
ics = h5py.File(P + "/ics.h5", "r"); qi = np.array(ics["qrel"], dtype=np.float64); QC = np.array(cfg["target_centre"]) - np.array(ics.attrs["q_ref"])
tier = np.array(h5py.File(cfg["tiers"], "r")["tier"]); rq = np.linalg.norm(qi - QC, axis=1)
a = json.load(open(J))["snapshots"]["snap_z%03d.h5" % z]; c = np.array(a["centre"]); R200 = a["R200m"]
h = h5py.File(R + "/snap_z%03d.h5" % z, "r"); x = np.array(h["xrel"], dtype=np.float64); d = np.linalg.norm(x - c, axis=1)
print("R_f = %.3f kpc/h = %.3f R_L ; R_200 = %.3f kpc/h" % (Rf * 1e3, Rf / RL, R200 * 1e3))
for f in (1, 2, 3):
    m = d < f * R200; print("within %d R200: N=%d, max |q|/R_f = %.3f (%.3f R_L), 99.9%% %.3f R_f, tier>=1: %d" % (f, m.sum(), rq[m].max() / Rf, rq[m].max() / RL, np.percentile(rq[m], 99.9) / Rf, (tier[m] >= 1).sum()))
co = tier >= 1; print("nearest tier>=1 particle: %.3f R200 ; tier>=1 |q|_min = %.3f R_L = %.3f R_f" % (d[co].min() / R200, rq[co].min() / RL, rq[co].min() / Rf))
m3 = (tier >= 1) & (d < 3 * R200); print("tier>=1 within 3 R200: %d, their |q|: min %.3f R_f, median %.3f R_f" % (m3.sum(), rq[m3].min() / Rf if m3.any() else np.nan, np.median(rq[m3]) / Rf if m3.any() else np.nan))
