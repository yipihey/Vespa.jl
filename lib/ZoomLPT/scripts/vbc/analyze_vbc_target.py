"""v_bc over the P16 target Lagrangian region.  python3 analyze_vbc_target.py  (reads deepzoom/vbc/vbc_patch_z{1000,200}_L20.h5 and p16 snap_Mcross.h5)."""
import h5py, numpy as np, json
from scipy.ndimage import map_coordinates
from scipy.special import erf
R = "/zpool/nvme/data/tabel_scratch/deepzoom/"; QC = np.array([14432.3388671875, 2691.4873046875, 364.5009765625])
RL, RF, RT = 0.012623640761905568, 0.0328247, 0.3484124850285937
f = h5py.File(R + "p16/prep/runA/snap_Mcross.h5"); V = f["V"][:]; xr = f["xrel"][:].astype(float); q = f["qrel"][:].astype(float); tier = f["tier"][:]
R200 = float(f["R200_hMpc"][()]) if "R200_hMpc" in f else 2.1168e-3
t0 = tier == 0; c = np.median(xr[t0], axis=0)
for r in (0.05, 0.02, 0.01, 0.005):
    s0 = t0 & (np.linalg.norm(xr - c, axis=1) < r); c = np.average(xr[s0], axis=0, weights=V[s0])
for _ in range(30):
    m = np.linalg.norm(xr - c, axis=1) < 3 * R200; c = np.average(xr[m], axis=0, weights=V[m])
mem = np.linalg.norm(xr - c, axis=1) < R200; w = V[mem]; qm = q[mem]
print("members", mem.sum(), "R200", R200, "|q|/RL p50,p99,max", np.percentile(np.linalg.norm(qm, axis=1) / RL, [50, 99, 100]).round(2))
qb = np.average(qm, axis=0, weights=w); I = np.cov((qm - qb).T, aweights=w); ev, evec = np.linalg.eigh(I); ax = evec[:, ::-1].T; sig_ax = np.sqrt(ev[::-1])
print("Lagrangian axes sqrt(eig)/RL", (sig_ax / RL).round(2), " b/a c/a", (sig_ax[1] / sig_ax[0]).round(3), (sig_ax[2] / sig_ax[0]).round(3), "centroid q/RL", (qb / RL).round(2))
def ang(a, b):
    cs = a @ b / np.linalg.norm(a) / np.linalg.norm(b); return float(np.degrees(np.arccos(np.clip(abs(cs), 0, 1)))), float(np.degrees(np.arccos(np.clip(cs, -1, 1))))
def mid(a): return a[tuple(s // 2 for s in a.shape[:3])]
def sphere_stats(vbc, org, dx, rad):
    g = np.indices(vbc.shape[:3]).reshape(3, -1).T * dx + org; s = np.linalg.norm(g - QC, axis=1) < rad
    v = vbc.reshape(-1, 3)[s]; return v.mean(0), v
def msg(z):
    out = {}
    h = h5py.File(R + f"vbc/vbc_patch_z{z}_L20.h5"); vc = h["vc"][:].T; vb = h["vb"][:].T; org = h["origin"][:]; dx = float(h["dx"][()])
    vbc = vb - vc; sig = float(h["sigma_bc_class"][()]); out["sigma_bc_class"] = sig; out["dx_kpc"] = dx * 1e3; out["sigma8cal"] = float(h["sigma8cal"][()])
    pts = (qm + QC - org) / dx
    smp = np.stack([map_coordinates(vbc[..., d], pts.T, order=1, mode="nearest") for d in range(3)], 1)
    mv = np.average(smp, axis=0, weights=w); out["members_mean"] = mv.tolist(); out["members_mag"] = float(np.linalg.norm(mv)); out["members_dir"] = (mv / np.linalg.norm(mv)).tolist()
    out["members_rms_vec_diff"] = float(np.sqrt(np.average(((smp - mv) ** 2).sum(1), weights=w)))
    cosang = smp @ mv / np.linalg.norm(smp, axis=1) / np.linalg.norm(mv); an = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    out["members_angle_max_deg"] = float(an.max()); out["members_angle_rms_deg"] = float(np.sqrt(np.average(an ** 2, weights=w)))
    for nm, rad in (("RL", RL), ("Rf", RF), ("RT", RT)):
        m, v = sphere_stats(vbc, org, dx, rad); a = (v @ m / np.linalg.norm(v, axis=1) / np.linalg.norm(m)).clip(-1, 1)
        out[nm] = dict(mean=m.tolist(), mag=float(np.linalg.norm(m)), rms_vec=float(np.sqrt(((v - m) ** 2).sum(1).mean())), ang_max_deg=float(np.degrees(np.arccos(a.min()))), ncell=int(len(v)))
    x = out["members_mag"] / (sig / np.sqrt(3)); out["v_over_sigma3D"] = out["members_mag"] / sig; out["x_over_sigma1D"] = float(x)
    out["maxwell_cdf"] = float(erf(x / np.sqrt(2)) - np.sqrt(2 / np.pi) * x * np.exp(-x ** 2 / 2))
    Vc, Vb = mid(vc), mid(vb); out["V_c_frame_bulk"] = Vc.tolist(); out["V_b"] = Vb.tolist()
    out["angle_to_axes_deg(a,b,c)"] = [ang(mv, ax[i])[0] for i in range(3)]; out["angle_to_Vc_deg"] = ang(mv, Vc)[1]; out["angle_to_Vb_deg"] = ang(mv, Vb)[1]
    return out
res = {z: msg(z) for z in (1000, 200)}
a, b = res[1000], res[200]
sc = np.array(a["members_mean"]) * (201 / 1001)
res["scaled_1_over_a"] = dict(vec=sc.tolist(), mag=float(np.linalg.norm(sc)), ratio_direct_over_scaled=b["members_mag"] / float(np.linalg.norm(sc)), angle_deg=ang(sc, np.array(b["members_mean"]))[1])
mp = np.linalg.norm(a["members_mean"]) * (b["sigma_bc_class"] / a["sigma_bc_class"]); res["scaled_by_CLASS_sigma_ratio"] = dict(mag=float(mp), ratio_direct_over_scaled=b["members_mag"] / float(mp))
res["halo"] = dict(centre_xrel=c.tolist(), N=int(mem.sum()), axes_sqrt_eig_over_RL=(sig_ax / RL).tolist(), axes=ax.tolist())
json.dump(res, open(R + "vbc/vbc_target.json", "w"), indent=1); print(json.dumps(res, indent=1))
