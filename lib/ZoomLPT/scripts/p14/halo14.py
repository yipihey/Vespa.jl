# P13c halo analysis part 2: density profile, slope, Power et al. (2003) radius, NFW / Einasto fits, shape, environment, Lagrangian region (predicted vs actual), figures.
#   ~/.local/share/anaconda3/bin/python3 halo13c.py <prepdir (run.toml, ics.h5)> <rundir (snap_z*.h5)> <analysis dir (p14_analysis.json)> <p13c data dir (target13c.toml, infall13c.h5)> [zsel=15]
import sys, os, json, glob, tomllib, numpy as np, h5py
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.optimize import least_squares
wd, rd, od, dd = sys.argv[1:5]; zsel = int(sys.argv[5]) if len(sys.argv) > 5 else 10
cfg = tomllib.load(open(os.path.join(wd, "run.toml"), "rb")); RL = cfg["R_L"]; Om = 0.3099; hh = 0.67742; RHOM = 2.77536627e11 * Om; d0 = cfg["dx_fine"]; mp0 = RHOM * d0 ** 3
A = json.load(open(os.path.join(od, "p14_analysis.json"))); tg = tomllib.load(open(os.path.join(dd, "target13c.toml"), "rb"))
def Omz(z):
    Or = 4.18e-5 / hh ** 2 * 1.6925; return Om * (1 + z) ** 3 / (Om * (1 + z) ** 3 + Or * (1 + z) ** 4 + 1 - Om - Or)
def snap(z):
    p = os.path.join(rd, "snap_z%03d.h5" % z)
    with h5py.File(p, "r") as h: return dict(z=float(h.attrs["z"]), x=np.array(h["xrel"], dtype=np.float64), V=np.array(h["V"]), tier=np.array(h["tier"]), q=np.array(h["qrel"], dtype=np.float64), ids=np.array(h["ids"]))
out = {}
def nfw(r, rs, rhos): x = r / rs; return rhos / (x * (1 + x) ** 2)
def ein(r, r2, rho2, al): x = r / r2; return rho2 * np.exp(-2 / al * (x ** al - 1))
# ---------------------------------------------------------------- profile at the selected snapshot (and the others for the history of r_conv)
def profile(S, c, R200, nb=28, rmin_f=0.03, rmax_f=3.0):
    d = np.linalg.norm(S["x"] - c, axis=1); w = S["V"] * RHOM
    edges = np.geomspace(rmin_f * R200, rmax_f * R200, nb + 1); rc = np.sqrt(edges[1:] * edges[:-1])
    m, _ = np.histogram(d, edges, weights=w); n, _ = np.histogram(d, edges)
    vol = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3); rho = m / vol / RHOM
    o = np.argsort(d); cm = np.cumsum(w[o]); ds = d[o]
    Menc = np.interp(rc, ds, cm); Nenc = np.interp(rc, ds, np.arange(1, len(ds) + 1)); Nenc_tier0 = None
    return dict(r=rc, rho=rho, n=n, Menc=Menc, Nenc=Nenc, edges=edges)
def power_kappa(P, z):
    Delta = P["Menc"] / (4 / 3 * np.pi * P["r"] ** 3) / RHOM; rc_ratio = Delta * Omz(z)             # mean enclosed density / rho_crit(z)
    N = P["Nenc"]; return np.sqrt(200) / 8 * N / np.log(np.maximum(N, 2)) * rc_ratio ** -0.5
res = {}
for z in (30, 25, 20, 18, 17, 16, 15, 14, 13, 12, 11, 10):
    key = "snap_z%03d.h5" % z
    if key not in A["snapshots"] or A["snapshots"][key].get("R200m") is None: continue
    a = A["snapshots"][key]; S = snap(z); c = np.array(a["centre"]); R200 = a["R200m"]
    P = profile(S, c, R200); kap = power_kappa(P, S["z"])
    ok = np.where(kap >= 0.6)[0]; rconv = P["r"][ok[0]] if len(ok) else np.nan
    res[z] = dict(R200=R200, M200=a["M200m_Msun"], rconv=float(rconv), rconv_over_R200=float(rconv / R200), N200=int(a["N_in_R200"]))
    print("z=%d: R200 %.3f kpc/h (comoving), M200 %.3e Msun, N200 %d, Power r_conv %.3f kpc/h = %.3f R200" % (z, R200 * 1e3, a["M200m_Msun"], a["N_in_R200"], rconv * 1e3, rconv / R200))
out["power"] = res
z = zsel; a = A["snapshots"]["snap_z%03d.h5" % z]; S = snap(z); c = np.array(a["centre"]); R200 = a["R200m"]
P = profile(S, c, R200, nb=36); kap = power_kappa(P, S["z"]); ok = np.where(kap >= 0.6)[0]; rconv = P["r"][ok[0]] if len(ok) else np.nan
# softening / force resolution of the run: finest AMR cell (tier-0 resolved level + NDYN dynamic levels)
try:
    sm = tomllib.load(open(os.path.join(rd, "summary.toml"), "rb")); ndyn = sm.get("ndyn", 2); lstat = sm.get("lstat", 4)
except Exception: ndyn, lstat = 2, 4
hfin = cfg["h_top"] / 2.0 ** (lstat + ndyn)
sel = (P["n"] >= 10) & (P["r"] >= rconv if np.isfinite(rconv) else True) & (P["r"] <= 1.0 * R200)
# fit NFW and Einasto in [r_conv, R200] to ln rho with Poisson errors
rr = P["r"][sel]; yy = np.log(P["rho"][sel]); ee = 1 / np.sqrt(P["n"][sel])
def fit(model, p0, lo, hi):
    f = lambda p: (np.log(model(rr, *p)) - yy) / ee
    s = least_squares(f, p0, bounds=(lo, hi)); chi2 = float(np.sum(s.fun ** 2)); return s.x, chi2, len(rr) - len(p0)
fits = {}
if sel.sum() >= 5:
    pn, c2n, dofn = fit(nfw, [0.2 * R200, 2e3], [1e-3 * R200, 1], [5 * R200, 1e8]); fits["nfw"] = dict(rs=float(pn[0]), rhos=float(pn[1]), c=float(R200 / pn[0]), chi2=c2n, dof=dofn)
    pe, c2e, dofe = fit(ein, [0.2 * R200, 2e3, 0.17], [1e-3 * R200, 1, 0.05], [5 * R200, 1e8, 1.0]); fits["einasto"] = dict(r2=float(pe[0]), rho2=float(pe[1]), alpha=float(pe[2]), c=float(R200 / pe[0]), chi2=c2e, dof=dofe)
    pe2, c2e2, dofe2 = fit(lambda r, r2, rho2: ein(r, r2, rho2, 0.17), [0.2 * R200, 2e3], [1e-3 * R200, 1], [5 * R200, 1e8]); fits["einasto_a0.17"] = dict(r2=float(pe2[0]), rho2=float(pe2[1]), c=float(R200 / pe2[0]), chi2=c2e2, dof=dofe2)
out["fits"] = fits; out["fit_range_kpc"] = [float(rr[0] * 1e3), float(rr[-1] * 1e3)] if sel.sum() else None
# local slopes
lr = np.log(P["r"]); lrho = np.log(np.maximum(P["rho"], 1e-30)); slope = -np.gradient(lrho, lr)
band = (P["r"] >= rconv) & (P["r"] <= 0.1 * R200)
if band.sum() >= 3:
    cf = np.polyfit(lr[band], lrho[band], 1, w=np.sqrt(P["n"][band])); out["slope_rconv_to_0.1R200"] = float(-cf[0])
band2 = (P["r"] >= rconv) & (P["r"] <= 0.3 * R200)
if band2.sum() >= 3: out["slope_rconv_to_0.3R200"] = float(-np.polyfit(lr[band2], lrho[band2], 1, w=np.sqrt(P["n"][band2]))[0])
r_res = max(rconv, 2.5 * hfin) if np.isfinite(rconv) else 2.5 * hfin
out["r_conv"] = float(rconv); out["h_finest_cell"] = float(hfin); out["r_resolved"] = float(r_res)
for nm, lo, hi in (("slope_resolved_to_0.5R200", r_res, 0.5 * R200), ("slope_resolved_to_0.25R200", r_res, 0.25 * R200), ("slope_0.5_to_1R200", 0.5 * R200, R200)):
    b_ = (P["r"] >= lo) & (P["r"] <= hi)
    if b_.sum() >= 3: out[nm] = float(-np.polyfit(lr[b_], lrho[b_], 1, w=np.sqrt(P["n"][b_]))[0])
np.savetxt(os.path.join(od, "profile_z%d.csv" % z), np.column_stack([P["r"], P["rho"], P["n"], P["Menc"], P["Nenc"], kap, slope]), header="r_hMpc rho_over_rhom n Menc_hMsun Nenc kappa_power slope", delimiter=",")
print("resolved radius max(r_conv, 2.5 finest cells) = %.3f kpc/h = %.3f R200; slopes: %s" % (r_res * 1e3, r_res / R200, {k: v for k, v in out.items() if k.startswith("slope")}))
print("z=%d: r_conv = %.3f kpc/h (%.3f R200), force resolution (finest AMR cell) %.3f kpc/h; fits %s; slope(r_conv..0.1R200) %s" % (z, rconv * 1e3, rconv / R200, hfin * 1e3, json.dumps(fits), out.get("slope_rconv_to_0.1R200")))
# ---------------------------------------------------------------- shape (reduced inertia tensor, iterative, particles within the ellipsoid of major axis r)
def shape(x, w, c, r, niter=30):
    q = np.array([1.0, 1.0]); R = np.eye(3)
    for _ in range(niter):
        y = (x - c) @ R                                                      # coordinates in the principal frame (columns of R)
        s = (y[:, 0] ** 2 + (y[:, 1] / q[0]) ** 2 + (y[:, 2] / q[1]) ** 2)
        m = s < r ** 2
        if m.sum() < 100: return None
        dq = (x[m] - c) ; wt = w[m] / np.maximum(s[m], 1e-12)
        Sij = (dq.T * wt) @ dq / wt.sum(); ev, evec = np.linalg.eigh(Sij); o = np.argsort(ev)[::-1]; ev = ev[o]; evec = evec[:, o]
        qn = np.sqrt(np.array([ev[1] / ev[0], ev[2] / ev[0]]))
        R = evec
        if np.max(np.abs(qn - q)) < 1e-4: q = qn; break
        q = qn
    return dict(b_a=float(q[0]), c_a=float(q[1]), T=float((1 - q[0] ** 2) / max(1 - q[1] ** 2, 1e-9)), N=int(m.sum()), axes=R[:, 0].tolist())
shp = {}
for f in (0.3, 0.5, 1.0):
    s_ = shape(S["x"], S["V"] * RHOM, c, f * R200); shp["%.1fR200" % f] = s_
out["shape"] = shp; print("shape:", json.dumps(shp))
# ---------------------------------------------------------------- relaxation indicators
dmem = np.linalg.norm(S["x"] - c, axis=1); inh = dmem < R200
cm = np.average(S["x"][inh], axis=0, weights=S["V"][inh]); out["centre_offset_over_R200"] = float(np.linalg.norm(cm - c) / R200)
# substructure: FoF groups (tier 0, >= 32) other than the main one within 3 R200
# ---------------------------------------------------------------- Lagrangian region: actual (R200 members at z, and FoF members) vs predicted (infall13c.h5)
QREF = np.array(h5py.File(os.path.join(wd, "ics.h5"), "r").attrs["q_ref"]); QC = np.array(cfg["target_centre"]) - QREF
inf = h5py.File(os.path.join(dd, "infall13c.h5"), "r"); dxc = float(inf.attrs["dx"]); n = int(inf.attrs["cube_n"]); qcc = np.array(inf.attrs["qc_cube"]); idx = np.array(inf["idx_cube"]) - 1
pred_cells = set(map(int, idx)); Rp = float(inf.attrs["Rp"])
qt = S["q"] - QC                                                                    # Lagrangian position relative to q_c (h^-1 Mpc, box axes)
mem = (dmem < R200)
cell = np.floor((qt + qcc) / dxc).astype(int); inside_cube = ((cell >= 0) & (cell < n)).all(axis=1)
lin = cell[:, 0] + n * cell[:, 1] + n * n * cell[:, 2]
inpred = np.array([int(l) in pred_cells for l in lin]) & inside_cube
t0 = (S["tier"] == 0)
reg = {}
for nm, mask in (("R200", mem & t0), ("FoF-like 2R200", (dmem < 2 * R200) & t0)):
    mm = mask; reg[nm] = dict(N=int(mm.sum()), recall=float(inpred[mm].mean()), pct_q=[float(np.percentile(np.linalg.norm(qt[mm], axis=1), p) * 1e3) for p in (50, 90, 99, 100)],
                              semi_axes_kpc=[float(v) for v in np.sqrt(5 * np.sort(np.linalg.eigvalsh(np.cov((qt[mm] - qt[mm].mean(0)).T)))[::-1]) * 1e3], centre_offset_kpc=(qt[mm].mean(0) * 1e3).tolist(), mass_Msun=float(mm.sum() * mp0 / hh))
# cell-level overlap: actual cells = cells where >= 50 % of the (4^3) tier-0 lattice points belong to the halo (R200 members)
from collections import Counter
cnt_all = Counter(lin[t0 & inside_cube].tolist()); cnt_mem = Counter(lin[mem & t0 & inside_cube].tolist())
act = {k for k, v in cnt_mem.items() if v >= 0.5 * cnt_all[k]}
jac = len(act & pred_cells) / max(len(act | pred_cells), 1)
reg["cells"] = dict(n_pred=len(pred_cells), n_act=len(act), n_both=len(act & pred_cells), jaccard=jac, recall_cells=len(act & pred_cells) / max(len(act), 1), precision_cells=len(act & pred_cells) / max(len(pred_cells), 1),
                    vol_ratio=len(pred_cells) / max(len(act), 1))
Pq = np.array(h5py.File(os.path.join(dd, "infall13c.h5"), "r")["qrel"])
reg["predicted"] = dict(pct_q=[float(np.percentile(np.linalg.norm(Pq, axis=1), p) * 1e3) for p in (50, 90, 99, 100)], n_cells=len(pred_cells), mass_Msun=float(len(pred_cells) * RHOM * dxc ** 3 / hh),
                        semi_axes_kpc=[float(v) for v in np.sqrt(5 * np.sort(np.linalg.eigvalsh(np.cov((Pq - Pq.mean(0)).T)))[::-1]) * 1e3])
out["lagrangian"] = reg; print("Lagrangian region:", json.dumps(reg))
# ---------------------------------------------------------------- environment
env = {}
for fct in (3, 5, 10, 20):
    r = fct * R200; env["mean_overdensity_%dR200" % fct] = float((S["V"] * RHOM)[dmem < r].sum() / (4 / 3 * np.pi * r ** 3) / RHOM - 1) if r < cfg["R_f"] * 0.9 else None
# linear tide of the Lagrangian neighbourhood from the ICs (displacement gradient)
ics = h5py.File(os.path.join(wd, "ics.h5"), "r"); xi = np.array(ics["xrel"], dtype=np.float64); qi = np.array(ics["qrel"], dtype=np.float64) - QC; Vi = np.array(ics["V"]); xc0 = np.array(ics.attrs["x_c0_rel"])
psi = xc0[None, :] + xi - np.array(ics["qrel"], dtype=np.float64)
tide = {}
for rad in (2, 3, 5, 8):
    m = np.linalg.norm(qi, axis=1) < rad * RL
    if m.sum() < 50: continue
    Am = np.hstack([qi[m], np.ones((m.sum(), 1))]); W = np.sqrt(Vi[m])[:, None]; coef = np.linalg.lstsq(Am * W, psi[m] * W, rcond=None)[0]; Gm = coef[:3].T; mu = np.sort(np.linalg.eigvalsh(-0.5 * (Gm + Gm.T)))[::-1]
    tide["%dRL" % rad] = dict(mu=mu.tolist(), trace=float(mu.sum()), n=int(m.sum()))
env["lagrangian_tide_from_ICs (mu_i, displacement-gradient eigenvalues at z_start frame)"] = tide
env["finder"] = dict(lam_T_Rp=tg["lam"], delta_Rp_D1=tg["delta_R_D1"], env5=tg["env5"], env20=tg["env20"], condz=tg["condz"], dlarger=tg["dlarger"])
out["environment"] = env
json.dump(out, open(os.path.join(od, "p14_halo_z%d.json" % z), "w"), indent=1, default=float)
# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
def proj(ax, S, c, half, w_, title, tiers=None):
    x = S["x"] - c; m = (np.abs(x) < half).all(axis=1) if False else (np.abs(x[:, 2]) < half) & (np.abs(x[:, 0]) < half) & (np.abs(x[:, 1]) < half)
    H, xe, ye = np.histogram2d(x[m, 0] * 1e3, x[m, 1] * 1e3, bins=240, range=[[-half * 1e3, half * 1e3]] * 2, weights=w_[m])
    pix = (xe[1] - xe[0]) * 1e-3; surf = H / (pix ** 2 * 2 * half) / RHOM                  # mean overdensity along the slab (projected)
    im = ax.imshow(np.maximum(surf.T, 1e-2), origin="lower", extent=[-half * 1e3, half * 1e3, -half * 1e3, half * 1e3], norm=LogNorm(vmin=0.3, vmax=max(surf.max(), 10)), cmap="magma"); ax.set_title(title); ax.set_xlabel("x [comoving kpc/h]"); ax.set_ylabel("y [comoving kpc/h]")
    return im
w_ = S["V"] * RHOM
im = proj(ax[0], S, c, cfg["R_T"] * 0.5 if False else 3 * cfg["R_f"] / 1.2 * 0.0 + 0.09, w_, "z=%d: +-90 kpc/h slab (all tiers)" % z)
proj(ax[1], S, c, cfg["R_f"], w_, "z=%d: +-R_f = %.0f kpc/h" % (z, cfg["R_f"] * 1e3))
proj(ax[2], S, c, 4 * R200, w_, "z=%d: +-4 R200 = %.1f kpc/h" % (z, 4 * R200 * 1e3))
for a_ in ax: a_.plot(0, 0, "c+", ms=10)
fig.colorbar(im, ax=ax, shrink=0.8, label="projected density / mean (slab average)"); fig.savefig(os.path.join(od, "P14_density_projection_z%d.png" % z), dpi=130, bbox_inches="tight"); plt.close(fig)
# profile + slope
fig, ax = plt.subplots(1, 2, figsize=(12, 5)); rr_ = P["r"] * 1e3
ax[0].loglog(rr_, P["rho"] * (P["r"] / R200) ** 2, "ko", label="simulation (all particles)")
rf = np.geomspace(P["r"][0], P["r"][-1], 200)
if "nfw" in fits: ax[0].loglog(rf * 1e3, nfw(rf, fits["nfw"]["rs"], fits["nfw"]["rhos"]) * (rf / R200) ** 2, "r-", label="NFW c=%.1f (chi2/dof %.1f/%d)" % (fits["nfw"]["c"], fits["nfw"]["chi2"], fits["nfw"]["dof"]))
if "einasto" in fits: ax[0].loglog(rf * 1e3, ein(rf, fits["einasto"]["r2"], fits["einasto"]["rho2"], fits["einasto"]["alpha"]) * (rf / R200) ** 2, "b--", label="Einasto a=%.2f c=%.1f (chi2/dof %.1f/%d)" % (fits["einasto"]["alpha"], fits["einasto"]["c"], fits["einasto"]["chi2"], fits["einasto"]["dof"]))
for v, lbl, col in ((rconv, "Power r_conv", "g"), (hfin, "finest cell", "gray"), (r_res, "resolved radius max(r_conv, 2.5 cells)", "purple"), (R200, "R200", "orange")): ax[0].axvline(v * 1e3, color=col, ls=":", label=lbl)
ax[0].set_xlabel("r [comoving kpc/h]"); ax[0].set_ylabel("rho(r)/rho_m (r/R200)^2"); ax[0].legend(fontsize=8); ax[0].set_title("density profile, z=%d" % z)
ax[1].semilogx(rr_, slope, "ko-"); ax[1].axhline(1, color="r", ls="--", label="NFW inner -1"); ax[1].axhline(1.5, color="b", ls="--", label="Moore -1.5"); ax[1].axhline(3, color="gray", ls="--")
for v, col in ((rconv, "g"), (hfin, "gray"), (r_res, "purple"), (R200, "orange")): ax[1].axvline(v * 1e3, color=col, ls=":")
ax[1].set_ylim(-1, 4.5); ax[1].set_xlabel("r [comoving kpc/h]"); ax[1].set_ylabel("-dln rho/dln r"); ax[1].legend(); ax[1].set_title("local slope (finite difference of log-binned profile)")
fig.savefig(os.path.join(od, "P14_profile_slope_z%d.png" % z), dpi=130, bbox_inches="tight"); plt.close(fig)
# mass history
H = [h for h in A["history"] if h.get("N", 0) > 0]; zh = np.array([h["z"] for h in H])
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
ax[0].semilogy(zh, [h["M_fof_Msun"] for h in H], "ko-", label="M_FoF (tier 0, b=0.2)"); ax[0].semilogy(zh, [h["M200_Msun"] for h in H], "rs-", label="M_200m (tier 0)")
ax[0].axhline(tg["M_Msun"], color="b", ls="--", label="finder M_p (z_end=15) = %.2e" % tg["M_Msun"]); ax[0].axvline(tg["z_c"], color="b", ls=":", label="finder z_c = %.2f" % tg["z_c"])
if np.isfinite(A.get("z_collapse_patch_178", np.nan)): ax[0].axvline(A["z_collapse_patch_178"], color="g", ls=":", label="simulated patch collapse z = %.2f" % A["z_collapse_patch_178"])
ax[0].invert_xaxis(); ax[0].set_xlabel("z"); ax[0].set_ylabel("M [Msun]"); ax[0].legend(fontsize=8); ax[0].set_title("main-halo mass history")
ax[1].semilogy(zh, [h.get("patch_rho_h", np.nan) for h in H], "ko-"); ax[1].axhline(178, color="r", ls="--"); ax[1].invert_xaxis(); ax[1].set_xlabel("z"); ax[1].set_ylabel("density inside half-mass radius of the finder patch / rho_m"); ax[1].set_title("collapse of the finder's Lagrangian patch")
fig.savefig(os.path.join(od, "P14_mass_history_z%d.png" % z), dpi=130, bbox_inches="tight"); plt.close(fig)
# Lagrangian region
fig, ax = plt.subplots(1, 3, figsize=(16, 5.2)); pairs = [(0, 1, "x", "y"), (0, 2, "x", "z"), (1, 2, "y", "z")]
sub = np.where(mem & t0)[0]; sub = sub[:: max(1, len(sub) // 20000)]
for a_, (i, j, ni, nj) in zip(ax, pairs):
    a_.scatter(Pq[:, i] * 1e3, Pq[:, j] * 1e3, s=2, c="lightsteelblue", label="predicted region (cell centres)", rasterized=True)
    a_.scatter(qt[sub, i] * 1e3, qt[sub, j] * 1e3, s=0.6, c="crimson", alpha=0.5, label="actual: R200 members at z=%d" % z, rasterized=True)
    th = np.linspace(0, 2 * np.pi, 200); a_.plot(Rp * 1e3 * np.cos(th), Rp * 1e3 * np.sin(th), "k-", lw=1, label="finder R_p")
    a_.set_xlabel("q_%s - q_c [kpc/h]" % ni); a_.set_ylabel("q_%s - q_c [kpc/h]" % nj); a_.set_aspect("equal")
ax[0].legend(fontsize=8, loc="upper right"); fig.suptitle("Lagrangian region: predicted (finder + external tide) vs actual halo particles"); fig.savefig(os.path.join(od, "P14_lagrangian_region_z%d.png" % z), dpi=130, bbox_inches="tight"); plt.close(fig)
# contamination
sn = [(v["z"], v) for k, v in A["snapshots"].items() if v.get("R200m")]; sn.sort(key=lambda t: -t[0])
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
ax[0].plot([t[0] for t in sn], [t[1]["min_dist_coarse_over_R200"] for t in sn], "ko-"); ax[0].axhline(1, color="r", ls="--", label="R200"); ax[0].axhline(2, color="orange", ls="--", label="2 R200"); ax[0].set_yscale("log"); ax[0].invert_xaxis(); ax[0].set_xlabel("z"); ax[0].set_ylabel("nearest coarse-tier particle / R200"); ax[0].legend()
ax[1].plot([t[0] for t in sn], [t[1]["ncoarse_R200"] for t in sn], "ko-", label="within R200"); ax[1].plot([t[0] for t in sn], [t[1]["ncoarse_2R200"] for t in sn], "s-", c="orange", label="within 2 R200"); ax[1].plot([t[0] for t in sn], [t[1]["ncoarse_3R200"] for t in sn], "^-", c="gray", label="within 3 R200")
ax[1].set_yscale("symlog", linthresh=1); ax[1].invert_xaxis(); ax[1].set_xlabel("z"); ax[1].set_ylabel("number of tier>=1 particles"); ax[1].legend(); fig.savefig(os.path.join(od, "P14_contamination_z%d.png" % z), dpi=130, bbox_inches="tight"); plt.close(fig)
print("figures written")
