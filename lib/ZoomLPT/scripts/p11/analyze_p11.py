# P11 analysis: FoF of tier-0 particles, collapse redshift, halo mass history, density profile and slope, Power convergence radius, contamination, environment.
#   /home/tabel/.local/share/anaconda3/bin/python3 analyze_p11.py <run1 dir> <tag> <outdir>
import sys, glob, os, json, h5py, numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
wd, tag, od = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(od, exist_ok=True)
run = os.path.join(wd, tag)
import tomllib
cfg = tomllib.load(open(os.path.join(wd, "run.toml"), "rb")); RL = cfg["R_L"]; d0 = cfg["tier_d"][0]; RT = cfg["R_T"]; Om = cfg["Omega_m"]
RHO = 2.77536627e11 * Om                  # comoving mean matter density, h^2 Msun / Mpc^3  (Msun/h per (Mpc/h)^3)
m0 = RHO * d0**3                           # tier-0 particle mass [Msun/h]
def Omz(z): a = 1/(1+z); return Om*a**-3/(Om*a**-3 + (1-Om) + 9.2e-5*a**-4)
def fof(x, b=0.2):
    t = cKDTree(x); pr = t.query_pairs(b*d0, output_type="ndarray")
    n = len(x)
    if len(pr) == 0: return np.arange(n)
    g = coo_matrix((np.ones(len(pr)), (pr[:,0], pr[:,1])), shape=(n, n))
    return connected_components(g, directed=False)[1]
def halo(x):
    lab = fof(x); cnt = np.bincount(lab); k = np.argmax(cnt); idx = np.where(lab == k)[0]
    # centre = the densest tier-0 particle (32-neighbour density) of the GROUP, refined by a shrinking sphere
    sub = idx if len(idx) < 400000 else idx[np.random.default_rng(1).choice(len(idx), 400000, replace=False)]
    t = cKDTree(x[sub]); kk = min(32, len(sub)-1)
    if kk >= 4:
        dk = t.query(x[sub], k=kk+1)[0][:, -1]; c = x[sub][np.argmin(dk)]
    else: c = np.median(x[idx], axis=0)
    for rad in (20*d0, 8*d0, 4*d0, 2*d0):
        tt = np.linalg.norm(x[idx]-c, axis=1); s = idx[tt < rad]
        if len(s) > 20: c = x[s].mean(axis=0)
    return lab, cnt, idx, c
def shape(x, idx):
    p = x[idx] - x[idx].mean(axis=0); I = p.T@p/len(idx); w = np.sort(np.sqrt(np.maximum(np.linalg.eigvalsh(I), 0)))[::-1]; return w.tolist()
rows = []; files = sorted(glob.glob(run+"/fine_z*.h5")) + sorted(glob.glob(run+"/snap_z*.h5"))
res = {}; byz = {}
for f in files:
    with h5py.File(f, "r") as h:
        z = float(h.attrs["z"]); full = "tier" in h
        x = np.array(h["xrel"], dtype=np.float64)
        tier = np.array(h["tier"]) if full else None
        if full:
            x0 = x[tier == 0]; V = np.array(h["V"])
        else: x0 = x
    lab, cnt, idx, c = halo(x0)
    # R200 (mean enclosed density 200 x rho_m, comoving ratio) from tier-0 particles about c
    r = np.sort(np.linalg.norm(x0 - c, axis=1)); N = np.arange(1, len(r)+1)
    ovd = N*m0/(4*np.pi/3*np.maximum(r,1e-30)**3)/RHO
    ok = np.where((N > 20) & (ovd > 200) & (r > d0))[0]
    r200 = r[ok[-1]] if len(ok) else np.nan; n200 = N[ok[-1]] if len(ok) else 0
    rec = dict(shape_axes_RL=[v/RL for v in shape(x0, idx)], z=z, a=1/(1+z), nfof=int(cnt.max()), mfof=float(cnt.max()*m0), n_groups32=int((cnt >= 32).sum()), r200=float(r200), n200=int(n200), m200=float(n200*m0), centre=c.tolist(), full=full)
    if full:
        xa = x; dist = np.linalg.norm(xa - c, axis=1); co = tier > 0
        rec["min_coarse_dist"] = float(dist[co].min()); rec["tier_min"] = {int(t): float(dist[tier == t].min()) for t in np.unique(tier)}
        for ap in (0.1, 0.3, 1.0, 3.0):
            sel = dist < ap*RL
            rec[f"n_coarse_in_{ap}RL"] = int((sel & co).sum()); rec[f"coarse_mass_frac_in_{ap}RL"] = float(V[sel & co].sum()/max(V[sel].sum(), 1e-300)); rec[f"n_tier0_in_{ap}RL"] = int((sel & ~co).sum())
        for k in (1, 2, 3):
            sel = dist < k*r200 if np.isfinite(r200) else dist < 0
            rec[f"coarse_mass_in_{k}R200"] = float(V[sel & co].sum()*RHO); rec[f"fine_mass_in_{k}R200"] = float(V[sel & ~co].sum()*RHO)
            rec[f"n_coarse_in_{k}R200"] = int((sel & co).sum())
        np.savez_compressed(os.path.join(od, f"prof_z{z:05.1f}.npz"), dist_tier0=r)
        # environment: mean overdensity within r (all particles, volume weighted) and the tidal tensor from matter between 100 R_L and R_T
        rr = np.array([10, 30, 100, 300, 1000, 3000, 9000])*RL
        order = np.argsort(dist); cv = np.cumsum(V[order]); ds = dist[order]
        rec["env_delta_in_r"] = {str(int(q/RL)): float(cv[np.searchsorted(ds, q)-1]/(4*np.pi/3*q**3) - 1) for q in rr if np.searchsorted(ds, q) > 0}
        sel = (dist > 100*RL) & (dist < RT)
        n = (xa[sel]-c)/dist[sel, None]; w = V[sel]/dist[sel]**3
        Tm = (3/(4*np.pi))*(np.eye(3)*w.sum() - 3*np.einsum("k,ki,kj->ij", w, n, n))
        Tm -= np.eye(3)*np.trace(Tm)/3          # trace part is the isotropic (density) piece; keep the traceless tide
        rec["tidal_eigs_units_4piGrho/3"] = np.sort(np.linalg.eigvalsh(Tm)).tolist()
    rows.append(rec); res[f] = rec; byz[round(z, 2)] = rec
    print(f"z={z:6.2f} N_FoF={rec['nfof']:7d} M_FoF={rec['mfof']:.3e} Msun/h  R200={rec['r200']/RL:.3f} R_L N200={n200}" + (f" coarse_in_R200={rec['n_coarse_in_1R200']} 2R200={rec['n_coarse_in_2R200']} min_coarse={rec['min_coarse_dist']/RL:.1f} R_L" if full else ""))
rows = sorted(byz.values(), key=lambda r: -r["z"])
coll = [r for r in rows if r["nfof"] >= 32]
print("collapse redshift (first FoF b=0.2 group >= 32 tier-0 particles, sampled at the outputs): ", coll[0]["z"] if coll else None)
virial = [r for r in rows if r["n200"] >= 1000 and r["r200"] > 2*d0]
print("first resolved SO halo (N200 >= 1000, R200 > 2 d_0) about the densest particle:", virial[0]["z"] if virial else None)
for r in rows: print(f"  z={r['z']:.1f} FoF axes (R_L) {np.round(r['shape_axes_RL'],2)} N200={r['n200']} R200={r['r200']/RL:.3f} R_L")
json.dump(rows, open(os.path.join(od, "halo_history.json"), "w"), indent=1)
# ---- profile at the last full snapshot (and last fine)
last = [r for r in rows if r["nfof"] >= 32][-1:] 
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fs = sorted(glob.glob(run+"/fine_z*.h5")) + sorted(glob.glob(run+"/snap_z*.h5"))
fz = lambda f: float(h5py.File(f, "r").attrs["z"])
fs = sorted(fs, key=lambda f: -fz(f))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3)); prof = {}
for f in (fs[-1], ) + tuple(g for g in fs if abs(fz(g)-35) < 0.6 or abs(fz(g)-40) < 0.6)[:2]:
    with h5py.File(f, "r") as h:
        z = float(h.attrs["z"]); x = np.array(h["xrel"], dtype=np.float64); t = np.array(h["tier"]) if "tier" in h else None
    x0 = x[t == 0] if t is not None else x
    lab, cnt, idx, c = halo(x0); r = np.linalg.norm(x0 - c, axis=1)
    edges = np.logspace(np.log10(0.5*d0), np.log10(3*RL), 36); Nsh, _ = np.histogram(r, edges)
    rm = np.sqrt(edges[1:]*edges[:-1]); rho = Nsh*m0/(4*np.pi/3*(edges[1:]**3-edges[:-1]**3))/RHO
    Nin = np.cumsum(Nsh); rin = edges[1:]
    Delta = (Nin*m0/(4*np.pi/3*rin**3)/RHO)*Omz(z)       # mean enclosed density in units of rho_crit(z)
    Nf = np.maximum(Nin, 2); trel = np.sqrt(Nf)/(8*np.log(Nf))*np.sqrt(200/np.maximum(Delta, 1e-9))
    okc = np.where(trel >= 0.6)[0]; rconv = max(rin[okc[0]] if len(okc) else np.inf, 2*d0)
    sl = -np.gradient(np.log(np.maximum(rho, 1e-30)), np.log(rm))
    ax[0].loglog(rm/RL, rho, ".-", label=f"z={z:.1f}"); ax[1].semilogx(rm/RL, sl, ".-", label=f"z={z:.1f}")
    ax[0].axvline(rconv/RL, ls=":", c=ax[0].lines[-1].get_color())
    prof[f"{z:.1f}"] = dict(rconv_RL=float(rconv/RL), r=(rm/RL).tolist(), rho_over_mean=rho.tolist(), slope=sl.tolist(), N_in=Nin.tolist())
    print(f"z={z:.2f}: Power r_conv = {rconv/RL:.3f} R_L (2 d_0 = {2*d0/RL:.3f} R_L); N(<r_conv) = {Nin[np.searchsorted(rin, rconv)] if np.isfinite(rconv) else 0}")
ax[0].set_xlabel("r [R_L comoving]"); ax[0].set_ylabel(r"$\rho/\bar\rho_m$"); ax[0].legend(); ax[1].axhline(1.5, c="k", ls="--", label="-1.5"); ax[1].axhline(1.0, c="gray", ls=":")
ax[1].set_xlabel("r [R_L]"); ax[1].set_ylabel(r"$-d\ln\rho/d\ln r$"); ax[1].set_ylim(-1, 4); ax[1].legend(); plt.tight_layout(); plt.savefig(os.path.join(od, "profile_slope.png"), dpi=130)
json.dump(prof, open(os.path.join(od, "profiles.json"), "w"))
# mass history
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].semilogy([r["z"] for r in rows], [max(r["mfof"], 1e-30) for r in rows], "o-"); ax[0].invert_xaxis(); ax[0].set_xlabel("z"); ax[0].set_ylabel("M_FoF [Msun/h]")
ax[0].axhline(32*m0, c="gray", ls=":"); ax[1].semilogy([r["z"] for r in rows], [max(r["nfof"], 1) for r in rows], "o-"); ax[1].invert_xaxis(); ax[1].set_xlabel("z"); ax[1].set_ylabel("N_FoF (tier 0)")
plt.tight_layout(); plt.savefig(os.path.join(od, "mass_history.png"), dpi=130)
# contamination
fr = [r for r in rows if r["full"]]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].semilogy([r["z"] for r in fr], [r["min_coarse_dist"]/RL for r in fr], "o-", label="nearest coarse particle"); ax[0].semilogy([r["z"] for r in fr], [max(r["r200"], 1e-9)/RL for r in fr], "s-", label="R200"); ax[0].invert_xaxis(); ax[0].set_ylabel("R_L"); ax[0].set_xlabel("z"); ax[0].legend()
for k in (1, 2, 3): ax[1].plot([r["z"] for r in fr], [r[f"n_coarse_in_{k}R200"] for r in fr], "o-", label=f"within {k} R200")
ax[1].invert_xaxis(); ax[1].set_xlabel("z"); ax[1].set_ylabel("# coarse particles"); ax[1].legend(); plt.tight_layout(); plt.savefig(os.path.join(od, "contamination.png"), dpi=130)
# density projection from the last full snapshot
fl = sorted(glob.glob(run+"/snap_z*.h5"), key=lambda f: fz(f))[0]
with h5py.File(fl, "r") as h:
    x = np.array(h["xrel"], dtype=np.float64); V = np.array(h["V"]); t = np.array(h["tier"]); z = float(h.attrs["z"])
x0 = x[t == 0]; lab, cnt, idx, c = halo(x0)
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
for a_, w in zip(ax, (3*RL, 30*RL, 3000*RL)):
    p = x - c; m = (np.abs(p[:, 0]) < w) & (np.abs(p[:, 1]) < w) & (np.abs(p[:, 2]) < w)
    H, xe, ye = np.histogram2d(p[m, 1]/RL, p[m, 2]/RL, bins=400, range=[[-w/RL, w/RL]]*2, weights=V[m])
    Hn = H/((2*w/RL/400*RL)**2 * 2*w)             # projected volume / (cell area x depth) = mean density / rho_bar
    a_.imshow(np.log10(np.maximum(Hn, 1e-3)).T, origin="lower", extent=[-w/RL, w/RL, -w/RL, w/RL], cmap="inferno"); a_.set_title(f"z={z:.1f}  box {2*w/RL:.0f} R_L (comoving), log10 projected rho/rho_bar"); a_.set_xlabel("y [R_L]")
plt.tight_layout(); plt.savefig(os.path.join(od, "density_projection.png"), dpi=110)
print("figures written to", od)
