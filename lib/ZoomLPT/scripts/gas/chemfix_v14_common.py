# chemfix_v14_common.py -- shared helpers of the section-20 figures: snapshot list, cosmic time, radial profiles of a chemfix_v14_dump.jl HDF5 (cached as npz).  CPU only.
# Units: Msun, proper pc, km/s; G = 4.30091e-3 pc (km/s)^2/Msun.  All profiles are about the densest gas cell (attr cpeak).
import h5py, numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from chemfix_v13_common import t_of_a, Gc, mH, kB, Msun, pc, XH
D = "/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix"; V14 = D + "/v14"; G = 4.30091e-3
# (label, n_H,max, z, run, gas-trusted-above [pc]) -- gas positions of the L28g snapshots (P40+) carry the old Float32 block-origin bug
SNAPS = [("1e+03", 1e3, 22.0931, "L28e", 0.0), ("1e+04", 1e4, 22.0626, "L28e", 0.0), ("1e+05", 1e5, 22.0299, "L28e", 0.0),
         ("3e+05", 3e5, 21.9925, "L28g", 0.02), ("1e+06", 1e6, 21.9630, "L28g", 0.02), ("3e+06", 3e6, 21.9035, "L28g", 0.02),
         ("5e+06", 5e6, 21.8695, "L28h", 0.0), ("1e+07", 1e7, 21.8392, "L28h", 0.0), ("3e+07", 3e7, 21.8173, "L28h", 0.0),
         ("1e+08", 1e8, 21.7905, "L28i", 0.0), ("3e+08", 3e8, 21.7876, "L28i", 0.0), ("1e+09", 1e9, 21.7745, "L28i", 0.0)]
NPD_FINE = 40; NPD = 8; RLO, RHI = 1e-3, 300.0
FINE = 10 ** np.arange(np.log10(RLO), np.log10(RHI) + 1e-9, 1 / NPD_FINE); EDGES = FINE[::NPD_FINE // NPD]
def pretty(nH): return f"{nH:.0e}".replace("e+0", "e").replace("e+", "e")
def profile(label, force=False):
    out = f"{V14}/prof_{label}.npz"
    if os.path.exists(out) and not force: return dict(np.load(out, allow_pickle=True))
    f = h5py.File(f"{V14}/dump/nH{label}.h5", "r"); A = dict(f.attrs); PC = A["PC"]; L = A["L"]; z = A["z"]; fb = A["fb"]; Mu = A["Mu"]
    P = np.array([f[k][:] for k in "xyz"]).T; mdm = f["m"][:] / L**3; rp = np.sqrt((P**2).sum(1)); del P
    X = np.array([f["g_" + k][:] for k in "xyz"]).T; dx = f["g_dx"][:]; rho = f["g_rho"][:]; r = np.sqrt((X**2).sum(1)); gm = fb * rho * (dx / PC)**3 * Mu; nH = A["nHm"] * rho
    T = f["g_T"][:]; x2 = f["g_xH2"][:]; xhd = f["g_xHD"][:]; Vv = np.array([f["g_v" + k][:] for k in "xyz"]).T
    nmax = nH.max(); R = dict(label=label, z=z, PC=PC, nHmax=nmax, dxmin=dx.min(), fb=fb, h=A["h"], Om=A["Omega_m"], ulp=A["ulp_pc"], mdm_min=mdm.min(), ndm=len(mdm), ncell_tot=len(dx), step=A["step"])
    # ---- DM centre: shrinking sphere (start 30 pc, x0.95 down to 300 particles, centre = particle COM) -- the gas peak of the 1e3 snapshot is a broad max (dx_min 0.12 pc) and offsets the gas-peak-centred DM profile
    P = np.array([f[k][:] for k in "xyz"]).T; sel = np.nonzero(rp < 30)[0]; Ps = P[sel]; ms = mdm[sel]; cdm = np.zeros(3); rs_ = 30.0
    while True:
        k_ = np.nonzero(((Ps - cdm)**2).sum(1) < rs_**2)[0]
        if len(k_) < 300: break
        cdm = (ms[k_, None] * Ps[k_]).sum(0) / ms[k_].sum(); rs_ *= 0.95
    R["cdm"] = cdm; R["cdm_pc"] = float(np.linalg.norm(cdm)); R["cdm_rs"] = rs_
    bins = np.concatenate([[0], FINE]); rpc = np.sqrt(((P - cdm)**2).sum(1)); del P
    # ---- DM: counts and mass per fine shell (suffix _c: about the DM centre)
    R["dm_cnt"] = np.histogram(rp, bins=bins)[0]; R["dm_mass"] = np.histogram(rp, bins=bins, weights=mdm)[0]; R["dmc_cnt"] = np.histogram(rpc, bins=bins)[0]; R["dmc_mass"] = np.histogram(rpc, bins=bins, weights=mdm)[0]
    # ---- gas mass per fine shell: cells with r < 6 dx are split into 4^3 equal sub-cubes (cell-constant density)
    o = (np.arange(4) + 0.5) / 4 - 0.5; oo = np.array(np.meshgrid(o, o, o, indexing="ij")).reshape(3, -1).T
    def gas_hist(c0):
        Hg = np.zeros(len(FINE)); Xc = X - c0; rr = np.sqrt((Xc**2).sum(1)); near = np.nonzero(rr < 6 * dx)[0]
        for s in range(0, len(near), 200000):
            ii = near[s:s + 200000]; q = Xc[ii, None, :] + oo[None] * dx[ii, None, None]; rq = np.sqrt((q**2).sum(2)).ravel(); Hg += np.histogram(rq, bins=bins, weights=np.repeat(gm[ii] / 64, 64))[0]
        far = np.nonzero(rr >= 6 * dx)[0]; Hg += np.histogram(rr[far], bins=bins, weights=gm[far])[0]; return Hg
    R["g_mass"] = gas_hist(np.zeros(3)); R["gc_mass"] = gas_hist(cdm); R["g_cnt"] = np.histogram(r, bins=bins)[0]
    # ---- per plotted shell (EDGES): mass-weighted T, x_H2, x_HD, v_r, v_rot (cell centres), M_BE
    c2 = nH > 0.01 * nmax; vb = (gm[c2, None] * Vv[c2]).sum(0) / gm[c2].sum(); Vr = Vv - vb; nb = len(EDGES) - 1
    mu = 1 / (0.82 - x2 / 2); bi = np.searchsorted(EDGES, r, side="right") - 1; cols = {k: np.full(nb, np.nan) for k in ("T", "x2", "xhd", "vr", "vrot", "ncell", "cs", "nHmw", "sigr")}
    for b in range(nb):
        mk = np.nonzero(bi == b)[0]; cols["ncell"][b] = len(mk)
        if len(mk) < 3: continue
        w = gm[mk]; W = w.sum(); u = X[mk] / np.maximum(r[mk], 1e-12)[:, None]; vv = Vr[mk]; vr = (u * vv).sum(1); Ls = (w[:, None] * np.cross(X[mk], vv)).sum(0); Lh = Ls / max(np.linalg.norm(Ls), 1e-30)
        ph = np.cross(Lh[None], u); ph /= np.maximum(np.linalg.norm(ph, axis=1), 1e-12)[:, None]; mw = lambda q: (w * q).sum() / W
        cols["T"][b] = mw(T[mk]); cols["x2"][b] = mw(x2[mk]); cols["xhd"][b] = mw(xhd[mk]); cols["vr"][b] = mw(vr); cols["vrot"][b] = abs(mw((vv * ph).sum(1))); cols["nHmw"][b] = mw(nH[mk])
        cols["cs"][b] = np.sqrt(kB * cols["T"][b] / (mw(mu[mk]) * mH) / 1e10); cols["sigr"][b] = np.sqrt(mw((vr - mw(vr))**2))
    R.update(cols); R["nH_shell"] = cols["nHmw"]
    np.savez(out, **R); return R
def shells(R, c=""):
    """per plotted shell (EDGES): r_mid, rho_gas, rho_dm, N_dm in shell, M_gas(<r_hi), M_dm(<r_hi), N_dm(<r_hi) (sums of the fine shells)"""
    k = NPD_FINE // NPD; nb = len(EDGES) - 1; V = 4 / 3 * np.pi * (EDGES[1:]**3 - EDGES[:-1]**3)
    sm = lambda a: np.add.reduceat(a[1:nb * k + 1], np.arange(0, nb * k, k))
    # fine array index 0 = r < RLO (added to the enclosed sums), index j >= 1 = [FINE[j-1], FINE[j])
    gm_, dm_, dn_ = R[("gc" if c else "g") + "_mass"], R[("dmc" if c else "dm") + "_mass"], R[("dmc" if c else "dm") + "_cnt"]
    gcum = gm_[0] + np.cumsum(sm(gm_)); dcum = dm_[0] + np.cumsum(sm(dm_)); ncum = dn_[0] + np.cumsum(sm(dn_))
    return dict(r=np.sqrt(EDGES[1:] * EDGES[:-1]), rho_g=sm(gm_) / V, rho_d=sm(dm_) / V, Nsh=sm(dn_), Mg=gcum, Md=dcum, Nenc=ncum)
def enclosed(R, c=""):
    """enclosed (<r) arrays on the FINE edges: Mg, Md, Nd.  Fine arrays are binned with leading edge 0 -> index j = shell up to FINE[j]"""
    k = "c" if c else ""; return FINE, np.cumsum(R["g" + k + "_mass"]), np.cumsum(R["dm" + k + "_mass"]), np.cumsum(R["dm" + k + "_cnt"])
if os.environ.get("V14_PARTIAL"): SNAPS = [s for s in SNAPS if os.path.exists(f"{V14}/prof_{s[0]}.npz")]     # debugging: only the profiles computed so far
