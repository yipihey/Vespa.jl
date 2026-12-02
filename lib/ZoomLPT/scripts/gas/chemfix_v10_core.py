#!/usr/bin/env python3
# chemfix_v10_core.py SNAP.h5 OUTDIR LABEL [CELLS.h5] -- what supports the collapsing core?  Profiles, energy budget, shape, cooling vs t_ff about the density peak (attr cpeak).  CPU only.
# Writes OUTDIR/core_LABEL.csv (profiles), OUTDIR/core_LABEL.json (budget, shape, cooling numbers), and pickles the selection for chemfix_v10_proj.py.
# Conventions: r proper pc about the densest cell; bulk velocity = mass-weighted v of n_H>1e5 gas; v_circ = sqrt(G M_tot(<r)/r), M_tot = gas + DM particles (exact); v_ff = sqrt(2) v_circ.
#  rotation: v_rot = |sum m r x v| / M per shell (specific j = that * r);  turbulence: shell mass-weighted rms of v - <v_r> r_hat - <v_phi> phi_hat (phi about the shell's own L axis), 1-D = 3-D/sqrt(3).
#  M_BE = 1.18 c_s^3/(G^1.5 rho^0.5) with rho the shell gas density and c_s^2 = kT/(1.22 mH).  W = - sum_gas m G M_tot(<r_i)/r_i (spherical potential energy of the core gas in the full mass distribution).
#  Virial ratio 2K_all/|W| with K_all = thermal (3/2 N kT, mu=1.22) + kinetic; surface-pressure/tidal terms are not included.
import sys, os, json, h5py, numpy as np
G = 4.30091e-3; Gc = 6.674e-8; mH = 1.6735e-24; kB = 1.380649e-16; Msun = 1.989e33; pc = 3.0857e18; MU = 1.22
snap, out, label = sys.argv[1:4]; cells = sys.argv[4] if len(sys.argv) > 4 else None; RCUT = 40.0
f = h5py.File(snap, "r"); A = dict(f.attrs); L, h, z = A["L"], A["h"], A["z"]; PC = L * 1e6 / (h * (1 + z)); Mu = A["Omega_m"] * 2.775366e11 * L**3 / h; c = np.array(A["cpeak"]); w1 = lambda d: d - np.round(d)
kms = 100 * L * (1 + z)
def sel(keys, half):
    idx = []; n = f[keys[0]].shape[0]; CH = 20_000_000
    for s in range(0, n, CH):
        ok = np.ones(min(CH, n - s), bool)
        for i, k in enumerate(keys): ok &= np.abs(w1(f[k][s:s + CH] - c[i])) * PC < half
        idx.append(np.nonzero(ok)[0] + s)
    return np.concatenate(idx)
ig = sel(["g_x", "g_y", "g_z"], RCUT); ip = sel(["px", "py", "pz"], RCUT)
X = np.stack([w1(f["g_" + a][:][ig] - c[k]) * PC for k, a in enumerate("xyz")], 1)
dx = f["g_dx"][:][ig]; rho = f["g_rho"][:][ig]; T = f["g_T"][:][ig]; x2 = f["g_xH2"][:][ig]; xhd = f["g_xHD"][:][ig]
V = np.stack([f["g_v" + a][:][ig] * kms for a in "xyz"], 1); nH = A["nHm"] * rho; gm = A["fb"] * rho * dx**3 * Mu
Vp = f["V"][:][ip]; mdm = Vp * A["Omega_m"] * 2.775366e11 / h
P = np.stack([w1(f["p" + a][:][ip] - c[k]) * PC for k, a in enumerate("xyz")], 1)
r = np.linalg.norm(X, axis=1); rp = np.linalg.norm(P, axis=1)
print(f"{label}: z={z:.4f} nHmax={nH.max():.3e} cells {len(ig)} particles {len(ip)} dxmin={dx.min()*PC:.4g} pc  peak T={T[np.argmax(nH)]:.1f}")
core = nH > 1e5; bulk = (gm[core, None] * V[core]).sum(0) / gm[core].sum(); Vr = V - bulk
# cumulative enclosed masses
o = np.argsort(r); cg = np.cumsum(gm[o]); rs = r[o]; od = np.argsort(rp); cd = np.cumsum(mdm[od]); ps = rp[od]
def enc(cs, rsrt, x):
    k = np.searchsorted(rsrt, x, side="right"); return np.where(k == 0, 0.0, cs[np.maximum(k - 1, 0)])
Mg = lambda x: enc(cg, rs, x); Md = lambda x: enc(cd, ps, x)
edges = 10 ** np.arange(-2.5, np.log10(RCUT) + 1e-9, 1 / 8); rm = np.sqrt(edges[:-1] * edges[1:]); nb = len(rm); bi = np.clip(np.searchsorted(edges, r, side="right") - 1, -1, nb)
rows = []
rh = X / np.maximum(r, 1e-12)[:, None]
for b in range(nb):
    m = bi == b
    if m.sum() < 3: rows.append([np.nan] * 17); continue
    w = gm[m]; W = w.sum(); u = rh[m]; v = Vr[m]; mw = lambda q: (w * q).sum() / W
    vr = (u * v).sum(1); ang = np.cross(X[m], v) ; Lsh = (w[:, None] * ang).sum(0) / W; jsp = np.linalg.norm(Lsh)      # km/s pc
    Lh = Lsh / max(jsp, 1e-30); vrm = mw(vr)
    ph = np.cross(Lh[None, :], u); pn = np.linalg.norm(ph, axis=1); ph = ph / np.maximum(pn, 1e-12)[:, None]; vph = (v * ph).sum(1)
    # mean rotation profile: v_phi = mean over shell of the phi-component (mass-weighted)
    vphm = mw(vph); res = v - vrm * u - vphm * ph; sig3 = np.sqrt(mw((res**2).sum(1))); sigr = np.sqrt(mw((vr - vrm)**2))
    Vsh = 4 / 3 * np.pi * (edges[b + 1]**3 - edges[b]**3) * pc**3; rho_c = W * Msun / Vsh
    nHs = mw(nH[m]); Ts = mw(T[m]); cs2 = kB * Ts / (MU * mH) / 1e10        # (km/s)^2
    Mt = Mg(edges[b + 1]) + Md(edges[b + 1]); gr = G * Mt / rm[b]            # (km/s)^2
    MBE = 1.18 * (cs2 * 1e10)**1.5 / (Gc**1.5 * np.sqrt(rho_c)) / Msun
    vc = np.sqrt(gr); rows.append([nHs, Ts, Mg(edges[b + 1]), Md(edges[b + 1]), Mg(edges[b + 1]) / MBE, cs2 / gr, jsp, np.sqrt((vphm**2)) / vc, vrm / (np.sqrt(2) * vc), sig3, sig3 / np.sqrt(3) / vc, vrm, vphm, cs2**0.5, vc, np.sqrt(sigr**2), (T[m]).std()])
rows = np.array(rows, float)
hdr = "r_lo,r_hi,r_mid,nH,T,Mgas_in,Mdm_in,Mgas_over_MBE,cs2_over_GM_r,j_kms_pc,vrot_over_vc,vr_over_vff,sig3D_kms,sig1D_over_vc,vr_kms,vrot_kms,cs_kms,vc_kms,sigr_kms,Tstd"
np.savetxt(f"{out}/core_{label}.csv", np.c_[edges[:-1], edges[1:], rm, rows], delimiter=",", header=f"z={z:.5f} PC={PC:.5g} bulk={bulk.tolist()}\n" + hdr, comments="# ", fmt="%.5g")
R = {}; R["z"] = z; R["nHmax"] = float(nH.max()); R["dxmin_pc"] = float(dx.min() * PC); R["T_peak"] = float(T[np.argmax(nH)]); R["Tcmb"] = 2.725 * (1 + z)
# ---- energy budget for several thresholds
for thr in (1e4, 1e5, 1e6):
    s = nH > thr
    if s.sum() < 5: continue
    m = gm[s]; M = m.sum(); vb = (m[:, None] * V[s]).sum(0) / M; v = V[s] - vb; xs = X[s]
    Eth = (1.5 * m * Msun / (MU * mH) * kB * T[s]).sum(); Ek = lambda vv: 0.5 * (m * (vv**2).sum(-1)).sum() * Msun * 1e10   # erg (km/s->cm/s: 1e10)
    Lv = (m[:, None] * np.cross(xs - (m[:, None] * xs).sum(0) / M, v)).sum(0); Lh = Lv / np.linalg.norm(Lv)
    cm = (m[:, None] * xs).sum(0) / M; xc = xs - cm; zz = xc @ Lh; rr = xc - zz[:, None] * Lh; rn = np.linalg.norm(rr, axis=1); phh = np.cross(Lh[None], rr) / np.maximum(rn, 1e-12)[:, None]
    vph = (v * phh).sum(1); Erot = 0.5 * (m * vph**2).sum() * Msun * 1e10
    # infall (shell mean v_r about the peak) and residual turbulence
    uu = X[s] / np.maximum(r[s], 1e-12)[:, None]; vr_ = (uu * (V[s] - bulk)).sum(1); Ekin_tot = Ek(v)
    # per-shell means in log bins of r for the core cells
    bb = np.clip(np.searchsorted(edges, r[s], side="right") - 1, 0, nb - 1); vrm = np.zeros(len(m))
    for b in np.unique(bb): k = bb == b; vrm[k] = (m[k] * vr_[k]).sum() / m[k].sum()
    Einf = 0.5 * (m * vrm**2).sum() * Msun * 1e10; Erad = 0.5 * (m * vr_**2).sum() * Msun * 1e10
    Etur = max(Ekin_tot - Erot - Einf, 0.0)
    Mt = Mg(r[s]) + Md(r[s]); W = -(m * Msun * (Gc * Mt * Msun / (np.maximum(r[s], 0.5 * dx[s] * PC) * pc))).sum(); Wsg = -(m * Msun * (Gc * Mg(r[s]) * Msun / (np.maximum(r[s], 0.5 * dx[s] * PC) * pc))).sum()
    rmax90 = np.percentile(r[s], 90); ax = np.argsort(r[s])
    # shape: mass-weighted and rho^2-weighted inertia (second-moment) tensors about their own centre of weight
    sh = {}
    for nm, wt in (("mass", m), ("rho2", m * nH[s]**2)):
        cc = (wt[:, None] * xs).sum(0) / wt.sum(); d = xs - cc; I = (wt[:, None, None] * d[:, :, None] * d[:, None, :]).sum(0) / wt.sum(); ev, evec = np.linalg.eigh(I); a, b_, c_ = np.sqrt(np.maximum(ev[::-1], 0))
        sh[nm] = dict(a=a, b_a=b_ / a, c_a=c_ / a, triax=(a**2 - b_**2) / max(a**2 - c_**2, 1e-30), axes=evec[:, ::-1].T.tolist(), Lalign=[abs(float(evec[:, k] @ Lh)) for k in (2, 1, 0)])   # |L.e_a|,|L.e_b|,|L.e_c| (a=longest)
    R[f"nH>{thr:g}"] = dict(N=int(s.sum()), M=float(M), r90=float(rmax90), Eth=Eth, Erot=Erot, Einf=Einf, Etur=Etur, Ekin=Ekin_tot, Erad=Erad, W=float(W), Wselfgas=float(Wsg),
        virial_th=float(2 * Eth / abs(W)), virial_rot=float(2 * Erot / abs(W)), virial_inf=float(2 * Einf / abs(W)), virial_tur=float(2 * Etur / abs(W)), virial_all=float(2 * (Eth + Ekin_tot) / abs(W)), alpha_noinf=float(2 * (Eth + Erot + Etur) / abs(W)),
        MDMtotal=float(Md(rmax90)), shape=sh, Lh=Lh.tolist(), cm=cm.tolist(), Tmw=float((m * T[s]).sum() / M), sig1D=float(np.sqrt((Etur * 2 / (Msun * 1e10) / M) / 3)), vrot_rms=float(np.sqrt(2 * Erot / (Msun * 1e10) / M)), vinf_rms=float(np.sqrt(2 * Einf / (Msun * 1e10) / M)))
# ---- cooling vs free fall (from per-cell channel file)
if cells and os.path.exists(cells):
    g = h5py.File(cells, "r"); d = {k: g[k][:] for k in g}; Tcmb = g.attrs["Tcmb"]; rc = d["r_pc"]; rb2 = np.clip(np.searchsorted(edges, rc, side="right") - 1, 0, nb - 1)
    # CMB correction of the HD channel: EmissionKernels HD cooling is gross emission (no CMB pumping).  LTE two-level estimate of the net/gross ratio for J=1-0 (h nu/k = 128.5 K):
    #   f = (1 - exp(x - x_c)) / (1 - exp(-x_c)),  x = 128.5/T, x_c = 128.5/T_cmb  (-> 0 at T = T_cmb, <0 below).  H2 (510 K) needs no correction.  e_all is corrected consistently.
    fcmb = (1 - np.exp(128.5 / d["T"] - 128.5 / Tcmb)) / (1 - np.exp(-128.5 / Tcmb)); d["e_HD_gross"] = d["e_HD"].copy(); d["e_HD"] = d["e_HD"] * fcmb; d["e_all"] = d["e_all"] - d["e_HD_gross"] + d["e_HD"]
    rho_g = d["nH"] * mH / 0.76; tff = np.sqrt(3 * np.pi / (32 * Gc * rho_g))
    tcool = np.where(d["e_all"] > 0, d["eth"] / np.maximum(d["e_all"], 1e-300), np.inf); w = d["gm"]; cool = []
    for b in range(nb):
        m = rb2 == b
        if m.sum() < 3: cool.append([np.nan] * 12); continue
        W = w[m].sum(); mw = lambda q: (w[m] * q).sum() / W
        # compressional heating P*(-div v), div v = (1/r^2) d(r^2 <v_r>)/dr from the shell-mean radial velocity profile
        cool.append([mw(d["nH"][m]), mw(d["T"][m]), mw(d["e_H2"][m] / d["nH"][m]**2), mw(d["e_HD"][m] / d["nH"][m]**2), mw(d["e_oth"][m] / d["nH"][m]**2), mw(d["e_all"][m] / d["nH"][m]**2), np.median(tcool[m] / tff[m]), mw(d["xH2"][m]), mw(d["xHD"][m]), mw(d["eth"][m] / d["nH"][m]), mw(tff[m]) / 3.156e13, mw(d["ntot"][m] / d["nH"][m])])
    cool = np.array(cool)
    # compressional heating Gam = P (-div v), div v = (1/r^2) d(r^2 <v_r>)/dr from the shell-mean radial velocity (km/s/pc -> 1/s); in erg/cm3/s per nH^2, and t_comp = 1/(-div v)
    vrp = rows[:, 11]; ok = np.isfinite(vrp); lr = np.log(rm)
    q = rm**2 * vrp; dq = np.gradient(np.where(ok, q, np.nan), lr); divv = dq / rm**3 * 3.2408e-14
    Pn = cool[:, 11] * kB * cool[:, 1] * cool[:, 0]
    Gam = -Pn * divv / np.maximum(cool[:, 0], 1e-30)**2
    tcomp = np.where(-divv > 0, 1 / np.maximum(-divv, 1e-300), np.inf) / 3.156e13
    cool = np.c_[cool, Gam, tcomp]
    Vb = 4 / 3 * np.pi * (edges[1:]**3 - edges[:-1]**3); wb = cool[:, 0]**2 * Vb; cb = cool[:, 0] > 1e5; okc = cb & np.isfinite(Gam)
    R["comp_over_cool_core"] = float(np.nansum((Gam * wb)[okc]) / np.nansum((cool[:, 5] * wb)[okc])); R["comp_over_cool_shells"] = {f"{rm[b]:.3g}": float(Gam[b] / cool[b, 5]) for b in range(nb) if cb[b] and np.isfinite(Gam[b])}
    np.savetxt(f"{out}/cool_{label}.csv", np.c_[edges[:-1], edges[1:], rm, cool], delimiter=",", header="r_lo,r_hi,r_mid,nH,T,LamH2,LamHD,LamOther,LamAll,tcool_over_tff,xH2,xHD,eth_per_nH,tff_Myr,ntot_per_nH,GamComp,tcomp_Myr (Lam: erg cm3/s per nH^2, + = cooling; LamOther<0 = Compton heating)", comments="# ", fmt="%.5g")
    # core-integrated rates (n_H>1e5): volume-integral of channel / compressional heating P*(-div v)
    s = d["nH"] > 1e5; vol = d["gm"] * Msun / (d["nH"] * mH / 0.76); out_c = {k: float((d[k][s] * vol[s]).sum()) for k in ("e_H2", "e_HD", "e_oth", "e_all")}; out_c["Eth_dot_scale"] = float((d["eth"][s] * vol[s]).sum())
    out_c["e_HD_gross"] = float((d["e_HD_gross"][s] * vol[s]).sum()); out_c["frac_HD_of_molecular"] = out_c["e_HD"] / max(out_c["e_HD"] + out_c["e_H2"], 1e-300); out_c["tcool_over_tff_median"] = float(np.median(tcool[s] / tff[s])); out_c["T_over_Tcmb_mw"] = float((w[s] * d["T"][s]).sum() / w[s].sum() / Tcmb)
    out_c["xHD_mw"] = float((w[s] * d["xHD"][s]).sum() / w[s].sum()); out_c["xH2_mw"] = float((w[s] * d["xH2"][s]).sum() / w[s].sum()); R["cool_core"] = out_c
# compression heating: P*(-div v) from mean radial velocity profile of the gas shells; store profile for plotting
json.dump(R, open(f"{out}/core_{label}.json", "w"), indent=1, default=float)
for k, v in R.items():
    if isinstance(v, dict) and "virial_all" in v: print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk in ("N", "M", "r90", "virial_th", "virial_rot", "virial_inf", "virial_tur", "virial_all", "alpha_noinf", "Tmw", "sig1D", "vrot_rms", "vinf_rms")}); print("   shape mass", {a: round(b, 3) for a, b in v["shape"]["mass"].items() if a in ("a", "b_a", "c_a", "triax")}, "L.e", [round(x, 2) for x in v["shape"]["mass"]["Lalign"]])
print("cool_core", R.get("cool_core"))
