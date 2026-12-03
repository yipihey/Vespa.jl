#!/usr/bin/env python3
# chemfix_v13_core.py NPZ OUTDIR LABEL [CELLS.h5] -- section-19 core analysis of one L28h/L28i snapshot (extract npz from chemfix_v13_extract.py, cells from chemfix_v13_cells.jl).  CPU only.
# Core = gas with n_H > 0.1 n_H,max.  Writes OUTDIR/core_LABEL.csv (shell profiles), nbin_LABEL.csv (T, x_H2, cooling/heating channels vs n_H), clumps_LABEL.json, summary_LABEL.json.
# Conventions as chemfix_v10_core.py (r proper pc about the densest cell, bulk velocity = mass-weighted v of the core, v_circ from gas + DM particles, rotation about the core L axis through its COM).  Differences:
#  * mu per cell = 1/(0.82 - x_H2/2) (x_H2 = H2 mass fraction); thermal energy 3/2 N k T of translational dof only.
#  * W: (a) spherical enclosed gas+DM (as v10) and (b) pairwise gas self-gravity (random sample of NS=20000 core cells, softened by the cell sizes) + spherical DM; both reported.
#  * rho_DM(r) from particles in shells; extrapolated inward with a power law fitted at 0.03-0.3 pc (DM positions are Float32 and quantised, 0.008-0.016 pc, and m_DM = 0.024 Msun: unresolved inside ~0.03 pc).
#  * clumps: FoF of cells above a threshold (link d < 0.75 (dx_i + dx_j)), bound = M_gas > M_BE (clump mass-weighted rho, T).
#  * compressional heating (i) P(-div v) from the shell-mean v_r (as v10), (ii) P dln(rho)/dt with the contraction rate of n_H,max(t) from steps.csv (+-50 kyr linear fit of ln n_H,max).
import sys, os, json, h5py, numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from chemfix_v13_common import *
npz, out, label = sys.argv[1:4]; cells = sys.argv[4] if len(sys.argv) > 4 else None
d = np.load(npz); X = d["X"]; dx = d["dx"]; nH = d["nH"]; T = d["T"]; x2 = d["x2"]; xhd = d["xhd"]; V = d["V"]; gm = d["gm"]; P = d["P"]; mdm = d["mdm"]; z = float(d["z"]); PC = float(d["PC"]); step = float(d["step"])
nmax = nH.max(); thr = 0.1 * nmax; Tcmb = 2.725 * (1 + z); r = np.linalg.norm(X, axis=1); rp = np.linalg.norm(P, axis=1); mu = 1 / (0.82 - x2 / 2)
S = lineage(); i1e5 = np.argmax(S["nHmax"] > 1e5); ist = np.argmin(abs(S["step"] - step)); t_since = (S["t_yr"][ist] - S["t_yr"][i1e5]) / 1e3     # kyr
w_ = abs(S["t_yr"] - S["t_yr"][ist]) < 5e4; sl = np.polyfit((S["t_yr"][w_] - S["t_yr"][ist]) * 3.156e7, np.log(S["nHmax"][w_]), 1)[0]   # d ln n_Hmax / dt [1/s]
lamJ = core_state(d)[3]; R = dict(label=label, z=z, step=step, nHmax=float(nmax), t_since_1e5_kyr=float(t_since), dlnn_dt_per_Myr=float(sl * 3.156e13), lamJ_pc=float(lamJ), Tcmb=Tcmb, dxmin_pc=float(dx.min()), ncells=len(nH), nDM=len(mdm))
# enclosed masses about the peak
o = np.argsort(r); cg = np.cumsum(gm[o]); rs = r[o]; od = np.argsort(rp); cd = np.cumsum(mdm[od]); ps = rp[od]
def enc(cs, rsrt, x):
    k = np.searchsorted(rsrt, x, side="right"); return np.where(k == 0, 0.0, cs[np.maximum(k - 1, 0)])
Mg = lambda x: enc(cg, rs, x); Md = lambda x: enc(cd, ps, x)
core = nH > thr; m = gm[core]; M = m.sum(); R["M_core"] = float(M); R["N_core"] = int(core.sum())
R["r90"] = float(np.percentile(r[core], 90)); o_ = np.argsort(r[core]); R["r_half"] = float(r[core][o_][np.searchsorted(np.cumsum(m[o_]), 0.5 * M)]); R["rrms"] = float(np.sqrt((m * r[core]**2).sum() / M))
mw = lambda q: float((m * q[core]).sum() / M)
R["T_core"] = mw(T); R["xH2_core"] = mw(x2); R["xHD_core"] = mw(xhd); R["T_peak"] = float(T[np.argmax(nH)]); R["n_mw_core"] = mw(nH); R["Jeans_pc_core"] = float(jeans_pc(R["n_mw_core"], R["T_core"], R["xH2_core"]))
R["tff_core_kyr"] = float(np.sqrt(3 * np.pi / (32 * Gc * R["n_mw_core"] * mH / XH)) / 3.156e10)
R["M_BE_core"] = float(1.18 * (kB * R["T_core"] / ((1 / (0.82 - R["xH2_core"] / 2)) * mH))**1.5 / (Gc**1.5 * np.sqrt(R["n_mw_core"] * mH / XH)) / Msun)
# ---- energy budget of the core
xs = X[core]; vb = (m[:, None] * V[core]).sum(0) / M; v = V[core] - vb; cm = (m[:, None] * xs).sum(0) / M; xc = xs - cm
Eth = (1.5 * m * Msun / (mu[core] * mH) * kB * T[core]).sum(); E_ = lambda vv: 0.5 * (m * (vv**2).sum(-1)).sum() * Msun * 1e10
Lv = (m[:, None] * np.cross(xc, v)).sum(0); Lh = Lv / np.linalg.norm(Lv); zz = xc @ Lh; rr = xc - zz[:, None] * Lh; rn = np.linalg.norm(rr, axis=1); ph = np.cross(Lh[None], rr) / np.maximum(rn, 1e-12)[:, None]
vph = (v * ph).sum(1); Erot = 0.5 * (m * vph**2).sum() * Msun * 1e10; Ekin = E_(v)
uu = xs / np.maximum(r[core], 1e-12)[:, None]; vr_ = (uu * v).sum(1)
edges = 10 ** np.arange(-4.0, np.log10(20.0) + 1e-9, 1 / 8); rm = np.sqrt(edges[:-1] * edges[1:]); nb = len(rm)
bb = np.clip(np.searchsorted(edges, r[core], side="right") - 1, 0, nb - 1); vrm = np.zeros(len(m))
for b in np.unique(bb): k = bb == b; vrm[k] = (m[k] * vr_[k]).sum() / m[k].sum()
Einf = 0.5 * (m * vrm**2).sum() * Msun * 1e10; Etur = max(Ekin - Erot - Einf, 0.0)
rsoft = np.maximum(r[core], 0.5 * dx[core]); Mgi = Mg(rsoft); Mdi = Md(rsoft)
Wg_sph = -(m * Msun * Gc * Mgi * Msun / (rsoft * pc)).sum(); Wd = -(m * Msun * Gc * Mdi * Msun / (rsoft * pc)).sum()
# pairwise gas self-gravity from a random sample of the core cells (unbiased estimator of sum_{i<j})
rng = np.random.default_rng(7); N = core.sum(); NS = min(20000, N); ii = rng.choice(N, NS, replace=False); ms = m[ii] * (N / NS); xp = xs[ii]; dp = dx[core][ii]; Wp = 0.0
for a in range(0, NS, 1000):
    dd = ((xp[a:a + 1000, None, :] - xp[None, :, :])**2).sum(-1) + 0.25 * (dp[a:a + 1000, None]**2 + dp[None, :]**2)
    mm = ms[a:a + 1000, None] * ms[None, :] / np.sqrt(dd); idx = np.arange(a, min(a + 1000, NS)); mm[idx - a, idx] = 0; Wp += mm.sum()
Wg_pair = -0.5 * Wp * Msun**2 * Gc / pc * 1.0       # 1/2 for double counting
W_s = Wg_sph + Wd; W_p = Wg_pair + Wd
R["budget"] = dict(Eth=Eth, Erot=Erot, Etur=Etur, Einf=Einf, Wgas_sph=Wg_sph, Wgas_pair=Wg_pair, Wdm=Wd, DM_frac_of_W_sph=Wd / W_s,
    virial_th=2 * Eth / abs(W_s), virial_rot=2 * Erot / abs(W_s), virial_tur=2 * Etur / abs(W_s), virial_inf=2 * Einf / abs(W_s), virial_all=2 * (Eth + Ekin) / abs(W_s),
    virial_th_pair=2 * Eth / abs(W_p), virial_rot_pair=2 * Erot / abs(W_p), virial_tur_pair=2 * Etur / abs(W_p), virial_all_pair=2 * (Eth + Ekin) / abs(W_p),
    sig1D=float(np.sqrt((Etur * 2 / (Msun * 1e10) / M) / 3)), vrot_rms=float(np.sqrt(2 * Erot / (Msun * 1e10) / M)), Mdm_r90=float(Md(R["r90"])), Mgas_r90=float(Mg(R["r90"])), Lh=Lh.tolist(), Lmag_Msun_kms_pc=float(np.linalg.norm(Lv)))
R["vc_r90_kms"] = float(np.sqrt(G * (Mg(R["r90"]) + Md(R["r90"])) / R["r90"])); R["vrot_over_vc_r90"] = float(R["budget"]["vrot_rms"] / R["vc_r90_kms"]); R["cs_core_kms"] = float(np.sqrt(kB * R["T_core"] / (mu[core] * mH).mean() / 1e10))
# shape
sh = {}
for nm, wt in (("mass", m), ("rho2", m * nH[core]**2)):
    cc = (wt[:, None] * xs).sum(0) / wt.sum(); dd_ = xs - cc; I = (wt[:, None, None] * dd_[:, :, None] * dd_[:, None, :]).sum(0) / wt.sum(); ev, evec = np.linalg.eigh(I); a_, b_, c_ = np.sqrt(np.maximum(ev[::-1], 0))
    sh[nm] = dict(a=float(a_), b_a=float(b_ / a_), c_a=float(c_ / a_), Lalign=[abs(float(evec[:, k] @ Lh)) for k in (2, 1, 0)])
R["shape"] = sh
# ---- shell profiles (all gas about the peak; bulk velocity of n_H > 0.01 n_Hmax gas)
c2 = nH > 0.01 * nmax; bulk = (gm[c2, None] * V[c2]).sum(0) / gm[c2].sum(); Vr = V - bulk
bi = np.clip(np.searchsorted(edges, r, side="right") - 1, -1, nb); bdm = np.clip(np.searchsorted(edges, rp, side="right") - 1, -1, nb); rows = []; rhh = X / np.maximum(r, 1e-12)[:, None]
Vsh_ = 4 / 3 * np.pi * (edges[1:]**3 - edges[:-1]**3)
for b in range(nb):
    mk = bi == b; Ndm = int((bdm == b).sum()); rdm = float(mdm[bdm == b].sum() / Vsh_[b])
    if mk.sum() < 3: rows.append([np.nan] * 20 + [Ndm, rdm]); continue
    w = gm[mk]; W = w.sum(); u = rhh[mk]; vv = Vr[mk]; mwb = lambda q: (w * q).sum() / W
    vr = (u * vv).sum(1); Lsh = (w[:, None] * np.cross(X[mk], vv)).sum(0) / W; jsp = np.linalg.norm(Lsh); Lhs = Lsh / max(jsp, 1e-30); vrm_ = mwb(vr)
    phs = np.cross(Lhs[None, :], u); pn = np.linalg.norm(phs, axis=1); phs = phs / np.maximum(pn, 1e-12)[:, None]; vphm = mwb((vv * phs).sum(1)); res = vv - vrm_ * u - vphm * phs; sig3 = np.sqrt(mwb((res**2).sum(1)))
    rho_c = W * Msun / (Vsh_[b] * pc**3); Ts = mwb(T[mk]); cs2 = kB * Ts / (mwb(mu[mk]) * mH) / 1e10; Mt = Mg(edges[b + 1]) + Md(edges[b + 1]); vc = np.sqrt(G * Mt / rm[b])
    MBE = 1.18 * (cs2 * 1e10)**1.5 / (Gc**1.5 * np.sqrt(rho_c)) / Msun
    rows.append([mwb(nH[mk]), Ts, Mg(edges[b + 1]), Md(edges[b + 1]), Mg(edges[b + 1]) / MBE, cs2 / (G * Mt / rm[b]), jsp, abs(vphm) / vc, vrm_ / (np.sqrt(2) * vc), sig3, sig3 / np.sqrt(3) / vc, vrm_, vphm, np.sqrt(cs2), vc, mwb(x2[mk]), mwb(xhd[mk]), W / Vsh_[b], mk.sum(), mwb(dx[mk]), Ndm, rdm])
rows = np.array(rows, float)
hdr = "r_lo,r_hi,r_mid,nH,T,Mgas_in,Mdm_in,Mgas_over_MBE,cs2_over_GM_r,j_kms_pc,vrot_over_vc,vr_over_vff,sig3D_kms,sig1D_over_vc,vr_kms,vrot_kms,cs_kms,vc_kms,xH2,xHD,rho_gas_Msun_pc3,Ncells,dx_pc,Ndm_shell,rho_dm_Msun_pc3"
np.savetxt(f"{out}/core_{label}.csv", np.c_[edges[:-1], edges[1:], rm, rows], delimiter=",", header=f"z={z:.5f} nHmax={nmax:.4g}\n" + hdr, comments="# ", fmt="%.5g")
# ---- DM vs gas.  DM particles (0.024 Msun, Float32 positions quantised to 0.008-0.016 pc) resolve the profile only outside ~0.03 pc, so: measured where N_DM >= 20, otherwise extrapolated inward from the annulus 0.03-0.06 pc
# with a density slope s = 1 (shallow cusp, chemfix_v12) and s = 2 (isothermal; upper bound).  r_cross = radius where rho_gas(r) = rho_DM(r); n_H,cross = shell-mean n_H there.
rg = rows[:, 17]; okg = np.isfinite(rg) & (rg > 0); ann = (rp > 0.03) & (rp < 0.06); rho_ref = mdm[ann].sum() / (4 / 3 * np.pi * (0.06**3 - 0.03**3)); Mdref = Md(0.03); r90 = R["r90"]
dmR = dict(Ndm_r90=int((rp < r90).sum()), Mdm_r90_particles=float(Md(r90)), Mgas_r90=float(Mg(r90)), Mdm_0p03=float(Mdref), Ndm_0p03=int((rp < 0.03).sum()), rho_dm_ref_0p03_0p06=float(rho_ref), ratio_Mdm_Mgas_r90_particles=float(Md(r90) / Mg(r90)))
dmR["ratio_Mdm_Mgas_r90_extrap"] = {f"s={sd}": float(Mdref * (r90 / 0.03)**(3 - sd) / Mg(r90)) if r90 < 0.03 else float(Md(r90) / Mg(r90)) for sd in (1, 2)}
cross = {}
for sd in (1, 2):
    rd = rho_ref * (rm / 0.045)**(-sd); rd = np.where(rm > 0.03, np.where(rows[:, 20] >= 10, rows[:, 21], rd), rd); q = np.where(okg, rg / rd, np.nan)    # measured shell where resolved (>=10 particles), else extrapolation
    fin = np.where(np.isfinite(q))[0]
    # gas-dominated inside r_x: outermost radius with rho_gas > rho_DM, scanning outward from the centre; n_H,cross = shell n_H there
    gdm = fin[q[fin] > 1]
    if len(gdm): j = gdm.max(); cross[f"s={sd}"] = dict(r_cross_pc=float(rm[j]), nH_cross=float(rows[j, 0]))
    else: cross[f"s={sd}"] = dict(r_cross_pc=None, nH_cross=None)
dmR["cross"] = cross; dmR["ratio_by_shell_nH"] = {f"{rows[b,0]:.3g}": float(rows[b, 21] / rg[b]) for b in range(nb) if okg[b] and rows[b, 20] >= 10 and rows[b, 0] > 1e3}
R["dm"] = dmR
# ---- clumps
def fof(sel, link=0.75):
    xx = X[sel]; ddx = dx[sel]; tr = cKDTree(xx); I = []; J = []
    for lv in np.unique(ddx):                          # pair (i, j) with dx_i >= dx_j is linked if d < link (dx_i + dx_j) <= 2 link dx_i: query from the coarser cell only
        idx = np.where(ddx == lv)[0]; res = cKDTree(xx[idx]).sparse_distance_matrix(tr, 2 * link * lv * 1.0001, output_type="ndarray"); i_, j_, d_ = res["i"], res["j"], res["v"]
        k = (ddx[j_] <= lv * 1.0001) & (d_ < link * (lv + ddx[j_])); I.append(idx[i_[k]]); J.append(j_[k])
    I = np.concatenate(I); J = np.concatenate(J); nc, lab = connected_components(coo_matrix((np.ones(len(I)), (I, J)), shape=(len(xx),) * 2), directed=False); return nc, lab
R["clumps"] = {}
for fr in (0.1, 0.01):
    sel = np.where(nH > fr * nmax)[0]; nc, lab = fof(sel); mc = np.bincount(lab, weights=gm[sel]); lst = []; ordl = np.argsort(lab, kind="stable"); bnd = np.searchsorted(lab[ordl], np.arange(nc + 1)); nbound = 0
    def props(k):
        q = sel[ordl[bnd[k]:bnd[k + 1]]]; wq = gm[q]; rho_q = (wq * nH[q]).sum() / wq.sum() * mH / XH; Tq = (wq * T[q]).sum() / wq.sum(); muq = (wq * mu[q]).sum() / wq.sum(); cs = np.sqrt(kB * Tq / (muq * mH))
        return q, wq, Tq, cs, 1.18 * cs**3 / (Gc**1.5 * np.sqrt(rho_q)) / Msun
    for k in np.argsort(mc)[::-1]:
        if mc[k] < 1e-3 * M: break                     # components below 1e-3 of the core mass are ignored in the counts
        q, wq, Tq, cs, MBE = props(k); nbound += int(wq.sum() > MBE)
        if len(lst) < 12:
            pk = q[np.argmax(nH[q])]; cmq = (wq[:, None] * X[q]).sum(0) / wq.sum(); Rq = np.sqrt((wq * ((X[q] - cmq)**2).sum(1)).sum() / wq.sum()); vq = (wq[:, None] * V[q]).sum(0) / wq.sum(); sg = np.sqrt((wq * ((V[q] - vq)**2).sum(1)).sum() / wq.sum() / 3)
            lst.append(dict(M=float(wq.sum()), ncell=int(len(q)), nmax=float(nH[q].max()), r_peak_pc=float(np.linalg.norm(X[pk])), pos=X[pk].tolist(), M_BE=float(MBE), bound=bool(wq.sum() > MBE), T=float(Tq), Rrms_pc=float(Rq), sig1D_kms=float(sg), alpha_vir=float((5 * (cs**2 / 1e10 + sg**2) * Rq / (G * wq.sum())) if Rq > 0 else np.nan)))
    R["clumps"][f"{fr}"] = dict(n_total=int(nc), n_M_gt_1em3Mcore=int((mc > 1e-3 * M).sum()), n_bound=nbound, list=lst)
# ---- cooling / heating from the per-cell channel file
if cells and os.path.exists(cells):
    g = h5py.File(cells, "r"); c_ = {k: g[k][:] for k in g}; Tc_ = g.attrs["Tcmb"]
    fcmb = (1 - np.exp(128.5 / c_["T"] - 128.5 / Tc_)) / (1 - np.exp(-128.5 / Tc_)); c_["e_HD_gross"] = c_["e_HD"].copy(); c_["e_HD"] = c_["e_HD"] * fcmb; c_["e_all"] = c_["e_all"] - c_["e_HD_gross"] + c_["e_HD"]
    rho_g = c_["nH"] * mH / XH; tff = np.sqrt(3 * np.pi / (32 * Gc * rho_g)); vol = c_["gm"] * Msun / rho_g; Gam = c_["ntot"] * kB * c_["T"] * sl      # compressional heating from the n_Hmax contraction rate, erg/cm3/s
    tcool = np.where(c_["e_all"] > 0, c_["eth"] / np.maximum(c_["e_all"], 1e-300), np.inf); cr_ = c_["nH"] > thr
    chan = lambda k, s: float((c_[k][s] * vol[s]).sum()); Rc = {}
    for nm, s in (("core", cr_), ("n>1e3", c_["nH"] > 1e3), ("n>1e6", c_["nH"] > 1e6)):
        if s.sum() < 3: continue
        Rc[nm] = dict(L_H2=chan("e_H2", s), L_HD=chan("e_HD", s), L_other=chan("e_oth", s), L_all=chan("e_all", s), H_3b=chan("h3b", s), H_3b_raw=chan("h3b_raw", s), L_diss=chan("cdis", s), Gam_steps=float((Gam[s] * vol[s]).sum()), Eth=float((c_["eth"][s] * vol[s]).sum()),
            tcool_over_tff_median=float(np.median(tcool[s] / tff[s])), xHI_mw=float((c_["gm"][s] * c_["nHI"][s] / c_["nH"][s]).sum() / c_["gm"][s].sum()))
    R["cooling"] = Rc; R["xe_core_mw"] = float((c_["gm"][cr_] * c_["xe"][cr_]).sum() / c_["gm"][cr_].sum())
    # n_H bins (0.25 dex): mass-weighted per-nH^2 rates
    eb = 10 ** np.arange(3, np.log10(nmax) + 0.25, 0.25); rows2 = []
    for k in range(len(eb) - 1):
        s = (c_["nH"] >= eb[k]) & (c_["nH"] < eb[k + 1])
        if s.sum() < 5: continue
        w = c_["gm"][s]; mw2 = lambda q: float((w * q[s]).sum() / w.sum()); n2 = c_["nH"]**2
        rows2.append([np.sqrt(eb[k] * eb[k + 1]), s.sum(), w.sum(), mw2(c_["T"]), mw2(c_["xe"]), mw2(c_["xH2"]), mw2(c_["xHD"]), mw2(c_["e_H2"] / n2), mw2(c_["e_HD"] / n2), mw2(c_["e_oth"] / n2), mw2(c_["e_all"] / n2), mw2(c_["h3b"] / n2), mw2(c_["h3b_raw"] / n2), mw2(c_["cdis"] / n2), mw2(Gam / n2),
                      float(np.median(tcool[s] / tff[s])), mw2(tff) / 3.156e10, float(np.percentile(c_["T"][s], 16)), float(np.percentile(c_["T"][s], 84))])
    np.savetxt(f"{out}/nbin_{label}.csv", np.array(rows2), delimiter=",", header="nH,Ncell,Mgas,T,xe,xH2,xHD,LamH2,LamHD,LamOther,LamAll,H3b,H3b_raw,Ldiss,Gam_steps,tcool_over_tff,tff_kyr,T16,T84 (Lam,H,Gam: erg cm3/s per nH^2; Gam = n_tot k T dln(nHmax)/dt)", comments="# ", fmt="%.5g")
json.dump(R, open(f"{out}/summary_{label}.json", "w"), indent=1, default=float)
b = R["budget"]; print(f"{label}: z={z:.4f} nHmax={nmax:.3e} t+{t_since:.0f}kyr M(>nmax/10)={M:.3f} r90={R['r90']:.4g} r_half={R['r_half']:.4g} lamJ={lamJ:.4g} T={R['T_core']:.0f} xH2={R['xH2_core']:.3f} xHD={R['xHD_core']:.2e} 2K/W th/rot/tur/all (sph) = {b['virial_th']:.2f}/{b['virial_rot']:.2f}/{b['virial_tur']:.2f}/{b['virial_all']:.2f} (pair) {b['virial_th_pair']:.2f}/{b['virial_rot_pair']:.2f}/{b['virial_all_pair']:.2f}")
print("DM", {k: v for k, v in R["dm"].items() if k != "ratio_by_shell_nH"}); print("clumps", {k: (v["n_total"], v["n_bound"], v["n_M_gt_1em3Mcore"]) for k, v in R["clumps"].items()}); print("cool core", R.get("cooling", {}).get("core"))
