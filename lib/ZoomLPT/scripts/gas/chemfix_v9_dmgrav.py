#!/usr/bin/env python3
# chemfix_v9_dmgrav.py SNAP.h5 OUTDIR LABEL [NTHREAD] -- how much DM gravity does the L28 gas solver lose at the core?  CPU only (scipy.fft workers <= 16).
# Input: chemfix_dump.jl HDF5 of a run_gas snapshot.  Centre = cpeak attr (densest gas cell).  Units: Msun, proper pc, G Msun/pc^2 -> (km/s)^2/pc via G = 4.30091e-3.
# Per radius r (0.002..1 pc, 24/decade) it writes OUTDIR/dmgrav_LABEL.csv with
#   Mg      exact enclosed gas mass (cell-constant, 4^3 sub-sampled)
#   Mdm_p   exact enclosed DM mass from the particles (all tiers)
#   Mdm_e   enclosed mass of the DM density the GAS levels see: CIC of the particles on the level-LDM lattice (cell = dx17, P36), piecewise-constant over each cell
#           (dm_from_parent! injection for l > LDM), integrated over the sphere
#   gg, gp, ge   monopole accelerations G M/r^2 of gas / particles / effective deposit (km/s)^2/pc
#   gr_ref, gr_gat  spherical-mean radial DM acceleration from a periodic FFT solve (7-pt Laplacian, 4 pc box, k=0 removed) of the particle CIC at dx17/4 (reference)
#           and at dx17 (what a particle gathers: central-difference of the level-LDM phi; no trilinear interpolation, which smooths a little more)
# plus deficit columns dDM = 1-ge/gp, dDMg = 1-gr_gat/gr_ref, dTOT = (gp-ge)/(gg+gp) and the t_ff lengthening (1-dTOT)^-1/2.
# Also prints, for gas n_H > 1e4/1e5/1e6: the 90%-mass radius, the mass-weighted deficits, M_DM/M_gas there.
import sys, os, h5py, numpy as np
from scipy import fft as sfft
G = 4.30091e-3
snap, out, label = sys.argv[1], sys.argv[2], sys.argv[3]; nth = int(sys.argv[4]) if len(sys.argv) > 4 else 16
LDM = int(os.environ.get("DM_LDM", "17")); NB = 128; HB = 2.0   # HB: half-width (pc) of the particle cube; FFT box = 256 dx17 = 3.95 pc
f = h5py.File(snap, "r"); A = dict(f.attrs); L, h, z = A["L"], A["h"], A["z"]
PC = L * 1e6 / (h * (1 + z)); Mu = A["Omega_m"] * 2.775366e11 * L**3 / h; c = np.array(A["cpeak"])
w1 = lambda d: d - np.round(d)
N = NB * 2**LDM; dxp = PC / N                     # level-LDM cell, proper pc
def cube(keys, half, fn=lambda a: a):
    """indices of entries within `half` pc (cube) of c, chunked"""
    idx = []; n = f[keys[0]].shape[0]; CH = 20_000_000
    for s in range(0, n, CH):
        ok = np.ones(min(CH, n - s), bool)
        for i, k in enumerate(keys): ok &= np.abs(w1(f[k][s:s + CH] - c[i])) * PC < half
        idx.append(np.nonzero(ok)[0] + s)
    return np.concatenate(idx)
ip = cube(["px", "py", "pz"], HB)
ip.sort()
pos = np.array([w1(np.take(f["p" + a][:], ip) - c[i]) * PC for i, a in enumerate("xyz")])      # pc relative to the peak
V = np.take(f["V"][:], ip); mp = V * A["Omega_m"] * 2.775366e11 / h
rp = np.sqrt((pos**2).sum(0)); mDM0 = mp.min()
print(f"{label}: z={z:.4f} PC={PC:.5g} dx{LDM}={dxp:.5f} pc  particles in cube {len(ip)} (m_min {mDM0:.4f})", flush=True)
# gas cells
ig = cube(["g_x", "g_y", "g_z"], 2.0)
gpos = np.array([w1(np.take(f["g_" + a][:], ig) - c[i]) * PC for i, a in enumerate("xyz")]); gdx = np.take(f["g_dx"][:], ig) * PC
grho = np.take(f["g_rho"][:], ig); gm = A["fb"] * grho * (gdx / PC)**3 * Mu; gnH = A["nHm"] * grho
rg = np.sqrt((gpos**2).sum(0))
r = 10 ** np.arange(np.log10(0.002), 0.0 + 1e-9, 1 / 24)
def enc_points(rad, w, rr):
    o = np.argsort(rad); cs = np.concatenate([[0], np.cumsum(w[o])]); return cs[np.searchsorted(rad[o], rr, side="right")]
Mdm_p = enc_points(rp, mp, r)
# gas: sub-sample every cell 4^3 (cell-constant)
def sub_enc(cpos, cdx, cmass, rr, ns_of):
    """enclosed mass of cube cells (centre cpos[3,n], side cdx[n]) with ns^3 sub-sampling, ns chosen per cell by ns_of(rc, cdx)"""
    rc = np.sqrt((cpos**2).sum(0)); H = np.zeros(len(rr) + 1); edges = np.concatenate([[0], rr, [np.inf]])
    ns = ns_of(rc, cdx)
    for n in np.unique(ns):
        sel = np.nonzero(ns == n)[0]
        if not len(sel): continue
        o = (np.arange(n) + 0.5) / n - 0.5; oo = np.array(np.meshgrid(o, o, o, indexing="ij")).reshape(3, -1)   # sub-offsets in units of dx
        for s in range(0, len(sel), max(1, 4_000_000 // n**3)):
            ss = sel[s:s + max(1, 4_000_000 // n**3)]
            q = cpos[:, ss, None] + oo[:, None, :] * cdx[ss][None, :, None]
            rq = np.sqrt((q**2).sum(0)).ravel(); wq = np.repeat(cmass[ss] / n**3, n**3)
            H += np.histogram(rq, bins=edges, weights=wq)[0]
    return np.cumsum(H)[:-1]
Mg = sub_enc(gpos, gdx, gm, r, lambda rc, dx: np.where(rc < 2.5 * dx + r[-1], 4, 1))
# ---- the level-LDM lattice CIC (the field the gas levels see) --------------------------------------------------------------------
# lattice index of the peak and CIC cell centres at (i+0.5) dxp: place the box origin on the lattice
ic = np.floor(c * N).astype(np.int64); nbx = 256; i0 = ic - nbx // 2          # box covers lattice cells i0 .. i0+255
off = (c * N - i0)                                                              # peak position in lattice units inside the box
def cic(posu, mass, n, dxu):
    """CIC of particles at lattice-unit coordinates posu[3,n_p] (cell centres at i+0.5) onto an n^3 periodic grid; returns mass per cell"""
    g = posu - 0.5; i = np.floor(g).astype(np.int64); fr = g - i; M = np.zeros(n**3)
    for cx in (0, 1):
        for cy in (0, 1):
            for cz in (0, 1):
                w = (fr[0] if cx else 1 - fr[0]) * (fr[1] if cy else 1 - fr[1]) * (fr[2] if cz else 1 - fr[2])
                ok = np.ones(posu.shape[1], bool); ii = []
                for d, cc in enumerate((cx, cy, cz)):
                    k = i[d] + cc; ok &= (k >= 0) & (k < n); ii.append(k)
                M += np.bincount((ii[0][ok] * n + ii[1][ok]) * n + ii[2][ok], weights=(w * mass)[ok], minlength=n**3)
    return M.reshape(n, n, n)
posu = pos / dxp + off[:, None]                                                 # lattice units, box origin at cell i0 (cell i has centre i+0.5)
M17 = cic(posu, mp, nbx, 1.0)
# cell-constant enclosed mass (sub-sample inside cells; cell centres relative to the peak, pc)
ii = np.indices((nbx, nbx, nbx)).reshape(3, -1); cpos17 = ((ii + 0.5 - off[:, None]) * dxp); m17 = M17.reshape(-1)
rc17 = np.sqrt((cpos17**2).sum(0)); keep = (m17 > 0) & (rc17 < 2.6)
Mdm_e = sub_enc(cpos17[:, keep], np.full(keep.sum(), dxp), m17[keep], r, lambda rc, dx: np.where(rc < 0.15, 8, np.where(rc < 0.6, 4, 2)))
# ---- periodic FFT solves: reference (dx17/4) and gather level (dx17) ---------------------------------------------------------------
def solve_ar(Mgrid, n, hh, sub):
    """periodic Poisson (7-pt Laplacian, k=0 removed) of mass grid [pc box n^3, cell hh pc]; returns (cell-centre pos rel. peak, a_r) within `sub` pc of the peak [(km/s)^2/pc]"""
    rho = (Mgrid / hh**3).astype(np.float32); rk = sfft.rfftn(rho, workers=nth); del rho
    k = 2 * np.pi * sfft.fftfreq(n); kr = 2 * np.pi * sfft.rfftfreq(n)
    lam = (2 / hh**2) * (np.cos(k)[:, None, None] + np.cos(k)[None, :, None] + np.cos(kr)[None, None, :] - 3)
    lam[0, 0, 0] = 1.0; rk *= (4 * np.pi * G / lam).astype(np.float32); rk[0, 0, 0] = 0; del lam
    phi = sfft.irfftn(rk, s=(n, n, n), workers=nth); del rk
    m = int(np.ceil(sub / hh)) + 2; ctr = np.round(off_n).astype(int)                # sub-block about the peak cell
    sl = tuple(slice(ctr[d] - m, ctr[d] + m + 1) for d in range(3)); ph = phi[tuple(slice(ctr[d] - m - 1, ctr[d] + m + 2) for d in range(3))]
    ar = []; pos_ = []
    gx = [-(ph[2:, 1:-1, 1:-1] - ph[:-2, 1:-1, 1:-1]) / (2 * hh), -(ph[1:-1, 2:, 1:-1] - ph[1:-1, :-2, 1:-1]) / (2 * hh), -(ph[1:-1, 1:-1, 2:] - ph[1:-1, 1:-1, :-2]) / (2 * hh)]
    ax = np.arange(-m, m + 1); X = [(ctr[d] + ax + 0.5 - off_n[d]) * hh for d in range(3)]
    X0, X1, X2 = np.meshgrid(*X, indexing="ij"); R = np.sqrt(X0**2 + X1**2 + X2**2) + 1e-30
    a_r = (gx[0] * X0 + gx[1] * X1 + gx[2] * X2) / R
    return R.ravel(), -a_r.ravel()                                                 # positive = inward
def rbin_mean(R, a, rr):
    e = np.concatenate([[0], np.sqrt(rr[:-1] * rr[1:]), [np.inf]]); e = np.concatenate([[rr[0] / 10 ** (1 / 48)], np.sqrt(rr[:-1] * rr[1:]), [rr[-1] * 10 ** (1 / 48)]])
    s = np.histogram(R, bins=e, weights=a)[0]; n_ = np.histogram(R, bins=e)[0]; return s / np.maximum(n_, 1), n_
off_n = off                                                                       # lattice-unit offset for dx17 grid
Rg, ag = solve_ar(M17, nbx, dxp, 1.1); gat, ngat = rbin_mean(Rg, ag, r)
del Rg, ag
fine = 4; nf = nbx * fine; Mf = cic(posu * fine, mp, nf, 1.0)
off_n = off * fine
Rf, af = solve_ar(Mf, nf, dxp / fine, 1.1); ref, nref = rbin_mean(Rf, af, r)
del Rf, af, Mf
# ---- derived ---------------------------------------------------------------------------------------------------------------------
gg = G * Mg / r**2; gp = G * Mdm_p / r**2; ge = G * Mdm_e / r**2
gp = np.where(Mdm_p >= 3 * mDM0, gp, np.nan)   # < 3 particles enclosed: deficit undefined (shot noise)
with np.errstate(all="ignore"):
    dDM = 1 - ge / gp; dDMg = 1 - gat / ref; dTOT = (gp - ge) / (gg + gp); dTOTg = (ref - gat) / (gg + ref); lng = (1 - dTOT) ** -0.5
    cols = [r, Mg, Mdm_p, Mdm_e, gg, gp, ge, ref, gat, dDM, dDMg, dTOT, dTOTg, lng, Mdm_p / Mg, ngat]
    hdr = "r_pc,Mgas,Mdm_part,Mdm_eff,g_gas,g_dm_part,g_dm_eff,g_dm_fftref,g_dm_gather,defDM_mono,defDM_gather,defTOT_mono,defTOT_gather,tff_lengthen,Mdm_over_Mgas,ncell_gather"
    os.makedirs(out, exist_ok=True)
    np.savetxt(f"{out}/dmgrav_{label}.csv", np.array(cols).T, delimiter=",", header=f"z={z:.5f} dx{LDM}_pc={dxp:.5f} nHmax={A['nHmax']:.4g} mDM={mDM0:.4f}\n" + hdr, comments="# ", fmt="%.6g")
    # core radii and mass-weighted deficits for gas n_H > thr
    print(f"{label}: nH_max={A['nHmax']:.3g}  Mdm_eff/Mdm_part at r = 0.0154/0.03/0.1/0.3/1 pc: " + " ".join(f"{np.interp(np.log(x), np.log(r), Mdm_e / Mdm_p):.3f}" for x in (0.0154, 0.03, 0.1, 0.3, 1.0)))
    for thr in (1e4, 1e5, 1e6):
        s = gnH > thr
        if s.sum() == 0: print(f"  nH>{thr:.0e}: none"); continue
        o = np.argsort(rg[s]); cm = np.cumsum(gm[s][o]); R90 = rg[s][o][np.searchsorted(cm, 0.9 * cm[-1])]
        ip_ = lambda y, x: np.interp(np.log(np.clip(x, r[0], r[-1])), np.log(r), y)
        w = gm[s]
        def mw(y):
            v = ip_(y, rg[s]); k = np.isfinite(v); return (w[k] * v[k]).sum() / w[k].sum()
        print(f"  nH>{thr:.0e}: Mgas={w.sum():.3g} Msun, R90={R90:.4f} pc | at R90: Mdm_p/Mg={ip_(Mdm_p / Mg, R90):.3f} defDM_mono={ip_(dDM, R90):.3f} defTOT_mono={ip_(dTOT, R90):.3f} defDM_gat={ip_(dDMg, R90):.3f} defTOT_gat={ip_(dTOTg, R90):.3f} tff x{ip_(lng, R90):.3f} | mass-wtd: defDM={mw(dDM):.3f} defTOT={mw(dTOT):.3f} defTOT_gat={mw(dTOTg):.3f} Mdm_p/Mg={mw(Mdm_p / Mg):.3f} g_gas/g_dm={mw(gg / gp):.2f}")
    # DM = gas crossing radius and effective smoothing: M_eff/M_part = 0.5 radius, Plummer eps
    i50 = np.where(Mdm_e / np.maximum(Mdm_p, 1e-30) >= 0.5)[0]; r50 = r[i50[0]] if len(i50) else np.nan
    ix = np.where(Mdm_p / np.maximum(Mg, 1e-30) < 1)[0]; rx = r[ix[0]] if len(ix) else np.nan
    print(f"  r(M_eff=0.5 M_part)={r50:.4f} pc = {r50 / dxp:.2f} dx{LDM};  r(M_dm=M_gas)={rx:.4f} pc;  gather-level deficit (gat/ref) at r=0.01/0.03/0.1/0.3/1 pc: " + " ".join(f"{np.interp(np.log(x), np.log(r), gat / ref):.3f}" for x in (0.01, 0.03, 0.1, 0.3, 1.0)))
