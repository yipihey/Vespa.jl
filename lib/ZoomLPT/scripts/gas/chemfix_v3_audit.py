#!/usr/bin/env python3
# chemfix_v3_audit.py SNAP.h5 HALOS.npy -- resolution audit of the C run at one snapshot (numbers only). CPU.
import sys, h5py, numpy as np
from scipy.spatial import cKDTree
f = h5py.File(sys.argv[1], "r"); A = dict(f.attrs); L = A["L"]; h = A["h"]; z = A["z"]; PC = L * 1e6 / (h * (1 + z))
H = np.load(sys.argv[2]); H = H[np.isfinite(H[:, 5])]; host = H[0]; hc = host[2:5]; R200 = host[5]; cp = np.array(A["cpeak"])
Rho_c = 2.775366e11; Mu = A["Omega_m"] * Rho_c / h                     # Msun per (Mpc/h)^3 of matter
V = f["V"][:]; Vmin = V.min(); tier0 = V < 2 * Vmin
mDM = Vmin * Mu                                                          # V already x f_c (CDM carries f_c of the matter)
print(f"z={z:.4f} nHmax={A['nHmax']:.3e} PC={PC:.4g} pc per box unit; R200={R200:.1f} pc M200m={host[6]:.3e}; N tier0={tier0.sum()}")
print(f"m_DM(tier0, CDM) = {mDM:.3f} Msun   (= matter-weighted {mDM/A['fc']:.3f} Msun incl. baryon share); tier-0 spacing {Vmin**(1/3)*1e3:.3f} ckpc/h")
import os
lstat = 5; NREF = float(os.environ.get('AUDIT_NREF', 32)); MEXP = float(os.environ.get('AUDIT_MASSEXP', 0.0));   # run's GAS_NREF / GAS_MASSEXP (Enzo convention 2^(e (l-lstat)) for l>lstat)
fc = A["fc"]; dx0 = L / 112                          # level-0 cell, Mpc/h
cellthr = NREF * (dx0 / 2**lstat) ** 3 / Vmin                            # threshold [tier-0 masses per cell] = NREF * (mean CDM mass in a level-lstat cell)/m_DM
print(f"DM refinement threshold: {cellthr:.1f} tier-0 masses per cell (NREF={NREF} x (dx_lstat^3 / V_p0)), constant for all l > {lstat}" if MEXP == 0 else f"DM refinement threshold at l=lstat: {cellthr:.1f} tier-0 masses per cell, x 2^({MEXP}(l-{lstat})) at deeper levels (GAS_MASSEXP)")
px = np.c_[f["px"][:], f["py"][:], f["pz"][:]][tier0]; tr = cKDTree(px)
gx = np.c_[f["g_x"][:], f["g_y"][:], f["g_z"][:]]; gl = f["g_l"][:].astype(int); gdx = f["g_dx"][:]; rho = f["g_rho"][:]; nH = A["nHm"] * rho; T = f["g_T"][:]
def dxl(l): return dx0 / 2**l * 1e6 / h / (1 + z)                        # proper pc
print("level: dx [pc proper]: " + ", ".join(f"{l}:{dxl(l):.4g}" for l in range(5, 19)))
ldm = 17
print(f"DM smoothing (cell size at ldm={ldm}): {dxl(ldm):.4f} pc proper (= {dxl(ldm)/R200:.1e} R200); level 18 = {dxl(18):.4f} pc")
r = np.linalg.norm(gx - hc, axis=1) * PC
edges = R200 * np.array([0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 14.7])
rp = np.linalg.norm(px - hc, axis=1) * PC
print("\nshell [R200]      r [pc]      Ncell  finest l (dx pc)  median l (vol-wt) dx   cells/R200 (finest, median)  tier0 N/cell @finest  @median   gas od>450 frac(vol)")
for a, b in zip(edges[:-1], edges[1:]):
    m = (r >= a) & (r < b); Vc = gdx[m] ** 3; lv = gl[m]
    if m.sum() == 0: continue
    lmin = lv.max(); o = np.argsort(lv); cw = np.cumsum(Vc[o]) / Vc.sum(); lmed = lv[o][np.searchsorted(cw, 0.5)]
    Vsh = 4 * np.pi / 3 * (b**3 - a**3) / PC**3; npart = ((rp >= a) & (rp < b)).sum(); nden = npart / Vsh        # particles per box-unit volume
    ppc = lambda l: nden * (dx0 / L / 2**l) ** 3
    od = Vc[rho[m] > 450].sum() / Vc.sum()
    print(f"{a/R200:5.2f}-{b/R200:5.2f}  {a:6.1f}-{b:6.1f}  {m.sum():8d}   {lmin:2d} ({dxl(lmin):.4g})   {lmed:2d} ({dxl(lmed):.4g})   {R200/dxl(lmin):9.0f} {R200/dxl(lmed):9.0f}   {ppc(lmin):8.2f} {ppc(lmed):8.2f}   {od:.3f}")
# Jeans / Bonnor-Ebert mass
G = 6.674e-8; kB = 1.3807e-16; mH = 1.6726e-24; Msun = 1.989e33; X = 0.76; pc = 3.0857e18
def MJ(n, Tk, mu=1.22):
    rho_g = n * mH / X; cs2 = kB * Tk / (mu * mH); lam = np.sqrt(np.pi * cs2 / (G * rho_g)); MJ_ = np.pi / 6 * rho_g * lam**3 / Msun
    MBE = 1.18 * cs2**1.5 / (G**1.5 * rho_g**0.5) / Msun; return lam / pc, MJ_, MBE
mass = rho * gdx**3
print("\nGas Jeans / Bonnor-Ebert mass vs n_H (mass-weighted median T of cells in each n_H bin; lam_J, M_J = pi/6 rho lam^3, M_BE = 1.18 cs^3/(G^1.5 rho^.5), mu=1.22, gas rho only)")
print(" log nH   <T> K   lam_J [pc]   M_J [Msun]  M_BE [Msun]   M_J/mDM   M_BE/mDM   Ncell")
for lo in np.arange(-2, 7, 0.5):
    m = (nH >= 10**lo) & (nH < 10**(lo + 0.5))
    if m.sum() < 5: continue
    o = np.argsort(T[m]); cw = np.cumsum(mass[m][o]) / mass[m].sum(); Tm = T[m][o][np.searchsorted(cw, 0.5)]; nc = 10**(lo + 0.25); lam, mj, mbe = MJ(nc, Tm)
    print(f"{lo+0.25:6.2f}  {Tm:7.0f}  {lam:9.3g}  {mj:11.4g}  {mbe:11.4g}  {mj/mDM:9.3g}  {mbe/mDM:9.3g}  {m.sum():9d}")
print("\nRadial profile about the DENSEST gas cell (16 pc from the halo centre): shell n_H (mass-wt median), T, M_J, M_J/mDM, vs DM smoothing and 0.3-1 pc fragment separations")
rc = np.linalg.norm(gx - cp, axis=1) * PC
print("   r_in-r_out [pc]   n_H(med)    T(med)   M_J[Msun]  M_J/mDM   M_BE/mDM")
rows = []
for a, b in [(0, .01), (.01, .02), (.02, .05), (.05, .1), (.1, .2), (.2, .5), (.5, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 150), (150, 500)]:
    m = (rc >= a) & (rc < b)
    if m.sum() < 5: continue
    def wmed(x): o = np.argsort(x[m]); cw = np.cumsum(mass[m][o]) / mass[m].sum(); return x[m][o][np.searchsorted(cw, 0.5)]
    nn, tt = wmed(nH), wmed(T); lam, mj, mbe = MJ(nn, tt); rows.append((b, mj / mDM))
    print(f"   {a:6.2f}-{b:6.2f}   {nn:9.3g}  {tt:7.0f}  {mj:9.3g}  {mj/mDM:8.3g}  {mbe/mDM:8.3g}")
# ---- criterion check: smooth CDM density (kNN, k=32 tier-0 particles) at the leaf cells vs the DM threshold fc*NREF*8^(l-lstat) [units of mean TOTAL matter density] ----
print("\nCriterion check: local CDM overdensity (kNN k=32) at random leaf cells per shell; l_DM = deepest level l whose parent-level test rho_dm/rho_mean(total) > fc*NREF*8^(l-1-lstat) passes (cell at level l exists if the level l-1 cell was flagged)")
rng = np.random.default_rng(1); rhobar_c = 1.0 / (Mu / Mu)                 # particle volume Vmin = mean CDM volume per particle at mean CDM density
for a, b in zip(edges[:-1], edges[1:]):
    idx = np.where((r >= a) & (r < b))[0]
    if len(idx) == 0: continue
    idx = rng.choice(idx, min(3000, len(idx)), replace=False); d, _ = tr.query(gx[idx], k=32); rk = d[:, -1]
    dcdm = 32 / (4 * np.pi / 3 * rk**3) * Vmin                           # rho_c / mean rho_c  (tier-0 particle volume = Vmin)
    thr = lambda l: fc * NREF * 8.0 ** (l - lstat) * 2.0 ** (MEXP * max(l - lstat, 0))                       # level-l test density in units of mean total matter; flag at level l -> creates level l+1
    udm = fc * dcdm                                                      # CDM density in units of mean total matter
    lpred = np.full(len(idx), lstat, int)
    for l in range(lstat, 18): lpred[udm > thr(l)] = l + 1
    ac = gl[idx]; print(f"{a/R200:5.2f}-{b/R200:5.2f}  median delta_cdm {np.median(dcdm):9.3g}  DM-criterion level: median {int(np.median(lpred))} max {lpred.max()}   actual: median {int(np.median(ac))} max {ac.max()}   frac(actual > DM-pred) {np.mean(ac > lpred):.2f}   frac(Jeans-active od>450) {np.mean(rho[idx] > 450):.3f}")
