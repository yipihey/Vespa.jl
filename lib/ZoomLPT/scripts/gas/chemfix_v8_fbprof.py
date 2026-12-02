#!/usr/bin/env python3
# chemfix_v8_fbprof.py SNAP.h5 TAG OUTDIR [R200_PC] -- baryon-fraction profiles about the SO/shrinking-sphere centre.
# f_gas(<r)=Mg/(Mg+Mdm), local rho_g/(rho_g+rho_dm), tier mass budget, f_gas vs r.  DM mass = V*Mfac/L^3 (V = DM volume, fc*total matter); gas = fb*rho*dx^3*Mfac (rho in mean-baryon units).
# Gas cells are assigned to radius by cell CENTRE; cells with dx > 0.2 r are flagged unreliable (coverage column).  CPU only.
import sys, h5py, numpy as np
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
snap, tag, out = sys.argv[1:4]; R200 = float(sys.argv[4]) if len(sys.argv) > 4 else None
f = h5py.File(snap, "r"); A = dict(f.attrs); L = A["L"]; h = A["h"]; PC = L * 1e6 / (h * (1 + A["z"])); fb = A["fb"]; fc = A["fc"]
Mfac = L**3 * A["Omega_m"] * 2.775366e11 / h
px = f["px"][:]; py = f["py"][:]; pz = f["pz"][:]; V = f["V"][:]
cp = np.array(A["cpeak"]); W = 25000.0 / PC
sel = (np.abs(px - cp[0]) < W) & (np.abs(py - cp[1]) < W) & (np.abs(pz - cp[2]) < W)
x = np.c_[px[sel], py[sel], pz[sel]]; Vs = V[sel]; del px, py, pz
Vm = V.min(); tier = np.rint(np.log(Vs / Vm) / np.log(8)).astype(np.int8); del V
mdm = Vs / L**3 * Mfac   # Msun, DM only
print(f"{tag}: z={A['z']:.3f} PC={PC:.5g} DM particles in cube {len(mdm)}, tier-0 DM mass {mdm.min():.4g} Msun, total-matter {mdm.min()/fc:.4g}")
# centre: shrinking sphere on total matter (DM weights) from densest gas cell
tree = cKDTree(x, leafsize=32, balanced_tree=False, compact_nodes=False); c = cp.copy(); r = 150.0 / PC
for _ in range(200):
    ii = np.array(tree.query_ball_point(c, r))
    if len(ii) < 1000: break
    w = mdm[ii]; c = (x[ii] * w[:, None]).sum(0) / w.sum(); r *= 0.97
    if r * PC < 3: break
print("centre", c, "offset from cpeak pc", np.linalg.norm(c - cp) * PC)
dr = np.linalg.norm(x - c, axis=1) * PC; o = np.argsort(dr); dr = dr[o]; m_o = mdm[o]; t_o = tier[o]
# R200 (total matter = DM/fc) if not given
if R200 is None:
    cm = np.cumsum(m_o) / fc; rho = cm / (4 * np.pi / 3 * np.maximum(dr, 1e-9) ** 3); rbar = A["Omega_m"] * 2.775366e11 / h * h**2 / (1 + A["z"])**-3 * 0 + 0
    rhobar = A["Omega_m"] * 2.775366e11 * h**2 * (1 + A["z"]) ** 3 / 1e18 * 1.0   # Msun/pc^3 physical, (2.775e11 h^2 Msun/Mpc^3)
    n = np.arange(1, len(dr) + 1); ok = n > 50; ab = np.where(ok & (rho >= 200 * rhobar))[0]; be = np.where(ok & (rho < 200 * rhobar))[0]; be = be[be > ab[0]]; R200 = dr[be[0] - 1]
print(f"R200 = {R200:.2f} pc")
gx = np.c_[f["g_x"][:], f["g_y"][:], f["g_z"][:]]; dxg = f["g_dx"][:]; rg = f["g_rho"][:]
gr = np.linalg.norm(gx - c, axis=1) * PC; mg = fb * rg * dxg**3 * Mfac; dxpc = dxg * PC
rhobar_m = A["Omega_m"] * 2.775366e11 * h**2 * (1 + A["z"]) ** 3 / 1e18   # Msun/pc^3 physical
edges = np.logspace(np.log10(0.1), np.log10(min(20 * R200, 20000)), 41); rc = np.sqrt(edges[1:] * edges[:-1])
def cum(rr, mm, e): return np.array([mm[rr < q].sum() for q in e])
Mdm_c = np.interp(edges, dr, np.cumsum(m_o)); go = np.argsort(gr); Mg_c = np.interp(edges, gr[go], np.cumsum(mg[go]))
Mdm_s = np.diff(Mdm_c); Mg_s = np.diff(Mg_c); Vs_ = 4 * np.pi / 3 * np.diff(edges**3)
fcum = Mg_c / (Mg_c + Mdm_c); floc = Mg_s / (Mg_s + Mdm_s)
# coverage: fraction of shell volume covered by dumped gas cells (cell centres)
Vg_c = np.interp(edges, gr[go], np.cumsum((dxpc**3)[go])); cov = np.diff(Vg_c) / Vs_
# tier-0 extent
t0 = t_o == 0; r_t1 = dr[~t0].min() if (~t0).any() else np.inf
print(f"nearest non-tier-0 particle at {r_t1:.1f} pc = {r_t1/R200:.2f} R200")
print(" r[pc]      r/R200   Mgas(<r)   MDM(<r)   f_gas(<r)  f_loc    rho_g/rhobar rho_dm/rhobar  rhoDM/rhog  vol-cover")
for i in range(len(rc)):
    print(f"{rc[i]:9.3g} {rc[i]/R200:8.3g} {Mg_c[i+1]:10.4g} {Mdm_c[i+1]:10.4g} {fcum[i+1]:9.4f} {floc[i]:8.4f} {Mg_s[i]/Vs_[i]/(fb*rhobar_m):10.3g} {Mdm_s[i]/Vs_[i]/(fc*rhobar_m):10.3g} {Mdm_s[i]/Mg_s[i]:10.2f} {cov[i]:8.3f}")
i200 = np.searchsorted(edges, R200); Mg200 = np.interp(R200, gr[go], np.cumsum(mg[go])); Md200 = np.interp(R200, dr, np.cumsum(m_o))
print(f"R200: Mgas={Mg200:.4e} MDM={Md200:.4e} f_gas={Mg200/(Mg200+Md200):.4f}; Mgas/M200m(total matter=DM/fc)={Mg200/(Md200/fc):.4f}; DM/gas={Md200/Mg200:.2f} (cosmic {fc/fb:.2f})")
# radius where f_gas(<r) returns to cosmic
for nm, fr in (("cum", fcum[1:]), ("loc", floc)):
    k = np.where(fr >= fb)[0]
    print(f"first radius with f_gas({nm}) >= {fb:.3f}: " + (f"{edges[1:][k[0]] if nm=='cum' else rc[k[0]]:.3g} pc" if len(k) else "never"))
# tier budget in spheres
for q in (3, 5, 10, 20):
    rq = q * R200
    if rq > dr.max(): continue
    sm = dr < rq; mt = np.bincount(t_o[sm], weights=m_o[sm], minlength=10); Mgq = mg[gr < rq].sum()
    print(f"sphere {q} R200 = {rq:.0f} pc: DM {mt.sum():.4e} (tier fractions {np.round(mt/mt.sum(),3).tolist()}), gas {Mgq:.4e}, gas/(gas+DM)={Mgq/(Mgq+mt.sum()):.4f}, DM/gas={mt.sum()/Mgq:.2f}, gas-vol cover(sphere)={ (dxpc**3)[gr<rq].sum()/(4*np.pi/3*rq**3):.3f}")
np.savez(f"{out}/{tag}_fbprof.npz", edges=edges, rc=rc, Mg_c=Mg_c, Mdm_c=Mdm_c, fcum=fcum, floc=floc, cov=cov, R200=R200, fb=fb)
fig, ax = plt.subplots(figsize=(7.5, 5), dpi=150)
ax.semilogx(edges[1:], fcum[1:], "C0-", label=r"$f_{\rm gas}(<r)=M_g/(M_g+M_{DM})$"); ax.semilogx(rc, floc, "C1-", label=r"local $\rho_g/(\rho_g+\rho_{DM})$")
ax.axhline(fb, color="k", ls="--", label=f"cosmic $f_b$={fb:.3f}"); ax.axvline(R200, color="gray", ls=":"); ax.text(R200, 0.01, " $R_{200}$", color="gray")
ax.axvline(r_t1, color="C3", ls="-.", lw=0.8); ax.text(r_t1, 0.3, " end of tier 0", color="C3", rotation=90, va="top", fontsize=7)
ax.set_xlabel("r [pc]"); ax.set_ylabel("gas fraction"); ax.set_ylim(0, max(0.45, np.nanmax(floc[cov > 0.5]) * 1.05 if (cov > 0.5).any() else 0.45)); ax.set_xlim(0.1, edges[-1])
ax.set_title(f"{tag}  z={A['z']:.2f}  (gas shells with volume coverage <0.5 not trusted)", fontsize=8); ax.legend(fontsize=8); fig.tight_layout()
ax.axvspan(edges[1:][np.where(cov < 0.5)[0][0]] if (cov < 0.5).any() else edges[-1], edges[-1], color="0.9", zorder=0)
fig.savefig(f"{out}/{tag}_fbprof.png"); 
from PIL import Image; Image.open(f"{out}/{tag}_fbprof.png").convert("RGB").save(f"{out}/{tag}_fbprof.jpg", quality=90)
import os; os.remove(f"{out}/{tag}_fbprof.png")
