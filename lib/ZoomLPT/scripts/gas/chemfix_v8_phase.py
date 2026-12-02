#!/usr/bin/env python3
# chemfix_v8_phase.py OUT.jpg SNAP_A.h5 LABEL_A STEPS_A SNAP_B.h5 LABEL_B STEPS_B [SNAP_C LABEL_C STEPS_C] -- mass-weighted T vs n_H phase diagrams (weight = cell gas mass) of chemfix_dump.jl HDF5s: panels A and B; panel 3 = mass-weighted median and 16-84 % band of T per n_H bin for all runs;
# panel 4 = densest-cell track from each run steps.csv.  T_CMB(z) marked.
import sys, csv, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, h5py, os
from PIL import Image
out = sys.argv[1]; runs = [(sys.argv[i], sys.argv[i + 1], sys.argv[i + 2]) for i in range(2, len(sys.argv) - 2, 3)]; col = ["C0", "C3", "C2"]
def wq(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]); c /= c[-1]; return np.interp(q, c, x[o])
fig, ax = plt.subplots(2, 2, figsize=(12.6, 9.6), dpi=100); axf = ax.ravel(); edges_n = np.arange(0, 8.01, 0.1); edges_T = np.linspace(1.5, 4.0, 126); st = {}
def nbar(z): return 0.76 * (0.0488911 * 0.6766**2 * 1.8785e-29) * (1 + z)**3 / 1.6735e-24
for k, (snap, lab, steps) in enumerate(runs):
    f = h5py.File(snap, "r"); A = dict(f.attrs); L = A["L"]; rho = f["g_rho"][:]; nH = A["nHm"] * rho; T = f["g_T"][:]; m = A["fb"] * rho * f["g_dx"][:]**3 * A["Omega_m"] * 2.775366e11 / A["h"] * L**3
    s = nH > 1; lnH = np.log10(nH[s]); lT = np.log10(T[s]); w = m[s]
    if k < 2:
        H, _, _ = np.histogram2d(lnH, lT, bins=[edges_n, edges_T], weights=w)
        a = axf[k]; im = a.pcolormesh(edges_n, edges_T, np.log10(np.where(H.T > 0, H.T, np.nan)), cmap="viridis", vmin=-3, vmax=np.log10(H.max()) + 0.1)
        a.set_title(f"{lab}: z={A['z']:.3f}, n_H,max={A['nHmax']:.2e}", fontsize=9); a.set_xlabel(r"log $n_H$ [cm$^{-3}$]"); a.set_ylabel("log T [K]")
        a.axhline(np.log10(2.7255 * (1 + A["z"])), color="w", ls=":", lw=1); a.text(0.1, np.log10(2.7255 * (1 + A["z"])) + 0.03, r"$T_{CMB}$", color="w", fontsize=8)
        fig.colorbar(im, ax=a, label=r"log M [M$_\odot$ per bin]")
    cen = 0.5 * (edges_n[1:] + edges_n[:-1]); med = np.full((3, len(cen)), np.nan)
    for i in range(len(cen)):
        q = (lnH >= edges_n[i]) & (lnH < edges_n[i + 1])
        if q.sum() > 20 and w[q].sum() > 0: med[:, i] = [wq(lT[q], w[q], p) for p in (0.16, 0.5, 0.84)]
    a = axf[2]; a.fill_between(cen, med[0], med[2], color=col[k], alpha=0.2); a.plot(cen, med[1], color=col[k], label=lab + " mass-wtd median (16-84 %)")
    rows = [r for r in csv.DictReader(open(steps)) if float(r["rhomax_over_mean"]) > 0]; z = np.array([float(r["z"]) for r in rows]); nh = np.array([float(r["rhomax_over_mean"]) for r in rows]) * nbar(z)
    Tp = np.array([float(r["T_at_rhomax"]) for r in rows]); xp = np.array([float(r["xH2_at_rhomax"]) for r in rows]); ok = nh > 1e2
    axf[3].plot(np.log10(nh[ok]), np.log10(Tp[ok]), color=col[k], marker=".", ms=3, lw=1, label=lab); st[lab] = (z, nh, Tp)
    f.close()
axf[2].set_xlabel(r"log $n_H$"); axf[2].set_ylabel("log T [K]"); axf[2].legend(fontsize=7); axf[2].set_title("mass-weighted T distribution per n_H bin", fontsize=9); axf[2].grid(alpha=0.2)
axf[3].set_xlabel(r"log $n_{H,max}$"); axf[3].set_ylabel("log T of the densest cell [K]"); axf[3].legend(fontsize=7); axf[3].set_title("densest-cell track through the run (steps.csv)", fontsize=9); axf[3].grid(alpha=0.2)
for a in (axf[2], axf[3]): a.axhline(np.log10(2.7255 * 22.9), color="0.5", ls=":", lw=1)
fig.tight_layout(); fig.savefig(out + ".png"); Image.open(out + ".png").convert("RGB").save(out, quality=90); os.remove(out + ".png"); print("wrote", out)
