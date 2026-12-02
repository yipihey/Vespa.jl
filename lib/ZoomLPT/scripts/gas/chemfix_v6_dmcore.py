#!/usr/bin/env python3
# chemfix_v6_dmcore.py OUTDIR TAG SNAP.h5 [TAG SNAP.h5 ...] -- test: are the compact gas cores (FoF of n_H>nth cells) seeded by individual tier-0 DM particles?
# First TAG/SNAP is the primary (figures made for it).  Tier-0 = particles with the smallest weight V.  Centre = COM of n_H>nth gas (nth = 1e5 if nH,max>=1e6 else nH,max/10).
# Per snapshot: tier-0 counts within 2/4 pc, cores (peak, M(n>1e4), M(n>1e5)), nearest tier-0 distance vs Monte Carlo (uniform random points in the 2 / 4 pc sphere against the REAL particles),
# gas mass within 0.05/0.1 pc of each peak.  Figures (primary only): rho^2-weighted n_H projections, 3 axes, depth = width, tier-0 DM as small white dots; widths 2 and 0.5 pc.
# Env: NMC (20000), NOFIG=1 (skip the particle-overlay figures; use when tier-0 has >1e7 particles).  CPU, single process.
import sys, os, h5py, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import norm
from PIL import Image
out = sys.argv[1]; pairs = list(zip(sys.argv[2::2], sys.argv[3::2])); NMC = int(os.environ.get("NMC", 20000)); FIGTAG = os.environ.get("FIGTAG", "C5b_1e7"); rng = np.random.default_rng(1)

def fof(gx, dx, sel):
    tr = cKDTree(gx[sel]); pr = tr.query_pairs(1.5 * dx[sel].max(), output_type="ndarray")
    d = np.linalg.norm(gx[sel][pr[:, 0]] - gx[sel][pr[:, 1]], axis=1); pr = pr[d < 0.75 * (dx[sel][pr[:, 0]] + dx[sel][pr[:, 1]])]
    return connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(sel),) * 2), directed=False)

def load(snap):
    f = h5py.File(snap, "r"); A = dict(f.attrs); L = A["L"]; PC = L * 1e6 / (A["h"] * (1 + A["z"]))
    gx = np.c_[f["g_x"][:], f["g_y"][:], f["g_z"][:]]; dx = f["g_dx"][:]; rho = f["g_rho"][:]; nH = A["nHm"] * rho
    Mb = A["fb"] * A["Omega_m"] * 2.775366e11 / A["h"] * L**3; mcell = rho * dx**3 * Mb
    V = f["V"][:]; t0 = V == V.min(); P = np.c_[f["px"][:], f["py"][:], f["pz"][:]][t0]
    mp = V.min() * A["Omega_m"] * 2.775366e11 / A["h"]   # tier-0 particle mass [Msun] (=99.2 for this run)
    return dict(A=A, PC=PC, gx=gx, dx=dx, nH=nH, mcell=mcell, rho=rho, P=P, mp=mp, T=f["g_T"][:], lmax=int(f["g_l"][:].max()), L=L)

def analyse(tag, snap, make_figs=False):
    D = load(snap); A = D["A"]; PC = D["PC"]; gx, dx, nH, mc, P = D["gx"], D["dx"], D["nH"], D["mcell"], D["P"]
    nth = 1e5 if A["nHmax"] >= 1e6 else A["nHmax"] / 10
    s = nH > nth; cen = (gx[s] * mc[s, None]).sum(0) / mc[s].sum()
    ptree = cKDTree(P); rp = (P - cen) * PC; rr = np.linalg.norm(rp, axis=1)
    N2 = int((rr < 2).sum()); N4 = int((rr < 4).sum()); N10 = int((rr < 10).sum())
    # cores: FoF of n_H>nth ; M(>1e4 analogue) = FoF(n>nth/10) group containing the peak
    sel = np.where(nH > nth)[0]; nc, lab = fof(gx, dx, sel); Mc = np.bincount(lab, weights=mc[sel], minlength=nc)
    sel_lo = np.where(nH > nth / 10)[0]; nc_lo, lab_lo = fof(gx, dx, sel_lo); Mlo = np.bincount(lab_lo, weights=mc[sel_lo], minlength=nc_lo)
    idx_lo = -np.ones(len(nH), int); idx_lo[sel_lo] = lab_lo
    cores = []
    for c in range(nc):
        m = sel[lab == c]; ip = m[np.argmax(nH[m])]; pk = gx[ip]
        rc = np.linalg.norm((pk - cen) * PC)
        cores.append(dict(pos=pk, nHpk=nH[ip], M5=Mc[c], M4=Mlo[idx_lo[ip]], r=rc))
    cores = [c for c in cores if c["r"] < 4.0 and c["M5"] > 0]
    pk = np.array([c["pos"] for c in cores]); dnn, inn = ptree.query(pk); dnn = dnn * PC
    # gas-only mass within 0.05, 0.1 pc of each peak (all cells, cell centres)
    gtree = cKDTree(gx)
    for c, d in zip(cores, dnn):
        for r in (0.05, 0.1):
            ii = gtree.query_ball_point(c["pos"], r / PC); c[f"Mg{r}"] = mc[ii].sum()
        c["dnn"] = d
    print(f"\n=== {tag}: z={A['z']:.3f} nH,max={A['nHmax']:.2e}, core threshold n_H>{nth:.0e}, finest cell {D['dx'].min()*PC:.4g} pc (L{D['lmax']}); m_p(tier-0)={D['mp']:.3g} Msun; centre={cen}")
    print(f"tier-0 DM particles: N(<2pc)={N2}  N(<4pc)={N4}  N(<10pc)={N10};  gas cores (FoF n_H>{nth:.0e}) within 4 pc: {len(cores)}, within 2 pc: {sum(c['r']<2 for c in cores)}")
    print(f"gas mass n_H>{nth:.0e}: {mc[s].sum():.3g} Msun total (inside 4 pc: {sum(c['M5'] for c in cores):.3g});  DM tier-0 mass in 4 pc: {N4*D['mp']:.3g} Msun")
    print(" #   r[pc]  nHpeak     M(>%.0e)  M(>%.0e)  Mg<0.05pc Mg<0.1pc  d_nn[pc]  d_nn/0.015pc   (M(>nth/10) is the FoF group containing the peak, shared between cores)" % (nth / 10, nth))
    for i, c in enumerate(sorted(cores, key=lambda c: -c["nHpk"]), 1):
        print(f"{i:2d} {c['r']:6.2f} {c['nHpk']:9.2e} {c['M4']:9.3g} {c['M5']:9.3g} {c['Mg0.05']:9.3g} {c['Mg0.1']:9.3g} {c['dnn']:9.4f} {c['dnn']/0.015:6.1f}")
    ctree = cKDTree(pk); dback = ctree.query(P[rr < 2])[0] * PC
    print(f"distinct nearest particles of the {int((rr[inn] < 2).sum())} cores inside 2 pc: {len(set(inn[rr[inn] < 2]))};  reverse: tier-0 particles inside 2 pc with a core peak within 0.03 pc: {(dback < 0.03).sum()}/{N2}, within 0.1 pc: {(dback < 0.1).sum()}/{N2};  gas mass in cores inside 4 pc / tier-0 mass inside 4 pc = {sum(c['M5'] for c in cores)/(N4*D['mp']):.3g}")
    res = {}
    for R, N in ((2.0, N2), (4.0, N4)):
        cs = [c for c in cores if c["r"] < R]; n = len(cs)
        if n == 0 or N == 0: continue
        d_obs = np.array([c["dnn"] for c in cs]); nden = N / (4 / 3 * np.pi * R**3)
        # MC: n uniform points in sphere R about the centre vs the real particles; statistic = median and mean nearest distance
        u = rng.normal(size=(NMC, n, 3)); u /= np.linalg.norm(u, axis=2, keepdims=True); u *= R * rng.random((NMC, n, 1)) ** (1 / 3)
        dm = ptree.query((cen + u.reshape(-1, 3) / PC))[0].reshape(NMC, n) * PC
        stats = {"median": (np.median(d_obs), np.median(dm, axis=1)), "mean": (d_obs.mean(), dm.mean(axis=1))}
        pois_med = (np.log(2) / (4 / 3 * np.pi * nden)) ** (1 / 3)
        line = f"R<{R:g} pc: n_cores={n}, local tier-0 number density {nden:.3g}/pc^3 (mean spacing {nden**(-1/3):.3f} pc; Poisson median nearest-d {pois_med:.3f} pc). "
        for k, (o, mcs) in stats.items():
            p = (np.sum(mcs <= o) + 1) / (NMC + 1); line += f"{k}: obs {o:.4f} vs MC {mcs.mean():.4f}+-{mcs.std():.4f} pc, p(MC<=obs)={p:.2g} ({norm.isf(p):.1f} sigma); "
        # fraction of cores within 0.03 pc (2 x force softening) of a particle
        for rcut in (0.03, 0.1):
            fo = (d_obs < rcut).sum(); fm = (dm < rcut).sum(axis=1); p = (np.sum(fm >= fo) + 1) / (NMC + 1)
            line += f"N(d<{rcut} pc): obs {fo}/{n} vs MC {fm.mean():.2f}+-{fm.std():.2f} (p={p:.2g}); "
        print(line); res[R] = d_obs
    if make_figs: figures(D, cen, cores)
    return D, cen, cores, inn

def project(D, cen, w, ax, npx):
    gx, dx, nH = D["gx"], D["dx"], D["nH"]; PC = D["PC"]; r2 = nH**2
    a1, a2 = [a for a in range(3) if a != ax]; half = w / 2 / PC; p = w / npx / PC; lo = cen - half; hi = cen + half
    m = np.ones(len(dx), bool)
    for a in range(3): m &= (gx[:, a] + dx / 2 > lo[a]) & (gx[:, a] - dx / 2 < hi[a])
    i = np.where(m)[0]; ov = np.minimum(gx[i, ax] + dx[i] / 2, hi[ax]) - np.maximum(gx[i, ax] - dx[i] / 2, lo[ax])
    l1 = np.round((gx[i, a1] - dx[i] / 2 - lo[a1]) / p).astype(int); l2 = np.round((gx[i, a2] - dx[i] / 2 - lo[a2]) / p).astype(int)
    c1 = np.maximum(1, np.round((gx[i, a1] + dx[i] / 2 - lo[a1]) / p).astype(int) - l1); c2 = np.maximum(1, np.round((gx[i, a2] + dx[i] / 2 - lo[a2]) / p).astype(int) - l2)
    wgt = r2[i] * ov * (dx[i] / p) ** 2 / (c1 * c2); acc = [np.zeros(npx * npx) for _ in range(2)]; vals = [np.ones(len(i)), nH[i]]
    for a in range(int(c1.max())):
        for b in range(int(c2.max())):
            g = (a < c1) & (b < c2); ii = l1 + a; jj = l2 + b; g &= (ii >= 0) & (ii < npx) & (jj >= 0) & (jj < npx); k = jj[g] * npx + ii[g]
            for q in range(2): acc[q] += np.bincount(k, weights=(wgt * vals[q])[g], minlength=npx * npx)
    with np.errstate(divide="ignore", invalid="ignore"): return (acc[1] / acc[0]).reshape(npx, npx), a1, a2

def figures(D, cen, cores):
    PC = D["PC"]; dxmin = D["dx"].min() * PC; P = D["P"]; names = "xyz"
    for w, tag in [(float(x), f"w{x}pc") for x in os.environ.get("FIG_ZW", "2,0.5").split(",")]:
        npx = int(np.ceil(w / dxmin)); fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.3), dpi=100, gridspec_kw=dict(left=0.01, right=0.92, top=0.93, bottom=0.01, wspace=0.03))
        d = (P - cen) * PC; inb = np.all(np.abs(d) < w / 2, axis=1); li = []; Ps = []
        for a in range(3):
            im, a1, a2 = project(D, cen, w, a, npx)
            with np.errstate(divide="ignore", invalid="ignore"): li.append(np.log10(np.where(im > 0, im, np.nan)))
            Ps.append((a1, a2))
        fin = np.concatenate([x[np.isfinite(x)] for x in li]); lo, hi = np.percentile(fin, [1, 99.9]); cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("0.8")
        for a in range(3):
            ax = axs[a]; a1, a2 = Ps[a]; imh = ax.imshow(li[a], origin="lower", extent=[-w / 2, w / 2] * 2, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            ax.plot(d[inb, a1], d[inb, a2], ".", color="w", ms=3 if w > 1 else 6, mew=0, alpha=0.9); ax.set_xlim(-w / 2, w / 2); ax.set_ylim(-w / 2, w / 2)
            ax.set_xticks([]); ax.set_yticks([]); Lb = 0.5 if w > 1 else 0.1
            ax.plot([-0.42 * w, -0.42 * w + Lb], [-0.42 * w] * 2, "w-", lw=3); ax.text(-0.42 * w, -0.40 * w, f"{Lb:g} pc", color="w", fontsize=9, va="bottom")
            ax.set_title(f"along {names[a]}; {inb.sum()} tier-0 DM particles in the {w:g} pc cube (white dots)", fontsize=9)
        cb = fig.colorbar(imh, ax=axs, fraction=0.02, pad=0.01); cb.set_label(r"log $\langle n_H\rangle_{\rho^2}$ [cm$^{-3}$]", fontsize=8)
        name = f"{out}/{FIGTAG}_dmoverlay_{tag}"; fig.savefig(name + ".png", dpi=100); plt.close(fig)
        Image.open(name + ".png").convert("RGB").save(name + ".jpg", quality=90); os.remove(name + ".png"); print("wrote", name + ".jpg")

if __name__ == "__main__":
    os.makedirs(out, exist_ok=True); R = []
    for k, (tag, snap) in enumerate(pairs): R.append(analyse(tag, snap, make_figs=(k == 0 and not os.environ.get("NOFIG"))))
