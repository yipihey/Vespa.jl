# WP-H figures:  ~/.local/share/anaconda3/bin/python3 -I plot_t2a.py  (reads WH/analysis/*.csv|h5, writes PNGs to reports/zoomlpt/)
import csv, sys, os, numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
WH = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpH"; WG = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpG"
OUT = os.path.expanduser("~/Projects/Vespa.jl/reports/zoomlpt"); A = WH + "/analysis"
def rd(p):
    with open(p) as f: return list(csv.DictReader(f))
res = rd(A + "/results.csv"); fl32 = rd(WG + "/chaos_floor.csv"); fl64 = rd(WG + "/chaos64_floor.csv")
def med(v):
    v = np.array([float(x) for x in v]); v = v[np.isfinite(v)]; return np.median(v) if len(v) else np.nan
crit = [("C1_h", "C1_h", "C1 [h]"), ("C2", "C2", "C2 |dM/M|"), ("C4_h", "C4_h", "C4 [h]"), ("C5_h", "C5_h", "C5 [h]"), ("C6_vs_allparent", "C6_fullbox", "C6 (KS)")]
def thr(c, z):
    return {"C1_h": 0.1 if z > 0 else 0.25, "C2": 0.01 if z > 0 else 0.03, "C4_h": 0.1 if z > 0 else 0.5, "C5_h": 0.1, "C6_vs_allparent": 0.02}[c]
Bs = [5, 10, 15]; zs = [1.0, 0.5, 0.0]
def sel(rows, **kw): return [r for r in rows if all(r[k] == v if k != "B" and k != "z" else float(r[k]) == v for k, v in kw.items())]
for kind in ("halo", "rand"):
    fig, ax = plt.subplots(3, 5, figsize=(19, 9.5), sharex=True)
    for i, z in enumerate(zs):
        for j, (c, fc, lab) in enumerate(crit):
            a = ax[i, j]
            for (set_, model, col, ls, name) in [("frozen", "lpt", "C0", "-", "LPT frozen"), ("auto", "lpt", "C3", "-", "LPT auto"), ("frozen", "oracle", "C0", "--", "oracle frozen"), ("auto", "oracle", "C3", "--", "oracle auto")]:
                y = [med([r[c] for r in res if r["set"] == set_ and r["model"] == model and r["tag"] == "" and float(r["B"]) == B and float(r["z"]) == z and r["target"].startswith(kind)]) for B in Bs]
                a.plot(Bs, y, ls, color=col, marker="o", ms=4, label=name)
            fl = fl64 if z == 0.0 else fl32
            y = [med([r[fc] for r in fl if float(r["B"]) == B and float(r["z"]) == z and r["kind"] == ("halo" if kind == "halo" else "random")]) for B in Bs]
            a.plot(Bs, y, ":", color="k", marker="s", ms=3, label="chaos floor")
            if kind == "halo": a.axhline(thr(c, z), color="gray", lw=1, label="threshold")
            a.set_yscale("log"); a.set_title(f"{lab}, z={z}", fontsize=9)
            if i == 2: a.set_xlabel("B [Mpc/h]"); a.set_xticks(Bs)
    ax[0, 0].legend(fontsize=7)
    fig.suptitle(f"T2a: criteria vs B (median over {'10 clusters' if kind=='halo' else '5 random points'})")
    fig.tight_layout(); fig.savefig(f"{OUT}/T2a_criteria_vs_B_{kind}.png", dpi=110); plt.close(fig)
# R_valid ratio vs time
with h5py.File(A + "/curves.h5", "r") as h:
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for k, B in enumerate(Bs):
        for set_, model, col, ls in [("frozen", "lpt", "C0", "-"), ("auto", "lpt", "C3", "-"), ("frozen", "oracle", "C0", "--"), ("auto", "oracle", "C3", "--")]:
            curves = []
            for n in range(1, 11):
                key = f"{set_}/{model}/halo{n:02d}_B{B}"
                if key in h: curves.append(h[key]["ratio_parentRv"][...]); a = h[key]["a"][...]
            if not curves: continue
            C = np.array(curves); z = 1 / a - 1
            ax[k].plot(1 + z, np.nanmedian(C, 0), ls, color=col, label=f"{set_} {model} median")
            ax[k].fill_between(1 + z, np.nanmin(C, 0), np.nanmax(C, 0), color=col, alpha=0.08 if ls == "-" else 0.0)
        ax[k].axhline(1, color="k", lw=1); ax[k].axhline(1 / 0.7, color="gray", lw=1, ls=":")
        ax[k].set_xscale("log"); ax[k].set_title(f"B = {B} (10 halos; band = min..max)"); ax[k].set_xlabel("1+z"); ax[k].invert_xaxis()
        ax[k].set_ylim(0, 4)
    ax[0].set_ylabel("R_valid(parent) / max_N |x - x_c|"); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/T2a_Rvalid_ratio.png", dpi=110); plt.close(fig)
    # C5 track
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for k, B in enumerate((10, 15)):
        for set_, model, col, ls in [("frozen", "lpt", "C0", "-"), ("auto", "lpt", "C3", "-"), ("frozen", "oracle", "C0", "--"), ("auto", "oracle", "C3", "--")]:
            curves = [h[f"{set_}/{model}/halo{n:02d}_B{B}"]["c5"][...] for n in range(1, 11) if f"{set_}/{model}/halo{n:02d}_B{B}" in h]
            if curves:
                a = h[f"{set_}/{model}/halo01_B{B}"]["a"][...]; ax[k].plot(1 / a, np.median(curves, 0), ls, color=col, label=f"{set_} {model}")
        ax[k].axhline(0.1, color="gray"); ax[k].set_yscale("log"); ax[k].set_xscale("log"); ax[k].set_title(f"zone-N COM drift vs parent, B={B}"); ax[k].set_xlabel("a")
    ax[0].set_ylabel("|COM_zoom - COM_parent| [h], median over halos"); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/T2a_C5_track.png", dpi=110); plt.close(fig)
# displacement-difference maps
with h5py.File(A + "/maps.h5", "r") as h:
    for zk in ("z0.0", "z1.0"):
        if zk not in h: continue
        g = h[zk]; x = g["xpar"][...]; c = g["centre"][...]; L = 500.0
        rel = x - c[:, None]; rel -= L * np.round(rel / L)
        keep = np.abs(rel[2]) < 8
        names = [k for k in ("frozen_lpt", "frozen_oracle", "auto_lpt", "auto_oracle") if k in g]
        fig, ax = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.4), squeeze=False)
        for a_, nm in zip(ax[0], names):
            d = np.linalg.norm(g[nm][...], axis=0) / (L / 256)
            sc = a_.scatter(rel[0][keep], rel[1][keep], c=np.maximum(d[keep], 1e-4), s=3, norm=matplotlib.colors.LogNorm(1e-3, 3), cmap="magma")
            a_.set_aspect("equal"); a_.set_title(f"halo01 B=10 {zk} {nm}\n|dx|/h (parent minus run), slab |dz|<8"); a_.set_xlabel("x - x_centre [Mpc/h]")
        plt.colorbar(sc, ax=ax[0].tolist(), shrink=0.8, label="|dx| / h_mesh")
        fig.savefig(f"{OUT}/T2a_dxmap_halo01_B10_{zk}.png", dpi=110); plt.close(fig)
print("figures written")
