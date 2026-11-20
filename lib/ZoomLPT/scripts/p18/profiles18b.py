import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
B = "/zpool/nvme/data/tabel_scratch/deepzoom/"
h = 0.6766
runs = [  # label, file, color (ordinal blue ramp light->dark), linestyle, finest cell kpc/h
    ("L25  14.8 M☉ particles", B+"p16/anaB.json", "#86b6ef", "-", 0.122),
    ("L26  1.85 M☉", B+"p16/anaA.json", "#2a78d6", "-", 0.122),
    ("L26  finer force (0.061 kpc/h cell)", B+"p16/anaC.json", "#2a78d6", (0,(4,2)), 0.061),
    ("L27  0.23 M☉", B+"p17/p17b/ana/anaL27.json", "#0d366b", "-", 0.122),
    ("L28  P18 (deposit bug, superseded)", B+"p18/ana/anaL28.json", "#e8a98a", (0,(1,1.5)), 0.122),
    ("L28b 0.029 M☉ (P18b, deposit fix)", B+"p18/ana_b/anaL28b.json", "#c2410c", "-", 0.122),
]
REF = "L27  0.23 M☉"
ink, ink2, grid = "#1a1a19", "#5c5b55", "#e4e3dd"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2, "text.color": ink})
fig, ax = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True, gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.06, "wspace": 0.22})
data = {}
for lab, f, c, ls, cell in runs:
    d = json.load(open(f)); s = d["snapshots"]["snap_Mcross.h5"]; p = s["profile"]
    r = np.array(p["r"]) * 1e3; n = np.array(p["n"], float); rho = np.array(p["rho_over_rhom"])
    q = r[1] / r[0]; redge = r * np.sqrt(q)
    M = np.cumsum(n) * d["mp0_hMsun"] / h
    data[lab] = dict(r=r, rho=np.where(n > 0, rho, np.nan), redge=redge, M=np.where(M > 0, M, np.nan),
                     z=s["z"], R200=s["R200m"]*1e3, M200=s["M200m_Msun"], N200=s["N200"], rp=s["r_power_hMpc"]*1e3, c=c, ls=ls, cell=cell)
ref = data[REF]
for lab, *_ in runs:
    D = data[lab]
    kw = dict(color=D["c"], ls=D["ls"], lw=2)
    ax[0,0].loglog(D["r"], D["rho"], label=f'{lab}  (z={D["z"]:.2f}, N$_{{200}}$={D["N200"]:,})', **kw)
    ax[0,1].loglog(D["redge"], D["M"], **kw)
    ax[1,0].semilogx(D["r"], D["rho"]/ref["rho"], **kw)
    ax[1,1].semilogx(D["redge"], D["M"]/ref["M"], **kw)
    for j in (0, 1):  # Power radius marker
        x = D["rp"]; y = np.interp(np.log(x), np.log(D["r"] if j==0 else D["redge"]), D["rho"] if j==0 else D["M"])
        ax[0,j].plot([x], [y], marker="o", ms=8, mfc=D["c"], mec="white", mew=2, zorder=5)
R200 = ref["R200"]
for a in ax.ravel():
    a.axvline(R200, color=ink2, lw=1, ls=":"); a.axvline(0.122, color=ink2, lw=1, ls="--", alpha=0.6)
    a.grid(True, which="major", color=grid, lw=0.8); a.set_axisbelow(True)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
for a in ax[1]:
    a.axhspan(0.9, 1.1, color=grid, alpha=0.7, lw=0); a.axhline(1, color=ink2, lw=0.8)
    a.set_ylim(0.4, 1.6); a.set_xlabel("comoving radius r  [kpc/h]")
ax[0,0].set_ylabel(r"density  $\rho/\bar\rho_m$"); ax[0,1].set_ylabel(r"enclosed mass  $M(<r)$  [M$_\odot$]")
ax[1,0].set_ylabel("ratio to L27"); ax[1,1].set_ylabel("ratio to L27")
ax[0,0].set_xlim(0.012, 18)
ax[0,0].text(R200*1.06, 2e2, r"R$_{200m}$", color=ink2, fontsize=9); ax[0,0].text(0.122*1.06, 2e2, "finest cell\n0.122 kpc/h", color=ink2, fontsize=9)
ax[1,0].text(0.014, 1.12, "±10 %", color=ink2, fontsize=9)
ax[0,0].legend(frameon=False, fontsize=9, loc="lower left")
ax[0,1].text(0.02, 0.97, "dots: Power (2003) convergence radius of each run", transform=ax[0,1].transAxes, va="top", color=ink2, fontsize=9)
fig.suptitle("3σ minihalo at its first 10$^6$ M$_\odot$ moment (L25–L27 z ≈ 15.75, L28b z = 15.72): density and enclosed mass at four particle masses", fontsize=11, x=0.07, ha="left")
fig.savefig(B+"p18/figs/profiles_Mcross_L28b.png", dpi=200, bbox_inches="tight")
fig.savefig(B+"p18/figs/profiles_Mcross_L28b.jpg", dpi=100, bbox_inches="tight", pil_kwargs={"quality": 88})
print({k: (round(v["M200"]), round(v["R200"],3), round(v["rp"],4)) for k, v in data.items()})
