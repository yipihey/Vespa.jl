# t3_profiles_plot.py <prof.h5 (t3_profiles_dump.jl)> <outprefix> : rho_DM(r), rho_gas(r) [units of mean matter density], gas/DM vs r, one curve per snapshot coloured by z.
import sys, h5py, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
f = h5py.File(sys.argv[1], "r"); G = sorted(((f[k].attrs["z"], k) for k in f), reverse=True)
zs = np.array([z for z, _ in G]); cm = plt.get_cmap("viridis"); norm = matplotlib.colors.PowerNorm(0.4, vmin=zs.min() - 0.5, vmax=zs.max())
fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.6), dpi=100, gridspec_kw=dict(left=0.055, right=0.90, top=0.88, bottom=0.12, wspace=0.28))
fb_fc = None
for z, k in G:
    g = f[k]; e = g["edges"][...]; r = np.sqrt(e[1:] * e[:-1]); c = cm(norm(z)); dm = g["rhoDM"][...]; gs = g["rhoGas"][...]; fb_fc = g.attrs["fb"] / g.attrs["fc"]
    dm = np.where(g["nDM"][...] > 0, dm, np.nan); gs = np.where(g["nGas"][...] > 0, gs, np.nan)
    kw = dict(color=c, lw=1.6, label=f"z={z:.1f}"); axs[0].loglog(r, dm, **kw); axs[1].loglog(r, gs, **kw); axs[2].loglog(r, gs / dm, **kw)
    for ax in axs:
        ax.axvline(g.attrs["dxmin"], color=c, ls=":", lw=0.9, ymax=0.08)
        if np.isfinite(g.attrs["R200"]): ax.axvline(g.attrs["R200"], color=c, ls="--", lw=0.9, ymin=0.92)
    for ax in axs: ax.plot([g.attrs["dmoff"]], [0.0], marker="^", color=c, ms=6, ls="none", transform=ax.get_xaxis_transform(), clip_on=False, mec="k", mew=0.4)
axs[2].axhline(fb_fc, color="k", ls="-.", lw=1, label=r"cosmic $f_b/f_c$"); axs[2].legend(fontsize=7, loc="lower right"); axs[0].legend(fontsize=7, loc="upper right")
for ax, t in zip(axs, [r"DM  $\rho_{DM}/\bar\rho_m$", r"gas  $\rho_{gas}/\bar\rho_m$ ($=\Omega_b/\Omega_m \cdot \rho_{gas}/\bar\rho_b$)", "gas / DM"]):
    ax.set_title(t, fontsize=10); ax.set_xlabel("r  [ckpc/h comoving]"); ax.grid(alpha=0.25, which="both", lw=0.3)
axs[0].set_ylabel(r"$\rho/\bar\rho_m$")
sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cm); cb = fig.colorbar(sm, ax=axs, fraction=0.02, pad=0.01); cb.set_label("z"); cb.set_ticks([20, 22, 25, 30, 40]); cb.set_ticklabels(["20", "22", "25", "30", "40"])
fig.suptitle("n1: spherical profiles about the mean position of the final n_H = 1e6 minihalo's R200 members (followed back in z); snapshots z = 40, 30, 25, 22 (run n1i, same IC/settings as n1f) and the n_H = 1e2..1e6 snapshots (z = 19.99 -> 19.92)\ndotted tick = finest cell, dashed tick = R200m, triangle = DM-centre offset; DM = all tiers, V-mass weighted; gas = leaf cells of the snapshot (limited to SNAPR around the peak)", fontsize=7.5, y=0.995)
fig.savefig(sys.argv[2] + ".png", dpi=100); plt.close(fig); Image.open(sys.argv[2] + ".png").convert("RGB").save(sys.argv[2] + ".jpg", quality=88)
