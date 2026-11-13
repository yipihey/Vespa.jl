# P12 figures: density projections at z = 35 and 28; Lagrangian q-space maps of the traced particles coloured by final radius.
#   python3 plot_p12.py <run1 dir> <tag> <analysis dir> <fig dir>
import sys, os, json, h5py, numpy as np, tomllib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
wd, tag, an, fd = sys.argv[1:5]; os.makedirs(fd, exist_ok=True)
cfg = tomllib.load(open(os.path.join(wd, "run.toml"), "rb")); RL = cfg["R_L"]
J = json.load(open(os.path.join(an, "p12_analysis.json")))["objects"]
def proj(zz, half, nb=400):
    c = np.array(J[str(zz)]["centre_RL"]) * RL
    with h5py.File(os.path.join(wd, tag, "snap_z%03d.h5" % zz), "r") as h:
        x = np.array(h["xrel"], dtype=np.float64); V = np.array(h["V"])
    m = (np.abs(x - c) < half * RL).all(axis=1); p = (x[m] - c) / RL; w = V[m] / RL ** 3
    return p, w
fig, ax = plt.subplots(2, 3, figsize=(15, 9.6), constrained_layout=True)
for r, zz in enumerate((35, 28)):
    half = 60; p, w = proj(zz, half)
    for k, (a, b, nm) in enumerate(((0, 1, "x-y"), (0, 2, "x-z"), (1, 2, "y-z"))):
        H, xe, ye = np.histogram2d(p[:, a], p[:, b], bins=300, range=[[-half, half]] * 2, weights=w)
        H = H / ((2 * half / 300) ** 2 * 2 * half)                     # mean density / rho_m along the line of sight (+-60 R_L)
        im = ax[r, k].imshow(H.T + 1e-3, origin="lower", extent=[-half, half, -half, half], norm=LogNorm(vmin=0.3, vmax=max(H.max(), 10)), cmap="magma")
        ax[r, k].set_title("z = %d, %s (mean rho/rho_m along 120 R_L)" % (zz, nm)); ax[r, k].set_xlabel("%s [R_L]" % nm[0]); ax[r, k].set_ylabel("%s [R_L]" % nm[2])
    fig.colorbar(im, ax=ax[r, :], shrink=0.8)
fig.savefig(os.path.join(fd, "P12_density_projection.png"), dpi=110)
fig, ax = plt.subplots(2, 3, figsize=(15, 9.6), constrained_layout=True)
for r, zz in enumerate((35, 28)):
    half = 400; p, w = proj(zz, half)
    for k, (a, b, nm) in enumerate(((0, 1, "x-y"), (0, 2, "x-z"), (1, 2, "y-z"))):
        H, xe, ye = np.histogram2d(p[:, a], p[:, b], bins=400, range=[[-half, half]] * 2, weights=w)
        H = H / ((2 * half / 400) ** 2 * 2 * half)
        im = ax[r, k].imshow(H.T + 1e-3, origin="lower", extent=[-half, half, -half, half], norm=LogNorm(vmin=0.3, vmax=max(H.max(), 10)), cmap="magma")
        ax[r, k].set_title("z = %d, %s, +-400 R_L" % (zz, nm))
    fig.colorbar(im, ax=ax[r, :], shrink=0.8)
fig.savefig(os.path.join(fd, "P12_density_projection_wide.png"), dpi=110)
for zz in (28, 35):
    for rmul in (3, 10):
        f = os.path.join(an, "traced_z%03d_r%d.npz" % (zz, rmul))
        if not os.path.exists(f): continue
        d = np.load(f); q = d["q"] / RL; r = d["r"] / RL; tier = d["tier"]
        fig, ax = plt.subplots(1, 3, figsize=(17, 5.6), constrained_layout=True)
        o = np.argsort(tier)[::-1]                                      # coarse tiers first, fine on top
        for k, (a, b, nm) in enumerate(((0, 1, "q_x-q_y"), (0, 2, "q_x-q_z"), (1, 2, "q_y-q_z"))):
            sc = ax[k].scatter(q[o, a], q[o, b], c=np.log10(np.maximum(r[o], 1e-3)), s=np.where(tier[o] > 0, 6 + 4 * tier[o], 0.6), cmap="viridis", alpha=0.6, rasterized=True)
            ax[k].set_xlabel("%s [R_L]" % nm.split("-")[0]); ax[k].set_ylabel("%s [R_L]" % nm.split("-")[1]); ax[k].set_aspect("equal"); ax[k].set_title("z = %d, particles within %d R_L (%d of %d shown)" % (zz, rmul, len(q), int(d["n_total"])))
            circ = plt.Circle((0, 0), cfg["R_f"] / RL, fill=False, ls="--", color="r"); ax[k].add_patch(circ)
        fig.colorbar(sc, ax=ax, shrink=0.8, label="log10 final distance to the peak [R_L]")
        fig.savefig(os.path.join(fd, "P12_qspace_z%03d_r%d.png" % (zz, rmul)), dpi=110)
print("figures in", fd)
