# t5_track.py <run .out> <steps.csv> <slices dir> <outdir>: phase track (n_H,max-T, x_H2, x_HD), time series (n_H,max, T, x_H2, min lamJ/dx, s/step, rho10) and halo numbers from the slice files
import sys, re, glob, h5py, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
out_, steps_, sdir, od = sys.argv[1:5]
txt = open(out_).read().splitlines()
C = []; Z = None; R10 = []
for l in txt:
    m = re.search(r"step (\d+) z=([\d.]+)", l)
    if m: Z = float(m.group(2))
    m = re.search(r"COLLAPSE nH_max ([\d.e+-]+) cm\^-3 \(rho/mean ([\d.e+-]+)\) T ([\d.]+) K xH2 ([\d.e+-]+) xHD ([\d.e+-]+) \| min lamJ/dx: cap level ([\d.]+), any level ([\d.]+)", l)
    if m and Z: C.append((Z,) + tuple(float(v) for v in m.groups()))
    m = re.search(r"DM core: rho10 = ([\d.e+-]+)", l)
    if m and Z: R10.append((Z, float(m.group(1))))
C = np.array(C); R10 = np.array(R10)
S = np.genfromtxt(steps_, delimiter=",", names=True)
fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.4), dpi=100)
for a, (k, lab, lo) in zip(ax, ((4, r"$T$ [K]", True), (3, "", False), (5, "", False))):
    pass
sc = ax[0].scatter(C[:, 1], C[:, 3], c=C[:, 0], s=8, cmap="viridis_r"); ax[0].set(xscale="log", yscale="log", xlabel=r"$n_{H,max}$ [cm$^{-3}$]", ylabel="T at peak [K]")
ax[1].scatter(C[:, 1], C[:, 4], c=C[:, 0], s=8, cmap="viridis_r"); ax[1].set(xscale="log", yscale="log", xlabel=r"$n_{H,max}$ [cm$^{-3}$]", ylabel=r"$x_{H_2}$ (mass)")
ax[2].scatter(C[:, 1], C[:, 5], c=C[:, 0], s=8, cmap="viridis_r"); ax[2].set(xscale="log", yscale="log", xlabel=r"$n_{H,max}$ [cm$^{-3}$]", ylabel=r"$x_{HD}$ (mass)")
cb = fig.colorbar(sc, ax=ax, pad=0.01); cb.set_label("z"); fig.subplots_adjust(left=0.07, right=0.88, wspace=0.35, bottom=0.14, top=0.95)
fig.savefig(od + "/t5_phase_track.jpg", dpi=100, pil_kwargs=dict(quality=88))
fig, ax = plt.subplots(2, 3, figsize=(12.6, 7), dpi=100); ax = ax.ravel()
ax[0].semilogy(C[:, 0], C[:, 1]); ax[0].set(ylabel=r"$n_{H,max}$ [cm$^{-3}$]")
ax[1].semilogy(C[:, 0], C[:, 3]); ax[1].set(ylabel="T at peak [K]")
ax[2].semilogy(C[:, 0], C[:, 7], label="any level"); ax[2].semilogy(C[:, 0], C[:, 6], label="cap level", alpha=.5); ax[2].axhline(32, c="k", ls=":"); ax[2].set(ylabel=r"min $\lambda_J/\Delta x$"); ax[2].legend()
ax[3].semilogy(R10[:, 0], R10[:, 1]); ax[3].set(ylabel=r"DM $\rho_{10}/\bar\rho$")
ax[4].semilogy(S["z"], S["wall_step"]); ax[4].set(ylabel="s/step (hydro step)")
ax[5].semilogy(S["z"], S["dlna"]); ax[5].set(ylabel=r"$d\ln a$")
for a in ax: a.invert_xaxis(); a.set_xlabel("z")
fig.tight_layout(); fig.savefig(od + "/t5_timeseries.jpg", dpi=100, pil_kwargs=dict(quality=88))
rows = []
for f in sorted(glob.glob(sdir + "/slices_*.h5"), reverse=True):
    A = h5py.File(f, "r").attrs; rows.append((f.split("slices_")[1][:-3], {k: (A[k] if np.ndim(A[k]) == 0 else "[..]") for k in A.keys()}))
for n, d in rows: print(n, {k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for k, v in d.items() if k not in ("planes", "widths_kpch", "vbc")})
