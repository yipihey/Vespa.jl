# n1_track.py (copy of t6_track.py for the neighbour-halo run) <run .out> <steps.csv> <onezone.csv> <outdir>: target-halo phase track (n_H,max-T, n_H-x_H2) vs the one-zone ChemistryKernels collapse track, time series, summary table
import sys, re, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
out_, steps_, oz_, od = sys.argv[1:5]
Z = None; C = []; O = []; R10 = []; J = []
for l in open(out_).read().splitlines():
    m = re.search(r"step (\d+) z=([\d.]+)", l)
    if m: Z = float(m.group(2))
    m = re.search(r"COLLAPSE nH_max ([\d.e+-]+) cm\^-3 \(rho/mean ([\d.e+-]+)\) T ([\d.]+) K xH2 ([\d.e+-]+) xHD ([\d.e+-]+) \| min lamJ/dx: cap level ([\d.]+), any level ([\d.]+)", l)
    if m and Z: C.append((Z,) + tuple(float(v) for v in m.groups()))
    m = re.search(r"OTHER dense object: nH_max ([\d.e+-]+) cm", l)
    if m and Z: O.append((Z, float(m.group(1))))
    m = re.search(r"DM core: rho10 = ([\d.e+-]+)", l)
    if m and Z: R10.append((Z, float(m.group(1))))
    m = re.search(r"M_gas\(nH>1e3\) ([\d.e+-]+) Msun, T_w (\d+) K, M_BE\(1e3\) ([\d.e+-]+)", l)
    if m and Z: J.append((Z,) + tuple(float(v) for v in m.groups()))
C = np.array(C); O = np.array(O); R10 = np.array(R10); J = np.array(J)
oz = np.genfromtxt(oz_, delimiter=",", names=True)
fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.4), dpi=100)
for a, (k, lab) in zip(ax, ((3, "T at the peak [K]"), (4, r"$x_{H_2}$ (mass)"), (5, r"$x_{HD}$ (mass)"))):
    sc = a.scatter(C[:, 1], C[:, k], c=C[:, 0], s=10, cmap="viridis_r", label="target halo (run)", zorder=3)
    a.plot(oz["n_H"], oz[{3: "T", 4: "xH2", 5: "xHD"}[k]], "r-", lw=1.5, label="one-zone free-fall (ChemistryKernels)")
    a.set(xscale="log", yscale="log", xlabel=r"$n_{H,max}$ [cm$^{-3}$]", ylabel=lab)
ax[0].legend(fontsize=7)
cb = fig.colorbar(sc, ax=ax, pad=0.01); cb.set_label("z"); fig.subplots_adjust(left=0.07, right=0.88, wspace=0.35, bottom=0.14, top=0.95)
fig.savefig(od + "/n1_phase_track.jpg", dpi=100, pil_kwargs=dict(quality=88))
S = np.genfromtxt(steps_, delimiter=",", names=True)
fig, ax = plt.subplots(2, 3, figsize=(12.6, 7), dpi=100); ax = ax.ravel()
ax[0].semilogy(C[:, 0], C[:, 1], label="target"); (len(O) and ax[0].semilogy(O[:, 0], O[:, 1], label="other object")); ax[0].legend(fontsize=7); ax[0].set(ylabel=r"$n_{H,max}$ [cm$^{-3}$]")
ax[1].semilogy(C[:, 0], C[:, 3]); ax[1].set(ylabel="T at peak [K]")
ax[2].semilogy(C[:, 0], C[:, 7], label="any level"); ax[2].semilogy(C[:, 0], C[:, 6], label="cap level", alpha=.5); ax[2].axhline(32, c="k", ls=":"); ax[2].set(ylabel=r"min $\lambda_J/\Delta x$"); ax[2].legend(fontsize=7)
ax[3].semilogy(R10[:, 0], R10[:, 1]); ax[3].set(ylabel=r"DM $\rho_{10}/\bar\rho$")
ax[4].semilogy(S["z"], S["wall_step"]); ax[4].set(ylabel="s/step (hydro step)")
ax[5].semilogy(S["z"], S["dlna"]); ax[5].set(ylabel=r"$d\ln a$")
for a in ax: a.invert_xaxis(); a.set_xlabel("z")
fig.tight_layout(); fig.savefig(od + "/n1_timeseries.jpg", dpi=100, pil_kwargs=dict(quality=88))
print("z nH T xH2 xHD | other nH"); 
for i in range(0, len(C), max(1, len(C) // 12)): print("%.3f %.3e %.0f %.2e %.2e" % (C[i,0], C[i,1], C[i,3], C[i,4], C[i,5]))
print("last", C[-1]); print("J", J[-3:] if len(J) else None)
