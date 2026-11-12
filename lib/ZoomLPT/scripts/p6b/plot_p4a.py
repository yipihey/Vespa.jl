# P6b P4a figures:  python3 plot_p4a.py   (needs the analysis_p4a_*.h5 files of analyze_p4a.jl, expectations_profiles.h5, run_summary*.h5)
import sys, numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "/zpool/nvme/data/tabel_scratch/deepzoom/p6b"; OUT = "/home/tabel/Projects/Vespa.jl/docs/zoomlpt/reports"
runs = {"P4a (k_c=80, 2 AMR lv)": f"{R}/p4a/analysis_p4a_amr2.h5", "P4a (k_c=80, 3 AMR lv)": f"{R}/p4a/analysis_p4a_amr3.h5", "P4a (k_c=1.57, 3 AMR lv)": f"{R}/p4a_kc157/analysis_p4a_kc157_amr3.h5"}
A = {k: h5py.File(v, "r") for k, v in runs.items()}
main = A["P4a (k_c=80, 3 AMR lv)"]; rb = main["rbins"][...]; rm = np.sqrt(rb[1:] * rb[:-1]) * 1e3
E = h5py.File(f"{R}/expectations_profiles.h5", "r"); r = E["r"][...]; yT = E["dbar_T4"][...]; yU = E["dbar_U"][...]; D20 = E.attrs["D20"]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
ax[0].semilogx(r * 1e3, D20 * yT, label="T4 periodic 1 Mpc/h box"); ax[0].semilogx(r * 1e3, D20 * yU, label="embedded in the 128 Mpc/h universe")
ax[0].axhline(0.4, color="k", ls=":"); ax[0].axvline(57.4, color="C0", ls=":"); ax[0].axvline(81.1, color="C1", ls=":")
ax[0].set_xlabel("r [kpc/h]"); ax[0].set_ylabel(r"$D(z{=}20)\,\bar\delta_{\rm lin}(<r)$"); ax[0].set_ylim(-0.1, 2.0); ax[0].legend(fontsize=8); ax[0].set_title(r"top-hat profile about B1; $r_\tau$ (\tau=0.4): 57.4 -> 81.1 kpc/h")
for z, c in ((25, "C2"), (20, "C3")):
    ax[1].loglog(rm, main[f"T4_{z}"]["prof"][...], c + "-", lw=2, label=f"T4 parent z={z}")
    for (name, f), ls in zip(A.items(), (":", "--", "-.")):
        ax[1].loglog(rm, f[f"P4a_z{z}"]["prof"][...], c + ls, label=f"{name} z={z}" if z == 20 else None)
ax[1].set_xlabel("r from the halo centre [kpc/h]"); ax[1].set_ylabel(r"$\rho/\bar\rho$ (comoving)"); ax[1].legend(fontsize=6.5); ax[1].set_title("density profile, fine particles of the common Lagrangian set")
for (name, f), mk in zip(A.items(), ("s", "o", "^")):
    zs = sorted([(f[k]["z"][()], f[k]["n"][()]) for k in f if k.startswith("P4a_z")], reverse=True)
    ax[2].semilogy([z for z, n in zs], [n for z, n in zs], mk + "--", ms=4, label=name)
ax[2].semilogy([30, 25, 20], [main[f"T4_{z}"]["n"][()] for z in (30, 25, 20)], "k*-", ms=10, label="T4 periodic parent")
ax[2].axhline(32, color="gray", ls=":"); ax[2].invert_xaxis(); ax[2].set_xlabel("z"); ax[2].set_ylabel(r"N$_{\rm FoF}$ of the B1 group"); ax[2].legend(fontsize=7); ax[2].set_title("halo growth (FoF, b=0.2)")
plt.tight_layout(); plt.savefig(f"{OUT}/P6b_P4a_summary.png", dpi=130); plt.close()
# frame lag
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, d in (("k_c=80, 2 AMR", "p4a/run_summary_amr2.h5"), ("k_c=1.57, 3 AMR", "p4a_kc157/run_summary.h5")):
    try:
        s = h5py.File(f"{R}/{d}", "r"); ax[0].plot(s["comrel"][...], label=name)
    except Exception as e:
        print("skip", d, e)
s = h5py.File(f"{R}/p4a/run_summary.h5", "r"); ax[0].plot(s["comrel"][...], label="k_c=80, 3 AMR")
ax[0].axhline(0.5, color="k", ls=":"); ax[0].set_xlabel("sample (every 8 steps, z=200 -> 20)"); ax[0].set_ylabel(r"|CoM(R_T particles) - x_c| / R_N"); ax[0].legend(); ax[0].set_title("frame consistency (C5, floor 0.5)")
for z, c in ((30, "C0"), (25, "C1"), (20, "C3")):
    pass
zz = [(main[k]["z"][()], main[k]["drift"][()], main[k]["frame_move"][()]) for k in main if k.startswith("P4a_z")]; zz.sort(reverse=True)
ax[1].plot([a for a, b, c in zz], [1e3 * c for a, b, c in zz], "o-", label="P4a: |COM(T4 zone-N set) - q_c|")
ax[1].plot([30, 25, 20], [1e3 * main[f"T4_{z}"]["frame_move"][()] for z in (30, 25, 20)], "k*-", ms=10, label="T4 periodic parent")
tf = h5py.File(f"{R}/p4a/table.h5", "r"); D = tf["time/D"][...]; xc = tf["frame/x_c"][...]; m = np.linalg.lstsq(np.stack([D, D**2], 1), xc, rcond=None)[0]
Dz = {100: 0.0126, 70: 0.0177, 50: 0.0245, 40: 0.0302, 30: 0.04125, 25: 0.04848, 20: 0.06067}
ax[1].plot(list(Dz.keys()), [1e3 * np.linalg.norm(d * m[0] + d * d * m[1]) for d in Dz.values()], "r--", label="table (LPT) frame")
ax[1].invert_xaxis(); ax[1].set_xlabel("z"); ax[1].set_ylabel("displacement of the region [kpc/h]"); ax[1].legend(fontsize=8); ax[1].set_title("the particles carry only part of the LPT bulk flow")
plt.tight_layout(); plt.savefig(f"{OUT}/P6b_P4a_frame.png", dpi=130)
print("wrote figures")
