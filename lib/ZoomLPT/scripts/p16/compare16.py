# P16: density-profile convergence between two runs at matched snapshots (common comoving radial bins of analyze16.py, each run about its own centre):
# ratio rho_1/rho_2, r_10% = the smallest bin radius beyond which |rho_1/rho_2 - 1| <= 0.1 holds in every bin out to R_200 (of run 1), Power radii, figure.
#   ~/.local/share/anaconda3/bin/python3 compare16.py <analysis1.json> <analysis2.json> <label1> <label2> <out prefix> [finest cell 1 kpc/h] [finest cell 2 kpc/h]
import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
A, B = (json.load(open(f)) for f in sys.argv[1:3]); la, lb, op = sys.argv[3:6]
ha = float(sys.argv[6]) if len(sys.argv) > 6 else np.nan; hb = float(sys.argv[7]) if len(sys.argv) > 7 else np.nan
keys = [k for k in A["snapshots"] if k in B["snapshots"] and "profile" in A["snapshots"][k] and "profile" in B["snapshots"][k]]
out = {}; fig, axs = plt.subplots(2, len(keys), figsize=(4.2 * len(keys), 7), sharex=True, squeeze=False)
for j, k in enumerate(sorted(keys, key=lambda k: -A["snapshots"][k]["z"])):
    a, b = A["snapshots"][k], B["snapshots"][k]; r = np.array(a["profile"]["r"]); ra = np.array(a["profile"]["rho_over_rhom"]); rb = np.array(b["profile"]["rho_over_rhom"])
    na = np.array(a["profile"]["n"]); nb = np.array(b["profile"]["n"]); R200 = a["R200m"]
    ok = (na >= 10) & (nb >= 10); ratio = np.where(ok, ra / np.where(rb > 0, rb, np.nan), np.nan)
    inside = r <= R200; good = np.abs(ratio - 1) <= 0.1
    r10 = None
    for i in np.where(inside)[0]:
        sel = inside & (r >= r[i])
        if ok[sel].all() and good[sel].all(): r10 = float(r[i]); break
    E = np.geomspace(0.01e-3, 20e-3, len(r) + 1); vol = 4 / 3 * np.pi * (E[1:] ** 3 - E[:-1] ** 3); Ma = np.cumsum(ra * vol); Mb = np.cumsum(rb * vol)
    mr = np.where(Mb > 0, Ma / np.where(Mb > 0, Mb, 1), np.nan); okm = (np.cumsum(na) >= 100) & (np.cumsum(nb) >= 100)
    r10m = None
    for i in np.where(inside)[0]:
        sel = inside & (r >= r[i])
        if okm[sel].all() and (np.abs(mr[sel] - 1) <= 0.1).all(): r10m = float(E[i + 1]); break
    print("   enclosed-mass r_10%%: %s kpc/h (%s R200); M(<r) ratio at 0.05/0.1/0.2/0.5 R200: %s" % (None if r10m is None else round(r10m * 1e3, 3), None if r10m is None else round(r10m / R200, 3),
          [round(float(np.interp(np.log(f * R200), np.log(E[1:][okm]), mr[okm])), 3) if okm.any() else None for f in (0.05, 0.1, 0.2, 0.5)]))
    out[k] = dict(z=a["z"], R200_1=R200, R200_2=b["R200m"], M200_1=a["M200m_Msun"], M200_2=b["M200m_Msun"], N200_1=a["N200"], N200_2=b["N200"], r10_hMpc=r10, r10_over_R200=None if r10 is None else r10 / R200,
                  r10_menc_hMpc=r10m, rP_1=a.get("r_power_hMpc"), rP_2=b.get("r_power_hMpc"), ratio_r=[float(x) for x in r[ok & inside]], ratio=[float(x) for x in ratio[ok & inside]])
    print("%s z=%.2f: M200 %s %.3e / %s %.3e ; r_10%% = %s kpc/h (%s R200) ; Power r_P %s %.4f / %s %.4f kpc/h ; finest cells %.3f / %.3f kpc/h ; ratio at 0.05/0.1/0.2/0.5 R200: %s" % (
        k, a["z"], la, a["M200m_Msun"], lb, b["M200m_Msun"], None if r10 is None else round(r10 * 1e3, 3), None if r10 is None else round(r10 / R200, 3), la, (a.get("r_power_hMpc") or np.nan) * 1e3, lb, (b.get("r_power_hMpc") or np.nan) * 1e3, ha, hb,
        [round(float(np.interp(np.log(f * R200), np.log(r[ok]), ratio[ok])), 3) if ok.any() else None for f in (0.05, 0.1, 0.2, 0.5)]))
    ax = axs[0, j]; ax.loglog(r * 1e3, ra, label=la); ax.loglog(r * 1e3, rb, label=lb, ls="--"); ax.set_title("z = %.2f" % a["z"]); ax.axvline(R200 * 1e3, c="k", lw=0.5)
    for rp, cc in ((a.get("r_power_hMpc"), "C0"), (b.get("r_power_hMpc"), "C1")):
        rp and ax.axvline(rp * 1e3, c=cc, ls=":")
    for h, cc in ((ha, "C0"), (hb, "C1")):
        np.isfinite(h) and ax.axvline(h, c=cc, ls="-.", lw=0.7)
    ax.set_ylabel(r"$\rho/\bar\rho_m$"); ax.legend(fontsize=8)
    ax = axs[1, j]; ax.semilogx(r * 1e3, ratio); ax.axhspan(0.9, 1.1, color="0.9"); ax.set_ylim(0.3, 1.7); ax.axvline(R200 * 1e3, c="k", lw=0.5)
    r10 is None or ax.axvline(r10 * 1e3, c="r", ls="--"); ax.set_xlabel("r [comoving kpc/h]"); ax.set_ylabel(la + " / " + lb)
fig.tight_layout(); fig.savefig(op + ".png", dpi=110)
json.dump(out, open(op + ".json", "w"), indent=1)
