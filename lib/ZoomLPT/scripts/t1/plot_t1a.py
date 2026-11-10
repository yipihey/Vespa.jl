# T1a figures: |Δg|(s) profile across zone N, and Δx / Δg vs number of steps.
import csv, sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
out = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "reports", "zoomlpt")
def rd(f):
    with open(os.path.join(out, f)) as fh:
        return list(csv.DictReader(fh))
p = rd("T1a_profile.csv")
s = [(float(r["s_lo"]) + float(r["s_hi"])) / 2 for r in p]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for k, lab, st in (("start", "a_start", "-"), ("end", "a = 1", "--")):
    ax[0].semilogy(s, [float(r[k + "_max"]) for r in p], "o" + st, label=f"max, {lab}")
    ax[0].semilogy(s, [float(r[k + "_rms"]) for r in p], "s" + st, mfc="none", label=f"rms, {lab}")
ax[0].axhline(1e-4, color="k", ls=":", lw=1, label="frozen T1a bound")
ax[0].set_xlabel("Lagrangian s [h$^{-1}$Mpc]  (R_N = 16)"); ax[0].set_ylabel("|Δg| / rms(g$_N$)")
ax[0].set_title("T1a edge-force profile (N$_p$=64, 160 steps)"); ax[0].legend(fontsize=7)
st = rd("T1a_steps.csv")
n = [int(float(r["nsteps"])) for r in st]
ax[1].loglog(n, [float(r["dx_end"]) for r in st], "o-", label="max |Δx|/rms Ψ$_N$ (end)")
ax[1].loglog(n, [float(r["dg_end"]) for r in st], "s-", label="max |Δg|/rms g$_N$ (end)")
ax[1].loglog(n, [float(r["dg_start"]) for r in st], "^-", label="max |Δg|/rms g$_N$ (start)")
ax[1].axhline(1e-4, color="k", ls=":", lw=1)
ax[1].set_xlabel("steps in ln a (a=0.02..1)"); ax[1].set_title("dependence on step count"); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(out, "T1a_profile.png"), dpi=130)
