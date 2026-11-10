import csv, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
out = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "reports", "zoomlpt")
def rd(f):
    p = os.path.join(out, f)
    if not os.path.exists(p): return None
    with open(p) as fh: return list(csv.DictReader(fh))
def curves(ax, f, label, c):
    r = rd(f)
    if r is None: return
    s = [(float(x["s_lo"]) + float(x["s_hi"])) / 2 for x in r]
    ax.semilogy(s, [float(x["dg_start_max"]) for x in r], "-", color=c, label=label + " start")
    ax.semilogy(s, [float(x["dg_end_max"]) for x in r], "--", color=c, label=label + " end")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
curves(ax[0], "T1b_profile_k0.5_w0.16_oracle_mesh.csv", "oracle", "C0")
curves(ax[0], "T1b_profile_k0.5_w0.16_lpt.csv", "LPT", "C3")
curves(ax[0], "T1b_profile_k0.5_w0.12_oracle_mesh.csv", "oracle w=.12", "C2")
curves(ax[0], "T1b_profile_k0.5_w0.12_lpt.csv", "LPT w=.12", "C1")
ax[0].axhline(1e-3, color="k", ls=":"); ax[0].set_title("T1b |Δg|(s) max/rms g (w=0.16L unless noted)")
curves(ax[1], "T1b_profile_k0.25_w0.16_lpt.csv", "LPT kc=.25", "C4")
curves(ax[1], "T1b_profile_k0.125_w0.16_lpt.csv", "LPT kc=.125", "C5")
curves(ax[1], "T1b_profile_k0.5_w0.16_lpt_noNSimg.csv", "LPT no N+S images", "C6")
ax[1].axhline(1e-3, color="k", ls=":"); ax[1].set_title("T1b LPT, smoother fields / no image term")
curves(ax[2], "T1c_profile_oracle_mesh.csv", "oracle", "C0")
curves(ax[2], "T1c_profile_lpt.csv", "LPT", "C3")
ax[2].set_title("T1c pancake |Δg|(s)")
for a in ax:
    a.set_xlabel("Lagrangian s [h$^{-1}$Mpc]  (R_N = 16)"); a.legend(fontsize=6)
ax[0].set_ylabel("max |Δg| / rms g$_N$")
fig.tight_layout(); fig.savefig(os.path.join(out, "T1bc_profile.png"), dpi=120)
# T1a parent mode profile
fig, ax = plt.subplots(figsize=(5.5, 4))
for w, c in (("0.12", "C0"), ("0.16", "C1")):
    r = rd(f"T1a_profile_parentmode_w{w}.csv")
    if r is None: continue
    s = [(float(x["s_lo"]) + float(x["s_hi"])) / 2 for x in r]
    ax.semilogy(s, [float(x["start_max"]) for x in r], "-", color=c, label=f"w={w}L start")
    ax.semilogy(s, [float(x["end_max"]) for x in r], "--", color=c, label=f"w={w}L end")
ax.axhline(1e-4, color="k", ls=":"); ax.set_xlabel("s"); ax.set_ylabel("max |Δg|/rms g$_N$"); ax.legend(fontsize=7)
ax.set_title("T1a, parent-coordinate mode, 160 steps"); fig.tight_layout(); fig.savefig(os.path.join(out, "T1a_profile_parentmode.png"), dpi=120)
