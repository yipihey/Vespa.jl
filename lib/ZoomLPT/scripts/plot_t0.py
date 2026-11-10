# Figures for reports/zoomlpt/T0_music_fields.md from the text outputs of q3_filter.jl / q4_phases.jl
#   /home/tabel/.local/share/anaconda3/bin/python3 -I plot_t0.py <q3_raw.txt> <q4_raw.txt> <outdir>
import sys, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

q3 = open(sys.argv[1], errors="replace").read().splitlines()
q4 = open(sys.argv[2], errors="replace").read().splitlines()
out = sys.argv[3]
row = re.compile(r"^\s*([\d.]+)-\s*([\d.]+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)")

def table_after(lines, marker, n):
    i = next(j for j, l in enumerate(lines) if marker in l)
    rows = []
    for l in lines[i + 1:]:
        m = row.match(l)
        if m: rows.append([float(x) for x in m.groups()])
        if len(rows) == n: break
    return np.array(rows)

raw = table_after(q4, "raw (no cell-centre", 12)
cor = table_after(q4, "with cell-centred phase", 12)
kmid = 0.5 * (cor[:, 0] + cor[:, 1])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].loglog(kmid, 1 - raw[:, 3], "o--", c="0.5", label="raw FFT coefficients (cell-centre phase ignored)")
ax[0].loglog(kmid, 1 - cor[:, 3], "o-", c="C0", label="with cell-centre phase $e^{-i\\pi k/N}$")
kk = np.array([2, 32]); ax[0].loglog(kk, 2e-5 * (kk / 8.0) ** 4, ":", c="k", label="$\\propto k^4$")
ax[0].axvline(16, c="C3", lw=0.8); ax[0].text(16.5, 2e-6, "$k_c=0.5k_{Nyq}$", color="C3", fontsize=8)
ax[0].set_xlabel("|k| / k_f  (box 100 Mpc/h)"); ax[0].set_ylabel("1 - C(k)   (level 6 vs level 7 modes)")
ax[0].legend(fontsize=7); ax[0].set_title("PANPHASIA phases: unigrid 64³ vs 128³")

i = next(j for j, l in enumerate(q3) if "per |k| bin" in l)
rows = []
for l in q3[i + 2:]:
    p = l.split()
    if len(p) == 8:
        try: rows.append([float(p[3]), float(p[4]), float(p[5])])
        except ValueError: pass
    if len(rows) == 10: break
r = np.array(rows)
ax[1].semilogy(r[:, 0], r[:, 1], "k-", lw=2, label="W(k) = exp(-(k/k_c)^6)")
ax[1].semilogy(r[:, 0], r[:, 2], "o", c="C1", label="<|δ̂_f/δ̂_u|> (MUSIC runs)")
ax[1].set_ylim(1e-17, 3); ax[1].set_xlabel("k [h/Mpc]"); ax[1].legend(fontsize=7)
ax[1].set_title("filtered vs unfiltered transfer function, same descriptor")
plt.tight_layout(); plt.savefig(out + "/T0_music_phases.png", dpi=140)
print("wrote", out + "/T0_music_phases.png")
