#!/usr/bin/env python3
# chemfix_v13_plateau.py OUTDIR -- the n_H,max plateau of L28i: n_H,max(t), T, x_H2 at the peak (steps.csv every 20 steps, hf.csv every step), contraction rate vs t_ff, jitter statistics.  Writes OUTDIR/img/plateau.jpg, prints numbers.  CPU only.
import sys, os, json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from chemfix_v13_common import *
out = sys.argv[1]; S = lineage(); t0 = S["t_yr"][np.argmax(S["nHmax"] > 1e5)]; t = (S["t_yr"] - t0) / 1e3; Hf = np.genfromtxt(f"{D}/L28i/L28i/hf.csv", delimiter=",", names=True)
tf = t_of_a(Hf["a"]); th = (tf - t0) / 1e3; nh = Hf["nH_max"]; ok = nh > 0
tff = lambda n: np.sqrt(3 * np.pi / (32 * Gc * n * mH / XH)) / 3.156e10      # kyr
snaps = {5e6: 21.8695, 1e7: 21.8392, 3e7: 21.8173, 1e8: 21.7905, 3e8: 21.7876, 1e9: 21.7745}
# plateau definition: first time n_H,max (hf, every step) reaches 0.9 of its running max over the last 700 steps' median 9e8
pl = ok & (nh > 8e8); i0 = np.argmax(pl); print(f"n_H,max first >= 8e8 at step {int(Hf['step'][i0])} t=+{th[i0]:.0f} kyr (z={Hf['z'][i0]:.4f}); last step {int(Hf['step'][ok][-1])} t=+{th[ok][-1]:.0f} kyr, n_Hmax = {nh[ok][-1]:.3e}")
sel = ok & (Hf["step"] >= Hf["step"][i0]); y = np.log10(nh[sel]); print(f"plateau: {sel.sum()} steps, duration {th[sel][-1]-th[sel][0]:.0f} kyr; <log n> = {y.mean():.3f}, rms {y.std():.3f} dex, min {10**y.min():.3e}, max {10**y.max():.3e}")
tf_pl = tff(10**y.mean()); print(f"t_ff(n_H = {10**y.mean():.2e}) = {tf_pl:.2f} kyr; plateau duration = {(th[sel][-1]-th[sel][0])/tf_pl:.0f} t_ff; global time step = {np.median(np.diff(tf[sel]))/1e0:.1f} yr = {np.median(np.diff(tf[sel]))/(tf_pl*1e3):.3f} t_ff")
sl = np.polyfit(th[sel], y, 1); print(f"linear trend over plateau: dlog10 n/dt = {sl[0]*1e3:.3f} dex/Myr  (e-folding time {1/(sl[0]*np.log(10))/1e0:.0f} kyr = {1/(sl[0]*np.log(10))/tf_pl:.0f} t_ff)")
# local rise rate vs t_ff before the plateau
for lo, hi in ((1e6, 1e7), (1e7, 1e8), (1e8, 5e8), (5e8, 9e8)):
    ta = t[np.argmax(S["nHmax"] > lo)]; tb = t[np.argmax(S["nHmax"] > hi)]; print(f"first crossing {lo:.0e} -> {hi:.0e}: {tb-ta:.0f} kyr, t_ff(geo-mean n) = {tff(np.sqrt(lo*hi)):.2f} kyr, ratio {(tb-ta)/tff(np.sqrt(lo*hi)):.1f}")
# step-to-step jitter
dl = np.diff(np.log(nh[sel])); big = np.abs(dl) > 0.05; print(f"step-to-step |d ln n| median {np.median(abs(dl)):.4f}, 95% {np.percentile(abs(dl),95):.3f}; steps with |d ln n| > 5%: {big.sum()} of {len(dl)} ({100*big.mean():.1f}%)")
# periodicity of the oscillation: dominant period of the detrended log n
yd = y - np.polyval(sl, th[sel]); dt_ = np.median(np.diff(tf[sel])); F = np.abs(np.fft.rfft(yd * np.hanning(len(yd))))**2; fr = np.fft.rfftfreq(len(yd), dt_); k = np.argmax(F[2:]) + 2; print(f"dominant period of the detrended n_H,max: {1/fr[k]/1e3:.2f} kyr ({1/fr[k]/(tf_pl*1e3):.2f} t_ff), power fraction {F[k]/F[1:].sum():.2f}")
# T and xH2 at the peak (steps.csv)
m = S["run"] == 3; mp = m & (S["nHmax"] > 8e8); print(f"T_at_rhomax on plateau: {S['T_at_rhomax'][mp].mean():.0f} +- {S['T_at_rhomax'][mp].std():.0f} K (range {S['T_at_rhomax'][mp].min():.0f}-{S['T_at_rhomax'][mp].max():.0f}); xH2 {S['xH2_at_rhomax'][mp].min():.4f} -> {S['xH2_at_rhomax'][mp].max():.4f}; wall {S['wall_total'][-1]-S['wall_total'][mp][0]:.0f} s = {(S['wall_total'][-1]-S['wall_total'][mp][0])/3600:.1f} h; nblocks {int(S['nblocks'][mp][0])}->{int(S['nblocks'][mp][-1])}")
fig, ax = plt.subplots(2, 2, figsize=(12.8, 8.0), dpi=100, gridspec_kw=dict(left=0.07, right=0.98, top=0.93, bottom=0.07, wspace=0.25, hspace=0.3))
mm = S["run"] >= 1; ax[0, 0].semilogy(t[mm], S["nHmax"][mm], "C0-"); ax[0, 0].set_xlim(1500, t[-1] + 20); ax[0, 0].set_ylim(1e5, 3e9); ax[0, 0].set_xlabel("t since n_H,max = 1e5 [kyr]"); ax[0, 0].set_ylabel("n_H,max [cm$^{-3}$]"); ax[0, 0].set_title("collapse history (L28g/h/i)", fontsize=9)
for n, zz in snaps.items(): ax[0, 0].plot(t[np.argmin(abs(S["z"] - zz))], n, "r|", ms=14)
ax[0, 1].plot(th[ok], nh[ok], "C0-", lw=0.6); ax[0, 1].set_xlim(2400, th[ok][-1] + 10); ax[0, 1].set_ylim(5e8, 1.25e9); ax[0, 1].set_xlabel("t since 1e5 [kyr]"); ax[0, 1].set_ylabel("n_H,max (every step)"); ax[0, 1].set_title(f"plateau: n_H,max every step (global dt = {np.median(np.diff(tf[sel])):.0f} yr); t_ff(9e8) = {tf_pl:.2f} kyr", fontsize=9)
for n, zz in snaps.items():
    tt = (t_of_a(1 / (1 + zz)) - t0) / 1e3
    if tt > 2400: ax[0, 1].axvline(tt, color="r", lw=0.6)
ax[1, 0].plot(t[m], S["T_at_rhomax"][m], "C3-", label="T at the densest cell"); ax[1, 0].axhline(2.725 * (1 + 21.78), color="k", ls=":"); ax[1, 0].set_xlim(2300, t[-1] + 10); ax[1, 0].set_ylim(40, 200); ax[1, 0].set_xlabel("t since 1e5 [kyr]"); ax[1, 0].set_ylabel("T [K]"); ax[1, 0].set_title("T at the density peak (dotted: T_CMB)", fontsize=9)
a2 = ax[1, 0].twinx(); a2.plot(t[m], S["xH2_at_rhomax"][m], "C2-"); a2.set_ylabel("x_H2 at the densest cell", color="C2"); a2.set_yscale("log")
ax[1, 1].plot(th[sel], yd, "C0-", lw=0.7); ax[1, 1].set_xlabel("t since 1e5 [kyr]"); ax[1, 1].set_ylabel("log10 n_H,max, linear trend removed"); ax[1, 1].set_title(f"jitter on the plateau: rms {y.std():.3f} dex", fontsize=9)
for a in ax.flat: a.tick_params(labelsize=8); a.grid(alpha=0.2)
name = f"{out}/img/plateau"; fig.savefig(name + ".png", dpi=100); im = Image.open(name + ".png").convert("RGB"); assert im.size[0] <= 1280; im.save(name + ".jpg", quality=90); os.remove(name + ".png"); print("wrote", name + ".jpg", im.size)
