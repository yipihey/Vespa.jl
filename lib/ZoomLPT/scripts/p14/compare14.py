# P14 part A: compare the positions of the old/new frame runs after the first 100 steps (dump.h5: xtarget = true positions relative to q_c, prel, V; attrs xcq, xtab).
import h5py, numpy as np, sys, json
D = "/zpool/nvme/data/tabel_scratch/deepzoom/p14"
runs = {"a": f"{D}/fx_a/dump.h5", "b": f"{D}/prep/fx_b/dump.h5", "c": f"{D}/prep/fx_c/dump.h5", "d": f"{D}/prep/fx_d/dump.h5"}
lab = {"a": "P13c table + table frame", "b": "new table + table frame", "c": "new table + dynamic :gathered", "d": "new table + dynamic :l1"}
tier = h5py.File(f"{D}/p13c/prep/ics_tiers.h5" if False else "/zpool/nvme/data/tabel_scratch/deepzoom/p13c/prep/ics_tiers.h5")["tier"][:]
RT = 0.3484124850285937; d0 = 4.8828125e-4
dat = {}
for k, f in runs.items():
    try:
        h = h5py.File(f); dat[k] = dict(x=h["xtarget"][:].astype(np.float64).T, V=h["V"][:], a=h.attrs["a"], xcq=np.array(h.attrs["xcq"]), xtab=np.array(h.attrs["xtab"]))
    except Exception as e:
        print("missing", k, e)
out = {}
for k, d in dat.items():
    w = d["V"] / d["V"].sum(); com = d["x"] @ w
    out[k] = dict(a=float(d["a"]), z=float(1 / d["a"] - 1), com_minus_table_RT=float(np.linalg.norm(com - d["xtab"]) / RT), frame_minus_table_RT=float(np.linalg.norm(d["xcq"] - d["xtab"]) / RT), com_minus_frame_RT=float(np.linalg.norm(com - d["xcq"]) / RT))
    print(f"{k} [{lab[k]}] z={out[k]['z']:.2f}: |CoM - x_c(table)| = {out[k]['com_minus_table_RT']:.2e} R_T ; |frame - x_c(table)| = {out[k]['frame_minus_table_RT']:.2e} R_T ; |CoM - frame| = {out[k]['com_minus_frame_RT']:.2e} R_T")
ks = [k for k in "abcd" if k in dat]
t0 = tier == 0
print("\nrms difference of tier-0 positions after removing each run's centre of mass (units of d_0 = 0.488 kpc/h; expectation <= 0.05):")
for i, p in enumerate(ks):
    for q in ks[i + 1:]:
        wp = dat[p]["V"] / dat[p]["V"].sum(); xp = dat[p]["x"] - (dat[p]["x"] @ wp)[:, None]; xq = dat[q]["x"] - (dat[q]["x"] @ wp)[:, None]
        dx = (xp - xq)[:, t0]; r = np.sqrt((dx ** 2).sum(0))
        out[f"{p}-{q}"] = dict(rms_d0=float(np.sqrt((r ** 2).mean()) / d0), p99_d0=float(np.percentile(r, 99) / d0), max_d0=float(r.max() / d0))
        print(f"  {p} vs {q}: rms {out[f'{p}-{q}']['rms_d0']:.4f}  p99 {out[f'{p}-{q}']['p99_d0']:.4f}  max {out[f'{p}-{q}']['max_d0']:.4f}")
json.dump(out, open(f"{D}/compare14.json", "w"), indent=1)
