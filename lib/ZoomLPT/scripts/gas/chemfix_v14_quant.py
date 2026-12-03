#!/usr/bin/env python3
# chemfix_v14_quant.py -- how much does Float32 storage of the DM positions (ulp 0.0077-0.0155 pc at x ~ 0.5, L = 4 Mpc/h) bias the DM profile?  Uses the Float64 checkpoint dump chemfix/v12/ck_L28h.h5 (chemfix_v12_ckptdm.jl, cube +-16 pc):
# positions are rounded to Float32 box coordinates (c + x/PC) exactly as the snapshots store them, and the enclosed-mass and shell-density profiles are compared with the Float64 ones.  Centre = the snapshot gas peak (cpeak).  CPU only.
import h5py, numpy as np, sys
D = "/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix"; f = h5py.File(sys.argv[1] if len(sys.argv) > 1 else D + "/v12/ck_L28h.h5", "r"); A = dict(f.attrs); PC = A["PC"]; c = np.array(A["cpeak"]); L = 4.0
x = np.array([f[k][:] for k in "xyz"]).T; m = f["m"][:] / L**3
xq = (np.float32(1.0) * (c + x / PC).astype(np.float32)).astype(np.float64); xq = (xq - c) * PC       # Float32 box coordinate, back to pc about the peak
rt = np.sqrt((x**2).sum(1)); rq = np.sqrt((xq**2).sum(1)); print("N", len(x), "rms |dx| per axis [pc]", np.sqrt(((xq - x)**2).mean(0)), " ulp ", [float(np.spacing(np.float32(v))) * PC for v in c])
print(" r_lo r_hi  N(f64) N(f32)   M(<r_hi) f32/f64   rho_shell f32/f64")
edges = 10 ** np.arange(-2.0, np.log10(10.0) + 1e-9, 0.25); 
for a, b in zip(edges[:-1], edges[1:]):
    Vs = 4 / 3 * np.pi * (b**3 - a**3); n1 = ((rt >= a) & (rt < b)).sum(); n2 = ((rq >= a) & (rq < b)).sum(); M1 = m[rt < b].sum(); M2 = m[rq < b].sum()
    print(f"{a:7.4f} {b:7.4f} {n1:7d} {n2:7d}   {M2 / M1:7.3f}   {n2 / max(n1, 1):7.3f}   (Poisson 1/sqrt N = {1 / np.sqrt(max(n1, 1)):.3f})")
