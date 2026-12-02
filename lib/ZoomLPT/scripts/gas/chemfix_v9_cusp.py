#!/usr/bin/env python3
# chemfix_v9_cusp.py DMDIR LABEL -- sub-dx17 DM: compare M_gas(<r), the level-17 cell-constant DM mass the deep gas levels see (Mdm_eff), and a power-law cusp extrapolated from the particles at 0.03-0.3 pc.
import sys, numpy as np
d = np.genfromtxt(f"{sys.argv[1]}/dmgrav_{sys.argv[2]}.csv", delimiter=","); r, Mg, Mp, Me = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
s = (r > 0.03) & (r < 0.3); sl, lnA = np.polyfit(np.log(r[s]), np.log(Mp[s]), 1)
print(f"{sys.argv[2]}: M_dm(<r) ~ r^{sl:.2f} over 0.03-0.3 pc")
print("r_pc   Mgas    Mdm_eff(const-cell)  Mdm_cusp-extrap   Mdm_eff/Mg  cusp/Mg")
for x in (0.002, 0.003, 0.005, 0.008, 0.012, 0.0154, 0.03):
    i = np.argmin(abs(np.log(r / x))); mc = np.exp(lnA) * r[i]**sl
    print(f"{r[i]:.4f} {Mg[i]:.3g} {Me[i]:.3g} {mc:.3g} {Me[i]/Mg[i]:.2f} {mc/Mg[i]:.2f}")
