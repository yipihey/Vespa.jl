#!/usr/bin/env python3
# chemfix_v7_measures.py PROFDIR [...] -- robust core measures from chemfix_z22_profiles.py CSVs (centre = density peak, proper pc): Mt4/Mt5 = enclosed gas mass inside the OUTERMOST radius where the
# shell-mean n_H falls below 1e4 / 1e5 (collapse_convergence.md sec. 9 definition), M_gas(<10 pc), M_gas(<30 pc), M_gas(<R200), M_DM(<30 pc), max M_gas/M_BE (r<30 pc) and its radius,
# (both first-crossing and outermost-shell variants printed); median v_r over 0.3-3 pc, median v_rot/v_circ over 0.3-3 pc.
import sys, numpy as np
for d in sys.argv[1:]:
    hd = open(f"{d}/profile_peak.csv").readline(); a = np.genfromtxt(f"{d}/profile_peak.csv", delimiter=",", names=True, skip_header=1)
    R200 = float(hd.split("R200=")[1].split()[0]); r = a["r_hi"]; rm = a["r_mid"]; M = a["Mgas_in"]; ok = a["ncell"] > 0
    li = lambda x, xs, ys: np.exp(np.interp(np.log(x), np.log(xs), np.log(ys)))
    def mt(th, first=False):   # first=True: first crossing below th going outwards (spike-robust; reproduces sec. 4 Mt4/Mt5); False: outermost shell above th
        i = np.where(ok & (a["nH"] > th))[0]
        if first:
            j = np.where(ok & (a["nH"] < th))[0]; j = j[j > i[0]][0] if len(i) and (ok & (a["nH"] < th)).any() else None
            return (M[j - 1], rm[j - 1]) if j is not None else (np.nan, np.nan)
        return (M[i[-1]], rm[i[-1]]) if len(i) else (np.nan, np.nan)
    k = ok & (rm < 30) & np.isfinite(a["Mgas_over_MBE"]); j = np.argmax(np.where(k, a["Mgas_over_MBE"], -1)); w = ok & (rm > 0.3) & (rm < 3)
    print(f"{d}: Mt4(first)={mt(1e4,True)[0]:.3g} (r {mt(1e4,True)[1]:.2f} pc)  Mt5(first)={mt(1e5,True)[0]:.3g} (r {mt(1e5,True)[1]:.2f} pc)  Mt4(outermost)={mt(1e4)[0]:.3g} (r {mt(1e4)[1]:.2f})  Mt5(outermost)={mt(1e5)[0]:.3g} (r {mt(1e5)[1]:.2f})  M(<10)={li(10., r, M):.4g}  Mgas(<30)={li(30., r, M):.4g}  Mgas(<R200={R200:g})={li(R200, r, M):.4g}  Mdm(<30)={li(30., r, a['Mdm_in']):.4g}  max M/MBE={a['Mgas_over_MBE'][j]:.3g} at {rm[j]:.3g} pc  med v_r(0.3-3pc)={np.median(a['vr'][w]):.3g}  med v_rot={np.median(a['vrot'][w]):.3g}  med vrot/vc={np.median(a['vrot_over_vcirc'][w]):.3g} km/s")
