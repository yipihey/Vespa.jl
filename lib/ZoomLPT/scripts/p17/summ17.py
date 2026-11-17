#!/usr/bin/env python3
# P17: three-resolution summary (levels 25 / 26 / 27) from analyze16.py JSONs: M_200m history, crossing, contamination, members' reach, relaxation, substructure (counts above 32 particles of each run and
# above common masses), mass functions of bound clumps.  ~/.local/share/anaconda3/bin/python3 summ17.py <anaL25.json> <anaL26.json> <anaL27.json> <out.json>
import sys, json, numpy as np
J = [json.load(open(f)) for f in sys.argv[1:4]]; lab = ["L25", "L26", "L27"]; out = {}
def zkey(s): return s["z"]
for j, l in zip(J, lab):
    print("==", l, j["run"]); ct = j.get("crossing_track"); print("  crossing (tracker):", ct)
    rows = []
    for k, s in sorted(j["snapshots"].items(), key=lambda kv: -kv[1]["z"]):
        if "M200m_Msun" not in s: print("  %-18s z=%.3f no halo" % (k, s["z"])); continue
        sub = s["substructure"]; g = sub["groups"]; M = np.array([q["M_Msun"] for q in g]) if g else np.array([])
        r = dict(snap=k, z=s["z"], M200=s["M200m_Msun"], N200=s["N200"], R200=s["R200m"], nc=(s["ncoarse_R200"], s["ncoarse_2R200"], s["ncoarse_3R200"]), nearest=s["nearest_coarse_over_R200"],
                 qmax=s["members_q_RL"]["max"], q999=s["members_q_RL"]["p999"], off=s["centre_offset_over_R200"], vir=s["virial_2K_over_W"], ca=None if s["shape_R200"] is None else s["shape_R200"]["c_a"],
                 n32=sub["n_bound_ge32"], n_ge=[int((M >= m).sum()) for m in (60, 200, 500, 1500)], largest=float(M.max()) if len(M) else 0.0, fbound=sub["mass_frac_bound_subs"], rP=s.get("r_power_hMpc"))
        rows.append(r)
        print("  %-18s z=%.3f M200 %.4e N200 %8d R200 %.3f kpc/h coarse %s nearest %.2f | q max %.2f p99.9 %.2f | off %.3f 2K/W %.2f c/a %s | subs>=32p %d, >=60/200/500/1500 Msun %s largest %.0f fbound %.4f | rP %s" % (
            k, r["z"], r["M200"], r["N200"], r["R200"] * 1e3, r["nc"], r["nearest"], r["qmax"], r["q999"], r["off"], r["vir"], None if r["ca"] is None else round(r["ca"], 3), r["n32"], r["n_ge"], r["largest"], r["fbound"],
            None if r["rP"] is None else round(r["rP"] * 1e3, 4)))
    out[l] = dict(crossing=ct, rows=rows)
json.dump(out, open(sys.argv[4], "w"), indent=1)
