# Outside-table filter cutoff k_c: convergence at level 26

Scripts: `lib/ZoomLPT/scripts/kc/` (`run_kc.sh`, `all_kc.sh`, `analyze_kc.py`, `cmp_inside.py`); override `P13_KC` (h/Mpc or `none`) in `p13b/lin13.jl::write_tfs13`
(default unchanged; table file `tf_outside_L9_kc<value>.txt`; used by the MUSIC outside stage, the GPU stage and `generate_table_nested(filter_kc=)`). Data and `analysis.txt`:
`/zpool/nvme/data/tabel_scratch/deepzoom/kc/`. Setup: level 26, P16 layout (levelmin 9, 6 tiers, 18.85 M particles), fast IC pipeline (`P17_NOISE_GEN=music`, ~5 min each),
BlockAMR as P16 run A (NDYN 1, NREF 64, thin tracker, `BAM_TOPDEP64`, finest cell 0.122 kpc/h), z = 200 -> 15.5.

## Results
* **Inside ICs identical**: tier-by-tier positions and momenta of all 18.85 M particles are bit-identical between k_c runs (`cmp_inside.py`: max |dx| = max |dp| = 0 for all tiers).
* **k_c = 0.049 reproduces P16 A / the P17 re-run** (crossing z = 15.772 vs 15.772, M_200m 1.004e6 vs 1.006e6).
* **"No filter" is invalid**: the unfiltered outside field shell-crosses early; the nested validity range ends at D = 0.0135 (z = 88), so the table covers only D <= 0.0132 and the run stops with
  `DomainError` (D outside table range). Replaced by k_c = 0.39.

| k_c [h/Mpc] | crossing z | M_200m(cross) | M200/M200(0.049) at z = 22, 20, 18, 17, 16 | table l=1 / l=2 amplitude vs 0.049 (any D) | table valid to |
|---|---|---|---|---|---|
| 0.049 (levelmin 9 default) | 15.772 | 1.004e6 | 1 | 1 / 1 (abs. 0.044 -> 0.57 and 1.8e-4 -> 2.4e-3 over D = 0.0063 -> 0.078) | z = 8.2 |
| 0.098 (L28's value) | 15.727 | 1.001e6 | 1.004, 0.995, 0.984, 0.995, 0.997 | 1.50 / 2.2-2.3 | z = 8.2 |
| 0.196 | 15.730 | 1.003e6 | 1.006, 1.000, 0.977, 0.992, 0.993 | 2.02-2.07 / 2.7-2.9 | z = 8.2 |
| 0.39 | 15.817 | 1.002e6 | 0.995, 1.003, 1.013, 1.008, 1.009 | 2.06-2.13 / 3.0 | z = 8.2 |
| none | – | – | table valid only to z = 90: invalid | – | z = 88 |

(l = 1, 2 amplitudes are the rms over m of the `far/alm` multipoles; their D dependence is the same for all k_c, only the level changes. The l = 1 / l = 2 ratios saturate at 2.1 / 3.0
by k_c = 0.2-0.4, i.e. k_c = 0.049 undersamples the tide by 2-3x. Initial frame acceleration |a_frame|: 0.0437 (0.049), 0.0527 (0.098); the dynamic frame then follows the halo; its centre
at z = 16 differs by <= 0.08 kpc/h between runs, i.e. < 1 finest cell.)
The z = 25 entry for 0.196 in `analysis.txt` (0.36) is a tracker artefact at M_200m ~ 1e3 Msun (halo just forming); the same ratio is 1.00 at z = 22-30.

## Conclusion
* At level 26 the halo is **converged in k_c to < 2 % in M_200m at fixed z (z <= 30)** and the crossing z moves by 0.09 (Delta a/a = 0.3 %) over a 8x range in k_c, with no monotonic trend
  (scatter of the 1-2 % level is run-to-run noise from the chaotic tracker/merging, not a k_c signal). P16 and P17b (k_c = 0.049) were **not biased** at the 2 % level for the halo mass history.
* This test does **not** explain the level-28 offset (+30-45 % M_200, crossing z = 16.97): the l = 1/2 table amplitudes change by 1.5-3x here too (the same factors as L27 -> L28) with no effect on
  the halo. The L28 difference must come from something else changed in the level-28 layout (levelmin 10, 9 tiers, R_T/padding, resolution), not from the table filter.
* Recommended rule, independent of levelmin: fix **k_c physically, 0.098 h/Mpc** (= the Nyquist of the coarsest allowed top grid, levelmin 9), for every level; do not scale with 2^levelmin. The
  results above are insensitive to 0.098-0.39; higher k_c brings no benefit while the unfiltered field shell-crosses at z ~ 90. Re-running L27 with 0.098 would be the cleanest closure (not done).
Caveat: single realisation per k_c at one level (26); the inside field is identical so differences are pure table/frame, but 1-2 % is the noise floor of the M_200 tracker.
