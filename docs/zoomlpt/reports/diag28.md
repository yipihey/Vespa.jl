# diag28: why the level-28 halo collapses early (level-26 one-change tests)

Reference: P16 run A at level 26 (`deepzoom/kc/k049`, k_c 0.049, levelmin 9, 6 tiers, device particles, finest cell 0.122 kpc/h). Variants are level-26 ICs
(fast pipeline, `P17_NOISE_GEN=music`) plus z = 200 -> 15.5 runs, `lib/ZoomLPT/scripts/diag28/` (`run_diag.sh`, `cmp_diag.py`), data `deepzoom/diag28/`.
About 1.1 GPU-h used.

## Result: none of (a), (b), (c), nor their combination, reproduces it

| variant | crossing z | M_200m / ref at z = 30 / 22 / 20 / 18 / 16 |
|---|---|---|
| reference | 15.772 | 1 |
| 1. levelmin 10 (6 tiers, k_c pinned 0.049) | run died at z = 20 (Julia task/GC crash) | 1.002 / 1.004 / 1.002 / - / - |
| 2. 7-tier layout (ratio 1.40 like the 8-tier P18 rule; h_top 15.6 kpc/h, `LSTAT_MAX` 7) | 15.817 | 1.022 / 1.021 / 1.013 / 1.020 / 1.009 |
| 3. streamed particles (`P17_PSTREAM=4194304,3`) | 15.772 | 1.000 / 1.001 / 1.001 / 1.003 / 1.001 |
| 1+2+3 plus default k_c 0.098 | 15.771 | 1.027 / 1.025 / 1.011 / 1.006 / 1.006 |

Level 28 is +47 % at z = 30 and crosses at 16.97. The largest variant effect is +2.7 % (the layout, a few % at most). `P18_LSTAT_MAX` (d) is covered in 2
and 1+2+3 (7); not separable further (see 4).

## What the data say instead (all CPU or existing runs)

* **The excess is in the L28 run from step 1, not a late nonlinear effect.** Core contraction `1 - r_h(step)/r_h(1)` relative to the reference
  (`steps.csv`, same dlna schedule): all level-26 variants (incl. k_c 0.098, levelmin 10, layouts, combination) within 0.2 %; level 27 within 0.4 %;
  **level 28 +0.8 % (step 4), +1.0 (8), +2.7 (16), +3.8 (30), +5.0 (50)**. The 9-tier level-28 smoke (`p18/run/smoke28`) is far worse: +14 / +23 / +32 %
  at steps 4 / 8 / 12.
* **Inside ICs are fine.** Tier-0 `-3<psi_r>/r` and `-3<p_r>/r` profiles (r = 0.05-0.6 R_L, `icprofile.py`) agree between L26, L27, L28 to 0.05-0.3 %
  (r > 0.1 R_L); the added octave 27 -> 28 is smaller than 26 -> 27 (rms of psi, parent minus mean of its 8 children: 7.9e-7 vs 1.5e-6, `icmatch.py`). No
  white-noise or transfer artefact (TF slope -1.436 continues smoothly past the CLASS table end, 2.6e4 h/Mpc, into the level-28 band).
* **The level-28 table far field is reproduced at level 26 with null effect.** L26 k_c 0.098 table: l = 1, 2, 3 amplitudes 0.862 / 5.4e-3 / 5.7e-5 vs level 28
  0.860 / 5.4e-3 / 5.5e-5 (level 27: 0.570 / 2.4e-3 / 1.4e-5); frame acceleration 8x. M_200m unchanged (kc_convergence.md). So the doubled k_c / tidal field is
  not the cause (confirmed independently).
* **Dependence on the level-28 configuration.** 9-tier IC (K6 28 / 92 % at tiers 7 / 8, footprint ratio 0.874): +14-32 % early excess; 8-tier IC (K6 0.63 %,
  ratio 0.493): +1-5 %; levels 25-27 (ratio ~0.46): 0. The excess follows the outer-tier / Phi_ext-footprint quality, not the force cell.
  (Level-26 7-tier layout, ratio not measured, gave +1-2 %.)

## 4. Level-28 control
Attempted: 8-tier ICs, `LSTAT_MAX` 7, 12 steps (`diag28/l28ctl`): out of GPU memory at tier_regrid 6 (44.4 GiB), so the cell-size toggle could not be isolated
on these ICs. No further toggle at run time (no pstream: does not fit; `LSTAT_MAX` 5 would change the force cell) was run: budget.

## Diagnosis and proposed fix
Not found by the one-change tests. The cause is specific to the level-28 IC/run configuration, acts on the core from a_start (about 1 % extra infall per
~6 % in a already at step 4), and scales with how badly outer tiers violate K6 / how close the Phi_ext footprint comes to R_valid. Proposed next steps, in order:
1. Add a tier-contribution split: at step 1 compare the force on the core particles with (i) tier 0 only, (ii) + tiers 1-3, (iii) + all tiers, (iv) + table,
   for the L27 and L28 ICs (CPU/one-GPU-step diagnostic on `hybrid_step!`).  The 1 % early excess must show as a force difference there.
2. Build a level-26 IC with a deliberately violating layout (6 tiers with outer ratio forced to ~1.2-1.3, K6 of tiers J-1, J-2 at 20-90 %) and check that it
   reproduces the +14-32 % early excess; if so, K6 must be a hard gate with a tighter value (< 0.1 %), and level 28 needs a layout with the tier tiling validated by
   the actual force at step 1, not by `layout18.jl` alone.
3. If the force split is clean, test the Phi_ext table windowing (R_valid 0.5405 vs R_union 0.472 at level 28).
Until then level 28 results at fixed z are not comparable with levels 25-27 (crossing z 16.97 vs 15.75).
