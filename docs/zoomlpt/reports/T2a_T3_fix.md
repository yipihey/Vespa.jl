# T2a-fix and T3-fix (WP-M): the declared rerun after the image-correction dipole fix

Rerun of the LPT-outside zooms of gates T2a and T3 as declared in ADR-0007 ("Image-correction dipole bug ... declared rerun"). Nothing else was changed: tables are regenerated with the fixed GPU generator, zooms run with exactly the WI settings (GPU runner, parent step list, `ns_images`, matched kernel, parent-coordinate mode, KMFAC 4), metrics are the frozen C1-C6 of `scripts/t2a/metrics.jl`.
Oracle zooms were not rerun: **the oracle columns below are PRE-fix (WG oracle data, made with the old far field and old image term) and are flagged as such.**
Scripts: `lib/ZoomLPT/scripts/fix_rerun/` (`gen_tables.jl`, `run_zoom_m.jl`, `analyze_m.jl`, `compare_fix.jl`). Data: `/zpool/nvme/data/tabel_scratch/zoomlpt/wpM/` (`tables/`, `runs/frozen/lpt/`, `analysis/results.csv`, `analysis/fix_summary.md`, logs in `logs/`).

## Verdict

* **T2a, B = 10 (the frozen primary buffer), median over halo01-10: FAILS, as before.** Same three failing cells: C2 at z = 1 (0.0318) and z = 0.5 (0.0107), C6 at z = 0 (0.0256). Nothing moved across a threshold.
* **T2a, B = 15, median over halo01-10: PASSES every frozen criterion, as before.**
* **T3 (halo01-03, LPT B = 15 vs conv-merge): FAILS, as before.** Pre-fix 5 failing cells; post-fix **6** (C5 at z = 0.5 newly fails, by a hair).
* **C5 (the drift the bug was blamed for): the fix does not remove the LPT excess.** B = 10 medians went UP (0.0159 / 0.0219 / 0.0318 -> 0.0181 / 0.0266 / 0.0384 h at z = 1 / 0.5 / 0); B = 15 medians are unchanged (0.0199 / 0.0279 / 0.0384 -> 0.0198 / 0.0280 / 0.0373 h). On the T3 halos LPT/conv-merge in C5 is 2.06 / 1.74 / 1.26 post-fix against 1.45 / 1.27 / 1.19 pre-fix. The ADR's and WP-K's expectation that "most of the LPT-outside C5 excess is plausibly this bug" is **not supported**.

## What was done

1. **Tables.** 20 tables (halo01-10 x B = 10, 15) from `generate_table(f; device = :gpu, lean = true, ...)` with the pre-fix parameters: order 3, k_c = 0.245, n = 6, N_t = 16, l_max = 24, w = 0.64 R_N, t = 4 h_mesh, D in [D(z = 49), 1], R_out and the rest at their defaults, `mesh = :auto` (M = 74-96). `ZoomLPT.IMAGE_DIPOLE_FIX[]` was true (the script aborts otherwise; ZoomLPT at commit 62655624). 61 s for the first table (JIT), 3.3 s for each of the other 19. Each table was written and re-read (checksum verified).
   * Change against the pre-fix (WH) table: the l = 1 coefficients at D0 differ by 2.5-4.5e-4 (absolute, e.g. halo01_B15 a_1m: (0.007616, -0.08069, 0.06638) -> (0.007798, -0.08102, 0.06654)); all l >= 2 coefficients differ by 2e-6 to 5e-6 of their maximum. The pre-fix WH tables were CPU Float64 with mesh_factor 2, the new ones GPU Float32 with the auto mesh, so the old-new difference is not the dipole fix alone (see Caveats).
   * **CPU spot check: skipped.** The CPU generator needs ~1 h per Np = 256 table, and table generation was restricted to the GPU for this work package. The GPU generator was validated against the CPU generator (Np = 64 and 128, <= 1e-5 rms g_N) and against Ewald (2e-5, l = 1 included) by WP-K after the fix (`T0_generator_gpu.md`); I add no new check.
2. **Zooms.** 20 LPT zooms (10 halos x 2 B). The task text and the ADR say "40 runs"; the WI matrix has exactly 20 frozen LPT zooms (plus 20 oracle zooms, not rerun), and the declared matrix (LPT zooms at B = 10 and 15 for halo01-10) is 20. I ran those 20. All completed, none diverged; 1.1-2.2 s per run (5-11 ms/step), 0.5-0.6 GiB, mesh 74-92.
3. **Analysis.** Same `analyze.jl` logic as WI (copied to `fix_rerun/analyze_m.jl`: paths changed, oracle part removed), same parent snapshots, same references. Pre-fix values are WI's `analysis_b15/results.csv`.

GPU time: tables ~125 s; zooms ~150 s wall for the whole process (JIT, setup, I/O), of which 30 s is time stepping (20 runs).

## Results (medians over halo01-10 for T2a; halo01-03 for T3; thresholds frozen; C3 not evaluable)

Columns: LPT pre = WI (pre-fix), LPT post = WM (post-fix); oracle = PRE-fix (not rerun). h_mesh = 1.953 h^-1 Mpc.

### T2a, B = 10, median over halo01-10, PRE-fix (WI) vs POST-fix (WM) LPT; oracle is PRE-fix (not rerun)

| crit | z | thr | LPT pre | LPT post | oracle (pre-fix) | pre verdict | post verdict |
|---|---|---|---|---|---|---|---|
| C1_h | 1.0 | 0.1 | 0.0232 | 0.0242 | 0.00569 | PASS | PASS |
| C1_h | 0.5 | 0.1 | 0.0355 | 0.0343 | 0.008 | PASS | PASS |
| C1_h | 0.0 | 0.25 | 0.0507 | 0.0593 | 0.0084 | PASS | PASS |
| C2 | 1.0 | 0.01 | 0.0318 | 0.0318 | 0 | FAIL | FAIL |
| C2 | 0.5 | 0.01 | 0.0111 | 0.0107 | 0.000346 | FAIL | FAIL |
| C2 | 0.0 | 0.03 | 0.0198 | 0.0218 | 0.000838 | PASS | PASS |
| C4_h | 1.0 | 0.1 | 0.0326 | 0.0345 | 0.00542 | PASS | PASS |
| C4_h | 0.5 | 0.1 | 0.0448 | 0.0479 | 0.00687 | PASS | PASS |
| C4_h | 0.0 | 0.5 | 0.0577 | 0.0647 | 0.00883 | PASS | PASS |
| C5_h | 1.0 | 0.1 | 0.0159 | 0.0181 | 0.00532 | PASS | PASS |
| C5_h | 0.5 | 0.1 | 0.0219 | 0.0266 | 0.00676 | PASS | PASS |
| C5_h | 0.0 | 0.1 | 0.0318 | 0.0384 | 0.00872 | PASS | PASS |
| C6 (frozen) | 1.0 | 0.02 | 0.0148 | 0.0148 | 0.00378 | PASS | PASS |
| C6 (frozen) | 0.5 | 0.02 | 0.0176 | 0.0183 | 0.00501 | PASS | PASS |
| C6 (frozen) | 0.0 | 0.02 | 0.0255 | 0.0256 | 0.0155 | FAIL | FAIL |
| C6 variant (zone-N only) | 1.0 | - | 0.0155 | 0.0156 | 0.00377 | - | - |
| C6 variant (zone-N only) | 0.5 | - | 0.0197 | 0.0193 | 0.00388 | - | - |
| C6 variant (zone-N only) | 0.0 | - | 0.0314 | 0.0311 | 0.00457 | - | - |

Overall (C1, C2, C4, C5, C6 frozen; C3 not evaluable): pre FAIL, post FAIL

### T2a, B = 15, median over halo01-10, PRE-fix (WI) vs POST-fix (WM) LPT; oracle is PRE-fix (not rerun)

| crit | z | thr | LPT pre | LPT post | oracle (pre-fix) | pre verdict | post verdict |
|---|---|---|---|---|---|---|---|
| C1_h | 1.0 | 0.1 | 0.0203 | 0.0185 | 0.00538 | PASS | PASS |
| C1_h | 0.5 | 0.1 | 0.0274 | 0.0255 | 0.00685 | PASS | PASS |
| C1_h | 0.0 | 0.25 | 0.0351 | 0.0328 | 0.00773 | PASS | PASS |
| C2 | 1.0 | 0.01 | 0.00271 | 0.00271 | 0 | PASS | PASS |
| C2 | 0.5 | 0.01 | 0.00712 | 0.00712 | 0 | PASS | PASS |
| C2 | 0.0 | 0.03 | 0.00664 | 0.00495 | 0.00117 | PASS | PASS |
| C4_h | 1.0 | 0.1 | 0.0224 | 0.0234 | 0.00531 | PASS | PASS |
| C4_h | 0.5 | 0.1 | 0.0294 | 0.0308 | 0.00673 | PASS | PASS |
| C4_h | 0.0 | 0.5 | 0.0405 | 0.0413 | 0.00867 | PASS | PASS |
| C5_h | 1.0 | 0.1 | 0.0199 | 0.0198 | 0.00524 | PASS | PASS |
| C5_h | 0.5 | 0.1 | 0.0279 | 0.028 | 0.00666 | PASS | PASS |
| C5_h | 0.0 | 0.1 | 0.0384 | 0.0373 | 0.0086 | PASS | PASS |
| C6 (frozen) | 1.0 | 0.02 | 0.00692 | 0.00724 | 0.00277 | PASS | PASS |
| C6 (frozen) | 0.5 | 0.02 | 0.00777 | 0.00845 | 0.00317 | PASS | PASS |
| C6 (frozen) | 0.0 | 0.02 | 0.0115 | 0.0112 | 0.00334 | PASS | PASS |
| C6 variant (zone-N only) | 1.0 | - | 0.00692 | 0.00724 | 0.00277 | - | - |
| C6 variant (zone-N only) | 0.5 | - | 0.00777 | 0.00845 | 0.00307 | - | - |
| C6 variant (zone-N only) | 0.0 | - | 0.0119 | 0.0115 | 0.0033 | - | - |

Overall (C1, C2, C4, C5, C6 frozen; C3 not evaluable): pre PASS, post PASS

## Per halo C5 [h] (thr 0.1): pre / post, z = 1, 0.5, 0

| halo | B | z=1 | z=0.5 | z=0 |
|---|---|---|---|---|
| halo01 | 10 | 0.0205 / 0.02 | 0.0307 / 0.0298 | 0.0497 / 0.0484 |
| halo02 | 10 | 0.00702 / 0.00652 | 0.0106 / 0.00975 | 0.0123 / 0.0165 |
| halo03 | 10 | 0.0231 / 0.0304 | 0.0352 / 0.0448 | 0.0587 / 0.0717 |
| halo04 | 10 | 0.012 / 0.0159 | 0.0189 / 0.024 | 0.0285 / 0.0362 |
| halo05 | 10 | 0.0125 / 0.00931 | 0.0188 / 0.0152 | 0.0261 / 0.0281 |
| halo06 | 10 | 0.0142 / 0.0162 | 0.02 / 0.0229 | 0.0301 / 0.0345 |
| halo07 | 10 | 0.0269 / 0.0283 | 0.039 / 0.041 | 0.0582 / 0.0615 |
| halo08 | 10 | 0.0094 / 0.00922 | 0.0159 / 0.0153 | 0.0275 / 0.0257 |
| halo09 | 10 | 0.0348 / 0.0348 | 0.0523 / 0.0524 | 0.0811 / 0.0811 |
| halo10 | 10 | 0.0175 / 0.0217 | 0.0238 / 0.0293 | 0.0335 / 0.0407 |
| halo01 | 15 | 0.011 / 0.009 | 0.016 / 0.0134 | 0.0218 / 0.0194 |
| halo02 | 15 | 0.0262 / 0.0221 | 0.0356 / 0.0302 | 0.0419 / 0.0352 |
| halo03 | 15 | 0.0142 / 0.0202 | 0.0212 / 0.029 | 0.0332 / 0.0449 |
| halo04 | 15 | 0.012 / 0.00885 | 0.0163 / 0.0121 | 0.021 / 0.015 |
| halo05 | 15 | 0.00871 / 0.00454 | 0.00912 / 0.00403 | 0.0125 / 0.0191 |
| halo06 | 15 | 0.0218 / 0.0207 | 0.0302 / 0.0286 | 0.0418 / 0.0395 |
| halo07 | 15 | 0.0179 / 0.0194 | 0.0255 / 0.0274 | 0.0366 / 0.0388 |
| halo08 | 15 | 0.0228 / 0.0207 | 0.0314 / 0.0287 | 0.0403 / 0.0372 |
| halo09 | 15 | 0.023 / 0.0237 | 0.0343 / 0.0349 | 0.0534 / 0.0529 |
| halo10 | 15 | 0.0242 / 0.0191 | 0.0325 / 0.0259 | 0.0462 / 0.0373 |

## Per halo C2: pre / post, z = 1, 0.5, 0

| halo | B | z=1 | z=0.5 | z=0 |
|---|---|---|---|---|
| halo01 | 10 | 0.038 / 0.038 | 0.00899 / 0.0083 | 0.00474 / 0.00497 |
| halo02 | 10 | 0.0305 / 0.0305 | 0.235 / 0.235 | 0.00721 / 0.0122 |
| halo03 | 10 | 0.00193 / 0 | 0.00604 / 0.00453 | 0.0247 / 0.0254 |
| halo04 | 10 | 0 / 0 | 0.00562 / 0.00562 | 0.00143 / 0.00143 |
| halo05 | 10 | 0.00386 / 0.00386 | 0.0017 / 0.0017 | 0.0294 / 0.0675 |
| halo06 | 10 | 0.00725 / 0.00725 | 0.0195 / 0.0195 | 0.0243 / 0.0252 |
| halo07 | 10 | 0.033 / 0.033 | 0.0132 / 0.0132 | 0.0153 / 0.0193 |
| halo08 | 10 | 0.0642 / 0.0642 | 0.0219 / 0.0219 | 0.0042 / 0.00513 |
| halo09 | 10 | 0.283 / 0.283 | 0.00414 / 0.0031 | 0.476 / 0.478 |
| halo10 | 10 | 0.157 / 0.157 | 0.161 / 0.16 | 0.0327 / 0.0243 |
| halo01 | 15 | 0.0272 / 0.0272 | 0.029 / 0.0145 | 0.0212 / 0.0205 |
| halo02 | 15 | 0.00169 / 0.00169 | 0.00583 / 0.00583 | 0.0132 / 0.0107 |
| halo03 | 15 | 0 / 0 | 0.00755 / 0.000755 | 0.00377 / 0.00446 |
| halo04 | 15 | 0.00615 / 0.00615 | 0.0075 / 0.0075 | 0.0114 / 0.0111 |
| halo05 | 15 | 0.0849 / 0.0849 | 0 / 0.0017 | 0.00436 / 0.00363 |
| halo06 | 15 | 0 / 0 | 0.00835 / 0.00835 | 0.00217 / 0.00261 |
| halo07 | 15 | 0 / 0 | 0.00188 / 0.00188 | 0.0202 / 0.0238 |
| halo08 | 15 | 0 / 0 | 0.00675 / 0.00675 | 0.00373 / 0.00373 |
| halo09 | 15 | 0.00372 / 0.00372 | 0.00207 / 0.00827 | 0.00197 / 0.00247 |
| halo10 | 15 | 0.00375 / 0.00375 | 0.00995 / 0.00995 | 0.00892 / 0.00545 |

## Per halo C6 frozen: pre / post, z = 1, 0.5, 0

| halo | B | z=1 | z=0.5 | z=0 |
|---|---|---|---|---|
| halo01 | 10 | 0.0175 / 0.018 | 0.0165 / 0.018 | 0.0232 / 0.0232 |
| halo02 | 10 | 0.0175 / 0.017 | 0.0154 / 0.0148 | 0.0259 / 0.0249 |
| halo03 | 10 | 0.00918 / 0.00979 | 0.0128 / 0.0128 | 0.0224 / 0.0237 |
| halo04 | 10 | 0.0135 / 0.0141 | 0.0236 / 0.0229 | 0.0147 / 0.0153 |
| halo05 | 10 | 0.0162 / 0.0156 | 0.0214 / 0.0208 | 0.0324 / 0.0318 |
| halo06 | 10 | 0.00782 / 0.00842 | 0.0158 / 0.0152 | 0.0169 / 0.0163 |
| halo07 | 10 | 0.0225 / 0.0232 | 0.0276 / 0.0283 | 0.025 / 0.0264 |
| halo08 | 10 | 0.0119 / 0.0119 | 0.0208 / 0.0201 | 0.0296 / 0.0296 |
| halo09 | 10 | 0.0147 / 0.0134 | 0.0167 / 0.0167 | 0.171 / 0.171 |
| halo10 | 10 | 0.0148 / 0.0155 | 0.0186 / 0.0186 | 0.0297 / 0.0312 |
| halo01 | 15 | 0.00522 / 0.0049 | 0.00753 / 0.00819 | 0.00883 / 0.00851 |
| halo02 | 15 | 0.00634 / 0.00701 | 0.00667 / 0.00834 | 0.00934 / 0.00967 |
| halo03 | 15 | 0.00679 / 0.00754 | 0.009 / 0.00937 | 0.0113 / 0.0109 |
| halo04 | 15 | 0.00667 / 0.00667 | 0.00706 / 0.00706 | 0.0149 / 0.0141 |
| halo05 | 15 | 0.00631 / 0.00556 | 0.00738 / 0.00701 | 0.0111 / 0.0111 |
| halo06 | 15 | 0.0078 / 0.00743 | 0.00819 / 0.00856 | 0.0122 / 0.0119 |
| halo07 | 15 | 0.00997 / 0.00956 | 0.0104 / 0.0108 | 0.0116 / 0.0112 |
| halo08 | 15 | 0.00925 / 0.00799 | 0.008 / 0.00884 | 0.0176 / 0.0172 |
| halo09 | 15 | 0.00706 / 0.00706 | 0.0129 / 0.0122 | 0.0649 / 0.0649 |
| halo10 | 15 | 0.00799 / 0.00887 | 0.00666 / 0.00711 | 0.00801 / 0.00757 |

### Per-halo C5 [h] (thr 0.1), pre / post

| halo | B | z=1 | z=0.5 | z=0 |
|---|---|---|---|---|
| halo01 | 10 | 0.0205 / 0.02 | 0.0307 / 0.0298 | 0.0497 / 0.0484 |
| halo02 | 10 | 0.00702 / 0.00652 | 0.0106 / 0.00975 | 0.0123 / 0.0165 |
| halo03 | 10 | 0.0231 / 0.0304 | 0.0352 / 0.0448 | 0.0587 / 0.0717 |
| halo04 | 10 | 0.012 / 0.0159 | 0.0189 / 0.024 | 0.0285 / 0.0362 |
| halo05 | 10 | 0.0125 / 0.00931 | 0.0188 / 0.0152 | 0.0261 / 0.0281 |
| halo06 | 10 | 0.0142 / 0.0162 | 0.02 / 0.0229 | 0.0301 / 0.0345 |
| halo07 | 10 | 0.0269 / 0.0283 | 0.039 / 0.041 | 0.0582 / 0.0615 |
| halo08 | 10 | 0.0094 / 0.00922 | 0.0159 / 0.0153 | 0.0275 / 0.0257 |
| halo09 | 10 | 0.0348 / 0.0348 | 0.0523 / 0.0524 | 0.0811 / 0.0811 |
| halo10 | 10 | 0.0175 / 0.0217 | 0.0238 / 0.0293 | 0.0335 / 0.0407 |
| halo01 | 15 | 0.011 / 0.009 | 0.016 / 0.0134 | 0.0218 / 0.0194 |
| halo02 | 15 | 0.0262 / 0.0221 | 0.0356 / 0.0302 | 0.0419 / 0.0352 |
| halo03 | 15 | 0.0142 / 0.0202 | 0.0212 / 0.029 | 0.0332 / 0.0449 |
| halo04 | 15 | 0.012 / 0.00885 | 0.0163 / 0.0121 | 0.021 / 0.015 |
| halo05 | 15 | 0.00871 / 0.00454 | 0.00912 / 0.00403 | 0.0125 / 0.0191 |
| halo06 | 15 | 0.0218 / 0.0207 | 0.0302 / 0.0286 | 0.0418 / 0.0395 |
| halo07 | 15 | 0.0179 / 0.0194 | 0.0255 / 0.0274 | 0.0366 / 0.0388 |
| halo08 | 15 | 0.0228 / 0.0207 | 0.0314 / 0.0287 | 0.0403 / 0.0372 |
| halo09 | 15 | 0.023 / 0.0237 | 0.0343 / 0.0349 | 0.0534 / 0.0529 |
| halo10 | 15 | 0.0242 / 0.0191 | 0.0325 / 0.0259 | 0.0462 / 0.0373 |

### T3 (halo01-03, B = 15): LPT pre / post against the unchanged conv-merge (WJ)

| crit | z | thr | LPT pre | LPT post | conv-merge | 1.5 x merge | 0.25 thr | pre T3 | post T3 | post/merge |
|---|---|---|---|---|---|---|---|---|---|---|
| C1_h | 1.0 | 0.1 | 0.0203 | 0.0165 | 0.0099 | 0.0148 | 0.025 | pass | pass | 1.66 |
| C1_h | 0.5 | 0.1 | 0.0277 | 0.0262 | 0.0142 | 0.0213 | 0.025 | FAIL | FAIL | 1.85 |
| C1_h | 0.0 | 0.25 | 0.032 | 0.0329 | 0.0265 | 0.0398 | 0.0625 | pass | pass | 1.24 |
| C2 | 1.0 | 0.01 | 0.00169 | 0.00169 | 0 | 0 | 0.0025 | pass | pass | NaN |
| C2 | 0.5 | 0.01 | 0.00755 | 0.00583 | 0.0167 | 0.025 | 0.0025 | pass | pass | 0.35 |
| C2 | 0.0 | 0.03 | 0.0132 | 0.0107 | 0.00439 | 0.00658 | 0.0075 | FAIL | FAIL | 2.43 |
| C4_h | 1.0 | 0.1 | 0.0244 | 0.0244 | 0.01 | 0.015 | 0.025 | pass | pass | 2.43 |
| C4_h | 0.5 | 0.1 | 0.0332 | 0.0327 | 0.0165 | 0.0248 | 0.025 | FAIL | FAIL | 1.98 |
| C4_h | 0.0 | 0.5 | 0.047 | 0.0483 | 0.0298 | 0.0448 | 0.125 | pass | pass | 1.62 |
| C5_h | 1.0 | 0.1 | 0.0142 | 0.0202 | 0.00982 | 0.0147 | 0.025 | pass | pass | 2.06 |
| C5_h | 0.5 | 0.1 | 0.0212 | 0.029 | 0.0167 | 0.025 | 0.025 | pass | FAIL | 1.74 |
| C5_h | 0.0 | 0.1 | 0.0332 | 0.0352 | 0.0278 | 0.0418 | 0.025 | pass | pass | 1.26 |
| C6 | 1.0 | 0.02 | 0.00634 | 0.00701 | 0.00359 | 0.00539 | 0.005 | FAIL | FAIL | 1.95 |
| C6 | 0.5 | 0.02 | 0.00753 | 0.00834 | 0.005 | 0.00751 | 0.005 | FAIL | FAIL | 1.67 |
| C6 | 0.0 | 0.02 | 0.00934 | 0.00967 | 0.00654 | 0.00981 | 0.005 | pass | pass | 1.48 |

**T3 criterion: pre FAIL (5 failing cells), post FAIL (6 failing cells).**

T2a overall verdicts: B=10 pre FAIL / post FAIL; B=15 pre PASS / post PASS

### T3 per-halo C5 (h): LPT pre / post / conv-merge

| halo | z=1 | z=0.5 | z=0 |
|---|---|---|---|
| halo01 | 0.011 / 0.009 / 0.00982 | 0.016 / 0.0134 / 0.0167 | 0.0218 / 0.0194 / 0.0278 |
| halo02 | 0.0262 / 0.0221 / 0.0115 | 0.0356 / 0.0302 / 0.0197 | 0.0419 / 0.0352 / 0.0359 |
| halo03 | 0.0142 / 0.0202 / 0.00926 | 0.0212 / 0.029 / 0.0144 | 0.0332 / 0.0449 / 0.0233 |

### Per-halo C2 and C6 pre / post (z = 1, 0.5, 0)
(C2 shows the merger-flip outliers, unchanged: halo09 B = 10 0.28 / 0.48; halo02 B = 10 0.235 at z = 0.5; halo10 B = 10 0.16; halo05 B = 15 0.085 at z = 1. The full per-halo tables are in `analysis/fix_summary.md`.)

### Expansion validity (min R_valid/max_N|x-x_c| over the run, parent-R_valid) and cost, post-fix

| target | B | min ratio post | min ratio pre | end ratio post | #steps<1 post | mesh | run s | C5 track max h post / pre |
|---|---|---|---|---|---|---|---|---|
| halo01 | 10 | 0.751 | 0.751 | 0.751 | 30 | 80 | 2.19 | 0.0484 / 0.0497 |
| halo02 | 10 | 0.653 | 0.653 | 0.653 | 38 | 80 | 1.38 | 0.0165 / 0.0123 |
| halo03 | 10 | 0.864 | 0.865 | 0.864 | 19 | 80 | 1.35 | 0.0717 / 0.0587 |
| halo04 | 10 | 0.879 | 0.879 | 0.879 | 16 | 74 | 1.3 | 0.0362 / 0.0285 |
| halo05 | 10 | 0.864 | 0.864 | 0.864 | 16 | 76 | 1.45 | 0.0281 / 0.0261 |
| halo06 | 10 | 0.941 | 0.941 | 0.941 | 9 | 82 | 1.13 | 0.0345 / 0.0301 |
| halo07 | 10 | 0.883 | 0.883 | 0.883 | 15 | 76 | 1.26 | 0.0615 / 0.0582 |
| halo08 | 10 | 0.729 | 0.729 | 0.729 | 34 | 80 | 1.47 | 0.0257 / 0.0275 |
| halo09 | 10 | 0.767 | 0.767 | 0.767 | 31 | 78 | 1.23 | 0.0811 / 0.0811 |
| halo10 | 10 | 0.991 | 0.991 | 0.991 | 2 | 78 | 1.32 | 0.0407 / 0.0335 |
| halo01 | 15 | 0.835 | 0.835 | 0.835 | 23 | 92 | 1.51 | 0.0194 / 0.0218 |
| halo02 | 15 | 0.896 | 0.897 | 0.896 | 16 | 84 | 1.65 | 0.0352 / 0.0419 |
| halo03 | 15 | 0.751 | 0.751 | 0.751 | 32 | 88 | 1.81 | 0.0449 / 0.0332 |
| halo04 | 15 | 0.913 | 0.913 | 0.913 | 12 | 80 | 1.48 | 0.015 / 0.021 |
| halo05 | 15 | 1.01 | 1.01 | 1.01 | 0 | 86 | 1.67 | 0.0191 / 0.0125 |
| halo06 | 15 | 0.957 | 0.957 | 0.957 | 7 | 92 | 1.73 | 0.0395 / 0.0418 |
| halo07 | 15 | 0.94 | 0.94 | 0.94 | 11 | 88 | 1.65 | 0.0388 / 0.0366 |
| halo08 | 15 | 0.743 | 0.742 | 0.743 | 35 | 86 | 1.59 | 0.0372 / 0.0403 |
| halo09 | 15 | 0.874 | 0.874 | 0.874 | 17 | 86 | 1.66 | 0.0529 / 0.0534 |
| halo10 | 15 | 0.882 | 0.882 | 0.882 | 19 | 92 | 1.33 | 0.0373 / 0.0462 |

Expansion validity is unchanged by the fix (the ratio depends on the table's R_valid and the run's x_LPT; min ratio 0.65-1.01 for both buffers, as before) and, as in T2a-ext, it is not what limits accuracy.

## Reading and caveats

* **No gate changes status.** T2a fails at B = 10 and passes at B = 15; T3 fails. The post-fix numbers supersede the pre-fix ones as the result of the frozen tests (ADR rule 4), and the verdicts are the same.
* **The dipole fix is not the explanation of the C5 excess.** WP-K estimated a rigid zone-N shift of 0.0045 / 0.0059 / 0.0079 h at z = 1 / 0.5 / 0 for halo01_B15. The observed pre-to-post changes in C5 are per-halo changes of either sign and of up to 0.012 h (halo03 B = 15: 0.0142 -> 0.0202 at z = 1, 0.0332 -> 0.0449 at z = 0; halo05 B = 15: 0.0125 -> 0.0191 at z = 0; halo10 B = 15: 0.0462 -> 0.0373). For halo01 B = 15 (the case WP-K computed) C5 fell by 0.0020 / 0.0026 / 0.0024 h, the right sign and 30-45 % of the predicted size.
* **Confounded comparison.** Pre-fix tables were CPU Float64, mesh_factor 2 (the node-comb mesh, ~1e-3 in l = 4-8 per WP-K); post-fix tables are GPU Float32 with `mesh = :auto`. The runtime N-union-S image dipole term also changed. The pre/post difference therefore contains all of: the l = 1 fix in the table, the l = 1 fix in the runtime N-union-S term, the mesh change and Float32 table noise. I did not run an isolation (table with the fix switched off on the same GPU path, or fix in the table only); that would be extra runs outside the declared matrix. The scatter of the changes (up to 0.012 h, either sign) is larger than the 0.005-0.008 h dipole effect, so the other changes (mesh/Float32 and the l >= 2 differences of 2-5e-6) are not negligible for C5, or the dipole effect is of different size in the zoom than WP-K's integration estimated.
* **Where the T3 gap sits.** LPT/conv-merge post-fix: C1 1.66 / 1.85 / 1.24, C4 2.43 / 1.98 / 1.62, C5 2.06 / 1.74 / 1.26, C6 1.95 / 1.67 / 1.48, C2 at z = 0 2.43 (z = 1: merge is 0). The five pre-fix failing cells stay failing within a few percent (C6 at z = 0.5 by 0.4 % pre-fix, 11 % post); C5 at z = 0.5 moves from pass to fail (0.0290 against the allowed 0.0250).
* **Oracle values are pre-fix.** They carry the old far field. If the dipole bug had a material effect on them it would show in C5, where the oracle is 0.005-0.009 h; it was not rerun, and I make no claim about its post-fix values.
* The C6 columns use the frozen definition (zoom: zone-N particles only vs all parent particles in the R_N/2 sphere); the zone-N-only variant is listed in the B = 10 / B = 15 tables.
