# Minihalo-following frame and convergence of the first collapse (n2 -> n3)

Branch `blockamr-stream`. Code: `BlockAMR.set_frame_accel!` / `set_frame_boost!` (zoom_hybrid.jl, zoom_gas.jl), driver switch `GAS_HF=1` (+ `GAS_HF_NH/RAMP/TAU/R`; `GAS_HFMON=1` logs only) in `run_gas.jl`; launcher `conv_run.sh`; analysis `conv_analyze.jl`, `conv_table.py`; tests `lib/BlockAMR/test/test_frame_follow.jl` (14 tests, pass; test_dynframe passes). Data: `deepzoom/gas/deep/n3/<run>/<run>/` (snapshots, `hf.csv` = DM-core velocity in the frame per step), `n3/*_metrics.csv`, `n3/conv_table.md`.

## 1. Frame
On top of the baryon frame (dynamic frame, `source = :l1`). When n_H,max > 30 cm^-3 (`GAS_HF_NH`), the frame velocity is relaxed toward the mean velocity of the tier-0 DM within 3 ckpc/h of the shrinking-sphere centre of the target minihalo (about R200): per root step dv = w(a) min(1, dln a / tau) v_core, w = smoothstep over `RAMP` = 0.004 in ln a, tau = 0.002 (v_core = 13.6 km/s at the switch, z = 22). dv enters as a constant extra frame acceleration gx = L dv / (1.5 Om kick(a,a')) over the step, added to the frame's g: the frame is kicked with g + gx, every DM particle gets -gx/L through the same `-g` term as the l=1 force, every gas cell -kf gx/L (both KDK halves, `gaszoom_step!`), the frame position integrates the momentum, and the table/hole/shell offset x_d - x_c,table, the outer-stream offset (p_d - p_f)/L and the checkpoint state (gx stored) follow through the existing dynamic-frame code. The cached acceleration is corrected in place, so no force re-evaluation.
Tests (CPU, duck-typed): zero boost leaves the cached acceleration and g untouched; the boost gives g + gx, particle acceleration -gx/L, frame momentum +L dv and particle velocity -dv over a KDK step, and later evaluations include gx; Galilean invariance of the kinematics (free particles, lab position and velocity identical for no boost vs a smoothstep boost schedule to < 1e-6). Hydro Galilean invariance is test_baryon_frame.jl (unchanged). In the run: DM-core velocity in the frame 13.6 -> 0.1 km/s within 10 steps and stays < 0.2 km/s (hf.csv); the cumulative boost is 14 km/s (the infall of the whole fine region toward the neighbour halo). The "inside band" buffer mismatch (13.1 km/s) is the same as in the baryon-frame run (pre-existing).

## 2. Setup and fixed definitions
All runs restart from `n2/n2/ckpt_z22.jls` (z = 22, n_H,max = 88), n2 configuration (level 18 cap, B = 8, NREF 32, TGTR 1, adaptive regrid, margin 0.05/build 0.25), run to n_H,max = 1e6 (c18/c19: 1e7). Snapshots at the first step with n_H,max >= 1e3, 1e4, 1e5, 3e5, 1e6; each metric is log-interpolated in n_H,max to exactly 1e4/1e5/1e6 (`conv_table.py`).
**Clump (one definition):** the connected set of leaf cells with n_H > 1e3 cm^-3 containing the densest cell; M_gas = sum f_b rho dx^3; M_BE = 1.18 c_s^3/(G^1.5 sqrt(rho_edge)) with rho_edge = 0.1 rho_max, c_s from the mass-weighted clump T (= clump B of baryon_frame.md; reproduces n2: 462 Msun, M/M_BE = 1.96). Core T, x_H2, x_HD = mass-weighted over cells with n_H > 0.5 n_H,max. lamJ/dx: gamma = 5/3, mu = 1.22, gas density only, minimum over cells with n_H > 0.01 n_H,max. |v|: mass-weighted bulk gas velocity |<v>| within 1 ckpc/h of the peak, in the run's frame.

## 3. Results at matched n_H (A = baryon frame, no following; H = following frame, defaults)
| run | z(1e4) | z(1e5) | z(1e6) | T_core 1e5 / 1e6 [K] | x_H2 1e6 | x_HD 1e6 | M/M_BE 1e6 | lamJ/dx 1e6 | \|<v>\| 1 ckpc/h |
|---|---|---|---|---|---|---|---|---|---|
| A: base | 21.616 | 21.581 | 21.570 | 525 / 655 | 2.0e-3 | 2.6e-7 | 1.93 | 44.7 | 15.5 km/s |
| H: hf | 21.682 | 21.670 | 21.667 | 607 / 608 | 2.25e-3 | 2.9e-7 | 0.37 | 40.2 | 3.7 km/s |
| H, tau/ramp x4, R 6 (hf_slow) | 21.660 | 21.638 | 21.632 | 563 / 775 | 2.1e-3 | 2.8e-7 | 0.74 | 41.7 | 7.4 km/s |
| H, tau/ramp /4 (hf_fast) | 21.691 | 21.674 | 21.668 | 564 / 701 | 2.2e-3 | 3.0e-7 | 0.49 | 40.2 | 3.7 km/s |

**(a) Frame.** The collapse redshift is frame dependent at Delta z = 0.10 (0.45 % in a, ~15 % of the 22 -> 1e6 collapse time): z(1e6) = 21.570 (no following), 21.632 (residual 7 km/s), 21.667 (3.7 km/s), 21.668 (faster following), i.e. monotone in the residual advection speed and saturating once the DM core is at rest (residual 3.7 km/s is gas infall relative to DM, not frame). Collapse is earlier in the better frame: advection of the core through the mesh at 15 km/s delays/smears it (also seen as the n2 vs n2t difference of 0.11). The following frame is the better-converged choice (n_H,max reached in 311 steps vs 357); at matched n_H the chemistry agrees across frames to T 10-25 % (scatter between neighbouring runs is of this size: e.g. T_core(1e6) 504-775 K), x_H2 10 %, x_HD 10 %. M/M_BE of the clump is NOT frame-converged (1.9 vs 0.4-0.7 at 1e6): in the unfollowed frame more gas accumulates above 1e3 (506 vs 129-214 Msun) before the peak reaches 1e6. Within the following family (tau x0.25 ... x4) z varies by 0.035, of which the hf vs hf_fast difference is 0.001.

**(c) Region radius** (Jeans region / target sphere, comoving kpc/h: following frame JRAD 10, 20, 45 (default, TGTR 1), 90 with TGTR 2): z(1e6) = 21.658, 21.658, 21.667, 21.656; z(1e4) 21.682 for all; T_core, x_H2, x_HD(1e5, 1e6) within 5 %, 10 %, 5 % of each other except T_core(1e6) 504-608 K (20 %); lamJ/dx 32-40. Baryon frame JRAD 20/45/90: z(1e6) = 21.567/21.570/21.577. **Converged to dz <= 0.01, chemistry to ~10 %** (T 20 %).

**(b) Jeans 32 vs 64 (not converged in z).** 44 GiB do not hold J64 over the whole collapse: J64 restarts OOM at the first regrid for JRAD 10-45 (even with build margin 0.05) and run only with JFLOOR 450 (Jeans criterion on cells above 450 mean density, JRAD 20), where it OOMs at n_H = 1.3e5 (62.6 k blocks); J48 (JRAD 10, margin 0.05) OOMs at 2.4e5. Controls at the same settings: J32 with JFLOOR 450 (z 21.701 / 21.688 / 21.651 at 1e4/1e5/1e6; floor effect 0.007 vs JFLOOR 30), J32 JRAD 10 with margin 0.05 (21.674 / 21.649 / 21.639; margin effect 0.01-0.03).
| | z(1e4) | z(1e5) | T_core 1e4 / 1e5 | x_H2 1e4 / 1e5 | x_HD 1e4 / 1e5 | M/M_BE 1e5 |
|---|---|---|---|---|---|---|
| J32 (JFLOOR 450) | 21.701 | 21.688 | 506 / 583 | 1.20e-3 / 1.62e-3 | 1.83e-7 / 2.16e-7 | 0.107 |
| J64 (JFLOOR 450) | 21.782 | 21.770 | 490 / 670 | 1.19e-3 / 1.58e-3 | 2.01e-7 / 2.16e-7 | 0.034 |
| J32 (JRAD 10, margin .05) | 21.674 | 21.649 | 495 / 617 | 1.23e-3 / 1.68e-3 | 1.89e-7 / 2.26e-7 | 0.161 |
| J48 (JRAD 10, margin .05) | 21.747 | 21.728 | 549 / 596 | 1.20e-3 / 1.64e-3 | 1.82e-7 / 2.21e-7 | 0.060 |
Doubling the Jeans resolution moves the collapse **earlier by Dz = 0.08** (J32 -> J64; J48 already gives 0.07) at 1e4 and 1e5, and the clump mass above 1e3 and M/M_BE fall by 3x (the envelope is better resolved/less diffused). T, x_H2, x_HD at matched n_H are unchanged to 10 % (x_HD(1e4) 10 %, T(1e5) 15 %). The J32 -> J48 -> J64 steps (0.07, ~0.03 more) suggest convergence at a further ~0.03-0.05 in z, not established; a clean test needs J64 from an earlier checkpoint with more memory (restart at z = 22 also re-refines a state built at J32). lamJ/dx at the core: 30-45 (J32), 48-73 (J48/J64) as intended.

**(d) Level cap +1.** At J32 the cap (18) binds only at n_H ~ 1.4e6 (lamJ/dx = 28 at 1e6, 23 at 4.2e6, 16 at 1.2e7; no violating cell below the cap). Cap 19 (J32, JRAD 20, to 1e7) OOMs at n_H = 2.3e5 (78.9 k blocks), so the cap +1 comparison exists only below the binding density, where cap 18 and 19 agree to 0.1 % (z 21.6703 vs 21.6702 at 1e5, T 613 vs 607 K). Not affordable on 44 GiB. Cap-18 run to 1e7 (hf_c18_nh1e7, 707 steps, 26 min): z = 21.6155, T_core 725 K, x_H2 3.7e-3, x_HD 4.9e-7, M/M_BE = 2.96 (M_B = 274 Msun): the clump is Bonnor-Ebert unstable by 3e6, i.e. the core collapses, resolution at the cap < 32 beyond 1.4e6.

## 4. What is converged
* **Chemistry/thermal state at matched n_H (T, x_H2, x_HD): to ~10-20 %** against frame, region radius, Jeans 32/48/64 (T 20 % scatter at 1e6; x_HD 10 %). Floor: run-to-run scatter at fixed settings of 10-20 % in T.
* **Collapse redshift: not converged.** Frame choice 0.10 (resolved by the following frame; following parameters 0.001-0.03 once core DM is at rest), Jeans resolution 0.08 (open; sign: finer = earlier), region radius and level cap < 0.01 (cap only tested below its binding density). Best estimate z(n_H = 1e6) ~ 21.66 (J32, following) minus a further >= 0.08 for resolution, i.e. ~21.7-21.75; the frame-only conclusion z = 21.55 (n2) was ~0.15-0.2 too late.
* **M/M_BE and clump mass: not converged** (frame 5x, Jeans 3x); use only as a qualitative instability indicator (M/M_BE > 1 at 1e7 in the best frame).
* **|v_gas| in the frame near the core:** 15.5 -> 3.7 km/s (|<v>| within 1 ckpc/h; mean speed 16.3 -> 6.1); the residual is gas infall relative to the DM core.
* min lamJ/dx (any level) stays at 4-5 outside the Jeans region/under the criterion (leaf cells outside the region), as before; core lamJ/dx >= 28 up to 1e6.

## 5. Cost and caveats
GPU time used: ~3 GPU-h of the 5 (24 runs of 5-26 min incl. 6 OOM starts, 1 failed J64/J48/cap-19 run each). OOM wall: J >= 48 and cap 19 do not fit the 44 GiB limit at n_H > 1-2e5.
All runs restart at z = 22 from a J32/cap-18 state; the full-run (from z = 200) frame comparison is n2/n2t (baryon_frame.md) and is not repeated; the following frame is applied from z = 22 only (the switch criterion n_H,max > 30 is met at the restart). The inside-band outer-buffer velocity mismatch (13 km/s) is pre-existing and identical in all frames. One halo, one realization.

## 6. Outputs
Slices of the converged-frame collapse in proper pc (n_H,max = 1.2e7, z = 21.6155, M200m = 1.78e6 Msun, R200 = 2.56 ckpc/h; and n_H,max = 1.0e6, z = 21.667; zoom widths 20, 2, 0.2, 0.02 ckpc/h; rows n_H, T, x_H2, x_HD, |v|): `deepzoom/gas/deep/n3/n3_hf_nH1e7_proper_zoom*.jpg`, `n3_hf_nH1e6_proper_zoom*.jpg` (JPEG <= 1280 px), h5 + logs in `n3/slices/`.

## 7. Gas memory (stage 2): what filled the 44 GiB, what was fixed, rerun of the OOM cases (merged code, 29 Nov)
**Measured** (`BlockAMR.memaudit_all`, `GAS_MEMAUDIT=<n>` in run_gas.jl: walks hz/gs, closures and every module cache; groups by class; GC + `CUDA.reclaim()` before reading the pool; plus `memory_report` and an audit at failure).  J64 (JFLOOR 450, JRAD 20) restart, step 300 (63 k blocks, 19 levels, parent-first level steps, f32 gas, nsp = 3), audited 31.0 GiB, pool in use 38.3 GiB before the GC fix of the reading (GC lag), ~2 GiB of context / cuFFT beyond the audit with GC:

| class | GiB | note |
|---|---|---|
| R gas pools (6 f32) | 4.8 | stride 1728 per 512 active cells (B = 8, ng = 2); caps were 1.9 x live blocks |
| O ping-pong twins (6 gas + 3 u16) | 4.8 + 1.2 | dead outside a level's own RK2 step |
| species sp / spr (u16, f32 sigma-Delta) | 1.2 / 2.4 | |
| phi, rhs, dm (f32) | 2.4 | |
| parent-first stash (start-of-step state of every level with children) | 4.8 + 1.2 | 8.7 + 2.2 at the J64 JRAD-45 failure state |
| frozen tier selections `_TIERREF` (4 x 1.0 GiB) + shifted copies (dynamic frame; 3 x 1.1 GiB, found only after the audit learned to walk closures) | 4.2 + 3.3 | cap 19: 4.4 + 3.3 |
| MG scratch, tables, particles, covmask, regrid scratch | < 2 | |

**Root cause of the earlier OOMs.** The "J64 / J48 / cap 19 OOM at n_H ~ 1-2e5" were mostly the per-step lattice-hole accumulator leak fixed by the l29-run merge (c0b80b05): the same J64 (JFLOOR 450, JRAD 20) restart that died at n_H = 1.3e5 / step 301 with 41 GiB now runs to n_H = 1.15e6 in 475 s at 38-40 GiB (J64 steady state: 31 GiB audited).  What remains is the true capacity: J64 with the default region (JRAD 45) needs > 44 GiB at the very first regrid (L9 alone has 33.6 k blocks, 20.7 GB of pools audited + 11 GB stash), and cap 19 hits a transient (below).

**Slimming implemented** (`BAM_SLIM=1` / `BlockAMR.slim_pools!`; physics bit-identical; tests `test_slim.jl`: 36 checks on CPU + CUDA; 40-step gas restart identical to 4-5 digits, 258.8 vs 260.8 s): (1) the O twins of all levels are ONE shared set (the RK2 stage 1 -> stage 2 hand-over is the only time they live; parent-first keeps the NEW state in the R-sized arrays during the children; `compact_level!` permutes through the shared set and copies back); (2) the chemistry gather/scatter scratch is shared; (3) the dynamic-frame shifted tier selections use one scratch; (4) after a regrid compaction each level is trimmed to 1.1 x live slots (the churn slack: cap sum was 1.9 x live in the J64 f450 run); (5) allocation retry with GC + allocator reclaim, and a GC + reclaim at the start of every regrid.  Saving at the same J32 state: (J32 n2-style restart, 309 steps) audited 36.4 -> 26.3 GiB (-10.1; -28 %), at step 300: 38.4 -> 27.7 GiB; cap-19 run: pool in use 40.8 -> 30.8 GiB at step 300-320.  Not done (next levers): stash only for the C/F-boundary parent blocks (-6..-9 GiB), one nested tier-selection array instead of one copy per level (-4 GiB), sharing rhs/dm (-1.5 GiB), extending `:stream` to the RK2 + level-step path (large change; `:stream` is CTU-only by construction).

**Cap 19 still stops at n_H ~ 3e5** (step 326), with or without slimming: at rest the slim run holds 30 GiB, but the regrid at that step creates a transient L19 of 45.7 k blocks (the next regrid trims it to 6.2 k; cap-18 meshes never see it) and the 600 MiB allocation hits the 44 GiB limit with 41.9 GiB in use.  So the blocking quantity is the cascade's intermediate mesh, not the steady state; it needs a gentler cascade (or the -10..-15 GiB above), not more slimming of the resident classes.

**Converged-collapse numbers (J64, JFLOOR 450, JRAD 20, following frame; same clump definition; to n_H = 1e6 for the first time):**

| run | z(1e4) | z(1e5) | z(1e6) | T_core 1e5 / 1e6 [K] | x_H2 1e6 | M_gas(clump) 1e6 [Msun] | M/M_BE 1e6 | lamJ/dx 1e6 |
|---|---|---|---|---|---|---|---|---|
| J32 (JFLOOR 450) | 21.7013 | 21.6878 | 21.6514 | 583 / 713 | 2.05e-3 | 219 | 0.65 | 40 |
| **J64 (JFLOOR 450)** | 21.7821 | 21.7713 | **21.7456** | 688 / 574 | 2.56e-3 | **82** | **0.23** | 50 |

Doubling the Jeans resolution moves the collapse earlier by Dz = 0.081 / 0.084 / **0.095** at n_H = 1e4 / 1e5 / 1e6 (the 1e4, 1e5 values reproduce the pre-merge J64 run to 0.001, so the merge changed nothing physical) and cuts the clump mass 2.7x (M_BE-relative 0.65 -> 0.23).  T, x_H2, x_HD at matched n_H are unchanged within the 10-20 % scatter (x_HD 1e6: 2.7e-7 -> 3.3e-7).  Not converged yet: J32 -> J48 -> J64 earlier gave 0.07 and ~0.03 more; J64 is the largest that fits, so the best estimate for the collapse redshift at n_H = 1e6 is z = 21.75 +- 0.03 (frame: following) and the clump mass 80-100 Msun (J64) with a possible further decrease at higher resolution.  Cap 19 vs 18 (J32, JRAD 20): z 21.6824 vs 21.6825 (1e4), 21.6705 vs 21.6703 (1e5), clump M 123 = 123 Msun at 1e5 (to 3e5 only; the earlier statement stands that the cap does not bind below n_H ~ 1.4e6).
