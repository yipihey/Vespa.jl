# P14: the table-l=1 / frame mismatch (A), the P13c halo to z = 10 (B), and the level-26 mass-resolution run (C)

Criteria and their three amendments (all written before the step they govern): `P14_criteria_frozen.md`. Scripts: `lib/ZoomLPT/scripts/p14/` (`ident14.jl nodes14.jl near14.jl ode14.jl frame_consist14.jl` analysis of the stored tables; `prepare14.jl` table regeneration; `run14.jl` run; `val_chain.sh val_chain2.sh compare14.py test_dynframe_gpu.jl` part-A validation; `runB.sh merge14.sh analyze14.py halo14.py virial14.py extra14.py` part B; `layout26.jl c26_probe.jl` part C). Library: `BlockAMR.set_dynamic_frame!`, `dynamic_frame_state` (`lib/BlockAMR/src/zoom_hybrid.jl`), unit tests `lib/BlockAMR/test/test_dynframe.jl`. Bulk data: `/zpool/nvme/data/tabel_scratch/deepzoom/p14/`.

## A. <g'>/|g_f| = 1.0e-2 at a_start

### A.1 Decomposition on the P13c ICs (no long runs; mesh part from `p13c/run13c.jl` with `P13C_DECOMP=1 P13C_DECOMP_ONLY=1`, 3 GPU-minutes)
Mean acceleration of the particle set at a_start (z = 200), absolute (table units), |g_f| = 4.358e-2, frame force (0.008895, -0.04259, 0.002477):

| component (zone-N mean) | value (x, y, z) | / |g_f| |
|---|---|---|
| self force (particles + lattice hole, mesh) | (8.3, 8.4, 5.7)e-6 | 3.0e-4 |
| zone-S shell net, mesh | (-1.2, -0.6, -1.2)e-5 | 4.1e-4 |
| zone-S shell net, analytic direct sum of the stored shell (`ident14.jl`) | (-1.4, 1.6, 2.9)e-7 | 8e-6 |
| table l >= 1 (l = 1 only; l >= 2 average to zero over the sphere) | (-9.023, 42.98, -2.324)e-3 | 1.009 |
| taper / hole | 0 (spherical about the frame; the lattice hole is inside "self") | - |
| frame force (fictitious, from the table's x_c(D) law) | (8.895, -42.59, 2.477)e-3 | 1 |
| **total** | (-1.2, 4.1, 1.5)e-4 | **1.04e-2** |

The residual is the table's l = 1 against the frame force (9.6e-3 |g_f|); self and shell mesh noise are 3e-4 and 4e-4, the analytic shell net is 1e-5 of the frame force.

### A.2 Candidate causes
* **(iii) growth-law consistency**: the law components satisfy (a^2E/(1.5 Omega_src)) d/da(a^3E dW_o/da) = W_o to 1e-6 at the first node and <= 1e-8 everywhere else (`ode14.jl`; the 2LPT order has the standard (10/3) D_eff^2 acceleration coefficient). Not the cause.
* **(ii) LPT order**: the stored-table identity residual, "table l = 1 + analytic S net against the law's frame acceleration", is flat in D at 1.2-1.6e-3 of |g_f| for D = 0.03-0.074 (z = 38 -> 15) while the 2LPT share of the displacement grows by 2.4: no 2LPT signature (`nodes14.jl`, `near14.jl`).
* **(iv) mesh discretisation of the shell**: the mesh shell and self residual are 4e-4 and 3e-4 of |g_f|; with the P9c result (second order in h, 2.7e-3 at the end of the P9 run) this is not the 1e-2.
* **(i) filtered against unfiltered frame**: the zone-N mean displacement of the particles' own (unfiltered, inside) field differs from the table (filtered) frame by 0.265 R_T at a_start and 3.2 R_T at z = 15 (`prepare14.jl` log: inside (-0.044, 0.036, 0.083) against filtered (-0.0089, 0.0426, -0.0025) h^-1Mpc at a_start; the high-k bulk flow). The ICs remove this shift (<x'> = <p'> = 0 against the table frame), so the identity is a statement about the filtered field only; the 0.59 failure of P11 is what the unfiltered frame would give. Not the cause of the 1e-2.
* **The cause (an input inconsistency, found in the table, not in the physics)**: the P13c table's Chebyshev domain started at 0.97 D(a_start) (`Drange = (0.97 D0, D_run)`), where the growth law is clamped (W(D < D0) = W(D0)). The nodes below D0 therefore hold the same field as at D0 while the interpolant treats them as a smaller D: alm(D) has a kink at D0 and the 24-node interpolant oscillates around it. Between nodes the l = 1 field is wrong by +-4e-4 (at D0: (-1.3, 4.0, 1.5)e-4 = 1.0e-2 |g_f|, exactly the mesh total) while the node values themselves are within 1-2e-4. The same kink put the stored frame position x_c(D) off the closed form sum_o W_o(D) m_o by 3.7e-4 h^-1Mpc at a_start, 1.3e-4 at z = 121 and 7.6e-6 at z = 16 (`frame_consist14.jl`), i.e. up to 1e-3 R_T.
* **What remains after the fix** (nodes of the new table, `nodes14.jl`): a systematic 1.2-1.6e-3 relative error of the table's l = 1 against the LPT frame force over D = 0.02-0.107 and an absolute offset of ~1.6e-4 in the z component at all D (Float32 far-field accumulation over 1.7e8 elements, lattice-subtraction roundoff). At a_start this is 4.3e-3 |g_f| because |g_f| is smallest there.

### A.3 Fixes and validation
1. **Fix at source** (`prepare14.jl`): the table is regenerated on the cached MUSIC runs and DeepDisp sources with `Drange = (D(a_start), D_run)`, N_t = 32, the law extended to z = 8.2 (for part B), the P13c layout and particles unchanged (173 s GPU). x_c(D) now equals the closed form to 4e-10-8e-9 h^-1Mpc; <g'>/|g_f| at a_start is **4.27e-3** (predicted in the frozen file: 3.5-5.5e-3), i.e. 2.4x better but **above the 4e-3 gate** (mesh decomposition: ext 1.002 |g_f|, self 3.0e-4, shell 4.1e-4, total 4.5e-3).
2. **Dynamic frame** (`BlockAMR.set_dynamic_frame!(hz; source = :gathered | :l1)`, opt-in, `:frame` mode only): the frame is one more KDK particle, starting at the table frame x_c(a0), p_f(a0) (the particles' mean position and momentum by construction of the ICs, or at the mean of a restart checkpoint) and kicked with the external force on the particle set, `:gathered` = the mass-weighted mean over all (= zone-N) particles of the gathered acceleration before any fictitious force (so <g'> = <p'> = 0 to roundoff and the frame is the dynamical CoM), or `:l1` = the table's own uniform l = 1 field -(a_11, a_1-1, a_10)(D) (the zone-S net is 1e-5 of it, the l >= 2 mean vanishes for a set centred on the frame). The window, particle coordinates and outputs follow the dynamic frame; the multipole expansion centre (Phi_ext, hole, shell) stays at the table frame x_c(D), so the particles sit at x' + (x_dyn - x_c) from it. Frame state and drift are in `dynamic_frame_state`; checkpoints store (x_dyn, p_dyn) for restarts.
   * **How it differs from `set_zero_mean_accel!`** (post hoc, P11): both subtract the same mean acceleration, so internally the particles feel the same forces to O(offset x tidal gradient). The post-hoc option keeps the window and momentum reference on the table frame, so the particle set's centre of mass is pinned to x_c(D) forever, whatever force the modelled outside exerts; the dynamic frame lets the CoM follow the modelled external force and records the difference x_dyn - x_c(D) as a result (here a measure of the table's l = 1 error: 5e-4 R_T at z = 50). It is the same thing as the post-hoc option only if that difference is negligible; it is not the same thing otherwise, and then the dynamic frame is the self-consistent one, because the particles are evaluated at their true offset from the expansion centre. Neither fixes the table; both remove its effect on <g'>.
   * **Measured** (a_start): `:gathered` <g'>/|g_f| = 9.7e-9 (frozen expectation <= 1e-6), `:l1` 1.7e-4 (<= 1.5e-3); GPU test on a subsample: after 12 steps <p'>/|p_f| = 4.3e-9 and <x'>/R_T = 8e-11 (the frame is the CoM), and a restart-style initial offset leaves the true positions unchanged to the Float32 domain-fraction resolution (`test_dynframe_gpu.jl`, 9/9).
3. **First 100 steps, old and new frames** (frozen expectations in `P14_criteria_frozen.md`; fixed dlna = 0.02, 70 steps to z = 49.9 because the four 100-step runs of the first chain stopped at different a: the P13c step rule depends on the core density; the first chain also shows that `P13C_DECOMP=1` followed by a normal run corrupts that run, `val_b`, which is not used): (a) P13c table + table frame, (b) new table + table frame, (c) new table + dynamic `:gathered`, (d) `:l1`:

| run | |CoM - x_c(table)| / R_T | |x_dyn - x_c(table)| / R_T | |CoM - x_dyn| / R_T |
|---|---|---|---|
| a | 5.97e-4 | 0 | 5.97e-4 |
| b | 5.98e-4 | 0 | 5.98e-4 |
| c (gathered) | 5.60e-4 | 5.01e-4 | 1.11e-4 |
| d (l1) | 5.59e-4 | 5.20e-4 | 1.00e-4 |

   The constant 1.1e-4 R_T in the last column is the Lagrangian-centroid offset of the tier lattice (the mean of q_rel over the zone-N set is not exactly zero, the frame is sum_o W_o m_o): it does not drift. Tier-0 positions with each run's centre of mass removed differ by an rms of only 5.6e-4 (a-b), 8.1e-4 (a-c), 8.0e-4 (a-d), 6e-4 (b-c, b-d), 2e-4 (c-d) of the fine spacing d_0 = 0.488 kpc/h (p99 <= 2.8e-3, max <= 0.045 d_0; expectation rms <= 0.05 d_0: pass). The frame choice and the corrected table change the dynamics by far less than the force resolution: this is why part B continues from the P13c z = 15 checkpoints instead of rerunning from z = 200 (AMENDMENT 1).
4. **Suites after A** (once, at the end of A): BlockAMR 1519/1519 (5 new tests, `test_dynframe.jl`: frame KDK against the exact EdS integral, source options), ZoomLPT 556 pass + 2 broken / 558 (the 2 broken are pre-existing `@test_broken`).

Conclusion A: the 1e-2 was a table-construction artefact (interpolation kink at the start of the D domain), now fixed (4.3e-3, residual the table's own Float32/lattice floor); the gate 4e-3 is still narrowly missed with the table frame, so part B uses the dynamic frame, for which the identity holds to roundoff.

## C. Level-26 run (1.85 Msun particles): layout, memory, cost, decision (analysis done before any run)
(`layout26.jl`, `c26_probe.jl`, `P14_criteria_frozen.md` Part C.)

| layout (level 26, R_T = 27.6 R_L as in P13c) | tiers | particles | h_top / NB | start memory | start step | S6 |
|---|---|---|---|---|---|---|
| same R_f = 45.4 kpc/h (3.60 R_L), J = 5 (levels 26..22) | 5 | 5.26e7 | 3.9 kpc/h / 368 | not run (topgrid 368^3 Hockney: ~8 GiB more) | - | - |
| same R_f, **J = 6 (levels 26..21)** | 6 | 4.09e7 (6x P13c) | 7.8 kpc/h / 192 (= P13c) | **12.2 GiB** | **1.86 s** (P13c 0.6) | 0.0027 (pass) |
| R_f = 2.6 R_L = 32.8 kpc/h (the smallest the R_f >= 2.6 R_L rule allows), J = 6 | 6 | 1.81e7 | 7.8 kpc/h / 192 | **6.5 GiB** | **0.94 s** | 0.0010 (pass) |
| (reference: P13c level 25, J = 5) | 5 | 6.9e6 | 7.8 kpc/h / 192 | 4.9 GiB | 0.60 s | 3e-4 |

All hard rules pass for the J = 6 rows (`many_level_layout`; Phi_ext footprint ratio 0.457). The R_200 members' Lagrangian region reaches 25.2 kpc/h in P13c, so R_f = 32.8 kpc/h still contains it with a margin of 1.3.
* **Memory**: at the start 12.2 GiB (baseline J = 6, 74.4k static blocks) and 6.5 GiB (R_f = 2.6 R_L); P13c grew from 4.9 to 14.8-25.6 GiB while 21k -> 53k blocks went live (0.3 MB/block, pool included). With the dynamic level at the same physical finest cell and the refinement threshold held at the same physical density (64 level-26 particle masses per cell instead of 8), the baseline ends at ~85k blocks, i.e. **~25-35 GiB: it fits the 44 GiB cap**; the R_f = 2.6 R_L layout ends at ~15-20 GiB.
* **Cost**: the preparation scales with the finest MUSIC patch (P13c: 288^3 cells -> 0.41 GPU-h of DeepDisp and table): baseline ~550^3 (1.7e8 cells), ~3 GPU-h; R_f = 2.6 R_L ~400^3 (6.6e7 cells), ~1.2 GPU-h; plus two MUSIC runs of 1-2 h CPU each. The run: step costs ~1.9 s at start to ~12-15 s late (baseline) and ~0.9 to ~9-10 s (R_f = 2.6 R_L); with the P13c step count (436 to z = 15 and ~900 more to z = 10): baseline ~1.2 h to z = 15 and ~3.3 h more to z = 10 (total with preparation ~7-8 GPU-h); R_f = 2.6 R_L ~0.8 h to z = 15 and ~2.2 h more (total ~4.2 GPU-h to z = 10, ~2.1 GPU-h to z = 15).
* **Decision**: the budget (4 GPU-h for A + B + C) does not allow any level-26 run after A (1.0 GPU-h) and B (~2.5 GPU-h): even the smallest layout to z = 15 needs ~2 GPU-h. **Not run.** Memory is not the obstacle.
* **Proposal** (closest feasible option, 2.1 GPU-h, to be approved): level 26 with R_f = 2.6 R_L = 32.8 kpc/h, J = 6, R_T and every other choice as P13c, **z_end = 15** (the P13c comparison redshift, so the profile can be compared with the existing two force resolutions at matched force resolution: NDYN = 2 and 1 with a 64-particle refinement threshold), 1.8e7 particles, ~7 GiB at start and ~20 GiB at the end; criteria to be frozen as P13c's. It separates mass from force resolution: at the finest cell 0.122 kpc/h the level-26 run has 8x the particles inside every radius; the Power et al. convergence radius moves from 0.078 to about 0.039 kpc/h (r_P ~ N^-1/3), still below the force resolution, so the comparison of the profile at matched force resolution is the direct test of mass resolution for r >= 0.4 kpc/h, and the central slope cannot be quoted before a run with a finest cell below ~0.04 kpc/h (+2 levels, ~5x the AMR memory of P13c).

## B. The P13c halo from z = 15 to z = 10 (continuation from the P13c z = 15 checkpoints; AMENDMENTS 1 and 3)
Setup: new table (valid to z = 9.98; N_t = 32), dynamic frame `:gathered`, P13c layout/particles/step rule; B1 = NDYN 2 (finest cell 0.122 kpc/h), 792 steps, 7546 s (**2.10 GPU-h**, 9.5 s/step, 30.3 GiB peak; cost projection 1.7-2.1 h: right), B2 = NDYN 1 (0.244 kpc/h), 555 steps, 741 s. The table is valid to z = 8.2, so z = 10 has a margin of 1.8 redshift units; LPT validity of the outside at the tier edge is worse than designed: y(R_T) = D_eff delta-bar(<R_T) = 0.40 at z = 15 becomes ~0.58 at z = 10 (r_tau(0.4, z = 10) ~ 60-70 R_L against R_T = 27.6 R_L), so the outer tide at z = 10 is approximate (not gated).

| criterion | result |
|---|---|
| C1 identities (restart, dynamic frame) | <p'>/|p_f| = 0, <g'>/|g_f| = 4.1e-8 (pass; table-frame a_start value 4.27e-3, part A) |
| C2 mass | partition exact; grid drift 4.6e-6 at z = 10 (<= 1e-4) pass |
| C3 containment | u in [0.287, 0.707]; Phi_ext ratio 0.49 -> 0.575 (< 1); no NaN: pass |
| C4 contamination | **zero tier >= 1 particles within R_200 for z >= 12; at z = 11 none within R_200 but 29 within 2 R_200 (nearest 1.26 R_200); at z = 10 152 within R_200 (nearest 0.05 R_200): FAIL at z = 10.** Nearest coarse particle: 6.8, 5.4, 4.0, 2.7, 1.26, 0.05 R_200 at z = 15..10. The halo accretes material from beyond the fine tier (M_200 x2.7 from z = 15 to 10). Results at z = 10 are therefore contaminated; the clean end of the run is z = 12 |
| C5 dynamic frame | |x_dyn - x_c(table)| = 2.6e-3 (z = 14), 3.1e-3 (12), 3.6e-3 R_T (10) (< 0.02 pass); CoM - x_dyn constant (3.05e-8 -> 3.06e-8 R_T, drift 1e-10 << 1e-5) pass |
| C8 outputs | z = 14..10 full snapshots (+ P13c's 30..15) |

Halo (B1, NDYN 2; M_200m, comoving R_200, shrinking-sphere centre; `analysisB1/`): z = 15: 1.46e6 Msun (2.40 kpc/h); 14: 1.76e6; 13: 2.19e6; 12: 2.56e6 (2.89 kpc/h, N = 1.7e5); 11: 2.87e6; 10: 3.88e6 (3.32 kpc/h, N = 2.6e5, contaminated). NDYN 1 gives M_200 within 6 % at all z (ratio 0.95-1.02). Relaxation: centre offset 0.013 / 0.035 / 0.069 R_200 at z = 12 / 11 / 10 (<0.1); virial ratio 2K/|W| inside R_200 (no surface term) 1.26-1.31 for z = 15..11 (1.46 at z = 10), sigma_1D 3.7 km/s; shape b/a, c/a = 0.54, 0.37 within 0.5 R_200 at z = 12 (triaxiality 0.82: prolate), 0.61, 0.36 at z = 10; neighbours of 1e5 Msun within ~7 kpc/h; mass still growing by 50 % per redshift unit. **Not relaxed** (accreting, strongly prolate, 2K/|W| > 1.25).
Profile: Power et al. radius 0.092-0.108 kpc/h (0.033 R_200) < finest cell 0.122; local slope 1.0 (r_P-0.1 R_200), 1.7 (0.3 R_200), ~2.0 beyond 0.1 R_200 and 2.7 at 0.5-1 R_200 (z = 12). **Force-resolution test (NDYN 2 vs 1)**: profiles agree to 12 % only for r >= 1.54 kpc/h = 0.53 R_200 at z = 12 (2.29 kpc/h = 0.69 R_200 at z = 10); inside, NDYN 1 is lower by 0.4-0.9 (0.76 at 0.43 kpc/h, 0.43 at 0.1 kpc/h). So at z = 12 the profile is converged against the finest cell only for r >= 0.53 R_200 (P13c at z = 15: 0.17 R_200: the converged range shrank as the halo grew to a quadrupolar, merger-driven state; part of this is the NDYN 1 run's different regridding history). **No inner slope, cusp or concentration is claimed.** NFW/Einasto fits were made only to document failure (chi2/dof 28-53 at z = 12, 28-40 at z = 10: bad), the halo being unrelaxed.
Conclusion B: at z = 10-12 the object is a 2.5-3.9e6 Msun halo that has not relaxed since its collapse at z ~ 17.2; running to z = 10 did not reach a relaxed halo, and z = 10 itself is contaminated by tier-1 material. Per-redshift tables: `analysisB1/p14_analysis.json`, `p14_halo_z{12,11,10}.json`, `p14_virial.json`, figures `P14_*_z*.png`.

## Step rule and cost note
The P13c rule (`rho10`) was kept (AMENDMENT 3); rho10 rose from 3.1e3 to 1.3e4, dlna 7.5e-4 -> 3.4e-4, 1228 total steps. The fallback `rhoh` rule exists in `run14.jl` but was not used.

## GPU time
A: 0.9 h (decomposition 0.05, table 0.05, validation chains 0.5, suites 0.2, cost test 0.07); C probes 0.2 h; B1 2.10 h; B2 0.2 h (incl. 1-min setups). **Total ~3.4 GPU-h** of 4. C was not run.

## Problems
1. Table-frame fix leaves 4.3e-3 (> 4e-3 gate); dynamic frame needed. 2. `P13C_DECOMP=1` corrupts a following run (use with `DECOMP_ONLY`). 3. Contamination at z <= 11 and unrelaxed halo; R_T/tier layout was designed for z = 15. 4. B continued from P13c checkpoints, so z >= 15 history has the old frame/table. 5. Level-26 run not made (budget); 6. B2 differs from B1 in more than force resolution (own regridding history). 7. Float32 CoM bookkeeping fine; 1.1e-4 R_T lattice-centroid offset. 8. I started two prepare14 processes by accident (the older one killed by PID; no effect on outputs).
