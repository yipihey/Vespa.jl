# T2a-lite: zoom runs on the GPU (WP-I)

Code: `lib/ZoomLPT/ext/ZoomLPTCUDAExt.jl` (CUDA.jl, Float32), `lib/ZoomLPT/scripts/gpu/` (env, `parity.jl`, `diag_start.jl`, `gpu_repro.jl`),
`lib/ZoomLPT/scripts/t2a_gpu/` (`run_zoom_gpu.jl`, `analyze.jl`, `summarize.jl`). Data and logs: `/zpool/nvme/data/tabel_scratch/zoomlpt/wpI/`.
Declared setup and criteria: ADR-0007 "T2a reduced and moved to the GPU" and "T2a setup and pass criteria (FROZEN)"; nothing was changed.
Targets halo01-03 and rand01, B = 10. Per target: LPT zoom (frozen table), oracle zoom (WG oracle data, existing adapter logic), LPT zoom with the auto shell-width table
(WH/tables_auto). Metrics = `scripts/t2a/metrics.jl` (C1-C6), thresholds frozen; 12 runs, none diverged.

## 0. Verdict

In the tables below the first three value columns are LPT frozen / oracle / chaos floor, then the auto LPT; the last three columns are PASS/FAIL (LPT frozen, oracle, LPT auto).
C3 is not evaluable (R_200 below 2 cells); the diagnostic is the rms over [h, 8h] and has no threshold.

**T2a (frozen setup) is NOT passed**: the median-over-3-halos LPT zoom fails C2 at z = 1 (3.05 % vs 1 %) and C6 at z = 0 (0.023 vs 0.02); rand01 fails C1(z=1), C4(z=0.5), C5(z=0), C6 and C2(z=0).
**The auto variant does not change this**: its C1-C5 numbers are almost identical to the frozen LPT run (the verdicts are the same).
**The oracle** passes everything for the halos except C6 at z = 0 (0.0206 vs 0.02, attributed to the machinery by the ADR rule; see section 3: against the parent's zone-N particles only, the same oracle
has C6 = 0.004, so this is the reference composition, not the zoom dynamics; post hoc reading). The oracle on rand01 passes all but C6 at z = 0.
So the LPT-outside excess over the oracle is about 4-8x in C1/C4/C5 (still below the thresholds for the halos) and fails only C2(z=1) and C6(z=0) for the halos.

## Verdict table: B = 10, median over halo01-03

| criterion | z | thr | LPT frozen | oracle frozen | floor | LPT auto | LPT frozen | oracle | LPT auto |
|---|---|---|---|---|---|---|---|---|---|
| C1_h | 1.0 | 0.1 | 0.0323 | 0.00695 | 5.71e-07 | 0.0331 | PASS | PASS | PASS |
| C1_h | 0.5 | 0.1 | 0.0404 | 0.00992 | 6.25e-07 | 0.0398 | PASS | PASS | PASS |
| C1_h | 0.0 | 0.25 | 0.051 | 0.0142 | 5.8e-07 | 0.0523 | PASS | PASS | PASS |
| C2 | 1.0 | 0.01 | 0.0305 | 0 | 0 | 0.0305 | FAIL | PASS | FAIL |
| C2 | 0.5 | 0.01 | 0.00899 | 0.000692 | 0 | 0.0083 | PASS | PASS | PASS |
| C2 | 0.0 | 0.03 | 0.00721 | 0.000677 | 0 | 0.0122 | PASS | PASS | PASS |
| C3 (not evaluable; diag [h,8h] shown) | 1.0 | - | 0.0229 | 0.0113 | 0 | 0.0241 | diag | diag | diag |
| C3 (not evaluable; diag [h,8h] shown) | 0.5 | - | 0.0259 | 0.00744 | 0 | 0.0273 | diag | diag | diag |
| C3 (not evaluable; diag [h,8h] shown) | 0.0 | - | 0.0648 | 0.0063 | 0 | 0.0657 | diag | diag | diag |
| C4_h | 1.0 | 0.1 | 0.0373 | 0.00804 | 0 | 0.0364 | PASS | PASS | PASS |
| C4_h | 0.5 | 0.1 | 0.0482 | 0.0105 | 0 | 0.0481 | PASS | PASS | PASS |
| C4_h | 0.0 | 0.5 | 0.0616 | 0.0138 | 1.49e-06 | 0.0622 | PASS | PASS | PASS |
| C5_h | 1.0 | 0.1 | 0.0205 | 0.00786 | 6.97e-08 | 0.0183 | PASS | PASS | PASS |
| C5_h | 0.5 | 0.1 | 0.0307 | 0.0102 | 6.7e-08 | 0.0281 | PASS | PASS | PASS |
| C5_h | 0.0 | 0.1 | 0.0497 | 0.0134 | 9.81e-08 | 0.0465 | PASS | PASS | PASS |
| C6_vs_allparent | 1.0 | 0.02 | 0.0175 | 0.00412 | 0.00103 | 0.0175 | PASS | PASS | PASS |
| C6_vs_allparent | 0.5 | 0.02 | 0.0154 | 0.00486 | 0.00106 | 0.0154 | PASS | PASS | PASS |
| C6_vs_allparent | 0.0 | 0.02 | 0.0232 | 0.0206 | 0.00106 | 0.0232 | FAIL | FAIL | FAIL |

Overall (C1,C2,C4,C5,C6): LPT frozen FAIL, oracle FAIL, LPT auto FAIL

## Verdict table: B = 10, rand01 (separate)

| criterion | z | thr | LPT frozen | oracle frozen | floor | LPT auto | LPT frozen | oracle | LPT auto |
|---|---|---|---|---|---|---|---|---|---|
| C1_h | 1.0 | 0.1 | 0.205 | 0.00132 | 5.52e-07 | 0.205 | FAIL | PASS | FAIL |
| C1_h | 0.5 | 0.1 | 0.0875 | 0.00193 | 7.55e-07 | 0.0914 | PASS | PASS | PASS |
| C1_h | 0.0 | 0.25 | 0.143 | 0.00307 | 1.87e-06 | 0.144 | PASS | PASS | PASS |
| C2 | 1.0 | 0.01 | 0 | 0 | 0 | 0 | PASS | PASS | PASS |
| C2 | 0.5 | 0.01 | 0 | 0 | 0 | 0 | PASS | PASS | PASS |
| C2 | 0.0 | 0.03 | 9.67 | 0 | 0 | 9.67 | FAIL | PASS | FAIL |
| C3 (not evaluable; diag [h,8h] shown) | 1.0 | - | 0.119 | 0.00507 | 0 | 0.118 | diag | diag | diag |
| C3 (not evaluable; diag [h,8h] shown) | 0.5 | - | 0.143 | 0.0249 | 0 | 0.143 | diag | diag | diag |
| C3 (not evaluable; diag [h,8h] shown) | 0.0 | - | 0.102 | 0.0317 | 0 | 0.103 | diag | diag | diag |
| C4_h | 1.0 | 0.1 | 0.081 | 0.00115 | 1.22e-06 | 0.0813 | PASS | PASS | PASS |
| C4_h | 0.5 | 0.1 | 0.105 | 0.00154 | 9.77e-07 | 0.105 | FAIL | PASS | FAIL |
| C4_h | 0.0 | 0.5 | 0.14 | 0.00246 | 2.08e-06 | 0.141 | PASS | PASS | PASS |
| C5_h | 1.0 | 0.1 | 0.0606 | 0.000742 | 2.08e-07 | 0.0609 | PASS | PASS | PASS |
| C5_h | 0.5 | 0.1 | 0.0819 | 0.00115 | 2.74e-07 | 0.0821 | PASS | PASS | PASS |
| C5_h | 0.0 | 0.1 | 0.114 | 0.00211 | 3.29e-07 | 0.115 | FAIL | PASS | FAIL |
| C6_vs_allparent | 1.0 | 0.02 | 0.051 | 0.0153 | 0.0051 | 0.051 | FAIL | PASS | FAIL |
| C6_vs_allparent | 0.5 | 0.02 | 0.0718 | 0.0154 | 0.00513 | 0.0718 | FAIL | PASS | FAIL |
| C6_vs_allparent | 0.0 | 0.02 | 0.0508 | 0.0508 | 0.00508 | 0.0558 | FAIL | FAIL | FAIL |

Overall (C1,C2,C4,C5,C6): LPT frozen FAIL, oracle FAIL, LPT auto FAIL


## Per target values (frozen LPT / oracle / auto LPT)

| target | criterion | z | LPT frozen | oracle | LPT auto | floor |
|---|---|---|---|---|---|---|
| halo01 | C1_h | 1.0 | 0.022 | 0.00788 | 0.0201 | 1.25e-06 |
| halo01 | C1_h | 0.5 | 0.0502 | 0.0104 | 0.0477 | 1.54e-06 |
| halo01 | C1_h | 0.0 | 0.051 | 0.0142 | 0.0426 | 5.8e-07 |
| halo01 | C2 | 1.0 | 0.038 | 0 | 0.038 | 0 |
| halo01 | C2 | 0.5 | 0.00899 | 0.000692 | 0.0083 | 0 |
| halo01 | C2 | 0.0 | 0.00474 | 0.000677 | 0.00451 | 0 |
| halo01 | C3diag | 1.0 | 0.0183 | 0.00825 | 0.0172 | 0 |
| halo01 | C3diag | 0.5 | 0.0259 | 0.00451 | 0.0273 | 0 |
| halo01 | C3diag | 0.0 | 0.0648 | 0.0063 | 0.0657 | 0 |
| halo01 | C4_h | 1.0 | 0.0373 | 0.0081 | 0.0364 | 0 |
| halo01 | C4_h | 0.5 | 0.0491 | 0.0105 | 0.0481 | 0 |
| halo01 | C4_h | 0.0 | 0.0538 | 0.0138 | 0.053 | 1.49e-06 |
| halo01 | C5_h | 1.0 | 0.0205 | 0.00793 | 0.0183 | 1.25e-07 |
| halo01 | C5_h | 0.5 | 0.0307 | 0.0102 | 0.0281 | 1.38e-07 |
| halo01 | C5_h | 0.0 | 0.0497 | 0.0134 | 0.0465 | 1.57e-07 |
| halo01 | C6_vs_allparent | 1.0 | 0.0175 | 0.00412 | 0.0175 | 0.00103 |
| halo01 | C6_vs_allparent | 0.5 | 0.0165 | 0.00515 | 0.017 | 0.000515 |
| halo01 | C6_vs_allparent | 0.0 | 0.0232 | 0.0103 | 0.0232 | 0.00103 |
| halo02 | C1_h | 1.0 | 0.0375 | 0.00254 | 0.0384 | 5.71e-07 |
| halo02 | C1_h | 0.5 | 0.0383 | 0.00431 | 0.0398 | 6.25e-07 |
| halo02 | C1_h | 0.0 | 0.0728 | 0.00605 | 0.0726 | 7.09e-07 |
| halo02 | C2 | 1.0 | 0.0305 | 0 | 0.0305 | 0 |
| halo02 | C2 | 0.5 | 0.235 | 0 | 0.235 | 0 |
| halo02 | C2 | 0.0 | 0.00721 | 0.000627 | 0.0122 | 0 |
| halo02 | C3diag | 1.0 | 0.0248 | 0.015 | 0.029 | 0 |
| halo02 | C3diag | 0.5 | 0.0557 | 0.00761 | 0.0565 | 0 |
| halo02 | C3diag | 0.0 | 0.0735 | 0.00582 | 0.0718 | 0 |
| halo02 | C4_h | 1.0 | 0.0381 | 0.00328 | 0.0386 | 0 |
| halo02 | C4_h | 0.5 | 0.0482 | 0.00446 | 0.0489 | 0 |
| halo02 | C4_h | 0.0 | 0.0743 | 0.00616 | 0.0748 | 2.2e-06 |
| halo02 | C5_h | 1.0 | 0.00702 | 0.00311 | 0.00757 | 2.61e-08 |
| halo02 | C5_h | 0.5 | 0.0106 | 0.00426 | 0.0112 | 6.7e-08 |
| halo02 | C5_h | 0.0 | 0.0123 | 0.00593 | 0.0137 | 7.72e-08 |
| halo02 | C6_vs_allparent | 1.0 | 0.0175 | 0.00319 | 0.0175 | 0.00106 |
| halo02 | C6_vs_allparent | 0.5 | 0.0154 | 0.00424 | 0.0154 | 0.00106 |
| halo02 | C6_vs_allparent | 0.0 | 0.0259 | 0.0206 | 0.0259 | 0.00106 |
| halo03 | C1_h | 1.0 | 0.0323 | 0.00695 | 0.0331 | 5.17e-07 |
| halo03 | C1_h | 0.5 | 0.0404 | 0.00992 | 0.0395 | 5.25e-07 |
| halo03 | C1_h | 0.0 | 0.0502 | 0.0142 | 0.0523 | 3.3e-07 |
| halo03 | C2 | 1.0 | 0.00193 | 0 | 0.00193 | 0 |
| halo03 | C2 | 0.5 | 0.00604 | 0.000755 | 0.00604 | 0 |
| halo03 | C2 | 0.0 | 0.0247 | 0.000686 | 0.0257 | 0 |
| halo03 | C3diag | 1.0 | 0.0229 | 0.0113 | 0.0241 | 0 |
| halo03 | C3diag | 0.5 | 0.0216 | 0.00744 | 0.0246 | 0 |
| halo03 | C3diag | 0.0 | 0.0513 | 0.00769 | 0.0517 | 0 |
| halo03 | C4_h | 1.0 | 0.033 | 0.00804 | 0.0325 | 0 |
| halo03 | C4_h | 0.5 | 0.0432 | 0.0107 | 0.0432 | 0 |
| halo03 | C4_h | 0.0 | 0.0616 | 0.0146 | 0.0622 | 1.33e-06 |
| halo03 | C5_h | 1.0 | 0.0231 | 0.00786 | 0.0236 | 6.97e-08 |
| halo03 | C5_h | 0.5 | 0.0352 | 0.0104 | 0.0357 | 5.55e-08 |
| halo03 | C5_h | 0.0 | 0.0587 | 0.0141 | 0.0589 | 9.81e-08 |
| halo03 | C6_vs_allparent | 1.0 | 0.00918 | 0.00612 | 0.00979 | 0.000612 |
| halo03 | C6_vs_allparent | 0.5 | 0.0128 | 0.00486 | 0.0122 | 0.00122 |
| halo03 | C6_vs_allparent | 0.0 | 0.0224 | 0.0321 | 0.0224 | 0.00121 |
| rand01 | C1_h | 1.0 | 0.205 | 0.00132 | 0.205 | 5.52e-07 |
| rand01 | C1_h | 0.5 | 0.0875 | 0.00193 | 0.0914 | 7.55e-07 |
| rand01 | C1_h | 0.0 | 0.143 | 0.00307 | 0.144 | 1.87e-06 |
| rand01 | C2 | 1.0 | 0 | 0 | 0 | 0 |
| rand01 | C2 | 0.5 | 0 | 0 | 0 | 0 |
| rand01 | C2 | 0.0 | 9.67 | 0 | 9.67 | 0 |
| rand01 | C3diag | 1.0 | 0.119 | 0.00507 | 0.118 | 0 |
| rand01 | C3diag | 0.5 | 0.143 | 0.0249 | 0.143 | 0 |
| rand01 | C3diag | 0.0 | 0.102 | 0.0317 | 0.103 | 0 |
| rand01 | C4_h | 1.0 | 0.081 | 0.00115 | 0.0813 | 1.22e-06 |
| rand01 | C4_h | 0.5 | 0.105 | 0.00154 | 0.105 | 9.77e-07 |
| rand01 | C4_h | 0.0 | 0.14 | 0.00246 | 0.141 | 2.08e-06 |
| rand01 | C5_h | 1.0 | 0.0606 | 0.000742 | 0.0609 | 2.08e-07 |
| rand01 | C5_h | 0.5 | 0.0819 | 0.00115 | 0.0821 | 2.74e-07 |
| rand01 | C5_h | 0.0 | 0.114 | 0.00211 | 0.115 | 3.29e-07 |
| rand01 | C6_vs_allparent | 1.0 | 0.051 | 0.0153 | 0.051 | 0.0051 |
| rand01 | C6_vs_allparent | 0.5 | 0.0718 | 0.0154 | 0.0718 | 0.00513 |
| rand01 | C6_vs_allparent | 0.0 | 0.0508 | 0.0508 | 0.0558 | 0.00508 |


## 1. GPU port and parity (gate)

**Port.** `ZoomLPTCUDAExt` (package extension; CUDA in `[weakdeps]`/`[extensions]` of `lib/ZoomLPT/Project.toml`; the GPU environment is `lib/ZoomLPT/scripts/gpu/Project.toml`, the test env is unchanged).
A CPU-constructed `ZoomRun` supplies the configuration (table, matched-kernel Ĝ computed once on the CPU in Float64 and uploaded as Float32, frame/far Chebyshev tables on the host).
On the GPU, per force evaluation: zone-S LPT positions (analytic, Float32, polynomial in D), N-body + S CIC deposit (Float32 atomics), Hockney solve (CUFFT R2C/C2R), FD4 gradient + CIC interpolation,
analytic taper-profile acceleration (closed-form polynomial in the taper), the far field Σ a_lm ∇R_lm for l <= 24 (real recurrences in a kernel, ã_lm = a_lm ρ0^l, x̃ = x/ρ0 so Float32 never over/underflows),
KDK. The `ns_images` term is done fully on the GPU: PCS assignment of N∪S on the 3L (144^3) mesh, profile subtraction, two periodic CUFFT solves (3L and L meshes), 6-point Lagrange sampling on the projection sphere;
only the l <= 24 projection of the 5000 sphere values is done on the host (Float64). (The brief mentions a 256^3 periodic solve; the actual implementation of the term is the 144^3 + 48^3 construction of `_ns_images`, which is what was ported.)
Positions are stored in Float32 relative to a fixed Float64 host base (the initial mesh origin); x_c, the mesh origin, D, time factors are Float64 on the host. No Float64 on the device.
Run-to-run non-determinism of the Float32 atomics: max 1.5e-5 h_mesh in final positions over 4 repeated GPU runs (parity setup).

**Parity (T1b LPT setup, N_p = 32, L = 32, σ_δ = 0.04, 3LPT table, 160 steps, N_mesh = 44; CPU Float64 against GPU Float32, same step list, `ns_images` on):**

| quantity | LPT table | oracle adapter fed with CPU-recorded data |
|---|---|---|
| max \|Δx\| at end | **9.69e-5 h_mesh** | 9.65e-5 h_mesh |
| rms \|Δx\| at end | 2.72e-5 h_mesh | 2.71e-5 h_mesh |
| max \|Δx\| at start | 1.6e-6 h_mesh | 1.6e-6 h_mesh |
| max \|Δg\| / rms g at end (rms) | 1.1e-3 (4.1e-4) | 1.1e-3 (4.1e-4) |

**The gate (<= 1e-4 h_mesh) is passed, with 3 % margin.** This is marginal and should be read as such. `diag_start.jl` decomposes the start-state force difference (5.8e-3 max of the net rms g, which is 1.3e-3 while the mesh and
ball terms are 2.1 each, a cancellation of 1600): the table-plus-images a_lm agree to 3e-7, the far-field kernel adds 4e-3 of rms g max, the mesh part 5.6e-3. This is Float32 rounding of the large cancelling S-shell/ball potential
(Φ ~ R_S²/2), ≈ 3e-6 absolute; no bug found. In T2a (R_S ~ 50 against 13 here) the absolute rounding is larger, the g_N scale grows with it. The oracle-adapter start comparison in `parity1.log` (g difference 2.8) is a bug in the test
script (the CPU `pre!` closure was attached to the wrong object for the start-state copy) and is not a result; the end-state comparison is valid.
A Float64 Hockney solve alone would remove most of the rounding (the FFT is memory-bound; estimated ms/step) but is excluded by the instruction; not done.

**Timing/memory** (RTX A6000, GPU otherwise idle, per step including two force evaluations and the host record of positions): LPT runs 3-6 ms/step (mesh N = 52-104, Hockney padded 112^3-212^3, 13-15k zone-N particles, 66k+ S elements), i.e. 0.7-1.8 s per 200-step run;
the oracle runs 40-44 ms/step (host-side assembly and upload of the S positions of every step dominates; 8-9 s per run). CUDA device memory in use 0.43-0.65 GiB (incl. context). The CPU reference of the parity case took 420 s for 160 steps (8 threads; ns_images dominated); the CPU programme's 180 runs were thus the problem.
First run of the session paid 19 s to build the Float64 matched kernel on the CPU (cached afterwards by the mesh size; `kernel_Mfac = 4`).

## 2. Expansion validity (from the zone-N particles of each run)
R_valid(D) / max_N|x - x_c|(D) along each run; < 1 means the interior expansion of the outside is invalid at that step.

## Expansion validity: R_valid / max_N|x - x_c| (zone-N particles of the run itself)

R_valid(parent) = nearest zone-F element (weight > 1e-3) at its PARENT position (WP-G oracle data; auto set: WP-H oracle_auto); R_valid(ref) = the run's own reference (table R_valid(D) for LPT, the same oracle R_valid for oracle runs); ratio < 1 = interior expansion invalid at that step.

| set | model | target | R_N | R_S | mesh N | min ratio (parent Rv) | ratio at z=0 | #steps<1 (of 201) | min ratio (table/ref Rv) | #steps<1 (ref) | min ratio (shell elements) | C5 track max [h] | s/step | setup s | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| auto | lpt | halo01 | 30.2 | 65.2 | 102 | 1.34 | 1.34 | 0 | 1.39 | 0 | 1.39 | 0.0465 | 0.0055 | 2.04 | 0 |
| auto | lpt | halo02 | 29.9 | 71.6 | 104 | 1.3 | 1.3 | 0 | 1.4 | 0 | 1.4 | 0.0137 | 0.0056 | 0.39 | 0 |
| auto | lpt | halo03 | 28.6 | 63.9 | 100 | 1.43 | 1.43 | 0 | 1.43 | 0 | 1.43 | 0.0589 | 0.00535 | 1.61 | 0 |
| auto | lpt | rand01 | 14 | 39.1 | 68 | 1.33 | 1.33 | 0 | 1.42 | 0 | 1.42 | 0.115 | 0.00375 | 0.65 | 0 |
| frozen | lpt | halo01 | 30.2 | 49.6 | 80 | 0.751 | 0.751 | 30 | 0.845 | 21 | 0.845 | 0.0497 | 0.00885 | 19 | 0 |
| frozen | lpt | halo02 | 29.9 | 49.1 | 80 | 0.653 | 0.653 | 38 | 0.73 | 33 | 0.73 | 0.0123 | 0.00465 | 0.23 | 0 |
| frozen | lpt | halo03 | 28.6 | 46.8 | 80 | 0.865 | 0.865 | 19 | 0.922 | 12 | 0.922 | 0.0587 | 0.0044 | 0.16 | 0 |
| frozen | lpt | rand01 | 14 | 23 | 52 | 0.758 | 0.758 | 43 | 0.777 | 39 | 0.777 | 0.114 | 0.00335 | 0.32 | 0 |
| frozen | oracle | halo01 | 30.2 | 49.6 | 82 | 0.688 | 0.688 | 36 | 0.688 | 36 | 0.688 | 0.0134 | 0.0432 | 1.66 | 0 |
| frozen | oracle | halo02 | 29.9 | 49.1 | 82 | 0.605 | 0.605 | 42 | 0.605 | 42 | 0.605 | 0.00593 | 0.0437 | 0.14 | 0 |
| frozen | oracle | halo03 | 28.6 | 46.8 | 82 | 0.725 | 0.725 | 28 | 0.725 | 28 | 0.725 | 0.0141 | 0.0396 | 0.15 | 0 |
| frozen | oracle | rand01 | 14 | 23 | 56 | 0.686 | 0.686 | 46 | 0.686 | 46 | 0.686 | 0.00211 | 0.009 | 0.49 | 0 |

Frozen width (w = 0.64 R_N): ratio below 1 for 19-43 of 201 steps (parent R_valid; min 0.65-0.86) in every run including the oracle ones, as WP-G predicted; the end value is the minimum for every run. Auto width: ratio >= 1.30 at every step.
Despite this, the auto and the frozen LPT runs give almost the same C1-C5, so in these runs the expansion invalidity is not what limits the LPT zoom.

## 3. Reading, caveats and what is post hoc
- **Declared:** the frozen/oracle/auto structure, thresholds, medians over 3 halos, rand01 separate, C3 not evaluable.
- **Post hoc / diagnostics (not frozen):** C3 diagnostic [h, 8h]; the columns C6_vs_parentN and C6_zoomNplusS (in `wpI/analysis/results.csv`); the reading that the oracle's C6(z=0) failure comes from non-zone-N parent particles inside the sphere (C6 against zone-N parent particles only: 0.004-0.005 for halo01-03 oracle at z = 0, vs 0.010-0.032 against all parent particles);
  the statement that the auto variant is not better; the 'LPT vs oracle' ratios. The auto variant is declared in the ADR but is a variant (a changed zone-S width), not the frozen T2a.
- The oracle data (WG) were produced with the pre-fix far field (mesh_factor 2) and were not regenerated; the oracle values are 4-100x below the thresholds except C6(z=0), so the ADR's 2x rule does not trigger except possibly for C6.
- C2(z = 1) fails for halo01 and halo02 (3.8 %, 3.1 %) at only 552 FoF members; C2(z=0.5) for halo02 is 23 % in one run, a single FoF merger flip; medians over 3 hide this. rand01 C2(z=0) = 9.7 is a FoF group of 96 vs 9 particles: a random Lagrangian point has no halo, the number is not meaningful.
- Zoom and parent are different arithmetic (Float32 GPU against the Float64 CPU parent): the floors used (chaos floor of WP-G) are for Float64 perturbations; the GPU's own noise (<= 1.5e-5 h in positions at N_p = 32) is far below every threshold.
- One julia process at a time (-t 8), parity CPU reference 2 x 7 min, analysis seconds. Existing CPU tests: 315/315 pass after the changes.
