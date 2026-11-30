# One chemistry solver for all densities (`solver = :unified`)

Code: ChemistryKernels `high-density` (`src/unified.jl`, `docs/unified.md`); wiring `BlockAMR.chem_level!(...; solver = :unified, unified_rtol)`
(`:full_f32` only; u16 storage + sigma-Delta carry untouched).  Inventory of every gate/closure/limiter/clamp/floor: `chem_unified_inventory.md`
(~215 sites: ~85 gates, ~65 clamps/floors, ~35 modes, ~20 closures, ~15 limiters; ~35 physical, ~180 numerical).  Request (Tom): "all of this is the same
solver running correctly in all limits rather than lots of gates and min max operators."

## Design
* **One RHS, all physics on**: three-body H2 (k22 incl. H+H+H2, ABN02/PSS83/FH07/Forrey13 = parametrisations), density-dependent k13 -> detailed-balance LTE
  limit, k1r, Jeans-escape opacity for H2/HD lines, CIE, He CIE stages, Compton, Hubble, chemical heating charged from the reaction rates (4.48 eV x dn_H2/dt minus the
  radiated part; 13.6 eV k1r), gamma_eff via the exact T inversion (H2 rotation+vibration, no x_H2 threshold).  No `dense`/`highdens`/`planck`/stiff-pair/Saha branches.
* **State** y = (HI, HII, H2, [DI, HD], e, ln(1+z)); H-, H2+, D+, He stages, n_e are algebraic closures (n_e: charge neutrality, bracketed Newton + implicit-function step).
* **Integrator**: adaptive L-stable ROS2 (Verwer; the `ros2-integrator` scheme) with embedded error, `rtol` the only knob; **Jacobian by forward-mode AD of the same RHS**
  (ForwardDiff + StaticArrays, new deps), solves in |y|-scaled variables; round-off-aware error weight (capped at 10 rtol).
* **Conservation by construction**: H and D nuclei are linear invariants of the stoichiometric RHS (incl. HD and the D-H exchange flows) and Rosenbrock methods preserve linear
  invariants; no clamps.  **Positivity by rejection** of non-positive trial states.  Remaining non-smooth operations are continuous and listed in `docs/unified.md`
  (T >= 1 K floor, T <= 7000 K inside the RA04 CIE fit, log(0) guard in k13_dense, series of (1-e^-x)/x, k1r power law < 1e4 K, controller limits, itcap watchdog, input guards).
* Not covered: dust, metals, `planck_radiation`, rate/cooling tables, u16 kernels.  Found on the way: `network_step` has the D+H- -> HD channel a factor 2 too large vs its own
  mass-equivalent convention (3 k56 yDI yHM vs 1.5); unified uses the consistent value (D nuclei conservation).

## Validation
| check | result |
|---|---|
| J.v finite-difference gate (AD vs central FD, 24 states x directions: H-only and D, n_H 1e-2..1e14, T 300..3e5 K) | all < 2e-4 relative (Float64) |
| NaN/Inf scan of F and J, 2112 states x {f32,f64} (n_H 1e-4..1e16, T 3..3e6, xe 1e-12..0.999, xH2 0..0.49, HI down to 1e-9 n) | 0 bad |
| conservation, 8 cells x {f32,f64} | H nuclei (incl. HD) 2e-16 .. 1e-15 (f64), <= 2.4e-6 (f32); D nuclei DI/2+HD/3: 4e-11 (f64, DII inventory ignored); **f32 in the LTE-stiff core (n_H 1e13): 27 %** (solve round-off x cond(W) on a trace species; open) |
| one-zone free fall n_H 1 -> 1e16 vs the regime-switched subcycler (ABN02, Float64) | max abs(dT/T) = 3.3 %, most from the subcycler (dlnrho = 0.0025: 2 %); unified self-converged: rtol 1e-3 vs 1e-5 -> 6e-4 in T, 5e-5 in x_H2; macro split dlnrho 0.01 -> 0.0025: 0.6 % |
| Ripamonti & Abel 2004 Table 2 central shell (PSS83, n_H 1.1e11 .. 1e15) | T vs R02: +0.9, -10.5, -3.0, +0.6 % at the four shells (n_H 1.1e11, 4.2e12, 3.6e13, 8.3e14); f_H2 within 0.05; identical to the subcycler's track to 0.2 % (the -10.5 % shell is the model/R02 difference, inherited; test tolerance 12 % / 0.10) |
| Float32 vs Float64 one-zone track (ABN02, 737 points) | max abs(dT/T) = 3.2e-4 (ABN02), 1.3e-4 (PSS83), 1.4e-4 (PSS83+RA04, Forrey13); before the fixes below: 9-20 % |
| IGM z = 200 -> 20 (adiabatic + Compton + recombination, Hubble-evolving z), unified f64 / f32 | x_e 2.181e-4, T 9.443 K (f32 identical to 1e-6) |
| ... vs CAMB/RECFAST-v2 (fixture `recfast_v2_lowz.csv`) | x_e +4.8 %, T +1.3 % (9.32 K).  The x_e offset is the network's k2 (Peebles without the RECFAST fudge): the subcycler gives +4.8 % too (x_e agree to 2e-4). The subcycler's T is 0.9 % lower than unified because of its own explicit-Euler error (dtfrac 0.1: 9.36; 0.002: 9.41; unified 9.44); instantaneous de/dt agree to 1e-5 |
| CPU == CUDA (f32, 256 cells/class, `test_unified_cuda.jl`) | IGM max 4e-7, halo 4e-5; LTE core (one dt for 8 decades of density) p99 3.3e-3, max 5.8e-3 |
| f32 vs f64, same classes | IGM 1.2e-5, halo 9.7e-5, core p99 7e-3 (accuracy there is ~2 rtol, f32 and f64 alike) |
| existing suites | ChemistryKernels: 1350/1350 (1291 + 59 new); BlockAMR chem tests (test_chem, test_chem_highdens, + new test_chem_unified) all pass (CPU) |

Float32 fixes found while validating (all in `unified.jl`, none is a regime gate): k22 effective with `n_HI + 1e-12 n_H` in the denominator (its n_HI-derivative overflowed
Float32 at x_HI -> 0); species floored at 1e-20 cm^-3 at input (a f32 mass density of 1e-39 g/cm^3 flushes to 0); n_e closure restricted to the fields it uses (a 35-field NamedTuple
`map` defeats inference: 9 KB/call and not GPU-compilable); round-off-aware error weight (without it the f32 LTE core stalls at h ~ 1e-11 dt; uncapped it accepts wrong steps -- 55 % error -- so it is capped at 10 rtol).

## Speed (the price) -- A6000 Float32, 32 768 cells per class, one `solve_chem_device!` call (`benchmarks/unified_gpu.jl`)
| class (dt) | old default | old dense+highdens | unified rtol 1e-3 | unified rtol 1e-2 |
|---|---|---|---|---|
| IGM (n_H 1e-3..1, 0.05 t_ff) | 0.54 ms | 6.9 ms | 242 ms | 78 ms |
| halo (n_H 1..1e4) | 6.2 ms | 18.7 ms | 949 ms | 345 ms |
| dense core (n_H 1e8..1e16, 0.01 t_ff) | 57 ms (wrong: no 3-body/opacity, err 0.9) | 1113 ms | **332 ms** | 149 ms |

CPU single thread, Float32, 300 cells (`benchmarks/unified_vs_subcycle.jl`; error = relative e error vs unified rtol 1e-6 Float64, median / max):
| class | old default | old dense+highdens | unified rtol 1e-3 | unified rtol 1e-2 |
|---|---|---|---|---|
| IGM | 4.7 us (3e-5 / 9e-2) | 56 us (1e-5 / 6e-3) | 358 us (4e-7 / 5e-4) | 125 us (3e-6 / 3e-3) |
| halo | 32 us (4e-2 / 0.92) | 163 us (1e-2 / 7e-2) | 2.2 ms (6e-4 / 3e-3) | 0.75 ms (6e-3 / 3e-2) |
| core | 276 us (wrong physics: 0.16 / 0.9) | 62 ms (2e-3 / 0.22) | **0.88 ms (1e-4 / 2e-3)** | 0.35 ms (Float32 unreliable at 1e-2: max 0.19) |

**Verdict.** In the dense core the unified solver is 3.4x (GPU) / 70x (CPU) *faster* than the current dense+highdens subcycler and 17x (median) / 110x (worst) more accurate.  Elsewhere it is
**75-450x slower** than the tuned default (GPU: IGM 450x, halo 150x; CPU: IGM 76x, halo 70x) and 6-50x slower than dense+highdens, but 10-1000x more accurate on the median/worst cell.  Where the time goes (CPU, f32, per ROS2 step ~22 us): RHS 5.4 us x 2 stages
+ AD Jacobian 11 us; the RHS is dominated by the closure (two T <-> n_e passes: 2 rate builds, 2 n_e Newton solves, He, H-/H2+) rather than by cooling (3 us); IGM cells need 4-13
steps at rtol 1e-3, the subcycler ~5-10 substeps of ~0.5-1 us each.  Cheap lever not taken (needs Tom's call, it changes the model or adds a switch): freeze the Jacobian over steps
(W-method allows it), single-pass T/n_e closure, drop He when x_He+ is irrelevant.  No gate was reintroduced for speed.

## Use / status
`solve_chem_device!(...; solver = :unified, rtol = 1e-3)`; BlockAMR `chem_level!(...; mode = :full_f32, solver = :unified)`.  Float32: rtol <= 1e-3.  Tests: ChemistryKernels `test/test_unified.jl`
(in runtests), `test_unified_cuda.jl` (GPU lock); BlockAMR `test/test_chem_unified.jl` (standalone).  Nothing pushed; ChemistryKernels commit on `high-density`, BlockAMR `chem.jl` change on `blockamr-stream` (only that file + the new test).
Open: f32 D-nuclei drift in the LTE-stiff core; HI is carried (not eliminated) so ionised-gas HI keeps relative precision; hybrid (`rho_switch`) and `:analytic_u16` modes of `chem_level!` remain for speed-critical IGM use.

## Speed pass 2 (29 Nov 2026) -- ChemistryKernels `high-density` @ commits after b4efcd4 (Float32, rtol 1e-3, same accuracy)
Changes in `unified.jl` (none is a gate or a clamp; the discrete solution is unchanged to the tolerance):
* **Invariant-eliminated Rosenbrock solve.**  H nuclei (HI+HII+H2+HD/3) and D nuclei (DI/2+HD/3) are exact linear invariants of the RHS; the ROS2 increments are taken in the subspace k = P z with l.k = 0 by construction (eliminated species = largest H-bearing one / larger of DI/2, HD/3, a pivot choice that never cancels).  5x5 instead of 7x7 system; Jacobian by one forward pass with 5 partials.  **D-nuclei drift in the f32 LTE core: 27 % -> 3e-7** (f64 1e-15); H f32 1e-6.  Float32 step counts at n_H 1e13 fall 430 -> 166 (the old f32 solve was round-off-limited).
* **Rosenbrock-W Jacobian reuse** (ROS2 is a W-method: order 2 for any J): J re-evaluated after a rejection or every 8 accepted steps; W re-formed every step; one pivoted LU per step (was 2), non-throwing (a zero pivot gives Inf -> rejected step).  Step counts unchanged.
* **Lagged n_e closure** (the ROS2 branch's one-Gauss-Seidel-lag idea): T from the previous n_e, ONE rate build and one warm-started n_e Newton per RHS instead of two passes (exact two-pass closure kept for the first step and when `p` has no `ne_aux`).  Same fixed points; FD J.v gate holds for the lagged F.  n_e Newton: early exit + accepts a root at a bracket end (it was bisecting away from it: 24 iterations in the IGM).
* Found on the way: `EmissionKernels._two_level_cooling` returned a NaN under AD in Float32 at T ~ 10 K (subnormal `lte` passes `> 0`, lte/low overflows); guard raised to 1e-32 (working-tree edit in EmissionKernels.jl, uncommitted).

| class (32 768 cells, A6000 f32) | old default | ROS2 branch (CPU, no high-density terms) | unified before | unified now | now, cells sorted by rho |
|---|---|---|---|---|---|
| IGM  | 0.54 ms | -- | 242 ms | **81.6 ms** | 54.9 ms |
| halo | 6.1 ms | -- | 949 ms | **387 ms** | 277 ms |
| dense core | 56 ms (wrong) | -- | 332 ms | **130 ms** | 103 ms |
| CPU us/cell: IGM / halo / core | 5.0 / 32.8 / 266 | 58 / 558 / 858 (core wrong: 0.1 error) | 368 / 2235 / 884 | **94 / 652 / 243** | |

**The target (<= 2 ms IGM, <= 20 ms halo) is NOT met; `:unified` stays opt-in, the default is unchanged, no gas-zoom run.**  Why:
* The ROS2 branch is not faster: at rtol 1e-3 it costs 12x (IGM) and 17x (halo) the old default on CPU, on the same cells and without the high-density physics, i.e. the unified solver is now within 1.6x of it (IGM) and slightly slower (halo) while carrying the extra terms.  The "1.6-7x" of that branch's header is for rtol 1e-2 on another mix (at 1e-2 it is 4x / 5.5x here).  The old default is cheap because it takes ~10 explicit-ish sub-steps of ~0.5 us; an accuracy-controlled 2nd-order implicit method needs 17 (IGM) / 110 (halo) steps at 1e-3 of >= 5 us each (RHS ~2.3 us: rate build 1.1, cooling 1.5, n_e 0.2).
* GPU: 255 registers + 4.9 kB local memory per thread (occupancy 8 warps/SM) and warp divergence in the step count (random cells: warp-max/mean steps = 3.9 IGM, 2.9 halo; sorting by the oracle step count gives IGM 38 ms, halo 243 ms).  Real AMR levels are spatially coherent, so the sorted column is the fairer one; still 100x / 45x from the target.
* Left on the table: an analytic Jacobian (removes the Dual path that drives the register count), a 3rd-order W-method (ROS34PW2: ~2x fewer steps, 1.5x cost/step), a cost-sorted launch.  None is a regime gate.
Validation of this pass: J.v FD gate (exact and lagged closure) 24+6 pass; D/H conservation f32/f64 8/8; one-zone 1 -> 1e16 vs subcycler/R02 and f32 vs f64 10/10, 4/4; IGM z=200 -> 20 vs RECFAST: T +1.4 %, x_e +5 % (unchanged), f32 == f64; CPU == CUDA (igm 4e-7, halo 1.3e-4, core max 2.9e-3, was 5.8e-3); ChemistryKernels suite 1364/1364; BlockAMR test_chem / test_chem_highdens / test_chem_unified on cpu + cuda all pass.  Logs: /zpool/nvme/data/tabel_scratch/chem_unified/hs/.

## Real error of the old default, and chemistry's share of a gas step (29 Nov 2026)
Old default = `solve_chem_device!` :subcycle, dense = false, no highdens, dtfrac 0.1, itcap 5000, Float32, deuterium, hubble_expansion off (what `chem_level!(:full_f32)` and `run_gas.jl` `chem = (;)` pass).  Reference = `evolve_cell_unified`, Float64, rtol 1e-6 (same inputs, same dt).  So "error" = solver error + model difference (the default has no opacity / 3-body / chemical-heating terms and its D+H- -> HD channel is the factor-2 one noted above).  Script `ChemistryKernels-hd/benchmarks/default_error.jl` (CPU; logs `/zpool/nvme/data/tabel_scratch/chem_unified/err/default_error{2,3}.log`).  Cells: synthetic classes at the production dt ladder (gas_smoke s15) and 2000 random cells per class from the real n3 J32 snapshots (`s3_c19_j32`, n_H,max 1.5e3 and 9.5e5), each at its own level's dt = dt_root/2^l (dt_root = dlna/H(z), dlna 5e-4 and 1.5e-5 from steps.csv).  x_e is not in the snapshots: modelled from the per-level x_e(rho_max) of levels.csv (approximation).  Tolerance classes: relative error, median / p90 / max.

**1a. One call at the run's actual dt (snapshot cells).**  IGM-like (n_H<1), halo (1-1e4), dense (1e4-1e6; dt 0.014-0.055 yr, i.e. <= 1e-6 t_ff): T, x_e, x_H2 errors 3e-8 / 1e-7 / 3e-7 (Float32 round-off); x_HD 1e-7..3e-5 median (<= 1.8e-4 max).  Same at the n_H,max = 1.5e3 snapshot (dt 15 yr-4 kyr).  At the production dt the solver is exact; any error is accumulated, not per call.

**1b. Accumulated (the same cells integrated for 0.01 / 0.1 t_ff; n_H,max 9.5e5 snapshot); median / p90 / max, fraction > 3 %:**
| class, dt | T (e) | x_e | x_H2 | x_HD |
|---|---|---|---|---|
| IGM-like, 0.1 t_ff | 2e-5 / 1e-4 / 4e-2, 0.6 % | 1e-5 / 6e-5 / 8e-4 | 4e-4 / 2e-3 / 3e-2 | 5e-2 / 7e-2 / 0.5, 98 % |
| halo, 0.01 t_ff | 4e-3 / 3e-2 / 6e-2, 9 % | 1e-4 / 8e-4 / 3e-3 | 5e-4 / 1e-3 / 4e-3 | 3e-2 / 5e-2 / 0.27, 60 % |
| halo, 0.1 t_ff | **4e-2 / 5e-2 / 6e-2, 73 %** | 1e-3 / 4e-3 / 9e-3 | 5e-3 / 8e-3 / 1e-2 | 6e-2 / 0.5 / 1.3, 70 % |
| dense, 0.01 t_ff | 1e-3 / 1.4e-2 / 5e-2, 3.5 % | 1.5e-3 / 3e-3 / 4e-3 | 2.6e-3 / 3.9e-3 / 6.5e-3 | **0.20 / 0.31 / 0.36, 100 %** |
| dense, 0.1 t_ff | **3e-2 / 4e-2 / 5e-2, 47 %** | 1e-3 / 3e-3 / 1e-2 | 9e-3 / 1.2e-2 / 1.4e-2 | **1.4 / 1.8 / 2.1, 100 %** |
Synthetic classes at fixed production dt (A): IGM (dt 3.1e5 yr) T 5e-8 / 6e-7 / 1e-4, x_H2 p90 2e-3, max 3.6e-2; halo (3.9e4 yr) T 5e-4 / 4e-2 / 8e-2 (18 % of cells > 3 %), x_H2 3e-3 / 5e-2 / 0.23 (23 % > 3 %); core n_H 1e5-1e8 (dt 100 yr) T p90 2 %, max 5 %, x_e max 17 %.  At dt = 1 yr everything is < 1e-3 except x_HD.
**Where the default is wrong (> 1-3 %):** (i) **x_HD everywhere**: +50 % in the IGM (default / reference = 1.5, growing z 150 -> 20: 6 % -> 54 %), 20-140 % in dense gas; systematic, consistent with the factor-2 D+H- channel + missing HD opacity.  (ii) **T in gas with n_H >~ 1e2**: -3 to -5 % per 0.1 t_ff, i.e. the default is too cold, accumulating.  (iii) x_H2, x_e: <= 1-2 % per 0.1 t_ff in the run's class range; the x_H2 / x_e "freeze" is not a solver error here (that was the u16 path, s15).  IGM T, x_e: <= 1e-3.

**1c. Along time.**  (i) IGM z = 200 -> 20 (mean density, adiabatic cooling by splitting, one chem call per dlna = 0.01 = the root DMAX; start T 466 K, x_e 3.357e-4): default vs reference at z = 20: T 9.423 vs 9.416 K (7.6e-4; 1.5e-4 at dlna 0.002), x_e 2.182e-4 both (5e-6), x_H2 4.114e-6 vs 4.110e-6 (1e-3; 5e-4), **x_HD 4.31e-9 vs 2.81e-9 (+53 %)**.  The default's IGM is good to 0.1 % except HD.  (ii) One-zone free fall (dt = 0.01 t_ff, same at 0.001): from T0 = 300 K, n = 1: the default is too cold by 0.5, 2, **29, 20, 27, 52, 49 %** at n_H = 1e2 .. 1e8 (decades), x_e low by 0.07, 0.5, 7, 17, 14, 17, 19 %, x_H2 within 0.1-1.3 % up to 1e6 (3 % at 1e7, 8 % at 1e8), x_HD 10 % -> x2 -> x45 at 1e7.  From a warm halo start (T0 = 1000 K, n = 1): T within 2 % to n = 1e6, -9 % at 1e7, -27 % at 1e8; x_e <= 8 % (22 % at 1e6); x_H2 <= 1.3 %; x_HD +50 % throughout.  The T deficit above n_H ~ 1e3-1e4 is the missing chemical-heating / opacity physics (the reference carries it), not the step size; the run's dense core (n_H <= 1.5e6) is in this range.  Snapshot T is not comparable (hydro-heated).

## Chemistry's share of a gas step (n3 J32 config, GPU, `GAS_TIMERS=1`)
Script `lib/ZoomLPT/scripts/gas/chem_share_run.sh` (bench_run.sh config, NDYN 14 = lmax 19, B = 8, J32, baryon frame; restart from existing n2 checkpoints, 10 steps, timers from step 2; logs `/zpool/nvme/data/tabel_scratch/chem_unified/step_share/*.out`).  No checkpoint at z = 25: "mid" is z = 21.9 (n_H,max 1e2).  Default (`:subcycle`), sync-accurate phase timers:
| segment | steps | z | n_H,max | blocks | total (9 steps) | `chem` | share | chem per step |
|---|---|---|---|---|---|---|---|---|
| early | 166-175 | 40 -> 36.5 | -- (no collapse) | 25 k | 14.7 s | 0.238 s | **1.6 %** | 26 ms |
| mid | 271-279 | 21.9 | 1e2 | 60 k | 43.7 s | 0.641 s | **1.5 %** | 71 ms |
| collapse | 357-366 | 21.546 | 1.5e6 | 65 k | 23.9 s | 0.909 s | **3.8 %** | 0.10 s |
(consistent with the earlier n2 bench: 1.4 % / 2.3 %).  Chemistry is not the bottleneck: hydro 25 %, rg_tables 22 %, hz_lsolve 15 %, gz_accel2 10 % at collapse.
**`solver = :unified` (rtol 1e-3, f32), measured directly** via a generated copy of `run_gas.jl` with `chemkw = (; solver = :unified)` (needs the `ChemistryKernels-hd` env, `chem_unified/env_gas`; the n3 `p10` env has no `:unified`): wall per `gaszoom_step!` (STEPTIME; JIT step excluded), default -> unified: **mid 4.4 s -> 214 s (49x)**, **collapse 2.1-3.8 s -> 220 s, 220 s (steps 358, 359; 60-100x)**.  The chemistry share becomes ~98-99 %; unified chem costs ~210 s/step against 0.07-0.10 s (2000-3000x), far worse than the single-call GPU benchmark (150-450x IGM/halo), i.e. the real AMR level batches (small, 2^l calls per level per root step, many calls at dt << t_chem where the default needs ~1 substep) are the worst case for the ROS2 solver (launch + step-minimum cost).  Projection for the whole n3 J32 run to n_H = 1e7 (475 steps, 808 s default): ~28 h at 220 s/step.  Early segment with unified not run (aborted for budget: ~0.55 GPU-h used of 0.7; the mid and collapse unified runs were stopped after 2-3 steps, no phase-timer table for them).  Conclusion: at today's speed `:unified` cannot be the production solver for the gas zoom; the default's chemistry share is only 1.5-4 %, so a 2x slowdown of chemistry would be acceptable but 50-70x is not.
