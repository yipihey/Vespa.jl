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

## New fast default solver (29 Nov 2026) -- ChemistryKernels `high-density` `src/subcycle_full.jl`; `solve_chem_device!(...; solver = :subcycle)` (default) / `:legacy` (old) / `:unified` (oracle)
**What it is.**  One sub-cycler, all physics always on (no density gate): unified RHS (3-body k22 incl. H+H+H2 and the selectable parametrisation, density-dependent k13 -> LTE, k1r, Jeans-length opacity with the underflow-free `jeans_length`, CIE, He CIE stages, Compton, gamma_eff in the T inversion, chemical heating/cooling of the H2 channels (H-, H2+, HeH+, 3-body, charge exchange) charged from the reaction rates incl. the radiated fractions, 13.6 eV from 3-body recombination).  Integrator = linearly-implicit (Rosenbrock-Euler/W) step on the stiff, energy-coupled state (HII, H2, e, HD) with a 4x4 Jacobian by CENTRAL differences of the same RHS (step cbrt(eps)); a step whose relative change is <= dtfrac (0.1) as an explicit Euler step needs no Jacobian (it is only formed after a failed step, reused for 4 sub-steps); step size by the relative change of (HII, H2 above 1e-4 H, e above e(1 K), HD above 1e-4 D) with re-solves at smaller dt.  (DI, HD) = 2x2 linear system with D+ eliminated and D nuclei conserved.  H nuclei exact (HI is the remainder).  The BlockAMR default `chem_level!` (`solver = :subcycle`) uses it; `highdens` now only selects parametrisations; `solver = :legacy` keeps the old path (+ `dense/highdens` closure).  Nothing pushed.

**Physics fixes.**  (1) D + H- -> HD + e: `network_step` had 3 k56 yDI yHM, the network's mass-equivalent convention (n_D = yDI/2) gives 1.5 k56 yDI yHM; fixed (legacy path too; pinned test updated).  Rate source: k56 = k8 (isotope-independent total associative-detachment rate; Miller et al. 2012, PhRvA 86, 032714, bibcode 2012PhRvA..86c2714M, refereed on SciX: "no significant isotope effect in the total cross section", D- + D vs H- + H); the factor 2 was a convention error, not the rate.  The legacy u16 / `evolve_cell` HD is now consistent with the default (was +48 % in the BlockAMR HD test; default vs unified 2 %).  (2)-(3) chemical heating and the high-density terms are in the default RHS (above).

**Gates (a)-(c) removed -- by replacing the scheme, all three at once, not one at a time (they are one mechanism: the old explicit sweep needed three closures to survive stiffness).**  No `_threebody_h2_equilibrium` / `direct_h2_pair`, no `saha_ion` / `dense_equilibrium`, no Compton `stiff` switch, no `dt_h2_pair` / `cool_sens` / `trace_h2` / `dt_electron` limiters, no `hybrid`/`rho_switch` or `dense` mode in the default.  The LTE (H2 <-> 3H, Saha) and Compton-locked limits are reached by the implicit solve: one huge step in LTE agrees with unified to 1e-2 (test), IGM Compton-locked 3e-3.  Lessons (all verified): the Jacobian must be accurate in the stiff direction -- a 2 % forward difference in T left O(10 %) error in the eigen-direction and the LTE slow-manifold drift was 20x too slow (T 1036 vs 2047 K at n_H 1e14); HD must be in the coupled system (its relaxation 25 s at 1e10 controls the HD cooling); the FD stencil must stay positive; cold-vacuum cells (rho/e at their floors, which BlockAMR feeds) need `no cooling at T = 1 K` and a relative-change reference e(1 K), otherwise ~120 sub-steps/cell (a first version took 450 s per gas step).

**Validation (CPU f64/f32 vs `evolve_cell_unified` f64 rtol 1e-6, `benchmarks/default_error.jl`, logs `/zpool/nvme/data/tabel_scratch/chem_default/err_v2.log`, `err_E.log`).**
| check | old default | new default |
|---|---|---|
| one call at the run's dt, snapshot cells (n3 J32), T/x_e/x_H2 | 3e-8 / 1e-7 / 3e-7 | same (1e-7); x_HD 1e-7..3e-5 -> 3e-8..3e-6 (median) |
| IGM z=200->20, dlna 0.01: T, x_e, x_H2, x_HD at z=20 | 7.6e-4, 5e-6, 1e-3, **+53 %** | 1.3e-3, 8e-4, 4e-4, **0.8 %** (dlna 0.002: 2.6e-4, 1.5e-4, 8e-5, 0.15 %) |
| one-zone collapse n_H 1 -> 1e16, dt = 0.01 t_ff (T, x_H2, x_HD) | T 20-50 % cold above 1e3-1e4 | T <= 2 % (3.5 % at 1e7), x_H2 <= 0.6 %, x_HD <= 2.1 % (32 % at 1e7); x_e <= 2 % to 1e10 |
| same, dt = 0.001 t_ff | -- | T <= 0.4 %, x_H2 <= 0.2 %, x_HD <= 0.3 % (3 % at 1e7); x_e <= 0.2 % to 1e10 |
| halo / dense gas integrated 0.1 t_ff in ONE call (stress) | T 4 % cold | T 5 % median (first order, dtfrac 0.1; 0.01 t_ff: 0.4-0.7 %) |
(x_e at n_H >= 1e12 is 1e-18..1e-34: relative errors there are meaningless.)  Float32 vs Float64 default (CPU): igm 7e-5, halo 7e-3 (max), core 1.6e-2 (max).  CPU == CUDA (A6000, 256 cells/class, `test/test_default_cuda.jl`): igm 1.2e-4, halo 8e-3, core 9.5e-3 (max, p99 4e-3); with deuterium: 7e-3 / dense class p99 4 % (max 76 %: LTE-stiff f32, same class unified had 3e-3).  Suites: ChemistryKernels (+ `test_default.jl` 20 tests, `test_default_cuda.jl` manual); BlockAMR `test_chem`, `test_chem_highdens`, `test_chem_unified` CPU + CUDA 62/62 (two references updated: the u16 direct solver and the dense-legacy highdens solve are the OLD scheme -- HD +48 %, e +2.4 % off unified).

**Speed (ratio new/old default).**  Gas zoom (n3 J32 config, restart from step 356, 30 steps, A6000, `/zpool/nvme/data/tabel_scratch/chem_unified/step_share/gz_{new,legacy}`): mean step 2.85 s vs 2.64 s (**1.08x**, max 4.7 vs 4.8 s); the typical call is ONE sub-step, 4 us/cell CPU, no Jacobian.  Synthetic classes (CPU us/cell, 1 thread, single cells, per-call overhead ~8 us included in `old`): IGM 9.2 vs 8.5 (1.1x); halo 53 vs 8.4 (dt 1.2e3 yr, 6.3x) and 131 vs 13 (3.9e4 yr, 10x); core 62 vs 8.9 (dt 100 yr, 7x), 49 vs 8.1 (1 yr, 6x).  GPU (32 768 cells per class, one launch, the unified-benchmark classes with dt 0.01-0.05 t_ff): IGM 6.5 ms (old 0.5, unified 81), halo 35 ms (5.5, 387), core 494 ms (57 and WRONG, 130).  So where the dt is a sizeable fraction of t_ff and the cells are stiff (the dense class) the new default is slower than unified on the GPU (warp divergence in the number of sub-steps, 10^2 sub-steps for first-order steps); at the production dt (<= 1e-3 t_ff) it is ~1.1x.  Accuracy knob `dtfrac` (0.05: halo/core errors x0.6, cost x1.7).
Reproduce: `benchmarks/default_error.jl A,B,C,D,E` (`CK_SOLVER=legacy` for the old default), `benchmarks/default_speed.jl`, `test/test_default_cuda.jl`; gas run `chem_share_run.sh TAG CKPT 386 new|legacy`.

**Core after 30 steps from the pre-collapse checkpoint** (finest level 19, n_H,max ~ 1e6; mass-weighted level values from levels.csv, step 386): T_rhomax 712.4 (old) vs 711.2 K (new), x_H2(rhomax) 2.721e-3 vs 2.724e-3, x_HD (level-weighted) 3.111e-7 vs 2.942e-7 (-5.4 %, the HD channel fix); T_w 714.1 vs 718.4 K.  The run is too short/early to reach the n_H >~ 1e8 regime where the old default was 20-50 % cold.

**Remaining gates, clamps, floors in the default (recommendation).**
| site | kind | recommendation |
|---|---|---|
| x >= 0, y >= 0, 0 <= HD <= 3 D, x + y <= H budget, e > 0 (clamp after the last re-solve; non-admissible trial = step rejection) | positivity / conservation | keep (physical) |
| `h = max(H - x - y, 1e-20)` and FD stencil `x +- h >= 0` | positivity | keep |
| input guards rho >= 1e-35, e >= 1e-20, x >= 1e-20 | domain | keep (f16/f32 hydro hands zeros) |
| T >= 1 K floor in `_temp_unified`; no cooling at T <= 1.01 K | physical floor | keep |
| step controller: dtfrac, floors 1e-12 (x), 1e-4 (H2, HD), e(1 K); `NTRY = 6` re-solves; last-resort "hold the clamped state for the rest of the step" if no admissible step | numerical | keep; it is the only accuracy knob; the hold fallback was not instrumented (add a counter before relying on it) |
| Jacobian laziness (formed only after a failed explicit step; reused 4 sub-steps) | numerical mode | keep (speed); does not change the fixed point |
| itcap 5000 watchdog | numerical | keep (bounds GPU kernel time) |
| He stages and HM, H2+, D+ from the previous sub-step's n_e (one Gauss-Seidel lag) | closure | keep; O(dt) lag, same fixed points; replace by an n_e Newton only if the f32 CPU/CUDA gap in the core class matters |
| `fcr = n/(n+1e8)` thermalisation efficiency of the formation energy | smooth physics | keep (smooth, no gate) |
| CIE T <= 7000 K (RA04 fit validity), k13 floor/log, k1r power law < 1e4 K, rate-fit cutoffs (k11-k13 at 3480 K, k50, k52, k54, k55), Peebles/RECFAST seams | published-fit validity | keep (continuous kinks, inherited from unified) |
| D nuclei exclude D+ (quasi-steady), D re-seeded each call at 6.8e-5 HI | modelling | keep (same as unified/legacy) |
Not in the new default (still in `:legacy` only): all of `direct_h2_pair`, `saha_ion`, `dense_equilibrium`, Compton `stiff`, `cool_sens`, `trace_h2`, `dt_electron`.  Not covered by the default (as unified): dust, metals, tables, `planck_radiation`; asking for them (or `dense`, `helium_cooling`, `radiative_cooling = false`) in `solve_chem_device!` silently falls back to `:legacy`.

**Open / caveats.**  (i) First-order scheme: error ~ dtfrac per call-level dt; per call at the run's dt it is round-off, but halo/dense gas integrated 0.1 t_ff in one call is 5 % (T).  A 2nd-order variant (ROS2 stage) would fix that at ~2x cost.  (ii) GPU time in the dense, large-dt LTE regime is 4x unified (above).  (iii) f32 CPU vs CUDA in LTE-stiff dense cells is 1e-2 (p99), a few cells 0.1-0.8.  (iv) `EmissionKernels.jl` has the uncommitted `_two_level_cooling` guard (1e-32) from the unified work; it was NOT touched; the default calls the same `cooling_edot`, so for T ~ 10 K in Float32 under AD only unified needed it (the default has no AD), but it should be committed there.


## Chemistry follow-ups (30 Nov 2026) -- ROS2 default, AD Jacobian, D + H- rate, oracle-referenced tests
ChemistryKernels `high-density` (`subcycle_full.jl`, `rates_deuterium.jl`, `solve.jl`, tests), Vespa `blockamr-stream` (3 BlockAMR chem tests).  Nothing pushed.  Logs `/zpool/nvme/data/tabel_scratch/chem_default/`.

**1. CPU vs CUDA in dense deuterium gas: the cause was NOT transcendentals; it was two controller defects plus Float32 Jacobian noise.**
 (a) *Hold fallback.*  The step took `rc = max|du| <= dtfrac` as the accept test; after `_FULL_NTRY = 6` shrinks (x0.2, i.e. 3e-4 dt at best) with no admissible step it "held the clamped state for the rest of the call".  Dense cells whose H2 grows 100x from a tiny seed (three-body autocatalysis, lambda dt up to ~400) never got there: H2 -> 0 and HD -> 0 exactly, e off by 30-40 % (nH 7.7e10, T 602 K, dt 0.04 t_ff: default H2 = 0, unified 8.6e-3).  Whether a cell fell into this depended on round-off, hence CPU != CUDA (p99 4 %, max 76 %); unified was fine.
 (b) *Limit cycle.*  Linearly-implicit Euler with a relative-change controller sat on a period-2 cycle (T 2198 <-> 2387 K, 9 % change per step < dtfrac, nH 2-4e14, 6 of 32768 core cells) until the 5000-step itcap.  These cells, not the stiff physics, were the core-class 494 ms (a warp waits for its slowest cell).  A change-based controller cannot see either.
 (c) *Jacobian noise.*  The central FD J in f32 divides the cancellation noise of the net rates (H2 <-> 3H, ionisation pair, D <-> HD) by cbrt(eps) = 5e-3.  Check: computing only J in Float64 took f32-vs-f64 e p99 from 1.2e-1 to 3e-4 (dense D class).
 Fixes at the source: ROS2 (L-stable Rosenbrock-W, order 2 for any J) with the embedded first-order estimate (k1 + k2)/2 as the controller (a rejected step is re-solved smaller without a cap on shrinks; a mild failure shrinks, only a stiff failure (> 100 etol or inadmissible) forms J); forward-mode AD Jacobian (one pass, 4 partials, `@noinline`; exact, no cbrt(eps) amplification; W-method so J age only changes the step count, `_FULL_JMAX` 4 -> 16); T inversion iterated to convergence; HD scale floor 1e-4 -> 1e-8 of D nuclei; `etol` = accuracy knob (new kwarg of `solve_chem_device!`, default 0.02; `dtfrac` still drives `:legacy`).  D nuclei are conserved by construction (DI = 2 (D_t - HD/3), same invariant as `:unified`'s elimination), H nuclei likewise.
 Result, dense D class (256 cells, nH 1e6-1e12, one dt): CPU f32 vs CUDA f32 e p99 3.8e-4 / max 4.5e-4 (was 1.7e-2 / 7.9), H2 p99 1.5e-3, HD p99 3.8e-3 / max 9e-3 (was 4 % / 22 %); f32 vs f64 e p99 2.5e-4.  Plain classes: igm 1e-7, halo p99 6e-5 / max 1e-3, core p99 7e-4 / max 4e-3.  The remaining differences are the controller reacting to ulp-level differences (each side within etol of the converged solution), not state round-off.  Against `:unified` (rtol 1e-6, itcap 1e7, same 256 cells): convergence is linear in etol: e max 2.4e-3, H2 max 2.1e-2 at etol 0.02; 8.5e-4 / 4.2e-3 at 0.005; 2e-4 / 7e-4 at 0.001 (before: 26 of 256 cells > 1 %, H2 max 100 %).  (Note: `:unified` with rtol <= 1e-6 needs itcap >> 2000 here; the old oracle runs at itcap 2000 silently returned unconverged states.)
 Speed lever found on the way: the 4-partial AD J is 14.6x one RHS on the GPU (spills), so J count is the cost: lazy J + `_FULL_JMAX` 16 + out-of-line.

**2. Tests now reference the f64 `:unified` oracle** (rtol 1e-6, itcap 1e7, same quantised initial state), not the code under test: BlockAMR `test_chem` (HD nsp=3: HD, H2, e), `test_chem_highdens`, `test_chem_unified`; ChemistryKernels `test_default.jl` already used unified (rtol 1e-7) and gains the three regression cells (hold bug, limit cycle, nH 3e10 transient) at etol 0.01, f32 vs f64, and the k56 check; `test_default_cuda.jl` CPU == CUDA tolerances set from the measurement above; `test_rates_deuterium.jl` compares k56 with 0.5 x Grackle's k56.  Tolerances (measured deviation vs oracle, CPU == CUDA): `test_chem` HD 3e-2 (measured -1.8 %: etol 0.02 on HD, +u16 0.06 %), H2 2e-2 (7e-4), e 2e-2 (f16 Ge); `test_chem_highdens` e 8e-3 (-5.9e-3: solver error at etol 0.02 in a 0.02 t_ff heating transient, -3.8e-3 at etol 0.01; f16 5e-4), H2 2e-2 (-2.4e-3); `test_chem_unified` e 3e-3 (-1.0e-3), H2 2e-2.  All pass on CPU and CUDA.

**3. D + H- -> HD + e.**  The Miller et al. 2012 paper (PhRvA 86, 032714; 2012PhRvA..86c2714M; refereed, SciX) is "Isotope effect for associative detachment: H(D)- + H(D) -> H2(D2) + e-", i.e. the HOMONUCLEAR pairs H- + H and D- + D; it does not cover D + H-.  The standard network value is Glover & Abel 2008, MNRAS 388, 1627 (2008MNRAS.388.1627G, refereed), Table 3 reactions 54-55: D + H- -> HD + e- and H + D- -> HD + e-, k = 0.5 k2 with k2 the H + H- rate (their table note 35: "same as the corresponding H reaction, with branching ratio assumed uniform"; the procedure follows Stancil, Lepp & Dalgarno 1998, ApJ 509, 1, 1998ApJ...509....1S, for deuterated analogues; Galli & Palla 1998 have no D- channels).  Verified against the arXiv text (0803.1768, Table 3 and the paragraph on deuterated rates).  Convention: k multiplies n_D n_HM; in the mass-equivalent variables (n_D = yDI/2, yHD = 3 n_HD) the source is 3 k n_D n_HM = 1.5 k yDI yHM -- the previous factor-2 fix (3 -> 1.5) stays correct.  **Changed: k56 = 0.5 x k8 (Kreckel 2010 fit), previously k8** (a factor 2 too large in the rate itself; `rates_deuterium.jl` comment, `test_rates_deuterium.jl`, docs-site science data regenerated, one line).  Both `:unified` and the default use `k56`, so the oracle moves with it.  I could not retrieve the full text of SLD98 (not on arXiv); the 0.5 is GA08's adopted value, not independently re-derived.  HD validation re-run (default vs `:unified` f64): IGM z = 200 -> 20 x_HD 2e-5 (was 0.8 %), one-zone collapse x_HD <= 7e-4 to n_H = 1e10 (2e-4 at 1e12, 3e-2 only at 1e16 with dt = 0.01 t_ff), BlockAMR HD test above.

**4. Dense-core speed** (A6000, 32 768 cells, one launch, no D / with D; same cells as before; best of 3, machine shared):
| class | old default | previous new default | **now (etol 0.02)** | `:unified` |
|---|---|---|---|---|
| igm | 0.5 | 6.5 | **8-10.6** / 19 | 81 / 623 |
| halo | 5.5 | 35 | **28** / 60 | 390 / 2060 |
| core | 57 (wrong) | 217-494 | **35** / 59 | 131 / 9670 |
The core time was the 6 itcap cells (above), not register pressure (every variant, FD, AD, unified, sits at 255 registers); unified is 130 ms because it avoids those cells.  Target met for core (<= unified), halo (<= 35 ms); IGM class is 1.3-1.6 x the old 6.5 ms (+ the extra RHS of the second ROS2 stage; those cells are cold, x_e = 5e-3 transients that need ~30 steps each, and the benchmark warp waits for the slowest); etol 0.05 gives 6.9 / 23 / 28 ms at ~2.5x the error.  Accuracy ladder (halo 3.9e4 yr class, e p90): etol 0.05: 1.8e-2, 0.03: 2.4e-2 (old: 2.6e-2), 0.02: 1.6e-2, 0.01: 7e-3, 0.003: 1.9e-3; cost vs 0.02 about 0.75x (0.05), 1.4x (0.01), 2x (0.005).

**5. Re-validation.**  One-zone free fall n_H 1 -> 1e16, dt = 0.01 t_ff, default vs `:unified` f64 (T, x_H2, x_HD): <= 3.2e-4 / 4.3e-5 / 7.3e-4 up to n_H = 1e10; 1.3e-3 / 8e-5 / 3e-4 at 1e12; 1.6e-2 / 4.1e-2 / 3.4e-2 only at 1e16 (before: T <= 2 %, x_HD <= 2 %, 32 % at 1e7); dt = 0.001 t_ff: T <= 6e-4, x_H2 <= 1.6e-3 everywhere.  IGM z = 200 -> 20 (dlna 0.01): T 7e-6, x_e 1e-6, x_H2 7e-6, x_HD 2e-5 (before 1.3e-3 / 8e-4 / 4e-4 / 8e-3); dlna 0.002: <= 7e-6.  Production-dt synthetic classes (part A, etol 0.02, e p90): igm 1e-7, halo 1.2e3 yr 1.6e-4, core 100 yr 6e-3, 1 yr 2e-7; stress class halo 3.9e4 yr (0.04-1 t_ff steps) 1.6e-2 (6 % of cells > 3 %, was 18 %).  Suites: ChemistryKernels 1395/1395 (CPU), `test_default_cuda` pass; BlockAMR `test_chem`, `test_chem_highdens`, `test_chem_unified` pass (CPU and CUDA, 2 runs) on CPU and CUDA.  **30-step gas-zoom restart** (n3 J32, step 356 -> 386, A6000, machine loaded by other jobs): mean step 3.27 s (max 5.4) vs 2.85 (previous default) and 2.64 (legacy): +15 % / +24 %; chem share 20 % (20.1 s of 100.7 s) vs 9 % (8.0 s) vs 2.4 %; 75 % of that is the coarse levels L4-L7 (large dt, 0.16 s/call at L5: moderately stiff cells need one J, ~14 RHS on the GPU).  etol 0.03/0.05 and floor 1e-6 did not change it (3.265 s), so the next lever is a cheaper J (analytic species block + AD only in T), not the tolerance.

**Remaining.**  (i) Zoom step time +15 % vs the previous default (J cost, above).  (ii) igm class +25-30 % vs 6.5 ms.  (iii) f32 vs f64 (halo class) max 17 % for one cell: both within the O(etol x steps) accumulated error of a 9000 K cooling runaway (e falls 30x within the call); etol 0.003 gives 6e-3 there.  (iv) `EmissionKernels.jl` floor edit untouched, not committed.


## Cheaper Jacobian (30 Nov 2026, stage 1)
ChemistryKernels `high-density` commit "exact two-pass Jacobian" (`_full_jac_2p` in `subcycle_full.jl`; the 4-partial one-pass AD `_full_jac_ad4` stays as the test oracle), tests `test/test_default_jac.jl`, study scripts `benchmarks/jac/`.  Nothing pushed.  Logs `/zpool/nvme/data/tabel_scratch/chem_jac/`.

**What was measured first (the earlier "next lever is a cheaper J" was only half right).**  Per-component GPU cost (32 768 cells, one thread each, halo class, us per launch): T inversion 2.5, rates 16, cooling_edot 8.8, highdens_edot 5.2, plain RHS `_full_F` 28, AD J 413-427 (**14.6 F**; igm/halo/core identical, so the J cost does not depend on the cell class).  Share of the solver kernel (a second, dummy J evaluated at every J call; 32 768 cells, no D / D): old AD J costs igm +1.8 / +3.5 ms, halo +10.5 / +17, core +20.9 / +27.8 (17-58 % of the kernel; a warp pays for a J whenever ANY of its 32 lanes needs one, and mean n_jac is 1-3.5 per cell).  (A first doubling experiment gave ~0: the `ENV` switch was baked into the precompile cache; invalid and discarded.)  Float64 check: no Float64 appears in the solver PTX except 334 static libdevice slow-path instructions; 850 IEEE `div.rn.f32` and 221 `ex2` are the instruction bulk (155 k PTX lines).

**Analytic / structured J (exact, no step, no gate).**  F depends on u = (x, y, e, HD) only through the abundances (x, y, HD) and through T(u); e enters ONLY through T.  Hence the chain rule J = dF/d(x,y,HD)|_T + (dF/dT)(dT/du)^T, evaluated as
 (A) 3 dual partials w.r.t. (x, y, HD) with T a plain number (every T-fit of the rates, cooling coefficients and opacity is a plain scalar; k2, k_beta1s, k22, k13 get their n_HI / n_H2 dependence from the 3 partials),
 (B) 1 dual partial w.r.t. T with plain abundances,
 (C) dT/du by implicit differentiation of the T inversion rho e/kB = T(1.5 n + c_v(T) n_H2) (one 1-partial dual for c_v'(T)); zero where the 1 K floor or the h floor is active, as the AD's `max`.
The two passes are `@noinline` so each keeps its own register footprint (one fused 4-partial function: 255 regs and 3 kB of local memory).  Two intermediate variants were tried and dropped (rates 1-partial + 4-partial network, 1.1x; cooling gradient chained out of line, 1.6x).  Not hand-derived or Symbolics: the network + cooling is ~300 lines of branchy rate fits; the dual-number chain rule is the same exact derivative and is tested against the old one.

**Validation (CPU f64 unless noted; `test_default_jac.jl`, `benchmarks/jac/jcheck2.jl`).**
| check | result |
|---|---|
| analytic J vs 4-partial AD, row-scaled max |dJ|/max_j|J_ij|, 60 cells per set x {igm, halo, core, dense-D LTE (n_H 1e6-1e12)} x {no D, D}, f64 | 2e-13 .. 3e-11 for igm/halo, 3e-9 .. 7e-9 for core/dense (the AD differentiates the 10-pass-truncated T iteration; the implicit derivative is the converged one) |
| f32 vs the f64 AD at the same f32-rounded state (both f32 variants have the f32 noise of the cancelling net rates): median / p99 / max | igm 8e-7 / 5e-5 / 5e-4 (AD 8e-7 / 4e-5 / 1e-3); halo 2e-6 / 1e-2 / 1.5e-2 (same as AD); core 4e-5 / 7e-4 / 9e-4 (**AD 1.3e-4 / 4e-2 / 8e-2**: the two-pass is more accurate in f32) |
| FD J.v gate (central FD of the f64 RHS, 60 random v per set) | all 8 sets pass at 1e-3 |
| D and H nuclei: HI and DI are remainders (H = HI + HII + H2 + HM + H2+ + HD/3, D = DI/2 + HD/3 with D+ quasi-steady); a 400-call free-fall sequence keeps HII + H2 + HD/3 <= f_h rho (1 + 1e-12), HI >= 0, HD/3 <= D budget (1 + 1e-6).  Independent check of the H budget from the legacy `_h2_dot` / `_de_hi_dot`: dHII + dHI + dH2 = 0 to 6e-6 (core), 2e-5 (igm), 9e-4 (halo) of the largest term, the residual being the two-pass (non-stationary) H-/H2+ closure, not a nuclei leak; Fy equals the legacy `_h2_dot` to 1e-16 | pass |
| CPU == CUDA (f32, A6000), `test_default_cuda.jl` | pass (6/6 + D 2/2) |
| ChemistryKernels suite | 1421/1421 (CPU) |
| BlockAMR `test_chem`, `test_chem_highdens`, `test_chem_unified`, CPU + CUDA | pass |
| one-zone collapse / IGM vs oracle | unchanged by construction (same J up to round-off; n_jac and iteration counts identical on 400 cells per class) |

**Speed.**  J alone (GPU, 32 768 cells, us per launch): AD 413 / 425 / 413 (igm/halo/core) -> two-pass 224 / 226 / 222 (**1.85x**; D: 446 -> 245).  Whole solver kernel (`solve_chem_device!`, 32 768 cells, best of 3, machine shared, +-2 ms run to run), ms, no D / D:
| class | AD J | two-pass J |
|---|---|---|
| igm | 10.7 / 19.9 | **9.1 / 16.1** |
| halo | 29.0 / 58.4 | **26.8 / 55.8** |
| core | 35.9 / 58.4 | **37.0 / 57.1** (no change within noise) |
J cost inside the kernel (dummy-J doubling): igm 1.8 -> 1.1 ms, halo 10.5 -> 9.9, core 20.9 -> 12.6 (no D), i.e. the warp-divergent J share stays high.  **Target IGM <= 6.5 ms NOT met (9.1)**; the remaining cost is the sub-step count (each ROS2 sub-step is ~4 F: two RHS evaluations, two LU solves, helium and H-/H2+ closure) times the slowest lane of the warp, not the Jacobian.  Gas-zoom restart (n3 J32, step 356 -> 386, 30 steps, A6000 shared): `chem` timers sum 13.4 s (previous run, AD J) -> 12.3 s (-8 %), mean last 20 steps 3.33 -> 3.25 s/step (3.27 before, 2.64 legacy): within the noise of the other jobs on the card.  **So the chemistry is still ~+20 % over the legacy sub-cycler in the zoom, and no cheaper-J path closes that.**

**Remaining levers (not done).**  (i) Warp-coherent J: when any lane forms a J, all lanes of the warp refresh theirs (a vote; the warp pays anyway); changes only the step sequence, not the order or the fixed point; needs a CUDA-specific hook.  (ii) Per sub-step: the HM/H2+/HeH closure is evaluated twice (start of step and inside `_full_fxyg`), rates recomputed for the second stage (needed: T changes), 850 IEEE divisions.  (iii) `EmissionKernels.jl` floor edit untouched, not committed.
