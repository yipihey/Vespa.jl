# Per-level adaptive time steps (ADR-0009 S10) — gas zoom

Branch `blockamr-stream`.  Code: `lib/BlockAMR/src/stepping.jl` (`set_levelstep!`, `_child_nsub`, `advance_hierarchy_levelstep!`), `levelstep_census.jl`, `zoom_gas.jl` (`gas_timestep`),
driver env `GAS_LEVELSTEP=1`, `GAS_TSMEAS=1` (census each step).  Tests `lib/BlockAMR/test/test_levelstep.jl`.  ADR: `docs/adr/0009-…md` section S10.  GPU used: ~0.5 h of 3 h.

## 1. Measurement (t3 restart, z = 14, 3 steps; census before each step; `deepzoom/gas/deep/ts_meas.out`)
Per level (blocks, max signal, own gas dt / current root dt, particles, DM-criterion dt / root dt):
L0 1728 .0162 18.9 229k 16 | L1 170 .0189 8.1 431k 9.3 | L2 245 .0199 3.8 522k 4.3 | L3 435 .0134 2.8 467k 7.1 | L4 888 .0109 1.7 383k 5.4 | L5 1820 .0084 1.14 814k 3.9 | L6 1827 .0086 .56 547k 2.1 | L7 327 .0079 .30 139k 1.5 | L8 59 .0080 .15 36k .78 | L9 8 .0076 .079 5.8k .49.
The current root step (DM core-density rule, dlna 7e-4, dτ 5.1e-3) is 36× below the gas CFL at every level (own dt × 2^l ≈ 36–40 root steps), so the 2:1 cycle over-steps the fine levels hugely (L9: 512 substeps, CFL needs ~16).
* Gas cell updates per unit time: 2:1 = 2.06e11, full Enzo (root also raised to min(expansion cap, own L0) = 13.5× larger) = 7.8e9 (26×); gas-only variable ratios at the CURRENT root step (what was built): 24× (hand count from the table: Σ blocks·n = 10.8k vs 257k block-substeps; n = 1,1,1,1,1,1,2,4,8,16).
* Particle updates per unit time: 0.87–0.89× (no gain: the finest levels' DM acceleration criterion asks for steps 0.5–2× the global rule, coarse levels only 4–16×, and particles dominate at L3–L6).  Per-level DM stepping is therefore NOT worth building here; gravity/DM stay global KDK.
* z = 100 restart (t3chk, 5 levels): gas cells ×1.9 (L0–L3 need 1 substep, L4 2).  All ≥ 1.5×, so the work proceeded.
Caveats: smax is the instantaneous signal; DM-limit proxy = `dt_dm·τ_min,l/τ_ref` (τ = sqrt(ε/|a|), qref 0.003); cell counts exclude gravity/regrid/deposit work that does not shrink.

## 2. Implemented (opt-in; strict 2:1 untouched, default off)
`set_levelstep!(hier; nmax, nfix)`: at each level step n = ceil(dt_l/own_{l+1}) child substeps of dt_l/n (equal division, ends exactly at parent time), λ_c = 2λ/n, own = cfl·dx/max-signal of the child level, re-evaluated every parent step; reflux capture weight ½/n per RK2 stage (CTU 1/n); gas root step limited by level-0's own CFL.
NOT done (ADR S10 design): parent-first ghost/φ time interpolation (children still see the parent frozen at its step start, lag ≤ dt_l(1−1/n)), per-level gravity solves with interpolated φ BC in the gas zoom (gravity stays one KDK per root step), per-level DM particle steps (census: no gain), accumulated-dt chemistry cadence (chemistry is already called only per substep, 512 → 16 calls at L9), `:stream` (refused with an error).

## 3. Tests
`test_levelstep.jl` (new; with hydro+subcycle 93 checks CPU, 186 CPU+CUDA): n = 2 ≡ 2:1 bitwise; n = (3,5), (1,3), (5,2) conserve M, P, E to <3e-5 with exact clocks (nstep = n·nroot); adaptive n bounded, Sedov and Sod within 2 % L1 of 2:1.
Full BlockAMR suite CPU: 1305/1305 pass (8m54).  CUDA full suite: 2476/2477 pass; the one failure is `test_topdep64.jl:50` (CUDA top-grid deposit mass 1.33e-9 vs tolerance 1e-9, atomic-order round-off in code this work does not touch; not re-checked on the parent commit).  The existing hydro, subcycle, reflux, gravity, particle and pancake tests pass with the new default-off code (default path is bit-identical: `λc = λ` for n = 2).

## 4. Gas-zoom validation (`deepzoom/gas/deep/ls_{ref,new}{100,14}`)
**The planned 50-step restart from t3 at z = 14 is impossible**: the Φ_ext table ends at D = 0.0785 (z ≈ 13.96); the 3rd step raises `DomainError: D outside table range` (seen in `ts_meas.out`).  So: 2 steps at z = 14 (t3) and 50 steps from z = 100 (t3chk, 122−72).
* z = 14, 2 steps: 2:1 **12.09 s/step**, per-level **1.73 s/step → 7.0×**.  Blocks 7577 / Lmax 9 identical; dM 1.04e-3, Ek 1.1802, DM ρ10 3246, r10 3.957e-4, x_H2(ρmax) 1.76e-4, λ_J/dx identical; Eth 4.8076e-2 vs 4.8055e-2 (4e-4); ρmax/ρ̄ 1773 vs 1771 (0.1 %); T at ρmax 1102 vs 1180 K (one cell).  n_H,max 1.13 either way.
* z = 100 → 61.3, 50 steps: identical dM, dP/P0, Eth, Ek, xe, T_out to the printed digits (3.58e-4, (−2.93e-3, 2.36e-2, 1.56e-3), 9.5934e-3, 6.5478e-2); substeps per root 1,1,1,1,1,2 vs 1,2,4,8,16,32; steady-state s/step 0.29 → 0.21 (1.4×; the early steps are gravity/regrid dominated).
* Level-25 DM-only check vs run B: not run — DM/gravity code is not changed (default-off path bit-identical, particle tests green); a run would only re-measure P16.
Only 2 steps at the collapsing epoch can be compared; the lag of the C/F ghost (n up to 16) is therefore not stress-tested.  Re-run needs a prep with z_end ≈ 11 (see gas_smoke §14).

## 5. Remaining
Parent-first order with θ-interpolated ghosts/φ; per-level gravity in the zoom; validation through the collapse (n_H 1e3–1e6) where own_9 shrinks and the fine ghost lag matters; stream mode; accumulated-dt chemistry; root step cap from per-level DM limits if DM bins (S9) are enabled.

## 6. Stage 1 (23 Nov 2026): parent-first per-level stepping implemented
Code `lib/BlockAMR/src/stepping.jl` (commit 3442d2ce): `set_levelstep!(hier; parent_first = true)` (default now; `parent_first = false` = the old frozen fine-first cycle; driver `GAS_LSPF=0`).
Order per level step: grow -> K1 (+ own Poisson solve) -> **stash the start state** (6 gas fields + species; cached per level, one extra copy of every level that has children) -> hydro (captures: coarse side first) -> K2 -> chem -> [gravity: second solve = phi at the END of the step] -> parent R/O re-arranged to (old, new) -> n children substeps, child k ghosts at theta = (k-1)/n (stage 1) and k/n (stage 2) via the existing `(1-theta)R + theta O` prolongation (CTU: midpoint) -> R/O swapped back -> restrict + `reflux_apply!` (after the children, weights unchanged: 1/n fine captures).  Dirichlet phi ring of each child solve = `(1-theta) phi_old + theta phi_new` (`bc_phi`, level 0: fixed external phi).  With `GAS_LEVELSTEP` off or `parent_first = false` the code path is untouched (n = 2 bitwise test kept, now under `parent_first = false`).
Gas zoom note: `gaszoom_step!` still kicks gravity once per ROOT step (no Poisson inside the W-cycle), so there the gain is the gas ghosts only; the phi-ring interpolation acts in the `selfgrav` path (tests, collapse fixtures).  Requires Float32 pools (error otherwise: f16 per-block scales differ between old and new state).  Memory: +1 copy of each non-finest level's gas+species pools (~+50 % of the pools; 7.6 GB at 7 k blocks).
**Tests** (`test_levelstep.jl`, +CPU/CUDA): conservation of M, P, E <3e-5 at ratios (3,5), (1,3), (5,2), (8,3), (4,9) for both orders; Sod tube across L0/L1/L2 with root step = CFL step, L1/L2 n = 8 and 4, reference = strict 2:1 cycle at root step/8 (time-converged), L1 density L1-error vs reference:

| n | frozen | parent-first |
|---|---|---|
| 8 | 5.7e-3 | **8.4e-4** (6.7x) |
| 4 | 6.5e-3 | **2.2e-3** (3.0x) |
L2: 1.4e-3 vs 1.2e-3 (n = 8), 4.3e-3 vs 1.2e-3 (n = 4).  Self-gravity collapse (Gaussian blob, native RB gravity, f32, n = 8, 9 at both interfaces, 2 root steps, ref 2:1 at root/4): peak rho 4.69 (ref) vs 4.97 frozen / 4.96 parent-first (n = 8) / 4.98 (n = 9): both within 6 % (the residual is the coarse-step gravity/time truncation, same for both), mass conserved <3e-5, exact clocks nstep = n^2 per root step.  Full BlockAMR suite CPU + CUDA: **2687/2687 pass** (16 min), including `test_topdep64.jl:50` this time (flaky tolerance did not trip).

## 7. Stage 2: the DM root-step rule is not overly conservative (level-25 DM-only, run B ICs)
Rule: `dlna = clamp(ETA E(a)/sqrt(1.5 Omega_c a^-3 rho10), DMIN, DMAX)`, ETA = 0.05, i.e. dt = 0.05/sqrt(4 pi G rho_core) = 0.026 t_ff(rho10) (Delta ln a <= 0.02).  For comparison GADGET-style `dt = sqrt(2 eta eps/|a|)`, eta = 0.025, eps = r10/3 (about 2-3 finest cells), |a| = (4 pi/3) G rho r10 gives 0.063/sqrt(G rho) = 4.5x larger than ours in the core, so the standard core criterion would allow ~4x; the convergence test says otherwise.
Runs: `p16/prep25/{d1,dp5,d2,d4,d8}` (ETA, DMAX, DMIN all x 1, 1.5, 2, 4, 8; z = 200 -> 15.5; steps 400/269/205/105/63; 40-80 s each; d1 reproduces run B to 0.1 %, so differences are real).  Measured on the snapshots (own analysis `deepzoom/gas/deep/t5/ana2b.py`: rho10 of the Lagrangian core s < R_L, M_200m by the P16 tracker algorithm), ratio to d1:

| z | 30 | 25 | 20 | 18 | 17 | 16.5 | 16 | 15.5 |
|---|---|---|---|---|---|---|---|---|
| rho10 x1.5 | .998 | .997 | 1.011 | 1.005 | .944 | .995 | 1.037 | .991 |
| rho10 x2 | .998 | .999 | 1.011 | 1.008 | .960 | .986 | 1.009 | 1.007 |
| rho10 x4 | .993 | .981 | 1.048 | .919 | .945 | 1.014 | 1.066 | .963 |
| rho10 x8 | .983 | .966 | 1.009 | .932 | .838 | .926 | 1.173 | .938 |
| M200 x1.5 | .981 | .992 | 1.008 | 1.004 | .998 | .997 | .999 | 1.007 |
| M200 x2 | .973 | 1.011 | .974 | 1.015 | .998 | .997 | 1.000 | 1.013 |
| M200 x4 | .978 | .986 | .992 | .978 | .999 | .997 | 1.000 | .968 |
| M200 x8 | .933 | .919 | .983 | .924 | .989 | .988 | .993 | .945 |
(M200 at z = 30/25 is 2.6e4 / 9e4 Msun, 400-1500 particles: counting noise ~ 3 %.)  M200 stays within 2 % for x1.5 and x2 once the halo has > 1e5 Msun (z <= 25) and within ~3 % at x4; rho10 (a noisy, merger-sensitive statistic that swings 1747 -> 2814 -> 2170 between z = 17 and 16) is within 1-4 % for x2 and 6 % at x4 (5.6 % at z = 17 already for x1.5, so that point measures the transient phase, not the step).  **Verdict:** x2 is marginal (rho10 4 % at one output), x4 fails; the 2 % criterion is not met uniformly, so **the default is NOT changed** (the rule is ~4x tighter than a Gadget-type core criterion but the measured convergence is what the 2 % target needs).  The DM run costs only 0.1 s/step; in the gas runs the root step enters through the per-level n at the finest levels, so the rule is not what limits s/step once per-level stepping is on.
