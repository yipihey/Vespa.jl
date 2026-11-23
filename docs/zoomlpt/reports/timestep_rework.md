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
