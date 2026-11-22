# Gas smoke test: first-star readiness of the deep-zoom pipeline (3σ, 1.07e6 M☉ target, z = 200 → 21)

Script `lib/ZoomLPT/scripts/gas/run_gas.jl` (level-25 P16 prep, `prep25`). Data `/zpool/nvme/data/tabel_scratch/deepzoom/gas/{r1 (f32 main), r2 (f16), r3 (no Jeans), t1–t3 (debug)}`. About 0.6 GPU-h in total.
Setup: CDM particles carry f_c = 0.8415 of the mass; the baryons live on the BlockAMR hierarchy (nsp = 3: HII, H2, HD; full ChemistryKernels D network, `:full_u16`); `GasZoom` stepping with the tiers, table Φ_ext, lattice hole, shell and frame force, tier static refinement, DM refinement (NDYN = 3, Lmax = 7), and the Jeans criterion (16 cells, only above 30 ρ̄_b).

## 1. Audit

| component | status | gap |
|---|---|---|
| two-fluid ICs at z = 200 | **partial.** v_bc = (4.67, −0.85, −7.88) km/s, |v_bc| = 9.2, from the P7b level-20 field, is injected as a uniform stream. T_b and x_e come from CLASS. | **No resolved 4-species IC on the tier layout.** The topgrid particle deposit is too noisy to seed δ_b (±40 % cell to cell), so the gas starts uniform with v_pec = 0. Baryons catch up with the CDM by gravity (lag ~6 % at z = 20), and the sub-Silk δ_b/δ_c and the gas peculiar velocity are missing. Needs a DeepDisp pass for δ_b, θ_b, θ_γ on the tiers (1–2 GPU-h plus MUSIC2), or a cheaper δ_b = T(k)δ_c prescription. |
| gas + HybridZoom (tiers, table Φ_ext, hole, shell, frame) | **runs end to end for the first time** (230 steps, no NaN). Hole: f_c lattice + full-weight shell; gas background −f_b·W. `GasZoom` now regrids through `_do_regrid!` (tier static refinement, fine subset, Jeans). | Whether the baryons beyond the taper should feed the shell with full weight (used here) or f_c is not settled; it needs a growth check against run B's DM collapse time. The dynamic frame, the stream path and the time bins are NOT supported by `gaszoom_step!` (table frame only). |
| gas BCs at the zoom boundary | **inconsistent with the table.** Uniform outside gas with a table-driven frame gives an unbalanced force: 0.5 km/s per step outside R_T, against 0.01 inside (`t2`). | Workaround used: an outer buffer (new `set_gas_reset!`), gas beyond R_T held at the unperturbed outside state. The proper fix is an outside state that follows the table's displacement field (ρ, v) at the boundary, ~2 d. |
| DM global KDK × gas W-cycle | **works.** Global KDK plus gas W-cycle in `gaszoom_step!`. Gas mass drift 4.4e-4, total gas momentum change 1.2 % of the stream momentum by z = 22, both from the open boundaries and real forces. Step: min(P16 ETA rule, hydro CFL, 0.01). | No time bins for the DM; the cost is set by the finest gas level (see below). |
| H2 chemistry + cooling | **works.** Full network incl. 3-body H2. x_H2 grows 1e-8 → 1.5e-4 in the halo (ρ = 620 ρ̄, 1900 K) by z = 22. | The H2 IC (1e-8) is a placeholder; the f_H2(z = 200) from a recombination code is not wired. |
| HD | **wired (this work), tested** (`test_chem.jl`, cpu + cuda, vs a direct solve). x_HD 1e-14 → 1e-8 in the halo. | No flux correction of sp[3] at coarse/fine boundaries (reflux handles sp[1], sp[2] only); the outside track does not evolve HD; f32 `:full_f32` mode is H2-only. |
| 3-body H2 / high-density physics | in the network. Not reached (n ≤ 1.5 cm⁻³ here). | No opacity/CIA/optically-thick H2 cooling, no sink or collapse-stop; unverified above n ~ 1e5 (the older CICASS runs reached 3e5 on the Omukai track). |
| Jeans refinement × tier static refinement | **wired through `GasZoom`.** The hierarchy with and without Jeans is identical to 2 blocks at z = 22 (110 452 vs 110 454): **the criterion never became the limiting one.** At the densest cell λ_J ≈ 330 cells of level 7. It triggers at n ≳ 15 cm⁻³ at T ≈ 200 K (z ≈ 20). | Not exercised. The Lcap = lstat + NDYN cap must be raised for it to add levels. |
| precision (f64 deposits, f16 gas) | f32 gas: clean. **f16 gas diverges**: ρ_max = 3e4 ρ̄ at T = 4 K at z = 21.8 (f32: 620 ρ̄ at 1900 K), `r2`. | The f16 gas storage needs the CICASS Ge/D windowing and the CMB-floor fix before use here; as is, f16 is not usable. Float64 deposits OK (unchanged). |
| streaming (`:stream`) + gas | **not supported** (`chem_level!` raises `_st_unsupported`; `gaszoom_step!` has no streamed path). | Needed: the gas pool is what overflows memory (below). Large (2–4 weeks). |
| movie / tracker for gas | movie taps (gas moments) exist in `zoommovie.jl`; **not wired** into `GasZoom`; the halo tracker was not run. | ~2 d. |

## 2. HD
Wired (about 60 lines): `chem_level!` now takes `nsp = 3` (HDI as a third u16 species) and calls the existing `solve_chem_device_u16!(…; deuterium = true)`; the gas BC and `set_level0_gas!` carry sp[3]; `GasOutside.X_HD`. `nsp = 2` hierarchies are bit-for-bit the old path. Test: `test_chem.jl` "HD (nsp = 3) matches a direct deuterium solve" passes on cpu and cuda; 174 assertions pass in test_gas_drag, test_tiers, test_chem and the Jeans test (the 4 errors in my wrapper are a missing `set_ic!` helper from an earlier file, not regressions).

## 3. Smoke test (f32, `r1`)
z = 200 → 21: 235 steps (OOM at z ≈ 21 under a 40 GiB limit).
* **No NaNs.** Level-0 mass drift 4.4e-4; |ΔP|/|P0| 1.2 %.
* **T_out** within +0.4 % (z = 180) to +1.2 % (z = 22) of CLASS; **x_e** +0.5 % (z = 180) to +4.4 % (z = 22), the known H-only Peebles excess. **v_bc** follows 1/a (9.2 → 1.05 km/s at z = 22) by construction; the Compton drag is OFF (Γ/H ≈ 0.001 at z = 200 in the code's units; no photon-velocity table for this target).
* **Halo gas** at z = 22: T(ρ_max) 1900 K at 620 ρ̄ (n_H ≈ 1.5 cm⁻³), x_H2 1.5e-4, x_HD ~1e-8 (density-weighted above 30 ρ̄: x_H2 6e-5, x_HD 1e-8).
* **Refinement:** levels 0–7, 110 452 blocks at z = 22 (62 k at z = 24, 17 k at z > 76). The deep levels are DM-driven, not Jeans-driven (r3).
* **Cost:** 0.37 s/step at 17 k blocks; 1.6 s at 25 k (z = 29); 6.3 s at 62 k (z = 24); 13 s at 110 k (z = 22). The P16-B DM-only run is 0.1 s/step at 32 k blocks. Initialisation 2.5 min.
* **Memory:** OOM at 40 GiB at z ≈ 21 (f32 and f16). The gas pools (ng = 3, B = 8: 5.4× ghost overhead, nsp = 3, rk2 double buffers) cost ~0.27 MB per block; ≤ level 4 holds 108 k blocks.
* Not done: the 16-cell Jeans levels, the energy budget beyond Eth/Ek, a growth check of the DM halo against the P16 crossing (z = 15.9).

## 4. Verdict: NOT ready for a first-star run (the pipeline runs; the physics set-up and the memory do not yet reach n ~ 1e8)
Ordered work:
1. **Memory/cost of the gas hierarchy** (blocker; 3–5 d): B = 16 or ng = 2, the f16 fix, an `:stream`-capable gas W-cycle, or a coarser static refinement for gas than for DM. Without it z = 21 is the ceiling.
2. **Outside-gas consistency with the table** (2 d) to replace the reset buffer.
3. **Two-fluid ICs on the tiers** (δ_b, v_b from DeepDisp or a transfer-function ratio; 2–3 d + 1–2 GPU-h), then a growth/gas-fraction check against run B and v_bc = 0.
4. **Jeans-limited levels** (1–2 d): raise Lcap, run through z ≈ 20 (n ≥ 15 cm⁻³), check λ_J ≥ 16 dx.
5. **High-density chemistry** (1–2 weeks): H2 opacity and CIA, HD/H2 3-body validation to 1e8, a sink/stop, an f16-or-f32 decision.
6. Gas movie/tracker; HD reflux; the Compton drag with a photon-velocity table (2–3 d).

---
# Update (branch blockamr-stream): memory/cost fix, LPT-consistent outer gas, two-fluid ICs; level-25 rerun z = 200 -> 17.9

Driver `lib/ZoomLPT/scripts/gas/run_gas.jl` (env: `GAS_B` 16, `GAS_NDYN`, `GAS_IC` lpt|uniform, `GAS_OUTER` lpt|uniform, `GAS_DMGAS` 0, `GAS_T` Float32). Data `deepzoom/gas/{g5 (final), g1, g2, g4(corrupt, see 2.), sB16*, h16, mB16m}`. About 2.1 GPU-h in total.

## 1. Memory and cost (commit ce9ebc2e + driver)
* **Root cause of the OOM.** The DM refinement criterion tests the TOTAL matter density, i.e. CIC DM + the gas density (f_b = 0.16 everywhere, more in infall). The two-fluid zoom therefore refined levels 1-4 8-30x beyond the DM-only run (run B at z = 20: live blocks [13824, 631, 943, 1761, 3817, 6120, 1475] at B = 8; gas run at z = 22: [13824, 4877, 12712, 31116, 43264, 3829, ...]). New policy knob `dm_gas_weight` (default 1 = unchanged); the gas run sets 0 (a test in `test_regrid.jl`): the hierarchy is the DM/tier one, the Jeans criterion adds gas levels. Same block counts as run B (3.9k B = 16 blocks vs 24.9k with the gas in the criterion, z = 21).
* **B = 16** (ng = 3 is required by `:fd4amr`, ng = 2 refuses): 2.6x slot overhead instead of 5.4x; 2x fewer ghost cells per active cell; 0.19 s/step vs 0.37 at z = 200. `zoom_r` clip (policy) keeps the level-1 block corners inside Phi_ext validity (hole.rl), which B = 16 otherwise violates at z = 24 (error in `hybrid_compute_accel!`).
* **Result** (f32, B = 16, DM-only hierarchy): z = 200 -> 21 in 255 s, 3.9k blocks, 9.4 GiB (was OOM at 40 GiB at z ~ 21, 110k blocks, 13 s/step). With 6 levels beyond lstat (GAS_NDYN = 5, Lmax 9): z = 200 -> 17.9 in 18 min, **peak 16.2 GiB** at 10.3k blocks (target 44 GiB). s/step: 0.19 (z = 200), 0.5 (z = 40), 2.3 (z = 24), 5.7 (z = 20), 19 (z = 18), 31 (z = 17.9): the W-cycle makes level l take 2^l substeps, so the cost is set by the 0.7-1.5M-cell levels 8-9 (the DM-only run is 0.1 s/step).
* `:stream` with gas was NOT needed (still unsupported). `:managed` (unified memory) works but is 5-6x slower per step (9-14 s at z = 28-26; `mB16m`), so it is not a fallback.
* **f16 rule: the two-fluid gas is f32** (driver refuses `GAS_T=Float16` unless `GAS_F16_OK=1`). With the new hierarchy f16 no longer diverges, but still makes unphysical cold cells: at z = 20 level 7 (rho = 5e4 rho_b) T = 7.3 K, level 6 T = 88 K against T_CMB = 57 K (f32: 379 K); the CMB floor does not act on the f16 Ge. Not diagnosed further (needs the CICASS Ge windowing); the saving would be ~25 % of the per-slot bytes only.

## 2. Outer gas consistent with the table (commit aa4326f2, 3aa29aa7)
* **Finding.** The 0.5 km/s/step "unbalanced force" outside R_T is exactly the frame kick (|g_f| x kick): Phi_ext is evaluated only within the particle / refined-union radius, so the outer gas gets the fictitious force but not the table's external force. The old uniform-state reset hid this by overwriting the gas with a state that is wrong by the full LPT flow (8 km/s rms in the R_T band at z = 200).
* **Fix.** The buffer (r > R_T) now takes the table's own LPT state every step: rho = f_b / det(I + ds/dq), v = v_stream + p/L from the shell (s = sum W_o psi_o, p = a^3 E sum dW_o/da psi_o, new `ZoomSpec.shell_pw`), via value-weighted CIC of the orders at the Lagrangian lattice (the shell lattice has the topgrid spacing, where a CIC mass deposit is resonant: error ~ delta). The reset acts on **every level** (refined blocks reach beyond R_T) with the true level-l cell index; a first version used `:gi0` (= origin >> l) and overwrote the halo (run g4: no gas collapse, discarded; the unit test now has a child where the two differ).
* **Tests** (`test_gas_outer.jl`, 15 assertions, cpu): linear mode rho = f_b (1 - D A k cos kx) and v ~ p/L to 3 % of the amplitude for lattice spacing h/2 and = h (the real shell); uniform mode gives rho = f_b exactly and uniform v; reset only beyond r_reset; refined children. Not tested: a hydro evolution across the boundary (the reset is a Dirichlet buffer).
* **Residual** (diagnostic `buffer mismatch`, evolved gas vs target before the reset): in the band just outside r_reset the evolved gas differs from the target by 0.017 km/s rms at z = 18 (was 4.7-12 km/s with the noisy deposit target and the level-0-only reset); just inside by 7 km/s rms (that is the gas-DM physics at the edge of the halo infall, not a boundary error). Whole-box gas mass drift +8.5e-4 at z = 18 (+5e-4 before).

## 3. Two-fluid ICs on the tier layout (commit 143b2b0f)
* `TwoFluid.gas_ics_fields`: ratio-CIC (no mass-deposit noise at tier interfaces) of the CDM particle + shell displacement and momentum onto the 192^3 top grid; delta_c = -div s (FD4); delta_b = delta_c + F^-1[(d_b/d_cdm - 1) delta_c], v_b = F^-1[(t_b/t_cdm) v_c] with the CLASS (Newtonian) ratios at z = 200; + the uniform v_bc = (4.67, -0.85, -7.88) km/s (|v_bc| = 9.201 logged). Test: `test_gas_ics.jl` (5 assertions). Outside r < R_T - 3 dx the LPT outer state is used (same function as the buffer).
* **Validation at z = 200** (301k interior cells): rms delta_c = 5.6e-2, rms delta_b = 2.85e-2: **delta_b/delta_c = 0.505** (CLASS d_b/d_cdm at k = 20/100/300 h/Mpc: 0.512/0.506/0.462), correlation 0.99955; rms v_c = 5.17 km/s, rms(v_b - v_c) = 0.566 km/s = **0.109 v_c** (CLASS t_b/t_cdm - 1: -0.110/-0.126/-0.247 at the same k). The uniform-gas start had delta_b = 0 (a 100 % error in the sub-Silk part).
* **Linear growth** (rms of delta_b on the level-0 composite, r < R_T/2, divided by the value at z = 200, against the linear D(a)/D(a0) of the CDM): ratio 0.99 (z = 198), 1.07 (180), 1.20 (149), 1.47 (100), 1.79 (60), 2.15 (40), then nonlinear 2.6 (30), 3.2 (24), 4.4 (20), 5.7 (18). The first steps match D (x1.017 vs 1.017); the baryons catch up (1/0.505 = 1.98) by z ~ 50. Not done: the T_b fluctuation (adiabatic, ~delta_b/3), a gas H2 IC from a recombination code.

## 4. Level-25 run (g5; NDYN = 5, B = 16, f32; z = 200 -> 17.9, 310 steps, 18 min)
| z | steps | s/step | blocks | Lmax | rho_max/rho_b | note |
|---|---|---|---|---|---|---|
| 100 | 72 | 0.19 | 2128 | 4 | - | |
| 40 | 165 | 0.48 | 2264 | 6 | - | |
| 24 | 220 | 2.3 | 3755 | 8 | 98 | |
| 20 | 259 | 5.7 | 5911 | 9 (cap) | 8.0e6 | |
| 18 | 307 | 19 | 9854 | 9 (cap) | 2.7e7 | T(rho_max) 97 K, x_H2 3.3e-3 |
* **Budgets.** Gas mass (level-0 leaves) +1e-4 (z = 100), +4.7e-4 (40), +6.7e-4 (24), +8.5e-4 (18). Momentum |dP|/|P0| = 2.8 % at z = 18 (component-wise (-3.7e-2, +0.18, +1.5e-2) of the small components), the old run 1.2 % at z = 22; E_th 8.6e-3 -> 1.84e-2, E_kin 5.5e-2 -> 0.48 (infall; no closed energy budget with gravity and open boundaries, only the two parts are tracked).
* **T, x_e (outside track)** vs CLASS: T +0.5 % (z = 100), +1.0 % (40), +1.2 % (18); x_e +2.2 %, +3.7 %, +4.5 % (the known H-only Peebles excess). v_bc follows 1/a by construction (Compton drag still OFF).
* **Halo chemistry** (z = 18, finest levels): level 9 rho_max = 2.7e7 rho_b (n_H ~ 3e4 cm^-3), T 97 K, x_H2(rho_max) 3.3e-3 (density-weighted over the level 1.6e-3, x_HD 7e-6); level 8 4.0e6 rho_b, T 176 K, x_H2 1.6e-3. The gas cools to ~100 K well below the virial 1500-2000 K reached at z = 22 (H2 + HD).
* **Jeans refinement** is exercised from z ~ 24 (first cells above the 30 rho_b floor, rho_max 98 rho_b at z = 24); whether it adds levels beyond the DM criterion was not isolated (no no-Jeans control in this setup). min lambda_J/dx over the leaf cells above the floor (z = 18): L4 15.7, L5 14.9, L6 22.4, L7 15.0 (criterion 16, regrid every 4 steps, so ~7 % below); **L8 1.2 and L9 0.6: the Lcap = lstat + NDYN = 9 level is under-resolved (the cap level is reached at z ~ 20 and the gas keeps collapsing)**; L1-L3 show isolated near-floor cells (rho 31-253 rho_b) with 3-12 dx that were not refined (not investigated; zoom_r clip or the flag lag are candidates). A first-star run needs a much higher Lcap and the W-cycle cost (19 s/step at 10 levels) will then dominate.
* **DM halo vs P16 run B** (rho10 of the tier-0 core): z = 22.4: 52 (B: 164 at 22.5); 21.4: 103 (B 338 at 21.05); 20.0: 230 (B 378); 19.0: 419 (B 470 at 18.84); 18.0: 447 (B 829). The gas run lags run B by about 1 in z early (collapse delayed; the CDM sees the baryons smooth, growth index 0.92 for f_b = 0.16, plus the lower DM mass), catches up to within 10 % at z = 19, then rho10 stalls near 440 while B keeps contracting (r10 saturation at the particle resolution of the 5-level hierarchy was not examined). No test separates the physical delay from a numerical one.
* Cost per step as above; initialisation 2.5-3.5 min (host-side tier setup + the new IC fields ~20 s).

## 5. Verdict and next steps
The memory blocker is removed (16 GiB at z = 18 instead of > 40), the outer gas and the two-fluid ICs are consistent with the table, and Jeans refinement works at L4-L7. Remaining for a first-star run: (1) raise Lcap and make the gas W-cycle cheaper (the finest 2-3 levels take > 80 % of the step; no gas time bins, no `:stream`); (2) the f16 gas (cold-cell floor); (3) check the DM lag vs run B (e.g. DM-only with f_c-scaled masses in the same code as a control); (4) the L1-L3 unrefined Jeans cells; (5) evaluate Phi_ext in the buffer so the evolved gas near r_reset sees the table force; (6) high-density chemistry (items 5-6 of section 4 above). Tests: the new `test_gas_outer.jl`, `test_regrid.jl` (dm_gas_weight), `ZoomLPT/test_gas_ics.jl`; full BlockAMR suite (cpu + cuda, one run at the end): 2284 pass, 1 fail: `TOPDEP64: Float64-accumulated top-grid deposit`, `e64 < 1e-7` evaluated 1.28e-7 in the suite; the test passes 6/6 alone (twice, same GPU) and the deposit path is untouched by this work, so it is a marginal tolerance of an order-dependent atomic sum, not a regression (not investigated further).

---
# DM-halo lag vs run B: diagnosis (branch blockamr-stream; z = 200 -> 20-26, level 25, NDYN = 3, B = 16, f32; data `deepzoom/gas/diag/`, ~1 GPU-h)

Driver knobs added (`run_gas.jl`): `GAS_FB` (override f_b), `GAS_VBC` (v_bc scale), `GAS_FOLLOW`/`GAS_BOOST` (delta_b = BOOST delta_c, v_b = BOOST v_c), `GAS_T0`/`GAS_TCMBFLOOR` (cold gas), `GAS_ICAMP` (fix 1), `GAS_ICDECONV`; step-0 BOOKKEEPING lines; CORE CONC line (gas vs DM mass inside r10 / 3 r10). Table below: DM core rho10 (tier-0 rms-radius density) at fixed z, comparison script `diag/cmp.py`.

| z | B (DM only) | g5 (NDYN 5) | (a) v_bc = 0 | (c) f_b = 1e-4 | (b) gas follows DM, cold, v_bc = 0 | (b3) as (b), delta_b, v_b x 1.3 | ICAMP (fix 1) | ICAMP + deconv |
|---|---|---|---|---|---|---|---|---|
| 40 | 4.15 | 3.81 | 3.93 | 4.40 | 4.19 | 4.43 | 4.31 | 4.34 |
| 30 | 12.6 | 8.5 | 9.3 | 12.6 | 11.1 | 13.0 | 11.0 | 11.2 |
| 26 | 34.9 | 14.9 | 17.7 | 34.8 | 23.4 | 37.6 | 22.2 | 22.7 |
| 24 | 75.7 | 30.7 | 38.8 | 78.2 | - | - | 48.0 | 49.9 |
| 22 | 220 | 67 | 102 | 231 | - | - | 149 | 156 |
| 21 | 352 | 126 | 172 | 347 | - | - | 289 | - |
| 20 | 376 | 230 | 293 | 387 | - | - | 417 | - |

## Bookkeeping at step 0 (all consistent)
* Top grid (r < R_T/2): mean DM deposit 0.8797 + gas 0.1622 = total 1.0419, equal to run B's DM-only deposit (1.0418; f_b = 1e-4 control: 1.04177 = rho_dm/f_c); cell-to-cell corr(total, B-equivalent) = 0.9999. Hole removes the f_c lattice + full-weight shell, gas background is -f_b W: the topgrid source in r < R_T/2 has mean -1.0 (the -1 background of the isolated solve) and rms 1.4e-3 on the control. Table Phi_ext + frame are built for TOTAL matter (shell weight 1, tf_inside = CLASS delta_m); tier masses carry f_c V (the control (c) reproduces B to 0.3 % at z = 26-30 and 3 % at z = 20-22, so the 1 - f_b scaling, hole, frame (table vs B's dynamic frame) and NDYN 3 vs 2 are fine).

## Findings
1. **Bug (IC amplitude, fixed).** The MUSIC ICs (`tf_inside` = CLASS delta_m) are the TOTAL-matter field, but the two-fluid start used them as the CDM field and put delta_b = 0.5 delta_c on top: total matter at z = 200 was f_c + f_b R_d = 0.9217 (8 %) too low (velocity 2 %). Fix `TwoFluid.cdm_split_amplitudes` + `GAS_ICAMP=1`: CDM displacement x 1.0849, velocity x 1.0203. Test `test_gas_ics.jl` (total matter conserved). rho10 at z = 26: 14.9 -> 22.2 (B 34.9), z = 21: 126 -> 289 (B 352), z = 20: 230 -> 417 (B 376).
2. **Remaining lag is numerical (gas IC resolution), not physical.** Control (b) (delta_b = delta_c, v_b = v_c, 5 K gas, no pressure, no stream, total matter identical to B) still lags B by 33 % at z = 26 and has the same lag as the full-physics ICAMP run (23.4 vs 22.2): baryon pressure/smoothing/streaming account for only ~5 % (ICAMP vs (b)) and v_bc = 0 gives +19 % at z = 26 (a vs g5; NDYN 5 -> 3 is a confounder) so the stream is the main physical piece (+ pressure small, as expected at 1e6 Msun). Scaling the gas IC fields by 1.3 ((b3), z = 30/28/26: 13.0/16.6/37.6 vs B 12.6/16.5/34.9) restores B, so the gas IC carries ~25-30 % too little amplitude at the core scale (R_L = 0.0126 = 1.6 top cells, k ~ 100-400 h/Mpc): the gas fields exist only on the 192^3 top grid (h = 0.0078; ratio-CIC + FD4 + prolongation to the finer levels), while the DM particles carry the structure down to 4.9e-4. At z = 26-30 the gas mass inside r10 equals the DM mass x 1.08-1.15 (CORE CONC): gas has caught up, the deficit is early (z > 40).
3. A Fourier deconvolution of the top-grid CIC + FD4 response (`topgrid_deconvolve`, `GAS_ICDECONV=1`, tested on a k h = 1.2 mode) is NOT enough (+2 %): the loss is in the sampling/prolongation of the top-grid field onto levels 1-4, not only in the estimator. It is off by default.
4. Physical part: the lag expected from baryon smoothing + streaming + pressure is O(5-20 %) in rho10 (z = 26), the rest of the 57 % at z = 26 (g5) is the two numerical items above. B overestimates growth physically (its all-matter ODE law deviates from CLASS delta_m by 30 % at z = 15, prepare log), so exact agreement with B is NOT the goal.

## Status / next
Done: fix 1 + test + knobs (committed, not pushed). NOT done: the DM core within 10 % of B (now -36 % at z = 26, -18 % at z = 21, within +11 % at z = 20; g5 was -57 / -64 / -39 %). Needed: **gas ICs per refined level** (ratio-CIC/FD4 of the particle fields on tier sub-boxes at h_l = h_top/2^l for l = 1..4, written into the level cells + restricted), ~1-2 d; then rerun g5 and compare with (b3)-like boost = 1 as the target. `GAS_BOOST = 1.3` in follow mode is the test that the target is reachable.
