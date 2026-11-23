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

---
# Species-resolved ICs from CLASS (branch blockamr-stream; z = 200 -> 20-21, level 25, B = 16, f32, NDYN = 2; data `deepzoom/gas/species/`, ~2.3 GPU-h incl. the suites)

Replaces `TwoFluid.cdm_split_amplitudes` (CDM = total matter x 1.085 / 1.020) and the top-grid CLASS-ratio gas (`gas_ics_fields`) by the CLASS species themselves, per level.  Both legacy paths stay selectable (`GAS_IC=lpt`, `GAS_ICAMP=1`); the default is `GAS_IC=species`.

## 1. Pipeline
* **Kernels** (`ZoomLPT.Species`, `src/species.jl`): six sign-definite species at z_start from the P13 CLASS run (`LinTransfer`, N-body gauge: sync-gauge densities, theta_c = -calH d delta_c/dln a, theta_b = theta_b(sync) + theta_c): `dc, db, dm = f_c dc + f_b db` and `Gc, Gb, Gm = -theta_x` (velocity potentials, v = (c/h) psi[G]).  T_X(k) = (2 pi)^(-3/2) sqrt(2 pi^2/k^3 A_s (k h/k_piv)^(n_s-1)) X(k) straight from CLASS' A_s = 2.1064e-9, no sigma_8 matching.  **This reproduces MUSIC's `tf1.bin` of the P13 delta_m route to 6e-6 at every k (1e-3 ... 5e3 h/Mpc)**: the P13 tables were already A_s-exact (the "4-6 % low" statement is about MUSIC's *internal* CLASS route, d_tot, which no P13+ field uses), so the species fields share the amplitude of the outside table / frame / run B exactly; the new delta_m hierarchy equals the P16 MUSIC density to 3-4e-5 (f32 device convolution) with slope 0.99999 on levels 21/23/25.
* **One noise, six transfers** (`DeepDisp.music_conv(...; tabs = ...)`, `music_conv_fields(...; tabs)`): PANPHASIA on the device (`lib/Panphasia`), one noise upload + one forward FFT per level, then one multiplier / inverse FFT / splice per table (any number of tables; the P17 two-table path is the default `tf1/tf2`).  6 species x levels 9..25 (296^3 patches): 67 s.
* **DeepDisp** (`deepdisp_provider_ka`, f32) of every species field (dc, db, dm, Gc, Gb, Gm: 13 s per chain after warm-up), `scripts/species/species_ics.jl`:
  * CDM particles in correction form on the SAME particle set / order as `ics.h5`: x = x_old + (psi[dc] - psi[dm]), p = p_old + (a0 c/h/100)(psi[Gc] - psi[Gm]) (exact linear difference; the old 2LPT part and the old frame convention stay).  rms(x_new - x_old) = 8.3 % of the rms displacement, rms(p_new - p_old) = 1.8 % of rms p.
  * Gas on EVERY refined level: crops of the MUSIC level lattices 21..25 (= AMR levels 0..4, identical cell sizes) of the Zel'dovich Eulerian density 1/det(I + d psi/dq) - 1, of the displacement psi (baryons relative to the CDM mean, so the baryon-CDM displacement offset d_b is IN the field), and of the velocities v_c, v_b [km/s].  `run_gas.jl` solves x = q + s(q) per cell (fixed point), samples the crop of the cell's own level (cubic Lagrange; coarser level as fallback) and writes D, v into the live blocks with `BlockAMR.set_species_gas!` (new: per-level write + conservative restriction back to the parents).
* **Outside table and frame**: total matter dm with the same kernels = the P16 table/frame, unchanged (the checks above show the amplitude is the same).

## 2. Validation at z = 200 (`ratio_validation.csv`, `species_ics.log`)
Mode-matched ratio of two hierarchies from the same noise per level (Hann-windowed 192^3 interior, 10 shells; the CLASS value is the |dc|^2-weighted shell average = the exact comparator):

| MUSIC level | k range [h/Mpc] | max |db/dc meas/CLASS - 1| | max |Gb/Gc (= theta_b/theta_c) meas/CLASS - 1| |
|---|---|---|---|
| 15-22 | 0.4 ... 360 | <= 1e-4 | <= 1.6e-4 |
| 23 | 112 ... 725 | 4.4e-4 | 1.0e-3 |
| 24 | 223 ... 1450 | 4.1e-3 | 1.6e-2 |
| 25 | 446 ... 2900 | 1.1e-2 | 2.7e-2 |
| 9-14 (coarse levels, small windows, steep BAO-scale ratio) | 7e-3 ... 1.4 | 1e-3 ... 6.7e-2 | 3e-4 ... 1.3e-2 |
The levels 24-25 numbers are the estimator (window leakage from the large-ratio low-k shells into shells where the ratio has fallen to 0.01-0.05: the top bin of level 25 is at k = 2900 with db/dc = 0.03), not the fields (the kernels are the CLASS tables).  Inside the physically relevant range (k <= 1000) all levels are within 1.6 %; levels 15-23 within 0.1 %.  Scale dependence that the constant factors missed: **db/dc = 0.55 at k = 10-100, 0.19 at 1000, 0.008 at 5000; theta_b/theta_c = 0.89 / 0.874 / 0.11 / 0.01** (CLASS Newtonian t_b/t_cdm = 0.874 at 100, P7b).  The rms(delta) of the crops: delta_b / delta_c = 0.50 (level 21), 0.47 (22), 0.43 (23), 0.40 (24), 0.36 (25).
* **Bug fixed on the way**: `LinTransfer` read the baryon theta from column 11 of the `extra metric transfer functions` tables (p13_*), which is `h_prime` there (t_b is column 15); `lin_theta(:b)/lin_theta(:c)` came out 3.00 at every k.  The reader now takes t_g/t_b from the header.  (No earlier result used `lin_theta_rel`; the P13 law uses delta_m and d delta_m/dln a.)

## 3. v_bc and the baryon-CDM displacement
v_bc = <v_b> - <v_c> over the particle sets: **|v_bc| = 9.196 (R_L), 9.207 (R_f), 9.304 (R_T) km/s** against vbc_target.md 9.17 / 9.20 / 9.29 (R_L / R_f / R_T), direction (4.63, -0.84, -7.90) vs (4.67, -0.85, -7.88): agreement 0.3 %.  v_c - v_m = (-0.718, 0.114, 1.283) = -f_b v_bc (-0.717, 0.114, 1.281): the matter-frame consistency holds to 0.1 %.  New physics that the top-grid recipe could not carry: the baryon pattern is displaced relative to the CDM pattern by d_b = <psi[db]> - <psi[dc]> = (2.39e-2, -2.0e-3, -5.01e-2) h^-1 Mpc = **4.4 R_L** (z = 200; the BAO-scale part of the relative displacement), i.e. the gas that ends up in the minihalo comes from a Lagrangian point 4.4 R_L away from the CDM peak.  `GAS_VBC = s` scales v_bc and d_b together.

## 4. Control (b): gas follows the DM (delta_b = delta_m, v_b = v_m on every level, 5 K, no chemistry, v_bc = 0) vs DM-only run B (rho10 of the tier-0 core)
Two bugs were found by the control itself.  (i) Sampling the Lagrangian crop at Eulerian positions (first version, linear delta(q = x)): the control reproduced the OLD (b): -33 % at z = 26.  So the "gas IC resolution" diagnosis of the previous section was incomplete: at this 2.9 sigma peak the displacement is already 0.16 R_L (rms psi' = 2e-3 h^-1 Mpc vs R_L = 1.26e-2) and a first-order Lagrangian/Eulerian mismatch of the gas relative to the displaced DM particles leaves only 0.92 of the DM's mass in the DM r10 sphere at z = 60.  (ii) With the Zel'dovich mapping (x = q + s(q), delta_E = 1/J - 1) the step-0 total (DM + gas) matches the B-equivalent DM deposit to corr 0.99957 (0.9980 before), mean 1.04179 vs 1.04177, rms 0.0625 vs 0.0623.

| z | B | control (b), species per-level | old (b) (top-grid gas) |
|---|---|---|---|
| 100 | 1.55 | 1.59 (+2.4 %) | 1.58 (+2.0 %) |
| 60 | 2.34 | 2.33 (-0.3 %) | 2.30 (-1.6 %) |
| 40 | 4.15 | 4.36 (+5.0 %) | 4.19 (+0.8 %) |
| 34 | 6.93 | 6.48 (-6.4 %) | 6.12 (-11.7 %) |
| 30 | 12.62 | 12.21 (-3.2 %) | 11.06 (-12.3 %) |
| 28 | 16.46 | 15.40 (-6.4 %) | 13.85 (-15.9 %) |
| 26 | 34.88 | 33.10 (-5.1 %) | 23.42 (-32.9 %) |
| 24 | 75.66 | 74.59 (-1.4 %) | 52.08 (-31.2 %) |
| 23 | 132.9 | 128.5 (-3.3 %) | 96.6 (-27.3 %) |
| 22 | 220.4 | 223.3 (+1.3 %) | 163.3 (-25.9 %) |
| 21 | 352.0 | 348.1 (-1.1 %) | 318.6 (-9.5 %) |
| 20.35 (last step) | 367.3 | 389.3 (+6.0 %) | - |

The control run (NDYN = 2; gas/DM mass ratio in the DM r10 sphere 0.99 at z = 100, 0.98 (40), 0.955 (30), 0.965 (24), 0.92-0.94 (21-20)) stopped at z = 20.3 with a pool OOM (43 GiB) as the contracted core grew; the NDYN = 3 variants stopped at z = 23 for the same reason with the 40 GiB limit.
Result (all logged steps, z = 40 -> 22, 21 steps of rho10 vs B interpolated to the same z): mean deviation **-0.8 %**, mean |dev| 3.1 %, rms 3.8 %; z = 40 -> 20.35 (22 steps): mean -0.4 %, max |dev| 8.3 %.  Before: -33 % at z = 26.  The mean meets the "~2 %" target, the step-to-step scatter (+-4-5 %) does not: rho10 is a rank statistic of 7e4 particles sampled at the step cadence (a jump +10 % at z = 25 followed by -1.4 % at z = 24), and B is interpolated in z.  Total-matter bookkeeping at step 0: mean 1.04179 vs 1.04177.

## 5. Full physics (pressure, chemistry, v_bc = 9.3 km/s, species ICs) vs B
| z | B | species, full physics (NDYN 2) | gas/DM mass in the DM r10 sphere (norm. to f_b/f_c) |
|---|---|---|---|
| 100 | 1.55 | 1.62 (+4.0 %) | 0.66 |
| 60 | 2.34 | 2.29 (-2.0 %) | 0.56 |
| 40 | 4.15 | 3.96 (-4.7 %) | 0.42 |
| 34 | 6.93 | 5.50 (-20.6 %) | 0.34 |
| 30 | 12.62 | 8.98 (-28.8 %) | 0.26 |
| 28 | 16.46 | 10.71 (-34.9 %) | - |
| 26 | 34.88 | 16.13 (-53.8 %) | 0.17 |
| 24 | 75.66 | 33.44 (-55.8 %) | 0.10 |
| 22 | 220.4 | 69.51 (-68.5 %) | 0.053 |
| 21 | 352.0 | 126.4 (-64.1 %) | 0.032 |
| 20 | 375.7 | 221.7 (-41.0 %) | 0.030 |
(wall 530 s, 259 steps; outside T / x_e vs CLASS: +0.5 % / +2.2 % at z = 100, +1.2 % / +4.4 % at z = 20 (the known H-only excess); v_bc = 9.21 -> 4.68 (z = 100) -> 0.97 km/s (1/a, Compton drag still off); gas mass +1.1e-4 (z = 100), +7.5e-4 (z = 20); rho_max 7.1e4 rho_b, x_H2(rho_max) 1e-3, Lmax 6 at z = 20.)  The previous g5 (top-grid two-fluid, constant-factor CDM, NDYN = 5) gave rho10 = 14.9 / 67 / 230 at z = 26 / 22 / 20 against 16.1 / 69.5 / 222 here.
* **The DM core lags B by 40-70 % in rho10 at z = 20-30; this is NOT removed by exact ICs (the old g5 lag, 14.9 / 67 / 230 at z = 26 / 22 / 20, is reproduced: 16.1 / 69.5 / 222), and the ~10 % goal is not reached.**  It is physics, and the control proves the machinery is not the cause:
  1. linear growth of the CDM component in the two-fluid universe is smaller than the all-matter growth of B: CLASS z = 200 -> 20 growth of delta_c is 8.57 (k = 100), 8.40 (300), 7.70 (1000 h/Mpc), of delta_m 9.16 / 8.86 / 7.92, and run B's all-matter law (`ode_law_all`, kref = Nyquist of level 25) grows by 8.85; so the CDM amplitude at z = 20 is 5 % (k = 300) to 15 % (k = 1000) below B's.  A 10 % smaller amplitude moves the collapse of the 2.9 sigma peak by Delta z ~ 2.3-2.7 (the full-physics run at z = 22 = B at z = 24.7);
  2. the streaming at 9.3 km/s >> v_circ(1e6 Msun) ~ 3 km/s and the 4.4 R_L baryon displacement: the gas mass inside the DM r10 sphere (CORE CONC, normalised to f_b / f_c) falls 0.66 (z = 100), 0.42 (40), 0.26 (30), 0.10 (24), 0.03 (20) while the control keeps 0.92-0.99.  The top-grid start placed the baryon pattern on the CDM peak and had no 4.4 R_L offset, which is why it looked more concentrated.
* NOT measured here (budget): the split of the lag into v_bc / d_b, baryon smoothing and pressure.  Earlier, with the top-grid ICs, v_bc = 0 gave +19 % at z = 26 and pressure ~5 % (section 'DM-halo lag').  A `GAS_VBC=0` run is one command (`species_run.sh phys_vbc0 GAS_NDYN=2 GAS_VBC=0`).
* "Within 10 %" can therefore only be satisfied against a DM-only reference that has the two-fluid growth (not B); the physical differences are quantified above (and in `runs/*.out`).

## 6. Files, tests, cost
* Library: `lib/ZoomLPT/src/species.jl` (kernels, ratio_spectrum, cubic sampler, `inv_jacobian_delta`, `sample_levels(_lag)`), `musicconv.jl` / `deepzoom.jl` (`tabs`), `lincosmo.jl` (t_b column); `lib/BlockAMR/src/zoom_gas.jl` (`set_level_gas!`, `set_species_gas!`); scripts `lib/ZoomLPT/scripts/species/{species_ics.jl,probe_tf.jl}`, `scripts/gas/{run_gas.jl,species_run.sh}`.  Legacy: `GAS_IC=lpt`, `GAS_ICAMP=1`, `cdm_split_amplitudes`, `gas_ics_fields` (docstrings say so).
* Tests: `test_species.jl` (cubic sampler; ONE noise x 4 transfers on a nested 2-level toy hierarchy: periodic-level ratio, delta_m = f_c dc + f_b db to 1e-6 on both levels, per-level ratio; CLASS kernels vs the MUSIC tf1.bin (A_s) and the CLASS ratios; per-level sampling with fallback; Zel'dovich mapping), `test_gas_species.jl` (per-level gas write, mask, conservative restriction onto level 0; cpu + cuda).  Suites: ZoomLPT 742/742 (23 min, incl. the GPU DeepDisp/generator tests), BlockAMR 2297/2297 (cpu + cuda, 15.5 min; the TOPDEP64 tolerance flake did not fire), Panphasia 45/45 (51 s).
* Cost: species_ics 5-8 min per run (GPU, 3 runs while iterating), control/physics runs 9-60 min each (the GPU was shared with other jobs: 0.9 -> 40 s/step at the same z), ~2.3 GPU-h in total.  A first NDYN = 3 control reached z = 23 and then hit the 40 GiB pool limit (the controlled gas follows the DM into a deeper core: more blocks); NDYN = 2 is used for all comparisons.
* Not done: T_b / x_e fluctuations in the gas IC, the 2LPT part of the gas displacement, the outside shell is still total matter (CDM frame vs matter frame differ by f_b v_bc = 1.5 km/s and 0.16 R_L in position, the offset is carried by the particles), the species run for levels 26/27, regenerating the outside table with species-specific kernels (not needed: dm = f_c dc + f_b db).

## 7. Lag decomposition (lagcheck): v_bc = 0, the CDM-only-growth reference, streaming
Runs (species ICs, level 25, NDYN 2, z = 200 -> 20; logs `deepzoom/gas/lagcheck/lag_*`; GPU ~0.6 h): `lag_vbc0` (full physics, GAS_VBC=0: the d_b offset and the uniform stream removed; the fluctuating theta_b - theta_c part stays), `lag_ref` (reference, below), `lag_full` (full physics re-run with the new profile diagnostics; reproduces section 5 to 4 digits: deterministic).
**Reference (GAS_REF=1)**: CDM from the species ICs (dc, Gc), particle mass f_c, the baryons a uniform gas that gravitates only as the mean: the gas of EVERY level is pinned to rho = f_b, v = stream (= 0), no chemistry, at the end of each step (`set_gas_pinned!` in `zoom_gas.jl`, reuses `gas_reset_field!`; dM = 0 exactly).  Same code path, tiers, shell and frame as the other runs, so only the baryon clustering differs.  (Outside r > R_T the shell is still total matter: this slightly over-feeds the reference's tide, so its lag is a lower bound.)

| z | B rho10 | reference (CDM growth only) | vbc=0 full physics | full (v_bc 9.3 km/s) |
|---|---|---|---|---|
| 40 | 4.15 | 3.85 (-7 %) | 4.51 (+9 %) | 3.96 (-5 %) |
| 30 | 12.62 | 8.30 (-34 %) | 12.77 (+1 %) | 8.98 (-29 %) |
| 26 | 34.88 | 14.16 (-59 %) | 34.47 (-1 %) | 16.13 (-54 %) |
| 24 | 75.66 | 27.1 (-64 %) | 76.0 (0 %) | 33.4 (-56 %) |
| 22 | 220.4 | 55.4 (-75 %) | 221 (0 %) | 69.5 (-68 %) |
| 21 | 352.0 | 87.7 (-75 %) | 364 (+3 %) | 103.6 (-71 %) |
| 20 | 375.7 | 156.6 (-58 %) | 398 (+6 %) | 221.7 (-41 %) |

Decomposition (rho10 relative to B; step-to-step scatter +-4-5 %): B -> reference (growth/CDM-only, baryons inert) -59 / -75 / -58 % at z = 26 / 22 / 20; reference -> vbc=0 full (the baryons cluster and gravitate, with pressure/chemistry) +58 / +75 / +64 points, ending at -1 / 0 / +6 % of B, so pressure/thermal alone costs nothing measurable (consistent with the cold follow-DM control, -0.8 %); vbc=0 -> full (streaming) -53 / -68 / -47 points.  The full run lies ABOVE the reference (+14 / +25 / +42 %): streaming does not remove the baryons' gravity, it removes most of it.
**Correction to the claimed cause**: "slower CDM growth with non-clustering baryons" is not an independent effect of the IC amplitude; the species ICs reproduce B when the baryons are allowed to cluster (vbc=0 = B).  The lag is the absence of baryon clustering, which here is caused by the stream: the baryon pattern is displaced by d_b = 4.4 R_L (comoving, z = 200; a further ~2 R_L of drift by z = 20), larger than the 1 R_L region, so the baryons do not add to the CDM peak's potential during collapse.  The reference is the limit of that (all baryons inert).
**Delay in redshift**: full reaches rho10 = 221 at z = 20.0, B at z = 22.0, i.e. Delta z ~ 2 (collapse delayed by ~ 12 % in a) for a 1.5 sigma stream.
**Where is the gas** (lag_full, `PROFILE` lines; gas/DM mass inside f r10 of the DM core centre, each normalised to its cosmic fraction, f = 1 / 2 / 4 / 8): z = 100 0.55/0.61/-/-, 40 0.36/0.46/-/-, 30 0.22/0.37/1.12/-, 26 0.14/0.31/0.80/-, 22 0.045/0.20/0.45/1.6, 20.5 0.027/0.14/0.37/0.99 (the f = 4, 8 values at z >= 30 are meaningless: the DM sum counts only the R_L Lagrangian particles, whose r10 sphere exceeds the sphere; at z = 20 they are an upper bound).  The deficit is confined to the collapsed core: 3 % inside r10, 14 % inside 2 r10, ~ 1 (cosmic) by ~ 8 r10.  The gas-weighted centroid within 8 r10 sits 0.14 R_L (1.6 r10) from the DM core centre at z = 20.5, vector (0.11, -0.02, -0.075) R_L, 0.88 cosine with the v_bc direction (0.016 R_L at z = 100): the gas that is present trails the DM along -v_bc, but only by the infall-limited ~ 0.1 R_L; the 4.4-6 R_L offset is the displacement of the unbound baryon pattern (outside the window), not of the gas in the core.  NOT measured: the position of the gas density peak itself (needs a larger window / profile out to ~ 10 R_L).
**Plausibility of a 3 % core fraction**: a 1e6 Msun halo at z = 20 (v_circ ~ 3 km/s): T_b(z = 20) ~ 8 K (adiabatic after decoupling), c_s = 0.31 km/s, Jeans mass ~ 2e4 Msun (the filtering mass, Gnedin & Hui type, is a few times larger, 1e4-1e5), so the pressure term alone is irrelevant at 1e6 Msun (agrees with vbc=0 = B, with 0.56-0.64 gas/DM in the r10 sphere from the pre-existing baryon smoothing).  With the stream, c_eff = sqrt(c_s^2 + v_bc^2) = 1.0 km/s (v_bc = 0.97 at z = 20, 4.7 at z = 100, Mach 3 at both) -> effective Jeans mass ~ (c_eff/c_s)^3 ~ 30x = ~ 6e5 Msun, i.e. at the halo mass: strongly suppressed gas in the core is expected.  This matches the vbc_target.md literature (Tseliakhovich & Hirata 2010 2010PhRvD..82h3520T: supersonic flow, raised minimum mass; Naoz+ 2012/13 2012ApJ...747..128N, 2013ApJ...763...27N: gas fraction of 1e5-1e6 Msun halos down by tens of percent at 1-2 sigma, more at low mass; Stacy+ 2011 2011ApJ...730L...1S, Greif+ 2011 2011ApJ...736..147G: gas offset ~ r_vir, collapse delayed; Fialkov+ 2012 2012MNRAS.424.1335F: Delta z ~ order unity).  Our Delta z ~ 2 and core fraction 3 % at the r10 (inner 10 % of the DM) scale are at the strong end (the literature quotes halo-averaged fractions, we quote the innermost collapsed 10 % of a 2.9 sigma peak at 1.5 sigma v_bc, before any cooling): plausible, not a literature-tested number.
**Artifact checks**: gas mass +7.5e-4 (full), +8e-5 (vbc0) at z = 20, 0 in the reference (pinned): no mass loss; the outside buffer band is consistent (dv_rms 0.02 km/s, drho 3e-3 at z = 20; the inside band 7 km/s / 0.5 is the nonlinear collapse, not a boundary issue); the frame: the vbc=0 run has the same CDM frame as B and matches B, so the frame/IC mapping is fine; with v_bc the dP/P0 column is meaningless for vbc=0 (P0 ~ 0).  Not checked: the gas peak search beyond 8 r10 and a NDYN = 3 resolution test (pool limit).
Code: `GAS_REF=1` in `run_gas.jl`, `set_gas_pinned!` in `BlockAMR/src/zoom_gas.jl`, `gas_profile` diagnostic; data `deepzoom/gas/lagcheck/` (symlinks to `species/runs/lag_*`), `lagcheck/tab.py` builds the table from the logs.

## 8. Deep gas runs: memory, NDYN+1 resolution check, collapse past z = 20 (branch blockamr-stream)
Driver: `run_gas.jl` (new env: `GAS_MEMREP`, `GAS_REGRID`, `GAS_TFF`, `GAS_NHSTOP`, `GAS_LJSTOP`; per-10-step `COLLAPSE` line), launcher `scripts/gas/deep_run.sh`; data `/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/{v0n3,v1n3,c9,c9b,c9c}` (.out, run.log, steps.csv, levels.csv).  Library code unchanged (scripts only), so no test suite was run.  GPU time ~2.4 h.

**1. Memory.**  `memory_report` at NDYN = 3, v_bc = 0, z = 20: pools 7.6 GB (gas f32 4.3, species 2.2, gravity 1.1) for 6975 blocks of the 15.4 GiB in use; ~8 GiB is the constant rest (topgrid, particles, MG).  NDYN = 3 with v_bc = 0 and with v_bc = 9.3 km/s therefore FITS easily (15.4 / 11.2 GiB at z = 20, 289 / 259 steps, 20 / 13.5 min).  The old OOM (ctrl_b3, 20 459 blocks, 24 s/step at z = 21.9) was the follow-the-DM control (all gas collapses into the core, 3x the blocks of the physical runs), not a property of the physics runs.  `:stream` was NOT used: `stream_level!` needs `scheme = :ctu` and the gas runs use `:rk2` (changing the scheme changes the physics); memory was not the limiter, so nothing was cut.  Per block the gas run costs ~1.1 MB (22^3 cells, 12 f32 gas pools incl. O twins + 6 species + 3 gravity).

**2. Resolution check (NDYN 2 -> 3, z = 200 -> 20).**  rho10 of the DM core:
| z | vbc0 N2 | vbc0 N3 | full N2 | full N3 |
|---|---|---|---|---|
| 26 | 34.47 | 34.49 | 16.13 | 16.12 |
| 24 | 76.0 | 76.4 | 33.4 | 33.5 |
| 22 | 221 | 226 | 69.5 | 69.8 |
| 20 | 398 | 410 | 221.7 | 225.6 |
Changes <= 3 %.  Delta z (full reaches rho10 = 226 at z = 20.0, v_bc = 0 at 22.0) = 2.0 unchanged.  Core gas/DM (r10, normalised): 0.0294 (N3) vs 0.0304 (N2), -3 %; gas/DM 0.67 / 0.57 / 0.26 (v_bc = 0 / full at z = 22, 30) identical to 1 %.  **Both hold to well within 20 %.**

**3. Collapse (full physics, v_bc = 9.3 km/s, NDYN = 9, cap level 13, dx_13 = 0.001 kpc/h comoving).**
(a) c9 (Jeans 16, regrid every 4): n_H,max = 1e3 (z = 20), 1.4e4 (18.6), 7e4 (17.5) but min lambda_J/dx fell to 0.5-2 at the finest level from z = 20: the refinement adds one level per regrid and cannot follow the runaway (step 38-65 s); killed.  (b) c9b (Jeans 32, regrid 2): stopped by the criterion at z = 21.4 (4.7).  (c) **c9c (Jeans 32, regrid every step, dlna <= 0.2 t_ff, 12 GiB)** kept lambda_J/dx >= 22 everywhere to the end:
| z | n_H,max [cm^-3] | T [K] | x_H2 | x_HD | min lamJ/dx | levels | blocks | s/step |
|---|---|---|---|---|---|---|---|---|
| 22.43 | 2.1 | 2680 | 1.5e-4 | 3.3e-8 | 33 | 9 | 5198 | 4.0 |
| 21.82 | 41 | 1040 | 5.3e-4 | 7.1e-8 | 27 | 9 | 5743 | 5.1 |
| 21.74 | 2.7e3 | 722 | 5.2e-4 | 7.1e-8 | 32 | 12 | 6234 | 12.6 |
| 21.729 | 1.2e5 | 936 | 7.5e-4 | 1.0e-7 | 22.8 | 14 | 6425 | 35 |
| 21.727 (end) | ~1.5e5 | 830 | 6.2e-4 | ~1e-7 | 19.3 (cap level) | 14 (Lcap) | 6468 | 42 |
Stopped there (killed): the finest level 13 holds the densest cell (lamJ/dx 19, one more doubling would break 16) and the free-fall limiter shrinks dlna to 1e-5 (40 s/step, z advances 0.002 per 10 steps).  Thermal track: T = 700-940 K at n_H = 1e3-1e5 with x_H2 only 5-8e-4, i.e. clearly ABOVE the Omukai/Abel-type primordial track (~200-400 K at 1e4-1e5, x_H2 ~1e-3 rising) - the gas is compressionally heated faster than H2 cooling acts (the collapse time 1/(H sqrt(delta)) ~ 1e-4 of the Hubble time is shorter than the H2 formation/cooling time), and 3-body H2 is not yet active; n_H,max = 1e5 is not past the 1e4-1e6 validity window.  x_HD ~1e-7 is small (no HD floor at T_CMB = 49 K reached; the c9 run, 30 s of step, reached T = 51 K, x_HD = 5e-5 at n_H = 3-7e4, z = 17.5-17.8, but there lambda_J/dx = 0.5-1, so it is not a converged result).
**Caveat**: the c9c density jump (n_H 41 -> 1e5 in 20 steps, dlna 1e-3 -> 1e-5) is faster than the 10-step diagnostic cadence; the hot dense gas is a single resolved clump on levels 12-13 (68 / 20 blocks).

**4. What limits the next step.**  Physics/algorithm first, then cost; memory is not limiting (12-20 GiB of 44).  (i) Refinement must be anticipatory (Jeans 32, regrid every step; the current "one new level per regrid" rule makes lamJ/dx collapse to ~1 with the stock settings) and the time step must follow t_ff (dlna ~ 1e-5): a global step, so ALL levels pay 40 s/step at ~6.5 k blocks, and 1e6 would need ~10^3 more steps (hours).  Per-level/per-block time bins for the gas (as S9 does for particles) or a multi-level cascade in one regrid are the missing pieces.  (ii) the Lcap = 13 cap is reached at n_H ~ 1.5e5; 1e6 needs ~2 more levels.  (iii) Physics beyond ~1e4-1e6 cm^-3 (3-body H2, H2 opacity) is not in the chemistry, and the hot (800-900 K) track above the Omukai one must first be checked (smaller dlna convergence of the cooling/chemistry sub-integration, the shock-heated streaming gas) before the next level is paid for.

## 9. c9d M_200m fix, Jeans-unstable free-fall limiter, c9e (to n_H = 1.2e6)
Scripts: `scripts/gas/{c9d_slices.jl (fixed), jeans_limiter.jl, test_jeans_limiter.jl, c9e_run.sh, run_gas.jl}`; data `deepzoom/gas/deep/c9e` (snapshots n_H = 1e2..1e6, ckpt, slices_final.h5, JPEGs).  ~1.6 GPU-h incl. two discarded c9e attempts.

**1. M_200m.**  The reported 1.32e6 Msun was an ANALYSIS bug, not physics: the script centred the sphere on the densest GAS cell, which lies **96.7 ckpc/h from the DM halo** (tier-0 core at (0.4935, 0.5089, 0.4866) vs gas peak (0.4589, 0.4950, 0.4354)); there the only particles are coarse tiers (nearest tier-0 particle 58 ckpc/h away; V = 6e-9 / 5e-8 tiers, 8e2-6e3 Msun each, ~1.2e3 of them inside "R200"), so the "halo" was a few heavy coarse particles + gas.  ρ̄_m comoving, V units and tier masses (V = ic.V f_c; mean-matter weight V/f_c) were right.  Fix: P16 finder (shrinking sphere 0.9, nmin 200, started at the tier-0 core, weights V/f_c, first crossing of 200 ρ̄_m).  **Corrected M_200m(z = 21.73) = 1.84e4 Msun (R200 = 0.56 ckpc/h, N200 = 1248, no coarse particles in R200)**; gas is not in the dump near the halo (dump radius 0.01 around the gas peak) so M includes baryons only via V/f_c.  DM-only run B at z = 21.7 has ~1.3e5 Msun (tracker: 9.6e4 at 22.66, 1.7e5 at 21.19): the c9d halo is 7x lighter; DM core rho10 = 88 vs B ~2.4e2 (interpolated 1.64e2 @22.5, 3.38e2 @21.05), i.e. 0.37 x B: streaming/gas delays the halo, as expected.  **Consequence: the n_H,max peak is NOT in the halo** (96.7 ckpc/h = 173 R200 away, in a filament/sheet).  The "centroid offset 0.027 R200" numbers in the c9d clump report were wrong for the same reason.

**2. Limiter.**  `GAS_TFFMODE=jeans`: ρ_ff = highest density contour whose gas mass M(>ρ) >= M_J(ρ, T(>ρ)) (log bins 0.1 dex over leaf cells above the Jeans floor), dlna <= GAS_TFF·0.44/sqrt(δ_ff); none unstable -> no free-fall limit.  `peak` (default) is the old rule.  Test `test_jeans_limiter.jl` (9 pass).  FINDING: with NO limit when stable (c9e v1) the refinement (one level per regrid) cannot follow: dlna 4e-3, lamJ/dx -> 2.5 at n_H 3e3 (discarded).  A resolution safeguard `GAS_TFFSTABLE` (dlna <= f·t_ff(densest cell)) is therefore needed: f = 0.6 lost resolution (lamJ/dx 13.8, runaway to 1e7, discarded); **f = 0.4 (c9e) keeps lamJ/dx >= 32** at levels 11-15.  So the Jeans criterion itself never limited the step (no unstable contour at any time) and the gain is only the 2x relaxed fraction: dlna 5.8e-4 at n_H = 5e2 (c9d: 1.2e-4 at 2.7e3 -> similar), 2e-5 at 3e5.  s/step 67 s at levels 12-15 (6.6k blocks) vs 35-42 s (c9d, level 13, n_H 1.5e5): NOT faster per step; steps to n_H 1e5 about the same (254 vs 260).  No real restart loader exists for the two-fluid HybridZoom, so c9e replays from the IC (identical to c9d until rho_max > 1e3, then diverges because the limiter differs; cost 17 min).

**3. c9e result (stopped at the 1e6 gate, z = 21.7037, step 256, 2281 s).**  n_H,max 1.2e6, T ~1200 K, x_H2 1.1e-3 at 3e5 (7e-4 clump mean), x_HD 1.6e-7, level cap 15, lamJ/dx >= 32.  Final clump B (n_H > 1e3 contour): 715 Msun, <T> 639 K, M_J = 3.7e3, M_BE = 6.0e2 (edge = 0.1 rho_max); clump A (ρ > 0.1 ρ_max) 4 Msun vs M_J 2e3.  **M_gas(n_H > 1e3) = 6.4e2 < M_BE(1e3) = 6.6e3 and < M_J: the core is NOT Jeans-unstable at 1.2e6**; the compression is shock/filament-driven and the temperature is high (600-1200 K, above the Omukai track).  Chemistry beyond 1e6 is unvalidated, so stopped there.  Slices: `c9e/c9e_slices_zoom{1_20kpch,2_2kpch,3_0.2kpch}.jpg`.
