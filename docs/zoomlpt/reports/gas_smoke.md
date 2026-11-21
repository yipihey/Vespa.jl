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
