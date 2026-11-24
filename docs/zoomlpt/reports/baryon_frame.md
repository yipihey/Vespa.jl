# Baryon rest frame for the two-fluid deep zoom (`GAS_BARYONFRAME=1`)

Branch `blockamr-stream`. Code: `BlockAMR.set_baryon_frame!`, `baryon_frame_state`, `set_gas_taper!` (`zoom_gas.jl`), lattice/static-tier recentring (`zoom_tiers.jl`), driver `run_gas.jl` (`GAS_BARYONFRAME=1`; `=2` is the zero-offset control), launcher `n2_run.sh`, tests `lib/BlockAMR/test/test_baryon_frame.jl`. Data and JPEGs: `deepzoom/gas/deep/n2/` (scratch).

## 1. Design as implemented (and what was verified)
* Units: p = a^2 dx/dt, H0 = 1, so p_bc = a v_bc/100 [h^-1 Mpc]; code velocity v~ = p/L. With v_bc ∝ 1/a, p_bc is constant. Measured in the run: a v_(gas-DM)/a0 = 10.06 (z = 200), 10.09 (112), 10.15 (z = 35), 10.55 km/s at z = 21.5 (+5 %: pressure/non-linear growth of the relative velocity, not drag).
* Frame = the existing dynamic frame (`set_dynamic_frame!`, source `:l1`, a particle kicked by the table l = 1 force) started with momentum p_f + p_bc. DM p_rel = -p_bc; every gas cell has v~_bc subtracted (all levels); the frame centre moves by p_bc·τ (integrated, `_dyn_kick_drift!`, added to `gaszoom_step!` which previously only knew the table frame force). Φ_ext, hole, shell and the buffer LPT field are evaluated about the table centre x_c(D) = the dynamic frame's expansion centre, i.e. at positions shifted by -(x_d - x_c) (this already existed for DM, P14). Outer buffer / boundary stream = physical stream - (p_d - p_f,table)/L (`_stream_code`): the stream offset drops out.
* **Choice of p_bc.** (gas - DM) over R_f is 10.06 km/s (species full-set mean 9.08; angle 8.4 deg), but the tier-0 DM itself moves 3.8 km/s relative to the table (LPT) frame at z = 200, so "DM frame + (gas - DM)" would leave 3.8 km/s of bulk gas motion. I used the gas bulk velocity over R_f relative to the table frame (9.66 km/s): gas mean in the window = 0.00 km/s at the IC, DM = -10.06 km/s. One region-mean vector, from the actual fields (462 level-0 cells in R_f).
* Fictitious force: none for constant p_bc (checked by control `GAS_BARYONFRAME=2`, zero offset: reproduces the table frame, R_f gas velocity identical to 3 digits at z = 84, block counts bit-equal; and in the earlier test n2t at z = 26: 45918 blocks = n1f). Residual: the :l1 frame force differs from the table frame force by (p_d - p_f) change of 4.1e-5 h^-1Mpc over z = 200 -> 21.5 = 0.09 km/s at z = 21.5 (8 % of p_bc in momentum, 0.6 % of the 15 km/s bulk flow); drag negligible (Gamma/H = 1e-3 -> 0.01 over the run, off in the code). Drift of the DM through the grid: 16.0 ckpc/h at z = 21.5 (estimate 16.6).
* **Three places were fixed because they silently kept the window centre** (found by a Galilean control: with the offset on, the whole matter content got an extra uniform acceleration ∝ the drift, 0.4 km/s at z = 112, 0.9 km/s at z = 84, same vector on gas and DM):
  1. the frozen lattice-hole image (`_lattice_hole!`) sat at q/L + 1/2: now shifted to c_b (this was the cause; after the fix b3 vs control c1 agree to 0.04 km/s at z = 112);
  2. the frozen IC particle selection of the static tier refinement (`set_tier_refinement!`): now shifted by c_b - 1/2 each regrid so the static levels follow the particles (K6/coarse-tile rules are then those of the table frame; n2 finished with the same level structure as n2t);
  3. the gas taper W and background -f_b W (`set_gas_taper!`, recentred on c_b; effect small, ~0.1 km/s).
  `refined_union_radius`, Φ_ext validity (hole.rl) use c_b already; no error occurred (max offset 16 ckpc/h vs hole.rl = 0.35 box = 1.2 Mpc/h). Jeans/target regions follow the DM core (unchanged code, REGION lines in the log).

## 2. Tests (CPU; `test_baryon_frame.jl`, plus test_hydro/gas_drag/gas_outer/gas_species/dynframe/tiers: 140 + 15 pass)
* Galilean: isobaric entropy blob, Mach 3 stream vs rest, 50 steps: peak loss 0.124 (streaming) vs 0.029 (rest frame): 4.3x less numerical diffusion.
* Uniform gas shift: S/D -> 0 to 3e-6, mass and thermal energy conserved to 1e-6. Stream offset formula, v_b - v_c invariant, lattice recentring.
* In-run (physical, frame-independent): v_gas - v_DM tracks v_bc a0/a (above); delta_b/delta_c of the species IC untouched (IC identical; first-step v_gas - stream per shell equal to 3 digits).
* Conservation: dM/M = 1.2e-4 at the end (n2) vs 3.4e-4 (n1k); BOOKKEEPING lines unchanged.

## 3. Validation run: n1 configuration from z = 200 in the baryon frame
All n1 defaults (level 24, B = 8, GAS_NREF = 32 (needed: with the driver default NREF = 8 it hit 99 k blocks and the 44 GiB cap at z = 26, as in the n1 report), NDYN = 13 (cap 18), JRAD 45, TGTR 1.0, GAS_NHSTOP 1e6), single run n2 (356 steps, 0.68 h wall). Because n1k is a patchwork (TGTR 0.4 until z = 20, restarts) I also ran the same code/config in the table frame, **n2t**, as the clean control (383 steps, 0.73 h). Clump definitions both from `c9d_slices.jl` on the n_H,max >= 1e6 snapshots: A = connected rho > 0.1 rho_max (the n_H,max pocket), B = connected n_H > 1e3 about the peak; M_BE with the clump mean T and edge density 0.1 rho_max.

| | n1k (table, old config) | n2t (table, same code) | **n2 (baryon frame)** |
|---|---|---|---|
| z at n_H,max = 1e6 | 19.92 | 21.44 | **21.55** |
| core (central pixel, 0.2 ckpc/h slice): n_H / T / x_H2 / x_HD | 6.2e5 / 605 K / 1.79e-3 / 2.3e-7 | 8.3e5 / 595 / 2.12e-3 / 2.7e-7 | 8.6e5 / 672 / 2.11e-3 / 2.8e-7 |
| M200m [Msun] (R200 [ckpc/h]) | 2.82e6 (2.98) | 1.85e6 (2.59) | 1.81e6 (2.57) |
| clump A: M_gas / M_BE | 6.6 / 441 | 7.4 / 441 | 6.6 / 507 (pocket only, M/M_BE ~ 0.02) |
| clump B (n_H > 1e3): M_gas / M_BE (M/M_BE) | 2.29e4 / 160 (143) | 309 / 275 (1.1) | 462 / 236 (2.0) |
| gas peak - DM centre | 4.9 ckpc/h (1.6 R200) | 0.01 | 0.02 |
| min lambda_J/dx at the cap level (last print) | 59.6 (36-60) | 31.3 | 32.4 (>= 32 held to n_H ~ 4e5) |
| any-level min lambda_J/dx | 2.8 | 1.8 | 2.1 |
| s/step (mean logged; steps; wall) | 3.4 (336 after restart) | 3.2 (383; 2622 s) | 3.8 (356; 2436 s) |
| final blocks / levels | 83.9 k / 18 | ~75 k / 18 | 75.1 k / 18 |

* **Baryon frame vs the same code in the table frame (n2 vs n2t): physical results agree** to the expected level: collapse z differs by 0.11 (21.55 vs 21.44), core T/x_H2/x_HD within 12 %/0.5 %/2 %, M200m 2 %, block counts and the level structure equal through z = 26 (identical 45 918 at z = 26 in the earlier control). Early streaming phase (z = 200 -> 80): R_f gas-minus-stream velocity per shell equal to 3 digits; it only starts to differ slightly after the nonlinear phase.
* **n1k differs from both** because of the old config, not the frame: the first run used TGTR = 0.4 (limiter/diagnostics not following the collapsing core: it missed it and was restarted with TGTR = 1.0 at z = 20), so its collapse is later by ~1.5 in z, the halo is more evolved, and the gas peak sat 4.9 ckpc/h off the DM centre. n2/n2t follow the core with TGTR = 1.0 from z = 200. The B-clump numbers are definition-sensitive (n1k's contour connected a 1.6 M-cell filament).
* Reduced advection: **only partially achieved.** The stream v_bc itself is gone from the window (gas mean 0 at z = 200; v_bc = 1.0 km/s at collapse is what remains between gas and DM). But the whole fine region falls toward the neighbour halo: at z = 21.5 gas and DM both move ~12 km/s relative to the frame (R_f means 11.7 / 12.2 km/s), which the l = 1 frame force does not remove (identical in both frames; the window follows the table force, not the region's centre of mass). |v_gas| in the window: median 14.4 (n2) vs 15.0 (n2t) vs 16.4 km/s (n1k) at 20 ckpc/h; 18.5 vs 19.1 vs 18.7 in the 0.2 ckpc/h slice. So the gain is confined to the early phase (v_bc 9 -> 3 km/s, z > 80), where it is of the order of the stream itself; at collapse the advection speed is set by the infall, and a further gain would need a frame that follows the target (`set_dynamic_frame!(source = :gathered)`-type CoM of tier 0 plus the baryon offset): not done.
* Cost: ~10 % more s/step in the frame run (extra diagnostics, scratch copies of the lattice and static selections, +0.25 + ~0.5 GiB peak), but 7 % less wall in total (fewer steps).
* GPU time used ~4.4 GPU-h including ~2.5 h of debugging runs (offset-invariance controls, NREF mistake, OOM).

## 4. Outputs (`deepzoom/gas/deep/n2/`, JPEG 940 x 1260 px)
`n2_baryonframe_zoom{1_20kpch,2_2kpch,3_0.2kpch}.jpg` (rows: log n_H, log T, log x_H2 (-7..-2), log x_HD, log |v_gas| in the frame); same for the control `n2t_tableframe_control_*` and the old run `n1k_tableframe_*`. Logs `n2.out`, `n2t.out`, `old/` (aborted runs), steps/levels CSVs in `n2/`, `n2t/`, slices h5 + logs in `out/`.

## 5. Caveats
* Frame offset is the R_f gas mean (not exactly "DM frame + p_bc"); the outer-buffer stream (full-set mean 9.08 km/s) differs from it by 0.6 km/s, as before.
* One physical realization; the n2-vs-n2t difference of 0.1 in z is not a convergence statement.
* Not run: n_H = 1e6 for the big neighbour halo, multi-node/pstream paths (`_ps_*` lattice/tier code not recentred), ZoomLPT package tests (untouched).
