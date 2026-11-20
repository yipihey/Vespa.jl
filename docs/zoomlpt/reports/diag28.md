# diag28: why the level-28 halo collapses early (level-26 one-change tests)

Reference: P16 run A at level 26 (`deepzoom/kc/k049`, k_c 0.049, levelmin 9, 6 tiers, device particles, finest cell 0.122 kpc/h). Variants are level-26 ICs
(fast pipeline, `P17_NOISE_GEN=music`) plus z = 200 -> 15.5 runs, `lib/ZoomLPT/scripts/diag28/` (`run_diag.sh`, `cmp_diag.py`), data `deepzoom/diag28/`.
About 1.1 GPU-h used.

## Result: none of (a), (b), (c), nor their combination, reproduces it

| variant | crossing z | M_200m / ref at z = 30 / 22 / 20 / 18 / 16 |
|---|---|---|
| reference | 15.772 | 1 |
| 1. levelmin 10 (6 tiers, k_c pinned 0.049) | run died at z = 20 (Julia task/GC crash) | 1.002 / 1.004 / 1.002 / - / - |
| 2. 7-tier layout (ratio 1.40 like the 8-tier P18 rule; h_top 15.6 kpc/h, `LSTAT_MAX` 7) | 15.817 | 1.022 / 1.021 / 1.013 / 1.020 / 1.009 |
| 3. streamed particles (`P17_PSTREAM=4194304,3`) | 15.772 | 1.000 / 1.001 / 1.001 / 1.003 / 1.001 |
| 1+2+3 plus default k_c 0.098 | 15.771 | 1.027 / 1.025 / 1.011 / 1.006 / 1.006 |

Level 28 is +47 % at z = 30 and crosses at 16.97. The largest variant effect is +2.7 % (the layout, a few % at most). `P18_LSTAT_MAX` (d) is covered in 2
and 1+2+3 (7); not separable further (see 4).

## What the data say instead (all CPU or existing runs)

* **The excess is in the L28 run from step 1, not a late nonlinear effect.** Core contraction `1 - r_h(step)/r_h(1)` relative to the reference
  (`steps.csv`, same dlna schedule): all level-26 variants (incl. k_c 0.098, levelmin 10, layouts, combination) within 0.2 %; level 27 within 0.4 %;
  **level 28 +0.8 % (step 4), +1.0 (8), +2.7 (16), +3.8 (30), +5.0 (50)**. The 9-tier level-28 smoke (`p18/run/smoke28`) is far worse: +14 / +23 / +32 %
  at steps 4 / 8 / 12.
* **Inside ICs are fine.** Tier-0 `-3<psi_r>/r` and `-3<p_r>/r` profiles (r = 0.05-0.6 R_L, `icprofile.py`) agree between L26, L27, L28 to 0.05-0.3 %
  (r > 0.1 R_L); the added octave 27 -> 28 is smaller than 26 -> 27 (rms of psi, parent minus mean of its 8 children: 7.9e-7 vs 1.5e-6, `icmatch.py`). No
  white-noise or transfer artefact (TF slope -1.436 continues smoothly past the CLASS table end, 2.6e4 h/Mpc, into the level-28 band).
* **The level-28 table far field is reproduced at level 26 with null effect.** L26 k_c 0.098 table: l = 1, 2, 3 amplitudes 0.862 / 5.4e-3 / 5.7e-5 vs level 28
  0.860 / 5.4e-3 / 5.5e-5 (level 27: 0.570 / 2.4e-3 / 1.4e-5); frame acceleration 8x. M_200m unchanged (kc_convergence.md). So the doubled k_c / tidal field is
  not the cause (confirmed independently).
* **Dependence on the level-28 configuration.** 9-tier IC (K6 28 / 92 % at tiers 7 / 8, footprint ratio 0.874): +14-32 % early excess; 8-tier IC (K6 0.63 %,
  ratio 0.493): +1-5 %; levels 25-27 (ratio ~0.46): 0. The excess follows the outer-tier / Phi_ext-footprint quality, not the force cell.
  (Level-26 7-tier layout, ratio not measured, gave +1-2 %.)

## 4. Level-28 control
Attempted: 8-tier ICs, `LSTAT_MAX` 7, 12 steps (`diag28/l28ctl`): out of GPU memory at tier_regrid 6 (44.4 GiB), so the cell-size toggle could not be isolated
on these ICs. No further toggle at run time (no pstream: does not fit; `LSTAT_MAX` 5 would change the force cell) was run: budget.

## Diagnosis and proposed fix
Not found by the one-change tests. The cause is specific to the level-28 IC/run configuration, acts on the core from a_start (about 1 % extra infall per
~6 % in a already at step 4), and scales with how badly outer tiers violate K6 / how close the Phi_ext footprint comes to R_valid. Proposed next steps, in order:
1. Add a tier-contribution split: at step 1 compare the force on the core particles with (i) tier 0 only, (ii) + tiers 1-3, (iii) + all tiers, (iv) + table,
   for the L27 and L28 ICs (CPU/one-GPU-step diagnostic on `hybrid_step!`).  The 1 % early excess must show as a force difference there.
2. Build a level-26 IC with a deliberately violating layout (6 tiers with outer ratio forced to ~1.2-1.3, K6 of tiers J-1, J-2 at 20-90 %) and check that it
   reproduces the +14-32 % early excess; if so, K6 must be a hard gate with a tighter value (< 0.1 %), and level 28 needs a layout with the tier tiling validated by
   the actual force at step 1, not by `layout18.jl` alone.
3. If the force split is clean, test the Phi_ext table windowing (R_valid 0.5405 vs R_union 0.472 at level 28).
Until then level 28 results at fixed z are not comparable with levels 25-27 (crossing z 16.97 vs 15.75).

## 5. Step-0 force decomposition, L27 (P17b ICs, 7 tiers) vs L28 (P18 8 tiers)

Scripts `lib/ZoomLPT/scripts/diag28/` (`force_decomp.jl` + `run_fd.sh`: production build with pstream, ONE `hybrid_compute_accel!` at a_start, tier-0 particles within 3 R_L, mean inward
radial a about the core centre in 20 log bins 0.05-2.5 R_L, frame force subtracted, A = g0 + a r-hat regression per bin to remove the sampling dipole; configs by the existing
toggles: self (grid + softened tiers + always-on lattice-hole buffer) / +shell / +Phi_ext / +analytic hole / total; `tiercheck.py`, `ic_pr.py`, `cmp_fd.py`). Data `deepzoom/diag28/f/` (`fd_L27.csv`, `fd_L28.csv`, `tier_*.out`, `pr_*.out`). ~0.75 GPU-h (2 wasted builds: host-side bin loop bug, then dipole bias).
Per-tier masses could NOT be switched off in-process (pstream keeps the masses in 4 host copies), so the "tier 0 only / +1-3" split was not done.

* **Tiers/mass are fine.** Total lattice volume identical (0.1771641, both). Per-tier sum V = N d^3 exactly; V^(1/3)/d = 1 to 4e-16. Tier CoM (q) 0 to <1.4e-4 (box). Tier volume vs nominal shell:
  tier 0 1.008 (L28) / 1.017 (L27), tiers 1-5 1.014-1.059 / 1.025-1.085, last tier 0.959 / 0.966 (lattice rasterisation of the radii, same in both). No tier-mass or tier-assignment bug.
* **ICs identical in the force frame.** Mean tier-0 p_r(r) (0.05-2.3 R_L, dipole removed): L28/L27 = 1 + 0.0005 (r > 0.1 R_L).
* **But the step-0 force is NOT.** Total inward radial a, L28 vs L27: -6 to -7 % at 0.2-0.5 R_L, -4 to -5 % at 0.6-1 R_L, -3.7 % at 1.26, -3.0 % at 1.9, -2.6 % at 2.3 R_L (0.05-0.12 R_L: +8..+70 %, tiny
  absolute values, noise-limited). Same IC momenta, so the force evaluation differs by 3-7 %, smooth in r. (Sign convention of the stored A: both levels share it; the L28 magnitude is the smaller one here, which is the opposite sign
  to the faster contraction, so the step-0 gravity residual alone does not explain the +0.8 % at step 4; the difference is a residual of cancelling pieces, see below.)
* **Which contribution.** The analytic hole (-3.7e-3 at 1 R_L) dominates the total and agrees between levels to <2.5 %; shell and Phi_ext differ by <= 7e-5 (<= 2 % of the total), partly cancelling. The difference sits in `self`
  (grid + tier deposit + lattice-hole buffer): L28 self is larger than L27 by +0.0001 at 0.3 R_L, +1.6e-4 at 1 R_L, +2.3e-4 at 1.9 R_L (+9 % ... +33 % of self, growing roughly linearly in r, i.e. like a uniform-density
  offset in the core), and dself alone accounts for the whole total difference at r >= 0.7 R_L (1.6e-4 vs 1.5e-4 at 1 R_L). Not Phi_ext, not the table shell, not the frame (frame cancels in the radial mean).
* **Caveat (noise).** The five configs do not add exactly (total vs self + increments: 1e-5-1.6e-4, up to 4 % of the total at 1 R_L for L28, 1 % for L27), so the 3-7 % is only ~1x larger than the solver non-additivity;
  a repeat of one config (reproducibility of MG with `mgeps` 1e-5, 12 cycles on a source that is a 1e-3 residual of large cancelling terms) is the missing control. L28 non-additivity being larger than L27's is itself a hint (different MG state / 8-tier hierarchy).

## Diagnosis (updated) and next steps
The force-level difference lives in the particle/tier/lattice-hole grid part ("self"), not in Phi_ext/shell/frame, and not in tier masses or assignment. Candidate: the lattice-hole buffer (always on, built from the tier masses and cube-softened sub-points)
does not cancel the 8-tier deposit as exactly as the 7-tier one (tier boundary rasterisation 0.8 % of tier-0 volume differs; a mean-density mismatch delta_rho in the core gives a ~ r). Not confirmed.
1. Control: repeat `self` twice and `total` once more on L28 (noise floor of the 3-7 %), 10 GPU-min.
2. Split `self` into deposit-only variants without rebuilding: toggle the lattice-hole buffer (`_LATHOLE`, ps.qdep) off for both levels, and compare the topgrid-only (lmax 0) force, which isolates the tier softening from the level solves.
3. Only then the K6-violating level-26 layout (step 2 of the task, not run: budget).

## 6. Level-28 vs 27 step-0 force: CAUSE FOUND (lattice-hole buffer deposit not Float64-accumulated)

Scripts: `lib/ZoomLPT/scripts/diag28/force_decomp2.jl` (+`run_fd2.sh`, `FD_SEQ` token list: `self|total|shell[:nolat][:lm0][:tN]`; tidal least-squares fit A = g0 + T x/R_L per r-range, written to `<csv>.tide`), `cmp_fd2.py`, `cmp_tide.py`, `ic_psi.py`. Data `deepzoom/diag28/f/fd2_*.csv(.tide)`, `psi_L2?.out`. FD_STRIDE=2. ~0.4 GPU-h (+0.5 h lock held by a first run whose tidal fit was type-unstable: closure-captured reassigned arrays).

1. **Noise floor** (repeats in-process, same build): L28 self repeat 0.7-1.3 % at r>=0.5 R_L, 3-6 % at 0.2-0.5, ~30 % at 0.1-0.2 (small absolute values); total repeat 0.2 % (r>2 R_L) ... 2 % (0.5-1), 5 % at 0.2-0.5. So the 3-7 % at 0.2-0.5 R_L was within ~1x noise, but the 3-4 % at 0.6-2.3 R_L is 3-10x above it (it is a smooth, systematic offset). Closure mismatch of section 5 was run-to-run MG/atomics noise plus real non-additivity of the lattice-hole piece, not a frame term.
2. **Isolation** (L28/L27 of the mean inward a, `self`): lattice-hole buffer OFF: identical (-0.8..+0.3 %, all variants: full, lm0, tier-0-only, tiers 0-3); buffer ON: +9 % (0.2-0.5), +14 % (0.5-1), +25 % (1-2.4 R_L). Topgrid-only (`lm0`): same +12..+25 %, so not AMR/MG. Tier-0-only (`lm0:t0`): same +13..+25 % -> the tier-0 deposit and its buffer alone reproduce it; tiers 1-7 irrelevant. The tidal fit: tide (traceless |S|) identical to <0.2 % at lm0; only the isotropic part trT/3 differs, by a constant ~-0.9e-4 per R_L at all radii (a UNIFORM source offset, ~2.7 % of the total). ICs identical: Lagrangian fit psi = psi0 + S q: trS/3 and tide agree to <0.1 % (`psi_L2?.out`), and the same for p_r (section 5).
3. **Cause.** `_ps_qdep!` (pstream) and `_lattice_hole!` (non-streamed, explicit `top64 = false`) deposit the psi = 0 image with the plain Float32-atomic CIC, while the particles' own deposit uses the P18 TOPDEP64 Float64 accumulation. The Float32 sum of 1e6-1e7 equal-mass tier-0 particles per top cell drifts (this is exactly the P18 "grid mass drift", which was fixed for the particles but not for the buffer), so buffer != -deposit(psi = 0) by a uniform fraction that grows with the number of particles per cell (8x from level 27 to 28): a uniform negative-mass offset of the core = ~3 % weaker pull (a ~ r), level-dependent.
4. **Fix** (committed): `_ps_qdep!` uses `_top64_begin!/_top64_add!/_top64_finish!` for the main particles; `_lattice_hole!` no longer passes `top64 = false`. After the fix (`fd2_L28fix/L27fix`): total inward a L28/L27 = +0.8 % (0.1-0.2), +1.6 % (0.2-0.5), +0.2 % (0.5-1), 0.0 % (1-2.4 R_L) (was -6..-7 %, -4..-5 %, -3 %); `self:lm0` and `self:lm0:t0` L28/L27 = 0.0 %; trT/3 agree to 0.1 % (lm0) and 1-2 % (full, noise). Residual: softened-tier sub-point deposits (`rg`, plain on both sides, `self:t3`) still differ -18 % at r<0.5 for tiers 0-3 only (-14..0.8 %); irrelevant for the 8-tier production split when all tiers are on, not studied.
5. **Sign puzzle (honest status).** The bug makes L28's pull *weaker* by 3-7 %, yet L28 collapses *earlier*, so this force error is a real defect (it is level-dependent and was also present in every production run) but does NOT by itself explain the faster contraction (+0.8 % at step 4, +5 % at step 50) or the +30-47 % M_200: removing it makes L28's pull *stronger*, i.e. it should speed collapse further relative to the previous runs. The tide, the radial profile of the core self-gravity (r < 0.2 R_L, trT/3 and the innermost 0-0.05 R_L fit: noise-limited, within 2-55 % scatter) and the IC momenta show no other step-0 difference. So the early collapse must come from the time evolution (e.g. the uniform offset acting for many steps in the other direction on the frame/zero-mean, or the P18 tier layout), not from step-0 forces. Next: rerun the 12-step level-28 control (`run_l28ctl.sh`) with the fix and compare the core contraction with level 27 at fixed steps; also add Float64 accumulation for the softened-group sub-point deposits (x and q) if that residual matters.

## 7. All top-grid deposits Float64-accumulated; control run: L28 now tracks L27

**Code.** With `TOPDEP64` on, every top-grid deposit that enters the Poisson source now goes through `_top64_begin!/_add!/_finish!`: particles (already), lattice-hole image (a1ac17ee), and now the softened-tier sub-points in all three places (`_tier_deposit!` (non-streamed, was `top64 = false`), streamed pass A (`ps.rhog[g]`), streamed `_ps_qdep!` (`rg[g]`); helper `_ps_sub_add!`, chunk index from the parent-particle index so it is monotone across tiles). The shell deposit (`deposit_shell!`, <=1e5 elements, few per cell) and the AMR level deposits (`_dm_deposit_views!`, block pool, O(1-10) particles per cell, no 1e6-per-cell accumulation) are plain Float32 by design and were not changed. Test `test_topdep64.jl` (new testset): 3e6 particles on 24^3 (~200 per cell), total grid mass / particle mass sum - 1 < 1e-9 for the main deposit and for the streamed sub-point path (6 tiles, 8 sub-points per parent). BlockAMR tests touching deposits (particles, tiers, dynframe, overlap, psort, pstream, topdep64; CPU) 123/123 pass. (Found by the tests: the streamed accumulators must be created after `ps.rhog` is sized to N^3; fixed.)

**Step-0 force, tiers 0-3 only (`self:t3`, `fd2_L28t3/L27t3`).** The -18 % is gone in the top-grid-only comparison: `self:lm0:t3` L28/L27 = +0.2 / +0.2 / +0.1 / 0.0 % (0.1-0.2 / 0.2-0.5 / 0.5-1 / 1-2.4 R_L); `self:lm0` 0.1 / 0.0 / 0.0 / 0.0 %. With the AMR levels on (`self:t3`, unphysical tier-masked source, noise floor 1-6 %) L28/L27 = +22 / +7.5 / +4.1 / +0.8 %, i.e. a residual in the level solve/deposit of a source with the tier mass removed, of the opposite sign to the old one; not seen with all tiers on (total within 0-1.6 %).

**Control run (the decisive test).** `diag28/l28ctl/c28` (P18 8-tier ICs, 878 M particles) and `diag28/ctl27/c27` (P17b ICs), z = 200, 50 steps, identical settings (`run_ctl50.sh`: streamed particles 4194304,3, LSTAT_MAX 6, NREF 512, TOPDEP64 everywhere). Core contraction 1 - r_h(step)/r_h(1):

| step | L27 | L28 | L28/L27 - 1 | old L28/old L27 - 1 |
|---|---|---|---|---|
| 4 | 0.00408 | 0.00408 | 0.00 % | +1.04 % |
| 16 | 0.02337 | 0.02336 | -0.05 % | +2.37 % |
| 30 | 0.04836 | 0.04836 | 0.00 % | +3.54 % |
| 50 | 0.10807 | 0.10811 | +0.04 % | +4.79 % |

New L27 is within 0.2 % of the old L27 (it moved -0.19 % at step 50), new L28 is -4.7 % from the old L28: the whole level-28 excess was the Float32 deposit of the lattice-hole image (+ sub-points). The sign puzzle of §6.5 resolves: the old buggy source was a level-dependent uniform offset whose time integral over many steps accelerated the core (the step-0 radial mean alone was the wrong diagnostic). M_200 is undefined before z ~ 70 (no halo yet, `halo_track.csv` NaN), so the M_200 comparison needs the full run. Cost of the control: L28 584 s run + ~340 s setup (9.97 s/step), L27 105 s.

**Production rerun cost (L28, z 200 -> 15.5).** Old runL28: 504 steps, 4430 s run (mean 11 s/step, GPU 35-42 GiB) + ~340 s setup ~ 1.35 GPU-h, plus diagnostics/snapshots.
