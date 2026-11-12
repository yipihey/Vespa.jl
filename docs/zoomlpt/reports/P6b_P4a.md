# P6b (ADR-0008): lattice subtraction, the DeepDisp provider in the driver, and the first deep demonstration P4a

Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p6b/` (`p4a/` = the run, logs `*.log`). Code: `lib/ZoomLPT/src/{generator,schema,deepzoom,deepdisp}.jl`, `lib/ZoomLPT/ext/ZoomLPTCUDAExt.jl`,
`lib/ZoomLPT/scripts/p5_driver/prepare_deep_zoom.jl`, `lib/ZoomLPT/scripts/p6b/*`.

## EXPECTATIONS FOR P4a, written 2026-11-11 23:00 BEFORE the simulation was run (the IC/table preparation was complete; only δ-derived numbers were used)

Source: `p6b/expectations.jl` (log `expectations.log`): top-hat linear overdensity about B1 from the embedded nested δ (levels 7-16) and from the T4 box δ, D(z=20) = 0.06067.

* Long-mode excess: the 128 h^-1Mpc universe adds D(20)·Δδ̄(<r) = **+0.150 ± 0.003 for every r from 4 to 400 kpc/h** (the long modes are a uniform overdensity of the region, δ_L(D=1) ≈ 2.5, i.e. +0.15 at z = 20, +0.10 at z = 30).
  At r = R_L = 13.3 kpc/h the linear overdensity D·δ̄ rises from 1.58 (T4) to 1.74.
* r_τ (τ = 0.4, z_end = 20): T4 box 57.4 kpc/h (cell method 57.4, same as the spectral value) -> embedded **81.1 kpc/h, ×1.41** (driver value at the actual patch centre 78.8; sensitivity to the centre ~3 %).
  Zone-N particle count rises ×2.8 (106 503 -> ~3e5 at the same particle mass).
* Spherical-collapse estimate (a radius R_c collapses when D(z)·δ̄(<R_c) = 1.686; only ratios are used): the R_L shell collapses at **z_c = 18.7 (T4) -> 20.6 (P4a)**, i.e. earlier by Δz ≈ +1.9. The collapsed
  Lagrangian radius at z = 20 grows 11.8 -> 14.0 kpc/h (mass ratio 1.66); at z = 25 6.4 -> 8.8 kpc/h (mass ratio 2.5, uncertain: tiny radii); at z = 30 both are below the resolution (4 kpc/h).
* Predictions for the comparison (falsifiable):
  1. The halo is **more massive** at z = 25 and z = 20: FoF mass ratio P4a/T4 of 1.2-1.7 at z = 20 (the spherical estimate 1.66 is an upper bound for a triaxial halo) and larger at z = 25; at z = 30 T4's B1 group has 1-3 particles, P4a's perhaps a few more.
  2. The first FoF group of ≥ 32 particles appears **earlier by Δz ≈ 1-3** (D_c shifts by -Δδ̄/δ̄ = -9.5 %, Δln(1+z) ≈ +0.095).
  3. The LOCAL FRAME carries the long-mode bulk flow: the table frame moves |x_c - q_c| = 0.076 / 0.090 / 0.115 h^-1Mpc at z = 30 / 25 / 20 (D·ψ(q_c), ψ = (1.05, -0.11, 1.33) h^-1Mpc at D = 1); in the periodic T4 box the COM of the same Lagrangian region moves much less (box-scale modes only). The offset of the halo centre from the COM of its Lagrangian region (the 'frame-relative' centre displacement) should be of order a kpc in both runs and differ by far less than the frame's own motion.
  4. Density profile at the shared resolution: inner profile (r < 10 kpc/h) within ~20 % (the core forms from the same small-scale seed), outskirts r = 30-60 kpc/h higher in P4a by roughly +15-35 % (the linear Δδ̄/δ̄ there is +0.36 at 56 kpc/h and the nonlinear response is of the same sign).
  5. Zone-N mass: the fraction of T4's zone-N Lagrangian set that sits inside the halo at z = 20 is larger in P4a.
* This is a demonstration, not a gate. Pass/fail only for the pipeline sanity checks (C1-C8 of `run_p4a.jl`: completion, mass conservation, no particle leaving the domain, no coarse particle in a refined block, frame consistency).

## 1. Lattice subtraction (Task 1)
Implementation: at every table node the far field of the UNPERTURBED element lattice (same elements, weights, taper, Ψ = 0) is evaluated at the same frame position x_c(D), mesh alignment and projection radius, and subtracted from the a_lm
(`lattice_subtract = true` default in `generate_table`, `generate_table_nested`, the lean GPU path; CPU `far_field(...; lattice = true)`, CUDA `gpu_far_field!(...; lattice = true)`, `gpu_far_fields_nested(...; lattice = true)`).
The lattice a_lm is stored as `/far/alm_lattice` ((l_max+1)^2 × N_t; raw field = `alm + alm_lattice`). It is evaluated per node, not once at D = 0: a first version (one reference at D = 0) removed only 3.5x of the l = 1 part when the frame moves through the mesh,
because the PCS dipole depends on the sub-cell alignment of the lattice (criteria revised after run 1; history in the script header).
* **Uniform deep lattice** (levels 7-48, `p6b/lattice_test.jl`, 8/8): tidal part (l >= 2) 7.9e-5 g_ball -> 7e-9 g_ball (bulk 0) / 3e-8 (bulk (0.31,-0.27,0.12)); the whole field at |x| = R_T falls 53x (bulk 0) and 110x (bulk != 0), from 2.8e-6 to 5e-8 and 3e-8 h^-1Mpc units.
  The remainder is Float32 mesh roundoff of the l = 1 part (eps32·Φ/h_mesh with atomics-ordered deposits). **Honest statement:** it is not exactly zero. Relative to g_ball (7e-12 for a 2e-11 h^-1Mpc region) the l = 1 residual is still 4e3 g_ball, because no Float32 mesh resolves such a region; l = 1 is cancelled by the frame force in the run, and the l >= 2 part (what acts) is zero to 1e-8 g_ball.
* **ADR-0007 T1 geometry vs Ewald** (`p6b/t1_ewald_lattice.jl`, Np = 64, L = 64, R_N = L/4, sigma = 0.6, D = 0.04, cached nmax-12 Ewald reference, mesh_factor 3): without subtraction max 7.5e-6 / rms 2.9e-6 (rms g_N).
  Against the DISCRETE Ewald reference the subtracted table is WORSE (3.4e-4 / 8.5e-5), because the unperturbed discrete lattice has a real far field of 3.4e-4 g_N in that geometry, which the discrete reference (the parent's particles) contains and the generator reproduces (generator lattice field vs Ewald lattice field: 2.3e-6 rms diff).
  That field is a discreteness artifact only for a continuum universe (the nested/MUSIC case), where it should go. The consistent test, subtracted table vs (Ewald perturbed - Ewald unperturbed): **max 3.1e-6, rms 1.4e-6**, i.e. no degradation (slightly better). So the subtraction must not be applied for a discrete-particle reference such as the periodic parent of T1-T4 (use `lattice_subtract = false` there). The T4 tables of ADR-0007 were generated before and are unaffected.
* In the P4a production table the stored lattice part is tiny: l = 1 ~ 3e-6 against a net 0.1 (3e-5), l = 2 6e-8 against 0.04.
* Also done on the deep path: the CUDA nested kernel forms the displacement coefficients as `psi + (bulk - mean_psi)` (small difference first, Float64) instead of `(psi + bulk) - mean_psi`. `xc` stays absolute on the host: it only enters through its fractional mesh coordinate (mesh >= 0.1 h^-1Mpc), so Float64 is exact enough at any depth.
  The CPU `ZoomRun` reference still wants absolute tables; it is not used on the deep path (BlockAMR HybridZoom consumes the relative tables).

## 2. DeepDisp provider in the driver (Task 2)
* `DeepZoomSpec` new fields `deepdisp_above = 20`, `deep_pad = 16`, `used_frac = 0.7`, `deep_root_min = 7`, `rtau_source`, `R_N_guess`; `psi_provider = :auto` selects `ZoomLPT.DeepDisp.deepdisp_provider()` (a fresh stateful instance per hierarchy) for levelmax > deepdisp_above and `:music` otherwise.
* `deep_zoom_layout` enforces root >= 128^3 and padding >= 16 for deep hierarchies and grows the padding / the fine tier until `deep_rules_check` passes (finest outside level l_top: R_S + t/2 + margin <= 0.7 G; coarsest inside level: R_T <= 0.7 G); the driver re-checks on the ACTUAL MUSIC patches and errors with the numbers.
  It also errors clearly when MUSIC's "patch larger than half the box" limit makes the rules unsatisfiable (this happened: see Problems).
* **DeepDisp fix (internal, API unchanged):** the provider solved in the TRUE frame, where coarse patches of a target within ~25 h^-1Mpc of the box edge wrap around the periodic boundary (`footprint outside parent`). It now works in MUSIC's stored (shifted) frame, in which every patch is contiguous (the root solve is translation invariant).
* New r_τ source `rtau_source = :nested`: the top-hat profile of the embedded field's own nested δ (pre-pass MUSIC run, iterated until the finest patch covers r_τ).

## 3. P4a setup
* **Descriptor mapping.** `[Panph1,L2,(1,2,3),S1,...]` is REJECTED by PANPHASIA (`iz_abs + iz_per out of range`: valid coordinates are 0 ... 2^L-2, so z = 3 at level 2 does not exist). The smallest valid 128 h^-1Mpc periodic cube containing the T4 cell is `[Panph1,L3,(3,5,5),S2,CH-999,VESPA_P4A_U128]` (two level-3 cells; origin x odd so it is at the lowest level). The T4 box is at offset (211-192, 347-320, 431-320) = **(19, 27, 111) h^-1Mpc**, B1's Lagrangian centre in the universe (19.36847, 27.58944, 111.44943); MUSIC level l of the universe is PANPHASIA level l+2, so universe level 16 = T4's level 18 (512^3 per h^-1Mpc, cell 1.953 kpc/h).
* **Checksum.** `CH-999` means "do not verify" (a wrong number is refused: "Inconsistency in the input panphasia descriptor"). The computed checksums are 1664133439 (T4 descriptor) and 518610269 (universe descriptor); both were used as `CH-999`, as T4 did.
* **Numerical verification** (`p6b/descriptor_check.jl`, `descriptor_check.log`): nested universe 7 -> 16, a 128^3 cube of level-16 cells against the T4 δ at index (universe cell - 512·offset): the high-pass correlation peaks only at zero shift (C = 0.99946; ±1 cell: 0.69; ±2: 0.42); 1 - C = 2e-4-3e-4 for k = 3-12 (cube units), 3.5e-7 at k = 16, <= 1e-9 for k >= 24; amplitude ratio 1.0003 ± 0.003 for all k >= 3 (k = 1, 2 are the long modes the T4 box does not have). The transfer function is the T4 CLASS run itself (`p6b/make_tf_t4.jl`: T = sqrt(P_total/k^ns) from MUSIC's `input_powerspec.txt`), ZeroRadiation = yes; D+ (MUSIC) = growth_D to 8 digits.
* **r_τ(τ = 0.4, z = 20)**: T4 box 57.4 kpc/h -> embedded **81.1 kpc/h (x1.41)** (driver at the actual patch centre 78.8; R_N = 81.5 used). Zone-N particles 106 294 -> 304 722 (x2.87).
* **Layout:** R_N = 0.0815, R_T = 0.163, w = 0.473 (R_S = 0.636; the table is valid to D_max = 0.10 >= D(20) = 0.0607), l_top = 13 (h_top = 15.6 kpc/h = 8 fine cells, `n_amr = 3` in the layout), E_f = 0.289, MUSIC padding 26, topgrid 112^3 (L_dom = 1.75 h^-1Mpc),
  P1d rules: outside level 13 at 0.694, inside level 16 at 0.564 of the inscribed spheres. 2 437 032 hybrid particles, all at level 16 (E_f > R_T: **no coarse inside shell**, the 0.7 rule forces the fine patch beyond R_T), 30.2M zone-S elements. Outside filter k_c = 0.4 k_Nyq(l_top) = 80 h/Mpc (T4's choice relative to its shell lattice).
* **Preparation time** 1405 s: 4 MUSIC jobs 86 + 64 + 86 + 64 s (16 threads), DeepDisp 1017 s (CPU, inside + outside, 43M cells each), GPU table 77 s (2.4 GB). Exploratory preparations before it (pad/AMR/filter variants, one crash on a scoping bug) cost about 3 more hours of CPU.
* **GPU time:** runs 104 s (2 AMR levels), 126 s (3 AMR levels), 123 s (diagnostic variant) + tables 77 + 85 s + the lattice tests (~5 min): about 12 GPU-minutes in total, all below 2.3 GiB.
* The run (`p6b/run_p4a.jl`) uses T4's own step list (200 steps, z = 30, 25, 20 exact nodes). The headline run has **3 AMR levels** (finest AMR cell 1.95 kpc/h = T4's mesh cell); the 2-level run (3.9 kpc/h) is kept as a resolution control.

## 4. Pipeline sanity checks
| check | 2 AMR, k_c = 80 | 3 AMR, k_c = 80 | 3 AMR, k_c = 1.57 |
|---|---|---|---|
| C1 completes | yes | yes | yes |
| C2 mass drift | 6.6e-8 | 7.8e-8 | 5.8e-8 |
| C3 particles in the box (u range) | 0.39-0.58 | 0.38-0.58 | 0.38-0.58 |
| C4 frame vs table | 7e-15 / 3e-13 | same | 7e-15 / 3e-13 |
| C6 sum V | exact | exact | exact |
| C7 refined blocks on every level | yes | yes | yes |
| C8 coarse particles in refined blocks | 0 of 0 | 0 of 0 | 0 of 0 |
| **C5 CoM of the R_T particles vs frame, max / R_N (floor 0.5)** | **0.87 FAIL** | **0.92 FAIL** | **1.15 FAIL** |

**C5 fails in all three runs, so the frame is NOT self-consistent.** The CoM of the particles lags the LPT frame monotonically from the first step (0.002 R_N at step 8, 0.15 at z = 50-ish, 0.9 at z = 20), opposite to the frame's motion (cos = -0.986): at z = 20 the frame has moved 0.115 h^-1Mpc, the particles' CoM only 0.041 (36 %).
For the T4 zone-N set the CoM moves 0.038 in the periodic box and 0.048 in P4a, i.e. the particles do NOT acquire the long-mode bulk flow (expected +0.067). It is independent of the AMR depth (2 vs 3 levels) and gets worse with the cleaner outside filter k_c = 1.57 (there the shell's mean relative ψ1 is a uniform -1.65 h^-1Mpc, because the bulk 1.7 h^-1Mpc of this peak comes from modes 1.6 < k < 80 h/Mpc that the filtered outside lacks; with k_c = 80 the shell offsets are 0.2-0.75 and gradient-like).
The lattice subtraction is not the cause (its l = 1 is 3e-5 of the net). I did not find the cause; the table's l = 1 / frame force closure for this target is the first suspect (P6a's shallow case passed with a 0.23 h^-1Mpc bulk flow and the MUSIC provider, no lattice subtraction, a smaller shell).
**Consequence: the comparison below is a demonstration of the pipeline's output, not a trustworthy measurement of the long-mode effect.**

## 5. P4a results (Lagrangian set s < 0.1148 h^-1Mpc about B1, same particles in both runs, FoF b = 0.2, particle mass 946 Msun; figures `P6b_P4a_summary.png`, `P6b_P4a_frame.png`)
| quantity | T4 periodic | P4a 3 AMR (k_c 80) | P4a 2 AMR | P4a 3 AMR k_c 1.57 | expectation |
|---|---|---|---|---|---|
| FoF N, z = 30 | 1 | 3 | 1 | 3 | few |
| FoF N (mass), z = 25 | 263 (2.5e5) | 525 (5.0e5), x2.0 | 37 (3.5e4) | 502 | more massive: yes (x >= 1.3) |
| FoF N (mass), z = 20 | 1317 (1.25e6) | 2739 (2.6e6), x2.08 | 1540 (1.5e6), x1.17 | 2744 | x1.2-1.7: **exceeded** |
| T4's 1317 B1 members inside the P4a group, z = 20 | 1317 | 1313 | 1179 | 1291 | |
| first FoF group >= 32 particles (z) | ~26.9 (3-snapshot bracket 30-25) | 28.8 (dense) / 27.7 (same 3 snapshots) | 25.1 | 28.7 | earlier by 1-3: **+1.9 (dense), +0.8 (3 snapshots)** |
| halo centre - COM(T4 zone-N set), z = 20 / 25 / 30 [kpc/h] | 3.1 / 4.2 / 3.3 | 4.3 / 2.5 / 4.4 | 4.6 / 2.1 / 3.4 | 4.1 / 2.6 / 0.8 | ~kpc, similar: **yes** |
| frame: COM(zone-N set) - q_c, z = 20 [h^-1Mpc] | 0.038 | 0.048 | 0.052 | 0.032 | LPT frame says 0.115 |
| N(<57.4 kpc of the halo centre), all fine particles, z = 30 / 20 | 140 871 / 163 366 | 157 093 / 191 503 (x1.12 / x1.17) | | | x(1 + D·δ_L) = 1.10 / 1.15: **yes** |
| fraction of T4's zone-N set inside the halo, z = 20 | 0.012 | 0.026 | 0.014 | 0.026 | larger: yes |
| profile rho(r)/rho_T4, z = 20, r = 4-28 kpc/h | 1 | 1.15-1.32 | 1.15-1.5 | 1.15-1.32 | inner within 20 %, outskirts +15-35 %: inner **+25-30 %**, outskirts +20 % |
| profile ratio z = 25 | 1 | 1.06-1.15 | | | |
Reading (with the C5 caveat): at matched force resolution the embedded halo is about twice as massive at z = 20-25 and appears ~2 redshift units earlier, as the +0.15 long-mode overdensity predicts qualitatively (the size of the mass excess is larger than the spherical-collapse estimate 1.66, the timing matches it).
The sample is also resolution sensitive: with the 3.9 kpc/h finest AMR cell the halo forms ~3.7 z-units later (N = 37 vs 525 at z = 25), so any T4-vs-P4a statement needs the matched 1.95 kpc/h cell; the outside filter (1.57 vs 80 h/Mpc) changes none of the halo numbers within a few percent.
The density within 57 kpc/h of the centre is higher by the factor expected from the long mode, which supports the density side of the embedding, whereas the bulk-flow side fails (C5).

## 6. Problems
1. **C5 / frame lag (above): unresolved. P4a is not a validated result.** Suggested next steps: (a) check the table's l = 1 + S-shell pull against the frame acceleration for this target (identity test at several D); (b) rerun the shallow P6a case with DeepDisp and lattice subtraction to see whether either changes C5; (c) a COM-tracking frame (feedback) instead of the pure LPT frame.
2. **The P1d 0.7 rule vs the table validity vs MUSIC limits.** Validity to z = 20 needs R_S ~ 0.5-0.7 h^-1Mpc for R_T = 163 kpc/h (the filtered-LPT zone-N elements stretch and the F elements fall in); the 0.7 rule at the zone-S level then needs a level-l_top patch of 0.75-1.1 h^-1Mpc, which with MUSIC's "no level-8 patch above half the box" limit (padding <= 31 in a 128 h^-1Mpc box) is only possible with a coarser l_top (3 AMR levels in the layout, not 2) or a fine patch of 0.37 h^-1Mpc (84M cells, 33 min of DeepDisp). Task asked for 1-2 AMR levels; the layout uses 3 and the headline run 3.
   The validity D_max also varied between hierarchies built from the same field (0.07 vs 0.04 at w = 0.31) for a reason I did not identify.
3. DeepDisp costs ~17-33 min per hierarchy of 43-84M cells (CPU, single thread-limited, shared machine).
4. T4's "first collapse" comes from only three snapshots; the z_first comparison is bracket-limited for T4.
5. Expectation misses: the mass ratio at z = 20 is 2.1 (predicted <= 1.7); the profile excess is +25-30 % in the core (predicted within 20 %).
6. The lattice subtraction must be switched off for discrete-parent references (see section 1).
7. Not done: CPU-reference `ZoomRun` conversion (unused on the deep path).

## 7. Tests
See the end of this file.

## Test status
ZoomLPT CPU suite: full run 451/452 (one bound in a P6a bookkeeping test exceeded by the new pad-33 deep hierarchy); fixed by pinning that test to the P6a layout (`deepdisp_above=100`), `test_deepzoom.jl` re-run green (new P6b testsets included); `test_generator.jl` Chebyshev test updated to the subtracted reference. BlockAMR suite (cpu + cuda): 776/776.

## P6c: the C5 cause (found and fixed)
**Cause:** in `hybrid_compute_accel!` the far-field potential Φ_ext was evaluated only within the particles' radius (+4 cells). The refined levels take their Dirichlet rings from the topgrid φ, and the refined union (n_amr = 3 layout: level-1 tiles of 8 h_top plus nesting blocks, half-width ~0.27 h^-1Mpc) reaches beyond the particles (R_T + drift ~0.18-0.25). The rings therefore carried NO Φ_ext, and after the first regrid (step 4) every particle gathered at a refined level lost the whole l >= 1 outside force (the frame force stayed): the CoM was left with ~75 % of the frame force uncompensated.
P6a's shallow run had a fine tier larger than the union, so it was unaffected. It is independent of the provider, the lattice subtraction and the filter (as the C5 table showed). **Fix** (`BlockAMR/src/zoom_hybrid.jl`): Rev is extended to the farthest corner of the level-1 union.
**Identity checks** (`scripts/p6c/identity.jl`, `decompose.jl`; P4a table, 3-AMR setup): at a_start, ⟨p'⟩/|p_f| = 2.7e-15 (all particles; the p_f weights D', a³E, n·D^(n-1) are identical; the ψ_rel is relative to the R_T mean, so ⟨ψ_rel⟩ = 0 exactly; the zone-N sub-sphere has ⟨p'⟩ = 3.5e-5 vs |p_f| 4.3e-4, a real differential motion).
Mean acceleration (all particles, physical): self 5e-10 (zero), shell 1.3e-3/-1.7e-3/1.7e-3, hole 1.4e-8, table Φ_ext 5.6e-3/9.4e-4/7.2e-3 (l = 1; its lattice part 2e-6), frame force -6.9e-3/7.5e-4/-8.8e-3: **total = 0.4 % of |g_frame|** at a_start, 1.0 %, 4.6 % at a = 0.01, 0.02, 0.0476 (fixed-IC positions): the LPT identity (outside l=1 + S net = frame acceleration) holds.
Topgrid-only evolution (no AMR) never lagged (CoM 0.014 R_N at z = 20); with AMR the ext term dropped to 1e-8 right after the first regrid (decompose.jl, steps 4 -> 5), which located the bug. Ablations of provider / lattice subtraction on the shallow case were therefore not needed (the lag was reproduced and removed on the P4a setup itself).
**Regression:** `scripts/p6c/regression.jl` (⟨p'⟩ identity, ⟨g'⟩/|g_f| < 0.02 at a_start and < 0.1 after regrids, CoM < 0.05 R_N after 48 steps; fixed run: 1e-4 R_N; pre-fix it gives 0.047 R_N at step 64 and the force imbalance 0.75) passes; BlockAMR suite 776/776.
**P4a rerun (3 AMR, k_c = 80):** C1-C8 all PASS, **C5 max 0.014 R_N** (was 0.92); the particles' CoM now follows the bulk flow (frame 0.115, CoM of the T4 zone-N set 0.123 h^-1Mpc). Halo numbers hardly change: FoF N at z = 30/25/20 = 4/628/2503 (before 3/525/2739; T4 1/263/1317); z_first(N>=32) = 28.8 (28.8); profile ratio P4a/T4 at z = 20 = 1.14-1.32 (1.15-1.32), z = 25: 1.10-1.17; halo centre minus zone-N COM 3.7/4.4 kpc/h; so the earlier comparison stands: ~2x more massive (x2.4 at z = 25, x1.9 at z = 20), ~2 redshift units earlier, +20-30 % density. Earlier tables in sections 4-5 are superseded for C5 and the frame row (COM displacement now 0.12, not 0.048); the mass excess is quoted above. Logs: `run_p4a_amr3_fixed.log`, `analyze_amr3_fixed.log`, outputs `p4a/*_amr3_fixed.h5`.
