# P6a (ADR-0008): deep-zoom integration (region sizing, frame-relative interfaces, target selection, shallow AMR run)

Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p6a/` (`shallow/` = the AMR case, `select/` = parent PM + FoF, logs `*.log`, `*.out`).
Code: `lib/ZoomLPT/src/{deepzoom,schema,generator,musicfields}.jl`, `lib/BlockAMR/src/zoom_hybrid.jl`, `lib/BlockAMR/ext/BlockAMRZoomLPTExt.jl`,
`lib/ZoomLPT/scripts/p5_driver/{prepare_deep_zoom,run_hybrid_zoom}.jl`, `lib/ZoomLPT/scripts/p6a/*`, tests `lib/ZoomLPT/test/test_deepzoom.jl`.

## 1. MUSIC region sized by the zone-S radius
* `deep_zoom_layout(spec, R_N, w)` (pure, tested) fixes everything from R_N and the zone-S width `w`:
  `l_top = lmax − n_amr`, topgrid spacing `h_top = dx(l_top)` (so AMR level `n_amr` has the fine particles' cell size), `R_S = R_T + w`, `t = 4 h_top`,
  `R_cov = R_S + t/2 + 2 h_top`, the fine tier half-extent `E_f`, the MUSIC `padding`, and `NB`, `L_dom = NB h_top = 2.4 R_cov`.
* MUSIC2 builds level ℓ−1 as the child patch halved plus `padding` cells (mesh.hh). `music_patch_extents` gives the guaranteed half-extent of every level;
  `padding` is the smallest integer ≥ 8 for which level `l_top` reaches `R_cov`. Only coarse levels grow (the finest patch stays ~R_N). Verified against an
  Int128 emulation of MUSIC's rule (hierarchy to level 48) and against real runs (the driver warns if a patch is below the guarantee; none did).
* **The driver iterates w first.** layout(w) → 4 MUSIC jobs → sources → grow w ×1.2 until `nested_valid_range` reaches D(z_end) (zone-S coverage not enforced during this probe) → if w grew, re-size and rerun MUSIC.
  Shallow case: w = 2.506 (D_max 0.040) → 3.007 (D_max 0.070 ≥ D(z=20) = 0.0607); two MUSIC passes. The table now covers the full z = 50 → 20 (P5's table was cut short at D_max).
* AMR-aware tier size (found by running, see §4): the level-1 refined region reaches `max(R_N/2, 8h_top) + 8h_top + 2h_top + 0.1R_N` (16-cell blocks + one nesting block), so `E_f` is at least that;
  otherwise heavy particles land in refined blocks.
* `nested_setup` now never sees a coarse cell in zone S: zone-S elements per level [7..11] = [0, 0, 76290, 690463, 1507856] (P5: root-level cells reached zone S).
* **MUSIC2 bug found and worked around** (`region_generator.cc`): `std::remove_if(...)` without `erase` leaves the last k characters duplicated (k = removed blanks), so `ref_center = a, b, 0.1631`
  is read as `c = 0.163131` (a 3e-5-of-box shift = 0.0031 Mpc/h). This was the "3e-3 Mpc/h patch-centre offset" of the P5 deep dry run (3000 R_N for a microhalo!). The driver now writes the triples without blanks;
  the patch centre is then within 1 finest cell of the target at every depth tested. (The source fix on `music2-deep` is a 3-line `erase`; not applied: P1/P1c own that tree. P1c's own configs should avoid blanks too.)

## 2. Frame-relative interfaces (old data still readable)
* **Table** (`zoomlpt-table/1`, new optional attrs): `/frame x_c_frame = "relative"` stores `x_c − q_c`; `/shell psi_frame = "relative"` stores `ψ_n − m_n` (m_n = `criterion["mean_psi"]`).
  Absent attrs read as `"absolute"` (checksums of old files unchanged). `generate_table_nested(...; rel_frame = true)` (the driver's default); helpers `table_xc_rel/abs`, `table_mean_psi`, `shell_psi_rel`
  (converts old nested tables on the fly; lattice-generator tables, which have no mean_psi, keep the absolute path). `table_eval` still returns the absolute x_c.
* **Exact origin**: `lattice_origin(m, l)` = Int128 `idx2 = 2·start + n` of q_ref; stored in the table criterion and in `ics.h5` (`q_ref_idx2` string). `nested_sources(...; origin)` computes
  qrel = (n + ½ − f)·dx with the exact fraction f (without it f is good to 0.02 cell at level 48). `lattice_absolute_position` returns (Int128 cell, Float64 fraction), checked against BigFloat.
* **ICs**: `hybrid_particles` returns `xrel = x − x_c(a0)`, `prel = p − p_f(a0)` from the *stored local* ψ (bulk never enters), `x_c0_rel`, plus the legacy absolute fields. `read_deep_zoom_ics` returns them (`prel = nothing` for old files).
* **BlockAMR**: `HybridZoom(...; x_rel, p_rel)`; the window, the shell offsets (`dq = 0` for relative tables), `cb`, the frame force all use positions relative to q_c; the legacy `x`, `p` (world) form and
  absolute-ψ tables still work (`dq = −(x_c − q_c)` instead of a minimum image). `hz.W`, `hz.xc`, `hybrid_positions` remain world (q_c + relative, Float64, bookkeeping only);
  new `hz.Wq`, `hz.xcq`, `hybrid_positions_rel(hz; to = :frame|:frame0|:target)`, `hybrid_momenta_rel`. `ZoomSpec` gains `q_c`, `frame_rel`, `origin`.
* Not changed: the CUDA far-field kernel (`ZoomLPTCUDAExt` line ~1613) still forms `(ψ + bulk) − mean_ψ` in Float64 (1e-16 Mpc/h absolute, 3e-4 of a level-48 cell; harmless for a table whose consumers are Float32), and `ZoomRun` (CPU reference) still wants absolute tables.

### Deep tests (levels 7..48, 100 Mpc/h, target (39.55, 33.5, 16.31), finest cell 3.55e-13 h⁻¹Mpc) — `test_deepzoom.jl` (CPU) and `scripts/p6a/deep_gpu_test.jl` (GPU); criteria were frozen in the script header
| test | result |
|---|---|
| layout guarantees vs the Int128 emulation of MUSIC's rule, 41 levels | pass; `nested_setup` finds zone S covered (no coarse cell) |
| qrel at level 48 on a cell corner | exact to 1e-6 cell (Float64 q_ref alone: 0.01–0.02 cell) |
| bulk ψ (5, −3, 2 h⁻¹Mpc) added: xrel, prel | bit-identical to bulk = 0 |
| IC file write/read, `lattice_absolute_position` vs BigFloat (idx2 up to 2⁹⁰) | exact / < 1e-6 cell |
| C1 round trip IC → HybridZoom(x_rel) → `hybrid_positions_rel(:frame0)` | 2.7e-18 h⁻¹Mpc = 2e-8 L_dom = 7.6e-6 finest cells (Float32 box resolution); absolute Float64 route: 0.01 cell |
| C2 shell deposit with bulk (0.31, −0.27, 0.12) h⁻¹Mpc vs bulk 0 (frame 3e10 finest cells away) | relative table: max Δρ/ρ = 6.4e-7 (Float32 level). Legacy absolute-ψ table: **fails** ("shell within 2 cells of the box edge": its Float32 ψ is off by ~1e5 cells) |
| C3 uniform lattice + table shell + analytic hole (table a_lm excluded, see below) | max\|g\| with hole / without = 5.5e-3 (frozen floor 1e-2; P3 had 4.5e-5 with a fine ideal lattice; here the particles are single-level cells of size h_top/8 against a 48³ topgrid) |
| C3 8 KDK steps, a 0.0196 → 0.0235 | rms displacement 3.6e-4 finest cells, COM 9e-6 (floors 0.1, 0.02) |

**Finding (not fixed, for P6):** the generated far field a_lm of the *uniform* lattice (ψ = 0, which should be exactly zero) gives max\|g\| = 2.8e-6 h⁻¹Mpc units, 4e5 × the self-gravity scale of
the domain. The probable cause is that root-level cells enter as point masses (a lattice not symmetric about q_c has a spurious dipole/quadrupole; the continuum answer is zero); not diagnosed term by term. In a real zoom the
l = 1 part is supposed to cancel the frame force, so a deep run needs this removed (e.g. subtract the table of the unperturbed lattice, which has the same discretisation). That is why C3 excludes the a_lm.

## 3. Target selection (`scripts/p6a/target_select.jl`, `prepare_deep_zoom`)
`DeepZoomSpec.target` modes: (a) `(; centre = (x,y,z))`; (b) `(; halo = (; mass_bin = (Mlo, Mhi), z, pick = :most_massive | :most_isolated, level = 8, nsteps, b, minnp, iso_frac))`;
(c) `(; mass, select = :peak)` (unchanged). Mode (b): unigrid MUSIC parent (1LPT + 2LPT, level 8 = 256³), **GPU periodic PM** (`gpu_periodic`, 60 steps z = 50 → z), the grid-linked FoF of `scripts/t2a/fof.jl` (b = 0.2, ≥ 32 particles),
choice by mass bin; `:most_isolated` maximises d_iso/R₂₀₀ (distance to the nearest halo with M ≥ 0.3 M). The Lagrangian centre (mean of the members' lattice positions) is the zoom `centre`.
Real parent (100 Mpc/h, particle mass 5.1e9 M☉/h; PM 33 s, 9358 halos ≥ 32 particles, largest 1.5e15): bin [1e11, 1e12], 6215 candidates:
* `:most_massive`: M = 1.00e12 (195 particles), R_L = 1.41, Lagrangian centre (6.287, 36.570, 9.929), d_iso/R₂₀₀ = 3.5;
* `:most_isolated`: M = 2.72e11 (53 particles), R_L = 0.91, centre (46.282, 18.171, 38.653), d_iso/R₂₀₀ = 58.7.
The parent only resolves M ≳ 1.6e11 M☉/h; a bin below that errors with the resolved range.

**Hierarchical selection (extreme targets).** A parent PM cannot see a 1e-6 M☉ target (particle mass 5e9). The selection is staged: stage k selects a (sub-)halo in the output of stage k−1
(`select_subtarget`: FoF of the fine-tier particles of the zoom output, reusing `fof_halos` in an embedding box, returning the Lagrangian centre q_ref + mean qrel); that centre is the next `DeepZoomSpec.centre`. Each stage resolves
≈ 3 decades of halo mass (fine-tier particle mass × 32 .. the stage's R_N sphere), so 1e-6 M☉ from a 100 Mpc/h parent needs ~4–5 stages; the final stage is a plain `centre` zoom.
Tests: `scripts/p6a/target_tests.jl` (5/5: clump recovery, mass bins, isolation choice, periodic centre). Stage 2 on the real shallow output (z = 20, fine particle mass 1.0e7 M☉/h): **no FoF group of ≥ 8 fine particles exists
at z = 20** (the 1e11 M☉ region is still δ_lin ≈ 0.9), so there is nothing to select there; the stage-2 selection needs a stage-1 output at lower redshift than the table validity D_max = 0.07 (z ≈ 13) allows with this shell. Stage-2
therefore is implemented and unit-tested but not demonstrated end to end on a real collapsed output.

## 4. Shallow end-to-end case with AMR (1e11 M☉/h, z = 50 → 20, levels 7–11, n_amr = 2)
Preparation 410 s (2 MUSIC passes, table 44 s GPU); layout: h_top = 0.195 (= 4 dx_fine), NB = 96, L_dom = 18.75, MUSIC padding 14, fine tier E_f = 3.71 (2.14M fine + 1.8k level-10 particles, ΣV 251.31 vs ball 251.46).
Run: 40 steps, 55 s (1.4 s/step), 0.8 GiB, static must-refine mesh driven by the fine particles with |q − q_c| < R_N/2 (`dm_criterion`, `must_refine_lmax = 2`, `fine_idx`).
| check | result |
|---|---|
| C1 completes | yes |
| C2 mass drift | 4.7e-9 (floor 1e-4) |
| C3 particles in 0.05 < u < 0.95 | u ∈ [0.295, 0.708] |
| C4 \|W + L/2 − x_c\|, \|x_c − table\| | 3.6e-15, 1.4e-13 (floors 1e-9, 1e-6) |
| C5 CoM − x_c | ≤ 0.001 R_N (floor 0.5) |
| C6 ΣV, frame motion | equal; x_c moves 0.227 h⁻¹Mpc |
| C7 refined blocks on levels 1, 2 | 64, 34 blocks |
| C8 coarse (level-10) particles inside any refined block at the end | **0** of 1788 (fine particles in refined tiles: 1.95M of 2.14M at level 1) |
| C9 refined level-1 volume / fine bbox volume | 0.63 |
Two earlier configurations failed C8 and led to the AMR-aware tier size: with E_f = 2.35 (R_N + 8 dx) all 152k heavy particles sat in refined level-1 blocks (216 blocks); E_f = 3.42 left 66 of 15174 (infall carries tier-10
particles into the ±2-block level-1 footprint). The mesh is a *static* must-refine mesh, which is what "refinement only where fine particles are" means here; density-driven refinement of the collapsing core (z < 20) is not exercised.
Particle resolution: AMR level 2 has dx_fine, so the fine particles are resolved. Cost: level-1 footprint is ≥ 4 blocks wide, so the fine tier must be ≳ 1.9 R_N here — about 2× the P5 particle count.

## Problems / open
* Far-field a_lm of the uniform lattice is not zero (see §2); must be fixed or subtracted before a deep production run.
* The Julia CUDA far-field and `ZoomRun` were not converted to relative frames; `ZoomRun`/old tables unaffected.
* The MUSIC `remove_if` bug should be fixed in the `music2-deep` source.
* A deep (> 25) run still needs the P1c ψ provider (`spec.psi_provider`); the P6a layout + relative path were exercised to level 48 only with synthetic (zero local ψ) hierarchies.
* Stage-2 selection not demonstrated on a collapsed real output (§3).

## Test status at the end
ZoomLPT CPU/GPU-generator suite 435/435; BlockAMR suite (cpu + cuda) 776/776; P3 GPU unit tests 19/19 (unchanged scripts, legacy world-coordinate / absolute-ψ paths); `deep_gpu_test.jl` 6/6; `target_tests.jl` 5/5. Logs in the p6a data directory.
