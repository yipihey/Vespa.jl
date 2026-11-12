# P5 (ADR-0008): end-to-end deep-zoom driver

Code: `lib/ZoomLPT/src/deepzoom.jl` (DeepZoomSpec, r_τ helpers, hybrid particle set, IC writer/reader), `src/musicfields.jl` (provider-aware `nested_sources`), `src/generator.jl` (`nested_valid_range`, `Drange = :auto`, `D_end`), `src/schema.jl` (`shell_q_frame`, `shell_qrel`), `scripts/p5_driver/{prepare_deep_zoom,run_hybrid_zoom,shallow_case}.jl`, tests `test/test_deepzoom.jl`. Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p5/{shallow,dry33}/`.

## Requirements carried over from P2
(a) **Shell q relative.** `ZoomTable.shell_q_frame` (`/shell` attr `q_frame`): `"relative"` = `q - q_c` as Float64, built from exact integer lattice offsets and the fraction of `q_c/dx` (`(n + 1/2 - f) dx`); the error is 1e-16 of the DISTANCE, and |q - q_c| is at most ~10^3 cells of the finest shell level, so it is exact to 1e-13 cell at any level up to 48 (an integer index + fraction would add nothing). Old files (no attr) read as `"absolute"`. Consumers call `ZL.shell_qrel(table)`; BlockAMR's `zoom_spec` was changed to do so (one hunk in `BlockAMRZoomLPTExt.jl`, P3's file). `generate_table_nested` writes relative by default (`q_frame="absolute"` available). `ZoomRun` (zoom.jl, the CPU reference PM) still expects absolute q.
(b) `q_ref` = `music_level_center(m, levelmax)`; the driver also re-centres `ref_center` once if the patch is off by more than a quarter levelmin cell (observed offsets: 1 finest cell, i.e. grid quantisation).
(c) `nested_valid_range(NS; rho=0.7)` -> D_max with R_valid(D) >= r_N(D)/rho; `generate_table_nested(...; Drange=:auto | D_end=...)`: auto = (D_start, 0.9 D_max); an explicit `D_end > D_max` errors with the numbers. The driver grows the shell width w by x1.2 until D_max >= D(z_end) (shallow case: w/R_T 0.64 -> 1.1; the plain 0.64 rule was invalid already at D = 0.02 for a collapsing 3 R_L region).
(d) **Displacement provider.** `nested_sources(m1, m2; q_ref, D, provider = :music | f)`. `:music` errors for levelmax > 25 (message names the provider). Function signature for P1c:

    psi_provider(ld) -> (psi1, psi2, V1, V2)
    ld = (; level, dx, n::NTuple{3,Int}, start::NTuple{3,Int64} (TRUE-frame lattice start, mod 2^level), shift, boxlength, delta (nx,ny,nz) linear delta at D=1 (= rho/D),
           q_ref, D, order, first::Bool)
    psi1, psi2 :: Array{Float64,4} (nx,ny,nz,3), Mpc/h at D=1, our sign (x = q + D psi1 + D^2 psi2); psi2 may be `nothing` when order = 1
    V1, V2     :: 3-vectors, the level's own value of psi at q_ref, with psi_abs(x) = psi(x) + V   (P1c's frame-relative psi_l' and V_l)

Called once per level in increasing order (stateful correction-form solver keeps the previous level). The finest level's V becomes `NestedSources.bulk` (the target's absolute ψ, used for the frame); coarser levels are shifted by V_l - V_fin, so every stored array has the magnitude of the local modes. `NestedSources` also keeps `delta`. Tested with a wrapper that reproduces `:music` to 1e-12.

## Driver
`DeepZoomSpec(; name, descriptor, boxlength, zstart, cosmology, transfer, levelmin, target = (; mass) | (; centre), z_end, tau, shell_factor = 2, w_factor, fine_per_RN, levelmax, parent_level, filter_kc_fac, ...)`;
`prepare_deep_zoom(spec; workdir, dry_run, n_steps)` (script layer, because it spawns MUSIC; MUSIC2-deep lib `p1/build-deep/libmusic_capi.so`, ZeroRadiation = yes, one job at a time with a pgrep wait, dc_fix automatic):
1. T(k): inside = full table (EH here, or the CLASS/WIMP `camb_file` from `deep_ics/make_tf.jl`), outside = T·W (columns 2,3,7,11,12, σ8 recalibrated by the integral ratio).
2. Parent unigrid run (level 9): target = highest top-hat(R_L) linear δ (a Lagrangian peak list of one; not a halo catalogue), R_N = r_τ(τ, D(z_end)) from the T4 first-crossing rule on the top-hat profile of the parent δ, R_T = 2 R_N, levelmax from `fine_per_RN` = 37 cells per R_N, finest MUSIC patch 2(R_N + 8 dx)/L.
3. MUSIC inside 1LPT/2LPT (full T) and outside 1LPT/2LPT (T·W), identical region (layouts compared).
4. Hybrid particle set from the INSIDE nested cells with s < R_T (levels = single / 2^3 / 4^3 ... masses; positions relative to the frame centre; `ics.h5`, format `deepzoom-ics/1`; `read_deep_zoom_ics` is the MUSIC-nested reader for `HybridZoom`, returns the same fields as `read_hybrid_ics`).
5. Outside table: frame = inside mean ψ over s < R_T; h_top = coarsest cell touching zone S; GPU `generate_table_nested`.
6. `run.toml` (BlockAMR config: NB, L = NB h_top, steps, table, ics) and `provenance.toml` (spec, descriptor, MUSIC configs + log heads incl. domain shift + build_info + ic sha256, D+ values, filter, table checksum).
`run_hybrid_zoom.jl <workdir>` runs it in `HybridZoom` on the GPU.

## Validation (criteria frozen before the run; see also the header of `run_hybrid_zoom.jl`)
(i) shallow end-to-end: M = 1e11 Msun/h in 100 Mpc/h, levels 7-11, z_start 50 -> z_end 20. Criteria: C1 completes (no box-edge error); C2 deposited mass constant to 1e-4; C3 all particles in 0.05 < u < 0.95; C4 W + L/2 = x_c to 1e-9 and frame = table Chebyshev; C5 particle CoM within 0.5 R_N of x_c; C6 ΣV equals the IC file.
Result: prepare 137 s (MUSIC jobs 6-8 s each). R_L = 0.652, peak δ_lin = 14.5, r_τ(0.4) = 1.958 = 3.0 R_L, R_T = 3.916; 1,061,471 particles (940,520 / 116,475 / 4,476 at levels 11/10/9), ΣV = 251.316 vs ball 251.461 (cell-centre rule); outside table 182,517 shell elements, D in [0.02, 0.0607], l_max 24, 40 s. Run: 40 steps, 25 s (0.63 s/step), 1.9 GiB; C1-C6 all pass (mass drift 4.2e-7, u in [0.352, 0.656], frame error 0, CoM - x_c <= 0.002 R_N, x_c moves 0.23 h^-1 Mpc).
(ii) deep dry run (levelmax 33, R_N = 1e-6 h^-1 Mpc, 86 fine cells per R_N): MUSIC2-deep inside + outside 1LPT run (22 s), layouts agree, `q_ref` found (centre offset 3e-3 Mpc/h, one finest cell is 1e-8), and `nested_sources` refuses with: "provider = :music is only allowed for levels <= 25 ... this hierarchy reaches level 33. Pass a function provider (P1c ...)". The production path completes once a P1c provider is passed as `spec.psi_provider`.

## Caveats
- The shallow table has h_top = 0.78 (root-level cells reach zone S after the w growth), so the topgrid (32^3, 25 h^-1 Mpc) resolves the 0.049 fine cells only through AMR; the run used `amr_levels = 0`, i.e. it validates plumbing and bookkeeping, not halo structure. MUSIC's region is sized by R_N; making zone S fine needs a region sized by R_S (follow-up).
- BlockAMR's shell ψ and `dq = q_c - x_c` are absolute Float32/Float64 numbers: fine to ~level 25, for deeper zooms the shell ψ should be frame-relative (ψ - m) with dq dropped (a P3 change, flag `shell_psi_frame`).
- `HybridZoom` takes WORLD Float64 x: exact to ~1e-14 h^-1 Mpc, fine to level ~35; the IC file keeps exact relative positions.
- Target selection is a peak of the parent field, not a catalogue halo.
