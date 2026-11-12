# P2 (ADR-0008): hierarchical outside table from MUSIC2 nested levels

Code: `lib/ZoomLPT/src/musicfields.jl` (NestedSources, nested_sources, nested_from_unigrid, music_level_center), `src/generator.jl` (NestedSetup, nested_setup, generate_table_nested, far_field_nested, nested_mask), GPU engine in `ext/ZoomLPTCUDAExt.jl` (`gpu_far_fields_nested`), scripts in `scripts/p2_nested/`, tests in `test/test_generator.jl` and `scripts/p2_nested/test_gpu_nested.jl`. Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p2/`.

## API
    src = nested_sources(m1, m2; q_ref, D)              # m1/m2 = read_music_generic of the 1LPT/2LPT runs (shift from the log), D = music_dplus_start
    NS  = nested_setup(src; R_N, w|R_S, h_top, t=4h_top, R_out=0.4L, t_out=0.05L, l_max=24, mean_psi=nothing, normalize_profile=true)
    tab = generate_table_nested(NS; N_t=16, Drange, device=:gpu|:cpu)   # == generate_table(NS; ...)
Elements = own cells (interior minus the child footprint) of every level, V = dx^3, Float64 positions relative to q_ref built from exact integer lattice offsets. Zone S coverage by cells with dx <= h_top is checked and errors clearly. Far field: direct sum over all levels (inner), PCS remainder + image correction on the periodic box (any level with remainder weight is deposited; count in `info.n_rem_nonroot`, 0 in the MUSIC cases), profile normalised to the discrete weight sum (default). Frame: `mean_psi` input, else zone-N mean of the source (`nested_mean_psi` on the inside run's sources gives the inside frame). Schema: `/lpt` level_offsets/sizes/dx = zone-S shell elements per level (levelmin first); `criterion` carries nest_levels, nest_dx, nest_own/shell/inner/rem, nest_n, nest_start. `/shell/q` is absolute (q_ref + qrel, Float64).
Device: per-D positions (Qhi + (D A + D^2 B)) + Qlo in Float32 with A,B = psi_n - m_n precomputed in Float64; Kahan warp direct sum, PCS atomics, CUFFT, host Float64 projection.

## Validation
1. Bookkeeping (restriction of a unigrid Np=32 field; criteria in `synth_check.jl`): tiling 0; one-level hierarchy reproduces ZoomSetup alm to 1e-16 (b: pass). Criterion (c) as first stated (3e-3) was wrong: restriction replaces cells by point masses, error is intrinsic and scales as dx^2: 4.0e-3 (root dx 4) vs 1.3e-2 (dx 8), ratio 3.3. Criterion revised accordingly (and in the unit test). In MUSIC use the filter k_c <= 0.5 k_Nyq(levelmin) so root cells are resolved. GPU vs CPU nested: 2.8e-5 rms g at D=0.02, <=5e-6 beyond (criterion 3e-5, pass).
2. MUSIC nested (7->9, q_ref=(37,52,44), L=100, fresh descriptor, k_c=2.01, R_N=5, R_S=8.3, h_top=0.195, R_out=40) vs unigrid 512^3 (existing generator, same fields), common frame, D<=0.46 (valid range; R_valid>5.9). Full table: `compare_AU.txt`.
   - A-U table Delta g = 1.7e-3 rms g_N (2.5e-3 at D=0.46; max over points 2.6e-3), ~1.0% of the l>=2 tide; linear in D; 80% of it is the uniform (l=1) part.
   - B-U (same layout filled with restricted unigrid psi, pure bookkeeping): 2.4e-4 (criterion 2e-3, pass). A-B (MUSIC nested fields): 1.9e-3.
   - Split of A-B by source distance (direct-sum bins): s in [7.9,15): 1.3e-3; [15,25): 6e-4; [25,42.5): 1.1e-4; remainder+image: 1.2e-5. Near zone S shell (A vs U, psi1 differs 0.64% rms, psi2 1.75%): 1.65e-3; shell+table combined 2.5e-3 (valid D<=0.06; shell multipole invalid beyond). Profile normalisation changes A by 1e-7.
3. Deep (7->16, 128-cell finest patch 0.195 Mpc/h, R_N=0.05, R_S=0.08, h_top=1.5e-3): 10 levels, 4.85M elements (per-level own 2.09M, 34k, 36k, 35k, 41k, 52k, 74k, 123k, 263k, 2.10M; zone N 147k, S 528k, inner 2.89M, remainder 1.63M all root). Table: 2.3-3.0 s warm (45 s first call incl. compile), 2.0 GiB device, 2.9 GB host; MUSIC read+assemble 37 s (host loops). Chebyshev (N_t=16) off-node error 1e-7 rms g on D in [0.02,0.6].

## Problems / caveats
- MUSIC quantises the refinement region: the finest patch was 0.44 Mpc/h off ref_center in z. Use `music_level_center(m, levelmax)` for q_ref (else the coverage check fires).
- Table range must stay inside the validity range: the first run on [0.02,1] had 0.5-0.9% Chebyshev error because F sources reach x_c near D~0.9 for this random (non-halo) target; Drange (0.02,0.6) fixes it. R_valid(D) is in the table.
- Restriction/point-mass error ~dx^2 of the coarsest level; MUSIC nested-vs-unigrid field mismatch dominates over bookkeeping by 8x.
- Absolute shell q in Float64 is fine to level ~30 only.
