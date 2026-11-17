# IC-fast: speeding up the deep-zoom IC preparation (ADR-0008, P1d pipeline)

Branches: Vespa `ic-fast` (from `blockamr-overlap` e42a8647), MUSIC `music2-deep-fast` (from `music2-deep`).
Data: `/zpool/nvme/data/tabel_scratch/icfast/` (L26 validation, profiles), `/zpool/nvme/data/tabel_scratch/deepzoom/p17/prep_fast/` (the level-27 prep).

## 1. Where the time went (old pipeline)

Stage times (P16 level 26, `p16/prep/driver.log`; P17 level 27, `p17/prep/`):

| stage | P16 (L26) | P17 (L27) |
|---|---|---|
| MUSIC inside | 646 s | 48 min |
| MUSIC outside | 647 s | 48 min |
| DeepDisp inside (3 chains) | 1773 s | stopped: chain 1 alone 39 min |
| DeepDisp outside (3 chains) | 1057 s | – |
| table | 152 s | – |
| total | 3337 s (0.93 h) | > 3 h |

Per-level profile of one old DeepDisp chain (order 2, P16 L26 inside, GPU StreamFFT, the production binding `numactl --cpunodebind=6`, `-t 16`, BLAS 16 threads;
`icfast/profile/old_l26_inside_o2.{log,csv}`): **1342 s**, of which

| component | time | note |
|---|---|---|
| `fit_design` (harmonic design matrix + QR, once per new footprint size) | **867 s (65 %)** | 85–120 s each, 9 new sizes (levels 10, 16, 20–26) |
| root (periodic solve 31 s + 3/2-rule S 97 s) | 146 s | host product loops, StreamFFT up/down-sampling |
| per-level LSQ (`fit_lsq`, cached QR) | 4.5 s × 17 = 77 s | a 650 × 324 problem |
| fine evaluation / interpolation / `Sfun`+windows / combine | 60 / 20 / 25 / 10 s | Float64 host broadcasts |
| all GPU FFT work (upload, forward, outputs) | 69 s (5 %) | |

The design cost is a **thread-oversubscription pathology**: 16 OpenBLAS threads on the 8 cores of NUMA node 6 (plus 16 Julia threads).  Microbenchmark of one
design + QR (fpn = 137³, node-6 binding): 80 s with 16 BLAS threads, 3.2 s with 8, **1.6 s with 4**, 2.2 s with 1; the cached per-level LSQ 3.5 s → 0.04 s.
In production the first chain paid the designs, the other two and the outside reused `_QR_CACHE`, hence 1773 s for three inside chains.

MUSIC: the 1LPT branch computes δ, then the potential, three displacements and three velocities (Poisson multigrid + gradients) and writes 8 fields; the pipeline
reads only `DM_rho`.

## 2. What changed

### MUSIC (`music2-deep-fast`, commit 2d2076e)
- `[setup] density_only = yes` (`src/main.cc`, new branch before `if (!do_2LPT)`): exactly the density part of the 1LPT branch (GenerateDensityHierarchy, coarsen_density,
  refinement mask, normalize_density, write_dm_density), then finish.  No Poisson, displacements or velocities; only `level_XXX_DM_rho` in the same generic layout.
- `[setup] levelmax_density = l` (`main.cc`, `mesh.hh: refinement_hierarchy::truncate_levelmax`, `densities.cc: coarsen_density(..., restrict_finest)`): the grid
  structure of the full levelmax, density generated only to level l.  Bit-identical to the full run for l ≤ levelmax − 2.
- `[setup] padding_per_level = p(lmin+1),…,p(lmax−1)` (`mesh.hh`, refinement_hierarchy constructor).
- **Deterministic reductions** (`mesh.hh: cut_patch`, `densities.cc: normalize_density, normalize_levelmin_density`): the OpenMP reductions of the patch-overlap
  mean correction and the top-grid mean summed in a run-dependent order, so two runs of the same config differed at 1e-17 relative in DM_rho (MUSIC was not
  bit-reproducible).  Now per-plane partial sums added in order.
- Tests (levelmin 9, levelmax 14, PANPHASIA, dc_fix): density_only, levelmax_density = 12, padding_per_level = 16,… and a repeat run are all **bit-identical** to the
  full run of the same binary; vs the production binary (build-deep) the density differs only by that binary's own reduction noise (≤ 8e-15 relative at L26,
  all 18 levels).
- Build: `/zpool/nvme/data/tabel_scratch/icfast/build-music/MUSIC` (CLASS + PANPHASIA, Release, same options as build-deep).

### DeepDisp on the device (`lib/ZoomLPT/src/deepdisp_ka.jl`, included in `module DeepDisp`)
- `ka_level!` = `_deep_step` with every per-cell operation in KernelAbstractions kernels: `_embed_k!` (embed + window), `_kmul_k!` (Poisson multiplier, the :zero
  Nyquist convention, the growth filter from a 2^20-node log-k table), `_crop_k!`, `_fine_eval_k!` (harmonic last-axis contraction + order-4 interpolation + blend,
  Float64 arithmetic), `_S_k!`/`_win_k!`, `_resize_k!`/`_S6_k!` (3/2-rule root S), `_interp_k!` (order-m prolongation).  One source: CPU backend with Float64 arrays is
  the parity oracle; CUDA with Float32 fields and CUFFT.
- Float64 where it matters: the harmonic least squares stays on the host (unchanged formulation, from a strided subsample downloaded from the device: 28³ × 9 values),
  the separable evaluation slab A2[i,j,c] (host Float64, upload) and its last-axis kernel, all sums (ac, af, S windows), the frame V.
- `ka_root!`: the periodic root solve and the 3/2-rule S on the device (was 146 s on the host).
- Only the child-footprint blocks of ψ, T, ψ2, S, δ are kept between levels; padded grids whose resident solve exceeds `DEEPDISP_KA_FFT_GIB` (24 GiB) go through the
  StreamFFT engine out of core (`_iso_host!`; level 27: 1584³, level 26 at L27: 1200³).  The finest level frees T as soon as S is formed.
- Order-1 chains (the filtered growth components) skip ψ2/S; the last level of an order-1 chain skips T.
- Providers with the existing interface: `deepdisp_provider_ka(layouts; order, filter, backend, T)`, `prolong_provider` (for an opt-in outside truncation, §3).
- **BLAS threads = 4** on the fast path (prepare17, `P17_BLAS_THREADS`).

### Sources and the prep script
- `scripts/icfast/fastsrc.jl: tiered_sources_law_fast`: the rank-2 law needs the components B_1 = 1 (a spline of ones, 1 ± ulp) and B_2 = f_0(k), plus ψ2.  The
  unfiltered order-2 chain's ψ1 IS the B_1 component, so 2 chains instead of 3 (one order 2, one order 1 without ψ2).
- `scripts/p17/prepare17.jl` (`IC_FAST=1` default; `IC_FAST=0` = prepare16): density_only MUSIC from the new build, device DeepDisp, 2 chains, no source caches by default
  (`P17_CACHE=1`), per-stage `timing.toml`.  Opt-in: `P17_PADMODE=perlevel`, `P17_LCUT`.  Launchers `prep17_fast_music.sh` (CPU) and `prep17_fast_gpu.sh`.

## 3. Things that did NOT work as diagnosed

**Outside truncation (diagnosis 2).** The premise that the filtered outside run's levels beyond ~13 "carry only interpolation" is false.  MUSIC δ_{l+1} vs the
order-4 and order-8 prolongation of δ_l (P16 outside, `icfast/lcut_delta.jl`): rms differences 0.95 %, 0.62, 0.59, 0.57, 0.79, 0.68, 0.34, 0.17 % (levels 11…18) of
rms δ, identical for order 4 and 8 — real new content, not interpolation error: each PANPHASIA level contributes its low-k tail through the filtered transfer
function inside its patch.  Truncating at lcut would change the outside field at the ~1 % level (not 1e-6), so it is not the default.  `levelmax_density` (MUSIC)
and `prolong_provider` (order-8, CUDA vs CPU 6e-8) exist for an explicit `P17_LCUT` approximation.  The outside MUSIC is cheap anyway with density_only
(240 s at L26).

**Per-level padding (diagnosis 3)** works in MUSIC (levels 10–20 at L26 become 66–168³ instead of 270³; MUSIC inside 147 s instead of 240 s), but it changes the
realization: δ at level 26 differs from the global-padding run by 1.6e-3 (max, relative; rms 1.0e-3 in the central half), levels 21–25 by 0.4–1.5 % — the
patch-overlap mean corrections and patch-boundary content depend on the patch sizes.  That is an IC change, not round-off; it needs a BlockAMR comparison before
production use, which was not done (GPU budget).  Kept opt-in (`P17_PADMODE=perlevel`).

## 4. Validation (level 26, P16 layout, on P16's own MUSIC δ)

`prep17_l26val.sh` (fast path, `P17_INSIDE_MUSIC/OUTSIDE_MUSIC` = P16's runs) vs `p16/prep` (`icfast/l26fast/`):

| output | result |
|---|---|
| `ics_tiers.h5` | bit-identical |
| `ics.h5` xrel / prel / p / mean_psi | max rel 1.2e-8 / 3.0e-7 / 8.1e-8 / 5.8e-7 (attributes x_c0, p_f0 equal to 1e-11) |
| sources (`srccmp.jl`) | geometry (qrel, V, level sizes) bit-identical; inside ψ1 components max 4.1e-6 / 4.8e-6 of rms ψ′ (≤ 1.1e-7 of the absolute ψ); ψ2 rms 1.7e-5 of rms ψ2′, dominated by a uniform bulk offset V2 (5e-6 on |V2| ≈ 10, the Float32 frame read-out over 18 levels); outside ψ1 max 1.3e-6 of rms ψ′, ψ2 rms 9e-6 |
| `table.h5` frame | x_c 6.7e-9, dx_c/dD 4.5e-8, frame_accel 4.6e-7 |
| `table.h5` shell | ψ1, ψ2 ≤ 2.7e-7; ψ3 1.5e-5 (of max; a 1e-3 quantity) |
| `table.h5` far/alm_lattice | 2.4e-8 |
| `table.h5` far/alm | 4.2e-2 — **but the table generator reproduces its own far/alm only to 4.3e-2** (two table runs from identical cached sources; every other dataset bit-identical run to run).  `alm` = raw − lattice with ~6 digits of cancellation (|lattice| 2e7, |alm| 17): the far-field sum is not deterministic (pre-existing, `generate_table_nested`) |
| FRAME (i) lines, particles per tier, S2(a) partition, law range | identical to the printed digits |

All differences are at the Float32 level of the StreamFFT path that P16 itself used (§5 of GPU_deepdisp_streamfft.md: 1e-6–1e-7), i.e. within the DeepDisp budget;
the ICs change below 1e-6, so no BlockAMR re-run was made.

Unit tests:
- `test/test_deepdisp_ka.jl` (in the ZoomLPT suite): KA CPU Float64 vs `solve_deep` / `deep_step(filter)` on a 4-level hierarchy: root 5e-16, ψ, ψ2, V, V2 ≤ 1.2e-12 (24 tests).
- `scripts/icfast/test_ka_gpu.jl`: CUDA Float32 vs the CPU Float64 oracle (5 levels, 64³): ψ ≤ 1.0e-6, ψ2 ≤ 8.9e-7, V ≤ 3.9e-7 (order 2 and order 1 with a filter); the forced
  out-of-core path (StreamFFT Path B, 64 MiB) the same; `prolong_ka` CUDA vs CPU 6.2e-8, CPU vs an exact plane wave 1.7e-11 (51 tests).
- MUSIC equality tests (§2).
- ZoomLPT suite 582 pass / 2 broken (the two GPU-subprocess tests skip: `scripts/gpufft` has no Manifest; pre-existing); StreamFFT 56/56.  BlockAMR untouched.

## 5. New timings

L26 (P16 layout; GPU stage on P16's MUSIC δ, `l26fast/driver.log`; MUSIC density_only measured separately):

| stage | old | fast |
|---|---|---|
| MUSIC inside | 646 s | 240 s |
| MUSIC outside | 647 s | ~240 s (same grid as inside) |
| DeepDisp inside | 1773 s | 128 s (order-2 chain 90 s, B_2 chain 27 s) |
| DeepDisp outside | 1057 s | 90 s (52 + 37 s) |
| table | 152 s | 149 s (unchanged code) |
| rest (reads, r_tau, law, setup, particles, writes) | ~60 s | ~60 s |

L27 (P17 layout, `p17/prep_fast/`):

| stage | old (P17) | fast |
|---|---|---|
| MUSIC inside | 48 min | 1086 s (18 min) |
| MUSIC outside | 48 min | 1090 s (18 min) |
| DeepDisp inside | stopped after 39 min in chain 1 of 3 (~2 h projected) | 403 s (order-2 chain 251 s, B_2 chain 141 s; levels 26/27 out of core) |
| DeepDisp outside | – (~1.2 h projected) | 416 s (232 + 183 s) |
| table | – | 321 s |
| r_tau, reads, writes | 25 s + 40 s | 24 + 71 + 5 s |
| untimed host work (law/CLASS setup, nested_setup, nested_valid_range, frames, hybrid_particles) | – | ~790 s |
| **total** | **> 4 h projected** | **36 min CPU (MUSIC) + 34 min GPU stage = 70 min** |

Output: `p17/prep_fast/{ics.h5, ics_tiers.h5, table.h5, run.toml}`: 1.226e8 particles (t0 8.28e7), S2(a) partition exact, max used/inscribed 0.699, table D in
[0.00634, 0.07849] (to z = 13.97), frame lines consistent with P16 (same target).  Peak host RSS 281 GiB, device ≤ 44 GiB.

Expected setup cost now: level 26 ≈ 8 min MUSIC (2 × 240 s) + ~10 min GPU ≈ 0.3 h (was 0.93 h); level 27 ≈ 1.2 h (MUSIC 36 min, GPU 34 min); level 28 (8× the finest
level, 2× most others): MUSIC ≈ 2 × 60–70 min, GPU stage ≈ 1–1.5 h dominated by the out-of-core finest-level solves (3168³) and the untimed host stages — ≈ 3–3.5 h,
or less with per-level padding once validated.

## 6. Problems and open items
- GPU contention: the card was busy with S7 for most of the session; GPU time used by this work ≈ 1.6 h (old-path profile 22 min, unit tests 5 min, L26 validation 2 × ~12 min, L27 34 min).
- `generate_table_nested` far/alm is not reproducible run to run beyond 4e-2 (cancellation against alm_lattice); worth a deterministic (or Float64) far-field sum.
- Per-level padding needs its BlockAMR check before it becomes the default (it would save ~40 % of MUSIC and of the coarse DeepDisp levels at L27).
- The table stage (150 s at L26, 321 s at L27) and ~13 min of untimed host stages at L27 (nested_setup, hybrid particles, frames) are now the largest items and were not touched.
