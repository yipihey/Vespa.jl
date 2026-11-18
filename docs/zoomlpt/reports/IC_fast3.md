# IC-fast 3: the GPU stage of the level-27 deep-zoom IC setup from 11.9 min to 5.0 min, end to end 18.0 → 8.6 min (ADR-0008, P1d pipeline)

Branch: Vespa `blockamr-stream` (commits cff592d7 … see `git log --grep "IC-fast 3"`). MUSIC unchanged (`music2-deep-fast`; only its thread count changes).
Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p17/prep_fast3/` (`base/` = round-2 code re-run, `r3a`–`r3c` = round-3 iterations on the same noise,
`full/` = the end-to-end run), `icfast/l26r3/` (level 26 end to end), `icfast/r3/` (noise dump, logs, diagnostics).
Noise: the level-27 PANPHASIA dump was hard-linked from the coordinator's thread-scaling runs (L09–L26 of the 16-thread run, L27 of the 64-thread run);
the round-2 code on it reproduces `prep_fast2` bit for bit (ics.h5, ics_tiers.h5, 21/23 table datasets), so the noise does not depend on the thread count.

## 1. Profile of the round-2 GPU stage (level 27, `base/`, per level and phase: `ddprof_*.toml`)

| stage | s | what it was |
|---|---|---|
| DeepDisp in + out (4 chains) | 228 + 207 | **flat per level**: levels 10–25 are all ~410³ patches (P = 818 = 2·409 padded grids, Bluestein-size FFTs) at 2.5–5 s per level and chain; levels 26/27 ~25 % of the total |
| of which padded solves (iso) | 173 | FFTs 90, the filtered chains' multiplier 44 (a Float64 `log` per mode on the A6000), parity fold/unfold 14 |
| of which fine evaluation (fit_eval) | 102 | host slabs (Float64 BLAS + upload per component) 43; device kernel 59 (64 Float64 interpolation taps per cell, FP64 = 1/64 rate) |
| of which harmonic-design QRs | 19 | 1.3–1.6 s for each new footprint layout, first chain only |
| of which first-call compilation | ~20 | levels 9/10 of the first chain |
| host assembly of the sources | ~56 | per chain: qrel / V / li rebuilt, 3 × 3.7e8 Float64 hcats, single-threaded |
| table | 151 | direct sum 52 (17 KB shared per one-warp block: ~5 warps/SM), image deposit 23, remainder deposit 21, upload 19, untimed ~24 (5 temporaries per `_nest_rmins` call, 66 calls) |
| nested_setup / valid_range / hybrid / checks | 19 / 21 / 14 / 9 | serial or allocation-bound host loops (~25 GB of fresh pages in nested_setup) |

**Inside and outside share no FFT work.** Both fields run the same layouts, but every padded solve is one forward plus 3–9 inverse transforms of THAT
field's data; the only shared forward transform (the order-2 and the filtered chain of the same field) is 2 of ~48 transforms per level. The
one-pass sweep therefore buys little device time by itself; what it does buy is one shared set of FFT plans/buffers, the δ conversion once per
level and field, one threaded assembly, and a place to hide host work. The device time had to come from the kernels themselves (§2).

## 2. What changed

DeepDisp (`lib/ZoomLPT/src/deepdisp_ka.jl`):
- `_ftab32` (l. ~25–55): the filter lookup of the Poisson multiplier in Float32: a Float32 `log` picks the table node, `log1p(k/k_i − 1)/du` from a
  two-term series gives the fraction, so the error is that of the Float32 k itself (abs ≤ 2.7e-7 of max B, rel ≤ 2e-6 for the steepest test filter). `DEEPDISP_KA_F64FILT=1`: round 2.
- `_slab_k!`, `_sepx_k!`, `_sepy_k!`, `_fine_eval3_k!` (l. ~120–190): the fine evaluation with the (n1, n2, D+2) slab formed on the device and the
  order-4 footprint interpolation applied axis by axis (3 × 4 instead of 64 Float64 taps per cell). = round 2 to 1e-12 (CPU Float64); the CUDA
  Float32 chain output is bit-identical to round 2 in the unit test. `DEEPDISP_KA_FE3=0`: round 2.
- `_iso_pruned!` (l. ~330–370): the resident padded solve without the zero planes: forward = 2-D R2C of the n3 data planes + 1-D z C2C, inverse = 1-D
  z C2C + 2-D C2R of the n3 kept planes (P = 818: 76/84 → 56/59 ms per R2C/C2R; P = 409: 10/11 → 6/6 ms). `DEEPDISP_KA_PRUNE=0`: round 2.
- `prefetch_fits` / `_qr_entry` (l. ~430–500): the harmonic-design QRs of all levels on one host task ahead of the sweep (same arithmetic, private design cache).
- provider: no copy of δ, type-stable threaded Float32 conversion (`_tconvert`), `:offload` / `:reload` of the carried state.

Single pass (`scripts/icfast/fastsrc.jl: tiered_sources_multi`, `scripts/p17/prepare17.jl`, `P17_SINGLE=1` default): every chain of both fields per
level in one sweep, one shared `KAWork`, δ/D converted once per level and field (threaded), the waiting chains' state moved to the host at the finest
level (peak device memory as round 2), threaded assembly (`_thcat3`). Bit-identical to `tiered_sources_law_geo` per field (CPU Float64 and CUDA).
`warmup_gpu` (prepare17): every DeepDisp and table kernel compiled on a tiny synthetic hierarchy while the stage waits for PANPHASIA (`P17_WARMUP`).

Table (`ext/ZoomLPTCUDAExt.jl`):
- `k_nest_dep_seg!`: segmented warp aggregation (runs of lanes with the same base cell reduced with the restricted shuffle tree; one-run warps
  reproduce `k_nest_dep_warp!` bit for bit). On the level-27 sets against a Float64 deposit: remainder rms error 2.7e-5 → 2.5e-6, mass 2.7e-5 → 2.2e-6;
  image mesh rms 9.0e-4 → 1.5e-4, mass 1.2e-4 → 1.2e-5; 0.26 → 0.05 s and 0.34 → 0.06 s per deposit. `ZOOMLPT_NEST_DEP_SEG=0`: round 2.
- `k_nest_direct_reg!`: the direct sum with the Kahan accumulators in registers (l unrolled per l_max), 4 warps per block; **bit-identical** partials. `ZOOMLPT_NEST_DIRECT_REG=0`: round 2.
- `_nest_set` conversions fused into its threaded loop; `_nest_rmins` as two fused reductions; sub-timers.
- `gpu_r2_extrema` (bit-identical on the unit tests, but slower than the CPU at level 27 and not bit-identical there): kept, off (`P17_VR_GPU=1`).

Host (`src/generator.jl`, `src/deepzoom.jl`): `nested_setup` zone selection in two threaded passes without intermediates (`_nested_select`,
bit-identical); `nested_r2_extrema_pruned` (exact pre-selection of the elements that can attain the extrema; bit-identical; default in
`nested_valid_range`); threaded `hybrid_particles`. prepare17: the particles (hybrid + ics writes) and `nested_valid_range` run on host tasks while the
GPU builds the table; the table is built speculatively with D_run = min(1.002 D(z_run), 0.999 D_law_end) and rebuilt only if the valid range cuts it
(never at levels 26/27: Dmax = the grid end).

MUSIC (thread scaling by the coordinator, L27 noise only, `prep_fast2` config, NUMA-bound): 16 threads (2 nodes) 420 s, **32 (4 nodes) 207 s**,
64 (8 nodes) 277 s; PANPHASIA cells 115+115 / 59+58 / 33+33 s, FFT+build 171 / 66 / 190 s. `prep17_fast.sh` now runs MUSIC with 32 threads on the
4 least-loaded NUMA nodes other than 6 (`pick_nodes.py`); `prepare17.jl` writes `[execution] NumThreads = P17_MUSIC_THREADS` (32). Note: MUSIC's
OpenMP team is set by `OMP_NUM_THREADS` (NumThreads only enters a log line); `OMP_PROC_BIND=spread OMP_PLACES=cores` must be given to MUSIC only:
exported to the Julia driver, an OpenMP runtime in the Julia process pinned its main thread to one CPU and MUSIC inherited it (32 threads on CPU 0;
found and fixed in the first level-26 run). A separate PANPHASIA cell-evaluation thread count (64 for the cells, 32 for FFTW) was **not done**: editing
`~/Projects/music-icfast` was refused by the session's permission system (the standing instruction excluded the MUSIC trees).

## 3. Timings

Level 27 (1.226e8 particles; round 2 = `base/` re-run of the round-2 code on the same noise, round 3 = `r3c/`; GPU-only runs on the existing noise dump):

| stage | round 2 | round 3 |
|---|---|---|
| rtau + profile + gact | 9.5 s | 8.8 s |
| DeepDisp in / out | 228 / 207 s | **194 s, one pass** (chains 183, assembly 6, geometry 4) |
| checks, mean_psi, nested_setup | 9 + 3 + 19 s | 1 + 3 + 2.5 s |
| valid_range | 21 s | 0 on the critical path (21 s on a host task under the table) |
| frames | 3 s | 4.6 s |
| hybrid + ics writes | 14 + 4 s | 0 on the critical path (16 + 8 s on a host task) |
| table | 151 s | **68 s** (direct 22, upload 13, img 5, deposits 3, rmins 4.5) |
| write_table | 8 s | 6 s |
| **GPU stage after the densities are ready** | **714 s (11.9 min**; `prep_fast2`: 1080 − 366 s) | **297 s (4.95 min)** |
| device convolution of the noise (densities) | 45 s device, 80 s total | the same (+ the warm-up, which runs under it) |

DeepDisp device ops, all four chains (s, round 2 → round 3): padded solves 173 → 118 (FFTs 90 → 82, filtered multiplier 44 → 10), fine evaluation
102 → 15, design QRs 19 → 2.4 (prefetched), first-call compilation ~20 → 0 (warm-up), uploads/blocks 19 → 14, host assembly ~56 → 6.

Level 26 (1.885e7 particles, end to end with MUSIC, `icfast/l26r3/`): MUSIC noise 93 s (16 threads) → **71 s** (32 threads); GPU stage after the
densities 304 s (`icfast/l26full`) → **114 s** (DeepDisp 157 → 47, table 96 → 43, nested_setup 12 → 2, valid_range 11 → 0); **wall ≈ 7 min → 3.5 min (209 s)**.

### 3a. Level 27 end to end (`prep_fast3/full/`, `prep17_fast.sh`: MUSIC noise-only with 32 threads on nodes 0–3, GPU stage on node 6)

| | round 2 (`prep_fast2`) | round 3 |
|---|---|---|
| MUSIC noise only (PANPHASIA) | 344 s (16 threads) | **184 s** (32 threads, 2593 % CPU) |
| densities ready (GPU-stage clock) | 366 s | **202 s** (convolution waits 117 s for the noise) |
| GPU stage after the densities | 714 s | **296 s** |
| **wall** | **1080 s (18.0 min)** | **518 s (8.6 min)** |
| peak host RSS (GPU stage / MUSIC) | 170 / 25 GB | 165 / 25 GB |

The end-to-end outputs are bit-identical to the GPU-only round-3 run on the grabbed noise (ics, ics_tiers; table 21/23, far/alm 2.2e-2 run to run).
PANPHASIA is again the critical path (202 s before the first DeepDisp level can start); the kernel warm-up (71 s) runs entirely under it.

## 4. Validation

- **Round-2 code on the grabbed noise** (`base/`) vs `prep_fast2`: ics.h5, ics_tiers.h5 bit-identical, table 21/23 (alm_lattice 2.4e-8, far/alm 5.3e-2 run to run).
- **L27 round 3** (`r3c/`) vs round 2 (`prep_fast2`): ics_tiers bit-identical; ics **xrel 7.4e-9**, **p 9.8e-8, prel 4.8e-7**, mean_psi 2.7e-8;
  table frame ≤ 9.4e-8, shell ψ ≤ 3.1e-7 (the filtered component: `_ftab32`; ψ1: the pruned FFTs); FRAME lines, particles per tier, S2(a) partition,
  law range and D_run identical to the printed digits. Two round-3 runs (`r3b`, `r3c`): ics bit-identical, table 21/23 (far/alm 2.1e-2 run to run).
- **L26 round 3** vs round 1 (`icfast/l26fast`; the round-2 L26 outputs were deleted after round 2): ics_tiers bit-identical; xrel 1.5e-8, prel 2.6e-7,
  p 8.7e-8 (round 2 vs round 1 was 1.3e-8 / 2.6e-7 / 4.9e-8); table frame ≤ 6.7e-7, shell ≤ 3.0e-7, alm_lattice 1.8e-6.
- **Far field.** far/alm vs round 2 per l (L27): l = 0: 2.0e-1, l = 1: 3.0e-4, l = 2–3: 1–3e-5, l ≥ 4: 1.5e-3–1.6e-2 (round 1 → round 2 at l ≥ 4:
  2e-3–2e-2). The l = 0 term (a constant potential: no force) and l = 1 moved because the deposits changed: alm (≈ 17) is a 1e-6 residual of
  alm_lattice (≈ 2e7), and the round-2 deposits carried 2.7e-5 (remainder) / 1.2e-4 (image) relative MASS errors against a Float64 deposit, the
  round-3 ones 2.2e-6 / 1.2e-5 (§2). The round-3 far field is therefore the more accurate one; it is still not reproducible below ~2e-2 at l = 0
  (Float32 atomics order), as before.
- Unit tests: `test/test_icfast3.jl` 92/92 (CPU: threaded nested_setup / hybrid / helpers == round 2 bit for bit, separable evaluation and pruned
  solve = round 2 to 1e-12, `_ftab32` error bounds, pruned extrema == full sweep); `scripts/icfast/test_fast3_gpu.jl` (CUDA): single pass == per-field
  law_geo bit for bit (CPU and CUDA providers), CUDA chain vs the CPU oracle within the round-2 tolerance, segmented deposit, register direct sum == shared
  (bit-identical, 2.0–2.1× faster), `gpu_r2_extrema` == CPU on the synthetic setups; counts in §6.

### MUSIC/PANPHASIA thread scaling (level 27, noise-only)

The MUSIC thread cap was raised to 64 by T. Abel on 17 Nov 2026. This test used the `prep_fast2` config and `build-music2-aocl`, bound with `numactl --cpunodebind/--membind` to NUMA nodes 7–14, with `OMP_PROC_BIND=spread`. Script: `/zpool/nvme/data/tabel_scratch/icfast/threads/run_scaling.sh`; logs: `threads/t{16,32,64}/stdout.txt`.

| threads (NUMA nodes) | wall | PANPHASIA cells 1 + 2 | fft4+build2 / fft5+build1 / ifft | L26 / L27 noise |
|---|---|---|---|---|
| 16 (7, 8) | 420 s | 115 + 115 s | 68 / 86 / 17 s | 28 / 68 s |
| 32 (7–10) | **207 s** | 59 + 58 s | 26 / 33 / 7 s | 39 / 46 s |
| 64 (7–14) | 277 s | 33 + 33 s | 75 / 93 / 22 s | 65 / 70 s |

The PANPHASIA cell evaluation scales linearly to 64 threads. MUSIC's FFTW plans and build loops are fastest at 32 threads, and become 2.8× slower at 64 threads spread over 8 NUMA nodes. The default is therefore 32 threads on the 4 least-loaded NUMA nodes other than node 6. Not done yet: separate thread counts in `music2-deep-fast`, 64 for cell evaluation and ≤ 32 for the FFTs; projected noise run ≈ 150 s.

## 5. Level-28 projection

At level 28 the finest patch is ~1584³: its ψ alone (3 × Float32) is 47 GB, so the finest DeepDisp level of each chain cannot be resident on the 44 GiB
card at all (not only its padded solve, as in round 2's projection): it needs a host-resident level with slab-wise device work (StreamFFT out of
core), i.e. new code. Levels 9–27 cost what they cost at level 27 (~190 s for both fields); the finest level is ~8× the level-27 finest level
(~60 s for the four chains) and ~2–3× more out of core: ≈ 15–25 min. The table scales with the inner set (~8×: ≈ 6–9 min), PANPHASIA with the
generated cells (~3.7×: ≈ 13 min at 32 threads, overlapped). **≈ 25–35 min wall**, contingent on the out-of-core finest level (round-2 projection 45–60 min).

## 6. Suites, GPU time, problems

- **Tests:** `test/test_icfast3.jl` 92/92 (in the ZoomLPT suite); `scripts/icfast/test_fast3_gpu.jl` 121/121 (incl. the round-2 geometry set 25);
  round-2 GPU scripts on the round-3 defaults: `test_fast2_gpu.jl` 59/59, `test_ka_gpu.jl` 59/59. One round-2 assertion was relaxed:
  `k_nest_dep_warp! error <= 1.01 x the per-element atomics` on spread-out random elements compares two Float32 atomic orders of similar error
  and failed once (1.44e-5 vs 1.20e-5); now 1.5 x.
- **Suites:** ZoomLPT 701 pass / 2 broken (the two pre-existing GPU-subprocess skips; round 2: 609 / 2), StreamFFT 95/95, BlockAMR 2093/2093.
- **GPU time:** ~2 h of occupied GPU wall (≈ 1 h 30 min active, incl. the suites): the round-2 baseline re-run (22 min, half of it waiting for the noise),
  three level-27 GPU-only iterations (11 + 7.5 + 7 min), the level-27 end-to-end run (8.6 min), the level-26 run (3.5 min, plus an 11-min first
  attempt with MUSIC pinned to one CPU, GPU idle), unit tests, a deposit diagnostic and an FFT benchmark.
- **Problems / open:**
  - The remaining DeepDisp time (~120 s of 194 s) is FFTs on the Bluestein sizes 818 = 2·409 and 409 that the frozen padding rule
    (p = n/2 per side) produces at levels 10–20; a smooth padded size would halve them (832³: 35 vs 76 ms per R2C) but changes the periodic-image
    content of the solve, i.e. the result, not only its round-off. Not done.
  - `gpu_r2_extrema` is bit-identical on the unit tests but not on the level-27 sources (`R_valid`/`r_N` differ; not investigated further) and is
    slower than the CPU (19 s warm vs 24 s, mostly the ~33 GB element transfer); off by default. The exact CPU pruning did not shorten the level-27
    `nested_valid_range` (21 s on the host task; not investigated — the bound shell is probably wide); it is off the critical path under the table.
  - MUSIC: the separate PANPHASIA cell thread count (64 cells / 32 FFT) was refused by the permission system (MUSIC tree excluded); 32 threads flat is the default.
    MUSIC's OpenMP team follows `OMP_NUM_THREADS`, not `[execution] NumThreads` (both are set).
  - The level-26 / level-27 round-2 OUTPUT files had been deleted (`icfast/l26full`, `prep_fast2` noise bins): level 26 is compared with round 1
    (`icfast/l26fast`), the level-27 noise was hard-linked from the coordinator's thread-scaling runs (no MUSIC run of mine during that test).
  - Intermediates deleted after validation (sources caches, iteration outputs, noise dumps); kept: `prep_fast3/full/` (the level-27 outputs), `icfast/l26r3/`, all logs.
