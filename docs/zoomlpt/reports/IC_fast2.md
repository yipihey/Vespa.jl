# IC-fast 2: the level-27 deep-zoom IC setup from 70 min to 18 min (ADR-0008, P1d pipeline)

Branches: Vespa `blockamr-stream` (commits 5d1793c2 … 7093628b), MUSIC `music2-deep-fast` (695ebec, 21f0db9, 65acb8d).
Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p17/prep_fast2/` (the level-27 outputs, logs, `round2a/` = the intermediate run), `icfast/prof2/` (profiles, logs).

## 1. Where the 70 min went (round 1, `p17/prep_fast/`, level 27)

| stage | wall | what it actually was |
|---|---|---|
| MUSIC inside + outside (CPU, sequential) | 1086 + 1090 s | **FFTW plans never had a thread count** (`init_threads` without `plan_with_nthreads`): every FFT ran on one thread, ~640 s per run, on padded sizes with large prime factors (428 = 4·107, 808 = 8·101). PANPHASIA cell evaluation ~330 s per run, the same noise computed twice. Hence 489 % CPU of 1600 %. |
| reads of the two HDF5 files | 33 + 28 s | serial `permutedims` + slice copies |
| `nested_valid_range` (untimed) | ~600 s | 120 D values × two 3 × 3.7e8 Float64 position matrices on 16 threads (also most of the 295 GB RSS); 276 s at level 26 |
| DeepDisp in / out | 403 + 416 s | out-of-core StreamFFT host path for levels 26/27 (~270 s), host tier selection and full n³ × 3 Float64 downloads per level and chain (~150 s), Float64 Poisson multipliers on the device |
| table | 321 s | contended Float32 atomics in the PCS deposits; the lattice reference's direct sum recomputed at all 32 nodes |
| other untimed host (nested_setup, hybrid, checks, frames) | ~70 s | serial loops |

MUSIC profile (level 26, `perf` + new phase timers): libm/PANPHASIA 70 % of CPU samples, FFTW 9 % but serial; after threading the FFTs, PANPHASIA cell evaluation is 231 of 412 s of the level-27 inside hierarchy.
The production binaries also linked `/lib64` `libfftw3_threads` with AOCL's `libfftw3` through `LD_LIBRARY_PATH`; with plans single-threaded that mix did not matter, and a consistent
build (below) is neither faster nor slower (L26 inside+outside, NUMA-bound: AOCL 205 s / 145 s at 8 / 16 threads, system FFTW 211 s / 148 s).

## 2. What changed

MUSIC (`music2-deep-fast`):
- `main.cc`: `plan_with_nthreads(omp_get_max_threads())` (`[execution] fftw_threads`, default yes); output bit-identical to the serial plans.
- `densities.cc/hh`, `main.cc`: `[setup] density_tf2_file / density_tf2_sigma8 + [output] filename2`: the second (outside) hierarchy from the SAME cached white noise; bit-identical to a separate run (`tools/vespa/test_icfast2.sh`).
- `[setup] noise_only = yes, noise_dump = <dir>`: only PANPHASIA; `meta.txt` (both grid structures), `tf1.bin`/`tf2.bin` (the kernels T(k) = √pnorm k^(n_s/2) T_tf(k), 2²¹ nodes in log k), `noise_LXX.bin` + `.done` per level as generated.
- Phase timers (`[time]` lines); `tools/vespa/build_icfast2.sh`: ONE FFTW (AOCL core + its `_omp`) fixed by DT_RPATH (`--disable-new-dtags`), build `icfast/build-music2-aocl` (bit-identical to the earlier build).

Vespa ZoomLPT:
- `src/musicconv.jl` (in `DeepDisp`), `deepzoom.jl: music_conv_fields`: MUSIC's density hierarchy on the device from the noise dump, both transfer functions at once, level by level while PANPHASIA runs: per-level padded convolution (fftnorm, DC = 0), the Meyer-weighted Fourier splice with the coarse block, then (host, Float64, threaded) the finest-level restriction, `cut_patch` with the coarse-mean correction, and the two top-grid mean subtractions. No HDF5 round trip. **Float64 device arithmetic** (24 s at L26, 45 s at L27): = MUSIC to 1e-11 (Float32: 1–3e-6 rms, so not the default).
- `deepdisp_ka.jl`: `_iso_par!` — the zero-padded P = 2Q solve as 8 parity classes of Q³ C2C FFTs on the device (fold + twiddle, the multiplier on the P grid, inverse + unfold), replacing the out-of-core host path (level 27: two 4 GB buffers instead of a 64 GB R2C solve); device gather of the tier cells (`ld.sel`, 3 × ne blocks instead of n³ × 3 Float64 downloads); Poisson multiplier in the field precision (Float32 on the device; the CPU oracle unchanged).
- `generator.jl: nested_r2_extrema` (fused, threaded, bit-identical) in `nested_valid_range` and `_nested_rmin`; `ZoomLPTCUDAExt.jl`: warp-aggregated PCS deposit `k_nest_dep_warp!` (30–50× faster on clustered elements and 150× MORE accurate than the contended atomics against a Float64 deposit: 7e-4 → 4.5e-6), the lattice direct sum computed once (exact), threaded `_nest_set`.
- `musicfields.jl: _crop_permute` (threaded read); `deepzoom.jl: tophat_profile_binned` (threaded, no global sort).
- `scripts/icfast/fastsrc.jl: tiered_geometry` (threaded, once per field, shared by both chains), `tiered_sources_geo / tiered_sources_law_geo` — bit-identical to `tiered_sources`.
- `scripts/p17/prepare17.jl`: timers for every stage, per-chain device profiles, table timers; `P17_MUSIC_CONV=1` (default): stage music = MUSIC noise_only, stage all convolves as the levels arrive. **`prep17_fast.sh` starts both stages together** (CPU MUSIC on NUMA nodes 2,3; GPU stage on node 6).
- Old paths: `P17_MUSIC_CONV=0` (MUSIC writes both densities, one run), `P17_MUSIC_COMBINED=0` (two MUSIC runs, round 1, `prep17_fast_music.sh` + `prep17_fast_gpu.sh`), `P17_GEO=0`, `DEEPDISP_KA_PARITY=0`, `DEEPDISP_KA_F64MULT=1`, `ZOOMLPT_NEST_DEP_WARP=0`, `IC_FAST=0`.

StreamFFT: `src/cpu_mt.jl`, `Engine(path=:cpumt)`: multithreaded CPU 3D FFTs from per-thread single-threaded FFTW plans (no FFTW.jl threading, #236), static plane schedule (first touch in the owning thread's NUMA domain), threaded transpose copy. Bit-identical to single-threaded FFTW at 1024³; 1024³ Float64 r2c 19.3 s (1 thread) → 4.05 s (8 threads, one node), 3.9 s (16 threads, two nodes). No CPU FFT remains in the fast IC pipeline (all on the device), so it is used nowhere by default.

## 3. Timings

Level 27 (`p17/prep_fast2/`, 1.226e8 particles):

| stage | round 1 | round 2 |
|---|---|---|
| MUSIC (CPU) | 1086 + 1090 s, then the GPU stage | noise only 344 s, **overlapped** with the GPU stage |
| inside/outside densities ready (GPU-stage clock) | 1121 + 1118 s (two runs + reads) | 476 s (PANPHASIA wait 293, device convolution 45, host finish 124 → 15 s after 7093628b) |
| rtau + profile | 24 s | 9 s |
| DeepDisp in / out | 403 / 416 s | 223 / 221 s |
| checks, mean_psi, nested_setup, valid_range, frames, hybrid | ~670 s | 71 s |
| table | 321 s | 151 s |
| writes | 5 s | 13 s |
| **total wall** | **70 min** (36 + 34) | **19.8 min** (1190 s, run 1); **18.0 min (1080 s, re-run with the finish fix: densities ready at 366 s)** |

Peak host RSS of the GPU stage 295 → 170 GB; MUSIC 44 → 25 GB.
Level 26 (P16 layout): round 1 ≈ 0.33 h (MUSIC 2 × 240 s + GPU stage 735 s); round 2 GPU stage 378 s with the noise ready (`icfast/l26full/`), MUSIC noise only 93 s ⇒ ≈ 7 min wall overlapped.

### Threads (addendum)
- PANPHASIA IS threaded and its cell evaluation scales linearly 8 → 16 threads (L26, NUMA-bound: cells 64.3 + 64.0 s → 33.9 + 33.6 s); its FFT+build steps barely scale (11.6 + 9.2 → 9.2 + 7.3 s) and the copy (3 s) is flat. At 16 threads the L27 noise-only run is 344 s, ~230 s of it cell evaluation, so 32/64 threads would project to ~200 / ~150 s.
- The 32/64-thread MUSIC runs (L26/L27 noise-only scaling) were again **refused by the session's permission system**, although the coordinator relayed T. Abel's lifting of the 16-thread cap: a relayed message is not accepted as his consent. Not run; `prep17_fast.sh` keeps 16 threads on nodes 2,3. To run: `OMP_NUM_THREADS=64 numactl --cpunodebind=7-14 --membind=7-14` (avoiding nodes 4,5 in use and 6 of the GPU stage) with `NumThreads = 64` in the conf, after Tom allows it directly.
- StreamFFT `:cpumt`, 1024³ Float64 r2c / c2r (NUMA-bound, 8 cores per node): 8 threads 4.05 / 5.8 s, 16: 3.88 / 5.7, 32: 2.05 / 2.67, **64: 1.11 / 1.40 s** (c2r after threading its input copy, 683e3221); FFTW single-threaded r2c 19.3 s. Bit-identical to FFTW.

## 4. Validation

- MUSIC: combined run == separate runs (15/15 levels, interiors bit-identical); threaded FFTW == serial; AOCL build == earlier build (27/27).
- Device convolution vs MUSIC's density (L26, both TFs, 18 levels; `scripts/icfast/test_musicconv.jl`): CPU Float64 and CUDA Float64 ≤ 1.1e-10 (inside ≤ 2e-11), 74/74; CUDA Float32 1–3e-6.
- L26 GPU stage on P16's δ vs round 1 (geometry, gather, valid_range, lattice cache): ics.h5, ics_tiers.h5 bit-identical; table 21/23 datasets bit-identical.
- **L26 full pipeline** vs round 1: ics_tiers bit-identical; ics xrel 1.3e-8, prel 2.6e-7, p 4.9e-8; table frame ≤ 2.7e-7, shell ψ1/ψ2/ψ3 ≤ 2.8e-7, alm_lattice 8e-7, far/alm 3.0e-2.
- **L27 re-run** (finish fix) vs run 1: ics.h5 and ics_tiers.h5 bit-identical (the pipeline is deterministic), table 21/23 bit-identical, far/alm 5.9e-2 run to run.
- **L27** (`prep_fast2` vs `prep_fast`): ics_tiers bit-identical; ics xrel 2.2e-8, prel 5.5e-7, p 9.8e-8, mean_psi 3.7e-8; table frame ≤ 2.7e-7, shell ≤ 4.5e-7; alm_lattice 2.9e-6 (the old atomics' error, see §2), far/alm 3.7e-2 (run-to-run 4.3e-2 in round 1). FRAME lines, particles per tier, S2(a) partition, law range, max used/inscribed: identical to the printed digits.
- Unit tests: ZoomLPT `test/test_icfast2.jl` (27: r2-extrema bit-identity, parity solve = resident 1e-12, crop, binned profile); `scripts/icfast/test_geo.jl` 49/49 (geometry + gather bit-identical, CPU and CUDA); `test_fast2_gpu.jl` 35/35 (parity CUDA vs CPU 2–4e-7; warp deposit; chain through `_iso_par!` within 1.6× of the resident CUDA chain); round-1 `test_ka_gpu.jl` 59/59 (ψ ≤ 6.6e-7, ψ2 ≤ 2.1e-6 vs 6.0e-7 / 1.8e-6 with Float64 multipliers); `test_musicconv.jl` 74/74; MUSIC `tools/vespa/test_icfast2.sh` 3/3; StreamFFT 95/95.
- Suites: ZoomLPT 609 pass / 2 broken (the two pre-existing GPU-subprocess skips), StreamFFT 95/95, BlockAMR 2093/2093.

## 5. Level-28 projection

PANPHASIA scales with the generated cells (≈ 7e9 vs 1.9e9): ≈ 20 min at 16 threads, overlapped. The device convolution of the finest padded patch (≈ 1616³) does not fit in Float64 in 44 GiB and the parity buffers of DeepDisp's finest solve (Q = 1584, 32 GB complex) do not either: those two levels need the StreamFFT out-of-core path again (or a second parity split). DeepDisp ≈ 2–2.5× level 27 plus the out-of-core finest level, table ≈ 2×: **≈ 45–60 min wall** (round-1 projection 3–3.5 h).

## 6. Problems and open items

- MUSIC thread scaling beyond 16 threads (32/64) and the StreamFFT CPU benchmark at 32/64/128 threads were **not run**: the session's permission system refused the 32/64-thread MUSIC runs (the standing rule caps MUSIC at 16 threads on this shared box); they need T. Abel's explicit go-ahead. 8 → 16 threads gives 1.42× for MUSIC, 1.0× for the 1024³ FFT on two nodes.
- PANPHASIA (CPU, 16 threads) is now the critical path at level 27 (~300 s before the inside hierarchy can start; the device convolution keeps pace level by level).
- far/alm remains irreproducible at ~4e-2 (cancellation against alm_lattice); the warp deposit makes the deposits more accurate, a deterministic far-field sum is still open.
- `DEEPDISP_KA_FFT_GIB` (round 1) is read when the package is precompiled, not at run time; the round-2 switches are read at run time.
- `fit_eval` (Float64 harmonic evaluation, 30–37 s per chain at L27) and the table's direct sum (52 s, one warp per block, ~40 % lane use) are the next DeepDisp/table items.
