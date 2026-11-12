# GPU DeepDisp on StreamFFT (P8 port)

Branch `zoom-lpt-outside`. Code: `lib/StreamFFT` (new), `lib/ZoomLPT/src/deepdisp.jl`, `lib/ZoomLPT/scripts/gpufft/`.
Logs and raw numbers: `/zpool/nvme/data/tabel_scratch/deepzoom/gpufft/`.

## 1. StreamFFT design

One workhorse, `spectral_apply!(eng, src, outs; P, off, h, filter)`:

    dest_o = crop_o( IFFT_Qo( resize_{P->Qo}( M_o(k) * FFT_P( embed(src, off) ) ) ) )   for every output o

- `Mult`: `:id`, `:grad` (coef·i k_a/k²), `:tide` (k_a k_b/k²), applied in k-space.
- `Out(dest; mult, Q, off)`: spectral resize P→Q with Nyquist dropped (the 3/2-rule convention) and a crop window.
- Plain transforms: `rfft3/irfft3/fft3/ifft3`, and the blocked-layout `fft3_blocked/ifft3_blocked`.
- Engine: `Engine(T; budget, host_budget, path=:auto|:A|:B|:cpu, nslots=3, chunk, prune)`. `T` = Float32 or Float64 on the device.
- Path selection: `:auto` takes A if the model (4.5·V·sizeof(T) + I/O) fits the budget (default: 88 % of min(free, `JULIA_CUDA_HARD_MEMORY_LIMIT`)), else B.
- Host-memory check: if even the blocked spectrum plus one output exceeds `host_budget`, it throws an error that states the requirement in GB.
- `:cpu` is an FFTW reference with identical semantics.

**Path A.** Upload once, CUFFT 3D (r2c/c2r), all outputs from the resident spectrum.

**Path B** (all host intermediates are pinned, pooled in the engine, allocated and first-touched once):

1. **Pass 1.** Contiguous dim-3 slabs → H2D (direct DMA if the source is pinned, else staged) → CUFFT 2D (dims 1,2) → a device kernel (`k_relayout!`) re-blocks (N1h,N2,s) to (c,N2,s,nb) → one contiguous D2H per block.
2. **Pass 2.** Each block (c,N2,N3) is one contiguous H2D → 1-D FFT along dim 3 → fused multiply (a custom kernel that evaluates the Poisson factors in registers) and resize of dims 2,3 → 1-D inverse → D2H of only the needed planes.
3. **Pass 3.** Contiguous slabs → H2D → device `k_unlayout!` → CUFFT 2D c2r → crop → D2H (direct if the destination is pinned).

Properties:
- Three streams (`nslots=3`) with per-slot device buffers and pinned staging (pass 1 and pass 3, pageable endpoints).
- No host transpose on the hot path. The `Blocked` spectrum is passed between the forward and inverse transform; host re-blocking only occurs in the standard-layout `rfft3/fft3/irfft3/ifft3` API (threaded, cache-ordered).
- Several outputs share one forward transform. Outputs are processed in groups bounded by the host budget.
- Zero-padding pruning (`prune=true`): only the nonzero input planes are uploaded and transformed in pass 1/2, and only the needed output planes are inverted and downloaded.

**Precision.** Float32 on the device by default (Float64 option). DeepDisp's harmonic fit, the bulk V and all frame-relative arrays stay Float64 on the host.

## 2. Accuracy (relative L2 error vs FFTW Float64)

rfft; the round trip is similar. Path B is bit-identical to Path A for T = Float32 up to 768³ (CUFFT 3D evidently uses the same 2D+1D decomposition).

| N | f32 A | f32 B | f64 A | f64 B |
|---|---|---|---|---|
| 64 | 2.3e-7 | 2.3e-7 | 3.8e-16 | 3.8e-16 |
| 128 | 2.4e-7 | 2.4e-7 | 4.3e-16 | 4.3e-16 |
| 256 | 2.8e-7 | 2.8e-7 | 4.8e-16 | 4.8e-16 |
| 512 | 3.2e-7 | 3.2e-7 | 5.2e-16 | 5.2e-16 |
| 768 | 3.1e-7 | 3.1e-7 | – | – |
| 1024 | skipped (A needs ~26 / 52 GB > 18 GiB budget) | 3.9e-7 | skipped | 5.8e-16 |

Timings with a pageable source and the standard-layout API (budget 18 GiB):

| N | f32 A | f32 B | f64 A | f64 B |
|---|---|---|---|---|
| 512 | 0.27 s | 0.26 s | 0.55 s | 0.51 s |
| 768 | 0.88 s | 1.08 s | – | – |
| 1024 | – | 2.0 s | – | 3.2 s |

For comparison, FFTW with 1 thread takes 2.5 s at 512³ and 21 s at 1024³.

c2c is tested to the same level (`lib/StreamFFT/test/runtests.jl`: 50 tests, A and B, f32/f64, padded/resized/mult/filter, prune on/off, host-memory error).

## 3. Forced out-of-core

512³ padded Poisson problem (n=256 at offset 128, 9 outputs: ψ_x,y,z and T_ij), budget 512 MiB (`bench_ooc.jl`):

| | time | device peak (NVML, above baseline) | diff to Path A |
|---|---|---|---|
| Path A, f32 | 0.84 s | 0.56 GiB (sampled) | – |
| Path B, f32, prune | 0.44 s | 0.50 GiB | 0 (bit-identical) |
| Path B, f32, no prune | 0.61 s | 0.59 GiB | 0 |
| Path B, f64, prune | 0.75 s | 0.47 GiB | 0 |
| Path B, f64, no prune | 1.19 s | 0.53 GiB | 0 |

- Zero-padding pruning saves 28 % (f32) to 37 % (f64) of the wall time.
- Peak device use overshoots the 0.50 GiB budget by up to 0.09 GiB in the unpruned runs. This is CUFFT plan workspace, which is not in the slot sizing model.
- The NVML sampler (50 ms) is coarse for Path A.
- DeepDisp with the engine forced to Path B and a 64 MiB budget on the 14-level L20 hierarchy gives the same accuracy as Path A (see §5).

## 4. Large transform (> GPU memory)

2048³ **complex64 c2c** = 64 GiB per array, budget 18 GiB. The GPU has 46 GiB and the run used a 20 GiB hard limit; the device peak was 9.9 GiB (`bench_large.jl`). Pinned source and destination, blocked spectrum, `numactl --cpunodebind=6,7 --preferred=6` (the GPU hangs off NUMA node 6), `-t 16`.

| | before the rework | after |
|---|---|---|
| forward | 66.6 s (pin 18.7 s, pass 1 29.7 s, deblock 4.6 s) | **7.6 s** (pass 1 3.7 s, pass 2 3.9 s) |
| inverse | 48.1 s (block 25.6 s) | **9.5 s** (pass 2 4.8 s, pass 3 4.3 s) |

- PCIe moved per direction in a forward transform: 137 GB in 7.6 s = **18 GB/s per direction, concurrent**.
- Measured PCIe ceiling (gen4 x16, pinned, local NUMA; `bw.jl`): 24–27 GB/s one way, 37–42 GB/s total with H2D and D2H concurrent. Interleaved NUMA memory gives only 17–21 GB/s.
- One-time pinning of the 4 × 64 GiB buffers: about 40–55 s in the first call, then reused.
- Correctness at 2048³: Parseval error 2.8e-7. Three injected plane waves at the exact modes are recovered to 6 digits. Round trip 5.7e-7.
- Host memory: peak RSS 266 GiB (A, out, H, spectrum buffers, all pinned).

What changed since the first version, as asked in the second brief:
1. Pooled pinned buffers (registered once per engine) and parallel first-touch.
2. The blocked spectrum is kept across forward → inverse. The standard-layout API still pays a host re-block, now with a cache-friendly loop order.
3. Device re-blocking kernels instead of strided or per-block copies.
4. Three streams.
5. A custom multiply/resize kernel. The earlier version used a 4-argument broadcast, which accounted for 76 % of GPU time.
6. The identity operator is scaled in place with no copy.
7. Direct DMA for pinned sources and destinations.
8. No GC or reclaim between passes.

A profile at 1024³ with nsys (`prof2.jl`, before the last two fixes): H2D 12.8 GB/s and D2H 22.5 GB/s while active, with about 0.25 s of dead time at each pass boundary. This matches the remaining 1.3–1.5× gap to the PCIe ceiling.

Not done: the 2048³ r2c case, and Path A at 1024³ (it needs more than the 18 GiB budget).

## 5. DeepDisp GPU vs CPU

Lockstep comparison (`compare.jl`): both solvers advance level by level from their own previous state; relative rms differences, GPU Float32 FFTs vs CPU FFTW Float64 reference (legacy fit).

| hierarchy | levels | worst rel-rms ψ₁ / T / ψ₂ / S | worst max-norm ψ₁ / T / ψ₂ |
|---|---|---|---|
| L20 (MUSIC) | 7–20 | 2.7e-7 / 3.7e-7 / 1.5e-6 / 1.4e-6 | 6.3e-7 / 6.8e-7 / 1.6e-6 |
| L33 sub-cube | 7–33 | 3.8e-7 / 3.7e-7 / 1.4e-6 / 1.4e-6 | 5.9e-7 / 1.0e-6 / 1.5e-6 |
| L48 sub-cube | 7–48 | 3.8e-7 / 3.7e-7 / 1.4e-6 / 1.4e-6 | 5.4e-7 / 9.3e-7 / 1.5e-6 |
| WIMP L31 rehearsal | 7–31 | 4.0e-7 / 3.7e-7 / 1.5e-6 / 1.4e-6 | 6.4e-7 / 7.6e-7 / 1.6e-6 |
| **P8 microhalo (outside), 28 levels, 348³ finest** | 7–34 | 4.6e-7 / 4.1e-7 / 1.6e-6 / 1.4e-6 | 7.7e-7 / 2.1e-6 / 1.5e-6 |
| L20, Path B forced (64 MiB) | 7–20 | 2.9e-7 / 3.7e-7 / 1.5e-6 / 1.4e-6 | – |

- All within the 1e-5 target; the worst entry is 2.1e-6.
- Float64 GPU vs CPU: round-off (4.6e-16 on `poisson_all` for white noise; the synthetic 3-level test passes at 1e-9, Path A and Path B).

Design change that the comparison forced (necessary for CPU/GPU parity): the FFTW path took the Nyquist plane of the other axes as +N/2, so the result depended on which axis is the r2c half axis. The ψ and off-diagonal T gave 15–35 % differences for white noise and 0.4–4 % on MUSIC data. `DeepDisp.NYQUIST = :zero` (default) now sets the odd factors to zero on Nyquist planes, on both CPU and GPU. This changes CPU outputs only in the Nyquist planes; `NYQUIST[] = :legacy` restores the old CPU behaviour.

## 6. Speed-up (P8 microhalo hierarchy, outside, 28 levels, one DeepDisp run)

Machine shared; CPU = single-thread FFTW; BLAS 16 threads.

| configuration | total |
|---|---|
| CPU (legacy fit) | 385–431 s |
| GPU FFT only, legacy fit | 143 s (2.8×) |
| + batched design / cached TSQR / threaded interp & blend | 74–82 s (**5.2×**, warm); ~30 s of that is first-call JIT/CUDA init |

Per-level profile (finest level, 348³, CPU → GPU):

| component | CPU | GPU |
|---|---|---|
| FFT (all solves) | 184 s | 4.0 s (46×) |
| fit design | 1.5 s | 1.3 s |
| fit LSQ | 0.9 s | 0.04 s |
| fine-grid evaluation | 2.2 s | 1.2 s |
| interpolation | 3.7 s | 1.1 s |
| level total | 199 s | 13 s |

The 66³ mid-hierarchy levels were dominated by the harmonic fit (about 3.5 s per level, QR of ~100k×324). Changes:
- **Cached TSQR.** The design depends only on (D, fit grid, mask), not on the data or the level scale. The ψ and T blocks are QR-factorised once per footprint size and cached. Each level then solves a 650×324 system with the same column-pivoted rank-revealing QR. Orthogonal invariance gives the same solution; measured agreement is 1e-13 even at cond(A) ≈ 1e13. Normal equations were rejected because they square that condition number.
- **Batched design evaluation.**
- **Threaded banded interpolation.**
- **Threaded blend and permute.**

Remaining cost: each new footprint size (about 6 in the hierarchy) pays a ~2.4 s design/QR on its first appearance; the finest level's host-side elementwise work (~5 s) is not yet threaded.

The ADR estimate of "75 min on CPU" is for the full production set (several providers × 28–34 levels, inside + outside). One run here is 6.5 min on the CPU, so the end-to-end saving is about 5× per run, not 20–50×. The FFT itself is 46× faster, but the small-patch fit was the real bottleneck.

## 7. Usage

    using StreamFFT, CUDA, ZoomLPT
    eng = StreamFFT.Engine(Float32; budget = 18*2^30)          # path auto; or path=:A / :B / :cpu
    prov = ZoomLPT.DeepDisp.deepdisp_provider(order = 2, engine = eng)   # or DeepDisp.use_engine!(eng)

- The pinned pool persists in `eng`; `release!(eng)` frees it.
- For out-of-core use, bind NUMA: `numactl --cpunodebind=6,7 --preferred=6`. Do not bind runs that use heavy threaded BLAS: on a loaded box the 16-core binding made the fit 30× slower.
- Tests: `lib/StreamFFT/test/runtests.jl` and `lib/ZoomLPT/scripts/gpufft/test_gpu_deepdisp.jl`, run in the `scripts/gpufft` environment. `test_deepdisp.jl` runs the CPU-side engine tests and spawns the GPU script when a GPU is free.

## 8. Problems and caveats

- Path B device use can exceed the budget slightly (CUFFT workspace; +18 % at 512 MiB).
- The standard-layout `rfft3/fft3` returns a host re-blocked array. At 2048³ this is 4.6 s forward, and the inverse's block step was 25 s before the loop reorder (not re-measured at 2048³).
- A caller who needs the full speed should use `fft3_blocked/ifft3_blocked`.
- Other environments that depend on ZoomLPT now need StreamFFT resolvable (`[sources]` is honoured only in the root project): `ZoomLPT/test` is updated; `scripts/Project.toml` and others must `Pkg.develop` it.
- GPU timing on this box is noisy (load average 15–38, other agents' jobs on NUMA nodes 6–7).
- Not done: r2c 2048³; Path A at 1024³ (>18 GiB budget); the finest-level host elementwise operations (Sfun/edgewin/blockavg) and the per-footprint design cost are the next targets for the end-to-end time.
