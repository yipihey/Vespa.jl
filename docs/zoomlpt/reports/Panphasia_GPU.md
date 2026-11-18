# Panphasia on the GPU: why PANPHASIA was slow and big, and the device generator (ADR-0008, P1d IC pipeline)

Branches: Vespa `blockamr-stream` (`lib/Panphasia`, commits ce9e17c3, af28ef40, 9f926d31), MUSIC `music2-deep-fast` (c9cc942: meta fields + `noise_external`).
Data: `/zpool/nvme/data/tabel_scratch/icfast/panphasia/` (Fortran driver, reference dumps `small/`, `l26ref/`, runs `l26music/`, `l26gpu/`, `l27gpu/`, `l28gpu2/`,
the glibc exception table `exceptions_glibc228.bin`).

## 1. What MUSIC2-deep's PANPHASIA does, and where time and memory go

`src/plugins/random_panphasia.cc::fill_grid(level, R)` + `ext/panphasia/panphasia_routines.f` (Jenkins 2013) + `generic_lecuyer.f90` (Booth):

* **Cells.** Every MUSIC cell of the *padded* noise patch (`R.size` = TF patch + 2 x margin 4; the whole top grid at levelmin) is a PANPHASIA cell at level
  `level_p = 12 + level` (our descriptor `[Panph1,L12,(3668,1732,3177),S1,...]`: the 16384 Mpc/h box is one level-12 cell, side 1, so there is no extra
  resolution and no Fourier remap; `nxremap = nx_m = nx`).  A cell's nine properties are the 8 Legendre-block coefficients (`p000..p111`) of the cell plus one
  "independent field" Gaussian.  `return_cell_props` walks the octree from the root (8 Gaussians) down `level_p` levels; each octree node draws **64
  Gaussians** from a single L'Ecuyer multiple-recursive stream (`s_n = A1 s_{n-1} + A5 s_{n-5} mod 2^31-1`, jump-ahead by polynomial powers mod the
  characteristic polynomial; Box-Muller with glibc `log` and `sincos` in Float64) and maps the parent's 8 coefficients + 56 octree Gaussians to the 8
  children's 8 coefficients (`evaluate_panphasia`, a fixed 64-term linear map).  Per-thread cursor caches make consecutive z-cells sequential in the stream.
  Precision: integer mod-M arithmetic (exact) + IEEE Float64 (gfortran -O3, x86-64 baseline: **no FMA**, no reassociation).
* **Twice.** MUSIC evaluates every cell **twice** ("pan cells1" stores p000, p100, p010, p001, indep; "pan cells2" p110, p011, p101, p111): only five
  Float64 arrays fit its memory scheme, so the whole octree walk is repeated.  Thread scaling is linear (measured, IC_fast3: 115/58/33 s per pass at 16/32/64).
* **FFT + build.** 9 forward r2c 3-D FFTs of the padded patch (5 in "fft5+build1", 4 in "fft4+build2"), two passes over the whole half-spectrum forming
  `N(k) = sum_f K_f(k) F_f(k)` with `K_{ox,oy,oz} = prod_a (sqrt3 g_a)^{o_a} f_a^{1-o_a}` (`f = sin a/a`, `g = i (a cos a - sin a)/a^2`, `a = pi k_a/n`,
  6 transcendentals recomputed per mode and pass) and `K_indep = sqrt(1 - |prod_a (f_a + sqrt3 g_a)|^2)`; Nyquist modes keep p000's raw FFT; one
  inverse FFT ("ifft"); `R = IFFT/n^3` ("copy").  These phases are memory-bandwidth bound with FFTW_ESTIMATE plans made per call: fastest at 32 threads,
  2.8x slower at 64 (8 NUMA nodes, first-touch by the cell team) — the measured t16/t32/t64 table of IC_fast3.
* **Memory.** 5 Float64 arrays of `n^2 (n+2)` plus R: **6 x 8 n^3**.  Level 28 (finest patch n = 1576): 6 x 31.4 = 188 GB (measured 184 GB RSS);
  level 29 (n = 3114): 6 x 242 = **1.45 TB** — the planner's 1.42 TB.  The noise of every level was also written to disk (~300 GB at level 28).

## 2. The device generator (`lib/Panphasia`, KernelAbstractions, one source for CPU and CUDA)

| piece | file | what |
|---|---|---|
| RNG | `src/lecuyer.jl` | exact mod-M MRG, `boost`, `polymul`; jump table `X^(64 2^b)`, level starts; state of cell (l,x,y,z) = `boost(levstart[l], X^(64(x 4^l + y 2^l + z)))` (`cell_poly`) — any composition of the exact polynomial arithmetic gives the Fortran's state |
| octree | `src/octree.jl` | `gaussians!`, `evaluate!` in the Fortran's operation order (`@nc` macro: left-folded `_m/_a/_s`); `_posrow`/`_reflect` (register-resident rows, generated); `cell_props_ref` (scalar reference) |
| transcendentals | `src/transcend.jl`, `src/ddmath.jl`, `src/exceptions.jl` | CPU: glibc `log`/`sincos` (libm.so.6, = MUSIC). Device: double-double log/sincos (correctly rounded), a Ziv fast path (`_log_hl`, `_sincos_hl`, bound 2^-60) and an exception hash of the **6,392,913** Z (0.30 % of 2^31) where glibc 2.28 is *not* correctly rounded |
| kernels | `src/kernels.jl` | breadth-first octree per x-slab: per level (A) `_draw_k!` uniforms (one jump per 128-cell z-run), (B) `_bm_fast_k!` Box-Muller (fast path; undecided pairs compacted with an atomic counter) + `_bm_redo_k!` (dense double-double redo, 3.3 % of pairs), (C) `_evlev_k!`/`_evleaf_k!`; `xeff`/`xruns` (descriptor.jl) reproduce MUSIC's wrap and odd-offset cache semantics |
| build | `src/build.jl` | x-slab streaming: pass 1 (nine fields of a slab, 2-D FFTs over (z,y), combined into `A0 = sum_{ox=0} h_y h_z F`, `A1 = sum_{ox=1}`, `G = F_indep`, plus the kx = n/2 plane of p000); pass 2 (ky-blocks: 1-D FFTs over x, `N = f_x A0 + sqrt3 g_x A1 + K_indep G`, inverse over x); pass 3 (x-slabs: inverse 2-D FFT, 1/n^3) |
| storage | `level_noise(...; storage, nspec)` | spectra on the device, or in pinned host memory with strided `cuMemcpy3D` ky-blocks (`ext/PanphasiaCUDAExt.jl`); `nspec = 2`: the independent field in a second sweep (2/3 of the memory, cells evaluated twice, **same bits**) |
| CUDA ext | `ext/PanphasiaCUDAExt.jl` | `_m/_a/_s` -> `__nv_dmul_rn/__nv_dadd_rn/__nv_dsub_rn` (ptxas may not contract them into fma), pinning, 3-D copies |
| MUSIC side | `src/meta.jl`; MUSIC `main.cc` | meta.txt now carries `levelmin_final`, `shift`, `descriptor`; `[setup] noise_external = yes` writes meta + kernel tables only |
| pipeline | `musicconv.jl` `music_conv(...; noise)`, `deepzoom.jl`, `prepare17.jl` `panphasia_noise` | the convolution takes `noise(l, np)`; per level: 3 spectra on the device if they fit next to the convolution's carried coarse grids (P17_PAN_DEV_GIB 38), else 2, else pinned host (P17_PAN_NSPEC). `P17_NOISE_GEN = gpu` (default in `prep17_fast.sh`) / `music` (MUSIC dump, as before; `prepare17.jl` default, `prep17_fast3_gpu.sh` unchanged) |

Precision: everything stays Float64 (A6000 FP64 = 1/64 FP32).  The integer RNG (64 MRG steps + one ~60-polymul jump per 128 cells) costs 1.5 ns per
fine cell; the Box-Muller pairs are the FP64 bottleneck (~500 FP64 instructions per pair for the correctly rounded path, 8.5 ns per fine cell, at the FP64
issue limit); evaluation 1.5 ns/cell.  libdevice's `__nv_log/__nv_sincos` would be 0.2 ns per pair but differ from glibc in the last bit for 1e-4 (log)
… 3.4e-1 (sin near pi) of the inputs (`dev/mismatch.jl`), Julia's Base for 1e-4 … 3e-2: not bit-identical, hence the double-double + table route.
The cuFFT FP64 2-D transforms cost 3.5 ns/cell on smooth sizes (840) and 7-9 ns/cell on the pipeline's prime-factor sizes (596 = 4·149, 1576 = 8·197).

## 3. Bit identity and accuracy

* **Cell properties (pre-FFT): bit-identical** to MUSIC2-deep's compiled Fortran on both backends: Fortran driver (`test/fortran_driver.c`, linking the
  build's `panphasia_routines.f.o`/`generic_lecuyer.f90.o`) at level_p 32 and 40 (level-28 coordinates) and a wrapping odd-offset patch; the wrapping top
  grids of the small dump (rel = (48, 85, 67), 128^3: 18.9e6 values, 0 mismatches) and its level 9.  KA-CPU == CUDA bitwise (64^3 at level 38).
* **Transcendentals:** dd == correctly rounded (BigFloat spot checks); glibc differs from CR for 6,392,913 Z (tabulated); Ziv fast path == dd for **all
  2^31-1** inputs (`dev/ziv_check.jl`, re-run after every change); the KA-CPU engine with the device's tables == glibc (unit test).  Uniforms refined below
  1e-6 (the superjump branch, ~1e-6 of draws, not of the form u_Z) use the correctly rounded value: identical to glibc wherever glibc is correctly rounded
  (99.7 % of inputs); no mismatch was seen in the comparisons below.
* **Noise per level (FFT steps):** GPU vs MUSIC's dump, max |d| / rms: small dump 5 levels **1.0-1.5e-14**; level-26 layout, all 18 levels (L09 512^3 …
  L26 424^3) **2.6e-14 … 6.4e-14**; CPU (FFTW) vs MUSIC 0.9-1.4e-14; device vs host storage and nspec 3 vs 2: identical bits.  Tolerance used: 1e-13.
* **Downstream, level 26** (`prep17_fast.sh`, fresh MUSIC-path run `l26music/` vs GPU-path `l26gpu/`, same code): ics_tiers **4/4 bit-identical**; ics: V, level,
  qrel bit-identical, **xrel 1.16e-8, p 5.3e-8, prel 2.5e-7** (mean_psi 2.0e-8); table: frame ≤ 2.5e-7, shell ≤ 1.9e-7, alm_lattice 1.5e-8, far/alm 3.7e-2
  (= the known run-to-run value, IC_fast4 §5).  Within the established accuracy (positions ≤ 1e-7, momenta ≤ 1e-6) and the round-3/4 class
  (OOC conv vs in-core: xrel 1.0e-8, prel 2.6e-7): the 3e-14 noise difference only flips Float32 roundings downstream.

## 4. Timings and memory (A6000, levels 26/27/28)

| level (layout) | noise patch (finest) | MUSIC noise (CPU) | GPU noise (all levels) | noise+conv stage | host peak (noise path) |
|---|---|---|---|---|---|
| 26 (lmin 9, 6 tiers) | 424^3 | 67 s @32 thr (`l26ref`), 205 s on the loaded box (`l26music`); RSS 6.4 GB | **41 s** (~25 s of it kernel compilation; 13 s generation) | 60 s vs 235 s (the GPU stage waited 202 s for MUSIC); prep wall **258 s vs 431 s** | MUSIC process 6.4 GB -> 0 |
| 27 (lmin 9, 7 tiers) | 808^3 | 145 s (64/32 split teams, IC_fast4) … 207 s @32 | **75 s** (cells 38, FFT/passes 37; incl. compilation) | 136 s (`l27gpu`, P17_STOP=densities) | MUSIC ~25 GB (6 x 8 x 808^3) -> 0; device 47.7 GB pool peak |
| 28 (lmin 10, 9 tiers) | 1576^3 (+ 1084, 840, 17 x 596, top 1024) | **698 s**, 184 GB RSS (IC_fast4) + ~300 GB of dumps | **345 s** (cells 168, FFTs 76, pass 2/3 61; L28 140 s host-staged, L27 56 s 2-spectra device, L10 46 s incl. compilation) | **570 s** (`l28gpu2`) vs ≈ 760 s projected (noise 700 + last conv) | GPU process peak **319 GB** (the conv's OOC peak; Panphasia's L28 spectra +113 GB at t = 330-475 s stay below it) vs 318 GB + MUSIC 184 GB |

At level 28 the noise is now 2.0x faster than MUSIC, the separate 184 GB process and the disk dumps are gone, and the whole noise + convolution
runs in one process at the same peak.  Remaining time: Box-Muller (FP64-bound, correct rounding is ~10x libdevice) and FP64 cuFFT on prime-factor
patch sizes; a larger gain needs the fused path in §6.

## 5. Planner (`ic_plan(...; noise_gen = :gpu, pan_nspec)`, `scripts/icfast/icplan.jl`)

MUSIC's `6 x 8 np^3` separate-process term becomes `music_meta` (1 GB, 10 s) and a Panphasia term inside the convolution stage: per level `nspec` half-spectra
on the device if they fit in `pan_dev_gib` (32), else in host memory, `max(nspec S, S + 8 np^3)` with `S = 16 (np/2+1) np^2`; rates 2.4e-8 s (device) /
3.6e-8 s (host) per noise cell (fitted to `l28gpu2`), x1.6 for two spectra, + 25 s compilation.

**Level 29** (lmin 10, 10 tiers, finest noise 3114^3): PANPHASIA **1.45 TB (MUSIC) -> 0.73 TB (3 host spectra) or 0.48 TB (nspec = 2)**, device
< 10 GB of slab work; ~35 min of noise (planner: 2.1e3 s).  Level 29 is still REFUSED: the convolution's own host term (1.6 TB) and DeepDisp
(4.7 TB, device 277 GiB footprint state) remain, as in IC_fast4 §9.  The noise is no longer the blocker.

## 6. Memory options (all keep the noise bits) and what is left

* done: one level at a time, slabs (no 9 or 5 full arrays: pass-1 device work ~6 GB at any n), cells evaluated once (MUSIC: twice), device storage when it
  fits, pinned host storage otherwise, `nspec = 2` (2/3), no disk dump, no second process.
* Float32 spectra/noise: would halve the host term again (0.24 TB at level 29) but changes the noise at 1e-7 — needs Tom's agreement; not implemented.
* **Fused convolution** (next step): the convolution's first operation is the FFT of the noise, i.e. `N(k)` itself; handing pass 2's spectrum straight to the
  transfer-function multiply (+ splice) removes pass 3, the noise array (8 np^3) and the convolution's forward FFT / Path B input spectrum.
* Faster Box-Muller: a fixed-point integer evaluation (A6000 integer throughput) of log/sincos with the same rounding test could replace most FP64 work.

## 7. Tests, suites, GPU time, problems

* `lib/Panphasia/test/runtests.jl`: **45/45** (CPU + CUDA; 33 + 1 skipped CUDA-only set on CPU): RNG jumps, scalar ref == Fortran, KA-CPU == Fortran
  (3 geometries, slab independence), dd/Ziv/exception consistency (200k-point sample + CR spot checks), DDTr/ZivTr on CPU == glibc, storage/slab/nspec
  equivalence, == MUSIC small dump (CPU and CUDA), CUDA == Fortran / == CPU bitwise, CUDA build == CPU build ≤ 1e-13.  Exhaustive scans in `dev/`.
* ZoomLPT suite: **701 pass / 2 broken** (the pre-existing GPU-subprocess skips; CPU-only run, `CUDA_VISIBLE_DEVICES=`, 23 min).
* GPU time ≈ 1.2 h (L26 two prep runs 11 min, L27 3 min, L28 two noise+conv runs 21 min, tests/benchmarks ~35 min).
* Problems: the A6000 was shared with frequent short jobs (waits handled by `dev/gpurun.sh`/`run_prep.sh`); one early benchmark started while another job
  was on the GPU (timings of that run discarded); a closure-scoping bug and an async pinned-copy race were found by the tests and fixed; Ziv inside one
  kernel was slower than plain double-double (warp divergence) until the undecided pairs were compacted into a dense redo kernel.
