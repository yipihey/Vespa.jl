# T0 generator on the GPU (WP-K, 2026-11-11)

`generate_table(...; device = :gpu)` reproduces the CPU table (agreement <= 2e-5 rms g_N at D >= 0.02 in all tested cases) in seconds instead of hours:
Np = 256 (one T2a halo) takes 2.8 s per table (CPU: ~3300 s), Np = 512 (T4: L = 1, l_max = 24, N_t = 16) takes 31 s and fits the 20 GiB limit.
The CPU path (the default) is unchanged and bit-identical (alm sha256 of the Np = 64 T1 table equals the pre-WP-K one).

Code: `src/generator.jl` (the `device`, `mesh`, `lean` keywords; stubs), `ext/ZoomLPTCUDAExt.jl` (section "TABLE GENERATOR (WP-K)"),
`ext/ZoomLPTGPUShapesExt.jl` (new: Float32 nLPT through DiscoDJNative's CUDA path; weak deps CUDA + DiscoDJNative), `scripts/gpu_gen/` (own environment, because the
new extension changes ZoomLPT's Manifest entry), `test/test_generator_gpu.jl` (skipped without a GPU; runs `scripts/gpu_gen/test_gpu_small.jl` in a subprocess).
Data: `/zpool/nvme/data/tabel_scratch/zoomlpt/wpK/`.

## 1. CPU profile (Np = 64, 8 threads, one D node, steady state; `scripts/gpu_gen/profile_cpu.jl`)
| component | T1 geometry | T2a-like | scaling |
|---|---|---|---|
| remainder profile smoothing (B-spline convolution on the M = 3Np mesh) | 1.17 s (69 %) | 1.14 s (67 %) | M^3 |
| image correction (144^3 / 48^3 meshes, PCS of the inner elements) | 0.30 s (17 %) | 0.30 s (18 %) | inner elements + const |
| remainder FFT Poisson (192^3) | 0.17 s (10 %) | 0.18 s (11 %) | M^3 log M |
| remainder PCS assignment | 0.04 s (3 %) | 0.05 s (3 %) | Np^3 |
| direct interior sum (l <= 24) | 0.005 s (0.3 %) | 0.016 s (0.9 %) | inner elements |
| positions (displacement of the F elements) | 0.007 s | 0.007 s | Np^3 |
| total | 1.7 s (x16 nodes = 27 s) | 1.7 s | |

LPT shapes (3LPT Float64) 0.6 s; ZoomSetup 18 s (zone split + compilation). Whole CPU tables: Np = 64 30 s, Np = 128 143 s (measured), Np = 256 ~3300 s (T3).
At Np = 256 the mesh parts (profile smoothing at 768^3, PCS, FFT) dominate, not the direct sum: the 16.7M-element direct sum is only ~1 s per node on 8 threads.

## 2. What was ported (all Float32 on the device; frame, zone S data, projection onto l <= l_max and the dQ_F bookkeeping stay on the host in Float64)
* Element positions are never stored: x_j - x_c = h(n_j + g) + sum_n D^n psi_n,j - shift is rebuilt in every kernel from the lattice index, the Float32 shapes (Np^3 x 3 per order, 36 B/element at 3LPT) and the host frame.
  n_j is an exact integer, n + g is summed by two-sum and h(n+g) by fma, so the position carries one final rounding.
* Taper weights use the distance to the taper edge from the exact integer lattice offsets (difference of squares), not ULP(s)/t. Without this the weights carry random errors that add up in the cancelling direct sum (this halved the error).
* **Direct interior sum** (`k_gen_direct!`): one warp per chunk of 2048 inner elements; lane m = azimuthal order; irregular solid-harmonic recurrence in l with shared-memory accumulators (Kahan-compensated),
  x/rho0 scaling with rho0 = 2^floor(log2(R_S - t/2)) (exact, keeps r^-(l+1) in range at l = 24); per-chunk partial sums reduced on the host in Float64. 16 nodes at Np = 512 (42M inner elements): 6.7 s.
* **Remainder** (`k_gen_dep_rem!`, `k_gen_profile!`, `k_sphere1!`): PCS deposit with atomics (mesh coordinates as exact integer + small fractional part), B-spline-smoothed analytic profile subtracted in place on the device
  (same midpoint sub-sampling as the CPU), in-place CUFFT Poisson solve, 6-point Lagrange sampling on the projection sphere. Also yields R_valid and the nearest remainder element (atomic min).
* **Image correction** (`k_gen_dep_inner!`, same profile kernel with the inner profile, 3L and L meshes, `k_sphere!`).
* **LPT shapes** at Np = 512: DiscoDJNative `compute_core` CUDA path in Float32 through `ZoomLPTGPUShapesExt` (the supergauss filter is applied in k-space on the device).
  The 3/2-rule de-aliasing grid (ext = 3Np/2 = 768) needs > 20 GiB (OOM in both the `:fast` and `:lean` engines); the `:lean` (term-by-term) engine with ext = Np = 512 fits (17 GiB fails, 20 GiB passes) and takes 18 s.
  ext = Np is accurate only for a band-limited field: with the report-I super-Gaussian filter at k_c = 0.4 k_Nyquist (n = 6) the shapes agree with the 3/2 rule to 6e-7 (psi_2) and 3e-5 (psi_3) rms (Np = 128 test);
  unfiltered, aliasing gives 6-50 % errors. The default is ext = 3Np/2, `:fast` engine, up to Np = 320; above that ext = Np, `:lean`, with a warning if k_c > 0.4 k_Nyq.
* **Two entry points.** (a) `generate_table(S::ZoomSetup; device = :gpu)` / `generate_table(f; device = :gpu)`: the host ZoomSetup (and CPU Float64 shapes) is built as before and only the far-field loop moves to the GPU
  (validation path, exactly the same R_proj / zone data). (b) `generate_table(f::LinearField; device = :gpu, lean = true, ...)`: shapes, zone split (Float32 superset on the device, exact Float64 classification of the superset on the host,
  identical sets to `zone_split`), mean_psi, dQ_F (exact counting, F weight 1 beyond R_S + t/2), R_proj, mesh and far field all on the device; host memory O(zones N+S). `auto_shell_width` is not supported in (b).

## 3. GPU vs CPU tables (`compare.jl`, 16 Chebyshev nodes, Float32 vs Float64; same mesh M = 3Np, `mesh = :cpu`)
Metric: max |dg| at ALL zone-N points, from the tables' a_lm (8 D values incl. off-node), in units of rms g_N = D rms|psi_1| over zone N (the WP-D definition).
| case | zone-N points | worst max dg / rms g_N | at D | CPU time | GPU time (table part) |
|---|---|---|---|---|---|
| T1 geometry Np = 64 | 17256 | 3.7e-6 | 0.02 | 30.3 s | 0.77 s |
| T2a-like Np = 64 | 233 | 7.0e-6 | 0.02 | 30.5 s | 0.74 s |
| T2a-like Np = 128 | 1896 | 9.6e-6 | 0.02 | 143 s | 1.7 s (first call) / 0.7 s |
| T2a-like Np = 128, `mesh = :auto` (M = 80) | 1896 | 1.4e-5 | 0.02 | | 0.68 s |
At D >= 0.1 all are <= 3e-6 (the error is an absolute Float32 floor, ~2e-7 rms psi_1, so it grows as 1/D in g_N units; at the T4 starting D = 0.005 it is ~4e-5).
max |dA_lm|/max|a_lm| per l (Np = 128, same mesh): l=1 3.6e-7, 2 1.5e-7, 3 3.8e-7, 4 6.2e-6, 6 2.4e-6, 8 4.4e-6, 12 3.8e-6, 16 5.8e-6, 24 7.1e-6; the per-coefficient relative differences
(floor 1e-3 max|a_l|) are 5e-5 (l=1), 7e-5 (2), 6e-5 (3), 4e-3 (4, a nearly vanishing coefficient), 1e-3 (6-24). T1 / T2a Np = 64 are similar (`cmp_*.log`).
Frame (x_c, dx_c/dD, d2x_c/dD2), zone-S shell data (q, V, psi_n), R_valid (<= 5e-6 absolute) are identical / equal to Float32 rounding: **frame and zone-S identical = true** in all cases.
alm sha256 (CPU / GPU): T1-64 6cd4285e... / b2139494...; T2a-64 6207169b... / ff0a7ae8...; T2a-128 f76813ae... / 4a292f51... (Float32 vs Float64: the checksums differ by construction).
Lean path vs host-setup path: zone sets, shell q/V, dQ_F exact; psi_1 differs by 1e-6 (Float32 vs Float64 shapes); worst dg vs CPU 5.8e-6 (T1-64), 2.7e-5 (T2a-128, D = 0.02: the Float32 nLPT shapes add ~1.4e-5).
GPU noise budget at Np = 64 / D = 0.02 (T2a-like): direct sum 4.6e-6 (Float32 per-term evaluation floor 2.9e-6, emulated), remainder 8.7e-6, image 4.5e-6; each was 3-6x larger before the position / taper-weight / Kahan fixes.

## 4. Against Ewald
CPU and GPU agree with the cached WP-D Ewald references (`wpd/refcacheF12_*`; T1 geometry, 1500 zone-N points incl. the edge; `ewald_mesh.jl`), rms g_N units:
| sigma | D | CPU mf = 3 | GPU M = 192 | GPU `:auto` |
|---|---|---|---|---|
| 0.05 | 0.04 | 6.9e-5 | 5.8e-5 | 5.0e-5 (M = 270) |
| 0.6 | 0.04 | 2.5e-5 | 2.3e-5 | 2.5e-5 (M = 240) |
| 0.6 | 1.0 | 2.2e-5 | 2.2e-5 | 2.2e-5 (M = 270) |
| 0.05 | 1.0 | 2.3e-5 | 2.2e-5 | 2.3e-5 (M = 270) |
(the floor of CPU = GPU is WP-D's 2e-5.)
**Finding (not caused by the port).** In a production-like geometry (`:t2b`: L = 500, off-centre q_c, wide inner annulus, Np = 64, 233 zone-N points; `ewald_t2a.jl`) the CPU table, and identically the GPU table, differ from a fresh Ewald reference
by 2.7e-3 rms g_N (1.3e-3 for q_c = L/2), and the error is a **pure uniform vector (l = 1)**: the fitted l >= 2 errors are <= 2e-5 (l = 2 7e-6, l = 3 4e-6, l >= 4 <= 3e-8). It is independent of the remainder mesh
(M = 48..192), of the image mesh (48, 96, 144) and of D. In the T1 geometry (thin inner annulus) the l = 1 error was 2e-5. Either the l = 1 bookkeeping of the wide-annulus periodic images or my reference is off for the l = 1 term; it needs a look before l = 1 matters
(WP-D / WP-E: frame acceleration).

## 5. Remainder-mesh rule
Measured as GPU(M) against the CPU mesh_factor = 3 result at the zone-N points (`mesh_scan.jl`, T2a-like Np = 64, R_N/R_valid = 0.73, 233 points), rms g_N, with R_proj fixed (margin = R_zero - R_proj, R_zero = min(R_out - t_out/2, nearest remainder element) - 2 sqrt(3) hm, the PCS stencil reach):
| margin / hm | 27 | 17 | 12 | 9.2 | 6.7 | 4.2 | 2.9 | 1.6 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| D = 0.04 | 9e-6 (floor) | 1.1e-5 | 1.1e-5 | 1.1e-5 | 2.6e-5 | 4.8e-5 | 3.7e-5 | 5.5e-4 | 3.5e-3 |
| D = 1 (abs. error same) | 3e-7 | 3e-7 | 3e-7 | 4e-7 | 5e-7 | 2e-6 | 5e-6 | 2e-5 (1.0) | fails |
The error depends on the margin in mesh cells only (not on M/Np, h or the amplitude). **Rule (default, `mesh = :auto`): the smallest even 7-smooth M >= 32 with (R_zero - R_proj)/hm >= 8,**
i.e. (R_out - t_out/2 - R_proj) / hm >= 8 + 2 sqrt(3) = 11.5, hm = L/M. With margins in units of the lattice: hm <= (R_out - t_out/2 - R_proj) / 11.5. Gives rms error <= 1.1e-5 g_N (D = 0.04), i.e. at the Float32 floor, and 2.6e-5 rms g_far in the Np = 512 self-consistency below.
**Node comb.** The even-integer ratio M/Np (cell-centred lattice: every element exactly on a node; node-centred: any integer ratio) must be skipped even with a large margin: M = 4Np in the T1 geometry gives 2.4e-4 against 5-7e-5 for 4.22, 4.5, 5.0 (`ewald_mesh.jl` with `MLIST`),
and WP-D's M = 2Np gave 1.9e-3. The rule therefore skips M with `M % (2Np) == 0` (offset 1) or `M % Np == 0` (offset 0). Odd ratios, M = Np (elements mid-cell) and non-integer ratios are fine; for hm >= h the PCS window zero at the lattice wave number kills the aliased Bragg peaks (hm = 6 h at Np = 512 verified below).
The dQ_F term is kept as in the CPU path (stored in the table, subtracted from the references); the profile is smoothed with the same B-spline (same sub-sampling) as the elements.
Examples: T2a-like Np = 64 / 128 / 256: M = 80-90 (vs 192 / 384 / 768); T4 (L = 1, R_N = 0.08, R_S = 0.131, R_out = 0.4): M = 84 (hm = 6.1 h) vs 1536 (impossible in 20 GiB). R_proj in the host-setup path is the stored one (D-independent, from the mf = 3 formula); in the lean path
it follows the same formula with R_zero(M).

## 6. Timing and memory (RTX A6000, JULIA_CUDA_HARD_MEMORY_LIMIT = 20 GiB, steady state = second call in the same process)
| Np | path | steady | first call (JIT) | breakdown (steady, 16 nodes) | GPU memory |
|---|---|---|---|---|---|
| 64 | host setup, table part | 0.6-0.9 s | | direct 0.1, rem 0.1, img 0.04 | < 1 GiB |
| 128 | lean, T2a-like, M = 80 | 0.72 s (shapes 0.09) | 45 s | direct 0.13, dep 0.02, img 0.04 | nvidia-smi 5.7 GiB |
| 128 | lean, T4-like | 0.95 s | 29 s | | 5.0 GiB |
| 256 | lean, T2a-like, M = 80 | 2.8 s (shapes 1.0, direct 0.94, dep 0.18, img 0.14) | 47 s | | pool high-water 16 GiB (3/2-grid nLPT + cache) |
| 256 | same, M = 768 (the CPU default) | 10.6 s (profile 5.6, FFT 0.85) | | | |
| 512 | lean, T4-like (L = 1, R_N = 0.08, D in [0.005, 0.045], k_c = 0.3 k_Nyq), M = 84 | **31 s** (shapes 18, direct 6.7, rem deposit 3.2, image 2.1) | 56 s | 42M inner elements, nN = 288k, nS = 1.10M | **17 < peak <= 20 GiB** (nLPT-limited) |
The 512 generator itself needs ~6 GiB (shapes 4.8 GiB, inner list 0.17 GiB, mesh 84^3 and 144^3 meshes negligible); the peak is the DiscoDJNative `compute_core` (lean engine, ext = 512): 14 and 17 GiB limits fail in the nLPT, 20 GiB passes.
**Np = 512 fits** (synthetic filtered Gaussian field made on the GPU: `time_gen.jl t4 512 lean field=gpu`). A fresh process pays ~45 s of JIT compilation once (a sysimage / one process for all tables removes it).
Np = 512 self-consistency (`t4_conv.jl`): auto M = 84 (hm = 6.1 h) against M = 160 (3.2 h) and M = 224 (2.3 h) at 4000 points in the zone-N ball (1000 on the edge): max dg 2.4e-5 / 2.6e-5 of rms|g_far| (D = 0.005), 8e-6 / 8.6e-6 (D = 0.045);
direct-sum chunking (2048 vs 256 elements) 3e-7. No CPU reference exists at that size.

## 7. Problems and caveats
1. **Float32 floor.** The GPU-CPU difference is an absolute floor (~2e-7 rms psi_1 at Np = 64, growing ~sqrt(N)); in g_N units it is 1e-5 at D = 0.02 and ~4e-5 at D = 0.005. The spec (<= 2e-5) is met for D >= 0.02 with the same mesh; with `:auto` at Np = 128 and with Float32 GPU shapes (lean) D = 0.02 gives 1.4e-5 / 2.7e-5.
2. The Ewald l = 1 discrepancy of the (CPU and GPU) table in wide-annulus geometries (section 4).
3. Np = 512 needs the un-padded nLPT grid (ext = Np) and therefore a filtered field; the 3/2 rule does not fit in 20 GiB.
4. T2a's w = 0.64 R_N with l_max = 24 gives R_N/R_valid ~ 0.7; `:t2a` (w = 0.64 R_N) shows 3e-3 vs Ewald (l = 1 as above, plus an unquantified l_max truncation term); `:t2b` (w = R_N) isolates l >= 2 at <= 2e-5.
5. l_max <= 31 (one lane per m), PCS only, deconv = false, LPT order <= 3, image_correction on, offset 0 or 1 on the device; other options raise errors.
6. `scripts/gpu_gen` has its own Project/Manifest (resolved with the new `ZoomLPTGPUShapesExt`); `scripts/gpu` still works for everything except the device nLPT. WP-L should use `--project=lib/ZoomLPT/scripts/gpu_gen` (or `Pkg.resolve()` its env).

# Addendum: the l = 1 discrepancy is a table bug (3L tin-foil dipole), fixed

**Diagnosis (`brute_pm.jl`, `ewald_t2a.jl`).** Third reference: brute-force periodic PM (M = 504, k = 0 dropped) of F elements minus the analytic (1 - W_S) profile, no inner/remainder/image split, force at the 233 zone-N points
(t2b geometry, D = 0.04, off-centre). Uniform parts in units of rms g_N: brute PM (-0.3638, 0.2611, 0.6559), Ewald (-0.3641, 0.2611, 0.6561), table (-0.3631, 0.2604, 0.6537): **PM and Ewald agree (3e-4, mesh/Float32 level), the table is the one that is off**
(table - Ewald = (+1.0, -0.68, -2.4)e-3). Both references are tin-foil (k = 0 dropped), so the boundary convention is not the cause.
**Cause.** The image correction uses Phi_per,3L as the stand-in for the isolated potential of the inner set (the direct sum is isolated). A k = 0-dropped 3L-periodic potential of a set with dipole p about the spherical-profile centre carries the uniform field
p/(3 (3L)^3) that the isolated one does not, so Phi_per,L - Phi_per,3L had a spurious uniform field. The inner element dipole about x_c is p = sum V w (x - x_c) = (3.2, -2.2, -7.8)e6 (h^-1 Mpc)^4; p/(3(3L)^3)/g_N = (+0.99, -0.67, -2.41)e-3,
equal to the table - Ewald discrepancy to 3 digits (0.997, -0.679, -2.407). It is large only when the inner annulus is wide (dipole ~ displacement x mass), hence 2e-5 in the thin-annulus T1 geometry. (dQ_F, the R_out taper, the profile centre and the lattice shift are not involved.)
**Fix** (generator.jl `_add_image_dipole!`, `IMAGE_DIPOLE_FIX` toggle, default on): a_{1,m} += p_m/(3(3L)^3) (x, y, z -> m = 1, -1, 0) in the CPU `_image_correction`, the GPU generator (new `k_gen_dipole!`), the zoom's N∪S image term (`zoom.jl _ns_images`, same construction)
and the GPU zoom's `_ns_images_gpu`. **This changes CPU tables** (only a_{1,m}; the CPU path is otherwise untouched; `ZL.IMAGE_DIPOLE_FIX[] = false` reproduces the old tables bit-for-bit).
**Rechecks.** Ewald, t2b Np = 64: CPU 2.7e-3 -> 2.1e-5 (D = 0.04), 2.7e-3 -> 1.9e-5 (D = 1); GPU auto-mesh 2.0e-5 / 1.9e-5; fitted l = 1 error 9e-6 (was 2.7e-3), l >= 2 unchanged (<= 7e-6). T1 geometry sigma = 0.6, D = 0.04: CPU 2.5e-5 -> 7.5e-6 (l = 1 was part of WP-D's floor), GPU auto 6.2e-6.
GPU vs CPU (new CPU refs, same mesh): T1-64 3.7e-6, T2a-64 7.0e-6, T2a-128 1.0e-5 (unchanged).
**Parity with the parent PM (zoom needs).** The brute PM is exactly the parent's operator (periodic, k = 0 dropped) applied to the zone-F source; the fixed table now matches it in l = 1 to the PM/Ewald scatter (<= 3e-4 g_N for the brute PM, 6e-6 against Ewald).
**T2a halo01_B15** (`halo_l1.jl`, real PANPHASIA field, Np = 256, lean GPU table, R_N = 35.2, D0 = 0.0255): the l = 1 force change is 1.4-1.5e-3 g_N at all D (D*rms|psi_1| = 0.28 at D0, 11.2 at D = 1), i.e. |Delta g| = 4.1e-4 (D0), 4.4e-3 (D = 0.27), 1.3e-2 (D = 0.76), 1.7e-2 (D = 1) in L-box units; the runtime N∪S image term had only 6e-6..2.7e-4 (0.015 times smaller) of it.
a_{1,m}(D0) old (GPU) (0.00762, -0.08069, 0.06638), fixed (0.00780, -0.08102, 0.06654); the WP-G stored table (mf = 2) has (0.00736, -0.08040, 0.06638).
**Effect on C5 drift.** A uniform error e(D) integrated with dp/da = 1.5 Omega_m e/(a^2 E), dx/da = p/(a^3 E) from a = 1/50 gives a rigid shift of zone N of **0.0045 / 0.0059 / 0.0079 h_mesh at z = 1 / 0.5 / 0** (h_mesh = 1.953; F term 0.00782, N∪S term 0.00012 at z = 0).
This is the shift removed by the fix. T3's LPT B = 15 vs conv-merge C5 was 0.033 vs 0.028 at z = 0 (0.014 vs 0.0098 at z = 1): the excess of 0.005 (z = 0) / 0.004 (z = 1) h is of the same size as this rigid error (0.008 / 0.0045 h), so most of the LPT-outside C5 excess is plausibly this bug; a rerun of T2a/T3 with the fixed tables (regenerate: GPU, 3 s each) is needed to confirm.
Caveat: the stored WP-G tables and the T3 runs used mf = 2 (comb, ~1e-3 in l = 4-8) and the old image term; the estimate uses the new Float32-shape table and the sign-free norm of the shift.
