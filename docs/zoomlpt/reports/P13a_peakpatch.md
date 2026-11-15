# P13a: GPU LPT peak-patch target finder

Code: `lib/ZoomLPT/src/peakpatch.jl` (module `ZoomLPT.PeakPatch`), GPU kernels `lib/ZoomLPT/ext/peakpatch_gpu.jl` (in `ZoomLPTCUDAExt`), top-hat window in StreamFFT (`Mult(...; win = R)`), tests `lib/ZoomLPT/test/test_peakpatch.jl` (42 tests, CPU, ~35 s; full ZoomLPT suite 559/559 green, 16.5 min), scripts `lib/ZoomLPT/scripts/p13a/`. Data and logs: `/zpool/nvme/data/tabel_scratch/deepzoom/p13a/` (`patches_{t4,p10}.h5`, `validate_*.txt`, `infall_*.txt`, `p12_*.txt`, `fof_*_z{30,25}.h5`). Criteria: `P13a_criteria_frozen.md` (written 09:59, first run 10:12, committed afterwards as 296388f5).

**Verdict in one paragraph.** The method as frozen (Bond–Myers ellipsoid, freeze at 0.178, threshold exactly the table) finds the right places (Lagrangian centres within 0.3-0.4 R_p of the FoF centres for 70-90 % of halos) but the wrong masses: patches are 3-5× too light and too few (fails frozen criteria (a) and (b) mass). A single global rescaling of the collapse threshold, `barrier_scale` b (collapse iff h D(z) >= b), fixes this: b = 0.8 passes (a) and (b) on both parents (calibrated post hoc on T4, tested out of sample on P10); b = 0.84 = sqrt(0.707), the Sheth–Tormen rescaling chosen a priori from the literature, passes T4 but is 20-30 % low on P10. The infall-region predictor (c) works for T4 B1/B2/A2 (recall >= 0.97) but fails for T005 and A1 (criteria not met). The P12 stress test (d): as a scan on the nested level patch alone it fails (the outside tide is missing); with the full-field tide at q_c from the P12 ICs the collapse table predicts the coherent collapse (z_c = 29 at 10-30 R_L, R_p ~ 75 R_L for z_end = 28) correctly.

## 1. Method (as implemented)

1. **Smoothing.** Spherical top-hat W(kR) on a geometric ladder (30 radii/decade; criteria said >= 12). One forward `rfft` per batch of radii (`nbatch` = 3 radii x 6 components); every (R, T_ab) is a StreamFFT `Out` with `Mult(:tide, a, b; win = R)` on a coarsened inverse grid Q = N/2^m with the coarsest spacing L/Q <= R/2.5 (spectrum truncated at k = 2 pi Q/(2L), W(kR) <~ 0.07 there). Cost per radius therefore scales as (R/h)^-3. delta_R = tr T_R (no separate output). Path A only (Path B rejects `win`). Ladder starts at 5 cells (P10) / 3.5 cells (T4), ends at 128 / 64 cells.
2. **Collapse.** `ellipsoid_collapse(r2, r3)`: homogeneous ellipsoid in EdS, x_i = a_i/a, x_i'' + x_i'/2 = x_i/2 - 1.5 x_i F_i, F_i = (1+delta)/3 + delta (b_i - 2/3)/2 + s (l_i - delta_0/3), b_i by Carlson R_D, linear external tide l_i - delta_0/3 growing with s = D l_1 (the self-tide term is second order in the initial perturbation, so the external tide carries all the linear anisotropy), Zel'dovich ICs at s0 = 1e-5, Dormand–Prince with event detection. **Freeze-out:** each axis freezes at a_i/a = 0.178 (= 178^(-1/3) of the initial comoving radius, where the sphere virialises); collapse = freeze of the **third** axis. Tabulated once as ln g(r2, r3), g = D_c l_1, on a 41x41 grid r in [-1, 1]; sphere calibrated to delta_c = 1.68647 (the exact sphere hits x = 0.178 at delta_lin = 1.60, so all g are multiplied by 1.059). Check against the Bond–Myers/SMT fit delta_ec(e,p) = delta_sc{1 + 0.47 [5(e^2+p^2)(delta_ec/delta_sc)^2]^0.615}: (e,p) = (0.33, 0): 2.56 vs 2.46 (4 %; the unit test asserts 8 % along p = 0); (0.125, 0.125): 1.81 vs 2.0 (9 %; the sign convention of the p^2 term in my recollection of the fit is the least certain part, so I do not read that as an ODE error). The SMT moving barrier `smt_barrier` is provided as the cross-check option (not used as a threshold).
   Growth: `GrowthTable` from `lincosmo.jl` (all-matter, radiation-aware, `LinBackground`) or the legacy `growth_D(Omega_m)`. **The parents were evolved with the legacy matter+Lambda growth, so validation uses the legacy table.** Field convention: delta extrapolated to D = 1 (z = 0); h = l_1/g; collapsed by z iff h D(z) >= b.
3. **Patches.** Candidates: local maxima (26 neighbours on the Q grid) of h at each radius with h D(z_min) >= b. **Bond–Myers exclusion** (not PINOCCHIO merging): by decreasing R, a candidate whose centre lies within `excl` x R_a of an accepted patch is dropped (excl = 1; 0.5 and 1.5 change nothing: T4 median MF ratio 0.16/0.13/0.13 for 0.5/1/1.5). R_p = largest ladder radius collapsed by z_end (quantised, step 0.10 dex in M); M = rho_m 4 pi R_p^3/3; z_c from the candidate's own h; nu = delta_R/sigma_R with sigma the realisation's own box variance of delta_R (`nusc` = delta_sc/(D(z_c) sigma)); l_1 >= l_2 >= l_3 and eigenvectors of T_R; isolation flag = no accepted larger patch overlaps (d >= R_a + R_p) and `dlarger` = distance to the nearest larger patch in units of its R; environment = mean linear delta in spheres of 5 R_p and 20 R_p (block-average pyramid; NaN if the radius > L/2). Sub-patches swallowed by exclusion are counted (`nrejected`).
4. **Infall region** (`predict_infall`): truncated 2LPT: lattice optionally spectrally coarsened (P10: 512^3), Gaussian truncation R_s = 0.1 R_p (Coles, Melott & Shandarin 1993 style, to avoid multistream overshoot), x = q + D psi_1 + D^2 psi_2 from `DeepDisp.solve_periodic` on the GPU StreamFFT engine; Eulerian patch centre = mean displaced position of the points within R_p/2 of q_c; region = lattice points within `region_factor` (3) x 0.178 R_p of it (min-image).

## 2. API

```julia
g   = PeakPatch.GrowthTable(Ωm)            # or GrowthTable(LinBackground(...); mode = :all); growth_at(g, z), z_of_D(g, D)
tab = PeakPatch.default_table()            # ellipsoid collapse table (once, ~2 s on 16 threads); ellipsoid_collapse(r2, r3), ec_fit, smt_barrier
eng = StreamFFT.Engine(Float32; path = :A) # GPU; default CPU engine (tests)
scan = scan_peaks(δ, L, ladder(Rmin, Rmax; per_decade = 30); growth = g, zmin = 20.0, table = tab, engine = eng)   # GPU kernels used automatically
pat  = find_patches(scan, z_end; growth = g, Ωm, excl = 1.0, pyr = sphere_pyramid(δ), barrier_scale = 1.0)        # Patches: q R M zc nu nusc delta lam evec isolated dlarger env5 env20
inf  = predict_infall(δ, L, pat.q[:, i], pat.R[i], z_end; growth = g, order = 2, Rs_frac = 0.1, region_factor = 3.0, coarsen = 512, engine = eng)  # idx, qrel, xc, ...
```

## 3. Validation against the frozen criteria

Parents: T4 (512^3, 1 Mpc/h, mp = 641 Msun/h), P10 (1024^3, 0.5 Mpc/h, mp = 10.0 Msun/h). FoF b = 0.2, >= 32 particles (P10: top 400 groups at z = 20 only, complete for Np >= 3824; z = 30/25 FoF re-run for all groups, same operator). P10 has no sample "0.5-2e6 Msun/h" of >= 20 halos (14 exist in the catalogue). Full tables: `validate_{t4,p10}.txt`.

### (a) Mass function at z = 20 (patch/FoF in 0.25 dex bins with >= 20 FoF halos)

| variant | T4 median [min, max] | P10 median [min, max] | criterion (every bin in [0.5, 2], median in [0.7, 1.4]) |
|---|---|---|---|
| **frozen method, b = 1** | 0.13 [0.08, 0.29] | 0.11 [0.07, 0.18] | **FAIL both** |
| b = 0.9 | 0.51 [0.35, 0.59] | 0.29 [0.24, 0.54] | fail |
| b = 0.84 (= sqrt(a_ST), a priori) | 0.91 [0.65, 1.04] | 0.57 [0.38, 0.86] | T4 pass, P10 fail |
| **b = 0.8 (post hoc, fit on T4)** | 1.22 [1.03, 1.52] | 0.78 [0.55, 1.09] | **pass both** |
| b = 0.7 | 2.9 | 1.9 | fail (too many) |

Why the frozen version is low: a spherical-only table (h = delta_R/1.686, same pipeline) gives 0.4-0.7 of FoF on T4, close to Press–Schechter with the box's own sigma(R) (PS: 0.8, 0.3, 0.4, 0.13 of FoF in the first four bins; ST: 1.9, 0.8, 1.3, 0.5), and the ellipsoidal threshold (delta_ec ~ 1.3-1.5 delta_sc for e ~ 0.2-0.3) lowers it a further factor 3-5. Sheth–Tormen compensate by sqrt(0.707) = 0.84 in the barrier ("the ellipsoid barrier alone over-suppresses"), which is exactly the direction and size of the b that works. Trend of ln(M_patch/M_FoF) with log10 Np (b = 0.8): T4 -0.28, P10 -0.18 (flat to a factor 1.5 across 1.5 decades); frozen: -1.1 / -0.7 (large-mass patches are too light: FoF halos are mergers of several patches). z = 25 and z = 30 (b = 0.84): T4 patches/FoF 1.4, 1.7, 0.24, 1.0, 1.0 (z = 25), P10 0.68-0.89 in the four populated bins (z = 25), 0.68, 1.0, 0.56, 0.33 (z = 30).

### (b) One-to-one matching at z = 20 (FoF Lagrangian centre -> nearest unused patch, accepted if < 1 R_p)

| variant | sample | matched | median abs(dq)/R_p | M_patch/M_FoF median [16, 84 %] |
|---|---|---|---|---|
| T4 frozen | 20 most massive / Np 300-3000 / 0.5-2e6 | 70 % / 25 % / 49 % | 0.43 / 0.34 / 0.38 | 0.20 [0.09, 0.31] / 0.36 / 0.23 |
| T4 b = 0.84 | same | 90 / 84 / 93 % | 0.38 / 0.31 / 0.36 | 0.65 [0.45, 0.94] / 0.72 / 0.64 |
| **T4 b = 0.8** | same | **90 / 90 / 96 %** | 0.41 / 0.29 / 0.32 | **0.81 [0.70, 1.19] / 0.92 [0.56, 1.43] / 0.82 [0.50, 1.33]** |
| P10 frozen | 20 most massive / 0.5-2e6 (14) / all 400 | 35 / 50 / 38 % | 0.70 / 0.70 / 0.53 | 0.09 [0.03, 0.22] / 0.09 / 0.19 |
| P10 b = 0.84 | same | 85 / 93 / 79 % | 0.47 / 0.47 / 0.39 | 0.31 [0.27, 0.50] / 0.31 / 0.49 |
| **P10 b = 0.8** | same | **80 / 86 / 85 %** | 0.39 / 0.39 / 0.37 | **0.52 [0.39, 0.81] / 0.52 / 0.64 [0.35, 1.00]** |

Frozen: matching fraction and mass ratio fail on both parents; positions are good (the centre offsets are 0.3-0.5 R_p even for the frozen method). b = 0.8 passes (matched >= 70 %, offset <= 0.5, ratio median in [0.5, 2], 16-84 % inside a factor 3); the P10 mass ratio is just inside. The P10 top halo (Np = 8.1e5, a multiple merger) is not matched by one patch at any b.
**z_c against first FoF appearance** (observed class 30/25/20 from the FoF catalogues, predicted class = a patch within the FoF Lagrangian radius in the z_end = 30 / 25 / 20 catalogue; 314 T4, 400 P10 halos): frozen 51 % (T4), 3 % (P10); b = 0.84: 73 % / 22 %; **b = 0.8: 75 % (T4, pass) / 40 % (P10, fail)**. The patches' own z_c at R_p is 20.3-20.5 (median) by construction, so it carries no information about first appearance; the usable predictor is the catalogue at earlier z_end. P10's halos at z = 30 are small (largest 13378 particles) and below the ladder start, so the P10 class test is dominated by resolution (ladder minimum 5 cells = 524 particles).

### (c) Infall region (b = 0.84 patches, 2LPT, region = 3 x 0.178 R_p; `infall_bs0.84.txt`)

| target | FoF Np | patch R_p [cells] | M_patch/M_FoF | recall | V_pred/V_actual | Jaccard | pct50/90 of abs(q) actual -> predicted [R_p] |
|---|---|---|---|---|---|---|---|
| T005 (P10) | 124065 | 19.9 | 0.27 | **0.39** | 0.58 | 0.33 | 1.45/2.23 -> 1.04/1.52 |
| A1 (T4) | 194 | **no patch** (nearest 16 R_p away) | | **0** | | | |
| A2 | 133 | 3.8 | 1.70 | 1.00 | 3.7 | 0.27 | 0.75/0.95 -> 1.09/1.69 |
| B1 | 1317 | 6.5 | 0.86 | 0.97 | 1.6 | 0.60 | 0.83/1.10 -> 0.99/1.32 |
| B2 | 935 | 6.0 | 0.96 | 0.97 | 1.8 | 0.52 | 0.85/1.18 -> 0.99/1.36 |

Criterion (recall >= 0.8 for >= 4 of 5, volume <= 5x, p90 within 1.5x): **fails (3/5)**. For the three targets whose patches are well matched the prediction is good: recall 0.97-1.0 with a region only 1.6-1.8x the true volume (B1/B2) and 90th percentiles within 1.2x. T005's patch holds 27 % of the FoF mass (the FoF halo is a merger product; the Lagrangian region is a 2.5 : 1.9 : 1.2 R_p ellipsoid vs predicted 1.9 : 1.1 : 1.05), so the region is too small: with region_factor = 6 (sensitivity only, not used to select) recall 0.72 and p90 2.16 vs 2.23, but the volume is then 2-14x too large and A2/B1/B2 lose precision. A1 (194 particles, R_L = 3.6 cells) is at the ladder minimum (3.5 cells) and no patch forms: finder resolution floor, ~200 particles.

### (d) P12 stress test (`p12_stress.txt`, `p12_fulltide.txt`)

* **As a scan on the nested level patch** (level 27, 350^3, 6.4 R_L cells, zero-padded isolated, edge-tapered; linear delta of the P12 inside field scaled to D(z = 28) = 1 with the run's own `dgrowth.csv`): **no patch collapses by z = 28** (12 candidates at z >= 20, none at z_end = 28 for b = 1, 0.84, 0.8). Cause, measured: the patch holds only the field inside ~2200 R_L. The linear tide at q_c from this cube at 25 R_L is l = (0.58, 0.37, 0.17) at z = 28, against (0.99, 0.72, 0.32) from the full P12 ICs (`analyze_p12.py` displacement-gradient fit at 10-30 R_L): the outside carries ~40 % of the tide, as the ADR rarity analysis implied (37-69 % of the variance lies at 1e3-1e4 R_L). A nested-level scan therefore needs the DeepDisp tide (the outside harmonic part) rather than the delta cube; I did not wire `scan_peaks` to `DeepDisp.solve_deep` (the DeepDisp P12 run is ~20 min of GPU and the interface differs). **Not predicted by the scan.**
* **With the full-field tide at q_c** (same collapse table, `p12_fulltide.jl`): lambda(z = 28) = (0.992, 0.723, 0.322) at 10 R_L (e = 0.165, p = -0.03), (0.990, 0.718, 0.318) at 30, (0.966, 0.687, 0.300) at 100, (0.895, 0.614, 0.273) at 200 R_L; z_ZA (first axis, D l_1 = 1) = 27.8, 27.7, 26.9, 24.6; **ellipsoid third-axis z_c = 29.1, 28.9, 27.5, 24.7**; spherical delta_sc would give 34.8-29.8 (sheet-like collapse is later than the sphere: delta = 2.0 but e = 0.17). So the finder's physics reproduces the target design (collapse at z_c ~ 28-29 over 10-30 R_L) and gives R_p(z_end = 28) ~ 75 R_L (z_c crosses 28 between 30 and 100 R_L), the "coherent ~100 R_L" scale (actual Lagrangian region: median abs(q) = 91-95 R_L, 90 % at 135 R_L, centroid offset 47 R_L from q_c, 99 % at 150 R_L). The finder returns one spherical patch; it cannot represent the pancake (81 : 28 : 11 R_L) or the 47 R_L centroid offset, and I did not run the region predictor on P12 (needs the nested psi). Verdict: the collapse scale and redshift are predicted (given the full tide), the Lagrangian region is not.

## 4. Cost (A6000, hard allocation cap `JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB`, never exceeded)

| run | field cells | radii | wall | FFT/H2D | kernels | note |
|---|---|---|---|---|---|---|
| T4 scan | 1.34e8 | 38 | 52 s | 34 s | 8 s | includes ~25 s first-call JIT; Q = N for R < 5 cells |
| P10 scan | 1.07e9 | 43 | 72 s | 50 s | 12 s | 15 forward transforms of 1024^3; includes JIT |

i.e. **~45-70 ns of GPU wall per field cell for the whole 40-radius ladder (~1-1.5 ns per cell per radius)**, linear in volume at fixed ladder; 150k-600k candidates; catalogues (all z, all b) another 10 s on the CPU. The GPU part of the work that scales with patch volume is the FFT (forward 1024^3 ~3 s incl. upload, inverse at Q^3), the collapse kernels are ~0.3 s per 512^3 radius. `predict_infall` at 512^3 takes 100-150 s per target (3/2-rule DeepDisp solve on Path B, host-bound). StreamFFT's Path-A memory *model* estimates 28 GB for P = 1024 (conservative); the real use is below the cap (the run completed with the hard limit in force); the engine `budget` argument in the scripts (30 GiB) is only that model's parameter. Reported peak "26.6 GiB" in `scan_p10.log` is total card usage and includes another process (~8.7 GB, P13b) — not this job.
Scaling for P13b: at 1 patch of 2^30 cells per scan the search runs in ~1 min; grids of >~1300^3 do not fit Path A (device) and the window multiplier is not implemented in Path B, so larger searches must be tiled (periodic tiles with a margin >= R_max).

## 5. Deviations and caveats

* **Frozen criteria are not met by the frozen method.** The post hoc threshold scale b = 0.8 is a one-parameter calibration chosen from the T4 sensitivity table (b in {0.9, 0.84, 0.8, 0.7, 0.6, 0.5}) and then tested on P10; it is equal to sqrt(0.707) = 0.84 within the scatter (and the Sheth–Tormen value is the a priori expectation). Whether 0.8 or 0.84 should be used for the 16384 Mpc/h production search depends on the target mass range: P10 prefers 0.8 (mass ratio 0.5-0.65, MF 0.78) and T4 prefers 0.84-0.8 (0.65-0.8, 0.9-1.2). **Recommendation: b = 0.8 and treat M as accurate to a factor 1.5 (16-84 % factor ~2.5-3).**
* Sphere calibration of the table (x1.059) and the x = 0.178 freeze are conventions; with a smaller freeze fraction the calibration is smaller.
* nu uses the box variance of the field, not a theory sigma(R); for R beyond ~L/8 it is low.
* P10 FoF used the existing catalogue convention (cells with >= 6 particles prefilter; z = 30/25 re-run with the same operator).
* Mass function bins at z = 25/30 hold few halos; P10 sample 0.5-2e6 has 14 halos, below the 20 asked.
* Git: the lead's instruction names branch `zoom-lpt-outside`, but the working tree (shared with P13b) is on `blockamr-zoom-movie` (whose tip already contains the ADR P13 text, which `zoom-lpt-outside` lacks); I committed on the current branch rather than switch branches under P13b. Not pushed.
* Box size: the production universe is 16384 h^-1 Mpc (2^14), per T. Abel; the earlier 16192 in ADR-0008 P13 is a typo. Nothing here depends on it (validation uses P10/T4).

## 6. References (all checked on ADS, refereed)

* Bond J. R., Myers S. T. 1996, ApJS 103, 1 (1996ApJS..103....1B), The Peak-Patch Picture of Cosmic Catalogs. I. Algorithms.
* Monaco P., Theuns T., Taffoni G. 2002, MNRAS 331, 587 (2002MNRAS.331..587M), The pinocchio algorithm.
* Sheth R. K., Mo H. J., Tormen G. 2001, MNRAS 323, 1 (2001MNRAS.323....1S), Ellipsoidal collapse and an improved model for the number and spatial distribution of dark matter haloes.
* Sheth R. K., Tormen G. 1999, MNRAS 308, 119 (1999MNRAS.308..119S), Large-scale bias and the peak background split.
* Stein G., Alvarez M. A., Bond J. R. 2019, MNRAS 483, 2236 (2019MNRAS.483.2236S), The mass-Peak Patch algorithm.
* Coles P., Melott A. L., Shandarin S. F. 1993, MNRAS 260, 765 (1993MNRAS.260..765C), Testing approximations for non-linear gravitational clustering (truncated Zel'dovich).
* Numerical constants of the SMT barrier and the (e,p) fit are quoted from memory of those papers and were only used as cross-checks (the unit tests assert agreement of the ODE with the fit to 8 %, not the fit's absolute accuracy).
