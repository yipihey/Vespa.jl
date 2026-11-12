# P1: deep initial conditions (MUSIC2-deep, PANPHASIA to level 50, high-k WIMP transfer function)

Stage P1 of ADR-0008. Code: branch `music2-deep` in `~/Projects/music` (3 commits on top of `music2`), scripts in
`lib/ZoomLPT/scripts/deep_ics/`. Scratch data (configs, logs, HDF5, CLASS runs): `/zpool/nvme/data/tabel_scratch/deepzoom/p1/`.
Production `build/` untouched; the deep binary is `p1/build-deep/MUSIC` (`MUSIC_BUILD_DIR=... MUSIC_CLASS_SRC=... bash deps/build_music_linux.sh`).

**Verdict: MUSIC2-deep is viable.** A 41-level nested PANPHASIA zoom (levelmin 7 -> levelmax 48, PANPHASIA level 50) runs in 11 s and 280 MB
on 16 threads, and the deep level agrees with an independent small periodic sub-cube to 1 - C = 1e-7 ... 2e-4, the same range as ADR-0007 T0.
No new generator is needed. Getting there required fixing four defects, two of which are *not* about 32-bit overflow (items 3 and 4 below).

## 1. Audit: where 32 bits (or worse) break for levelmax > 30

| # | site | problem | fix |
|---|---|---|---|
| 1 | `mesh.hh` `refinement_hierarchy` ctor: `int il..kr`, `int nresmax = 1<<levelmax_`, `(int)(x0ref*nresmax)`, `unsigned nref = 1<<(...)`, `(int)((double)il/nref)*nref`, `int alx`, `int nres = 1<<ilevel` | overflow at levelmax 31 (observed: "bounding box error [-1080452603,...]"); the double route for alignment is inexact beyond 2^53 | `index_t` (ptrdiff_t) everywhere; exact integer alignment (identical to the old double expression below 2^31) |
| 2 | `mesh.hh` `get_shift_unit`, `gcd`: `int`, `1<<level_m` | overflow for large `base_unit * 2^m` | `index_t` |
| 3 | `mesh.hh` `adjust_level(int oax..)`, `GridHierarchy::offset_abs` returns `int`, `m_x/y/zoffabs` `vector<int>`, `cut_patch(unsigned xoff..)` with `unsigned dx = xoff - m_xoffabs` | absolute offsets reach 2^levelmax; `cut_patch` was also unsigned-wrap arithmetic | `ptrdiff_t` offsets, signed deltas |
| 4 | `mesh.hh` `cell_pos`, `grid_bbox`, `find_new_levelmin` (`1<<ilevel`, `unsigned n`) | UB for ilevel >= 31 | `1ull<<` |
| 5 | `main.cc` `modify_grid_for_TF` (`int x0[3]`), `print_hierarchy_stats` (`1<<levelmin`, `1<<(ilevel-levelmin)`), 9x `*grid /= 1 << f.levelmax()` (displacement/velocity scaling) | overflow / UB at levelmax >= 31 (the scaling would be wrong by 2^32) | `index_t`, `(double)(1ull<<..)` |
| 6 | `random_panphasia.cc` `ileft`, `ileft_corner`, `ileft_corner_m/p`, `ng_level`, `(1<<level)`, `coordinate_system_shift * (1<<(level-levelmin))`, `grid_p_ * ileft_corner_m / grid_m_` | all `int`. **Overflows already at level 29 for a descriptor with side 12** (EAGLE): `12*2^29 > 2^31`; observed: segfault / "iy_rel negative (1)" at levelmax 29, 30 | `long long` (the Fortran `ix_rel` is already `integer*8`) |
| 7 | `random_panphasia.cc` `parse_descriptor_` prototype: `int16 l, int32 ix,iy,iz, int16 side, int32 check` vs Fortran `integer*4 l, side; integer*8 ix,iy,iz,check` | worked only because later Fortran stores overwrite the earlier wider ones; would truncate origins >= 2^31 | prototype and struct match the Fortran |
| 8 | `panphasia_routines.f` `set_phases_and_rel_origin`: `integer ratio; ratio = 2**lextra` | int32 overflow for `lev - L_base >= 31` | `integer*8 ratio` |
| 9 | `convolution_kernel.cc`, `region_generator.cc`, `constraints.hh`, `mg_solver.hh`, `mg_operators.hh` (`N = 1<<R`), `region_ellipsoid/convex_hull.cc`, output plugins `generic, enzo, gadget2, gadget2_2comp, gamer2` | `1<<level` in double contexts | `1ull<<` |
| 10 | `random_music.cc` (MUSIC noise cubes, 32-bit `rng` indices) | not deep-capable | throws for levelmax > 30, use PANPHASIA |
| - | `region_box`: `std::remove_if(isspace)` without `erase` | **pre-existing parse bug**: `ref_dims = 96, 96, 96` is read as 96,96,**9696** (and `ref_center`/`ref_extent` with spaces are corrupted the same way). Not changed (bit-identity of existing configs); write triples without spaces | documented |

Not touched and not usable at depth: `output_enzo` (`top_grid_start` is `int`), `output_gadget_tetmesh` (20-bit coordinates), `output_gamer2`
(`int` `1<<ilevel` in the patch layout), tipsy/arepo/swift (32-bit particle counts, positions as float). The `generic` output is fine
(it stores only *relative* offsets, UInt32, and per-level arrays).

**Double precision.** Absolute coordinates in doubles have 52 bits: at level 48 one cell is 2^-48 = 3.6e-15 of the box, i.e. ~16 ulp. Everything
that matters in MUSIC is integer (`absoffsets_`); the double positions (`x0_`, `cell_pos`, region `query_point`, `ref_center`) are only used for the
refinement mask / log output. The region centre quantisation (ref_center is a double: 1/16 cell at level 48) is harmless. Any *consumer* of
the generic output must use integer true-lattice indices; ADR-0008 BlockAMR already uses UInt128 origins. Physical positions must be relative to
the patch (float or double fraction of the patch), never absolute doubles beyond level ~40.

### Two defects found by validation that are not overflow
* **PANPHASIA power-of-two sides are broken** (`largest_power_two_lte` returned b/2 for b = 2^k: `nxremap = 2 nx_m` with no remap, so a descriptor
  with `S2, S4, S16...` yields a garbled field shifted by 1 cell per origin unit instead of 2^lextra; `S1` and `S12` happen to work). Fix: `<=`.
  A power-of-two side is needed for the sub-cube descriptor of route (b). (No effect on `S1`, `S12`.)
* **DC re-addition in `convolution::perform`** (`mean = sum(noise)*fftnorm/N` added to the first nx*ny*nz entries of the in-place r2c array whose
  rows are padded to 2(nz/2+1)): wrong cells, and the constant scales as 1/sqrt(V). It is ~1e-9 for ordinary boxes and 1e5 at 0.7 pc/h.
  Result before the fix: rms(delta) 0.17 (0.17 at a 6 kpc/h box) -> 1.3 (0.4 pc/h box) -> 49 -> 3e4 (0.7 pc/h) in a *periodic unigrid box*, independent of the
  transfer function, and every nested level finer than ~22 unusable (rms 11 at level 27, 290 at 31). **MUSIC2 as shipped is not stable over 30
  nested levels for this reason**; with the fix it is. New key `[setup] dc_fix` (default yes if levelmax > 30 or boxlength < 1e-3 Mpc/h, else the historic behaviour).
  Put `dc_fix = yes` explicitly for periodic sub-kpc boxes of levelmax <= 30 only if boxlength >= 1e-3.

## 2. Patch and bit-identity

Branch `music2-deep` (3 commits): build-script overrides; DC fix; 64-bit patch plus PANPHASIA fixes. Build: ~1 min with 128 threads (`-j`).

Bit-identity test (`p1/bitid/`): `build-base` (music2 HEAD) vs `build-deep`, `OMP_NUM_THREADS=1` (with 16 threads even base-vs-base differs at 1e-6..1e-24 from
non-deterministic OpenMP reductions, and the ghost layers of `rho` are uninitialised memory, so compare the interior) , every dataset of the generic output
compared with `array_equal` after stripping the 4 ghost cells:

| case | what | datasets | differing |
|---|---|---|---|
| A | EAGLE S12 descriptor, 7->11, 2LPT, ref_extent 0.01 | 90 | 0 |
| B | align_top = yes, 7->10 | 83 | 0 |
| C | preserve_dims = yes, 1LPT, 7->9 | 86 | 0 |
| D | unigrid 7 | 62 | 0 |
| E | S1 descriptor, camb_file, 7->28 (level 28 nested) | 238 | 0 |

(Also a level-26 nested run with 8 threads: identical to 1e-5 max-relative, the OpenMP noise; with 1 thread exactly identical, 222 datasets.)

## 3. Validation beyond level 31

Script `deep_validate.jl LMAX TAG TFFILE` (reproduce: `julia --project=.. -t 8 deep_validate.jl 36 L36 tf_nocut.txt`).

**Universe (a).** L = 100 Mpc/h, descriptor `[Panph1,L2,(1,2,1),S1,CH...,DEEPZOOM_U100]` (side 1, so a periodic MUSIC grid of 2^l cells has
PANPHASIA level l+2; levelmin 7 -> maximum MUSIC level 48 = PANPHASIA 50). levelmin 7 (128^3), padding 8, finest patch `ref_dims = 96,96,96`
around `ref_center = 0.3,0.5,0.6`, zstart 100, Planck-like LCDM, `transfer = camb_file` with the unfiltered (no cutoff) table of Sec. 4 (EH-free; CLASS to 1e4 + log extension to 1e11 h/Mpc),
generic output, 1LPT. The domain shift (26,0,-12 levelmin cells) is parsed from the log; the true lattice index at level l is
`stored - shift*2^(l-7)`.

**Sub-cube (b).** A 64^3 cube inside the finest patch. PANPHASIA reproduces, in any enclosing cube, the phases of the levels *finer than the descriptor
level*; coefficients at the descriptor level and coarser are cube-specific (periodic cube). So the descriptor of (b) is placed j = 4 levels
*above* the run resolution: `[Panph1, L=2+l-4, origin = (U*2^l + start)/16, S4, CH...]`; the cube is aligned to 16 cells, with an odd origin in x
(PANPHASIA rejects descriptors that are "not at lowest level"). MUSIC (b): unigrid levelmin 6 (64^3), boxlength = 100*64/2^l Mpc/h, same cosmology and table.
(b)'s long modes (k < 4 k_f of the 64^3 box) differ by construction; the matched regime is k > 2^j k_f = 16 k_f in principle, and
empirically already k >~ 8 k_f.

**Estimator.** Hann window on both 64^3 cubes, FFT, C = |sum a b*| / sqrt(sum|a|^2 sum|b|^2) per |k| shell in units of k_f of the cube
(Nyquist 32). A second variant removes a 2nd-order polynomial before windowing (identical to 1e-7 within noise: window leakage of the
missing long modes is negligible).

Results (1 - C per k-shell, no polynomial removal; amplitude ratio b/a is 1.0000 +- 2e-3 in every shell, 1.00000 for k >= 12):

| MUSIC level (PANPHASIA lev.) | pixel (Mpc/h) | k in [4,6) | [6,8) | [8,12) | [12,16) | [16,24) | [24,32) | (a) wall / RSS | (b) wall |
|---|---|---|---|---|---|---|---|---|---|
| 20 (22) | 9.5e-5 | 4.8e-4 | 8.2e-5 | 4.3e-6 | 1.2e-6 | 8.7e-7 | 1.6e-4 | 6 s / 220 MB | 0.2 s |
| 33 (35) | 1.2e-8 | 2.9e-4 | 8.5e-5 | 4.9e-6 | 7.4e-7 | 1.5e-7 | 2.0e-4 | 8.7 s / 247 MB | 0.3 s |
| 36 (38) | 1.5e-9 | 4.1e-4 | 7.9e-5 | 7.4e-6 | 1.1e-6 | 2.3e-7 | 1.8e-4 | 9.2 s / 254 MB | 0.3 s |
| 40 (42) | 9.1e-11 | 3.2e-4 | 5.0e-5 | 2.9e-6 | 5.3e-7 | 1.1e-7 | 1.8e-4 | 10.5 s / 264 MB | 0.3 s |
| 44 (46) | 5.7e-12 | 2.9e-4 | 6.8e-5 | 5.0e-6 | 7.9e-7 | 1.7e-7 | 1.9e-4 | 11.3 s / 273 MB | 0.3 s |
| 48 (50) | 3.6e-13 | 3.8e-4 | 6.8e-5 | 4.2e-6 | 5.9e-7 | 1.2e-7 | 1.9e-4 | 11.5 s / 281 MB | 0.3 s |

(Pixel = cell size 100/2^l Mpc/h.) The shell [3,4) is 6e-4 ... 1.6e-3 and [24,32) is the usual near-Nyquist decorrelation (the 1 - C ∝ k^4 behaviour of T0 sec. 4a, set by
PANPHASIA's finite-level basis, 2e-4 at the Nyquist shell). Level 20 is the shallow control with the same estimator. **There is no degradation with depth** from level 20 to 48.
Direct correlation of the unfiltered 64^3 cubes: 0.89 ... 0.94 (long modes). rms(delta): (a) 0.25-0.30 and (b) 0.23-0.28 at z = 100 for all depths (the rms is dominated by
the log-growth spectrum, not by cell size).

**Cost per level / stability.** The finest patch is 96^3; the chain of coarser patches is 64, 48, 42 ... 34-36^3 for every level down to 8 (padding 8 -> ~34 cells + 4+4 margin = 44^3 convolutions);
per level ~10-20 ms of PANPHASIA and a 44^3 FFT convolution (the last three levels with 96^3: 0.04-0.13 s). Total for 41 nested levels: 11.5 s and 281 MB on 16 threads
(peak = the 128^3 base level + Poisson), vs 6 s / 220 MB for 13 levels: cost is linear in the number of levels, memory essentially flat. With the shipped `perform()`
the same run is *unstable* beyond level ~22 (DC step, see Sec. 1). With the fix the multi-scale convolution and the hybrid/multigrid Poisson step are stable to level 48 (1LPT).
Not tested: 2LPT at depth (FD source on 34^3 patches), baryons, `levelmin_TF`.

## 4. High-k transfer function (Task 3)

### CLASS feasibility (fork `ohahn/class_public monofonic_v1`, as bundled; standalone `class` binary, 8 OpenMP threads, z = 100 and 1000, `k_per_decade_for_pk = 20`, `output = mTk,vTk`)

| P_k_max (h/Mpc) | wall | max RSS |
|---|---|---|
| 1e3 | 8.8 s | 19 MB |
| 1e4 | 40 s | 20 MB |
| 1e5 | 311 s | 20 MB |
| 1e6 | not finished after 34 min (4.3 CPU-h) at 8 threads; killed (projected 40-60 min) | |
| 1e7 | extrapolated 8x/decade: ~5-8 h (not run) | |

Wall time grows ~8x per decade (the number of modes times the number of oscillation steps). **CLASS to 1e7 h/Mpc is feasible only as a multi-hour job**; it is also a regime where the
equations (no kinetic-decoupling physics for WIMPs, tight-coupling approximation settings, fluid-approximation for the CDM species) are not designed to be right, since the WIMP cutoff must be added anyway. Note also that MUSIC's own CLASS plugin
asks CLASS for `P_k_max = max(2, kmax of the grid)`, which is hopeless for a deep zoom: use `transfer = camb_file`.

### Route taken
T(k) = [CLASS(z_start) up to k_J = 1e5 h/Mpc] extended with the Meszaros logarithmic growth, times the analytic WIMP damping:

* extension: sub-horizon CDM modes that entered during radiation domination have T k^2 = a + A ln k (T ~ ln k / k^2); a, A are fitted over [k_J/2, k_J] and
  continuity at k_J is imposed (`extend_log`). Check against CLASS: match at 1e3, compare at 1e4 / 1e5: -2.7 % / -5.9 %;
  match at 1e4, compare at 1e5: -0.2 % (so use k_J = largest CLASS k; the error is < 0.3 % per decade beyond k_J).
  Fallback without CLASS: Eisenstein & Hu (1999) no-wiggle, which has the same ln/k^2 tail: its shape (normalised at 1e-3) is within 4.5 % of CLASS(z=100) for k = 0.1 ... 1e5 h/Mpc (the CLASS z = 100 CDM spectrum is ~10 % below the EH z = 0 shape at k ~ 1, the baryon-velocity growth suppression; use the CLASS shape).
* damping (Green, Hofmann & Schwarz 2005, eqs. 29, 30, 43, 46, 47): `D(k) = [1 - (2/3)(k/k_fs)^2] exp[-(k/k_fs)^2 - (k/k_d)^2]`,
  `k_d = 3.76e7 Mpc^-1 (m/100 GeV)^1/2 (T_kd/30 MeV)^1/2`, `k_fs = 1.70e6 Mpc^-1 (m/100 GeV)^1/2 (T_kd/30 MeV)^1/2 / (1 + ln(T_kd/30 MeV)/19.2)`
  (the fits fix omega_m = 0.14). The polynomial changes sign at k = sqrt(3/2) k_fs and is valid for k < k_fs (paper); `|D|` is tabulated (T must be > 0 for MUSIC's log10), so P = T^2 is exactly the paper's and the (e^-1.5-suppressed) phase flip of the modes beyond is lost.
* default 100 GeV, T_kd = 30 MeV: **k_fs = 1.70e6 /Mpc = 2.51e6 h/Mpc (h = 0.677), k_d = 5.55e7 h/Mpc, M_cut = (4 pi/3)(pi/k_fs)^3 rho_m = 1.0e-6 Msun**
  (rho_m = 2.775e11 h^2 Omega_m = 3.94e10 Msun/Mpc^3); comoving radius pi/k_fs = 1.85e-6 Mpc = 1.25 pc/h, matching the P0 estimate (R_L ~ 1.2 pc/h).
  A level-37 cell of the 100 Mpc/h universe is 7.3e-10 Mpc/h = 0.73 pc/h, so ~2 cells per k_fs wavelength; ~50-100 cells across R_L needs level ~41-43 (still < 48).

Julia: `deep_tf.jl` (`build_wimp_transfer(class_tk; kJ, m_GeV, Tkd_MeV, kmin, kmax, nperdec, cutoff)`, `wimp_scales`, `wimp_Mcut`, `eh_nowiggle`, `write_camb_file`);
CLI `make_tf.jl CLASS_tk.dat kJ out.txt [cutoff=1] [m_GeV] [Tkd_MeV] [kmax=1e11]` (`EH` instead of the CLASS file = fallback).
`camb_file` layout (T0): 13 columns, 1 k [h/Mpc], T in columns 2, 3, 7, 11, 12 (cdm, b, tot, v_cdm, v_b), fillers 1.0 elsewhere, all entries > 0 (floor 1e-30 T_max),
no `#` inside data lines; MUSIC re-normalises to sigma_8 (the cutoff changes the normalisation by < 1e-10 since k_fs >> 1/R_8).
Tables: `p1/tf/tf_wimp_cut.txt`, `tf_wimp_nocut.txt`, `tf_eh_cut.txt` (601 rows, 1e-4 ... 1e11 h/Mpc, 40/decade).

### Validation in MUSIC2 (`validate_cutoff.jl`)
Unigrid periodic box 1e-4 Mpc/h (k_f = 6.3e4, Nyquist 8.0e6 h/Mpc, i.e. up to 3.2 k_fs), 256^3, same PANPHASIA phases with the cut and the no-cut table, 13 s / 1.1 GB each.
Mode-by-mode |delta_cut / delta_nocut| (shell medians) against |D(k)| (the constant = sigma_8 renormalisation, 1.0000 at the lowest shell):

| k / k_fs | 0.07 | 0.16 | 0.32 | 0.51 | 0.71 | 1.03 | 1.42 | 1.82 | 2.21 | 2.61 | 3.01 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| measured / D | 1.0000 | 0.9999 | 0.9923 | 0.9906 | 0.9893 | 0.9134 | 1.0142 | 0.9899 | 0.9832 | 0.9791 | 0.9790 |

The 1 - 2 % at high k is MUSIC's cell/PANPHASIA window near Nyquist (the same factor applies to the no-cut field); the 9 % at k = k_fs is the shell straddling the zero of the polynomial
(median of a distribution that spans the sign change). Shell P(k) of the no-cut run over MUSIC's `input_powerspec.txt` is constant to 20 % scatter (4-5e21 in MUSIC's units) over k/k_fs = 0.07-3.
(The shell P of the cut run over the input is distorted wherever P falls by factors of 10 inside a shell: use the mode-by-mode test.)

## 5. ADS-verified citations (all `REFEREED` in NASA ADS, queried via api.adsabs.harvard.edu)

| bibcode | reference | used for |
|---|---|---|
| 2005JCAP...08..003G | Green, Hofmann & Schwarz, J. Cosmol. Astropart. Phys. 2005, 003, "The first WIMPy halos" | **damping form, k_d, k_fs, M_cut (eqs. 29-47 above)** |
| 2004MNRAS.353L..23G | Green, Hofmann & Schwarz, MNRAS 353, L23, "The power spectrum of SUSY-CDM on sub-galactic scales" | first use of the cutoff |
| 2001PhRvD..64h3507H | Hofmann, Schwarz & Stoecker, PRD 64, 083507, "Damping scales of neutralino cold dark matter" | k_d, k_fs |
| 2006PhRvD..74f3509B | Bertschinger, PRD 74, 063509, "The effects of cold dark matter decoupling and pair annihilation on cosmological perturbations" | cross-check of the physics |
| 2005PhRvD..71j3520L | Loeb & Zaldarriaga, PRD 71, 103520, "The small-scale power spectrum of cold dark matter" | cross-check |
| 1999ApJ...511....5E | Eisenstein & Hu, ApJ 511, 5, "Power spectra for cold dark matter and its variants" | no-wiggle fallback |
| 1998ApJ...496..605E | Eisenstein & Hu, ApJ 496, 605 | background |
| 1974A&A....37..225M | Meszaros, A&A 37, 225, "The behaviour of point masses in an expanding cosmological substratum" | log growth in radiation domination |
| 2005Natur.433..389D | Diemand, Moore & Stadel, Nature 433, 389 | Earth-mass halos |
| 2017MNRAS.471.4687A | Angulo, Hahn, Ludlow & Bonoli, MNRAS 471, 4687 | Earth-mass halos with MUSIC-type zooms |
| 2011MNRAS.415.2101H | Hahn & Abel, MNRAS 415, 2101 | MUSIC multi-scale convolution |
| 2021MNRAS.500..663M | Michaux, Hahn, Rampf & Angulo, MNRAS 500, 663 | MUSIC2 / 2LPT |
| 2013MNRAS.434.2094J | Jenkins, MNRAS 434, 2094, "A new way of setting the phases for cosmological multiscale Gaussian initial conditions" | PANPHASIA |

(The formulas were read from the arXiv text of GHS05, astro-ph/0503387, not from memory; the ADS check covers existence and refereed status of the bibcodes.)

## 6. Open problems
1. **2LPT and baryons at depth** are not tested (the FD 2LPT source on 34^3 patches, `levelmin_TF`, gas); only 1LPT + generic output was exercised. Needed for P3 hybrid ICs.
2. The sub-cube comparison probes PANPHASIA + the multi-scale convolution at the *finest* level; the displacement (Poisson/FD) at depth is not checked against an independent solution (T0 4c: FD vs FFT ~0.5 % filtered; at depth the patch has only 34^3 cells).
3. `ref_dims`/`ref_center` triples with spaces are mis-parsed (pre-existing); the `generic` format stores no box length / D / shift (T0), so the sidecar log is mandatory.
4. Table caveat: the CLASS shape is the z = 100 CDM spectrum. For z_start = 1000 rebuild from the z2 file (differs by baryon-velocity effects at k > 1). The WIMP damping is the GHS05 *fit* (accurate to ~10 % in the cutoff region per the paper; the exact result needs a Boltzmann treatment with kinetic decoupling, e.g. Bertschinger 2006).
5. The 1e6 CLASS point (validation of the extension over a second decade) was not completed; the extension is validated over one decade (k_J = 1e4 -> 1e5, -0.2 %).
6. Output beyond the generic format (Enzo / Gadget / Arepo) cannot represent these levels. BlockAMR should read the generic HDF5 plus the log (shift) and use integer lattice origins (UInt128) as in ADR-0008.

---

# P1b: 2LPT and displacements at depth, and the microhalo IC dress rehearsal

Scripts: `deep_p1b.jl` (2LPT, runs 1LPT+2LPT of (a) and (b)), `p1b_disp.jl` (FD vs spectral), `p1b_spec_vs_b.jl`, `p1b_wimp.jl` (WIMP rehearsal);
`detrend` in `deep_validate.jl` is now a tensor-Legendre fit (stable to degree ~12). Data: `p1/p1b/`. All runs one MUSIC at a time, 16 threads.

## Headline
**delta is exact to level 48; MUSIC2's displacement field (psi1, psi2, and therefore velocities) is NOT usable beyond level ~27-30.** The nested multigrid/FFT Poisson step
differentiates the *absolute* potential in double precision: the roundoff in the gradient is eps*|phi|/h, which grows as 2^level, while the physical short-mode displacement
shrinks as 2^-level. Fix: compute psi1 (and psi2) per level *spectrally from the level's own delta* after removing a low-order polynomial (the long-mode/bulk part comes from the coarse levels or the LPT table).
That recipe reproduces the sub-cube result as well as delta does (below).

## 1. 2LPT at depth (levelmin 7 -> 33, 40, 48; `use_2LPT = yes`, WIMP-free table, generic output)

(a) stability, rms of MUSIC's dx (box units) over each level patch of the 2LPT run, every 4th level:

| lmax | levels 7 / 11 / 15 / 19 / 23 / 27 | 31 | 35 | 39 | 43 | 47 | wall / RSS (2LPT) | 1LPT wall / RSS |
|---|---|---|---|---|---|---|---|---|
| 33 | 4.8e-4 / 8.7e-5 / 8.8e-6 / 9.1e-7 / 8.4e-8 / 7.5e-9 | 1.8e-9 | | | | | 6.2 s / 356 MB | 8.4 s / 248 MB |
| 40 | same | 2.6e-9 | 3.9e-8 | 4.8e-7 | | | 6.8 s / 380 MB | 9.4 s / 265 MB |
| 48 | same | 6.5e-9 | 1.8e-6 | 4.4e-4 | 6.9e-2 | **3.2** (> box!) | 8.3 s / 409 MB | 11 s / 282 MB |

Everything stays finite (no NaN/overflow), delta is unaffected, but the displacement rms must fall as ~2^-level (gradient across the patch); it turns around at level ~30 and then grows as 2^level:
that is the roundoff floor, not physics. The same happens in the 1LPT runs. The ratio rms(d2-d1)/rms(d1) per level is 7.04e-3 (= 0.56 D at D = 0.0126) for all levels <= 32 and meaningless after:
it is set by the base-level bulk flow and cannot be used as a short-mode check (the per-level rms of delta is 0.056 (L8) ... 0.28 (L32); (3/7) x sigma_delta,eff(L7 = 0.045) x O(1) = 0.019 x 0.36, consistent in order of magnitude).

(b) sub-cube comparison of psi1 and psi2 = (2LPT - 1LPT) (physical units, Legendre degree 6/10 removed, Hann): 1 - C = 0.3 ... 1.0 and amplitude ratio 0.0-0.6 in every shell at L33, 40, 48
(e.g. L33 psi1 k=[8,12): 1-C = 0.88, amp 0.027). The *comparison itself is not the limit* - see Sec. 2 - MUSIC's deep displacement is noise. For psi2 the expected difference between (a) and the periodic cube is
real: the 2LPT source phi_,ii phi_,jj - phi_,ij^2 couples the short modes to the missing long modes (a long-mode tidal tensor T_ij times a short mode gives a short-mode psi2 piece of relative size ~ T/ (1) ~ sigma_long ~ 0.05-0.1 at z = 100,
plus the 3/7-weighted mode-coupling of the short modes among themselves, which the sub-cube *does* contain); so even with correct numerics only the short-short part should agree, to ~ (3/7)*sigma_long ~ few %. I did not
implement a spectral psi2 (DiscoDJNative `compute_core` on the patch delta is the existing tool, T0 Sec. 2), so **psi2 at depth is unvalidated and MUSIC's own psi2 is unusable beyond level ~28.**

## 2. Independent displacement check (finest patch, 1LPT, FD order 6 as in the config)

psi1 spectral = i k delta_k / k^2 from MUSIC's delta on the finest patch (degree-3 polynomial removed, periodic FFT on the whole 96^3), compared on the central 64^3 with MUSIC's `DM_dx`, both with a degree-10 polynomial removed and Hann-windowed.
amp = spectral / MUSIC; 1 - C per shell:

| level | default accuracy | k=[4,6) | [8,12) | [16,24) | [24,32) (Nyquist) |
|---|---|---|---|---|---|
| 20 | 1e-5 | 8e-8, amp 1.0000 | 2e-9..3e-6, 1.0000 | 1e-9..1e-6, 1.0000 | 5e-5, 1.0001 |
| 24 | 1e-5 | 1.2e-5, 0.9986 | 1.1e-3, 1.0018 | 4.5e-4, 1.0000 | 1.6e-4, 0.9999 |
| 27 | 1e-5 | 4.4e-4, 0.995 | 0.12, 0.91 | 0.044, 0.96 | 1.0e-3, 0.998 |
| 30 | 1e-5 | 4.4e-4, 0.985 | 0.74, 0.22 | 0.66, 0.35 | 0.045, 1.01 |
| 33 | 1e-5 | 0.39, 0.65 | 0.84, 0.024 | 0.96, 0.042 | 0.61, 0.40 |
| 33 | 1e-12 | 0.019, 0.95 | 0.079, 0.91 | 0.38, 0.62 | 0.59, 0.42 |

So **FD order 6 is perfectly adequate in itself** (agreement 1e-9...1e-6 at level 20, Nyquist shell 5e-5 as expected for the FD transfer), and the failure at depth is arithmetic: the
roundoff estimate eps*phi/h = 1e-16 x 1e-4 / 1.2e-10 ~ 1e-10 box units at level 33 equals the physical short-mode displacement (6e-11); it grows 2^15-fold by level 48 (rms noise 3.6e-5 Mpc/h vs 2.7e-13 expected). The MG `accuracy` is a secondary
effect (tightening to 1e-12 at L33 improves 1-C by 20x but does not fix it).

**Recipe that works:** psi1 from the spectral solution on the level's own delta. Spectral(delta_a at the finest patch) vs the independent unigrid MUSIC displacement of the sub-cube (b), x component, Legendre-10 removed:

| level | k=[3,4) | [4,6) | [6,8) | [8,12) | [12,16) | [16,24) | [24,32) | amp(b/x) |
|---|---|---|---|---|---|---|---|---|
| 33 | 7.6e-3 | 1.1e-3 | 1.7e-4 | 2.3e-5 | 5.7e-6 | 1.7e-6 | 2.3e-4 | 0.98-1.001 |
| 48 | 4.6e-3 | 1.6e-3 | 1.8e-4 | 3.5e-5 | 6.5e-6 | 2.0e-6 | 2.4e-4 | 0.987-1.0004 |

(MUSIC's own `DM_dx` on the same patch vs (b): 1 - C = 0.3-0.99.) i.e. spectral psi1 agrees with the sub-cube to the same level as delta, to level 48.

Consequences for ADR-0008: P2/P3 must not take displacements or velocities from MUSIC levels > ~27. Use delta from MUSIC (exact) and form psi_k = i k delta_k/k^2 (and psi2 spectrally) per level on the CPU/GPU, with the bulk displacement supplied by the coarse levels / LPT table;
or patch MUSIC to difference a *relative* potential (subtract a per-patch quadratic fit before the FD gradient) - not done.

## 3. Microhalo IC dress rehearsal (WIMP 100 GeV, T_kd = 30 MeV table `tf_wimp_cut.txt`, 100 Mpc/h universe)

levelmin 7 -> levelmax 31 (finest cell 4.66e-8 Mpc/h = **0.0466 pc/h**), finest patch 128^3 (5.96e-6 Mpc/h across), padding 8, zstart = 100, 1LPT, generic output.
**Wall 10.2 s, max RSS 344 MB** (16 threads; same for the no-cut table). Coarser patches 34-36^3 (levels 8-26), 40, 46, 58, 82, 128 for levels 27-31 (cutoff-sized: the chain widens only where the cutoff removes small scales).

sigma(delta) at z = 100 per level (rms about the patch mean = all modes the patch resolves, and "octave" = sqrt(var - var(2^3 block mean)), the variance contributed by the last factor-2 in scale):

| level | cell (pc/h) | rms(delta) | octave |
|---|---|---|---|
| 10 | 9.8e4 | 0.079 | 0.048 |
| 16 | 1.5e3 | 0.140 | 0.076 |
| 22 | 24 | 0.182 | 0.100 |
| 25 | 3.0 | 0.197 | 0.094 |
| 27 | 0.75 | 0.170 | 0.038 |
| 28 | 0.37 | 0.147 | 0.021 |
| 29 | 0.19 | 0.125 | 0.011 |
| 30 | 0.093 | 0.133 | 0.0062 |
| 31 | 0.047 | 0.127 | 0.0031 |

The octave variance is ~0.05-0.10 per factor 2 in scale down to level 25 (log-growth CDM) and then falls by 30x between level 25 and 31: the cutoff (k_fs = 2.5e6 h/Mpc, wavelength 2.5 pc/h = level 25.5) is resolved and the finest levels are essentially smooth,
as required for ~50 cells across R_L. (The rms about the patch mean falls with the patch size; it does not include the box's long modes.)

P(k) on the finest level (central 64^3 cut from the 128^3 patch, Legendre-10 removed, Hann; cut vs no-cut on identical phases; power ratio per shell, k_f = 2.1e6 h/Mpc):
P_cut/P_nocut = 1.9e-4 at k/k_fs = 2.1 (|D|^2 = 6.4e-4), 7.5e-5 at 2.9, 4.1e-5 at 4.1, 2.4e-5 at 5.8, 2.8e-8 at 8.3, 4.6e-10 at 11.6, 1.6e-11 at 16.6, 5.7e-13 at 23.3.
The cutoff is clearly present (the full-patch windowed power above k_fs is 3.4 % for the cut table vs 79 % for the no-cut one), and the ratio tracks |D|^2 within a factor 3 at k = 2 k_fs; beyond k ~ 3 k_fs the measured
ratio sits at a numerical floor (1e-5 ... 1e-13, falling slowly) far above the Gaussian |D|^2 (<1e-6): window/polynomial-removal leakage and the 1e-8 relative accuracy of the nested construction; that floor is
negligible for the physics (power above 3 k_fs is < 1e-4 of the nocut value) but means the exponential tail is not tested beyond ~1e-6 on a nested patch. The exponential tail was verified mode-by-mode in the periodic box (Sec. 4 of P1: 1-2 %, down to 5.6e-4 in amplitude).

## 4. Updated open problems
1. Displacements/velocities from MUSIC at depth (> level ~27) are roundoff; spectral per-level psi1 is validated (to 48), spectral psi2 is **not** done.
2. The 2LPT sub-cube comparison of psi2 short modes remains to be done with a spectral psi2 (expected mismatch: long-mode tides, ~few %).
3. Rehearsal used 1LPT, no baryons; a 64^3-patch variant and a z = 1000 table are straightforward.

---

# P1c: nested displacement solver (`scripts/deep_ics/deepdisp.jl`) - delta from MUSIC, psi1/psi2/T from a nested spectral solver

Module `DeepDisp` (script module, not yet in `ZoomLPT.jl`: P2/P5 have modified `musicfields.jl`/`generator.jl`, so I kept the include out; it needs only `HDF5, FFTW, LinearAlgebra`).
Files: `deepdisp.jl` (solver + `deepdisp_provider`), `deepdisp_tests.jl` (unit tests), `deepdisp_validate.jl` (modes `music`, `cube`, `scale`), `p1c_wimp.jl`, `p1c_sweep.jl`,
`test_deepdisp_provider.jl`. Data and logs: `p1/p1c_*.txt`. Julia: one process `-t 8`; **FFTW must run with `FFTW.set_num_threads(1)`** (threaded plans segfault in `spawn_apply`, one crash seen).

## P1c.1 What it computes
Units: Mpc/h; delta = MUSIC `rho` at z_start (or `rho/D` = D=1; the solver is linear/quadratic so both work); psi_k = i k delta_k/k^2 (div psi1 = -delta), T_ij = k_i k_j delta_k/k^2 (= d_i d_j phi, tr T = delta),
2LPT in the DiscoDJ/T0 convention div psi2 = -(3/14) S, S = (tr T)^2 - tr T^2 (psi2 carries the -3/7 weight; = MUSIC (2LPT - 1LPT) up to the FD source error).
* Root (periodic, 128^3): FFT; S with the 3/2 rule. **Check against DiscoDJNative `compute_core` on a band-limited 64^3 field: psi1 4e-16, psi2 6e-16 (max relative error) - criterion 1e-9.**
* Level l > lmin, domain-decomposition form with a smooth outside field (`deep_step`):
  `psi_l = iso_l(delta_l) + Poly[ psi_{l-1} - iso_{l-1}(delta_{l-1} 1_fp) ]`, same for T, and for psi2 with the source `S_l` (from the FULL `T_l`) tapered at the patch edge.
  `iso` = zero-padded spectral solve (pad = n/2); the coarse `iso` runs on a padded domain *physically identical* to the fine one (footprint +- pad), so the neutralising k=0 background and the periodic images cancel;
  `Poly` = degree-10 tensor-Legendre fit on the whole footprint (the outside-source field is harmonic: smooth) evaluated at the fine cell centres.
* Frame-relative storage: `psi'_l = psi_l - V_l`, `V_l` = psi_l at the cell containing the target, accumulated in Float64 (`V_l = V_{l-1} + increment`; converges to a constant: 5.716e-2 Mpc/h from level 22 on).

### Why not the literal correction form (measured, level-20 finest patch vs MUSIC dx, 1 - C per shell k = 3 ... 24)
| form | 1 - C |
|---|---|
| `psi_l = I[psi_{l-1}] + iso(delta_l - I[delta_{l-1}])`, I = Lagrange order 16 | 1e-2 ... 5e-2 (worst in the shells at 0.5-0.75 of the coarse Nyquist) |
| `iso_l(delta_l) + I[psi_{l-1} - iso_{l-1}(delta_{l-1} 1_fp)]`, order 16 / order 4 | 2e-4 ... 4e-3 / 1e-4 ... 2e-3 |
| same with the degree-10 polynomial instead of I (**final**) | 4e-8 ... 2e-6 (Nyquist shell 1.3e-4) |
The interpolation operator I leaves images above the coarse Nyquist (Lagrange order 16: error 3e-8 / 7e-4 / 8e-2 at k = 0.25 / 0.5 / 0.75 of the coarse Nyquist) which cancel between `I[psi]` and `I[delta]` only for a perfectly band-limited I.
Delta-leakage: with MUSIC's footprint restriction the coarse `delta` in the footprint is the block mean of the fine one; the low-k leakage of `delta - I[delta_c]` is (k h)^2/6 relative (1.6e-3 at 64 cells), harmless, but the image problem above is not. The padded edge error for a compact test source
(`deepdisp_tests.jl`): central-half relative error vs pad = 2n: 3.8e-2 (pad 0), 1.8e-2 (n/6), 9e-3 (n/2), 4e-3 (n) - this is the single-solve edge error; in the decomposition form it cancels (below).
Two pitfalls found on the way (both fixed in the code): (i) differing pad geometry of the two `iso` solves gives an isotropic tide error (the uniform neutralising background; gradient trace off by 0.028 against delta = -0.037);
(ii) any extrapolation ring in the polynomial fit blows up at the patch edge (rms 7x MUSIC at the outer 4 cells): fit over the whole footprint (`bring = 0`). For psi2 the footprint integral of S is a boundary term, and `T_f` is unreliable in the edge cells:
the source is tapered over `min(n/8, 12)` cells and the coarse source is subtracted with the block-averaged window.

## P1c.2 Validation (criteria stated before the final runs)
1. **Where MUSIC is reliable (level 20, 96^3 finest patch, vs MUSIC `dx`)**: short modes (shells k = 3 ... 24 of the central 64^3, degree-10 polynomial removed) 1 - C <= 1e-4, amplitude 1 +- 1e-3. Result: dx 4.8e-7, 7.9e-8, 1.5e-7, 2.1e-6, 2.2e-7, 1.1e-6 (Nyquist shell 1.3e-4); dz 4e-7 ... 5.7e-9 ... 1.2e-6; amp 1.0000 +- 2e-4. PASS.
   Full field (smooth part included): rms difference 3.2 % (x), 4.9 % (z) of the rms; linear-gradient diagonal within 2-8 % (the smooth part carries the polynomial-fit uncertainty, see sweep).
   psi2 vs MUSIC (2LPT-1LPT) on this *unfiltered* spectrum: 1 - C = 5e-4, 3e-4, 4e-4, 7e-4 (k <= 12), 3e-3 (12-16), 2e-2, 1.2e-1 (Nyquist); amplitude ratio 0.994 ... 1.02 for k <= 12 and then 1.09 ... 2.04: MUSIC's finite-difference 2LPT source droops at high k (T0 sec. 2b), the spectral one does not; window gradient of psi2 agrees (0.0022 vs 0.0022).
   Root solve vs DiscoDJNative: 6e-16 (above).
2. **At depth against the independent periodic sub-cube (b)** (cube 64^3 inside the 96^3 finest patch; spectral/MUSIC-unigrid psi1 of the sub-cube): same estimator and levels as P1b; criterion: as good as delta (1 - C of the delta comparison 1e-4 ... 1e-6 for k >= 6).
   psi1 x, 1 - C for k = [3,4) [4,6) [6,8) [8,12) [12,16) [16,24) [24,32):
   * L33: 7.7e-3, 1.1e-3, 1.7e-4, 2.3e-5, 5.7e-6, 1.7e-6, 4.2e-4 (amp 0.980 ... 1.001)
   * L48: 4.6e-3, 1.5e-3, 1.8e-4, 3.5e-5, 6.5e-6, 2.0e-6, 7.0e-4 (amp 0.988 ... 1.000)
   identical to the spectral-from-delta numbers of P1b (the lowest shells are the long-mode difference of (b)). T11: L33 9.5e-3, 6.7e-4, 1.1e-4, 9.2e-6, 1.5e-6, 3.1e-7, 3.3e-4. PASS (MUSIC's own displacement on the same patch: 1 - C = 0.3-0.99).
   **psi2 short-short part**: against the bare sub-cube psi2 (spectral psi2 of delta_b) 1 - C = 0.2-0.43 and amplitude 0.52-0.78 (L33) - expected: the 2LPT source has the cross term 2 (dbar delta_b - Tbar_ij T_b,ij) between the cube-mean tide (L33: T = (0.043, -0.194, 0.046, 0.158, -0.029, 0.091); L48: (-0.215, -0.493, 0.014, 0.293, 0.013, 0.076)) and the short modes, comparable to the short-short term at z_start.
   Adding this linear tidal coupling to the sub-cube result (`psi2_pred = psi2_b + (3/14) iso^-1 [2 (dbar delta_b - Tbar T_b)]`): 1 - C = 7.5e-2, 5.8e-2, 3.6e-2, 3.4e-2, 3.0e-2, 3.8e-2, 5.7e-2 (L33), 1.1e-2, 4.0e-3, 2.2e-3, 2.2e-3, 2.0e-3, 2.8e-3, 8.9e-3 (L48), amplitude 1.00 +- 0.05 (L33), 1.03-1.07 (L48). The remainder is the variation of the tide across the cube (L33's cube sits at a stronger tidal gradient). Criterion (short-short + linear tide to 10 %) PASS.
3. **No roundoff turn-around** (L48, 42 levels, 45 s, 1 FFT thread): rms(psi') over each level patch [Mpc/h]: 6.5e-2 (L7), 7.2e-3 (L12), 5.2e-4 (L17), 3.1e-5 (L22), 1.2e-6 (L27), 4.8e-8 (L32), 2.1e-9 (L37), 1.0e-10 (L42), 5.2e-12 (L47), 3.9e-12 (L48); in cells: 0.08, 0.30, 0.68, 1.3, 1.6, 2.0, 2.9, 4.4, 7.4, 11 - i.e. `~ |T| x patch size` (|T| ~ 0.2-0.5 at the cube) and monotone, vs P1b where MUSIC's rms grew to 3.2 box units at level 47. rms(psi2')/cell: 3.5e-4 ... 0.66 (monotone). `|V|` constant to 12 digits below level 22 (Float64 chain exact).
4. **WIMP microhalo rehearsal (levelmax 31, cell 0.0466 pc/h, 128^3 finest patch, cutoff table)**: solve 49 s for 25 levels; frame-relative rms(psi')/cell: 0.30 (L12), 0.68 (L17), 1.07 (L20), 1.49 (L23), 1.58 (L26), 2.6 (L29), 3.9 (L30), 6.4 (L31); rms(psi2')/cell 0.003 ... 0.22 (smooth, no spikes);
   finest max |psi'| = 1.22e-6 Mpc/h = 26 cells over the 128-cell patch (tidal gradient x size), bulk V = (-0.0435, 0.0338, 0.0153) Mpc/h = 1.2e6 cells (the frame). T trace equals delta exactly; trace of the linear gradient of psi' (central half) 0.297 vs -mean(delta) 0.322 (8 %: the polynomial-fit uncertainty of the smooth part).

## P1c.3 Sensitivity (level 20, finest patch; relative rms difference to the baseline pad = n/2, degree 10; psi1_x / psi2_x, raw | short part after deg-10 polynomial removal)
pad n/4: 6.6e-4 | 2.2e-3, 9.6e-4 | 3.0e-3; pad n: 1.5e-3 | 2.0e-3, 1.8e-3 | 2.9e-3; degree 6: 7.0e-2 | 1e-14, 0.25 | 4.5e-2; degree 8: 7.6e-2 | 1e-14, 0.11 | 3.2e-2; degree 12: 5.4e-2 | 1.7e-3, 0.18 | 3.5e-2;
taper 6: 0 | 0 for psi1, 2.3e-2 | 9.3e-3 for psi2. (Degree 14 on the small footprints is unstable - Runge: the degree is capped by the number of fit points and should stay <= 12.)
Short modes: insensitive (2e-3 amplitude = 2e-6 in 1 - C). **The smooth part (the tide-gradient across the finest patch, which dominates the raw rms) is uncertain at 3-8 % for psi1 and 10-25 % for psi2** (the psi2 smooth part is itself ~1 % of psi1).

## P1c.4 Provider interface and the shallow cross-check with `:music`
`deepdisp_provider(; order=2, pad, bdeg, bring, sring_max, taper) -> f` implements the P5 interface `f(ld) -> (psi1, psi2, V1, V2)` (stateful; consumes `ld.delta`, `ld.start`, `ld.q_ref`, `ld.boxlength`;
the root array is rolled to the true frame internally and rolled back; the reference cell is the one containing `ld.q_ref`). Use: `ZoomLPT.nested_sources(m1, m2; q_ref, D, provider = DeepDisp.deepdisp_provider())`.
`test_deepdisp_provider.jl` (L20 hierarchy, 14 levels, 1LPT + 2LPT runs of the unfiltered table; provider 59 s): identical element tiling; the frame-relative psi1 of all 4.1M elements agrees with the `:music` provider to **2.6 %** rms (per level's own cells: 2.6 %, 4.4 %, 4.5 %, 3.4 %, 3.5 % for L7, 10, 14, 17, 20), the bulk psi1 at the target to **1.1 %** (-3.447, 2.679, 1.211 vs -3.499, 2.682, 1.202 Mpc/h);
psi2 frame-relative 13 % rms (9-21 % per level) and bulk 4.5 % - limited by MUSIC's FD 2LPT source for an unfiltered spectrum (the reference); thresholds in the test: psi1 5 %, psi2 25 %: 5/5 pass. The full table (`generate_table_nested`, GPU) comparison was not run here.

## P1c.5 Open items
1. The smooth part (tide gradient) is the weak spot: 3-8 % (psi1), 10-25 % (psi2). Fix: fit a *harmonic* generating polynomial chi (psi = grad chi, T = grad grad chi) jointly to the outside-field psi and T data (solid harmonics, (N+2)^2 unknowns instead of 286 independent coefficients: consistent curl/div-free, stable to higher degree, extrapolates to the edge cells).
2. Cells within ~4 fine cells of a patch edge are unreliable (8 % at the outer 2 cells at levels 10-14, MUSIC-comparison); they belong to the sources far from the target; the P2 table uses them with their volume weights.
3. MUSIC `:music` psi2 comparison is limited by MUSIC's own FD source error on unfiltered spectra; with filtered tables (P2/P5) 3 % is expected.
4. Cost: 1 s/level (1 FFT thread, 96-128^3 patches); the polynomial fit dominates (QR of 40^3 x 286); can be moved to a GPU or reduced by fitting on a 24^3 subsample.
5. Integration: `deepdisp.jl` can be moved to `src/` and included after `musicfields.jl` once the P2/P5 edits are committed (adds `FFTW` as a dependency); nothing in ZoomLPT was changed.

---

# P1d: harmonic representation of the outside-source field (the smooth tidal part)

`DeepDisp` now lives in `lib/ZoomLPT/src/deepdisp.jl` (`ZoomLPT.DeepDisp`, included in `ZoomLPT.jl` after `generator.jl`; the other uncommitted edits in `musicfields.jl`/`generator.jl`/`deepzoom.jl`
in the working tree are not mine and were not touched); the provider API is unchanged: `ZoomLPT.nested_sources(m1, m2; q_ref, D, provider = ZoomLPT.DeepDisp.deepdisp_provider())`.
Unit tests: `lib/ZoomLPT/test/test_deepdisp.jl` (4 pass, 20 s, in `runtests.jl`). Scripts: `harm_tests.jl`, `p1d_smooth.jl`, `p1d_unigrid.jl` (+ the P1c ones, now including `src/deepdisp.jl`; `p1c_sweep.jl` removed, superseded).

## P1d.1 What changed
1. **Harmonic fit instead of the Legendre polynomial (option (a)).** The outside-source field is harmonic inside the footprint; `ψ = ∇Φ`, `T = −∇∇Φ` with ONE harmonic polynomial Φ of total degree D+1, represented in the orthonormal-Legendre tensor basis restricted to the exact nullspace of the Laplacian ((D+2)² functions, computed once per D),
   fitted jointly to the ψ and T data of the coarse level on the ball |u| < 0.9 of the inscribed sphere, evaluated on the fine cell centres; beyond |u| = 0.7..0.9 blended into the order-4 interpolation of the data themselves (patch-edge cells). Option (b) (exact multipole sums of the previous level's ring) was NOT implemented: the root is periodic (it would need lattice/image sums) and (a) is already converged
   (degree-independent from 12 to 20, below).
2. **The real culprit of the 5-8 % smooth-part error was not the polynomial but the uniform neutralising background** that the k=0 removal of each padded `iso` solve adds. Its field `Q = a (x−x0)`, `a = scale·mean(source over the padded domain)/3`, has divergence ≠ 0, so it is not harmonic; the fine `iso_f` carries `+Q_f` and the coarse subtraction `−Q_c`, which cancel only if they are also kept out of the fit. Now: fit `B_data + Q_c`, evaluate, subtract `Q_f` (≈ the isotropic tide was off by 3 % per level; errors accumulated 0.7 % → 5 % over 4 levels before the fix, now they do not accumulate).

## P1d.2 Validation (criteria stated first: ≤ 1e-3 relative error in total ψ₁ and ≤ 3e-3 in ψ₂ within the used region |u| ≤ 0.7 of the inscribed sphere of the finest patch; edge ring quantified separately)
**a. Harmonic representation alone** (`harm_tests.jl`: 400 point sources outside a 34³ footprint, down to 0.6 cells from the faces; relative rms error of ψ / T on the fine grid, 2× finer than the data):

| D | r<0.3 | 0.3-0.5 | 0.5-0.7 | 0.7-0.9 | >0.9 (data interpolation) |
|---|---|---|---|---|---|
| 8 | 7e-5 / 6e-4 | 1e-4 / 2e-3 | 1.7e-3 / 2.8e-2 | 4.6e-3 / 4.5e-2 | 3.1e-3 / 2.3e-2 |
| 12 | 3e-5 / 3e-4 | 5e-5 / 3.5e-4 | 1.7e-4 / 3.2e-3 | 7e-4 / 1e-2 | 3.1e-3 / 2.3e-2 |
| 16 | **6e-6 / 6e-5** | **1.2e-5 / 1e-4** | **3.4e-5 / 3.8e-4** | 1.5e-4 / 2.1e-3 | 3.1e-3 / 2.3e-2 |
(Legendre degree 10 was ~1e-2.) D = 16 is the default; 12-20 give identical nested results.

**b. Solver alone on an analytic band-limited field** (`p1d_smooth.jl`: 100 Mpc/h, modes |n_i| ≤ K, δ rms 0.15, root level 5 (32³) nested to level 9 around a point, finest patch 48³; exact point samples at every level and exact ψ₁, ψ₂ (analytic, 3/2-exact S); MUSIC's coarsen convention: coarse δ in the footprint = block mean of the fine one). Relative rms error of the frame-relative ψ in radial bins (r < 0.25, 0.5, 0.7, 0.9, rest of the half patch):

| case (level 9) | ψ₁ r<0.25 / 0.5 / 0.7 / 0.9 / rest | ψ₂ r<0.25 / 0.5 / 0.7 / 0.9 / rest |
|---|---|---|
| K=5, margin pad 8 cells | 2.8e-3 / 1.5e-3 / **1.3e-3** / 1.8e-3 / 5.3e-3 | 1.0e-3 / 1.0e-3 / **1.0e-3** / 1.5e-3 / 3.0e-3 |
| K=5, pad 16 | 2.7e-3 / 1.3e-3 / **9.8e-4** / 1.6e-3 / 5.3e-3 | 6.2e-4 / 6.0e-4 / **6.0e-4** / 1.3e-3 / 3.1e-3 |
| K=5, pad 4 | 3.1e-3 / 2.0e-3 / 1.8e-3 / 2.3e-3 / 6.2e-3 | 7.0e-3 / 6.5e-3 / 6.2e-3 / 5.9e-3 / 6.5e-3 |
| K=5 hdeg 12 / 20 (pad 8) | same as hdeg 16 to 2 digits | same |
| K=5, iso padding n/4 / n (default n/2) | 1.1e-3 / 1.3e-3 (r<0.7) | 8.5e-4 / 1.1e-3 |
| unigrid-restricted (block means of L9 samples) K=3 / 10 / 16, pad 8 | 2.3e-3 / 2.4e-3 / 1.9e-3 (r<0.7) | 3.7e-3 / 1.9e-3 / 3.3e-3 |
| restricted K=10, pad 16 | 9.9e-4 (r<0.7) | 7.0e-4 |
Before the background fix the same K=5 case gave 5.2e-2 / 7.8e-2 (ψ₁ / ψ₂, accumulating from 0.8 % at level 6). **Result: ψ₂ ≤ 3e-3 everywhere in the used region (pad ≥ 8); ψ₁ ≈ 1.0-1.3e-3 for r < 0.7 with margin pad 8-16 (criterion 1e-3 reached at pad 16 with point samples; 1.3-2.4e-3 at pad 8 and for block-mean inputs); at the target itself (r<0.25) the absolute error is the same but the denominator small (2.7e-3).**
Per level the error is 0.3-0.6 % at level 6 (first step, the root's coarse lattice representation of the footprint edge) and does not grow with depth.

**c. Real MUSIC unigrid δ (512³, level 9, 100 Mpc/h) restricted to root 5 → 9 (`p1d_unigrid.jl`; reference: spectral ψ₁, ψ₂ with the 3/2 rule of the unigrid δ, 397 s, = DiscoDJNative to 1e-16):** finest level (48³), relative error of the frame-relative ψ per radial bin:
ψ₁: 2.9e-2 / 1.8e-2 / **1.5e-2** / 1.8e-2 / 3.8e-2; ψ₂: 2.9e-1 / 2.0e-1 / 1.6e-1 / 1.7e-1 / 2.5e-1 (identical for margin pad 8 and 16; before the background fix 3.5e-2 / 3.5e-2 …). The same run with MUSIC's own nested δ (levelmin 6 → 9, 64³ finest, end to end): ψ₁ 2.8e-2 … 4.9e-2, ψ₂ 1.8e-1 … 2.7e-1.
This is NOT the solver (b: 1e-3) and does not depend on the padding, so it is not the nearest-ring (h/d)² error: the real δ has 4 octaves of power between the root Nyquist (K = 16) and the level-9 Nyquist (K = 256) which the 32³/64³ root cells cannot carry. Inference from b (K=3 → 16 all give ~2e-3): the missing sub-cell structure (random cell dipoles/quadrupoles of the coarse cells; for ψ₂ also the sub-cell contribution to S, which is not predictable from the coarse fields) is irreducible for ANY nested representation of this universe at these level ratios;
it is of the same nature as the nested-vs-unigrid far-field mismatch measured in P2 (Δg 1.7e-3 of g_N for the table, where only the monopole-dominated acceleration enters). The actionable consequence: the achievable far-field accuracy is set by the root/coarse-level resolution relative to the power spectrum, not by padding; widen padding only for the smooth-part accuracy (b), and put the root at ≥ 128³ for ≤ 1 % ψ₁.

## P1d.3 Patch-edge cells (new scheme)
Error versus distance from the nearest patch face (cells), finest levels, smooth K=5 restricted case (ψ₁ | ψ₂), pad 8: 0-1: 7.5e-3 | 4.2e-3; 2-3: 3.7e-3 | 2.7e-3; 4-7: 2.2e-3 | 2.9e-3; ≥ 8: 1.9e-3 | 2.9e-3. With pad 16: 7.4e-3 | 3.9e-3, 3.6e-3 | 2.0e-3, 1.7e-3 | 1.9e-3, 1.2e-3 | 1.3e-3. So the edge ring is 3-4× the interior only in the outer 2 cells (7e-3), 1.5-2× in cells 2-3, and no longer special beyond 4 cells
(before: the outer 4 cells were garbage, 8 % at the outer 2 cells at L10-14 in the MUSIC comparison). On the real field (c) the ring is 5.1e-2 (0-1), 2.7e-2 (2-3), 1.9e-2 (4-7), 1.6e-2 (8-15) against 1.5e-2 in the interior (ψ₁): same picture, dominated by the representation floor. Cause of the residual: beyond |u| = 0.9 the field is the order-4 interpolation of the coarse data, which cannot resolve the near field of the coarse cells adjacent to the face.

## P1d.4 The P1c checks repeated with the final code
* Level 20 vs MUSIC dx (96³ finest patch, short-mode 1−C unchanged: 2e-7, 2e-8, 1.6e-7, 2.1e-6, 2.2e-7, 1.1e-6, 1.3e-4 for dx): the **full field (smooth part included) now agrees to 2.4e-3 rms (x and z)**, was 3.2 % / 4.9 %; ψ₂ vs MUSIC (2LPT−1LPT): full field 8.0 % (was 14 %), shells 7e-6, 1.1e-5, 1e-4, 5e-4 (k ≤ 12) with the usual MUSIC-FD droop beyond.
* Provider vs `:music` (level-20 hierarchy, 14 levels, 70 s): bulk ψ₁ at the target 0.40 % (was 1.1 %), bulk ψ₂ 2.6 % (was 4.5 %); frame-relative ψ₁ over all 4.1M elements 2.5 % (levels' own cells: 2.5, 2.6, 2.2, 1.2, **0.31 %** for L7, 10, 14, 17, 20; coarse levels differ because MUSIC's coarse ψ is the restriction of the finer ones), ψ₂ 12.8 % (own cells 12.8, 12.8, 7.5, 4.0, 1.6 %). 5/5 test assertions pass.
* Depth (L33, L48, sub-cube (b)): ψ₁ short modes identical to P1c (L33 7.8e-3 … 1.7e-6; L48 4.6e-3 … 2.8e-6), ψ₂ + tide prediction unchanged (L48 2e-3 … 1e-2); solve 66 s (27 levels), 79 s (42 levels); per-level rms ψ′ still monotone (6.5e-2 → 4.1e-12 Mpc/h, 0.08 → 11.5 cells), |V| constant.
* WIMP rehearsal (level 31, 128³ finest, 25 levels, 81 s): the trace of the linear gradient of ψ′ over the central half is now **0.3253 vs −⟨δ⟩ = 0.3223 (0.9 %; was 0.2974, 7.7 % off)**; T trace = δ exactly.

## P1d.5 Open items
1. ψ₁ target 1e-3 holds only for smooth/resolved fields with margin pad ≥ 16 (1.0e-3 at r < 0.7); real fields are limited by the root resolution (1.5 % ψ₁, 16-30 % ψ₂ at root 32³, margin-independent). A way to reduce it: carry the first moments of the sub-cell structure of the coarse cells (cell centre-of-mass offsets) from the finer level that MUSIC restricts, or start the hierarchy at root ≥ 128³.
2. The hierarchy's first step (root → level 6) has a 0.3-0.6 % floor from the root lattice's representation of the footprint edge; padding the first patch wider (≥ 32 root cells) lowers it only slowly.
3. Option (b) (exact multipole recursion about the target) is the natural next step if 1e-4 is ever needed; it needs the periodic root field as a harmonic expansion (lattice sums).
