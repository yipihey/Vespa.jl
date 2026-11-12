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
