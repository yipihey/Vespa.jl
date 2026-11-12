# P7b (ADR-0008): two-fluid deep initial conditions with location-dependent baryon-CDM streaming

Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p7b/` (`class/` CLASS tables + patched binary `classsrc/`, `cal/` amplitude calibration, `uni/` 512^3 unigrid of the P4a universe, `big/` 1024 Mpc/h random-phase boxes,
`nested/` 12 target runs, `demo/` B1 demonstration + `twofluid_b1_z*_L*.h5`, `pmfglm/` read-only clone of `yipihey/pmf-glm`).
Code: `lib/ZoomLPT/src/twofluid.jl` (module `ZoomLPT.TwoFluid`), `lib/ZoomLPT/scripts/p7b/*`. Tests: `scripts/p7b/test_twofluid.jl` (6/6).

**Changed during the task (T. Abel, 2026-11-12):** `z_start` is a parameter, default **1000**, 1100 and 1500 also supported (CLASS tables, amplitude calibration and thermodynamics exist for all three).
The ICs at z_start already contain the tight-coupling/BAO history; the P7c run must carry the residual Compton drag, x_e and the T_gas-T_CMB coupling (design note in section 8).

## 1. Method and conventions

* **CLASS** v2.9.4, Newtonian gauge, `output = mTk,vTk`, 20 redshifts 1500 ... 20, k to 2016 h/Mpc, Planck-2018-like (h = 0.67742, Omega_b = 0.048891, Omega_cdm = 0.259605, one 0.06 eV neutrino, sigma_8 = 0.8102,
  n_s = 0.96822, A_s = 2.108e-9 fitted to sigma_8). CLASS refuses z_pk > z_rec with `mTk` because of the comoving-gauge delta_m shift; the P7b binary (`classsrc/`, copy of P1's source) comments out exactly the
  line CLASS's own error message names (`perturbations.c:6372`) and the test that guards it. Only species columns are used, so delta_m is irrelevant.
* **Gauge.** Newtonian gauge velocities (the synchronous-gauge CDM velocity is identically 0). v_bc and v_gamma - v_c are gauge invariant; the absolute V_c, V_b, V_gamma are Newtonian-gauge values (equal to
  N-body-gauge ones to O((aH/k)^2) ~ 1 % for the modes that matter, k >~ 0.02 h/Mpc). Super-horizon gauge effects are not modelled.
* **Fields.** MUSIC2-deep (`music2-deep`, PANPHASIA descriptor `[Panph1,L3,(3,5,5),S2,...]`, levels 7 -> L, `baryons = yes`, `camb_file`) is run with species transfer tables stored as X(k)/k^2:
  run A: DM_rho = -d_cdm, BA_rho = -d_b (global phase flip so that the CDM column is positive); run B: DM_rho = t_cdm, BA_rho = t_b (theta = div v, 1/Mpc). Column 7 (sigma_8 normalisation reference) is the same matter-weighted
  density in every run, so one amplitude calibration serves all.
* **Velocities** v_x [km/s] = (c/h) psi[G_x], with psi the DeepDisp operator (div psi = -G, Mpc/h) applied to the level fields G_x = t_x. This uses the velocity TRANSFER FUNCTIONS (no growth-rate relation).
  Frame-relative storage and the harmonic smooth part are DeepDisp's (P1d); the accumulated uniform part V is the absolute value at the target.
* **Amplitude calibration** (MUSIC's pnorm/D+ convention is bypassed empirically): a 128^3 unigrid run gives r = P_meas/P_pred(CLASS, A_s); sigma_8(cal) = 0.8102/sqrt(r) = 1.0231 / 1.0459 / 1.1318
  for z = 1000 / 1100 / 1500. Check on four 1024 Mpc/h random-phase boxes: measured/predicted power per shell is 0.996 +- 0.004 for k > 0.1 h/Mpc (the lowest shells have too few modes to be informative).

## 2. Route (a) or (b): measured, (b) chosen

**What MUSIC2 does for baryons** (`main.cc` 1LPT branch, `transfer_camb.cc`): with `baryons = yes` and `camb_file` the plugin sets `tf_distinct` and `tf_withvel`. It builds
delta_cdm from column 2 and delta_b from column 3 (`generic` output: `level_*_DM_rho`, `BA_rho`), and *separate velocities* by Poisson-solving fields convolved with the velocity columns 11 (theta_cdm) and 12 (theta_b),
differentiating the potential and multiplying by the scalar `vfact = f(a) a H(a)/h` from MUSIC's own LCDM growth calculator (`level_*_DM_v*`, `BA_v*`). Columns 2, 7, 11 are log-interpolated (must be > 0); columns 3 and 12 may change sign
(linear interpolation is switched on if any entry is negative). The `generic` plugin writes no gas displacements. So MUSIC's route is "velocity transfer function times a growth-rate factor": it is usable at z = 1000 only if
columns 11/12 are pre-divided by MUSIC's `vfact`, and its velocities are differentiated absolute potentials (round-off beyond level ~27, P1b) with no frame-relative bookkeeping.

**Measurement** (`make_twofluid_ics.jl`, B1 target, levels 7 -> 14, z = 1000; MUSIC's own `DM_vx`/`BA_vx` from run A with columns 11/12 = t_cdm, t_b against route (b) = (c/h) psi[G] on the finest-level interior):
correlation 0.99999 (cdm) and 0.99998 (baryon); the ratio b/a is the same constant for both species, 32166 and 32192 (0.08 % apart), the uniform parts agree to 0.1 % (2.2504 vs 7.0018e-5 x 32166 km/s for CDM),
and the residual after the single scale factor is 0.5 % of the in-patch rms for CDM and 0.6 % for the baryons. Route (a) therefore works to level 14 once its scale (`vfact`) is calibrated, and is a good independent check
of (b) (it validates the sign, the factor c/h and the transfer-column handling).

**Choice: (b)** because (1) it is independent of MUSIC's growth-rate `vfact` (a scale that must be reverse-engineered per z_start), (2) it is frame-relative with DeepDisp's harmonic smooth part, so the streaming
velocity of the zoom region comes from the same smooth long-mode field as the displacements, (3) it has no depth limit (MUSIC velocities are round-off beyond level ~27), (4) the same machinery
gives delta and theta fields for every species with one more MUSIC run (A = densities, B = velocities, all on the same descriptor; 8-10 s each at levelmax 12-14).

## 3. Streaming velocity validation (z_start = 1000)

**Criteria stated before the run** (`nested_targets.jl` header): per target |dv| <= 1.3 km/s (0.05 sigma_box), rms |dv| <= 0.8 km/s (0.03 sigma_box), angle <= 3 deg for |v_bc| > 10 km/s.

**(i) Nested vs unigrid** (12 random target locations, seed 20261112, 128 Mpc/h universe, P4a descriptor; nested = MUSIC2-deep levels 7 -> 12 (finest cell 31 kpc/h), run B, DeepDisp, v_bc = V + mean psi' over a
0.2 Mpc/h ball; reference = periodic 512^3 unigrid of the whole universe (level 9, 0.25 Mpc/h cells), spectral psi, trilinear interpolation averaged over the same ball):

| quantity | value |
|---|---|
| rms \|dv\| | **0.32 km/s** (1.3 % of rms \|v_bc\| = 24.5 km/s) |
| max \|dv\| | 0.46 km/s |
| max angle between the two vectors (\|v\| > 10 km/s) | 2.1 deg |

All three criteria pass. (An earlier version of the reference used the nearest-cell ball average: it gave rms 0.63 and one target at 1.52 km/s, because a 0.2 Mpc/h ball contains ~1 unigrid cell and v_bc has
gradients up to 7 km/s per Mpc/h there; the interpolated reference removes this. That first evaluation is kept in `targets_z1000_L12.tsv`; the criteria were not changed after seeing it, the reference estimator was corrected.)
Each target: MUSIC 8-10 s, DeepDisp 2 species x ~25 s. The nested v_bc also includes the in-region gradient: v_bc changes by ~1-7 km/s across 1 Mpc/h (section 3 (iii)).

**(ii) Distribution.** CLASS: sigma_bc (3D rms) = 30.25 / 29.65 / 28.59 km/s at z = 1500 / 1100 / 1000 (infinite volume), 28.17 at z = 1000 if only the k < 0.785 h/Mpc modes of the 1024 Mpc/h grid are kept.
* **The 128 Mpc/h universe cannot show 28.6 km/s**: it lacks all modes k < 0.049 h/Mpc. The exact discrete-mode expectation is 25.2 km/s with a 12.5 % cosmic scatter (1 sigma) for one realisation. The P4a realisation
  has sigma = **28.80 km/s** (component rms 16.2, 19.9, 13.0 km/s): +1.1 sigma_cosmic, consistent. The 12 targets have rms |v_bc| 24.5 km/s.
* **Amplitude and shape in a large box** (4 random-phase 1024 Mpc/h boxes, 256^3, MUSIC RNG seeds 4242, 7, 99, 2024, same tables and calibration): sigma_3D = 27.64, 28.19, 28.46, 28.18 km/s (mean 28.12) against the discrete
  CLASS expectation 28.25 (0.8 % cosmic scatter per box; the seed-4242 box is -2.7 sigma_cosmic, the others -0.3 ... +1.0; the deficit sits in the lowest shells k < 0.03 h/Mpc, which contain <= 150 modes). Component rms agree
  within 1.5 %, mean velocity is 0. Speed quantiles (10, 25, 50, 75, 90 %) over 1.4e5 grid points relative to the component rms are 0.765 / 1.100 / 1.538 / 2.025 / 2.500 vs the Maxwellian 0.764 / 1.101 / 1.538 / 2.027 / 2.500;
  Kolmogorov-Smirnov D = 0.002-0.003 (points are correlated, so this is a shape check, not a significance test).
  In the 128 Mpc/h universe (1.4e5 correlated points, a handful of independent modes) D = 0.032, quantiles 0.808 / 1.157 / 1.582 / 2.038 / 2.457 (consistent with the finite-mode scatter).

**(iii) Coherence** (CLASS linear theory, z = 1000; checked against both fields): the correlation function xi(r) = <v_bc(x).v_bc(x+r)>/sigma^2 is 0.95 at r = 2.5 Mpc/h, 0.90 at 4.5, **0.5 at 24.9 Mpc/h**, 0.2 at 55 and 0 at 89 Mpc/h; the velocity
variance per ln k peaks at k = 0.041 h/Mpc. Empirical xi in the 1024 Mpc/h box: 0.931 / 0.827 / 0.509 / 0.400 at r = 4 / 8 / 24 / 32 (CLASS 0.912 / 0.815 / 0.513 / 0.407 for that box's k range); in the 128 Mpc/h universe xi = 1/2 at 23 Mpc/h.
So "coherent over a few Mpc" holds in the sense xi > 0.9 for r <~ 4 Mpc/h (the literature scale of ~3 Mpc); the vector itself still changes by rms 5 / 10 / 19 km/s between points 1 / 3 / 10 Mpc/h apart,
i.e. a zoom region of 0.2 Mpc/h sees a ~1 km/s gradient, which the field-level ICs carry (finest-level v_b - v_c is not uniform). I could not verify the "3 Mpc" wording itself on ADS (the API returns only the abstract, which does not contain it);
the ADS-verified statement is that the flows are coherent and supersonic (below).

**(iv) CICASS.** CICASS draws a *uniform* v_bc (input `-V30` at z = 1000) and its own two-fluid transfer functions; it has no notion of a location in a large-scale field, so it cannot be driven "at a location" with our field. Compared instead
(a) the linear transfer: `transfer.x -V0 -Z1000` (`~/Projects/cicass/build`, the binary used by `lib/MultiCode/examples/cicass_linear_at_outputs.jl`) gives sqrt(P_gas/P_dm) = 0.0723 in the plateau and 0.0680 at k = 0.1/Mpc; P7b/CLASS gives delta_b/delta_c = 0.0733 and 0.0684
(ratio 0.986 on the plateau, 0.994 at k = 0.1/Mpc, 0.97 at k = 1000/Mpc; cosmologies differ: Omega_m = 0.27, h = 0.71 vs Planck; near the BAO zero at 0.2-0.3/Mpc the ratio is not meaningful). (b) The v_bc normalisation: CICASS's 30 km/s is
the *rms* value, ours is 28.6 (infinite volume, z = 1000) or 30.25 at z = 1500, so CICASS's convention is reproduced within 5 %; a location-dependent draw at B1 gives |v_bc| = 9.3 km/s (a quiet place: 0.32 sigma) and the 12 targets span 12.4-38.3 km/s.
(c) The decay: CLASS sigma_bc(z)/sigma_bc(1000) = 0.537 / 0.110 / 0.023 at z = 500 / 100 / 20, versus 0.5005 / 0.101 / 0.021 for pure 1/a; the 7-9 % excess is from the CDM velocity growth (v_c grows 25.7 -> 28.9 km/s between 1500 and 1000).

**ADS-verified citations (refereed, via `api.adsabs.harvard.edu`):**
Tseliakhovich & Hirata 2010, PRD 82, 083520 (2010PhRvD..82h3520T; abstract: relative baryon-CDM flows are supersonic and coherent, advected perturbations suppress the first objects);
O'Leary & McQuinn 2012, ApJ 760, 4 (2012ApJ...760....4O; CICASS); Blas, Lesgourgues & Tram 2011, JCAP 07, 034 (2011JCAP...07..034B; CLASS II); Ma & Bertschinger 1995, ApJ 455, 7 (1995ApJ...455....7M; gauges);
Fidler et al. 2015, PRD 92, 123517 (2015PhRvD..92l3517F; N-body gauge); Dalal, Pen & Seljak 2010, JCAP 11, 007 (2010JCAP...11..007D; v_bc imprint on BAO). The numerical value sigma_bc ~ 30 km/s at z ~ 1000 is the paper's body text (not in the ADS abstract);
our independent CLASS value 28.6-30.3 km/s (z = 1000-1500) reproduces it.

## 4. What changes between z_start = 1500, 1100 and 1000 (CLASS, `zstart_compare.jl`)

| z | sigma_bc | sigma_c | sigma_b | sigma_gamma | sigma(gamma-c) | delta_b/delta_c (k = 10 h/Mpc) | at k = 0.1 |
|---|---|---|---|---|---|---|---|
| 1500 | 30.25 | 25.67 | 15.32 | 15.35 | 30.35 | 7.7e-4 | 0.082 |
| 1100 | 29.65 | 28.05 | 12.61 | 12.75 | 30.73 | 3.4e-3 | 0.102 |
| 1000 | 28.59 | 28.88 | 11.58 | 11.85 | 31.29 | 7.3e-3 | 0.064 |
| 700 | 21.2 | 32.4 | 15.0 | 10.3 | 35.3 | 6.4e-2 | 0.008 |

(km/s). v_bc changes by only -5.5 % between 1500 and 1000 (-2 % to 1100): the baryons stay locked to the photons (v_b ~ v_gamma, both decaying), CDM velocities grow, and the relative velocity is carried by
the CDM growth, NOT by free 1/a decay (which would give 45 km/s at z = 1000 from the z = 1500 value). The forced baryon contrast (delta_b/delta_c on all scales above the Silk/Jeans scale) grows ~10x, 0.08 -> 0.73 %.
**At one location (B1, same descriptor, both z_start built end to end, levels 7-14):** |v_bc| = 12.4 km/s at z = 1100, V_b - V_c = (11.46, 4.25, -2.14), versus 9.3 km/s at z = 1000, (8.56, 1.44, -3.27): the *local* vector changes by -25 % in magnitude and 15 deg in direction
while the box rms changes by only -3.6 %, because each Fourier mode of v_bc carries its own oscillating transfer (the per-mode ratio theta_bc(1000)/theta_bc(1500) is far from the rms ratio). Per location, z_start therefore cannot be traded by rescaling: the
field-level build at the chosen z_start is required, which is what this module does. delta_b/delta_c plateau in the built levels: 0.0035 (z = 1100) and 0.0073 (z = 1000), matching CLASS 3.4e-3 / 7.3e-3.
**Consistency of the two builds (CLASS at 1000 vs linear evolution from the 1100 build):** the linear photon/baryon/CDM history at the target produced by the z_start = 1100 build and by the z_start = 1000 build agree to <= 3e-3 km/s at every shared z
(e.g. v_b(1100) = (13.355, 3.617, 1.317) vs (13.353, 3.617, 1.316); v_gamma(1100) = (13.045, 2.066, -1.087) vs (13.043, 2.066, -1.088); v_b(1000) from the 1100 build (10.578, 0.924, 0.256) vs the 1000 build (10.577, 0.924, 0.256)). This closes the amplitude calibration, the
mode-wise transfer rescaling and the CLASS table interpolation at the 1e-4 level. The deep-nested V_b(1100) = (13.557, 3.610, 1.153) differs from the root-only value by 0.2 km/s (nested includes k > 3 h/Mpc).

Starting at 1000 or 1100 is therefore a small change in the streaming amplitude and a large (10x) change in the already-slaved delta_b, which is the post-recombination catch-up that the P7c run must continue from.

## 5. Within-region (small-scale) baryon structure

CLASS tells what the ICs must carry; it is used as is: delta_b(k) and theta_b(k) oscillate with the photon-baryon sound waves and are damped exponentially beyond the Silk/diffusion scale (k_D ~ 0.1-0.2/Mpc). What remains for k >~ 0.3 h/Mpc is
the baryon contrast **slaved to the CDM potential**: delta_b = epsilon(z) delta_c with epsilon = 7.7e-4 (z = 1500), 3.4e-3 (1100), **7.3e-3 (1000)**, scale-independent from k ~ 1 to 2000 h/Mpc (CLASS). The B1 demonstration (levels 7-14, z = 1000) gives rms(delta_b)/rms(delta_c) per level
0.0140, 0.0117, 0.0086, 0.0077, 0.0074, 0.0073, 0.0073, 0.0074 (levels 7-14): the level fields reproduce the plateau. The baryon *velocity* has little small-scale structure: in the finest-level patch rms(v_b - mean) = 0.037 km/s vs rms(v_c - mean) = 0.345 km/s (a factor 9; v_b follows the smooth photon flow).
Implemented consistently: there is no separate small-scale baryon seed; delta_b and v_b on every level come from the same CLASS transfers (so delta_b is *not* set to zero but to the 0.7 % slaved piece, rms 1.2e-4 on the gas grid), and the uniform streaming part is the smooth DeepDisp part. If
P7c prefers a strictly smooth gas (sub-Jeans targets, P4b), `delta_b` can be zeroed above the level where the ratio has reached the plateau (level >= 11 here) without touching v_bc: that changes the baryon density by < 1e-4 and is a one-line option in the consumer.

## 6. The output structure: `ZoomLPT.TwoFluid.TwoFluidICs`

```julia
using ZoomLPT; TF = ZoomLPT.TwoFluid
ics = TF.build_twofluid_ics(; resdc, resdb, resGc, resGb, lev_dc, lev_db, L, c, q_ref, R_region, R_ics, n_gas, tab, iz0, vhist, thermo, descriptor, cosmo, provenance)
TF.write_twofluid_h5(path, ics)           # HDF5: /zstart /astart /cosmo /target /frame /cdm /gas /vgamma /recomb /provenance
TF.vgamma_of_a(ics, a) -> (vx,vy,vz)      # photon velocity relative to the CDM frame, km/s, linear interpolation in a (z = 1500 ... 20, 20 nodes)
```
Fields (everything frame-relative: positions [comoving Mpc/h] relative to the Lagrangian target `target.q_ref`, velocities [km/s proper] relative to the CDM bulk `frame.V_c`):
* `frame`: `V_c, V_b, V_gamma` (absolute, Newtonian gauge, region mean), `v_bc = V_b - V_c`, `v_gamma_c = V_gamma - V_c`, `dVc_highk` (nested minus root-only V_c: CDM velocity from modes above the root Nyquist, add it to `vgamma.v_c` for the drag target), `disp_c`.
* `cdm`: `x (3xN)` = lattice q + psi'[delta_c], `v (3xN)` from theta_c (not f(a) psi), `q`, `mass [Msun/h]` per particle, `dx`, `level`.
* `gas`: `n, dx, origin`, `delta_b (n^3, Float32)`, `v (3 x n^3)` including the streaming, `T = T_CMB(z_start)`, `T_class`, `xe`, `delta_b_rms`.
* `vgamma`: `z, a, v_g, v_c, v_b` (3 x nz, absolute linear-theory vectors at the target, every Fourier mode rescaled by its own CLASS transfer ratio, exact point evaluation of the root-level field; modes above the root Nyquist (3 h/Mpc at
  128 Mpc/h, levelmin 7) are excluded: sigma(k > 3) is 1.97 (c), 0.17 (b), 0.00 (gamma) km/s, so only v_c is affected).
* `recomb`: `z, xe, Tb` CLASS thermodynamics (the history the transfer functions were computed with).
* `provenance`: MUSIC configs, CLASS ini and binary, calibration, descriptor.

**B1 demonstration** (target (19.363, 27.590, 111.449) Mpc/h in the P4a universe, z = 1000, levels 7-14, `demo/twofluid_b1_z1000_L14.h5`): V_c = (2.27, -0.57, 3.46), V_b = (10.83, 0.87, 0.19), V_gamma = (7.08, -2.87, 1.08) km/s;
**v_bc = (8.56, 1.44, -3.27), |v_bc| = 9.3 km/s**; v_gamma - V_c = (4.82, -2.30, -2.38), |.| = 5.8 km/s. Root-only linear history vs the deep-nested region means: V_b agrees to 0.26 km/s, V_c differs by
(1.50, -0.85, 0.29) km/s, consistent with the missing k > 3 h/Mpc CDM velocity (1.97 km/s rms in 3D). 1045 CDM particles of 3.4e4 Msun/h (R_ics = 0.05 Mpc/h), 16^3 gas cells of 7.8 kpc/h.
x_e(z_start = 1000) = 0.0486, T_gas = T_CMB = 2728.2 K (CLASS T_b = 2728.1 K).

**x_e and T_gas: ChemistryKernels vs CLASS** (`xe_check.jl`: Peebles with `peebles_k2`'s C-factor and the n=2 photoionisation weighted by the Ly-alpha Boltzmann factor, `hubble_z_of`, exponential Compton integrator, started from CLASS at z = 1600):
x_e agrees to +0.12 % (z = 1500), +0.5 % (1100), -0.2 % (1000); T_gas to 1.5e-5, 1.2e-5, 4.5e-6. At late times H-only Peebles is 11-13 % high in x_e (z <= 500; no He, no fudge): irrelevant at z_start >= 1000 but a reason to take x_e(z_start) from CLASS (used) and let ChemistryKernels evolve it afterwards.

## 7. Cross-checks done / not done
* Done: unigrid vs nested v_bc (12 targets); MUSIC route (a) vs (b) velocities; CLASS amplitude closure through MUSIC (four boxes, shell powers); Maxwellian shape; xi(r); CICASS transfer ratio; x_e/T from ChemistryKernels; plane-wave unit test of the linear history; z_start = 1100 build (see below).
* Not done: the 2LPT part for this stage (first-order fields only, adequate at delta ~ 1e-2); gauge-corrected N-body-gauge fields; a CICASS *field-level* IC at B1 (CICASS cannot ingest our field); a >= 1 Gpc/h PANPHASIA universe (a 128 Mpc/h universe truncates sigma_bc to ~25 km/s +- 12 %: for statistically correct streaming a larger descriptor, e.g. S8 or an L1/L0 cube, is needed; the pipeline is unchanged).

## 8. P7c design note
**Per-step in BlockAMR (`lib/MultiCode/examples/blockamr_cicass.jl` is the template):**
* Reused verbatim: hydro + gravity levels, `chem_level!` (ChemistryKernels, `BAM_CHEM*` knobs; keep the iteration cap at its high default: an `itcap = 100` opt-in corrupts recombination), the `dlna`/`a` stepping, and `MultiCode.compton_drag_over_H(c, z, xe_mean)`,
  whose Gamma = (4/3) a_R T_cmb^4 x_e f_H sigma_T/(c m_H) is identical to pmf-glm's `_compton_drag_rate_s` (`src/production/runner.jl:3574`). Compton *cooling* stays in the chemistry (as in the existing driver).
* Replaced: `BlockAMR.compton_drag!` (`lib/BlockAMR/src/gravity.jl:536`) damps toward the global mass-weighted gas bulk, which is right for a periodic CICASS box but wrong for an isolated zoom domain with inflow.
  It needs a `target_velocity` argument: v_target(a) = `vgamma_of_a(ics, a) + dVc_highk` in the CDM frame, with the same exponential factor exp(-Gamma/H dlna) per cell and the same KE-exact Tau update.
  Reference formulations (pmf-glm, cloned read-only into `p7b/pmfglm`): `apply_linear_drag!(s, decay; target_velocity)` (`lib/MHDKernels/src/drag.jl:106`, exact for any Gamma dt, KE removed from total energy),
  `apply_exponential_drag_increment!` / `step_drag_exponential!` (drag.jl:192/240: exact constant-force propagator, force weighted by phi1(-Gamma dt) instead of being erased when Gamma dt is large), `_hubble_momentum_decay` and
  `_cosmological_velocity_unit` (runner.jl:3718-3725), `_source_drag_impulse_cap` (runner.jl:3727).
* v_gamma(a): `vgamma_of_a` (20 nodes 1500 -> 20, linear in a; request more CLASS z_pk, e.g. 60 log-spaced, before production; the interpolation error is largest around z = 1000-700 where the photon velocity changes by ~10 %/node).
* **Timestep constraint from the drag at z ~ 1000 (my estimate, not run):** Gamma ~ 2.7e-10 s^-1 and H ~ 4.4e-14 s^-1, so **Gamma/H ~ 6e3** at z = 1000 (x_e = 0.0486, T = 2728 K), falling to ~ 0.014 at z = 100. Operator-split "kick, then drag" with explicit gravity
  is only accurate when (1+R) Gamma dt <~ 0.01 (pmf-glm's `_source_drag_impulse_cap` and `test/test_relative_velocities.jl`: relative bias q/(-expm1(-q)) - 1 < 0.5 % at q = 0.01), i.e. dln a ~ 1e-6 near z = 1000: impossible. Use the exact exponential constant-force update for the
  combined (gravity + drag) gas momentum, `v_new = v_t + (v - v_t) e^(-q)` with v_t = v_gamma + g/Gamma, (pmf-glm `step_drag_exponential!`) and take dt from the hydro/gravity CFL; the unconditional stability of the exponential makes the drag non-limiting, but then the gas is in terminal velocity
  and its relative motion to the photons is slaved: the streaming v_bc is *established by the ICs* (v_b - v_c from CLASS), not by the drag. Cross-check the first steps against CLASS (theta_b - theta_gamma).
* Chemistry timestep: `chem_level!` already subcycles; the Compton temperature coupling is stiff as well (rate Gamma_T = Gamma-like x (m_H/m_e) x ... ~ 1e3-1e4 times the momentum drag in the same units) and is handled by ChemistryKernels' implicit CMB-Compton term (`src/subcycle.jl`, `Kc`); I did not time it.
* What pmf-glm validated (tests in the clone): `test/inherited/test_drag_godunov.jl` (source-aware drag-damped Alfven mode vs the analytic solution at Gamma = 0/100/1000, error < 1.5-2.5 %), `test/test_relative_velocities.jl` (photon dipole/monopole preserved under expansion, source-step cap bias < 0.5 %, particle vs
  gas velocity conversions), `test/streaming_checks.jl` (boost/relative-velocity sampling), `test/test_radiation_density_mode.jl`. Their streaming initial state is a *uniform* user-specified boost in the DM frame (`docs/physics.qmd#sec-streaming`); P7b replaces it by the location-dependent, field-level one.
* **Boundary condition:** the gas inflow/outflow of the isolated domain should be the outside baryon state; at z = 1000 the gas outside the zoom is the smooth streaming flow `gas.v` + uniform v_bc (the gas grid is smooth: delta_b ~ 1e-4), so a periodic-in-delta, uniform-flow boundary state is sufficient initially.

## 9. Problems / caveats
* The 128 Mpc/h P4a universe has no modes below 0.049 h/Mpc; its v_bc is 25.2 km/s +- 12 % in expectation (28.8 realised). Statistical statements about the 28.6 km/s Maxwellian come from the 1024 Mpc/h boxes.
* CLASS needed a source edit for z_pk > z_rec (documented above); P1's binary is untouched.
* The amplitude calibration is empirical (MUSIC's D+/pnorm conventions at z = 1000 do not match CLASS with ZeroRadiation = yes); it is automatic and per z_start (`calibrate_sigma8`), ~1 % level.
* `linear_velocity_history` omits modes above the root Nyquist (affects v_c by ~2 km/s rms; `dVc_highk` gives the actual offset at z_start); the history is on 20 redshift nodes.
* Two ADR-0008 statements I could not confirm on ADS: the paper-body numbers sigma_bc ~ 30 km/s and "3 Mpc" coherence (the CLASS computation reproduces the first and gives xi > 0.9 for r < 4.5 Mpc/h and xi = 1/2 at 25 Mpc/h).
* `lib/ZoomLPT/src/ZoomLPT.jl` carries P7a's uncommitted `lincosmo.jl` include; I committed only my own hunk. I did not use P7a's API (reading CLASS directly).
