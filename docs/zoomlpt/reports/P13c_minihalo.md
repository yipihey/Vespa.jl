# P13c: a 3-sigma, 1e6 Msun halo in the 16384 h^-1Mpc PANPHASIA universe, 14.8 Msun particles, BlockAMR to z = 15

Criteria frozen before any BlockAMR step: `P13c_criteria_frozen.md` (commit d088313c). Scripts: `lib/ZoomLPT/scripts/p13c/` (`scan13c.jl, select13c.jl, infall13c.jl, layout13c.jl, s6_layout.jl, prepare13c.jl, run13c.jl, analyze13c.py, halo13c.py, extra13c.py`; helpers `rtau_est.jl, cand_profiles.jl, make_prep_target.jl`). Logs, JSON and CSV: `P13c_data/`. Bulk data (snapshots with ids, checkpoints, ICs, table): `/zpool/nvme/data/tabel_scratch/deepzoom/p13c/` (`prep/` ICs + table, `prep/run1/` primary run, `prep/run_ndyn1/` force-resolution run, `analysis*/`). No library code was changed (so the ZoomLPT and BlockAMR suites were not rerun).

## Headline
* A 3-sigma, 1.07e6 Msun, isolated halo was selected from a non-periodic 2 h^-1Mpc search patch with the LPT peak-patch finder, zoomed with **6.94e6 particles in 5 tiers** (level-25 fine particles, 10.01 Msun/h = 14.8 Msun; an all-fine sphere would need 1.6e9), and run to z = 15 in 436 BlockAMR steps (0.69 GPU-h, 25.6 GiB).
* **Sanity criteria: all pass except C1(b)** (<g'>/|g_f| = 1.0e-2 against the 4e-3 gate; the failure was stated beforehand). Contamination: **zero** coarse particles within R_200, 2 R_200 and 3 R_200 at every output (nearest coarse particle 6.8 R_200 at z = 15). The frame check passed *without* the zero-mean-acceleration option (max 2.4e-3 R_T), so no second zero-mean run was needed.
* The halo at z = 15 has M_200m = 1.46e6 Msun (R_200 = 2.39 comoving kpc/h, 98.8k particles), M_FoF = 1.46e6 Msun. **It is just formed and not relaxed** (collapse at z ~ 17.2, major accretion between z = 18 and 15, b/a = 0.50, c/a = 0.28 at R_200, centre offset 0.10 R_200, NFW and Einasto fits are bad, chi2/dof ~ 80). No concentration is quoted. The profile is converged between two force resolutions only for r >= 0.40 comoving kpc/h (0.17 R_200); there the local slope is 1.43 (and 1.45 at the coarser force resolution). That is a statement about a young object, not about a cusp.
* The finder's predictions hold well: infall region Jaccard 0.64 (recall 0.88), mass M_200 reaches the predicted 1.07e6 Msun at z ~ 15; its collapse redshift z_c = 16.3 is about one unit later than the simulated patch collapse (17.2).

## 1. Target selection
**Data and method.** `search1024/search_patch.h5` (P13b): 1026x1026x1024 cells of 1.953 kpc/h (2.0 h^-1Mpc), delta and T_ij (D=1) from GPU DeepDisp, so T_ij contains the outside tide.
* The finder (`ZoomLPT.PeakPatch`, ellipsoidal-collapse table, Bond-Myers exclusion, **barrier_scale 0.8**) normally gets its tide from the delta of a periodic cube. Here it smooths the STORED tidal tensor: for each of 37 top-hat radii (3.0 to 47.5 cells = 5.9 to 92.9 kpc/h, 30 per decade) six `StreamFFT.Mult(:id; win = R)` transforms (one per T component) on the GPU, then the library's collapse kernel (`scan13c.jl`; 320 s, 38 GiB peak, 1.62e6 raw candidates).
* **Boundary.** The patch is cropped to the 1024^3 interior and the FFT is periodic over the crop, so every candidate with a face closer than R + 4 cells is dropped, and the target must be >= 2 R_max + 16 = 111 cells from every face (R_max = 47.5 cells; an overlapping larger patch of radius <= R_max then lies at least R + 4 cells from the face and is not masked, so isolation is not faked by the mask). 1.56e6 of 1.62e6 candidates survive the first mask. Environment spheres are computed without periodic images (clipped at the faces, >= 90 % covered).
* **Growth law.** The finder needs one D(z); the run uses a scale-dependent all-matter law. I used the CLASS-based D_eff(k = 2.5/R_L(1e6 Msun) = 203 h/Mpc, z), radiation-aware (D_eff(15) = 0.0749 against 0.0796 for matter + Lambda). The z_c of the chosen candidate under k = 100, 1000 and the legacy matter+Lambda tables is 15.1-16.5 (different R_p quantisation), reported in `select13c.log`.
* **nu** uses the universe sigma(R) from the CLASS delta_m spectrum (sigma(R_L) = 8.56 at D = 1; the patch's own rms about its mean is 0.93 of that at R_L), not the patch variance. The patch itself has mean delta(D=1) = +3.98 (about +1.7 sigma at 2 Mpc): the environment of every candidate sits on this overdense ~Mpc background.

**Cuts and rule** (`select13c.log`): 116 403 patches; 5 737 with M in [6.7e5, 1.5e6] Msun and in the interior; 548 with nu in [2.8, 3.2]; 210 with z_c in [16, 19]; **6 isolated** (no larger accepted patch overlapping and the nearest larger patch >= 2 of its radii away); all 6 typical (|conditional z of the 20 R_p mean| <= 1.5). The conditional z compares the measured mean delta in 20 R_p with the peak-conditioned expectation delta_R xi(R, 20R)/sigma_R^2 and variance (nu = 3 peaks sit in overdense surroundings by construction in this log-flat spectrum). Choice: minimise chi2 = (ln(M/1e6)/ln 1.5)^2 + ((nu - 3)/0.2)^2 + ((z_c - 17.5)/1.5)^2 + (cond. z/1.5)^2.

| rank | M [Msun] | R_p [kpc/h] | nu | z_c | isolated / nearest larger patch | cond. z of env20 | face [cells] | chi2 | q in the crop [Mpc/h] |
|---|---|---|---|---|---|---|---|---|---|
| **1 (chosen)** | 1.07e6 | 12.62 | 2.91 | 16.30 | yes / 2.16 R_a (R_a = 14.7 kpc, 79 kpc away) | -0.20 | 140 | 0.89 | (1.3682, 1.7275, 0.5518) |
| 2 | 1.07e6 | 12.62 | 2.87 | 16.08 | yes / 2.17 (37 kpc away) | -0.15 | 228 | 1.37 | (0.6768, 0.8252, 0.4463) |
| 3 | 1.07e6 | 12.62 | 2.82 | 16.03 | yes / 3.34 | -0.20 | 112 | 1.79 | (1.3838, 1.1846, 1.7822) |
| 4 | 8.5e5 | 11.69 | 2.82 | 16.07 | yes / 2.43 (32 kpc away) | -0.35 | 166 | 1.96 | (0.5205, 0.3252, 1.6338) |
| 5 | 1.07e6 | 12.62 | 2.82 | 16.26 | yes / 2.61 | +1.17 | 326 | 2.11 | (1.3643, 1.2549, 1.0283) |

Rank 1 is the rule's best. Its mean-overdensity profile (`cand_profiles.jl`, y = D delta-bar(<r)) also falls below the LPT threshold (0.30 at 40 R_L); only rank 4 (which has a 1.1e6 Msun neighbour 32 kpc/h away) does so too, while ranks 2, 3, 5 and 6 stay at 0.42-0.63 out to 40 R_L and would need R_T of 40-100 R_L. True box position q = (14432.3388671875, 2691.4873046875, 364.5009765625) h^-1Mpc (level-23 lattice (7389357.5, 1378041.5, 186624.5)). Linear properties: delta_R(D=1) = 24.8, T_R eigenvalues (15.3, 7.0, 2.5), so the peak is ellipsoidal (e ~ 0.35).

**Infall region** (`infall13c.jl`; `predict_infall` applied to a 256^3 sub-cube of the patch with its own periodic tide, plus the linear external tide T_ext = T_stored - T_cube at q_c, whose D=1 eigenvalues are (-1.26, 0.87, 5.94); library unchanged): order-2, region factor 3: 1941 cells of 1.95 kpc/h, 1.84e6 Msun, |q| percentiles 50/90/99/max = 12.5 / 21.8 / 27.2 / 29.8 kpc/h (2.15 R_p at the 99th), semi-axes (sqrt(5 eig)) 27.0 : 13.7 : 9.8 kpc/h. The external tide matters: without it p99 is 17.9 kpc/h and the region is 27 % lighter; order 1 gives 25.5; region factor 2 / 4: 23.2 / 31.4.

## 2. Layout
R_f = 1.2 max(3 R_L, p99) = **45.445 kpc/h = 3.60 R_L** (R_L = 12.624 kpc/h for the finder mass; 3 R_L = 37.9 > p99). R_T = r_tau(0.4, z = 15) on the MUSIC-embedded field = **27.60 R_L = 348.4 kpc/h**.
* **r_tau definition (deliberate deviation).** y(r) = D_eff(k = 2.5/r, z_end) dbar(<r) (scale-matched D; the fine-Nyquist D of P12/P13b gives 26.5 R_L instead of 27.7 R_L) is not monotonic here: y = 1.9 (R_L) -> 0.37 (5.5 R_L) -> 0.46-0.47 (11-20 R_L, the neighbouring 1.7e6 Msun patch at 79 kpc/h) -> 0.33 (40 R_L). The ADR's "first crossing below 0.4" is 4.4 R_L (below R_f, meaningless for LPT validity); I use the **last** downward crossing, 27.7 R_L, floored to 27.6, and logged both.
* **Tiers** (spacing doubling; J = 5 chosen because J = 4 and 5 pass S6 on a synthetic lattice, J = 6 fails it with 51 % of tier 5 in too-fine tiles, h_top = 1.24 R_L; J = 5 has fewer particles than J = 4, 6.9e6 against 1.17e7):

| tier | MUSIC level | d [kpc/h] | m_p [Msun] | r_in - r_out [R_L] | particles |
|---|---|---|---|---|---|
| 0 | 25 | 0.488 | 14.8 | 0 - 3.6 | 3 541 632 |
| 1 | 24 | 0.977 | 118 | 3.6 - 6.0 | 1 617 384 |
| 2 | 23 | 1.953 | 946 | 6.0 - 10.0 | 942 121 |
| 3 | 22 | 3.906 | 7 568 | 10.0 - 16.6 | 551 222 |
| 4 | 21 | 7.812 | 60 542 | 16.6 - 27.6 | 283 893 |

  Total **6 936 252** (the table's zone-N set exactly; sum V ratio - 1 = 0). Zone S 1 405 427 elements, R_S = 45.3 R_L, table order 3, valid to D_max = 0.1047 (z ~ 10) >= D(15) = 0.0735. MUSIC levels 9..25, padding from the P1d rules (design R_T = 33 R_L, used/inscribed max 0.699), finest patch centre = target (offset 0). BlockAMR: NB = 192, L_dom = 1.50 h^-1Mpc (119 R_L), h_top = 7.81 kpc/h = 0.62 R_L, 4 static tier levels + 2 dynamic (finest cell 0.122 kpc/h = 0.0097 R_L, 0.25 of the fine spacing), 4.9 GiB at start, 25.6 GiB at the end.
* **Hard rules** (library errors): tier_shell_check (min shell 30.2 kpc/h = 62 fine cells, needs 17), coarse_tile_check (R_union 0.170 <= 0.540), ext_validity_check (0.108 <= 0.556), R_f >= 2.6 R_L (3.60), marg_fac 3, B = 8, root 512^3: all pass.

## 3. Initial conditions (`prepare13c.jl`)
CLASS delta_m(z = 200) camb_file (A_s normalisation), MUSIC2-deep inside + outside (triples without blanks, one MUSIC run at a time, 16 threads), GPU DeepDisp (StreamFFT), all-matter rank-2 ODE law on the radiation-aware E(a), theta velocities, hybrid particles, nested table with the all-matter law. Timings: MUSIC inside 488 s, outside 465 s; DeepDisp GPU 699 s + 610 s; table 124 s; total preparation 2186 s wall (0.61 h; GPU 0.41 h) after the 498 s inside MUSIC of the r_tau stage.

## 4. Frozen criteria
| | criterion | result | |
|---|---|---|---|
| C1a | <p'>/|p_f| <= 1e-9 | 4.4e-15 | pass |
| **C1b** | <g'>/|g_f| <= 4e-3 (**failure expected and stated**) | **1.02e-2** (|<g'>| = 4.4e-4, |g_f| = 4.36e-2) | **FAIL** |
| C2a | partition exact, = table zone N | sum V ratio - 1 = 0, 6 936 252 = 6 936 252 | pass |
| C2b | grid mass drift <= 1e-4 | 5.3e-8 | pass |
| C3 | u in (0,1), footprint ratio < 1, no NaN | u in [0.283, 0.716]; ratio 0.425-0.493; none | pass |
| C4 | 0 coarse particles within R_200 at z = 15 | 0 (also 0 within 2 and 3 R_200 at all seven outputs; nearest coarse particle 49 / 29 / 17.5 / 12.3 / 10.2 / 8.9 / 6.8 R_200 at z = 30 / 25 / 20 / 18 / 17 / 16 / 15) | pass |
| C5 | CoM - x_c <= 0.02 R_T, no zero-mean option | max 2.4e-3 R_T (1.1e-3 at z = 30, 2.4e-3 at z = 15); frame error 2e-12 | pass; no second run needed |
| C6 | tier-in-too-fine-tile <= 2 % at a_start | max 3e-4 (tier 4; others 0) | pass |
| C7 | hard layout rules | all | pass |
| C8 | seven outputs with ids | z = 30, 25, 20, 18, 17, 16, 15 + 30 tier-0 snapshots + checkpoints | pass |

C1(b) is the known table-l=1 / frame inconsistency (P13b dry run 8.9e-3, P11/P12 2.2e-2, not isolated); here its consequence (frame drift) is small. At the end of the run the tier-in-too-fine-tile fractions are 1.13 (tier 0: counts particles in the dynamic levels, so the number exceeds 1), 0.53, 0.16, 0.10, 0.13 (infall; reported only).

## 5. Run and cost
* Cost test (50 steps, a_start): 0.78 s/step, 4.9 GiB; **projected** total GPU (prep 0.41 h + 600 steps at 0.78 s) = 0.56 h <= 1.5 h: proceed.
* **Actual**: 436 steps (dlna cap 0.02 until z ~ 25, then 0.001-0.0008 from the core-density step rule), 2501 s = **0.69 h**, mean 5.7 s/step, 7-10 s/step after z = 20 as the dynamic levels fill (live blocks 957 / 1487 / 3283 / 9067 / 17882 / 7358 by level at z = 15), 25.6 GiB. The 50-step test at a_start underestimated the late step cost by ~10x; the gate passed on its own terms and the actual total (prep 0.41 + run 0.69 = 1.10 h) is still < 1.5 h.
* Force-resolution run (same ICs, one dynamic level fewer; finest cell 0.244 kpc/h): 409 steps, 650 s, 13.2 GiB.
* GPU time overall: target scan 5.3 min, infall ~1 min, S6 layout tests ~5 min, preparation 24.5 min, cost test 1 min, primary run 41.7 min, force-resolution run 11.3 min = **~1.5 GPU-h**.

## 6. Analysis (`analyze13c.py, halo13c.py, extra13c.py`; centre = shrinking sphere of the main FoF group (tier 0, b = 0.2 d_0); R_200 = 200 x mean matter density, first outward crossing, all particles)

### 6.1 Collapse and mass history (`P13c_mass_history.png`)
| z | M_FoF [Msun] | M_200m [Msun] | R_200 [comoving kpc/h] | N_200 | density in the half-mass radius of the finder patch / rho_m |
|---|---|---|---|---|---|
| 30 | 8.0e4 | 2.6e4 | 0.63 | 1.8e3 | 5.9 |
| 25 | 3.8e5 | 9.1e4 | 0.95 | 6.2e3 | 10.8 |
| 20 | 8.5e5 | 2.5e5 | 1.34 | 1.7e4 | 44 |
| 18 | 1.04e6 | 5.4e5 | 1.72 | 3.7e4 | 119 |
| 17 | 1.16e6 | 7.7e5 | 1.93 | 5.2e4 | 202 |
| 16 | 1.55e6 | 9.3e5 | 2.06 | 6.3e4 | 394 |
| 15 | 1.46e6 | 1.46e6 | 2.39 | 9.9e4 | 563 |

* **Collapse redshift.** The finder patch (72 264 tier-0 particles within R_p of q_c, 7.2e5 Msun/h) reaches a mean density of 178 rho_m inside its half-mass radius at **z = 17.24** (17.14 in the lower-resolution run). The FoF group first has >= 1e5 / 5e5 / 1.07e6 Msun at z = 29 / 23 / 17; M_200m first exceeds 1e5 / 5e5 / 1.07e6 Msun at z = 24 / 18 / 15.
* M_FoF is non-monotonic (3.6e5 at z = 22 against 5.3e5 at z = 23; 1.55e6 at z = 16 against 1.46e6 at z = 15): FoF at b = 0.2 percolates and de-percolates with infalling clumps. The two force-resolution runs give M_200m within 6 % at all z <= 30 except z = 22 (13 %), but M_FoF(15) of 1.77e6 against 1.46e6.
* **Not a smooth NFW-like growth**: the density-peak object is accreting material from filaments throughout (projection: an elongated, filamentary over-density, `P13c_density_projection.png`).

### 6.2 Profile and slope (`P13c_profile_slope.png`, `P13c_convergence.png`, z = 15)
* rho(r) r^2 rises from 45 (r = 0.3 kpc/h) to 95 (1.3 kpc/h) and falls beyond 1.7 kpc/h: no single power law; local slope (-dln rho/dln r) 1.4-1.9 for 0.2-0.7 kpc/h, ~1 only in a few noisy inner bins, 3-4 near R_200, 0.3-0.5 at 4 kpc/h (a neighbouring clump).
* **Power et al. (2003) radius** (kappa >= 0.6, with the actual N(<r) and rho_crit(z)): 0.078 kpc/h = 0.033 R_200 at z = 15 (0.106 kpc/h = 0.17 R_200 at z = 30; 0.074 kpc/h at z = 17). It is *smaller than the finest AMR cell* (0.122 kpc/h), so the force resolution, not the particle number, limits the profile: the usable inner radius is >= ~2.5 cells = 0.31 kpc/h = 0.13 R_200.
* **Force-resolution test** (NDYN 2 against 1, same ICs): the density profiles agree to <= 12 % for 0.40 kpc/h <= r <= 0.7 R_200 (ratios 0.90-1.05 for 0.46-1.65 kpc/h), the coarser run being 0.84 / 0.60 / 0.45 / 0.33 / 0.18 of the finer one at r = 0.36 / 0.28 / 0.21 / 0.10 / 0.077 kpc/h, i.e. **the inner profile is not converged below 0.40 kpc/h = 0.17 R_200 (3.3 cells of the finer run)**. Inside that radius the finer run is still rising towards the centre and I cannot say where it would converge (a run with one more level was not made).
* **Converged slope: 1.43 (NDYN 2) and 1.45 (NDYN 1) over 0.17 R_200 <= r <= 0.5 R_200**; 0.5-1 R_200: 2.9 and 2.4 (outer-halo state differs). No inner (r < 0.17 R_200) slope is claimed; r^-1 (NFW) and r^-1.5 (Moore) cannot be distinguished or excluded.
* **Fits** (r_conv to R_200): NFW c = 1.7 (chi2/dof = 2032/25), Einasto alpha = 0.24, c = 1.7 (2053/24; alpha fixed to 0.17: c = 1.3, 2133/25). **These are not acceptable fits and no concentration is claimed**: the halo is not relaxed.

### 6.3 State and shape
b/a = 0.55 / 0.51 / 0.50 and c/a = 0.53 / 0.43 / 0.28 within 0.3 / 0.5 / 1.0 R_200 (triaxiality 0.97 / 0.91 / 0.81, prolate); major axis (0.36, 0.39, 0.85) at R_200. Centre offset (shrinking-sphere centre against centre of mass within R_200) = 0.10 R_200. Neighbours at z = 15 (FoF >= 500 particles): 1.4e5 Msun at 4.9 kpc/h, 1.0e5 at 5.4 kpc/h and several 1e4 Msun groups at 5-7 kpc/h, i.e. 2-3 R_200: the surroundings are clumpy, the object is accreting and not relaxed.

### 6.4 Environment
Mean overdensity (all particles) within 3 / 5 / 10 R_200 at z = 15: 14.9 / 5.3 / 2.0. IC displacement-gradient eigenvalues (z_start frame; multiply by 11.6 for z = 15) in Lagrangian spheres of 2 / 3 / 5 / 8 R_L: (0.076, 0.027, -0.003), (0.063, 0.017, -0.014), (0.053, 0.009, -0.025), (0.051, 0.005, -0.024): a strongly anisotropic tide with one dominant collapsing axis (0.88 at z = 15 in the 2 R_L sphere), the halo sits at a filament-sheet junction. Finder: delta_R = 24.8, T_R eigenvalues (15.3, 7.0, 2.5), delta-bar(<5 R_p) = 4.85, (<20 R_p) = 6.25 (D=1), nearest larger patch 14.7 kpc/h (1.7e6 Msun) at 79 kpc/h Lagrangian. The patch itself is +1.7 sigma at 2 Mpc, so this is a halo in an overdense ~Mpc region (y(40 R_L) = 0.30 < 0.4).

### 6.5 Contamination (`P13c_contamination.png`)
Zero tier >= 1 particles within 3 R_200 at all seven outputs, and the R_200 sphere contains tier-0 particles only (N_200 = 98 827). The nearest coarse particle approaches from 49 R_200 (z = 30) to 6.8 R_200 (16.3 kpc/h, z = 15) because the halo grows and tier 1 begins at 45 kpc/h Lagrangian. Marginal for any later z_end.

### 6.6 Finder predictions against the simulation (reported, not gated)
| | finder | simulation |
|---|---|---|
| mass | M_p = 1.07e6 Msun (R_p = 12.6 kpc/h, barrier 0.8); predicted region 1.84e6 | M_200m(15) = 1.46e6 (1.37 M_p, 0.80 of the region mass); M_FoF(15) = 1.46e6; M_200m first >= M_p at z = 15.0 |
| collapse | z_c = 16.30 (15.1-16.5 over growth tables) | half-mass density of the patch = 178 rho_m at z = 17.24 (17.14 at NDYN 1); M_200m = M_p at z = 15 |
| Lagrangian region (`P13c_lagrangian_region.png`) | 1941 cells, p99 \|q\| 27.2 kpc/h, semi-axes 27.0 : 13.7 : 9.8, centre offset (3.0, -0.3, -1.0) kpc/h | R_200 members: 1543 cells (cells with >= 50 % of their lattice points in the halo), p99 22.0, semi-axes 18.6 : 14.7 : 11.1, offset (2.3, 0.0, -1.0); **recall 0.88 (cells) / 0.87 (particles), precision 0.70, Jaccard 0.64**, volume ratio 1.26; all R_200 members lie within 25.2 kpc/h, inside R_f = 45.4 |

The finder's mass and region are right to ~30 %, the orientation of the infall region matches (same elongation, same centre shift); the collapse redshift is late by ~1 redshift unit relative to the patch definition used here (the finder's own z_c is for the third-axis freeze of the ellipsoid with b = 0.8, the simulated one the spherical 178 criterion on the half-mass radius, so they are not strictly the same event). The external tide mattered for the region (p99 17.9 against 27.2).

## 7. What is and is not converged
* **Converged / robust (to the extent a single mass resolution can show):** M_200m and R_200 (two force resolutions agree to 2 % at z = 15, within 6 % earlier except z = 22); contamination (zero); the Lagrangian region and its recovery by the finder; the profile for 0.17 R_200 <= r <= 0.7 R_200 (agreement 12 % between two force resolutions).
* **Not converged:** the profile inside 0.17 R_200 (0.40 comoving kpc/h): it depends on the finest AMR cell by factors 2-6 down to 0.08 kpc/h, although the particle-count criterion of Power et al. would allow 0.078; therefore **no inner slope, no cusp statement, and no concentration**. No second *mass* resolution exists (14.8 Msun is the only particle mass); the particle-number criterion is the only evidence for convergence in mass, and it is not checked by a run.
* **The halo is not relaxed** at z = 15 (formed 1-2 redshift units earlier, still accreting): NFW or Einasto parameters would not be physical.
* z_end = 15 follows the P13b plan; the collapse at z ~ 17 leaves ~2 redshift units, which is not enough to relax; a longer run would need z_end ~ 10 (table valid to z ~ 10, D_max = 0.105).

## 8. Problems and caveats
1. C1(b) fails as predicted (1.0e-2). The frame still holds (2.4e-3 R_T) and no zero-mean option was used.
2. The cost test underestimated the run (0.78 s/step at a_start against 7-10 s/step late) because the dynamic levels were not populated yet; the gate decision was right on its stated basis, but the primary run cost 0.69 h against the 0.13 h projected for its steps; a gate measured at collapse would be safer.
3. r_tau: first crossing vs last crossing, see section 2 (documented deviation).
4. The finder's growth law is the single D_eff(k = 203 h/Mpc); candidate z_c depends on it at the 1-unit level.
5. The selected target is an object in a +1.7 sigma (2 Mpc) patch; ranks 2-5 are in more overdense surroundings. Only one halo was simulated.
6. The FoF mass jumps (percolation) by 10-30 % between nearby redshifts; M_200m is the more stable measure.
7. The main-halo centre is a shrinking sphere of a FoF group on tier 0, and the SO radius is defined with respect to 200 mean matter densities (200 x critical differs by < 1 % at z = 15: M200c = 1.457e6).
8. Nothing was pushed. No library code or test was touched.
