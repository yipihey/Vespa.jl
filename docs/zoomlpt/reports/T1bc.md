# ZoomLPT WP-E: T1b (LPT outside) and T1c (pancake)

Code: `scripts/t1/{t1b.jl,t1c.jl,t1bc_lib.jl}`; data `T1b_*.csv`, `T1c_*.csv`; figure `T1bc_profile.png` (edge-force profile |Δg|(s) for every run, start and end).
Common setup: N_p = 64, L = 64 h, h = 1, Ωm = 0.31, a = 0.02 -> 1, 160 geometric steps, R_N = 0.25 L = 16, t = 4h, l_max = 24, parent-coordinate zoom (`frame_mode = :parent`), matched kernel.
Parent ICs: `parent_ics` (2LPT) for the parent AND the zoom's zone N (`zone_subset`: unwrapped about q_c, bit-identical to the parent except for box shifts). Table: `generate_table` (3LPT, unfiltered, N_t = 16, D in [0.02, 1],
R_out = 0.44 L, t_out = 0.05 L, PCS mesh_factor 2, image correction on). LPT zooms add the images of N∪S each step (`ns_images`), see T1a addendum.
Oracle rows use `far_method = :mesh`. Δ is zoom minus parent per particle; all in units of rms Ψ_N (Δx) or rms g_N (Δg); rms Ψ_N(end) = 0.144.

## T1b (linear Gaussian field, σ_δ = 0.04, k_c = 0.5 k_Nyq as T1a). Frozen: max Δx <= 1e-3, rms Δx <= 1e-4, max Δg <= 1e-3 (checked at the end; the maximum over the run is the same)
| w/L | run | Δg start | max Δx end | rms Δx end | max Δg end | verdict |
|---|---|---|---|---|---|---|
| 0.16 | oracle | 4.6e-5 | 1.8e-5 | 3.5e-6 | 4.3e-5 | PASS |
| 0.16 | **LPT** | 5.5e-3 | **3.9e-2** | 8.2e-3 | **7.5e-2** | **FAIL** (x39 / x82 / x75) |
| 0.16 | LPT without the N∪S image term | 7.6e-2 | 9.3e-2 | 5.0e-2 | 0.13 | FAIL |
| 0.12 | oracle | 1.1e-4 | 4.0e-5 | 7.0e-6 | 9.7e-5 | PASS (Δg start 1.1e-4 is the T1a gap floor) |
| 0.12 | **LPT** | 6.4e-3 | **3.9e-2** | 8.2e-3 | **7.5e-2** | **FAIL** |
| 0.12 | LPT without N∪S images | 4.5e-2 | 6.8e-2 | 3.1e-2 | 0.10 | FAIL |

LPT excess over the oracle (= the LPT-outside error in this PM comparison) is therefore 4e-2 in Δx and 7e-2 in Δg: the LPT zoom does NOT meet T1b. The result is independent of w (0.12 vs 0.16).
Smoother fields (P cutoff k_c = 0.25 / 0.125 k_Nyq, w = 0.16 L): LPT Δg start 4.4e-3 / 3.7e-3; max Δx end 2.5e-2 / 1.4e-2; max Δg end 5.0e-2 / 3.3e-2 (oracle stays 3e-5..1.4e-4): improves, but far from 1e-3.

**Diagnosis (measured pieces).**
1. Δg at the start is a UNIFORM 2.05e-3 (rms, constant in s) + ~3e-3 max: far-field table (exact 1/r, PCS mesh, coarse images) vs the PM parent's mesh force, see T1a addendum (window on the lowest modes ~ (kh)^2/6, cubic anisotropy).
   An oracle that feeds the generator PARENT positions instead (S from the parent, exact far field + N∪S images) has start 4.6e-3 and end Δx 2.7e-3 / Δg 3.6e-3 (T1a addendum): the far-field representation alone costs ~3e-3.
2. The growth from 5e-3 (start) to 7.5e-2 (end) is the S-zone trajectories: with the same exact far field, parent S positions give end Δx 2.7e-3 but LPT S positions give 3.9e-2. The S elements follow exact-growth LPT, while the parent
   PM grows modes with kh ~ 1 (the field has power to 0.5 k_Nyq) more slowly (CIC window ~ 0.7 at kh = 1.5). The error shrinks with the cutoff k_c (3.9e-2 -> 2.5e-2 -> 1.4e-2) but less than (kh)^2 would suggest, so the far-field/dipole piece (1.) also contributes.
   Not isolated further (no run with S from LPT and far field from the parent, or vice versa, at fixed everything else).
3. Consequence for the method: against a PM parent the LPT outside is limited by the PM's own scale-dependent growth error, which is O(1) for the grid-scale modes. T1b at 1e-3 is only meaningful for a field with negligible power at kh >~ 0.5, or with the S/F zones filtered to
   the modes the PM resolves (the D-filter decision), or against a parent at much higher resolution. This is the finding to carry into T2a.

## T1c (plane-wave pancake). Frozen: oracle AND LPT within max Δx <= 1e-3 of the maximum pancake displacement; no particle within 2 cells of the N/S boundary worse than 3x the interior median
Setup: δ = A cos(2π·2 x/L), A = 0.9 (D_cross = 1/A, end at D = 1 = 0.9 D_cross), max displacement ψ_max = A L/(4π) = 4.58 h. Two wavelengths per box; zone centre midway between the two sheets (q_c,x = L/4), so both caustic planes are tangent to the N sphere.
w = 0.16 L. Mesh N = 78 (kernel M = 4N), 160 steps. A first attempt with ONE wavelength and the sheet 0.9 R_N from the centre failed in the table generator: the collapsing far material enters |x - x_c| < 11 < R_N, so the interior multipole expansion is
invalid (R_zero = 11.0 < R_proj = 11.2). That configuration is outside the method's domain (a D-region criterion must keep R_N + w beyond the flow into the sheet); it is not a bug of the zoom.

| run | max Δx / ψ_max | max Δg / rms g | edge (s in [R_N-2h, R_N)) max / interior median of Δx | edge particles > 3x median | verdict |
|---|---|---|---|---|---|
| oracle | 2.0e-4 | 1.0e-3 | 1.8 (median 5.1e-4 h) | 0 of 5720 | PASS |
| LPT | 2.0e-2 | 9.0e-2 | 5.6 (median 1.7e-2 h) | 1168 of 5720 | FAIL (x20; error is global, the edge is only 3.4x worse than the already large interior) |

The oracle shows the machinery is sound through 0.9 D_cross (edge not special). The LPT outside error (2e-2 of ψ_max) is the same mechanism as T1b plus the nonlinear sheet: S material follows Zel'dovich trajectories (exact for the plane wave) while the PM
parent compresses the sheet with its resolution-limited force (0.15 cell near crossing, T0 numbers).

## Open issues
- T1b/T1c LPT fail by 1-2 orders; the principal suspect is the PM-vs-exact growth of resolved scales plus a ~3e-3 far-field representation floor. Next experiment: LPT-S + parent far field, parent-S + table far field, and a filtered (k_c) outside with a parent that has the same filter.
- The N∪S image term depends on the actual N-body positions; it is computed per step in the driver, not in the table.

# Addendum: isolating the LPT failure (H1: PM growth deficit, H2: far force through FD/CIC)
Scripts `scripts/t1/{e_growth.jl,e_h2.jl,t1b_iso.jl}`; data `T1bc_growth_spectrum.csv`, `T1b_iso.csv`, `T1c_iso.csv`. Same setup (N_p = 64, w = 0.16 L, 160 steps, T1b field).
New options: `ZoomRun(s_source=:lpt|:oracle, far_source=:table|:oracle, far_on_mesh, deconvolve)`; `PMSim(post!)`; `matched_green_octant(h, M; deconv)` (matched kernel built from the CIC-deconvolved spectral operator).

## Swap tests (end values; Δx in rms Ψ_N, Δg in rms g_N; bounds 1e-3 / 1e-4 (rms Δx) / 1e-3)
| zone S | far field | start Δg | max Δx | rms Δx | max Δg |
|---|---|---|---|---|---|
| parent | parent (mesh) | 4.6e-5 | 1.8e-5 | 3.5e-6 | 4.3e-5 |
| parent | LPT table (+N∪S images) | 5.5e-3 | 3.5e-3 | 2.4e-3 | 5.0e-3 |
| LPT | parent (mesh) | 4.6e-5 | 4.0e-2 | 8.2e-3 | 7.7e-2 |
| LPT | LPT table | 5.5e-3 | 3.9e-2 | 8.2e-3 | 7.5e-2 |

**The zone-S LPT trajectories cause the end error (4e-2); the table far field alone costs 3.5e-3 in Δx / 5e-3 in Δg (the 5.5e-3 at the start is entirely the table).** The two errors are not additive in Δx (LPT-S dominates).

## H1: PM growth deficit spectrum (parent alone, linear field, 160 steps; R(k) = <Re conj(Ψ_exact) d_PM>/<|Ψ_exact|²>, exact = 3LPT at D = 1; `T1bc_growth_spectrum.csv`)
| shell k h | power fraction | PM / exact | PM(deconv) / exact |
|---|---|---|---|
| 0.098 | 0.50 | 0.9946 | 0.9996 |
| 0.196 | 0.24 | 0.9848 | 0.9979 |
| 0.295 | 0.080 | 0.9627 | 0.9924 |
| 0.393 | 0.056 | 0.9440 | 0.9910 |
| 0.589 | 0.021 | 0.867 | 0.972 |
| 0.785 | 0.011 | 0.783 | 0.950 |
| 0.982 | 0.0061 | 0.678 | 0.912 |
| 1.571 | 0.0013 | 0.379 | 0.720 |
Power-weighted rms growth deficit: 9.7 % (plain), 4.1 % (deconvolved). **H1 holds**: the PM deficit is far larger than (kh)^2/6 of the force (the force deficit integrates into the displacement; 0.5 % already at the box mode, 5 % at kh = 0.4, 22 % at 0.8). Deconvolution removes ~60 % of it
but leaves 3-9 % at kh = 0.6-1 (4th-order FD gradient, aliasing, time stepping).

## H2: far force through FD + CIC (`far_on_mesh`: Σ a_lm R_lm added to the node potential before the gradient)
Start Δg: oracle 4.63e-5 -> 4.29e-5; LPT 5.50e-3 -> 5.53e-3; LPT S + oracle far 4.63e-5 -> 4.29e-5; parent S + table far 5.50e-3 -> 5.53e-3. **H2 refuted**: applying the far field analytically or through the mesh operators makes no difference; the 5.5e-3 is in the table
potential itself (exact 1/r + PCS remainder + coarse images vs the parent's CIC-smoothed mesh potential; the uniform 2e-3 is the box-mode window, it is a property of the source smoothing, not of the force operators).
A PM-consistent table would CIC-deposit the F elements on the parent-resolution mesh and solve with the parent's spectral operator (the `:mesh` oracle recipe) at each Chebyshev node; WP-D noted this makes a_lm(D) only C^0.

## Deconvolution in BOTH parent and zoom (matched kernel from the same deconvolved operator)
| T1b | start Δg | max Δx | rms Δx | max Δg | verdict |
|---|---|---|---|---|---|
| oracle | 2.5e-4 | 9.5e-5 | 1.8e-5 | 7.5e-5 | start Δg FAIL (2.5e-4), rest PASS (pair force ringing, T0) |
| LPT | 5.6e-3 | 1.9e-2 | 3.7e-3 | 4.0e-2 | FAIL |
| LPT S + oracle far | 2.5e-4 | 1.9e-2 | 3.1e-3 | 3.8e-2 | FAIL |
| parent S + table far | 5.6e-3 | 3.2e-3 | 2.3e-3 | 3.4e-3 | FAIL |
| LPT + far_on_mesh | 5.6e-3 | 1.9e-2 | 3.7e-3 | 4.0e-2 | FAIL |

| T1c (deconv) | max Δx / ψ_max | max Δg / rms g | edge max / interior median | edge > 3x median | verdict |
|---|---|---|---|---|---|
| oracle | 2.1e-4 | 9.1e-4 | 1.9 | 0 of 5720 | PASS |
| LPT | 2.0e-2 | 0.13 | 6.0 | 1288 of 5720 | FAIL |

Deconvolution halves the LPT error in T1b (Δx 3.9e-2 -> 1.9e-2, Δg 7.5e-2 -> 4.0e-2), matching the halving of the growth deficit (9.7 % -> 4.1 %), but T1c is unchanged (2.0e-2) and nothing reaches the bounds.

## Verdict
**T1b/T1c do NOT pass in any tested configuration** (deconvolution, mesh far field). Cause: the zone-S LPT trajectories (exact growth) vs a PM parent whose growth is 5-35 % low at kh = 0.4-1 for this field (H1), plus a ~5e-3 table-far-field floor (a table-vs-PM potential mismatch, not H2).
What would make the comparison meaningful: a field without power at kh >~ 0.3, an outside filtered to scales the PM resolves (D-filter), or a parent with a higher-order/finer solver than the zoom's own mesh (the zoom's N zone is PM-limited identically, so only the S/F LPT is exposed to the deficit).

# Addendum 2: F-only decomposition and the PM-HA operator
Scripts `scripts/t1/{e_fonly.jl,e_ha.jl,e_growth.jl}` (e_growth: `BAND=1 SIG=.. OM=.. NSTEPS=..`). PM-HA = `PMSim(operator = :pcs_spectral)`: PCS assignment and interpolation, Green's function divided by W_PCS(k)² = Π sinc⁸(k_i h/2),
spectral force ĝ_j = i k_j W⁻² ρ̂/k² (3 inverse FFTs, odd derivative zeroed at the Nyquist planes), **no aliasing sum** (none). Isolated mode: the three force kernels are the inverse FFTs of the same ĝ_j/ρ̂ on an M³ periodic grid
(M = 8N) minus the linear background term x_j/(3V_M), Hockney-convolved (`IsolatedSpectral`).

## 1. F-only decomposition at a_start (N_p = 64, w = 0.16 L, 1500 random zone-N targets; source = zone-F particles with weight 1 − W_S at the 2LPT parent-IC positions, minus the uniform profile 1 − W_S; units rms g_N = 3.75e-3)
(a) parent periodic PM operator (CIC deposit of F, profile subtracted on the nodes, mean 2e-7, solve, FD4, CIC interpolation); (b) the generator table far field (l >= 1, 3LPT, no N∪S image term: F-only);
(c) exact: Ewald sum of the F point charges (k = 0 dropped) + the periodic analytic ball W_S (iso ball + Q_b (Ewald point − iso point), exact because the image balls are exterior to the targets). The F-only force itself is 0.32 rms g_N.

| pair | max Δ | rms Δ |
|---|---|---|
| (a) − (c) PM vs exact | 2.4e-3 | 5.1e-4 |
| (b) − (c) table vs exact | 4.2e-3 | 1.4e-3 |
| (a) − (b) PM vs table | 2.5e-3 | 1.1e-3 |

Per-l force contribution at r = R_N (least-squares fit of −∇ΣbR to the difference, units rms g_N): (a)−(c): l = 4: 1.3e-3, l = 8: 1.6e-3, l = 10: 5e-4, l = 6: 2.7e-4, l = 1, 2, 3, 5, 7: <= 1.3e-4; beyond l = 10: 1.2e-4.
(b)−(c): l = 4: 3.7e-3, l = 6: 7.9e-4, l = 1: 7.0e-4, others <= 3.4e-4.
**The Newton's-theorem argument is not borne out as O((h/w)^4)**: the parent PM departs from exact Newton by 2.4e-3 rms g_N (0.8 % of the F-only force), almost entirely in the CUBIC harmonics l = 4 and l = 8 (even, 4-fold symmetric), with l = 8 as large as l = 4,
i.e. not geometrically convergent. That is mesh-scale anisotropy (CIC window, FD4, spectral-kernel ringing) of the nearest F sources (w = 10 cells), not a smooth (h/w)^4 term; the monopole/dipole/isotropic-quadrupole parts are fine (l = 1, 2, 3: <= 1e-4).
The table has its own error against Ewald, also in l = 4 (3.7e-3), larger than WP-D's 7e-5 (different geometry and normalisation; the l = 4 term is where the coarse image mesh (48) and the PCS remainder meshes act). Net: the 5.5e-3 start Δg = this F-only mismatch (2.5e-3) + the N∪S image term and its mesh (the rest).

## 2. PM-HA checks (`e_ha.jl`, `test_pm.jl`, 63 tests in the PM file)
- Pair force isolated-matched vs periodic: **<= 5e-14** (units 1/(4π max(s,1)²)) at s = 0..6 cells for the same M; a different periodic box (192 vs M = 128) gives 9e-5 (s = 0.1) .. 2.8e-3 (s = 6): the W⁻²-amplified grid-scale ringing tails are not smooth, so box-image mismatch is 30x worse than for CIC (1e-4). The absolute pair force is noisy (1.58 x Newton at s = 3): this operator is for smooth fields only.
- Momentum conservation: |Σ V g|/Σ V|g| = 1e-16 (periodic), 1e-14 (isolated): conserved to round-off (PCS pairing symmetric, kernel odd).
- Linear growth of a single kh = 0.59 mode (321 steps): CIC+FD4 0.8866, PM-HA 1.00054.

## 3. Growth-deficit spectrum (T1b′ PRECONDITION: |ratio − 1| <= 1e-4 for every populated shell, a = 0.02 -> 1; parent alone, 2LPT ICs, ratio to exact D-time 3LPT)
Unfiltered T1b field (σ_δ = 0.04, 160 steps): PM-HA 1.00054 (shells kh = 0.1-0.3), 1.0007 (0.59), 1.0010 (0.79), 1.0017 (0.98), 1.0053 (1.57), 0.99 (2.36), 0.70 (3.04); power-weighted rms deficit 0.29 % (plain CIC+FD4 9.7 %, deconvolved 4.1 %).
Band-limited field (P = 0 for kh > 0.3, same k^-2 exp(-(k/k_c)^2) otherwise), ratio − 1 on the populated shells 1-3 (kh = 0.098, 0.196, 0.295 all equal to 3 digits):

| σ_δ(a=1) | Ω_m | steps | shells 1-3 | verdict (1e-4) |
|---|---|---|---|---|
| 0.04 (frozen T1b field) | 0.31 | 160 / 640 | +1.91e-3 / +2.04e-3 | **FAIL** |
| 0.04 | 1.0 (EdS) | 320 | +2.0e-3 | FAIL |
| 0.01 | 1.0 | 80 / 1280 | −3.0e-4 / +4.8e-4 | FAIL |
| 0.004 | 0.31 | 640 | +1.8e-4 | FAIL |
| 0.002 | 0.31 | 640 | +8.7e-5 | pass |
| 0.001 | 1.0 | 320 | ~ 1e-6 | pass |
Shells 4-8 (kh 0.39-0.79, populated only by mode coupling, power fraction <= 2e-6): ratio −1 = +3e-3, −5e-3, −2.4e-2, ... at every amplitude (a 1e-3 amplitude component; the frozen wording "every populated shell" would need a power threshold).

**Reading.** The PM-HA operator itself reproduces linear growth to ~1e-6 (σ = 0.001) and is independent of Ω_m and of the step count (>= 160): the excess is ∝ σ_δ (≈ 0.043 σ_δ), steps-independent, identical in EdS (where D-time nLPT is exact) — i.e. a first-order-in-amplitude
(second-order-in-displacement) discrepancy between the PM-HA evolution and the nLPT reference on the shells that carry the field, 2e-3 at the frozen amplitude. Its origin is NOT identified (candidates: the 2LPT initial conditions at a = 0.02, PCS/deposit nonlinearity at the lattice
scale, or the nLPT reference itself); the time-step error is excluded. **The precondition FAILS at the frozen σ_δ = 0.04 (1.9e-3 vs 1e-4), and passes only for σ_δ <~ 0.002.**
Per the frozen protocol, **T1b′/T1c′ are not run.** (Not run either: an oracle zoom with PM-HA needs a force-form far field — the `:mesh` oracle is potential-based.)
