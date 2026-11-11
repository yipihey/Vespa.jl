# ZoomLPT WP-E: T1a (machinery, oracle zoom, linear field)

Code: `lib/ZoomLPT/src/zoom.jl`, kernel in `src/pm_mesh.jl`; tests `test/test_zoom.jl` (25), `test/test_pm.jl` (58 incl. kernel matching);
measurement `scripts/t1/t1a.jl` (N_p = 64) -> `T1a_steps.csv`, `T1a_components.csv`, `T1a_profile.csv`, `T1a_profile.png`.

## Setup
Box L = 64 h (h = 1), Omega_m = 0.31, Gaussian field P(k) ~ k^-2 exp(-(k/k_c)^2), k_c = 0.5 k_Nyq, rms delta_lin(a=1) per cell = 0.04
(rms Psi_N = 0.144 h at a = 1, rms g_N = 0.142), Zel'dovich ICs on the half-cell-offset lattice at a = 0.02, geometric steps in a to 1.
Parent: periodic PMSim (spectral -1/k^2). Zoom: isolated PMSim in the frame, spectral_matched kernel, mesh nodes aligned to the parent nodes,
R_N = 0.25 L = 16, w = 0.12 L, R_S = 23.7, taper t = 4 h, l_max = 24, oracle mode (S deposit and far field from the parent snapshot of the same step),
frame x_c = q_N + D psi_N (1LPT centre of mass of zone N). Zone N: 17.4k particles. Delta = zoom - parent, particle by particle.

## Result vs the frozen criteria (max |dx|/rms Psi_N <= 1e-4, max |dg|/rms g_N <= 1e-4, at a_start and end)
| steps | dx start | dg start | dx end | rms dx end | dg end |
|---|---|---|---|---|---|
| 40 | 0 | 1.12e-4 | 4.96e-4 | 4.5e-4 | 2.48e-4 |
| 80 | 0 | 1.12e-4 | 1.39e-4 | 1.1e-4 | 1.25e-4 |
| 160 | 0 | 1.12e-4 | 5.8e-5 | 2.9e-5 | 9.9e-5 |
| 320 | 0 | 1.12e-4 | 3.9e-5 | 9.9e-6 | 9.4e-5 |

- **dx (end): PASS only for >= ~100 steps** (160 steps: 5.8e-5; 40 steps: 5e-4 FAIL). Step dependence is ~ steps^-2 until the force floor: time discretisation
  (the zoom integrates x' with the analytic LPT frame, the parent's bulk motion is its own leapfrog; hypothesis, not isolated further).
- **dg (a_start): FAIL, marginally: 1.12e-4** for the spec geometry (w = 0.12 L); independent of the number of steps.
- **dg (end): PASS marginally at >= 160 steps (9.9e-5)**; it sits on the same ~1e-4 floor.
- With w = 0.16 L: dg start 4.9e-5, end 4.6e-5, dx end 4.2e-5 at 160 steps -> **all PASS**; w = 0.20 L: 2.2e-5 / 3.6e-5 / 3.4e-5.
  (The criteria were not changed; the shell width is a free design parameter, and the ADR itself lists it as pending.)

## Edge-force profile |dg|(s) across zone N (`T1a_profile.png`, 160 steps)
Interior (s < 8): <= 1e-6 (start), 1e-5 (end). Rises geometrically toward the edge: max 1.4e-5 at s=11-12, 7.2e-5 at 14-15, 1.1e-4 at 15-16 (start). Only the outer
~2 cells of zone N carry the floor. This is the geometric convergence (R_N,E / d_min ~ 0.75) of the far-field series plus mesh-scale content.

## Component breakdown (160 steps; `T1a_components.csv`; dg start / dx end / dg end)
| case | dg start | dx end | dg end |
|---|---|---|---|
| baseline | 1.1e-4 | 5.8e-5 | 9.9e-5 |
| kernel :sampled (unmatched) | 1.2e-2 | 1.8e-2 | 2.4e-2 |
| kernel M = 4N instead of 8N | 1.1e-4 | 5.8e-5 | 9.9e-5 |
| l_max 12 / 16 / 32 | 1.2e-3 / 2.8e-4 / 1.2e-4 | 1.1e-3 / 1.6e-4 / 5.8e-5 | 1.2e-3 / 1.7e-4 / 1.0e-4 |
| taper t = 2h / 6h | 6.6e-4 / 1.0e-4 | 2.0e-4 / 5.7e-5 | 1.2e-4 / 1.0e-4 |
| w = 0.16 L / 0.20 L | 4.9e-5 / 2.2e-5 | 4.2e-5 / 3.4e-5 | 4.6e-5 / 3.6e-5 |
| dipole (l=1) dropped | 0.38 | 0.47 | 0.57 |
| far = inner direct sum + periodic remainder, R_out = 0.5 L | 1.14 | 0.35 | 0.27 |
| same, R_out = 0.4 L | 0.12 | 0.13 | 0.16 |
| mesh not aligned to the parent mesh (fixed in the frame) | 0.22 | 0.35 | 0.49 |

Reading:
1. **Kernel matching is essential**: the sampled -1/(4 pi r) kernel is 100x worse (1.2e-2). The matched kernel reproduces the periodic pair force to 3e-14 (same M) / <1e-4 (different box) at all separations incl. < 2 cells.
2. **l_max >= 20-24** suffices; 12 and 16 are visibly limited by the series; 32 gains nothing (floor elsewhere).
3. **The floor (~1e-4, edge particles) is set by the geometry gap**, d_min - R_N,E (w): w = 0.08/0.12/0.16/0.20 L -> 2e-3 / 1.1e-4 / 4.9e-5 / 2.2e-5 (N_p = 64). Not by l_max, projection radius (0.5-3 h), kernel grid M, or taper width >= 4h.
   Interpretation: mesh-scale (ringing of the spectral kernel, CIC lattice noise) content of the F sources just outside S is not harmonic-expandable at low l; it decays with distance from the S/F interface.
4. **Taper 2h is too sharp** (6.6e-4 at start); 4h and 6h are equal.
5. **The far field must be consistent with the PARENT'S MESH, and must include the periodic images of the compact inner set.** `far_method = :mesh` (periodic parent potential minus the isolated
   matched-kernel potential of N+S, minus the analytic taper profile, projected on a sphere) does this exactly. The brief-literal construction (inner direct sum to R_out + periodic remainder beyond; implemented as
   `far_coeffs_periodic`) leaves 0.1-1 of rms g: it omits the images of the inner set (cubic l = 4, 6 terms and the dipole D/(3V) of the inner set; measured |a_l| R^l for l = 1, 4, 6 differ from the mesh method by 18 %, 11x, 4x),
   and exact 1/r also differs from the CIC-smoothed parent force by the window factor ~ (k h)^2/6 (~1e-3 of the far force). **Implication for WP-D / T1b:** a table built from exact-1/r direct sums plus a remainder beyond R_out
   will not reach 1e-3 unless (a) the periodic images of the inner set are added and (b) the far sources are passed through the same CIC deposit + matched/periodic mesh solve as the parent. This is a design finding, not a T1a result.
6. The mesh must be phase-aligned to the parent mesh (nodes at k h in the parent frame; origin' = k0 h - x_c(a), re-centred in whole cells): a mesh fixed in x' gives 0.2-0.5 with the mesh-consistent far field
   (this case mostly tests the far-field construction, which assumes aligned nodes; the pure CIC-phase effect for a smooth table far field was not isolated).

## Kernel matching numbers (test_pm.jl)
- Matched kernel (IFFT of -1/k^2 on M^3, minus r^2/(6 V_M) -> sign: G_per = -1/(4 pi r) - r^2/(6V) + C, C = 2.837297/(4 pi M h)): vs -1/(4 pi r), off-axis (all |d_i| >= 3, N = 16):
  M = 4N: 4.3e-5 for r in [4, N/2), 2.5e-3 for r in [N/2, N] (cubic image field, l = 4); M = 16N: 6.3e-6 for r in [4, N]. So **1e-4 out to r = N h needs M >~ 8N** (the spec's M >= 4N gives 1e-4 only to N h/2). ZoomRun defaults to M = 8N.
- **On the lattice axes the spectral kernel deviates from -1/(4 pi r) by +0.11/n relative** (2.7e-2, 1.4e-2, 7e-3 at n = 4, 8, 16): the zone-boundary ringing of the spectral Laplacian, a property of the periodic solver, reproduced (not removed) by matching.
- Pair force, isolated :spectral_matched vs periodic (same h, random orientation/sub-cell phase, background term m r/(3 V_box) added analytically; units 1/(4 pi max(s,1)^2)), max of 12:
  periodic box = M (64): <= 1.0e-14 at s = 0, 0.1, 0.5, 1, 1.5, 2, 3, 4, 6; periodic box 96: 3.5e-6 (0.1), 2.3e-5 (0.5), 1.4e-5 (1), 4.6e-5 (1.5), 4.2e-5 (2), 2.5e-5 (3), 7.9e-5 (4), 7.9e-5 (6) -> **< 1e-4 at all separations**;
  unmatched :sampled: 5e-3 (0.1), 2.1e-2 (0.5), 4.4e-2 (1), 7.1e-2 (1.5), 5.5e-2 (2), 3e-2 (3-6).

## Open issues
- T1a as frozen is met only with enough steps (>= ~100-160) and a shell width w >~ 0.15 L; at the spec w = 0.12 L, a_start misses by 12 %.
- The dx step dependence is attributed to time discretisation, not verified; an exact-frame-momentum kick or a leapfrog-consistent frame could be tried.
- LPT mode is exercised only for plumbing (S elements from the table equal the oracle S at a_start); T1b needs WP-D's table (convention for q/x_c wrapping to be matched).
- `far_coeffs_periodic` duplicates WP-D's remainder; de-duplicate once WP-D's version is known.

# Addendum (2026-11-10, follow-up): parent-coordinate integration and the production far field

## 1. Parent-coordinate integration (new default `frame_mode = :parent`)
Particles stay in parent coordinates, NO fictitious force; the isolated mesh is re-placed each step (nodes on parent nodes, centre = whole-cell-rounded x_c(D(a)));
the far-field expansion centre, the l = 1 term and the taper profile are centred on x_c(D(a)). `frame_mode = :frame` is the old behaviour. Oracle zoom, `far_method = :mesh`, N_p = 64, l_max = 24, t = 4h
(`T1a_modes.csv`; Δ in units of rms Ψ_N / rms g_N; bound 1e-4):

| w/L | steps | parent: Δx end | parent: Δg start / end | frame: Δx end | frame: Δg end |
|---|---|---|---|---|---|
| 0.12 | 40 | 3.87e-5 | 1.12e-4 / 9.2e-5 | 4.96e-4 | 2.5e-4 |
| 0.12 | 80 | 3.87e-5 | 1.12e-4 / 9.3e-5 | 1.39e-4 | 1.25e-4 |
| 0.12 | 160 | 3.87e-5 | 1.12e-4 / 9.3e-5 | 5.8e-5 | 9.9e-5 |
| 0.12 | 320 | 3.87e-5 | 1.12e-4 / 9.3e-5 | 3.9e-5 | 9.4e-5 |
| 0.16 | 40 | 2.03e-5 | 4.9e-5 / 4.4e-5 | 4.9e-4 | 2.0e-4 |
| 0.16 | 80 | 2.03e-5 | 4.9e-5 / 4.4e-5 | 1.3e-4 | 7.3e-5 |
| 0.16 | 160 | 2.03e-5 | 4.9e-5 / 4.5e-5 | 4.2e-5 | 4.6e-5 |
| 0.16 | 320 | 2.03e-5 | 4.9e-5 / 4.5e-5 | 2.1e-5 | 4.4e-5 |

**The steps^-2 dependence of Δx is gone**: in parent coordinates Δx(end) is constant from 40 to 320 steps (3.87e-5 / 2.03e-5); the frame mode converges to the same value only as steps -> infinity.
The hypothesis (analytic x_c + leapfrog-integrated fictitious force do not cancel) is confirmed. Verdict at the frozen bounds: w = 0.16 L PASSES at every step count (40 steps suffice);
w = 0.12 L still fails only Δg(start) = 1.12e-4 (geometry gap, unchanged by the mode). Profile: `T1a_profile_parentmode.png`.

## 2. Far field: `:mesh` (parent-mesh-consistent) vs `generator.jl` (`far_field_core`, exact 1/r direct sum + PCS remainder + image correction)
`far_method = :generator` calls the production function (`far_field_core`, factored out of `far_field`; WP-D's tests unchanged, 70/70) on the PARENT positions of the zone-F particles each step.
(`T1a_farmethod.csv`, 160 steps, parent mode):

| w/L | far field | Δg start | Δx end | Δg end |
|---|---|---|---|---|
| 0.12 | :mesh | 1.1e-4 | 3.9e-5 | 9.3e-5 |
| 0.12 | generator as is | 5.2e-2 | 5.8e-2 | 7.0e-2 |
| 0.12 | generator + images of N∪S | 4.6e-3 | 2.7e-3 | 3.6e-3 |
| 0.12 | same, mesh_factor 3, image mesh 64 | 1.6e-3 | 2.0e-3 | 3.1e-3 |
| 0.16 | :mesh | 4.9e-5 | 2.0e-5 | 4.5e-5 |
| 0.16 | generator as is | 8.0e-2 | 9.1e-2 | 1.08e-1 |
| 0.16 | generator + images of N∪S | 3.4e-3 | 2.2e-3 | 2.8e-3 |

- **The generator as is misses the periodic images of the compact N∪S set** (displaced lattice minus the analytic profile W_S). Its image correction covers only the F-inner set. Measured for l = 1..8 at the projection radius:
  |a_lm(:mesh) - a_lm(generator)| is reproduced to 2-4 % (l = 1: 1.5e-3 of 2.3e-2) by the images of N∪S computed the generator's own way (Φ_per,L - Φ_per,3L of N∪S minus W_S). Adding that term (`ns_images`, now on by default in LPT mode,
  computed each step from the CURRENT N-body + S positions, 48^3 PCS mesh) reduces the error from 5e-2 to 4.6e-3 / 3.4e-3. **This term should go into the table design (ADR): it cannot be a pure function of D because it depends on the N-body particles, only weakly.**
- **Your expectation (isotropic smoothing leaves the harmonic far field unchanged; only (kh)^4 anisotropy remains) is only half confirmed.** After the images the residual is still 1.6-4.6e-3 of rms g, not 1e-4, and it is
  (i) cubic l = 4, 6, 8, 10, 12 content (potential amplitude 1e-5..1e-4 at R_proj, = the (kh)^4-type anisotropy of the PM/kernel plus mesh resolution of the generator's image/remainder meshes: it changes by 3x with mesh_factor 2 -> 3 / image mesh 48 -> 64),
  and (ii) a UNIFORM force error: in the LPT run the start-Δg is the same 2.05e-3 (rms) at every s from 0 to 16 (`T1b_profile_k0.5_w0.16_lpt.csv`), as expected from the window sinc^4(kh/2) ~ 1 - (kh)^2/6 = 1.6e-3 on the
  lowest box mode (kh = 0.098) that carries the bulk (l = 1) force. A compact-kernel smoothing changes multipoles by (h/R)^2 - harmless for l >~ 3 but not at the 1e-4 level for the dipole. (Attribution of the 2e-3 to the window is by magnitude and uniformity, not isolated by an experiment.)
- `far_coeffs_periodic` (exact 1/r inner sum + periodic remainder, no images) is kept only as the cross-check `far_method = :direct`: 1.14 (R_out = 0.5 L) / 0.12 (0.4 L) of rms g, i.e. worse than the generator.

Files: `T1a_modes.csv`, `T1a_farmethod.csv`, `T1a_profile_parentmode_w*.csv`, `T1a_profile_parentmode.png`.
