# ADR-0007: Zooms with exact N-body inside and LPT outside

- **Status:** Accepted (2026-11-11). Decided by T0–T6: hybrid design (nested N-body levels to R_T = 2 R_N, LPT-table isolated BCs beyond). Summary: `docs/zoomlpt/SUMMARY.md`.
- **Date:** 2026-11-10
- **Deciders:** T. Abel
- **Builds on:**
  - ADR-0006 (MultiCode, MusicLib/MUSIC2 with PANPHASIA);
  - BlockAMR (`lib/BlockAMR`: multi-mass particles, `rho_ext`, a topgrid plus level gravity);
  - DiscoDJNative nLPT.
- **Evidence it starts from:**
  - DiscoDJ.jl `studies/eft_shell_crossing/reports/L_zoom_lpt_outside.md`, the outside tide versus buffer on 120 clusters;
  - reports I, K and F §4 (cut rule, sharp-cut LPT failure scale, smooth filters);
  - report J (turnaround limits).

## Context

A conventional zoom (MUSIC, Hahn & Abel 2011) wraps the high-resolution Lagrangian region in nested levels of ever heavier particles. Those are evolved by N-body, contaminate the region, and cost time steps and memory.

Report L shows that, with a Lagrangian buffer of about 10 h⁻¹Mpc around a cluster:
- the outside mass exerts a tide of only 0.1–0.3 % of the target's self-gravity;
- LPT of the cut initial field reproduces that tide to ≤ 0.07 % of the self-gravity.

So the outside does not need N-body; its potential can be precomputed.

PANPHASIA (Jenkins 2013) makes the phases a property of the universe rather than of the grid. The outside and the inside can then be generated independently, at different resolutions and with different transfer functions or filters, and still describe the same realization. That is what makes this design possible.

## Decision: the shape of the method

Three changes to the original sketch (§2 of the task prompt), each with its reason.

### D1. Three zones, not two

A pure interior multipole series for the whole outside fails at the region edge.

- The series φ_ext = Σ a_lm r^l Y_lm converges only for r < d_min, the Eulerian distance from x_c to the nearest outside mass. Region particles sit at r ≈ R_reg ≈ d_min by construction.
- So the series converges like (r/d_min)^l → 1 exactly where the outside tide is largest (report L: 4–8 % of the self-gravity within 10 h⁻¹Mpc).

The zones are defined by Lagrangian distance s = |q − q_c|:

| Zone | Lagrangian extent | Representation | Cost at run time |
|---|---|---|---|
| **N** (N-body) | s < R_N | fine particles, all modes, evolved | the simulation |
| **S** (LPT shell) | R_N ≤ s < R_S | LPT mass elements x(D) = q + Σ Dⁿψₙ(q); **deposited** each step into the region's isolated Poisson source, not evolved | one deposit per step |
| **F** (far field) | s ≥ R_S | interior multipole table a_lm(D), valid for r < R_S − max\|Ψ_rel\| | O((l_max+1)²) per mesh node |

The multipole series is then needed only inside the N-zone. It converges geometrically, with ratio about R_N,Euler / (R_S − Ψ). The shell width w = R_S − R_N trades l_max against mesh volume (decision D-lmax).

The S-zone is sCOLA's buffer (Tassev et al. 2015, not refereed; Leclercq et al. 2020) with the difference that it is not evolved: it is a deterministic LPT source.

### D2. The outside comes from MUSIC2 itself

PANPHASIA's resolution independence supplies the outside.

- **Inside:** one MUSIC2 run with the true transfer function T(k) gives the zone-N fine particles. Unigrid for tests; a nested zoom for a real target.
- **Outside:** a second MUSIC2 run with the same descriptor and T(k)·W(k), where W(k) = exp(−(k/k_c)^n) is the super-Gaussian filter supplied as a tabulated transfer function. Its nested levels are only as fine as k_c requires. It gives the LPT fields ψ₁ and ψ₂ of every level.
- **Getting ψ₁ and ψ₂ separately:** MUSIC2 returns them combined, so run it once with 1LPT and once with 2LPT; the difference is ψ₂. This needs no C++ change.
- **Why this route:**
  - The phases are identical by construction, verified by correlating the overlapping modes (WP-C).
  - MUSIC2 already solves the hard part, which is consistent multi-level convolution on nested non-periodic levels.
  - The T3 comparison becomes controlled: a conventional zoom uses the same MUSIC2 hierarchy and differs only in evolving the coarse particles with N-body instead of moving them along LPT.
- **The LPT order is therefore 2** in this route (decision D-order, *pending T2*).
  - Higher orders (3–7) are available from DiscoDJNative on a **periodic** unigrid box, using MUSIC2's PANPHASIA δ_lin field as input.
  - T2 measures the effect of the order with that path.
  - If T2 shows that 2LPT is not enough for clusters at z = 0, a 3LPT term from MUSIC2's per-level δ is the upgrade. High-z minihalos are expected to need only 2LPT, since their outside is near-linear.

### D3. A reference PM before BlockAMR

The method is validated first in a small standalone reference integrator in `lib/ZoomLPT`:
- CIC deposit;
- an isolated Poisson solve by zero-padded FFT (Hockney's method) and a periodic one;
- comoving KDK time stepping.

T2a runs the parent box (periodic) and the zoom (isolated region + S deposit + F table) with the same solver and step sequence. Any difference between them is then the outside representation alone. BlockAMR integration comes after the method passes, so method errors and engineering errors stay separable.

## Conventions (fixed now)

- **Units:** comoving h⁻¹Mpc lengths and the growth factor D (D(a = 1) = 1, exact ΛCDM table) as the time variable of all tables.
- **Potential:** the reduced potential Φ̂ with ∇²Φ̂ = δ. The physical comoving potential is φ = (3/2) Ω_m H₀² a⁻¹ Φ̂. Mass elements carry volume weights V_j, so ρ/ρ̄ = Σ V_j δ_D(x − x_j). This matches DiscoDJ's normalisation, ∇·ψ₁ = −δ.
- **Background bookkeeping:** Φ̂ = Φ̂_iso[N ∪ S elements] + Φ̂_ball(R_S, x_c) + Φ̂_F.
  - Φ̂_ball is the analytic potential of a uniform ball of density −1 (in units of ρ̄) and Lagrangian radius R_S centred on x_c. It is −r²/6 + const inside and V/(4πr) outside.
  - Φ̂_F is the far field of (zone-F elements − uniform zone-F background). A uniform shell has only l = 0, so the background drops out of a_lm for l ≥ 1. Only the outer cutoff matters, and in a periodic parent it is handled by a periodic remainder solve (WP-A design).
  - A uniform ball of particles therefore feels zero force (T0 gate).
- **Frame:** x_c(D) is the LPT centre of mass of zone N.
  - The equation of motion is integrated in x′ = x − x_c, with the fictitious uniform force −d(a²ẋ_c)/dt taken from the table.
  - l = 1 is kept in the table rather than assumed to cancel. The residual uniform force (l = 1 minus the frame force) is then explicit, and the drift of the target relative to the parent universe is measured, not assumed away (T2).
- **Multipole basis:** real solid harmonics with Racah normalisation (R_lm regular, I_lm irregular), with 1/|x − x′| = Σ R_lm(x) I_lm(x′) (× 2 for m ≠ 0 in the real form, as implemented and stated in `multipoles.jl`).

## Decisions taken (with evidence)

### D-time (2026-11-10, T0, WP-A): Chebyshev table in D, N_t = 16 Gauss–Lobatto nodes
Test problem: a_lm(D), l ≤ 20, of 2e4 elements on an LPT-moving shell (2LPT, |Dψ₁| up to 0.3 R_S), D ∈ [0.01, 1].

| N_t | Cheb in D | Cheb in ln D | cubic in D | Cheb-D, g at 0.8 R_S |
|---|---|---|---|---|
| 12 | 2.2e-7 | 3.5e-3 | 6.9e-4 | 1.7e-8 |
| 16 | 2.1e-10 | 2.9e-4 | 2.3e-4 | 9.3e-12 |
| 20 | 1.6e-13 | 2.0e-5 | 9.5e-5 | 8.0e-15 |

Positions are polynomial in D, so a_lm(D) is analytic in D. ln D and cubic splines are much worse.
- **Storage:** about 215 kB at l_max = 40.
- **Re-check:** if a table ever contains non-smooth D dependence, for example shell-crossing elements in zone F.

### D-edge, first half (2026-11-10, T0, WP-A and WP-B): no sharp edges anywhere; a smooth Lagrangian taper at the S/F interface
A sharp lattice sphere combined with a sharp analytic ball does not cancel on a mesh.
- **WP-B, the PM gate:** at the start the residual force is ~3 % of g_self at the surface; interior particles move 0.17 cells (R = 10 cells) by a = 1.
- **WP-A, direct sum:** 0.7 % of g_self at a depth of 3 lattice spacings.

**Design:** zone-S elements carry weight W(s), a C² step from 1 to 0 across R_S ± t/2. Zone-F elements carry 1 − W(s). The subtracted background is the analytic potential of the radial profile −W(|x − x_c|). The background part beyond it, uniform × (1 − W), has only an l = 0 term about x_c and drops out of a_lm.

**Second benefit:** the far-zone elements fade in smoothly. WP-A found that single discrete elements at the far zone's inner edge set the multipole error (finite-element "shell noise" of 2–5 % of g_self at ρ ≤ 0.8), so this also lowers l_max.

**Measured in the WP-B follow-up (isolated PM, lattice plus analytic profile, a = 0.02 → 1).**
- **Initial interior force:** falls from 3.9e-3 g_self (sharp edge) to 7.7e-5, 2.6e-6 and 1.5e-7 at t/h = 2, 4 and 8.
- **Deep displacement:** falls from 0.145 to 1.2e-2, 2.4e-3 and 3.7e-4 cells.
- **Decision: t = 4 h_mesh,** with the zone-S element spacing equal to h_mesh and offset by half a cell. A finer element spacing gains nothing at t/h ≥ 4, where the mesh limits the error.
- **Outer taper layer:** its lightly weighted elements are displaced by ~1 cell in this test. In the zoom these are zone-S LPT elements on prescribed trajectories, so this does not apply.

### D-lmax, provisional (T0, WP-A): l_max is set by ρ = R_N,Euler / d_min,F
The error falls geometrically: err/g_self ≈ M_eff (L+2) ρ^(L−1) / (1 − ρ).

| ρ | 0.3 | 0.5 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|
| l_max for 1e-3 g_self, point mass at d_min | 9 | 17 | 34 | 58 | > 80 |
| l_max, clumpy or shell of discrete elements | 5 | 7–8 | 14–17 | 25–28 | 61–66 |

- **Target:** ρ ≤ 0.7, i.e. a zone-S width w ≳ 0.45 R_N plus the relative LPT displacement.
- **Final:** l_max is fixed in T2a, with real LPT displacements and the taper.

### D2 revised (2026-11-10, T0, WP-C): spectral nLPT on MUSIC2's PANPHASIA δ for periodic setups; MUSIC2 nested fields only for the infinite-universe case
Findings, from `reports/zoomlpt/T0_music_fields.md`:
- **Field reading:** MUSIC2 `generic` output gives δ (= rho/D₊), ψ₁ (= L·d/D₊) and ψ₂ (= L·(d_2LPT − d_1LPT)/D₊²), where D₊ is MUSIC's radiation-aware D at zstart, read from its log. ψ₁ agrees with DiscoDJNative to corr = slope = 1.000000.
- **ψ₂ is unreliable:** MUSIC2 builds the unigrid 2LPT source by finite differences. Against spectral DiscoDJNative ψ₂, the rms error is 27 % unfiltered and 3 % filtered.
- **The filtered-transfer route works:** with `transfer = camb_file`, T·W in columns 2, 3, 7, 11 and 12 and a recalibrated σ₈, the amplitude ratio equals W(k) to 3.6e-5 and the phases agree to 1 − C ≈ 1e-15.
- **Phases across resolution:** between unigrid levels 6 and 7, 1 − C = 9e-7 at |k| ≤ 4 k_f and 2e-4 at 16 k_f, growing roughly as k⁴. These are PANPHASIA's finite-level basis effects.
- **Nested patches are only approximately the unigrid field:** a fine patch matches the unigrid fine field to corr 0.9968 (7.9 % rms in δ). The coarse level is exact. A 3-level zoom is self-consistent.
- **The zoom domain shift is not stored in the HDF5 file** and must be taken from the log. Unshifted, nested and unigrid fields correlate at only 0.004.
- **Reliability:** about 1 in 20 in-process MUSIC/PANPHASIA runs deadlocked, so `run_music` uses a fresh process with a watchdog.

**Decision:**
- **Periodic parent setups (T1, T2, T4):** δ comes from a MUSIC2 PANPHASIA unigrid run. Every LPT field (zone-N initial conditions, zone S, zone F, any order, the filter applied spectrally) comes from DiscoDJNative on that δ. The zoom's zone-N particles are a subset of the parent's own particles. MUSIC nested patches are therefore not used in T2, since their 3–8 % mismatch would swamp the outside error being measured.
- **The infinite-universe / nested case (T3, T5):** uses MUSIC2 nested fields. The mismatch between a nested and a unigrid field must be reported in T3, because it affects conventional MUSIC zooms too.

### Solver matching and the oracle control (decided 2026-11-10, before any T1 result)
- **Kernel matching:** the parent (periodic, spectral −1/k²) and the zoom (isolated) must have the same short-range force. The isolated kernel is therefore the real-space form of the same spectral Green's function: the inverse FFT of −1/k² on a periodic grid M ≥ 4N, with its background term r²/(6V_M) and constant removed. It is checked against −1/(4πr) at large r.
- **Oracle zoom, the control for every gate:**
  - the same zone-N particles and solver as the LPT zoom;
  - zone S and zone F are taken at every step from the **parent N-body** particles instead of from LPT.
  - It measures the floor set by the machinery: frame, multipoles, deposit, taper and isolated solve. The LPT zoom's excess over the oracle is the error of the LPT outside.

### T1 pass criteria (frozen 2026-11-10, before any T1 run)
Scales:
- rms(Ψ_N) is the rms displacement of zone-N particles in the parent;
- rms(g_N) is the rms acceleration of zone-N particles in the parent at the same time;
- Δ is zoom minus parent, particle by particle.

The criteria:
- **T1a, machinery, linear random field, oracle zoom:**
  - max |Δx| ≤ 1e-4 rms(Ψ_N) and max |Δg| ≤ 1e-4 rms(g_N), at a_start and at the end.
  - The setup: σ_δ per cell ≤ 0.05 at the final time, no filter, l_max = 24.
- **T1b, LPT outside, same field, unfiltered 3LPT outside, Chebyshev table:**
  - max |Δx| ≤ 1e-3 rms(Ψ_N), rms |Δx| ≤ 1e-4 rms(Ψ_N);
  - max |Δg| ≤ 1e-3 rms(g_N).
- **T1c, a plane-wave pancake whose sheet crosses R_N:**
  - evolved to 0.9 D_cross;
  - oracle and LPT zooms both within max |Δx| ≤ 1e-3 of the pancake's maximum displacement;
  - no particle within 2 cells of the N/S boundary worse than 3× the interior median.
- **The edge-force profile** |Δg|(s) across zone N is reported for every run.
### Far-field generator (2026-11-10, T0, WP-D, `reports/zoomlpt/T0_generator.md`)
**How the far field is built:**
- An exact direct interior sum for zone F with Lagrangian distance s < R_out = 0.4 L, with a second taper at R_out.
- A periodic remainder: PCS mass assignment on a mesh twice the parent resolution, minus the analytic profile (1 − W_S)(1 − T_out) centred at x_c(D). It is solved periodically and projected on a sphere of fixed R_proj.
- An image correction for the inner part, Φ_per,L − Φ_per,3L. This is required: without it the error is ~10 % of the far field.
- **A bug the parameter sweep exposed:** the profile factor (1 − W_S) was missing. It shows only where the two tapers overlap. Fixed.

**Accuracy** against an independent Ewald sum, at the T1 setup (Np = 64, L = 128, R_N = 0.25 L, 3LPT, l_max = 24):
- max |Δg| over zone N is 7e-5 rms(g_N) at σ_δ = 0.05 and 1.6e-4 at σ_δ = 0.6.
- The 1.6e-4 floor does not depend on the mesh or the assignment scheme. Its source is not identified; candidates are l_max truncation and the sphere projection. It must be isolated in T2a before the l_max decision.

**Time table:** about 1e-7 off-node. The mesh parts are only C² in D; the direct-sum part reaches 5e-14.

**Cost:** about 10 s per Np = 64 table on 16 threads. The table is 2.5 MB at Np = 64 and 11 MB at Np = 128, dominated by zone S; the a_lm block is 80 kB.

**Conventions:**
- Ψ = Σ Dⁿψₙ, with ψ₂ already carrying −3/7.
- Momentum p = a³E D′ Σ n Dⁿ⁻¹ψₙ.
- Second-order growth rate 2f, exact for EdS. That is an approximation in ΛCDM that the parent initial conditions share, so it cancels between parent and zoom.

### T1a result (2026-11-10, WP-E, `reports/zoomlpt/T1a.md`): fails at w = 0.12 L, passes at w ≥ 0.16 L with ≥ 160 steps
**Setup:** oracle zoom, N_p = 64, σ_δ = 0.04, t = 4h, l_max = 24, matched kernel. The criteria are as frozen, and none were loosened.

| w / L | steps | max Δg(start) | max Δx(end) | max Δg(end) | verdict |
|---|---|---|---|---|---|
| 0.12 | 80 | 1.12e-4 | 1.4e-4 | 1.25e-4 | FAIL |
| 0.12 | 160 | 1.12e-4 | 5.8e-5 | 9.9e-5 | FAIL (Δg start) |
| 0.16 | 160 | 4.9e-5 | 4.2e-5 | 4.6e-5 | PASS |
| 0.20 | 160 | 2.2e-5 | 3.4e-5 | 3.6e-5 | PASS |

All values are in units of rms over zone N.

**Components:**
- An unmatched kernel is 100× worse (Δg 1.2e-2), so matching is required.
- l_max ≥ 20 suffices.
- A taper of 2h is too sharp; 4h and 6h are equal.
- The floor sits in the outer ~2 cells of zone N and falls with w: 2e-3, 1.1e-4, 4.9e-5 and 2.2e-5 at w = 0.08, 0.12, 0.16 and 0.20 L.

**D-edge evidence:** w/R_N ≥ 0.64 for 1e-4 parity in the linear regime.

**Step-count dependence:** Δx falls roughly as steps⁻² down to the floor.
- Hypothesis: the frame. The leapfrog-integrated fictitious force on the particles is combined with an analytic x_c, so their discretization errors do not cancel.
- **Design change, decided here:** integrate in parent coordinates with no fictitious force. The isolated mesh follows x_c(D) in whole-cell jumps aligned with the parent mesh nodes. l = 1 stays in the far field, and the expansion centre is x_c(D).
- The "Frame" convention above is superseded. The frame now enters only as the expansion centre and the mesh placement.

### T4 scouting (2026-11-10, WP-F, `reports/zoomlpt/T4_scout.md`): the minihalo environment is as predicted; calibrate τ as a property of LPT, not of the box
**The run:** a periodic box of 2 h⁻¹Mpc, 512³ particles, a 768³ PM mesh. MUSIC2 PANPHASIA initial conditions with CLASS, z = 200 → 20, about 10 GPU-minutes.
- At z = 30 there are 15 FoF halos with ≥ 32 particles, of 2.6e5–9e5 M☉. A 1e5 M☉ halo would have only 13 particles here and is not resolved.

**Median D·δ̄_lin(<r) at z = 30:**

| r/R_L | 2 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|
| measured | 1.30 | 0.94 | 0.58 | 0.35 | 0.095 |
| report L | 1.41 | 1.01 | 0.75 | 0.54 | 0.32 |

- **The box shortfall:** the measured values match the Gaussian conditional mean computed with the box's modes to 0–9 % (r ≤ 30 R_L). The full-P(k) conditional mean reproduces report L to ≤ 6 %.
- **The box misses** 26 %, 36 % and 60 % of σ² at 10, 20 and 50 R_L.

**Candidate radii r_τ/R_L at z = 30, medians:**

| criterion | τ = 0.5 | τ = 0.6 | τ = 0.7 |
|---|---|---|---|
| D·δ̄ | 12.8 | 9.3 | 7.3 |
| D(δ̄ + λ₁) | 23 | 19.5 | 15.5 |

- Corrected for the missing power, the D·δ̄ crossings become about 20 / 14 / 10 R_L.
- At z = 20 (~1e7 M☉) D·δ̄ gives 6.1 / 5.1 / 4.2 R_L.
- λ₁/δ̄ ≈ 0.45–0.5 out to 5 R_L (an isotropic field would give 0.33).

**Decision:** τ (and the tidal term) are calibrated in T4 as thresholds of LPT accuracy against the **local** linear field of the realization. They are not radii in R_L. Applied to a large PANPHASIA volume, the same τ then automatically includes the long modes a small calibration box lacks; in the full-P universe regions will be larger than in the box.

**Open:** a 1 h⁻¹Mpc, 512³ box would resolve 1e5 M☉ halos with ~100 particles, while missing ~20 % of σ²(R_L). It costs about 1.5 GPU-minutes and is deferred to T4.

### T1 results (2026-11-10, WP-E, `reports/zoomlpt/T1a.md` addendum and `T1bc.md`): the oracle passes; the LPT outside FAILS T1b and T1c
**Parent-coordinate mode** (now the default) removes the steps⁻² dependence, confirming the frame hypothesis.
- **Oracle, w = 0.16 L:** passes T1a at every step count. Δg(start) 4.9e-5, Δx(end) 2.0e-5, Δg(end) 4.5e-5.
- **Oracle, w = 0.12 L:** still fails Δg(start), at 1.12e-4, because the gap is too small.

**T1b** (160 steps):

| run | max Δx | rms Δx | max Δg | verdict |
|---|---|---|---|---|
| oracle, w = 0.16 L | 1.8e-5 | 3.5e-6 | 4.3e-5 | PASS |
| LPT, unfiltered 3LPT, w = 0.16 L | 3.9e-2 | 8.2e-3 | 7.5e-2 | **FAIL** |
| LPT, k_c = 0.25 k_Nyq | 2.5e-2 | – | – | FAIL |
| LPT, k_c = 0.125 k_Nyq | 1.4e-2 | – | – | FAIL |

**T1c** (two-wavelength pancake, both caustic planes tangent to the N sphere):
- Oracle 2.0e-4: PASS.
- LPT 2.0e-2: **FAIL**. The error is global, not concentrated at the edge.
- In the original one-wavelength geometry, the collapsing outside matter enters zone N. That is outside the method's domain: zone N must contain everything that flows into it, a D-region requirement.

**Diagnosis so far** (WP-E):
- **Zone S is the main source.** With the same far field, parent zone-S positions give 2.7e-3 and LPT zone-S positions give 3.9e-2.
- **Hypothesis:** the parent PM is not continuum dynamics. Its CIC window² weakens the force by ≈(kh)²/6, so modes near kh ~ 1 grow slower than in exact LPT. The k_c = 0.125 k_Nyq number fits this.
- **The 2e-3 uniform Δg at the start:** possibly the analytic −∇Φ_far applied at particle positions, while the parent's force from the same mass passes through the finite-difference gradient and CIC interpolation. Trilinear interpolation is not an isotropic average.
- **Periodic images of N∪S** (`ns_images`) are needed for parity with a *periodic* parent and are recomputed every step. They are a test artifact and are switched off in infinite-universe production runs.

**Isolation runs (assigned):**
- CIC window deconvolution in both parent and zoom, with the matched kernel built from the deconvolved spectral operator;
- Φ_far evaluated on the zoom mesh nodes and passed through the same finite-difference gradient and CIC interpolation;
- swap experiments (LPT zone S with the parent far field, and the reverse).

**For T2a,** which runs without deconvolution: the parent's growth deficit near the filter scale (kh ≈ 0.48 at k_c = 0.245) enters the LPT-versus-parent difference. It is a property of the reference and is reported as such. The frozen criteria are unchanged.

### T1 isolation results and the new reference (2026-11-10, WP-E, `T1bc.md` addendum)
**Swap experiments** (end values, w = 0.16 L):

| zone S | far field | max Δx | max Δg | start Δg |
|---|---|---|---|---|
| parent | parent | 1.8e-5 | 4.3e-5 | 4.6e-5 |
| parent | LPT table | 3.5e-3 | 5.0e-3 | 5.5e-3 |
| LPT | parent | 4.0e-2 | 7.7e-2 | 4.6e-5 |
| LPT | LPT table | 3.9e-2 | 7.5e-2 | 5.5e-3 |

**H1 confirmed: the parent PM is not continuum.** In linear theory, PM displacement over exact 3LPT per |k| shell:
- plain CIC + 4th-order FD: 0.9946 at kh = 0.1, 0.867 at 0.59, 0.678 at 0.98;
- deconvolved: 0.9996, 0.972, 0.912.

The power-weighted deficit is 9.7 % plain and 4.1 % deconvolved.

**H2 refuted:** Φ_far on the mesh nodes changes nothing.

**Unresolved:** the 5.5e-3 start Δg between the table and the parent far field, at nearly identical positions. WP-D measured the table against exact Ewald at 7e-5. For far-zone mass ≥ w away, Newton's theorem with a cubic CIC kernel predicts parent PM = Newton to O((h/w)⁴). Assigned: the force from zone-F mass only at a_start, by the parent operator, the table and Ewald.

**Conclusion:** the T1b/T1c bounds (1e-3, 1e-4) are below the reference PM's own departure from continuum linear dynamics. As run, the gates test the PM, not the outside representation. **T1b and T1c stand as FAILED as frozen.**

**T1b′ / T1c′ (FROZEN 2026-11-10, before any run):** the same gates against a reference able to resolve them.
- **The reference, PM-HA:**
  - PCS assignment with deconvolution by W_PCS²;
  - spectral forces (−ik/k² per component, no finite difference);
  - in isolated mode, the matched real-space kernels of that same spectral force operator.
  - Both parent and zoom use it.
- **Field:** band-limited, P(k) = 0 for k h > 0.3. T1c′ uses the same two-wavelength pancake.
- **Precondition, reference validity:** the PM-HA parent alone follows exact 3LPT with per-shell displacement ratio within 1 ± 1e-4 for every populated shell, over a = 0.02 → end. If the precondition fails, T1b′ is not run, and that is the result.
- **Criteria, identical numbers to T1b/T1c:**
  - LPT zoom against the PM-HA parent: max |Δx| ≤ 1e-3 rms(Ψ_N), rms |Δx| ≤ 1e-4 rms(Ψ_N), max |Δg| ≤ 1e-3 rms(g_N);
  - the oracle, reported alongside;
  - T1c′ as T1c.
- **T2a:** keeps its frozen setup (plain PM). Its zoom runs are held until T1b′/T1c′ are resolved, per the staged protocol. The T2a parent infrastructure (WP-G) continues.

### T1b′ precondition result (2026-11-10, WP-E, `T1bc.md` second addendum): FAILED at the frozen amplitude; T1b′ and T1c′ not run
**F-only decomposition at a_start:** the acceleration on zone-N points from zone-F mass alone, in units of rms(g_N). The zone-F force itself is 0.32 rms(g_N).

| pair | max Δ | rms Δ |
|---|---|---|
| parent PM operator − exact Ewald | 2.4e-3 | 5.1e-4 |
| table − exact Ewald | 4.2e-3 | 1.4e-3 |
| parent PM − table | 2.5e-3 | 1.1e-3 |

- **The PM error is grid-scale anisotropy.** It sits in cubic harmonics, with l = 8 as large as l = 4: grid-scale anisotropy of the spectral Green's function from sources at w ≈ 10 cells.
- **My (h/w)⁴ argument above was wrong:** it treated the kernel as a compact smoothing and ignored the spectral cutoff's ringing.
- **Consequence:** a mesh parent cannot match an exact far field better than ~1e-3 at this w.
- **The table error is a real method error.** Its l = 4 component, 3.7e-3, shows that WP-D's 7e-5 did not cover the edge points. Fix assigned: an analytic periodic lattice sum for the image term.

**PM-HA** (PCS with W² deconvolution, spectral force, matched isolated kernels):
- One kh = 0.59 mode reaches 1.00054 of exact growth, against 0.887 for CIC + 4th-order FD.
- Momentum is conserved to round-off.
- The pair force at 3 cells is 1.58× Newton (ringing), so PM-HA is for smooth fields only.

**The precondition fails at σ_δ = 0.04:** the band-limited shells are off from 3LPT by +2.0e-3.
- The excess scales as ≈ 0.043 σ_δ.
- It is independent of the step count and present in EdS too.
- It passes at σ_δ ≤ 0.002.
- Its origin is not identified: candidates are the 2LPT initial conditions, lattice-scale nonlinearity of the PCS deposit, and the reference.
- Mode-coupling shells with power fraction ≤ 2e-6 are off by 3e-3 to 2e-2, so "every populated shell" needs a power threshold to be well posed.

**Status:** T1b, T1c, T1b′ and T1c′ are not passed. The oracle passes T1a, T1b and T1c, so the coupling machinery is verified. Zoom-to-parent parity of an exact LPT outside at 1e-3 to 1e-4 is limited by the mesh reference: the growth deficit, the PM-HA second-order mismatch, and far-force anisotropy of ~2e-3 at w ≈ 10 cells. **How to treat the gate is put to T. Abel.**

**T1 closed by T. Abel's decision (2026-11-10).**
- T1b, T1c and T1b′ are recorded as **failed for reference-limited reasons**.
- The oracle passes of T1a, T1b and T1c are accepted as the machinery gate.
- T2a proceeds with its frozen criteria once the table's l = 4 image-term fix lands.
- The parent's own growth deficit and far-force anisotropy are reported separately in T2a.

### Table far-field fix (2026-11-10, WP-D, `T0_generator.md` addendum 2)
**Before:** at all 1500 zone-N points, at a_start, the table error was max 2.9e-3 rms(g_N), rising toward the edge, in l = 4–8. Two causes:
1. **The exact reference lacked a term.** The zone-(N+S) element lattice and the analytic W_S profile differ in mass by dQ_F (0.097 volume units here). In a periodic box that mismatch adds a non-harmonic linear field dQ_F·x/(3L³). The generator now stores dQ_F as `criterion_dQ_F`.
2. **An even mesh_factor** put every cell-centred element on a mesh node, and the assignment comb aliased into l = 4–8. Now mesh_factor = 3 is the default, with a warning for even values.

The profile is also smoothed with the same B-spline as the elements.

**After:** max ≤ 6.9e-5 rms(g_N), flat at ~2e-5 across radius at σ = 0.6. The Chebyshev table is accurate to ≤ 1e-8 off-node. A table costs 17–22 s at Np = 64.

**Decision for production (infinite universe):** normalise the analytic profile to the discrete weight sum Σ V·W_S over zones N and S. The isolated source is then exactly mass-neutral, and the dQ mismatch cannot appear as a spurious monopole. In periodic-parent tests the dQ term is a parity term, as are the N∪S images.

**Tables:** WP-G's T2a tables are regenerated with these defaults before the zoom runs.

### T2a parent results and problems found before any zoom run (2026-11-10, WP-G, `T2a_parent.md`)
**Parent run** (reference PM, CIC + 4th-order FD, 256³, L = 500):
- 200 steps, uniform in ln a per segment (164 / 15 / 21 steps).
- 0.87 s per step on 32 threads.
- PANPHASIA `[Panph1,L8,(101,177,43),S1,CH-999,VESPA_T2A_L500]`, CLASS, σ₈ = 0.8102.
- **FFTW.ESTIMATE is required for bit-reproducible runs.** MEASURE plans differ at round-off level.

**Targets:** 10 halos of 1.3–2.8e15 M☉ (2018–4430 particles), with R_L = 16.8–20.2. All are > 30 h⁻¹Mpc apart, and R_S + t/2 ≤ 62 ≪ 0.4 L.

**Chaos floor:** z = 0 positions are reproduced to 1e-6 h_mesh. C1–C5 give ~0. C6 ≈ 1.2e-3, which is KS discreteness. This PM at this resolution is not chaotic.

**Three problems with the frozen T2a setup:**
1. **C3 is not evaluable.** R_200 is 0.8–3.2 h⁻¹Mpc, below 2 cells (h = 1.95), so there are no bins. C3 is reported as "not evaluable" in T2a and deferred to T2b, which runs at higher resolution in BlockAMR. This is a design error at freezing time and is recorded as such.
2. **The interior expansion becomes invalid at late times.**
   - In 105 of 135 (target, B, z) cases, zone-F mass (weight > 1e-3) comes closer to x_c than the farthest zone-N particle.
   - At z = 0, B = 10, the ratio is 0.61–0.96 for halos and down to 0.29 for random points.
   - Cause: w = 0.64 R_N came from the linear T1a. Cluster infall and anisotropic collapse need w to be set from the Eulerian evolution.
3. **Frame against the parent zone-N centre of mass:** 0.19, 0.11 and 0.07 h at B = 5, 10 and 15 for halos, and up to 0.56 h for random points.

**Decision:**
- Run T2a **as frozen**, and report it as such.
- Additionally run a **declared variant, T2a-auto**, whose only change is the zone-S width. It is chosen automatically from the filtered LPT so that, at all D ≤ D_end, R_valid(D) ≥ max_{zone N} |x_LPT − x_c|(D) / 0.7, with zone S grown until that holds.
- The criteria are unchanged.
- Tables for both are regenerated with the current generator defaults (WP-D fix).
- The oracle data were generated with the pre-fix far field (mesh_factor 2). This is noted. They are regenerated only if oracle results are within 2× of a criterion.

### T2a reduced and moved to the GPU (2026-11-10, by T. Abel's instruction; declared before any T2a zoom result was looked at)
The CPU programme (WP-H, ~180 zoom runs) was stopped after 7 runs. Their results were not analysed.

**T2a-lite:**
- **Targets:** halo01, halo02 and halo03 (the three most massive) and rand01. B = 10 only.
- **Runs per target:** the LPT zoom as frozen, the oracle zoom as frozen, and the LPT zoom with the auto shell width. That is 12 runs.
- **Dropped:** B = 5 and 15, the order and filter variants, the oracle-auto runs, and the other 7 clusters.
- **Medians** for C1–C6 are taken over the 3 clusters instead of 10. The criteria and thresholds are unchanged.

**Zoom on the GPU:** a CUDA port of the reference PM (isolated mode, CIC + 4th-order FD, matched kernel, the zone-S deposit, far-field evaluation, the N∪S images) in **Float32**. The A6000 is slow in FP64.
- The parent stays the existing CPU Float64 run.
- The precision difference is a declared change. It is bounded by a CPU-GPU parity check before any T2a run.
- Parity is required to ≤ 1e-4 h_mesh in positions after the full step list, on a small case.

### T2a-lite result (2026-11-11, WP-I, `reports/zoomlpt/T2a_lite.md`): FAILS as frozen (C2 at z = 1, C6 at z = 0); passes C1, C4 and C5
**The GPU zoom port** is a CUDA extension in Float32.
- **Parity against the CPU Float64 zoom:** max 9.7e-5 h_mesh after 160 steps, a PASS with only 3 % margin. The margin is set by Float32 rounding of the large cancelling S-shell and ball potentials. It may grow with R_S.
- **Cost:** 3–6 ms per step for LPT zooms and ~40 ms for oracle zooms; < 1 GiB of device memory.

**Verdict at B = 10,** medians over halo01–03:

| crit | z = 1 | z = 0.5 | z = 0 | LPT verdict | oracle |
|---|---|---|---|---|---|
| C1 (h) | 0.032 | 0.040 | 0.051 | PASS | 0.007–0.014 |
| C2 | **0.031** | 0.009 | 0.007 | **FAIL at z = 1** | ≤ 7e-4 |
| C3 | – | – | – | not evaluable | – |
| C4 (h) | 0.037 | 0.048 | 0.062 | PASS | 0.008–0.014 |
| C5 (h) | 0.021 | 0.031 | 0.050 | PASS | 0.008–0.013 |
| C6 | 0.0175 | 0.0154 | **0.0232** | **FAIL at z = 0** | **0.0206 at z = 0, FAIL** |

The chaos floor is ~1e-6 for all criteria except C6, where it is 1e-3.
- **The LPT outside's excess over the oracle** is 4–8× in C1, C4 and C5.
- **The auto shell width** (R_valid/max ≥ 1.30 throughout) gives nearly identical C1–C5. Expansion validity is therefore not the limiting factor (post hoc).
- **The oracle also fails C6 at z = 0,** so per the frozen rule this is attributed to the machinery or the criterion.
  - Post hoc reading: the C6 sphere (R_N/2 about the parent target) contains, in the parent, particles from outside zone N. In the zoom those are zone-S LPT deposits, not particles.
  - Matter from beyond R_N = R_L + 10 reaches the inner R_N/2 by z = 0.
  - Against zone-N particles only, the oracle C6 is 0.004–0.005.
- **C2 at z = 1:** this is the progenitor FoF mass, about 552 members. It is sensitive to FoF bridging; halo02 alone shows 0.235 at z = 0.5 from a merger flip. Three halos make the median noisy.
- **rand01:** the LPT zoom fails C1, C4, C5 and C6. The oracle passes everything except C6 at z = 0. Random points have small R_L = 4 and so a thin region.

**Status:** T2a-lite is **not passed as frozen.** The next step is put to T. Abel.

**T2a-ext** (declared 2026-11-11 before any of these runs; GPU; approved by T. Abel):
1. **All 10 clusters at B = 10,** LPT (frozen width) and oracle. This restores the frozen T2a sample, so its verdict, with medians over 10, is **the frozen T2a verdict**. T2a-lite was a 3-halo subset.
2. **halo01–03 at B = 15,** LPT and oracle. A frozen-setup buffer, reported against the same thresholds.
3. **A C6 variant**, labelled as a variant and not frozen: the PDF in the R_N/2 sphere computed from zone-N particles only in both runs. It is reported next to the frozen C6, which remains the verdict criterion.

No other changes. The B = 10 runs for halo01–03 are reused from T2a-lite.

### T2a verdict (2026-11-11, WP-I, `reports/zoomlpt/T2a_ext.md`): FROZEN T2a (B = 10, 10 clusters) FAILS for the LPT outside and PASSES for the oracle; at B = 15 (3 clusters) both pass everything
**Frozen T2a at B = 10,** medians over 10 clusters, LPT / oracle:

| crit | z = 1 | z = 0.5 | z = 0 | verdict |
|---|---|---|---|---|
| C1 (h) | 0.023 / 0.006 | 0.036 / 0.008 | 0.051 / 0.008 | PASS / PASS |
| C2 | **0.032** / 0 | **0.011** / 3e-4 | 0.020 / 8e-4 | **FAIL** / PASS |
| C3 | not evaluable | | | – |
| C4 (h) | 0.033 / 0.005 | 0.045 / 0.007 | 0.058 / 0.009 | PASS / PASS |
| C5 (h) | 0.016 / 0.005 | 0.022 / 0.007 | 0.032 / 0.009 | PASS / PASS |
| C6 | 0.015 / 0.004 | 0.018 / 0.005 | **0.0255** / 0.0155 | **FAIL** / PASS |

**Per-halo values:**
- **C2 merger flips:** halo09 is off by 0.28 at z = 1 and 0.48 at z = 0; halo02 by 0.235 at z = 0.5; halo10 by 0.16 at z = 1 and 0.5. Progenitors have only 259–590 particles at z = 1.
- **C6 at z = 0:** 0.015–0.032 for every halo except halo09 (0.17).
- **C5 drift:** every halo below 0.1 h, the largest being halo09 at 0.081 h.

**The C6 variant** (zone-N particles only; not frozen):
- The oracle falls to 0.004–0.006, so its frozen C6 values were reference composition.
- The LPT variant has a median of 0.031, with 9 of 10 halos above 0.02. **The LPT C6 failure is genuine.**

**B = 15** (halo01–03, part of the frozen setup but not the primary buffer):
- LPT: C1 ≤ 0.032 h, C2 ≤ 0.013 (≤ 0.029 at z = 0.5 for halo01), C4 ≤ 0.047 h, C5 ≤ 0.042 h, C6 ≤ 0.009.
- Oracle: everything ≤ 0.013.
- All pass. On the same 3 halos, going from B = 10 to B = 15 moves C2 at z = 1 from 0.031 to 0.0017 and C6 at z = 0 from 0.023 to 0.009.

**Expansion validity:** the ratio still drops below 1 at B = 15, to 0.63–0.90, and the runs pass anyway. Consistent with T2a-lite, it is not the error driver.

**Cost:** about 1 s per LPT zoom (4.5 ms/step) and 6–13 s per oracle zoom. All 28 runs took ~2 GPU-minutes.

**Reading:**
- The LPT outside reproduces target centres, displacements and drift well within the thresholds at B = 10.
- It does **not** keep progenitor masses within 1 % at z ≥ 0.5, or the inner density PDF within 0.02 at z = 0.
- A 15 h⁻¹Mpc buffer appears sufficient. That is about 1.6–1.9 R_L in R_N/R_L, larger than report L's 10 h⁻¹Mpc estimate from the tide alone, but it rests on 3 halos so far.
- **Proposed next step (GPU, ~1 min):** B = 15 for all 10 clusters, to make the B = 15 statement on the full frozen sample.

**T2a-B15** (declared 2026-11-11 before the runs; approved by T. Abel):
- **Runs:** halo04–halo10 at B = 15, LPT and oracle, with exactly the T2a-ext settings. halo01–03 at B = 15 are reused.
- **Verdict:** medians over the 10 clusters against the frozen thresholds. This is reported as the B = 15 result of the frozen setup, which is not the primary buffer. The C6 zone-N variant and per-halo values are reported as before.

### T2a-B15 result (2026-11-11, WP-I, `reports/zoomlpt/T2a_B15.md`): at B = 15 the LPT outside PASSES every frozen criterion over all 10 clusters
Medians over 10 clusters, LPT / oracle:

| crit | z = 1 | z = 0.5 | z = 0 | verdict |
|---|---|---|---|---|
| C1 (h) | 0.020 / 0.005 | 0.027 / 0.007 | 0.035 / 0.008 | PASS / PASS |
| C2 | 0.0027 / 0 | 0.0071 / 0 | 0.0066 / 0.0012 | PASS / PASS |
| C3 | not evaluable | | | – |
| C4 (h) | 0.022 / 0.005 | 0.029 / 0.007 | 0.041 / 0.009 | PASS / PASS |
| C5 (h) | 0.020 / 0.005 | 0.028 / 0.007 | 0.038 / 0.009 | PASS / PASS |
| C6 | 0.0069 / 0.0028 | 0.0078 / 0.0032 | 0.0115 / 0.0033 | PASS / PASS |

**From B = 10 to B = 15, LPT medians:**
- C2 at z = 1: 0.032 → 0.0027. C2 at z = 0.5: 0.011 → 0.0071.
- C6 at z = 0: 0.0255 → 0.0115.
- C1 at z = 0: 0.051 → 0.035 h.
- C5 at z = 0 is the one value that grows, 0.032 → 0.038 h, and it stays ≪ 0.1.

**Outliers hidden by the medians:**
- C2: halo01 at 0.027/0.029 (z = 1/0.5) and halo05 at 0.085 (z = 1, 259 FoF members).
- C6: halo09 at 0.065 (z = 0). Its oracle is also high (0.074); against zone N only it is 0.027 for LPT and 0.004 for the oracle, i.e. inflow from beyond zone N reaching the sphere.

**Cost:** 1–2 s per LPT zoom on the GPU, with a mesh of 80–98 cells.

**Conclusion of T2a:**
- With a 10 h⁻¹Mpc buffer, the LPT outside fails the frozen gate (C2 at z ≥ 0.5, C6 at z = 0).
- With a **15 h⁻¹Mpc buffer it passes everything evaluable over all 10 clusters.** That is R_N ≈ R_L + 15, or 1.7–1.9 R_L.
- Its excess over the oracle is still 3–5× in C1, C4 and C5, but it sits well inside the thresholds.
- **D-region for clusters at z = 0: B = 15 h⁻¹Mpc.** This is decided on T2a's evidence, at this resolution and with this outside (3LPT, k_c = 0.245, n = 6).
- C3 needs T2b, at higher resolution.



### T2a setup and pass criteria (FROZEN 2026-11-10, before any T2a run)
**Setup:**
- **Parent:** the reference PM, periodic, L = 500 h⁻¹Mpc, N_p = 256³ particles on a 256³ mesh.
  - Cosmology: Planck 2018 (EE+BAO+SN).
  - δ: a MUSIC2 PANPHASIA unigrid run with a fresh descriptor.
  - Initial conditions: 2LPT at z = 49 (`parent_ics`); 200 steps in ln a, with outputs at z = 1, 0.5 and 0.
- **Targets:**
  - the 10 most massive FoF halos at z = 0 (b = 0.2), separated by > 30 h⁻¹Mpc;
  - 5 random Lagrangian points with R_L = 4.
  - R_L is the 90th-percentile Lagrangian radius of the halo's particles.
- **Zoom:**
  - R_N = R_L + B, with B ∈ {5, 10, 15} h⁻¹Mpc; w = 0.64 R_N (from T1a); t = 4h; l_max = 24.
  - Outside: 3LPT filtered with a super-Gaussian, n = 6, k_c = Λ(z_end = 0) = 0.245 h/Mpc (the report-I rule), from `generate_table`.
  - Same mesh spacing, matched kernel, parent-coordinate mode, same step list as the parent.
- **Controls, run for every target:**
  1. the oracle zoom (outside from the parent N-body), which measures the machinery;
  2. a chaos floor: the parent rerun with initial positions perturbed by 1e-6 h_mesh (random);
  3. order and filter variants of the LPT outside (2LPT, 7LPT, unfiltered; post hoc, for D-order and D-filter).
- **Matching:** halos are matched between runs by particle IDs.

**Pass criteria** at the primary B = 10. Each is the median over the 10 cluster targets, and every one must hold.

| | Quantity | z = 1 and 0.5 | z = 0 |
|---|---|---|---|
| C1 | target centre (shrinking-sphere centre of its z = 0 FoF particles), zoom − parent | ≤ 0.1 h_mesh | ≤ 0.25 h_mesh |
| C2 | target FoF mass, \|ΔM/M\| | ≤ 1 % | ≤ 3 % |
| C3 | spherical density profile, radial bins ≥ 2 cells inside R_200: rms Δln ρ | ≤ 0.02 | ≤ 0.05 |
| C4 | median particle displacement difference of the target's particles | ≤ 0.1 h_mesh | ≤ 0.5 h_mesh |
| C5 | drift: Δ of the zone-N centre of mass (N-body), all output z | ≤ 0.1 h_mesh | ≤ 0.1 h_mesh |
| C6 | Eulerian sphere of radius R_N/2 about the parent target centre: max \|ΔCDF\| of the CIC density PDF | ≤ 0.02 | ≤ 0.02 |

**Reported for every quantity:** the oracle and chaos-floor values, B = 5 and 15, and the random points. If the oracle itself fails a criterion, the failure is attributed to the machinery and reported as such.

**Not frozen:** the order and filter variants are diagnostics, chosen post hoc, and are reported as such.

### T3 setup and criteria (FROZEN 2026-11-11, before any T3 run; GPU only, reduced matrix)
**Goal:** the LPT-outside zoom against a conventional nested zoom with the same PANPHASIA universe and targets. Accuracy, cost, setup complexity, contamination.

**Solver:** all runs use the reference PM (CIC + 4th-order FD, 256³ periodic mesh, L = 500, the parent's step list), on the GPU in Float32. A conventional zoom is then a periodic multi-mass PM run, and only the outside representation differs. A multi-mass run in BlockAMR is deferred to T2b, where the solver changes anyway.
- **Floor:** a GPU Float32 run of the unigrid parent against the CPU Float64 parent, measured with C1–C6 at every output z.

**Targets:** halo01–03. The high-resolution Lagrangian region is the LPT zoom's zone N at B = 15 (|q − q_c| < R_L + 15). The LPT B = 15 runs are reused from T2a-B15.

**Conventional zooms, two variants:**
1. **conv-MUSIC.** A MUSIC2 nested zoom with the T2a descriptor, `[Panph1,L8,(101,177,43),S1,CH-999,VESPA_T2A_L500]`, and the same cosmology and transfer function.
   - Levels: levelmin = 6 (64³), levelmax = 8 (256³ equivalent, the parent resolution).
   - The level-8 region covers the zone-N Lagrangian sphere (MUSIC `region = ellipsoid` or `convex_hull` fitted to the zone-N lattice points), with default padding.
   - 2LPT, z_start = 49. Output in multi-mass HDF5 (arepo format), un-shifted using MUSIC's domain shift from its log.
   - Includes MUSIC's nested-versus-unigrid initial mismatch (WP-C: 3–8 % rms in δ). It is reported, not corrected.
2. **conv-merge.** The same level layout as conv-MUSIC, but every particle comes from the **parent's own initial conditions**. Level-8 particles are taken as they are. Coarse particles are mass-weighted merges of 2³ (level 7) or 4³ (level 6) parent particles, with centre-of-mass position and momentum.
   - The initial conditions are thereby identical to the parent's. The only difference left is coarse N-body particles versus the LPT outside.

**Measured:** C1–C6 as frozen in T2a, against the parent, for the LPT B = 15, conv-merge and conv-MUSIC zooms. Also:
- **contamination:** the number and mass fraction of heavy (non-level-8) particles within R_200 and 2 R_200 of the target at each output z, and within the zone-N Eulerian sphere at z = 0;
- **cost:** particle counts, mesh, GPU time per step, setup steps and wall time;
- **conv-MUSIC initial mismatch:** level-8 initial displacements against the parent's.

**Pass criterion (T3):** the LPT zoom is at least as accurate as the conventional zoom if, for every (C, z) with C ∈ {C1, C2, C4, C5, C6}, the LPT median over the 3 halos is ≤ 1.5 × the conv-merge median, or ≤ 0.25 × the frozen T2a threshold.
- conv-MUSIC is reported against the same quantities but is not part of the pass criterion, because its initial mismatch is a property of MUSIC nesting.
- C3 is not evaluable here either.

### T3 result (2026-11-11, WP-J, `reports/zoomlpt/T3.md`): FAILS as frozen. The LPT outside is 1.2–3× less accurate than conventional coarse particles (conv-merge); both pass all T2a thresholds
**Floor:** the GPU Float32 unigrid parent reproduces the CPU Float64 parent to ≤ 1.2e-5 h (C1, C4, C5); C6 ≈ 7e-4.

Medians over halo01–03, h_mesh units for C1, C4 and C5. Each cell is LPT B = 15 / conv-merge / conv-MUSIC:

| C | z = 1 | z = 0.5 | z = 0 |
|---|---|---|---|
| C1 | 0.020 / 0.0099 / 0.085 | 0.028 / 0.014 / 0.162 | 0.032 / 0.027 / 0.185 |
| C2 | 0.0017 / 0 / 0.125 | 0.0076 / 0.0167 / 0.299 | 0.0132 / 0.0044 / 0.053 |
| C4 | 0.024 / 0.010 / 0.129 | 0.033 / 0.0165 / 0.184 | 0.047 / 0.030 / 0.246 |
| C5 | 0.014 / 0.0098 / 0.041 | 0.021 / 0.017 / 0.057 | 0.033 / 0.028 / 0.083 |
| C6 | 0.0063 / 0.0036 / 0.011 | 0.0075 / 0.0050 / 0.012 | 0.0093 / 0.0065 / 0.013 |

- **Five cells fail the frozen T3 test** (≤ 1.5 × conv-merge or ≤ 0.25 × threshold): C1 at z = 0.5, C2 at z = 0, C4 at z = 0.5, and C6 at z = 1 and 0.5 (the last by 0.4 %).
- The LPT/conv-merge ratio is 1.2–2.4 in C1, C4, C5 and C6, and 3 in C2 at z = 0.
- conv-merge itself fails C2 at z = 0.5 (0.0167), from a merger flip in halo01.

**conv-MUSIC** (not part of the criterion) fails 6 of 15 thresholds. Its level-8 initial conditions differ from the parent's by 2.6 % of the rms displacement.
- About 60 % of that is a coherent 1.8–2.2 % amplitude excess. The likely cause is **our** convention: MusicSpec's default ZeroRadiation = no puts radiation in MUSIC's growth factor, while `parent_ics` uses matter + Λ.
- The rest, 1.6–1.7 % rms, is MUSIC's nesting.
- So conv-MUSIC as run mixes a convention mismatch with the nesting effect. A rerun with ZeroRadiation = yes would separate them.

**Contamination** (conventional runs, heavy = level-7 or level-6 particles):
- 0 within R_200 and within 2 R_200 at every output z. The nearest heavy particle at z = 0 is at 22–25 h⁻¹Mpc.
- But 14–19 % of the mass inside the zone-N Eulerian sphere at z = 0 is level-7 particles.
- In the LPT zoom that infalling mass is the deposited zone S. Neither representation is "clean" at R_N by z = 0.

**Cost at this size:**
- Equal GPU time per step: LPT 4.7–5.0 ms (84–92³ isolated mesh, ~25k particles plus ~100k deposited elements) against conventional 4.2 ms (256³ periodic, ~317k particles).
- **Setup is more expensive for LPT:** `generate_table` took ~3200–3400 s of CPU per target at Np = 256. The cause is the direct sum over ~16.7M zone-F elements and PCS meshes at 3 × 256. MUSIC takes 27 s plus a 35 s converter.
- The table generator needs a GPU port or a tree/FMM far sum before it is practical.

**MUSIC2 issues found:**
- `region = convex_hull` produced an empty level-8 mask in this build; `ellipsoid` was used instead.
- MUSIC masks 2³ blocks by their centre, so the ellipsoid was fitted to zone-N points inflated by 2 h.

**Reading:**
- At equal fine resolution, in a box where the conventional zoom's coarse levels are cheap, the LPT outside is **less accurate than coarse N-body particles**, by a factor of 1.2–3 on halo-level measures. It is not cheaper per step here.
- Its advantages are not shown by this test. They lie elsewhere: no coarse time steps and a precomputed, reusable outside; an infinite-universe embedding; and regimes such as high-z minihalos (T4) where conventional zooms need very large padded nested regions.

### Image-correction dipole bug (2026-11-11, WP-K, `T0_generator_gpu.md` addendum); T2a and T3 LPT numbers to be rerun
**The bug:**
- The table's image correction used Φ_per,3L as the isolated potential of the inner direct-sum set.
- A tin-foil 3L periodic potential of a set with dipole p carries an extra uniform field p/(3(3L)³), which went into a₁ₘ.
- **Size:** 2.7e-3 g_N in a wide off-centre geometry, matching the inner dipole's prediction to three digits. Against an independent brute-force periodic PM, Ewald was right.
- **Fix** (commit e87ca605): add p/(3(3L)³) to a₁ₘ on the CPU and GPU generators and in the zoom's N∪S image term. Error vs Ewald falls to ~2e-5 (l = 1: 9e-6).

**Effect:**
- **Rigid zone-N shift:** for halo01_B15 the l = 1 force error was 1.5e-3 g_N, which displaces zone N rigidly by 0.0045, 0.0059 and 0.0079 h at z = 1, 0.5 and 0. That is the size of T3's LPT − conv-merge C5 gap (~0.005 h).
- **Oracle data:** WG's oracle data were made with the same far field and are also affected.
- **conv-merge, conv-MUSIC and the parent** use no table and are unaffected.

**Declared rerun (T2a-fix and T3-fix), before any post-fix result:**
1. Regenerate the B = 10 and B = 15 tables for halo01–10 with the fixed GPU generator. The settings are as frozen, except that the auto remainder mesh is now the generator default.
2. Rerun the LPT zooms with exactly the T2a-ext and T2a-B15 settings (40 runs).
3. Recompute the frozen T2a verdicts at B = 10 and B = 15 over 10 halos, and the frozen T3 criterion using the new LPT B = 15 values for halo01–03 against the unchanged conv-merge.
4. Report pre-fix and post-fix side by side. The post-fix numbers supersede the pre-fix ones as the result of the frozen tests.
5. Oracle zooms are not rerun, to keep the matrix small. Oracle numbers stay pre-fix and are flagged as such.

**T4** runs only with the fixed generator.

### Design pivot (2026-11-11, proposed by T. Abel and supported by T1–T4): nested N-body levels inside, LPT only as isolated boundary conditions consistent with the PANPHASIA universe
**The evidence:**
- **T1 swap experiments:** the error comes from **zone-S LPT trajectories** (4e-2), not from the far-field table (3e-3, later fixed to ~2e-5 against Ewald).
- **T2a:** a larger N-body buffer (B = 15) fixed the failures. A wider LPT shell (auto width) did not help.
- **T3:** coarse N-body particles are 1.2–3× more accurate near the region than the LPT outside.

**Revised design ("hybrid"):**
- **Fine N-body region:** zone N_f.
- **Nested coarse N-body levels:** 1–2 levels, mass ratios 8 and 64, as in MUSIC's level layout, out to a Lagrangian truncation radius R_T.
- **Beyond R_T:** the zone-S taper and the far-field table supply **isolated boundary conditions** for the finite region. The table is computed from the PANPHASIA universe; for tests, from the periodic parent box including its remainder and images.
- **What this removes:** the coarse periodic box. The simulated volume is finite, and modes larger than any simulated box enter through the table.

**This is the method's contribution:** zooms embedded in an arbitrarily large PANPHASIA volume at the cost of a finite isolated region. The lack of long modes in small boxes was shown in the T4 scouting run: 26–60 % of σ² missing at 10–50 R_L in 2 h⁻¹Mpc.

### T6 hybrid test (FROZEN 2026-11-11, before any run; GPU only)
**Targets:** halo01–03 of the T2a universe.

**Fine region:** zone N at B = 10, R_N = R_L + 10, where the pure LPT outside failed T2a.

**Coarse levels:** the parent's particles merged by mass, centre of mass and momentum, using WP-J's conv-merge code.
- 2³ merges for R_N ≤ s < R_2 = R_N + 0.5 (R_T − R_N);
- 4³ merges for R_2 ≤ s < R_T.

**Truncation radius:** R_T ∈ {1.5, 2, 3} × R_N.

**Beyond R_T:**
- the table from the fixed GPU generator, with its region radius set to R_T;
- w = 0.64 R_T, t = 4h, 3LPT, k_c = 0.245, n = 6, l_max = 24, N_t = 16.

**Zoom settings:** the reference PM as in T2a and T3 (same h, matched kernel, parent-coordinate mode, N∪S images, the parent's step list).

**Comparison:** conv-merge with the same fine region (B = 10) and the same level layout extended over the whole periodic box, 3 runs. In total there are 9 hybrid and 3 conv-merge runs.

**Criteria:** C1–C6 as defined in T2a, against the parent. C3 is not evaluable.
- **T6 passes at R_T** if, for every (C, z), the hybrid median over the 3 halos is ≤ 1.5 × the conv-merge (B = 10) median, or ≤ 0.25 × the T2a threshold.
- **The result** is the smallest R_T that passes.
- **Also reported:**
  - the frozen T2a verdict for the hybrid at each R_T;
  - particle counts and isolated mesh size against conv-merge;
  - contamination: coarse particles within R_200, 2 R_200 and the fine-region sphere.

### T5 (FROZEN 2026-11-11, before any analysis): several zooms in one PANPHASIA universe, consistent with the parent
**Runs:** no new runs. The post-fix T2a B = 15 LPT zooms (10 halos, one universe) and the T6 hybrid runs are analysed.

Per zoom, at z = 1, 0.5 and 0:
- **E1, bulk flow:** the mass-weighted mean momentum of the zone-N (fine) particles, zoom against parent. |Δp̄| ≤ 0.02 |p̄_parent|.
- **E2, tide:** the traceless tidal tensor at the target centre from all mass outside the target's Lagrangian radius R_L, by direct sum.
  - In the zoom: particles plus zone-S elements plus the far table.
  - In the parent: particles.
  - Pass: ‖ΔT‖ R_200 ≤ 1e-3 g_self(R_200), with g_self = G M_200/R_200² in reduced units.
- **E3, positions:** C1, as frozen.

**T5 passes** if the medians over the 10 zooms pass E1–E3 at all z, and no single zoom exceeds 3× a threshold. Per-zoom values are reported.

### T6 result (2026-11-11, WP-N, `reports/zoomlpt/T6.md`): PASS at R_T = 2 R_N; the hybrid matches the conventional nested zoom with 8× fewer particles
**Setup:** halo01–03, with a fine region at B = 10. Coarse 2³/4³ merged levels extend to R_T, and the LPT table lies beyond.
- Blocks are assigned by their centre. Straddling blocks stay fine, so the particle set tiles s < R_T exactly.
- Mass, momentum and displacement moment are conserved to 2e-14.

Medians over 3 halos:

| R_T | C1 at z = 0 (h) | C2 (z = 1 / 0.5 / 0) | C4 at z = 0 (h) | C5 at z = 0 (h) | C6 at z = 0 | T6 |
|---|---|---|---|---|---|---|
| 1.5 R_N | 0.037 | **0.0116** / 0.0068 / **0.0312** | 0.026 | 0.026 | 0.0212 | FAIL (C2) |
| 2 R_N | 0.047 | 0.0051 / 0.015 / 0.010 | 0.044 | 0.039 | 0.0222 | **PASS** |
| 3 R_N | 0.045 | 0 / 0.0058 / 0.0144 | 0.044 | 0.031 | 0.0217 | PASS |
| conv-merge, full box | 0.054 | 0.0068 / 0.024 / 0.0097 | 0.052 | 0.040 | 0.0222 | – |

- **The T2a verdict at this fine-region size (B = 10) fails for conv-merge itself** (C6 = 0.022 at z = 0; C2 at z = 0.5). The binding limit is the size of the fine region, not how the outside is represented.
- **Particles:** 29–34k at R_T = 2 against 280–284k for conv-merge, i.e. 8.4× fewer. The isolated mesh is 138³ against 256³.
- **Wall clock:** per step the hybrid is slower in this 500 h⁻¹Mpc box, 17–20 ms against 3.6 ms. That is the Hockney padding plus the N∪S image solves, which are a periodic-parity cost absent in production.
- **Contamination:** 0 coarse particles within 2 R_200 in all runs. The fine sphere holds 22–43 % coarse mass at z = 0 in both hybrid and conv-merge.
- **Caveats:**
  - The 1.5 vs 2 boundary rests on C2, i.e. single-halo FoF flips; halo01 flips in every run.
  - The sharp edge at R_T forces a skin of ~15–22k fine particles at the surface.

**Decision (D-levels):**
- **Production design:** fine N-body region; coarse N-body levels with mass ratios 8 and 64 out to R_T = 2 R_N; LPT-table isolated boundary conditions beyond.
- At this size it is as accurate as a full periodic nested zoom.
- The gain is in particle count and in freedom from the box. It is not wall clock at this box size.

### T5 result (2026-11-11, WP-N, `reports/zoomlpt/T5.md`): FAILS as frozen through E2 (tide) at z = 0, a criterion-design error; the far-field tide itself passes
10 zooms at B = 15, after the fix:

| z | E1 bulk flow, median / max | E2 tide, median / max | E3 = C1 (h), median / max |
|---|---|---|---|
| 1 | 0.015 / 0.029 | 1.5e-4 / 0.018 | 0.019 / 0.030 |
| 0.5 | 0.017 / 0.031 | 6.5e-4 / 0.24 | 0.026 / 0.050 |
| 0 | **0.022** / 0.090 | **0.48** / 10 | 0.033 / 0.061 |

Thresholds: E1 0.02, E2 1e-3, E3 0.1 / 0.1 / 0.25 h.

**FAIL as frozen:**
- the E1 median at z = 0 (by 9 %);
- the E2 median at z = 0;
- the 3× cap, through E2 at every z (halo07) and E1 at z = 0 (halo05, 0.09).

**E2 is ill-posed as frozen:** "all mass with s > R_L" includes the halo's own outer members, which by z = 0 sit within 1 cell of the target centre. The unsoftened 1/r³ sum is then dominated by near-field N-body noise.
- **The far-field part passes:** the table's l = 2 tide reproduces the parent's far-zone tide to ≤ 2.1e-4.
- **Post-hoc variants** (excluding r < R_200, or Plummer ε = h) still miss at z = 0: 3.8e-3 and 2.1e-3.
- **E2 was also referenced** to a minimum-image parent sum, not Ewald. The periodic difference was not quantified.

**Reading:**
- The zooms keep their bulk flow to ~2 % and their positions (E3) well within thresholds.
- The table's tide is accurate.
- The near-field tidal tensor at a collapsed halo's centre is not a meaningful consistency metric at PM resolution.

### T2a-fix / T3-fix result (2026-11-11, WP-M, `reports/zoomlpt/T2a_T3_fix.md`): no verdict changes
**Reruns:** 20 tables regenerated with the fixed GPU generator (3.3 s each) and 20 LPT zooms rerun. The oracle values stay pre-fix and are flagged.

**T2a at B = 10:** still FAIL.
- C2 at z = 1: 0.0318 → 0.0318. C2 at z = 0.5: 0.0111 → 0.0107. C6 at z = 0: 0.0255 → 0.0256.

**T2a at B = 15:** still PASS.

**C5 drift medians (h):**

| | z = 1 | z = 0.5 | z = 0 |
|---|---|---|---|
| B = 10, pre-fix | 0.016 | 0.022 | 0.032 |
| B = 10, post-fix | 0.018 | 0.027 | 0.038 |
| B = 15, pre-fix | 0.020 | 0.028 | 0.038 |
| B = 15, post-fix | 0.020 | 0.028 | 0.037 |

**T3:** still FAIL, with 6 failing cells after the fix instead of 5. C5 at z = 0.5 now fails too. The LPT/conv-merge ratio in C5 is 2.06, 1.74 and 1.26 at z = 1, 0.5 and 0.

**The dipole fix does not remove the LPT drift excess.** Per-halo C5 changes are of both signs and up to 0.012 h, larger than the predicted 0.005–0.008 h.

**This comparison is confounded:**
- pre-fix tables: CPU Float64 with mesh_factor 2;
- post-fix tables: GPU Float32 with the auto mesh.

The source of the drift excess stays open: likely the LPT outside itself (zone S and the l = 1 far field), not the table.

### T4 result (2026-11-11, WP-M, `reports/zoomlpt/T4.md`): PASS as frozen, τ_crit = 0.4, at the edge of the grid
**τ_pass per target:** A1 0.5, A2 0.4, B1 0.7, B2 0.5. That gives **τ_crit = 0.4** (set by A2), the lowest value in the grid, so A2's margin is not bracketed.

**r(τ_crit)/R_L:** 5.35, 6.73, 4.32 and 6.59; median 6.0. That is below report L's 7–10 and close to WP-F's z = 20 scouting medians.

**What sets the cut-offs:**
- **C1, C4 and C5 are ≤ 0.01 h in every cell,** 10–50× below the thresholds. The one exception is A2 at τ = 0.7, z = 25, where C1 = 0.31 h: a shrinking-sphere jump on a 5-particle group, while C4 and C5 there are 0.002 h.
- **C2 at z = 20** is ≤ 0.016.
- **Every τ_pass cut-off is set by frozen C6 at z = 20.**
  - Failing cells: A1 at τ ≥ 0.6, A2 at τ ≥ 0.5, B2 at τ ≥ 0.6.
  - The zone-N-only C6 variant (not frozen) is ≤ 0.0087 in every cell. With it τ_crit would be 0.6 (post hoc).
  - As in T2a, the frozen C6 includes parent material from outside zone N inside the sphere. There is no oracle in T4 to confirm this attribution.

**The k_c = 0.2 k_Nyq diagnostic:** passes everywhere, with equal or larger errors than the primary filter.

**Expansion validity:** the ratio falls to 0.68–1.02 at z = 20. Again, it does not limit accuracy.

**Cost:** zoom meshes of 58–174³, 0.5–2 GiB, 1–11 s per run; tables 31 s each. About 23 GPU-minutes for all of A and B.

**Deviation:** the frozen spec required a CPU-generator check of one T4 table. It was not done, since CPU runs are excluded and a 512³ CPU table is impractical. GPU-versus-CPU agreement was established at Np ≤ 256 (WP-K).

**Reading:**
- At z = 20 the LPT outside reproduces minihalo trajectories, centres and drift to ≤ 0.01 h with regions of only 4–7 R_L.
- The frozen region rule is τ = 0.4, which corresponds to 4.3–6.7 R_L for these targets in this box.
- The binding criterion is the frozen C6, which partly measures inflow from beyond R_N rather than zoom error.
- T4 is not a stringent test of LPT accuracy. Apart from C6, every threshold is met by more than 10×, so tighter, minihalo-appropriate criteria would be needed to discriminate further.

### T4 parent results and the filter decision (2026-11-11, WP-L, `reports/zoomlpt/T4_parent.md`; decided before any T4 zoom)
**The parent:**
- 512³, L = 1 h⁻¹Mpc, PANPHASIA `[Panph1,L9,(211,347,431),S1,CH-999,VESPA_T4_L1]`, CLASS, ZeroRadiation = yes. MUSIC's D₊ matches `growth_D` to 6 digits.
- GPU, 85 ms/step, 11 GiB of device memory.
- The initial conditions use a de-aliasing extension of 5N/4 instead of 3N/2 (memory). At 256³ that costs ≤ 5e-5 h in x.

**The chaos floor:** ≤ 5e-6 h in C1, C4 and C5; C6 ≤ 2.5e-3.

**Targets** (z = 20):

| target | particles | mass (M☉) | R_L (h⁻¹kpc) |
|---|---|---|---|
| A1 | 194 | 1.84e5 | 7.0 |
| A2 | 133 | 1.26e5 | 6.2 |
| B1 | 1317 | 1.25e6 | 13.3 |
| B2 | 935 | 8.85e5 | 11.9 |

All are isolated by more than 0.2 h⁻¹Mpc.

**Region radii, median r_τ/R_L:** 5.97, 4.93, 3.99 and 3.14 at τ = 0.4, 0.5, 0.6 and 0.7.
- This is lower than report L's 7–10, for two reasons: D(20) = 1.47 D(30), and the box lacks long modes. Beyond 10–20 R_L, D·δ̄ even goes negative.
- All regions are feasible; the largest R_S is 0.13 L.

**C2 is vacuous where the targets are not yet halos:** at z = 30 for all four, and at z = 25 for A1 and A2. Those cells are not evaluable, and τ_pass uses the evaluable cells only.

**The filter (decided):** the frozen report-I rule has no solution, because D σ_lin over all box modes is only 0.666 < 0.82.
- The rule exists to keep the modes LPT can carry. When even the full field stays below the threshold, the binding limit is numerical: the GPU nLPT at Np = 512 has no 3/2 de-aliasing and is accurate only for k_c ≤ 0.4 k_Nyq.
- **Primary: k_c = 0.4 k_Nyq, n = 6.**
- **Labelled diagnostic:** k_c = 0.2 k_Nyq at each target's τ_pass, 4 runs.

**Order:** before the T4 zooms, WP-K's l = 1 investigation must report. If it changes the tables, T4 uses the fixed generator.

### GPU table generator (2026-11-11, WP-K, `reports/zoomlpt/T0_generator_gpu.md`)
`generate_table(...; device = :gpu, lean = true)` runs in Float32 on the device: a warp-per-chunk direct sum with Kahan accumulation, the PCS remainder and image correction with CUFFT, and the device nLPT (DiscoDJNative CUDA).

**Agreement with the CPU table:** ≤ 1e-5 rms(g_N) for D ≥ 0.02. Float32 leaves an absolute floor of ~2e-7 rms ψ₁, which grows as 1/D, about 4e-5 at D = 0.005. Frame and zone S are identical.

**Cost:**
- Np = 256: 2.8 s, against ~3300 s on the CPU.
- Np = 512: 31 s, within the 20 GiB cap.

**Remainder mesh** (new default `mesh = :auto`): the far-field error depends only on the margin in mesh cells between the projection sphere and the nearest remainder source. Require ≥ 8 cells, and skip even-integer ratios M/Np, which put elements on mesh nodes. That replaces mesh_factor 3 (1536³ at Np = 512) with M ≈ 84.

**Limits:**
- At Np = 512 the de-aliasing (3/2 rule) grid does not fit, so nLPT runs term by term on the 512³ grid. It is accurate only for **k_c ≤ 0.4 k_Nyq**, a constraint on the T4 filter.
- The GPU path does not support l_max > 31, order > 3, or `auto_shell_width` with `lean`.

**Open, assigned before T4:** a uniform l = 1 table-against-Ewald difference of 2.7e-3 g_N in a wide, off-centre geometry. It predates the port. A uniform error maps onto C5 drift, so it may contribute to the LPT drift in T2a and T3 (3–4× the oracle's).

### T4 setup and calibration criterion (FROZEN 2026-11-11, before any T4 run; GPU only, reduced matrix)
**Goal:** calibrate the local region criterion for high-z minihalos, where scale separation is weakest.

**Parent:**
- the reference PM (CIC + 4th-order FD), periodic, on the GPU in Float32; L = 1 h⁻¹Mpc, 512³ particles on a 512³ mesh;
- Planck 2018 EE+BAO+SN, CLASS, σ₈ normalisation as in T2a;
- δ from a MUSIC2 PANPHASIA unigrid run with a fresh descriptor, using **ZeroRadiation = yes**. That makes MUSIC's D₊ match the matter + Λ growth of `parent_ics` (see the T3 conv-MUSIC finding);
- 2LPT initial conditions at z = 200, with 200 steps in ln a, segmented to land on z = 30, 25 and 20;
- a chaos-floor rerun as in T2a.

**Targets** (FoF b = 0.2 at z = 20):
- 2 halos of 1–3e5 M☉ (≳ 200 particles);
- 2 halos of 0.8–2e6 M☉.
- The most isolated candidate in each mass bin is chosen (largest distance to a more massive halo), so the region does not engulf a bigger neighbour.

**Zoom:**
- **Region:** R_N = r_τ, the radius where D(z = 20)·δ̄_lin(< r) about q_c (top-hat, from the realization's own δ) first falls below τ, with τ ∈ {0.4, 0.5, 0.6, 0.7}. No extra buffer.
- **Shell and far field:** w = 0.64 R_N (T1a), t = 4h, 3LPT outside, super-Gaussian n = 6 filter at Λ(z = 20) from the report-I rule (D σ_lin(k < Λ) = 0.82, evaluated with this box's spectrum), l_max = 24, N_t = 16 in D from z = 200 to 20.
- **Tables** from the GPU generator (WP-K), checked against the CPU generator on one smaller case.
- **Settings as T2a:** same mesh spacing, matched kernel, parent-coordinate mode, N∪S images, and the parent's step list.
- **No oracle zooms in T4** (reduced matrix): 4 targets × 4 τ = 16 LPT zooms.

**Measured:** C1–C6 as defined in T2a against the parent, at z = 30, 25 and 20. The T2a thresholds apply, with z = 20 taking z = 0's threshold and z = 30 and 25 taking those of z = 1 and 0.5. C3 is expected to be not evaluable (R_200 ≈ 1 cell) and is reported as such.

**Calibration criterion (T4):**
- For each target, τ_pass is the largest τ in the grid for which every evaluable criterion passes at all three outputs.
- **τ_crit = min over targets of τ_pass.**
- **T4 passes** if τ_crit exists in {0.4, …, 0.7}, i.e. the local criterion yields a working region for every target.
- **Reported:** τ_crit; r(τ_crit)/R_L per target, compared with report L's 7–10 R_L prediction and WP-F's scouting medians; zoom cost per target.
- **T4 fails** if some target fails even at τ = 0.4.

### PM reference solver facts that bound later gates (T0, WP-B)
- **Pair force:** isolated CIC + 4th-order finite difference is ≤ 1 % median beyond ~6 cells (2 % at 4 cells).
- **Pancake:** the linear Zel'dovich pancake reaches ~7e-4 with 80 steps. Near shell crossing the error is 1/n_x mesh-limited, 0.15 cells.
- **Consequence for T1 and T2a:** zoom and parent must use the same solver and the same step sequence. Their difference is the quantity gated, not either one against analytic LPT.
- **FFTW:** threaded FFTW.jl crashed at 16 threads here, so the PM uses fft_threads = 1 by default.

## Decisions pending measurement (each becomes a dated subsection with its numbers)

| Decision | Measured in | Criterion (fixed before the measurement) |
|---|---|---|
| D-lmax: l_max(w/R_N) | T0 (random and analytic) and T2a (real LPT) | reconstructed against direct sum of zone F at all points of zone N: max \|Δg\| ≤ 10⁻³ g_self(R_N) |
| D-schema: HDF5 layout | T0 (draft below) | (l_max+1)² × N_t doubles for F; S elements stored |
| D-filter: n, k_c | T2a | the S+F field error against parent N-body, minimised; smallest grids |
| D-region: local criterion | T2 (clusters), T4 (minihalo) | edge where D·δ̄_lin(<r) + tidal margin < τ (start τ = 0.6) plus buffer; τ and the buffer calibrated |
| D-order: 2LPT or more | T2a | 2LPT error ≤ 2 × 7LPT error for the zone-S+F field, else upgrade |
| D-levels: one N level or two | T3/T4 | cost against accuracy |
| D-edge: shell width w | T1/T2a | spurious edge force ≤ 10⁻³ g_self; w minimal |
| D-frame: LPT centre of mass adequate | T2 | target drift relative to the parent ≤ 0.1 × the softening, or add a correction |

## Draft storage schema (`zoomlpt-table/1`)

```
/                     attrs: schema="zoomlpt-table/1", created, checksum (SHA-256 over all datasets, canonical order)
/units                attrs: length="comoving Mpc/h", potential="reduced: lap(Phi)=delta", time="D (D(a=1)=1)"
/cosmology            attrs: Omega_m, Omega_b, Omega_L, H0, sigma_8|A_s, n_s, w_0, w_a, m_nu, ...
/provenance           attrs: panphasia_descriptor, music2_build (MusicLib.build_info()),
                             music2_config_inside (text), music2_config_outside (text), zoomlpt_git
/region               attrs: q_c[3], R_N, R_S, criterion params; datasets: none
/filter               attrs: kind="supergauss", n, k_c
/lpt                  attrs: order, levels (offsets, sizes, dx per level)
/time                 D[N_t], lna[N_t], interp="chebyshev|cubic", domain
/frame                x_c[3,N_t], dx_c_dD[3,N_t], frame_accel[3,N_t]   (all at the D nodes)
/far                  alm[(l_max+1)^2, N_t]  (real Racah basis, index l^2+l+m), l_max, R_valid[N_t]
/shell                q[3,N_S], V[N_S], psi1[3,N_S], psi2[3,N_S] (, psi3...)    zone-S elements
/inside_lpt (opt.)    the same for zone N (diagnostics, T1 reference)
```

The far-field block is tiny, e.g. 400 × 64 doubles. The shell dominates the file at about 10 floats per element.

## Stages and gates

The gates are those of the task prompt. **The pass criteria for T2–T5 are frozen in this ADR, in a dated commit, before any T2–T5 result is looked at.**

- **T0** (CPU, seconds):
  - multipoles against direct sum;
  - table interpolation;
  - frame transform;
  - isolated Hockney solve against direct sum (a few hundred particles);
  - a uniform ball stays uniform;
  - periodic PM Zel'dovich growth;
  - MUSIC2 PANPHASIA field extraction, with phase identity across transfer functions and levels.
- **T1:** in the linear regime, the region follows LPT to 10⁻⁴; a pancake crosses the edge; no spurious edge forces.
- **T2a:** the reference PM, parent box against the zoom, the main gate. T2b repeats it in BlockAMR.
- **T3:** against a conventional MUSIC2 nested zoom in Vespa, with the same hierarchy.
- **T4:** a minihalo at z ≈ 20–30; the local criterion is calibrated here.
- **T5:** several zooms in one PANPHASIA universe.

## Work packages (current)

- **WP-A** `multipoles.jl timetable.jl ball.jl schema.jl` and their tests: the T0 mathematics and storage.
- **WP-B** `pm.jl` and its tests: the reference PM (isolated Hockney and periodic, CIC, comoving KDK) and its T0 gates.
- **WP-C** `musicfields.jl` and `scripts/`: MUSIC2/PANPHASIA extraction. It covers δ_lin, ψ₁ and ψ₂ separately, the filtered transfer function, nested-level geometry, and conventions checked against DiscoDJNative.

## References

Citations are to be verified on ADS before the final report. Those of report L are already verified.

- Hahn & Abel 2011, MNRAS 415, 2101
- Jenkins 2013, MNRAS 434, 2094
- Tassev, Zaldarriaga & Eisenstein 2013, JCAP 06, 036
- Tassev et al. 2015, arXiv:1502.07751
- Leclercq et al. 2020, A&A 639, A91
- Michaux et al. 2021, MNRAS 500, 663
- Hockney & Eastwood 1988, *Computer Simulation Using Particles*
