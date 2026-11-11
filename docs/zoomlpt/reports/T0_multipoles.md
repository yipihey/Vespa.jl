# T0 (WP-A): multipoles, time tables, ball bookkeeping, storage

Code: `lib/ZoomLPT/src/{multipoles,timetable,ball,schema}.jl`; tests `lib/ZoomLPT/test/test_{multipoles,timetable,ball,schema}.jl`.
Measurement scripts (not in git, `reports/` is untracked scratch): `scripts/lmax_measure.jl`, `scripts/timetable_bench.jl`, `scripts/make_figs.py`; raw curves `lmax_curves.csv`.
Everything below is **as measured**; these are inputs to the D-lmax / D-time ADR decisions, not decisions.

## 1. Conventions as implemented

Real solid harmonics, Racah normalisation, flat index `l^2+l+m+1`, m = -l..l:
R_lm = sqrt(4π/(2l+1)) r^l Y_lm, I_lm = sqrt(4π/(2l+1)) r^-(l+1) Y_lm (R_00 = 1, R_1(-1,0,1) = (y,z,x)).
Addition theorem, all 2l+1 real terms once each (**weight 1, no factor 2**):
1/|x-x'| = Σ_lm R_lm(x) I_lm(x'), |x|<|x'|. Tested to < 1e-13 (lmax = 45).
Interior coefficients a_lm = -(1/4π) Σ V_j I_lm(x_j) (Φ̂ = Σ a R); exterior b_lm = -(1/4π) Σ V_j R_lm(x_j) (Φ̂ = Σ b I). g = -∇Φ̂.

## 2. l_max needed (criterion: max |Δg| ≤ 1e-3 · R_N/3 over all |x| ≤ R_N, Δg = series − direct sum)

g_self(R_N) = R_N/3 (reduced self-gravity of a uniform-density ball at its edge). ρ = R_N/d_min, d_min = min element distance from the centre.
(a) one point mass at d_min with V = 4πd_min³/3 (the mass of the mean-density d_min-ball; (a') ten times lighter);
(b) 1e5 elements in 1..4 R_S, lognormal weights (σ = 1, mean = uniform) + 4 clumps (V = 0.05 each, Gaussian σ = 0.04 R_S, at 1.12 R_S);
(c) jittered cubic lattice shell 1..4 R_S (6.4e4 elements, h = 0.16 R_S, full-cell jitter). Direct sums use the elements only (the uniform background shell exerts no force inside).
Evaluation points: surface of R_N (incl. the direction of the nearest element) plus interior radii.

| R_N/d_min | (a) point mass | (a') ×0.1 | (b) clumpy | max\|g_direct\|/g_self (b) | (c) jittered | max\|g_direct\|/g_self (c) |
|---|---|---|---|---|---|---|
| 0.30 | 9 | 7 | 5 | 0.38 | 5 | 0.017 |
| 0.40 | 12 | 10 | 7 | 0.31 | 6 | 0.016 |
| 0.50 | 17 | 13 | 8 | 0.28 | 7 | 0.019 |
| 0.60 | 23 | 18 | 11 | 0.27 | 9 | 0.024 |
| 0.70 | 34 | 27 | 17 | 0.28 | 14 | 0.033 |
| 0.80 | 58 | 47 | 28 | 0.32 | 25 | 0.048 |
| 0.85 | >80 | 68 | 39 | 0.38 | 38 | 0.060 |
| 0.90 | >80 | >80 | 61 | 0.54 | 66 | 0.108 |
| 0.95 | >80 | >80 | >80 | 0.83 | >80 | 0.457 |

![curves](T0_lmax_curves.png)

**Rate and rule of thumb.** The error decays geometrically with ratio ρ per degree (fitted: 0.322, 0.422, 0.521, 0.618, 0.715, 0.813, 0.862 for ρ = 0.3 … 0.85; slightly above ρ because of the (l+2) prefactor). Empirically, for a mass M_eff (in units of the mean-density d_min-ball, 4πd_min³/3) nearest the edge:

  err(L)/g_self ≈ M_eff · (L+2) ρ^(L-1) / (1-ρ)

This is exact to a few % for (a) (M_eff = 1.02 fitted; 0.95–1.05). l_max is the smallest L with err ≤ 1e-3. For the distributed cases the effective M_eff is ≈ 1.5e-3 (b; spread 0.6e-3–6.7e-3) and ≈ 1.3e-3 (c): the nearest single elements/clump, not the total far-zone mass, set the error. Because of the geometric form l_max depends on ρ much more than on M_eff: l_max ≈ ln(M_eff·(L+2)/((1-ρ)ρ) / 1e-3)/ln(1/ρ); a factor 1000 in M_eff costs ln(1000)/ln(1/ρ) degrees (10 at ρ = 0.5, 31 at ρ = 0.8). Practical numbers: ρ ≤ 0.5 → l_max ≈ 8–17; ρ = 0.7 → 14–34; ρ = 0.8 → 25–58; ρ ≥ 0.9 impractical (> 60 for realistic far zones, >80 for a heavy neighbour).

(c) is **not** ≈ 0 against the direct element sum: the shot noise of single h³ elements at the inner edge gives |g|/g_self ≈ 2–5 % at ρ ≤ 0.8 (1.6e-2 absolute / R_N-scaled), and the series must reproduce that (it does, at l_max 5–38). Only the idealised uniform shell (all elements → continuum) has zero l ≥ 1 field. In the real method the elements near R_S are the S-zone, deposited explicitly; the series then only needs to follow what lies beyond R_S, i.e. the effective d_min is larger by the shell width, which is exactly the D-lmax(w/R_N) trade (ρ = R_N/(R_S − Ψ_max)).

## 3. Time tables in D (l ≤ 20 of an LPT-moving shell)

Test function: elements uniform in Lagrangian shell R_S..3R_S (2e4, equal V), x(D) = q + Dψ1 + D²ψ2, 50 random plane waves each (wavelength 3–10 R_S, ψ1 curl-free, max|Dψ1| = 0.3 R_S at D = 1, max|ψ2| = 0.3 max|ψ1|), D ∈ [0.01, 1], l = 1..20.
Errors on a dense validation grid (240 D values): a_lm: max over D of per-l block 2-norm error / max over D of the block norm, worst l; g: max over D and 100 directions of |Δg| / max |g|, evaluated at |x| = 0.8 R_S (beyond the nearest displaced element, truncated series as is) and 0.6 R_S.

| N | Cheb-D a_lm | Cheb-lnD | Cubic-D | Cubic-lnD | Cheb-D g(0.8) | Cheb-lnD g(0.8) | Cubic-D g(0.8) | Cheb-D g(0.6) |
|---|---|---|---|---|---|---|---|---|
| 8 | 2.1e-4 | 3.4e-2 | 3.2e-3 | 1.4e-1 | 1.5e-5 | 5.4e-3 | 3.5e-4 | 2.5e-7 |
| 10 | 8.9e-6 | 1.1e-2 | 1.4e-3 | 9.2e-2 | 5.5e-7 | 1.3e-3 | 1.5e-4 | 7.2e-9 |
| 12 | 2.2e-7 | 3.5e-3 | 6.9e-4 | 6.3e-2 | 1.7e-8 | 3.6e-4 | 7.3e-5 | 2.1e-10 |
| 16 | 2.1e-10 | 2.9e-4 | 2.3e-4 | 3.2e-2 | 9.3e-12 | 2.6e-5 | 2.4e-5 | 1.1e-13 |
| 20 | 1.6e-13 | 2.0e-5 | 9.5e-5 | 1.8e-2 | 8.0e-15 | 1.7e-6 | 9.8e-6 | 2.5e-15 |
| 32 | 8.4e-15 | 2.6e-9 | 1.4e-5 | 4.9e-3 | 5.4e-15 | 2.1e-10 | 1.5e-6 | 4.5e-15 |
| 64 | 9.5e-15 | 1.1e-14 | 8.5e-7 | 5.1e-4 | 5.5e-15 | 5.2e-15 | 8.6e-8 | 4.7e-15 |

(full 10-row table in `tt.out`; not-a-knot cubic.) ![timetable](T0_timetable_err.png)

Chebyshev in D converges spectrally (a_lm(D) is analytic in D; x(D) is quadratic) and to machine precision by N ≈ 20. Chebyshev in ln D is much worse (the function is not smooth in ln D over two decades), cubic splines only O(N^-4) (extrapolating the N^-4 trend, N ≈ 200 for 1e-8 in D; far worse in ln D).
**Recommendation: ChebTable in D, N = 16** (a_lm error 2e-10, g error 1e-11; N = 12 already gives 2e-7/2e-8, which is ≥ 10³× below the 1e-3·g_self l_max budget, storage N × (l_max+1)² doubles, e.g. 16 × 1681 × 8 B = 215 kB at l_max = 40). Caveat: tested for 2LPT motion x(D) (analytic in D); re-check if the table later includes D-dependence that is not smooth (shell-crossing, edge growth).

## 4. Ball bookkeeping (uniform lattice ball + analytic δ=-1 ball)

Analytic: inside Φ̂ = R²/2 − r²/6, g = (x−c)/3; outside Φ̂ = R³/(3r), g = R³(x−c)/(3r³) (outward, the hole repels). Laplacian −1 inside, 0 outside, C¹ at R (FD tests).
Lattice: h³ point volumes at lattice sites with |q| < R = 1; direct summation (N up to 1.4e5). Residual of lattice + analytic ball at body-centred sites (where the periodic lattice field vanishes by symmetry), |g|/g_self(R) = |g|/(R/3):

| 1/h | N elements | max, depth 0.25R | rms, depth 0.25R | max, depth 3h | rms, depth 3h |
|---|---|---|---|---|---|
| 6 | 895 | 1.2e-2 | 6.6e-3 | 3.5e-3 | 2.4e-3 |
| 8 | 2103 | 1.3e-2 | 4.4e-3 | 5.4e-3 | 2.4e-3 |
| 12 | 7123 | 5.8e-3 | 1.7e-3 | 5.8e-3 | 1.7e-3 |
| 16 | 17071 | 4.4e-3 | 1.1e-3 | 7.4e-3 | 1.6e-3 |
| 24 | 57747 | 2.2e-3 | 4.3e-4 | 7.0e-3 | 9.4e-4 |
| 32 | 137059 | 1.6e-3 | 3.4e-4 | 6.7e-3 | 7.6e-4 |

At fixed absolute depth the residual falls roughly like h^1.3 (max) – h^1.5 (rms). At fixed depth 3h the **max does not fall** (saturates at ≈ 0.7 % of g_self: the roughness of the lattice edge is the limit, as anticipated); the rms falls ≈ h^0.7. Potential residual (not mean-subtracted) ≲ 8e-3 at 1/h = 8, 6e-4 at 1/h = 32. The 0.7 % edge floor is relevant for the D-edge criterion (1e-3 g_self): a sharp lattice-sampled edge of the S/N interface is not by itself good enough at 3h; depth ≳ 0.25 R_S is needed, or a smoothed edge (WP-B/T1).
