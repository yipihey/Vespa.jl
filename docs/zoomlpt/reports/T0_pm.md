# ZoomLPT WP-B: reference PM, T0 gates

Code: `lib/ZoomLPT/src/pm.jl` (+ `pm_cosmo.jl`, `pm_mesh.jl`, `pm_sim.jl`); tests `lib/ZoomLPT/test/test_pm.jl`
(51 tests, ~19 s at `-t 16`; `ZOOMLPT_PM_REPORT=1` prints all numbers below).

## Conventions
- Reduced potential, `∇²Φ̂ = δ`; `acc = g = −∇Φ̂`. `dx/da = p/(a³E)`, `dp/da = (3/2) Ωm g/(a²E)` (re-derived in `pm.jl`), `p = a²dx/dt`, H0 = 1.
- KDK in **ln a**: half kick to the geometric midpoint, full drift over `[a, a_next]`, half kick; drift ∫da/(a³E) and
  kick ∫da/(a²E) by 10-point Gauss-Legendre on each sub-interval; one force evaluation per step (end force cached).
- Growth: `growth_D`, `growth_f`, `growth_dDda` from RK4 integration of the ODE in ln a (from a = 1e-6, D(1) = 1);
  checked against `D ∝ E ∫ da/(aE)³` to 1e-6 (ΛCDM) and `D = a` to 1e-9 (EdS).
- Mesh nodes at `origin + (i-1) h`; CIC deposit/interpolate with the same kernel (no self-force, momentum-conserving).
  Mesh holds ρ/ρ̄ (V_j/h³ weights). Periodic: k = 0 dropped; isolated: source is ρ (not δ), the −1 background is the analytic ball.
- Periodic Poisson: continuous Green's function `−1/k²` (optional Gaussian `exp(−k²s²/2)` via `soft`; optional `deconvolve` = divide by CIC window², see below).
  Grids may be non-cubic `(Nx,Ny,Nz)` in periodic mode (needed for 64x4x4 pancakes).
- Isolated Poisson: Hockney, padded to `Np³`, `Np` = smallest 2^a3^b5^c ≥ 2N+4 (so the potential is exact on the 2 ghost layers the
  FD needs). `G(r) = −1/(4π r)` sampled at node separations (minimum image on the padded mesh); `G(0) = −c0/(4π h)`,
  `c0 = ⟨1/|x|⟩` over the unit cube `= 3 ln(2+√3) − π/2 = 2.3801` (potential at the centre of a uniform cell; tested). `soft` = Plummer ε.
- Force: 4th-order centred FD of Φ̂ (`[8(f₊₁−f₋₁) − (f₊₂−f₋₂)]/12h`), then CIC.
- Open mode: both CIC nodes must lie in `[margin, N−1−margin]` (default margin = 1) else an error with the count.
- Hooks: `extra_source!(rho,a)`, `extra_accel!(acc,x,a)` (acc in reduced units), `ball=(center=c|a->c, R=R)` analytic δ=−1 ball:
  `g = +r/3` inside, `R³ r/(3|r|³)` outside (Φ̂ = −r²/6 + R²/2 inside, R³/(3r) outside).

## (a) Isolated Poisson vs direct sum (32³, no softening in the direct sum)
Pair force error (one source, tracer at separation s, random orientation/position, 60 trials):

| s [cells] | 0.5 | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| median | 0.93 | 0.60 | 0.092 | 0.038 | 0.019 | 0.0066 | 0.0040 |
| 99th pct | 0.94 | 0.68 | 0.35 | 0.091 | 0.051 | 0.017 | 0.011 |

(`T0_pair_force_error.png`, 100 trials, more separations.) Large below 2 cells as expected; **≈2 % median at 4 cells, ≲1 % only beyond ~6 cells**
(the expectation "≲1 % beyond 3-4 cells" is not met: two CIC clouds smooth the 1/r² force by ~σ²/r², σ² = h²/3 per axis). 
300 particles (100 in three clumps, 200 uniform; binned by nearest-neighbour distance): NN<1 cell median 0.50 / p99 1.9; 1-2: 0.071 / 0.55;
2-3: 0.011 / 0.040; 3-5: 0.0040 / 0.0080; overall median 0.034.
No periodic image: single particle, tracers out to 22 cells (near the grid edge): `|g| 4π r²` = 0.978 (r=4), 0.9964 (6), 0.9989 (8), 0.9996 (10), 0.9998 (12-14), 1.0000 (22). No image force.

## (b) Periodic Zel'dovich pancake (single mode, h = 1, start a = 0.02, end a = 1)
Metric: `max|x − (q + Dψ)| / max|Dψ|`. Lattice sites sit midway between nodes (`x = i + 1/2`); a node-aligned lattice makes the CIC deposit
kink at each sign change of the displacement (12 % error in the same run).
- **Linear regime** (64x4x4, D(1)A = 1e-3, displacement ≪ 1 cell), `deconvolve = true`:

| steps in ln a | 10 | 20 | 40 | 80 | 160 | 320 |
|---|---|---|---|---|---|---|
| EdS | 4.8e-2 | 1.2e-2 | 3.2e-3 | 8.8e-4 | 3.6e-4 | 2.5e-4 |
| ΛCDM (Ωm=0.31) | 3.4e-2 | 8.8e-3 | 2.2e-3 | 6.7e-4 | 3.2e-4 | 2.4e-4 |

  **Meets ≲1e-3 with 80 steps** (≈ 20 steps per e-fold); validates D(a), f, the p-IC and the drift/kick factors (EdS and ΛCDM).
  Plain CIC (`deconvolve = false`) floors at 3.5e-3 / 3.2e-3 (nx = 64): the CIC window reduces the force on the mode by `sinc⁴(kh/2) ≈ 1 − (kh)²/6`, a ∝ h² growth error.
- **Nonlinear, D(1)A = 0.7** (shell crossing at 1): **the ≲1e-3 target is NOT met**; the error is mesh-limited, independent of the number of steps:
  32³: 7.4e-2 / 4.9e-2 / 4.5e-2 / 4.4e-2 / 4.4e-2 / 4.4e-2 (EdS, 10-320 steps); ΛCDM 4.3e-2 at 320.
  Along the wave (x4x4, 80 steps): nx = 32, 64, 128, 256 → EdS 4.4e-2, 2.0e-2, 9.4e-3, 4.7e-3 (ΛCDM 4.3e-2, 1.9e-2, 9.2e-3, 4.6e-3), i.e. ∝ 1/nx. 
  The absolute error is ≈ 0.15 cell near the density peak (sheets 0.3 cells apart, a CIC force-resolution limit), growing ∝ D·A. 
  `deconvolve` does not help here (the window error is not the limiter).
  (`T0_zeldovich_steps.png`)

## (c) Uniform ball stays uniform (isolated N=40, h=1, lattice |q|<R=10, analytic ball R=10 at the origin, Ωm=0.31, a = 0.02..1, 40 steps)
Aligned lattice (4139 particles): max displacement of particles > 3 cells inside the surface 0.17 cells (1.7 % of R); surface layer (<1.5 cells) 1.15 cells; max |p| = 0.35.
Half-cell-offset lattice (4224): deep 0.145, surface 1.66. Initial |g|: 1e-4 at the centre, 1e-3 at r = 3, 4e-3 at r = 5, 0.01 at r = 7, 0.1 at the surface (vs the ball's R/3 = 3.3, i.e. 3 %).
The residual is the staircase discretization of a sphere on the cubic lattice/mesh (low-multipole surface errors grow inward as r^{l-1}), not a bookkeeping error: momentum and constant-density bookkeeping are exact.
Larger ball, R = 20 cells (N = 64, 33371 particles): deep (>3 cells) max 0.47, median 0.030 cells; >6 cells inside max 0.10; surface layer max 1.37 (median 0.39) cells.
(R = 10: >6 cells inside max 0.011, median of deep 0.027.) Surface-layer motion is ~1 cell independent of R (staircase), so it shrinks only relative to R (11 % -> 7 % of R); the deep error is
dominated by the few particles 3-6 cells under the surface and falls rapidly with depth. This is limited by the mesh/lattice surface, as the gate anticipates, but is not "tiny" within ~3 cells of the surface.

## (d) Momentum conservation
`|ΔΣV p|/ΣV|p|` over 8 steps (500 random particles, random V): periodic 1.4e-15, isolated 3.1e-16; ΣVg/ΣV|g| = 2e-17 / 1e-16 (machine precision, antisymmetric FD + symmetric Green's function + same CIC kernel).

## (e) Hooks
Constant external g0 on a uniform periodic box (16³, Ωm=0.31, a: 0.05 → 0.5, 40 steps): displacement/g0 = 2.70969 vs analytic 2.70939 (1.1e-4). `p` matches `(3/2)Ωm g0 ∫da/(a²E)` to <1e-3.
`extra_source!` adding `ρ = 2.5/h³` in one cell gives accelerations identical (1e-12) to a V = 2.5 particle on that node. Analytic ball: values and continuity at R tested.

## Timings (16 threads, 64³ mesh, 64³ = 262144 random particles, CPU)
Default serial FFTs (`fft_threads = 1`; FFTW.jl threaded transforms segfaulted intermittently at 16 threads here, see FFTW.jl #236): periodic 0.019 s/step, isolated (Np = 135) 0.054 s/step, construction 1.2 s. (A threaded-FFT run measured 0.022 / 0.038 s before the crash.) Particle work is threaded via tasks.

## Deviations / notes
- Pair-force accuracy of plain CIC+FD is ≈2 % at 4 cells (spec guess: ≲1 % at 3-4). `deconvolve=true` (dividing G by the CIC window²) makes the pair force worse (ringing), so it is OFF by default and only recommended for linear-regime tests.
- Pancake ≲1e-3 is met only in the linear regime (and with deconvolve); near crossing the CIC error is ~4 % at 32³.
- Periodic grids may be non-cubic; the isolated grid must be cubic. No external data or other WPs' functions are used; the uniform-ball potential is private (`ball_accel!`).

## Addendum: gate (c) with a smooth Lagrangian taper
Design: elements `|q| < R + t/2` (half-cell-offset lattice) with `V = h_q³ w(|q|)`, `w = taper_weight` (smootherstep, C²), plus the analytic
profile `δ = −w` (`TaperProfile`: exact 10-pt GL for ∫w r² in the taper, 4×16-pt GL for Φ̂; Laplacian and t→0 limit tested). Isolated PM, Ωm = 0.31,
a = 0.02 → 1, 40 steps. "deep" = particles > 3 cells inside R − t/2; "layer" = |q| ≥ R − t/2 (for t = 0: |q| ≥ R − 1.5). Displacements in mesh cells.
g0 = initial max |g| / (R/3) over the deep interior.

| R | t/h | h_q | g0 | deep max | deep median | layer max |
|---|---|---|---|---|---|---|
| 10 | 0 | 1 | 3.9e-3 | 0.145 | 3.4e-2 | 1.66 |
| 10 | 0 | 0.5 | 6.9e-4 | 0.021 | 4.6e-3 | 1.56 |
| 10 | 2 | 1 | 7.7e-5 | 1.2e-2 | 1.6e-3 | 1.59 |
| 10 | 2 | 0.5 | 4.4e-6 | 7.3e-3 | 3.6e-4 | 1.40 |
| 10 | 4 | 1 | 2.6e-6 | 2.4e-3 | 4.6e-4 | 1.24 |
| 10 | 4 | 0.5 | 6.2e-7 | 2.5e-3 | 2.0e-4 | 1.07 |
| 10 | 8 | 1 | 1.5e-7 | 3.7e-4 | 3.5e-4 | 0.81 |
| 10 | 8 | 0.5 | 3.6e-8 | 4.3e-4 | 9.6e-5 | 0.66 |
| 20 | 0 | 1 | 3.2e-3 | 0.287 | 2.6e-2 | 1.78 |
| 20 | 0 | 0.5 | 1.1e-3 | 0.064 | 4.3e-3 | 1.59 |
| 20 | 2 | 1 | 7.8e-5 | 1.7e-2 | 1.2e-3 | 1.62 |
| 20 | 4 | 1 | 4.1e-6 | 3.6e-3 | 1.5e-4 | 1.26 |
| 20 | 4 | 0.5 | 4.7e-7 | 2.8e-3 | 7.2e-5 | 1.09 |
| 20 | 8 | 1 | 3.1e-7 | 6.8e-4 | 2.2e-5 | 0.81 |
| 20 | 8 | 0.5 | 6.2e-8 | 5.7e-4 | 2.1e-5 | 0.67 |

(R = 20, t/h = 2, h_q = 0.5 was skipped.) The taper cuts the deep-interior error by 1-2 orders (0.15 → 2.4e-3 cells at R = 10, t = 4h; 0.29 → 3.6e-3 at R = 20) and the initial
interior force to 1e-6 of R/3. h_q = h/2 buys nothing beyond t/h = 4 (the error is then mesh-limited, not lattice-limited). The "layer" figure is dominated by the lightly
weighted outermost elements (w → 0), which feel the residual surface field; it falls with t but stays ≳0.7 cells.
Recommendation: t = 4 h_mesh with h_q = h_mesh (deep error ≈ 2-4e-3 cells); use t = 8 h_mesh (≈ 5e-4) if the wider shell is affordable (+7 % mass shell at R = 10).
Gate in `test_pm.jl`: R = 10, t = 4h, h_q = h: g0 < 1e-5, deep < 5e-3, layer < 1.6 (the sharp t = 0 case is kept as a documented non-tiny reference).
