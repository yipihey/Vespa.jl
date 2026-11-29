# High-density primordial chemistry for first-star collapse

Code: ChemistryKernels `high-density` branch (`src/highdens.jl`, docs/highdens.md); wiring:
`BlockAMR.chem_level!(...; highdens = ChemistryKernels.HighDensity(...))` (`:full_f32` mode only;
u16 storage + sigma-Delta carry untouched, physics lives in the f32 update; turns on `dense=true`).

## Survey -> gaps
Already there: ABN02-type k22, `dense` closure (K_H2, Saha, k13 LTE partner, energy-conserving H2
heating), H2LTE/HDlte, gamma(x_H2,T) inside the temperature inversion.  Missing: selectable 3-body
rate, H+H+H2 channel, any opacity inside `evolve_cell` (`ih2optical` was not wired; density-only),
HD opacity, CIE.

## Added (citations verified refereed on ADS/SciX via `scix`)
- 3-body: `:abn02` (default), `:pss83`, `:fh07`, `:forrey13`; H+H+H2 = k/8; folded into one effective k22
  so the detailed-balance dissociation partner stays consistent.  (ABN02 2002Sci...295...93A, PSS83
  1983ApJ...271..632P, FH07 2007MNRAS.377..705F, Forrey 2013ApJ...773L..25F, Glover&Abel 2008MNRAS.388.1627G.)
- Opacity: `:ra04` (RA04 eq.22, rho^-0.45) or `:jeans` (beta=(1-e^-tau)/tau, tau=n_H2 L_J/Ncrit, L_J from the
  cell's own rho,T; optional `Lmax` host cap).  Ncrit=6.5e25 cm^-2 fitted to RA04 at 1e12.  HD uses the same beta.
- CIE: RA04 eq.5/App.A (0.054 rho T^4 rho_H2, thick factor (1-e^-t)/t, rho0=3.3e-8).  (2004MNRAS.348.1019R.)
- `gamma_eff(T, n_other, nH2)` for hosts with constant-gamma hydro.
- Not verified as refereed: Turk+2011 (2011ApJ...726...55T exists on ADS; refereed flag not checked).
  Omukai 2000 (2000ApJ...534..809O), Yoshida+2006 (2006ApJ...652....6Y) found, used only as context.
  Forrey 2013 PRA (2013PhRvA..88e2709F) is the theory paper; the fit is the ApJL.

## Validation (figure: `highdens_chem_collapse.jpg`, 1260 px)
One-zone free fall n=1->1e16 (`prototypes/highdens_collapse.jl`).  T minimum 200 K at 1e3, ~1000 K at 1e9-1e10,
fully molecular by 1e11-1e13, T ~2000 K at 1e14-1e15.  With PSS83 + Jeans opacity + CIE the track matches the
Ripamonti+2002 radiative-transfer central shell (RA04 Table 2) to ~3 % in T and ~0.05 in f_H2 (1e11-1e15).
ABN02 shifts the H2 transition ~0.5 dex up in n, FH07 ~0.5 dex down (rate uncertainty).  Without opacity T falls
back to ~850 K at 1e12 (unphysical).  CIE matters only >~1e15 (a few %).  No digitised Omukai/Yoshida/Turk curves
were available offline; the quantitative reference is the R02 table above.

## Tests
`ChemistryKernels/test/test_highdens.jl` (in runtests: rates, opacity/CIE, LTE independence of 3-body choice,
R02 track, ordering).  `test_highdens_cuda.jl` CPU==CUDA f32 (run under gpu.lock).  BlockAMR:
`lib/BlockAMR/test/test_chem_highdens.jl` (standalone; not added to runtests.jl, which has a concurrent edit).

## Beyond 1e10 (design note, not implemented)
- Resolution: L_J = 1.9e15 cm at 1e12, ~2e13 cm at 1e16; >=8 cells per L_J needs ~20+ levels below 1 pc and
  Jeans-length refinement flags.  t_ff(1e16)=0.14 yr, so per-level dt is CFL (dx/c_s ~ yr at 1e13 cm), not chemistry.
- Stopping/sink: sink at n_sink ~1e12-1e13 (M ~ O(1) Msun inside 4 cells), or stop when the level cap is hit with
  L_J < 8 dx.  The first adiabatic core (n ~1e16-1e17, T>~2000 K, H2 dissociation) needs continuum opacity
  (Lenzuni+1991) and radiation transport beyond ~1e16.
- Time step: the dense closure removes chemistry stiffness; keep itcap high for dense cells, limit hydro dt by the
  cooling time and use 0.02-0.05 t_ff operator splits.
- Hydro gamma: BlockAMR uses constant gamma=5/3; where f_H2 > ~0.1 (n>~1e10) pressure is overestimated by up to
  ~65 % (true gamma ~1.4).  Needs per-cell gamma_eff (or T-based EOS) in the hydro before trusting dynamics >1e10.
- Cost: `dense=true` is ~1.5-2x per cell and applies to all cells when enabled (compile-time Val); gate by level.

## CPU/CUDA Float32 discrepancy (resolved)
`test_highdens_cuda.jl` had one config 1.7 % off in e (cell 41, n_H = 1.2e13, ABN02, no opacity). Cause: the stiff-pair test (`_use_threebody_h2_equilibrium`) and the Saha-ionisation test were evaluated with `dt_macro = min(rem, 0.5 dt)`, i.e. over the REMAINING time; in the last short sub-steps the cell flipped from the energy-conserving closure to the explicit 0.2/nu H2 sweep, which is unstable with the H2 binding-energy feedback (T oscillation grew x1.5 per sub-step: 2229, 2229.4, 2229.7, 2229.0, 2230.5, 2227.2, 2234.5, 2218.5, 2255.4, 2180.9 K) and ended wherever round-off left it (Float32 CPU 2.307e11, CUDA/Float64 2.268e11 erg/g). Float64 itself was well conditioned (spread 1.3e-6 under 1e-7 input perturbations), so this was an algorithmic round-off amplifier, not libm/FMA. Fix (`dense` only; default path bit-identical): judge pair stiffness over the full macro sub-step `0.5 dt`. Result: CPU f32 vs Float64 1.8e-5 on that cell; CPU vs CUDA over all 64 cells and 3 configs: p90 2.0e-5, max 6.7e-5 / 4.0e-4 / 6.7e-5 in e (was 1.7e-2 / 4e-4 / 1.5e-3), H2 fraction max 1.5e-4 / 1.2e-3 / 1.5e-4. The tolerance is back to p90 < 1e-4 (was 2e-3), worst < 1e-3 (e) and 2e-3 (H2; was 3e-2). Remaining 1e-3: Float32 round-off amplified ~1e3 by d f_H2/dT of the Saha closure in f_H2 ~ 0.3 cells (one-sided: both backends are equally far from Float64 there, 2e-4). Open and shared by both backends: at n_H ~ 1e9 (cell 11, T0 = 1230 K) Float32 gives e 13 % above Float64 because the net cooling rate cancels to noise in Float32 (dt_energy = 2e5 dt vs 0.16 dt); not touched here.

## Per-cell effective gamma in the BlockAMR hydro (blockamr-stream)
BlockAMR's RK2 hydro closed P = (gamma-1) Ge with a constant gamma = 5/3, i.e. P/(rho e) was overestimated by up to ~65 % (gamma_eff -> 1.4, P/(rho e): 0.667 vs 0.4) where H2 carries the particles.  `BlockAMR.set_gamma_eff!` (src/gamma_eff.jl; driver `GAS_GAMMAEFF=1|exact`) replaces it by a per-cell index Gamma_1(x_H2, T) in the EOS, the per-side HLLC states, the P div u work term, the CFL signal speed, the C/F reflux capture/apply and the dual-energy bookkeeping:
* **Definition = the chemistry's inversion.** Every stage first fills Gamma_1 in every cell of the level (ghosts included) from the stage-input state (rho, Ge, the HII and H2 u16 species).  `:onepass` (default; `chem_level!` without highdens runs `gas_temperature`): T_raw = (5/3-1) rho e/(k n_tot), Gamma_1 = 1 + n_tot/(n_H2 Gamma^-1_H2(T_raw) + 1.5 n_other) with the same n_H2 > 1e-3 n_other gate, so T = P/(k n_tot) with P = (Gamma_1-1) rho e is exactly the chemistry's T (test: 60 random states, rtol 2e-4, Float32 vs Float64 `gas_temperature`).  `:exact` (highdens / dense path, `_temperature_dense`): Gamma_1 at the self-consistent T (12 fixed-point iterations), identical to `gamma_eff` of this branch.
* **Hydro.** Primitives use the cell's Gamma (P = (Gamma-1) max(Ge)); the face flux takes (Gamma_L, Gamma_R) of the two cells that border the face: HLLC needs only E_K = P_K/(Gamma_K-1) + KE and c_K = sqrt(Gamma_K P_K/rho_K), so it is exact for different ideal gases on the two sides; the Ge update uses P_c of its own cell.  Gamma_1 is a frozen per-cell label over a stage (recomputed from the new state at the next stage).  The CFL (`max_signal`), the stage's CFL sanity gate and the reflux-apply gate use the cell's own c_s.
* **Off (default) is bit-identical**: `Val(false)` kernels take the old scalar path (the same operations with Gamma_L = Gamma_R = gamma); verified bitwise against the pre-change tree on CPU and CUDA (3-level Sedov, parent-first level steps and strict 2:1, with species).  Supported: RK2 scheme (CTU and streamed levels error or keep the constant path).  Not changed: the Jeans refinement coefficient `jc` (still gamma(gamma-1) = 10/9), the CMB energy floor `GAS_TCMBFLOOR` (off in these runs).
* **Tests** (`test_gamma_eff.jl`, CPU + CUDA): (1) chemistry-consistent T as above; (2) Gamma_1 = 5/3 everywhere reproduces the constant run to 2e-5; (3) **two-gamma Sod** (slab of atoms, Gamma = 5/3 | molecules, Gamma = 1.4, cold limit, 128 cells, t = 0.078) against the exact Riemann solution with a gamma per side (own solver, validated against Toro's Sod p* = 0.30313, u* = 0.92745): L1 errors (rho rel, u, P) variable-Gamma 2.9e-2, 3.4e-2, 1.4e-2; constant-5/3 code 3.4e-2, 4.9e-2, 3.1e-2; the scheme's own single-gamma Sod reference 2.3e-2, 2.4e-2, 1.1e-2; at 256 cells the variable-Gamma errors fall below 0.85x; (4) mass and total energy conserved to 3e-5; (5) CPU == CUDA to 3e-5.
* **Collapse restart** (n2 z = 22 checkpoint, following frame, J32, to n_H = 3e5; `s3_base` vs `s3_gam`, same code, `GAS_GAMMAEFF=1`): at matched n_H,max the core state is unchanged within the run-to-run scatter, as it must be: x_H2(mass) = 1.2-1.6e-3 here, so Gamma_1 differs from 5/3 by ~1e-3.  1e4: z 21.6823 vs 21.6824, T_core 496 vs 494 K; 1e5: z 21.6701 vs 21.6705, T_core 602 vs 617 K (+2.5 %), x_H2 1.56e-3 vs 1.53e-3, clump M_B 123 vs 123 Msun; cost +3.6 % wall (277.2 vs 287.3 s for 37 steps).  The effect only matters at f_H2 > 0.1 (n_H >~ 1e9-1e10): 5/3 -> 1.64 (f = 0.1), 1.60 (0.3), 1.40 (1.0); a restart that reaches there needs the cap-19+ meshes of collapse_convergence.md and is not part of this run.

## Float32 at n_H ~ 1e9: root cause and fix (29 Nov; ChemistryKernels `high-density`, commit "highdens: Float32 Jeans length no longer underflows")
The open item above ("Float32 gives e 13 % above Float64 because the net cooling cancels to noise", cell 11 of `test_highdens_cuda.jl`, n_H = 1.86e9, T0 = 981 K) was **not** a near-cancellation of physical terms.  Tracing `evolve_cell` for that cell in both precisions (identical inputs): the optically thin cooling is -2.53e-12 erg cm^-3 s^-1 in both, but the escape probability is beta = 0.927 in Float64 and **beta = 0 in Float32**, so the opacity correction (1 - beta)·Lambda_line cancelled the thin cooling exactly (net -6.5e-19 instead of -2.3e-12).  Cause: `jeans_length` formed G·rho·mu·m_H ~ 5.5e-46, below the Float32 subnormal range (1.4e-45), so L_J = Inf, tau = Inf, beta = (1 - e^-tau)/tau = 0.  It hit EVERY Float32 cell with n_H below ~1e9 as soon as H2 was present, not only this cell (a correct Float32 one-zone track, below, was off by a factor ~40 in T at n_H ~ 1e3 before the fix; the old test only used the Float32 path from a fixed state at n_H >= 1e8, and the one-zone prototype silently promoted to Float64 after the first step because the host arithmetic was Float64, so a Float32 track had never actually been run).

Fixes (within the storage design: u16 species, f32 update, sigma-Delta carry untouched; no per-cell Float64):
1. `jeans_length` = sqrt(pi k T n_tot / G) / rho (the same quantity, mu m_H = rho/n_tot; every intermediate stays inside the Float32 range from n_H = 1e0 to 1e16, relative difference to Float64 < 1e-5).
2. Cancellation-free radiative sum (`highdens_edot_direct`; analytic cooling with opacity on): the line cooling is never formed as Lambda_thin - (1 - beta) Lambda_thin; the rest of the sum is evaluated with n_H2 = n_HD = 0 and -beta·Lambda_line - Lambda_CIE is added (algebraically identical, tested to 1e-9 in Float64; the table path keeps thin + delta).  This matters when beta << 1 (n_H >~ 1e12), where the old form loses ~log10(1/beta) digits of a 7-digit mantissa.
3. Dense-only pair limiter 0.1/nu instead of 0.2/nu: between the explicit regime and the closure the H2 binding energy (4.48 eV, ~20 kT) feeds back on k13(T) in an explicit sweep; with 0.2/nu the **Float64** T track of ABN02 jitters +-5 % step to step at n_H = 1.2e14-1.6e14 and round-off turned that into a 12 % Float32 - Float64 difference.  At 0.1/nu the jitter is gone (rms step-to-step 5e-4; 0.05, 0.07 give the same).  The non-dense path is unchanged (bit-identical).

**Validation.**
* Cell 11 of the CPU Float32 vs Float64 test: 13.1 % -> 4e-8 in e (p90 over the 64 cells 1.5e-3 / 1.6e-2 / 9.6e-3 for the three configs; the residual in configs 2 and 4 (RA04 / Lmax opacity) is confined to n_H >= 3e15 with a macro step of 2 free-fall times, an unphysical step for that density).
* Float32 vs Float64 one-zone free fall n_H = 1 -> 1e16 (`collapse_track(R = Float32)`, now truly Float32, 737 points, dlnrho = 0.01): max |dT/T| = 1.5e-5 (ABN02), 5.9e-5 (PSS83), 1.7e-4 (FH07), 3.2e-5 (Forrey13), 6.8e-5 (PSS83 + RA04 opacity), max |dx_H2| 2.6e-5; before the fix T was off by factors of 40-300 (|dT/T| = 41.9 PSS83, 294 ABN02, 41.9 Forrey13).  Within 1 % everywhere (test: `test_highdens.jl`, 4 configs).
* CPU == CUDA (Float32, `test_highdens_cuda.jl`, 64 cells x 3 configs): 7/7 pass with the original tolerances (p90 < 1e-4, worst < 1e-3 in e).
* ChemistryKernels suite 1291/1291; BlockAMR `test_chem_highdens.jl` (chem_level! highdens == direct solve) passes; BlockAMR suite 2969/2969 (CPU + CUDA).
* Speed (the fix costs time because the Float32 opacity now works and the dense pair limiter is 2x finer): CPU Float64 `evolve_cell` loop over 2048 cells (n_H 1e6-1e16, 0.01 t_ff) 145 -> 156 ms (+7 %); GPU (`solve_chem_device!`, f32, 262 144 cells, n_H 1e9-1e14, dt = 0.01 t_ff(1e12), A6000 under the lock) 6.3 -> 8.3 ms (+31 %; the baseline was computing the wrong cooling).  The dense kernel only runs on cells above n_H ~ 1e8, a tiny fraction of the mesh in a collapse run.
* Open: the 8-11 % Float32 - Float64 differences at n_H >= 3e15 for a macro step of ~2 t_ff (RA04/Lmax configs of the CUDA test grid) are not understood; they are outside the collapse track (dt << t_ff there) and were not chased.

