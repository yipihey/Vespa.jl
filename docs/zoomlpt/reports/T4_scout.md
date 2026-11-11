# T4 scout (WP-F): linear environment of high-z minihalo targets

Question: what does a local region criterion (ADR-0007 D-region; report L §3) see around real minihalo targets in a high-resolution periodic box? Scouting measurement, not a gate. Predictions tested: report L, mean δ_lin(<r) = 1.41, 1.01, 0.75, 0.54, 0.32 at 2, 5, 10, 20, 50 R_L (1e5 Msun, z = 30), region 7–10 R_L.
Code: `lib/ZoomLPT/scripts/t4scout/` (`music_run.jl`, `t4_run.jl`, `fof.jl`, `env.jl`/`env2.jl`, `analyze.jl`, `report_data.py`, `missing_power*.py`). Data: `/zpool/nvme/data/tabel_scratch/zoomlpt/wpF/`. Tables: `.../run512_m768_s100/analysis/report_tables.txt`.

## 1. Setup actually run

| item | value |
|---|---|
| box | L = 2 h⁻¹Mpc comoving, periodic, unigrid |
| initial field | MUSIC2 + PANPHASIA, descriptor `[Panph1,L10,(300,512,700),S1,CH-999,VESPA_MINIHALO_SCOUT]`, 512³ (levelmin = levelmax = 9), 1LPT δ output, `format=generic` |
| cosmology | `music_cosmology("Planck2018EE+BAO+SN")`, A_s normalisation, **transfer = CLASS** (ran fine; Ωm = 0.3099, h = 0.67742, σ8 = 0.809). δ was generated directly at z = 30 (MUSIC zstart = 30), so δ_lin(z=30) is MUSIC's own (radiation-aware D₊(30) = 0.0413029). D₊(z) at 40/25/20 from tiny MUSIC runs: 0.031282 / 0.0492037 / 0.0608662. δ(D=1) = ρ/D₊(30). |
| particles | 512³ (not 768³/1024³: MUSIC unigrid is a power of two, and 1024³ state (Ψ, Π) is 26 GB > the 20 GiB cap). Mass 5.10e3 h⁻¹Msun = **7.53e3 Msun** per particle; spacing 3.9 h⁻¹kpc. |
| ICs | DiscoDJNative 2LPT (`compute_core`, 3/2-rule de-aliasing reduced to ext = 5N/4 = 640 for memory), z_start = 200. Normalised so DiscoDJ's D(z=30) δ(D=1) equals MUSIC's ρ at z = 30. |
| N-body | DiscoDJNative BullFrog, Float32, CUDA, memory-lean PM (`PMSolverLean`), CIC, 4th-order FD gradient. **Mesh 768³ (1.5× per dim, not 2×)**: 896³ and 1024³ ran out of the 20 GiB cap (cuFFT workspaces). My own KDK loop (identical to `run_nbody(lean=true)`, in-place, no input copies, since `run_nbody`'s copies did not fit). 100 steps uniform in D, snapshots at z = 40, 30, 25, 20 as nodes. Step convergence checked at 128³ (60/120/240 steps give identical FoF catalogues). |
| GPU cost | ICs 33 s + PM 26 s (0.23 s/step, 3.4 s snapshot I/O); peak 15.7 GiB (nvml). Total GPU time with debug runs and 3 OOM attempts ≈ 10 min. |
| FoF | b = 0.2 (ℓ = 0.78 h⁻¹kpc), grid-linked, periodic, ≥ 32 particles (≥ 2.4e5 Msun), CPU threaded. |
| growth mismatch | DiscoDJ (matter+Λ) vs MUSIC D₊ after normalising at z = 30: 0.998 (z=40), 1.0008 (25), 1.0017 (20); 0.972 at z = 200 (irrelevant at δ ≈ 0.003). |

## 2. Resolution limits (read first)

- **1e5 Msun halos are not resolved**: 1e5 Msun = 13 particles. The smallest FoF halos (32 particles) are 2.4e5 Msun. The comparison to report L is therefore for 2.6e5–9e5 Msun halos (R_L = 7.9–11.9 h⁻¹kpc vs 5.7), ν slightly lower.
- PM cell is 2.6 h⁻¹kpc, comparable to the halo's virial radius (~1 h⁻¹kpc comoving at z = 30). FoF masses are PM-limited and internal structure is unresolved. The Lagrangian patch (which is what the criterion uses) is robust: r90/R_L = 1.13, r_max/R_L = 1.39 (median, z=30), i.e. compact.
- z = 40: no halos ≥ 32 particles. **z = 30: only 15 halos ≥ 32 particles** (max 119 particles = 9.0e5 Msun), so "20 most massive" = all 15 and there is no separate low-mass subsample. z = 25: 268 halos (max 3.1e7); z = 20: 2817 (max 1.5e8, 29 with ≥ 1000 particles). The z = 20 targets are the 20 most massive plus 12 spread over 2.4e5–1e6 Msun (hence the mass gap 1e6–1e7 in fig 3), 32 targets.
- Statistics are small (15 + 32 targets, one box, one phase realisation).

## 3. Missing large-scale power

P(k) from MUSIC's CLASS table (normalised to σ8 = 0.809), TH variance σ²(R) split at the box fundamental k_f = 2π/L = 3.14 h/Mpc (scripts `missing_power.py`):

| R | 1 R_L (5.7 kpc, 1e5 Msun) | 7.7 kpc (32-particle halo) | 2 R_L | 5 R_L | 10 R_L | 20 R_L | 50 R_L |
|---|---|---|---|---|---|---|---|
| fraction of σ²(R) from k < k_f | **10.6 %** | 11.7 % | 13.4 % | 19.1 % | 25.9 % | 36.4 % | **59.5 %** |

(Above the particle Nyquist, k > 804 h/Mpc: < 0.1 %.) For 1e5 Msun at z = 30 with this P(k): σ(R_L) = 0.379, ν = 1.686/σ = 4.44, n_eff = −2.70, in line with report L (4.3σ, −2.8).

The box misses 11 % of the peak's own variance and, crucially, most of the variance on the scales of the profile's outer radii. Consequence for the profile: the Gaussian conditional mean of δ̄(<r) given δ̄(<R_L), ⟨δ̄_r⟩ = δ_R S(R,r)/S(R,R) with TH windows, is 1.44/1.04/0.78/0.56/0.34 at 2/5/10/20/50 R_L for δ_R = 1.686 with the full P(k) (reproduces report L's 1.41/1.01/0.75/0.54/0.32 to ≤ 6 %), but 1.41/0.97/0.67/0.43/0.18 with the box's modes only (k ≥ k_f).

## 4. Targets (Lagrangian)

q_c = periodic mean of the member lattice positions; R_L = (3 N_p V_p / 4π)^{1/3}; r90 = 90th percentile of |q − q_c|.

| sample | N | N_p | M [Msun] | R_L [h⁻¹kpc] median | r90/R_L median | r_max/R_L median |
|---|---|---|---|---|---|---|
| z = 30 | 15 | 35–119 | 2.6e5–9.0e5 | 8.4 | 1.13 | 1.39 |
| z = 20 | 32 | 32–20165 | 2.4e5–1.5e8 | 26.5 | 1.23 | 1.67 |

Full per-target table (Np, M, R_L, r90, D δ̄ at 1,2,5,10,20,50 R_L, D λ1, r_τ): `report_tables.txt`.

## 5. Linear environment

Method: exact spectral evaluation (no grid-sampling error) of the top-hat-smoothed δ(D=1) and deformation tensor T_ij = k_i k_j/k² δ̂ at q_c for 32 log-spaced radii 6 h⁻¹kpc–0.99 h⁻¹Mpc (< L/2), interpolated in ln r. Eigenvalues λ1 ≥ λ2 ≥ λ3 of the top-hat-smoothed T at q_c; tr T = δ̄. All numbers multiplied by D(z) (z = 30: 0.0413029; z = 20: 0.0608662). Verified against full-grid irfft smoothing (agreement 1e-13 in float64; 2e-7 in the float32 production kernel). Lattice convention q = j L/N for both the particles and the field.

### 5.1 Median profile D δ̄_lin(< r), z = 30 targets (15 halos, 16–84 % in brackets)

| r/R_L | 1 | 2 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|
| **measured median** | 1.59 [1.55–1.64] | **1.30** [1.17–1.35] | **0.94** [0.68–1.04] | **0.58** [0.44–0.80] | **0.35** [0.21–0.45] | **0.095** [0.03–0.12] |
| report L (1e5 Msun) | – | 1.41 | 1.01 | 0.75 | 0.54 | 0.32 |
| measured / L | | 0.92 | 0.93 | 0.77 | 0.65 | 0.30 |
| box-truncated Gaussian expectation, normalised at measured R_L value | 1.59 | 1.30 | 0.86 | 0.57 | 0.34 | 0.114 |
| measured / box expectation | 1.00 | 0.99 | 1.09 | 1.02 | 1.03 | 0.83 |

(The z = 20 sample, mostly 1e7 Msun halos with R_L ≈ 26 kpc, has r > L/2 for most targets at 50 R_L; n = 12 there.)

The measured median profile lies below report L at large radii, and the deficit is explained by the box's missing long-wavelength modes: it matches the box-truncated conditional mean to within ~5 % for r ≤ 30 R_L (cf. fig. 1). The full-P expectation (what the real universe has) is higher than the box's by factors 1.10, 1.22, 1.44 and 2.5 at 5, 10, 20 and 50 R_L. Report L's profile is thus *confirmed* with the full-P Gaussian conditional mean to ~6 % (analytic), and the simulated realisations agree with the box-truncated version; the 50 R_L point of this box (0.095 vs 0.32) is not a test of report L.

![profiles](T4_scout_profiles.png)

### 5.2 Deformation tensor (z = 30 median; D × eigenvalue)

| r/R_L | 1 | 2 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|
| D λ1 | 0.705 | 0.623 | 0.456 | 0.352 | 0.221 | 0.079 |
| D λ2 | 0.514 | 0.388 | 0.272 | 0.165 | 0.093 | 0.022 |
| D λ3 | 0.356 | 0.258 | 0.135 | 0.047 | −0.002 | −0.017 |
| D(λ1 − δ̄/3) (tidal margin candidate) | 0.187 | 0.201 | 0.158 | 0.117 | 0.092 | 0.049 |
| λ1/δ̄ | 0.45 | 0.48 | 0.50 | 0.64 | 0.58 | 0.83 |

λ1 is ~45–50 % of δ̄ (isotropic would be 33 %) out to 5 R_L; the shear excess is 0.12–0.20 in D units over 1–10 R_L (the z = 20 sample gives 0.11–0.24, scatter in `report_tables.txt`). Note D λ1 never reaches 1 for these targets even at R_L (0.7): collapse along the first axis is not the limiting criterion for the patch as a whole.

![eig](T4_scout_eigenvalues.png)

## 6. Candidate region radii r_τ / R_L (first crossing outward from R_L)

Three candidate criteria: A = D δ̄(<r) = τ; B = D(δ̄ + λ1)(<r) = τ (λ1 added, as asked); C = D λ1(<r) = τ (extra). Medians, 16–84 % in brackets, measured in this box.

| sample | criterion | τ = 0.5 | τ = 0.6 | τ = 0.7 |
|---|---|---|---|---|
| z = 30 (15) | A: D δ̄ | **12.8** [8.2–18] | **9.3** [6.0–14.9] | **7.3** [4.8–12.2] |
| | B: D(δ̄+λ1) | 23.0 [16–27] | 19.5 [13.6–22.6] | 15.5 [11.4–19.6] |
| | C: D λ1 | 4.0 [2.5–5.3] | 2.3 [1.5–3.3] | 1.0 [0–1.8] (6/15 already below at R_L) |
| z = 20 (32) | A | 6.1 [4.5–10.9] | 5.1 [3.6–8.0] | 4.2 [3.0–5.6] |
| | B | 11.2 [7.8–21] | 8.6 [6.4–14.5] | 7.1 [5.4–12.4] |
| | C | 2.9 [1.9–3.9] | 2.0 [1.4–2.5] | 1.2 [0–1.8] |

Median profile crossing (not median of crossings), z = 30: D δ̄ = 0.5/0.6/0.7 at 12.6/9.5/7.4 R_L measured. **Correcting for the missing power** by the analytic full-P/box ratio of the conditional mean (indicative only, assumes the Gaussian expectation holds): 20.2/14.4/10.2 R_L. So with the full P(k), criterion A at τ = 0.6–0.7 gives ~10–14 R_L, vs the 7–10 R_L predicted by L; the in-box value (7.4–9.5 R_L) falls inside L's range because the box truncation shortens the profile, so L's 7–10 R_L is, if anything, a lower estimate for the full-P universe (extrapolated, untested directly).

In physical terms at z = 30: A, τ = 0.6 gives r_τ ≈ 9.3 × 8.4 ≈ 78 h⁻¹kpc (Lagrangian) (Lagrangian volume ratio r_τ³/R_L³ ≈ 800 in the box, ≈ 3000 with the missing-power correction).

![rtau](T4_scout_rtau.png)

Spread is large (16–84 % ≈ factor 2 in r_τ), and r_τ/R_L falls with mass (z = 20, 1e7 Msun halos: 4–5 R_L at τ=0.6) because n_eff steepens for bigger halos: the "7–10 R_L" is a property of the 3e5–1e6 Msun z = 30 class (n_eff ≈ −2.7). Criterion B is a conservative upper bound (adds up to ~δ̄/2 more).

## 7. What is and is not established

- Established (this box): in the realisation, the minihalo Lagrangian patches are compact (r90 ≈ 1.1 R_L); measured profiles agree with the Gaussian conditional-mean expectation within the box's modes; the local criterion D δ̄ = 0.6–0.7 selects 7–9 R_L for 3e5–9e5 Msun halos at z = 30 *in this box*.
- Not established: 1e5 Msun itself (13 particles); anything about the full-P universe beyond the analytic correction; statistics from one box and 15 z = 30 halos; PM-limited halo definition; the tidal margin's scale-dependence beyond the median (scatter is ±0.05–0.1 in D λ1 at 5 R_L, see fig. 2).
- Suggested follow-up if wanted: (i) a L = 1 h⁻¹Mpc box at 512³ resolves 1e5 Msun with ~100 particles but misses 20 % of σ²(R_L) (a pair of boxes brackets the missing-power effect) and could be done with the same scripts (GPU cost ≈ 1.5 min); (ii) larger L with a zoom-in around chosen targets (the LPT-outside method itself); (iii) 1024³ needs > 20 GiB (e.g. host-staged momenta).

## Reproduce

    cd lib/ZoomLPT/scripts/t4scout
    julia --project=. music_run.jl ic512_z30 9 30                       # MUSIC (CLASS, PANPHASIA), 512³, z=30
    JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia --project=. t4_run.jl ic512_z30 run512_m768_s100 768 100
    julia -t 64 --project=. analyze.jl run512_m768_s100 ic512_z30        # FoF + targets + environment (62 s for 47 targets)
    python3 report_data.py run512_m768_s100 ../../../../reports/zoomlpt  # tables + figures
    python3 missing_power.py
