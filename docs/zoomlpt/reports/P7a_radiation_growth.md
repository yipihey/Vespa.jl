# P7a: radiation-aware background, scale-dependent growth, smooth-baryon mode (ADR-0008 P7a)

Code: `lib/ZoomLPT/src/lincosmo.jl` (new; the API is documented at the top of the file), `pm_cosmo.jl`, `pm_sim.jl`, `ext/ZoomLPTCUDAExt.jl` (GPU periodic PM + nested GPU table), `deepdisp.jl`, `deepzoom.jl`, `generator.jl`, `schema.jl`,
`BlockAMR/ext/BlockAMRZoomLPTExt.jl`, `BlockAMR/src/zoom_external.jl`; scripts in `lib/ZoomLPT/scripts/p7a/`; test `test/test_lincosmo.jl`. Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p7a/`.
`z_start` is a parameter everywhere (`LinTransfer(...; zmax = z_start)`, `ZSTART=` in the scripts). **Primary z_start = 1000 (T. Abel, 2026-11-12); 1500 secondary.**

## 1. CLASS tables (task 1)

CLASS binary of P1 (`p1/class/src/class`, `ohahn/class_public monofonic_v1`), `output = mTk,vTk`, synchronous gauge, `write background = yes`, 8 OpenMP threads, 83 s. Settings as P1 (h = 0.677, Ω_b = 0.0489,
Ω_cdm = 0.2596, N_ur = 2.0328, one massive ν m = 0.06 eV, A_s = 2.1e-9, n_s = 0.9665, T_cmb = 2.7255, YHe = 0.245), `k_per_decade_for_pk = 40`.

| table | range | notes |
|---|---|---|
| H(a) | z = 3000 … 0 (1186 CLASS rows), spline of ln E in ln a | photons, ν_ur, massive ν_ncdm, Λ exactly as CLASS. At z = 1000 E is 14 % above matter+Λ (matter+Λ only: 17590, CLASS: 20030) |
| T_x(k, a), x = c, b, γ (δ_x), m = (Ω_c δ_c + Ω_b δ_b)/(Ω_c+Ω_b) | k = 1.04e-5 … 1.0105e4 h/Mpc (≈ 400 nodes), 100 redshifts z = 1500 … 0, log-spaced in 1+z, plus z = 1100, 1000, 100, 30 | CLASS normalisation (curvature = 1), sign flipped; bicubic in (ln k, ln a) |
| θ | same grid | θ_c = −𝓗 dδ_c/dln a (N-body gauge: CLASS' synchronous gauge has θ_c ≡ 0); θ_b, θ_γ are CLASS' synchronous values = velocity RELATIVE to the CDM (this is v_bc for P7b); `lin_theta` adds θ_c for the N-body-gauge value |
| CDM, k = 1e4 … 1e7 h/Mpc (microhalos) | 12 nodes/decade | **Mészáros extension in space and time** below |

**Extension of the CDM to k > k_CLASS = 1e4 h/Mpc.** For such k the CDM obeys the sub-horizon smooth-baryon equation on the CLASS radiation+matter background, δ″ + (2 + dlnE/dlna) δ′ = (3/2) Ω_c a⁻³E⁻² δ, at all a ≥ a_start
(photons and ν are smooth inside the horizon; baryons are smooth for k ≫ k_Jeans,b). The two solutions G₁, G₂ (Mészáros growing/decaying modes with the correct E(a)) are integrated numerically; δ_c(k, a) = C₁(k)G₁(a) + C₂(k)G₂(a),
with C_i(k)k² linear in ln k (value-continuous at k_max, slope fitted over the last CLASS decade): this is the P1 log extension applied to the two time modes. Check: g(30)/g(z_start) at 1e4 / 1.1e4 / 1e5 / 1e7 = 19.414 / 19.409 / 19.402 / 19.402 (extension continuous to 3e-4;
the time dependence is already converged to 4e-4 in the last decade). Only :c is extended; :b/:g/:m above 1e4 raise an error.

E(a) and the drift/kick integrals use the same table: `kick_factor(a1, a2, bg)`, `drift_factor(a1, a2, bg)` (10-point Gauss–Legendre as before) take a `LinBackground`.

## 2. Integrators (task 2)

* `PMSim(...; lin = lin_option(bg, :smooth_baryon | :all))` (CPU) and `gpu_periodic(...; lin = ...)` (GPU periodic PM): E from the table, kick = (3/2) Ω_src ∫da/(a²E) with Ω_src = Ω_c (smooth baryons: Poisson source ρ_c − ρ̄_c, baryons only in E) or Ω_c+Ω_b. `lin = nothing` is the old code path: s1.x == s2.x, s1.p == s2.p bit for bit
  (test). GPUZoom (the LPT-table GPU zoom) is not changed.
* BlockAMR: `zoom_spec(be, table; ..., lin = nothing)`. A table that carries a `/growth` law switches on (opt-in) the table's E(a), Ω_c source, the law weights in the shell deposit (`ShellData.wfun`), the θ-based frame momentum
  p_f = a³E Σ_o (dW_o/da) m_o and g_f = −(a²E/(1.5Ω)) dp_f/da. Without a law and without `lin` nothing changes.

### PM validation against CLASS (criterion fixed before the runs: max_a |g_PM/g_CLASS − 1| ≤ 1e-3, z_start = 1000 → 30, k = 1e3, 3e3, 1e4)

Linear CDM plane wave (δ = 1e-6, `scripts/p7a/pm_growth.jl`; IC momentum from θ_c; 400 KDK steps uniform in ln a). "ODE" is the exact linear solution of the smooth-baryon equation started from the same CLASS (δ, δ′).

| case | k [h/Mpc] | PM/CLASS | PM/ODE (numerics) | ODE/CLASS (physics) |
|---|---|---|---|---|
| smooth-baryon, CIC+FD4, 128 cells/λ | 1e3 | 4.3e-2 | 6.6e-4 | 4.3e-2 |
| | 3e3 | 7.3e-3 | 6.6e-4 | 6.6e-3 |
| | **1e4** | **1.3e-3** | 6.6e-4 | 6.1e-4 |
| same, 256 cells/λ | 1e4 | **7.9e-4** | 1.8e-4 | 6.1e-4 |
| same, 800 steps | 1e4 | 1.3e-3 | 6.5e-4 | 6.1e-4 |
| smooth-baryon, PM-HA (pcs_spectral) | 1e4 | **6.3e-4** | 1.6e-5 | 6.1e-4 |
| all matter, CIC+FD4 (vs δ_m) | 0.5 / 5 / 50 | 3.9e-3 / 4.1e-3 / 5.1e-3 | 7.3e-4 | 4.3e-3 … 5.9e-3 |

* The PM reproduces its own exact linear ODE to 7e-4 (CIC, 128 cells/λ; 1.6e-5 with PM-HA). **Pass (≤ 1e-3) against CLASS at k = 1e4 (PM-HA 6.3e-4, 256 cells/λ 7.9e-4; 128-cell CIC 1.3e-3 is the discretisation, not the physics).**
* **Fail at k = 1e3 and 3e3, for a physical reason:** CLASS' CDM grows 4.3 % (1e3) and 0.66 % (3e3) more than the smooth-baryon equation gives, because the baryons are not smooth there (baryon Jeans scale; δ_b/δ_c is not negligible). The smooth-baryon mode is accurate to 1e-3 only for **k ≳ 1e4 h/Mpc** (z_start = 1000 → 30).
  Microhalo targets (k ≳ 1e4 … 1e7) are in this regime; the extension to 1e7 is the same ODE.
* All-matter mode: the one-fluid PM follows its own ODE to 7e-4; against CLASS' two-fluid δ_m it is 0.4–0.6 % high (baryon pressure and velocity, informational: a one-fluid PM cannot do better; scale independent for k = 0.5…50).

### Periodic 64³ box from z_start (task 5a, `scripts/p7a/e2e_periodic.jl`)

Gaussian realisation with CLASS T(k, a₀), ψ from δ̂, **momenta per mode from θ_c(k, a₀)** (f_c = dlnδ_c/dlna = 0.748 at z = 1000, not 1), measured mode-by-mode |δ_k(z)|/|δ_k(z₀)| (CIC window deconvolved), δ_rms(z = 30) = 2e-3, 300 steps.
Smooth-baryon, L = 0.004 h⁻¹Mpc (k = 1.6e3 … 5e4):

| operator / IC velocity | k = 2.7e3 | 4.7e3 | 8.3e3 | 1.1e4 (PM/CLASS − 1 at z = 30) |
|---|---|---|---|---|
| PM-HA, θ-based | −7.9e-3 | −2.3e-3 | −9.0e-4 | +6.7e-5 |
| CIC+FD4, θ-based | −1.8e-2 | −3.1e-2 | −8.7e-2 | −1.5e-1 |
| PM-HA, growing-mode f = 1 (EdS) | +1.2e-1 | +1.2e-1 | +1.2e-1 | +1.3e-1 |

* PM-HA (z = 100, 30): within 1e-3 above k ≈ 6e3 (the residual at lower k is the ODE-vs-CLASS physics of §2); CIC+FD4 at 64 cells/box is **not** adequate (1–15 % at 0.05–0.25 k_Nyq); use PM-HA or more cells per wavelength for growth tests.
* The legacy f·H·ψ (f = 1) velocity excites the decaying mode: +12 % in amplitude at every k. The θ-based velocity removes it. Task 4 (θ_c-based p at z_start) is therefore verified directly.
* All matter, L = 32 h⁻¹Mpc (k = 0.34 … 1.4): +0.4–0.5 % vs CLASS δ_m at z = 100 and 30 (same offset as the plane wave).

### The CICASS under-growth (`docs/cicass-multicode-larger-runs.md`), `scripts/p7a/cicass_check.jl`

Linear all-matter growth δ(z)/δ(1000) (CLASS initial δ, δ′ at k = 100):

| z | 200 | 100 | 50 | 20 |
|---|---|---|---|---|
| radiation-aware E, θ-based IC velocity | 4.18 | 8.14 | 15.95 | 38.44 |
| matter+Λ E only, θ-based IC velocity | 4.51 | 8.96 | 17.75 | 43.10 |
| matter+Λ E only, growing-mode f = 1 IC | 4.98 | 9.91 | 19.63 | 47.67 |

The matter+Λ-only reference (`growth_D` in `cicass_highz_pk.jl`: (D/D_start)²) over-predicts the correct growth by 12 % in δ (**25 % in P(k)**) at z = 20 from the background alone, and by 24 % (**54 % in P**) with the EdS growing-mode IC. Part of the
25–50 % "under-growth versus linear D(a)²" of Enzo/RAMSES/Arepo is therefore the matter-only reference, not the codes. This is a linear estimate for the all-matter equation (no streaming, no baryon pressure, no vbc);
the existing `cicass_linear_pk.dat` has no z = 1000 block (z = 200 … 20), so it was not rerun (backed up to `p7a/cicass_linear_pk.dat.bak`). The reference for the codes should be the radiation-aware table (this module) or CICASS' own two-fluid P(k).

## 3. Scale-dependent growth: separable approximation (task 3)

g(k, a) = T(k, a)/T(k, a₀) ≈ Σ_{i≤r} c_i(a) B_i(k), a₀ = z_start; SVD start, then weighted alternating least squares minimising the RELATIVE error (weights max(|g|, 0.02 rms_k)). Error = max over (k, a) of |ĝ − g|/weight.
Smallest rank r with error ≤ 1e-3 / ≤ 1e-4 (">8": not reached with 8). `scripts/p7a/svd_ranks.jl`; full tables `p7a/svd_z1000.txt`, `svd_z1500.txt`.

**z_start = 1000 (primary)**

| species, k band [h/Mpc] | z→30: r(1e-3) / r(1e-4) | z→0: r(1e-3) / r(1e-4) |
|---|---|---|
| CDM 1e-3 … 1e4 (global) | 6 / >8 | 8 / >8 |
| CDM 1e-3 … 0.1 | 5 / 8 | 6 / >8 |
| CDM 0.1 … 10 | 3 / 4 | 3 / 4 |
| CDM 10 … 1e3 | 3 / 4 | 3 / 6 |
| CDM 1e3 … 1e4 | 2 / 4 | 3 / >8 |
| **CDM 1e4 … 1e7 (microhalos)** | **1** (err 3.7e-4) / 2 | 2 / 2 |
| baryons 10 … 1e3 | 4 / 5 | 5 / 8 |
| baryons 1e-3 … 0.1 | 8 / >8 | 8 / >8 |
| baryons 0.1 … 10 | 7 / >8 | 8 / >8 |
| baryons 1e3 … 1e4, and the global band | >8 / >8 | >8 / >8 |
| total matter 0.1 … 10 | 3 / 5 | 3 / 4 |
| total matter 10 … 1e3 | 3 / 5 | 4 / 6 |
| total matter 1e-3 … 0.1 | 6 / >8 | 7 / >8 |
| total matter 1e3 … 1e4, global | 5 / >8 ; 7 / >8 | >8 ; >8 |

**z_start = 1500 (secondary)**: CDM 1e4…1e7: 1 / 2 (z→30), 2 / 2 (z→0); CDM 1e3…1e4: 2 / 4, 3 / >8; CDM 10…1e3: 3 / 4, 3 / 6; CDM 0.1…10: 4 / 5, 4 / 6; CDM 1e-3…0.1: 6 / >8, 7 / >8; global CDM 7 / >8, >8 / >8. One rank more than at z = 1000 in the 0.1…10 band.

Reading: decade-wide CDM bands need rank 3 for 1e-3 (4 for 1e-4); the deep-zoom band k ≥ 1e4 is rank 1 (one growth factor, but NOT the legacy D(a): the Mészáros D_eff(a)). Baryons and the BAO range need rank ≥ 7: baryon fields should be carried as δ_b(k, a) tables
(P7b's two-fluid path), not as an SVD law. Rank 4 is the practical cap of the table (BlockAMR has 4 orders): 3 components + 2LPT, or 4 components without 2LPT.

## 4. ICs, provider, table, schema (tasks 3, 4)

* `DeepDisp`: `poisson_all`, `solve_periodic`, `deep_root`, `deep_step` take `filter = k -> B(k)` (multiplies ψ and T in Fourier space in every iso solve of the nested correction form; `filter_B0` scales the removed-k=0 background terms). `deepdisp_provider(; order, filter)` — API backward compatible (`filter = nothing` returns the same arrays, tested bit for bit).
* `nested_sources_law(m1, m2; q_ref, D, law, make_provider, origin)` (`deepzoom.jl`): one `NestedSources` with orders = r growth components ψ^(i) (provider with filter B_i) followed by the 2LPT displacement of the unfiltered field.
* `LawTime(law, bg)`: x = q + Σ_o W_o(D) ψ_o, D := D_eff(a) = Σ_i c_i(a)B_i(k_ref) (monotone). **Momenta are θ-based**: p = a³E(a) Σ_o (dW_o/da) ψ_o, with dW_o/da the least-squares projection of ∂g/∂a on the same B_i (not the derivative of c_i, not f·H·ψ).
  `hybrid_particles(...; law)` forms x and p, frame-relative, from it (`v_x` at z_start is θ_c-based).
* `nested_setup(...; law)`, `generate_table_nested(...; growth = law_dict(LT, law))`: positions, frame (x_c, dx_c/dD, d²x_c/dD²), `lna(D)` and the GPU generator (new extra-order buffers; r + 1 ≤ 4 orders) use the law. `law = nothing` is the old code (all existing tests pass unchanged).
* Schema: optional `/growth` group (datasets `a, D, W[nord,na], dWda, dDda, aE, E, Bk, B`; attrs `ncomp, nord, order2, kref, scale, species, kband, err, err_dg, Omega_c, Omega_b`), checksummed; a table without `growth` is byte-identical to before (the legacy r = 1, c = D path); `/shell/psi_n` are the components.
  The table is self-contained (E(a) is stored): `LawTime(table.growth)`.
* **Second order.** ψ₂ carries the weight D_eff(a)², D_eff the growth at `k_ref` (default the top of the fit band). This is valid only where g is scale independent: late times and sub-Jeans CDM, i.e. the rank-1 bands (k ≥ 1e4: error 3.7e-4 at 1e-3 level; 1e3…1e4 needs rank 2: 2e-2 at rank 1).
  For laws fitted over bands that include k < 1e3 ψ₂ is an approximation (its amplitude is ≲ the first order squared and is sourced mostly at z < 100, where g(k) differs by ≲ 10 % between k = 10 and 1e4); the table switches by `order2`: `LawTime(law, bg; order2 = true/false)`, `nested_sources_law(m1, m2 = nothing, ...)` drops it. Use `order2 = false` before z ≈ 200 for large-scale (k < 10) bands.

## 5. Hybrid zoom check (task 5b) — mechanics only

`scripts/p7a/shallow_law.jl` + `run_law_zoom.jl` (P5 shallow case, 25 h⁻¹Mpc domain, levels 7–11, z_start = 1000 → 23.2, 120 steps). The MUSIC δ̂ is the cached z = 50 EH field, so the ICs are **not** a physical z = 1000 start; the law (rank 3 + 2LPT over k = 0.05…80, CLASS CDM; max rel err 1.3e-3 in g, **1.8e-2 in ∂g/∂ln a**) is
normalised so that D_eff(z = 20) equals the legacy D. Components + 2LPT providers 515 s (CPU, 8 threads, 4 sources × 2), table 43 s (GPU), run 30 s (GPU, 0.43 GiB).

| check | result |
|---|---|
| ⟨p′⟩/|p_f| at a_start (P6c identity) | 4.3e-15 |
| ⟨g′⟩/|g_f| at a_start (frame force balance) | 4.6e-2 (P6c, legacy: 4e-3) |
| C1–C4, C6 (mass 9e-7, frame bookkeeping 3.6e-15, table frame 1.3e-13, ΣV) | pass |
| C5 CoM − x_c (R_N units), 15 samples | monotone 0.001 → 0.022, max **0.022** (limit 0.5; legacy shallow 0.002; P4a 0.014) |

The 4.6 % force imbalance and the late growth of C5 are the same effect: the law is the CLASS CDM growth (baryons partly clustering at k ≤ 80, ∂g/∂ln a fitted to 1.8e-2), while the BlockAMR run integrates Ω_c-sourced dynamics, which is the smooth-baryon equation. For k ≲ 1e3 these differ by 4 % or more (§2),
so a law fitted on that band is not a solution of the integrated dynamics. **The consistent use of the smooth-baryon dynamics is k ≳ 1e4 (microhalos); for gas-bearing zooms the baryons need the two-fluid path (P7b/P7c).** A higher rank would reduce the ∂g/∂ln a error but not the dynamics mismatch.

## 6. Problems, limits

* Smooth-baryon criterion 1e-3 against CLASS is met only for k ≳ 1e4 h/Mpc (z_start = 1000 → 30); at 1e3 CLASS differs by 4.3 %. CLASS ends at 1e4; the 1e4…1e7 extension is the same ODE (validated only to the continuity checks above, as in P1).
* The shallow-case MUSIC fields are not a z = 1000 realisation; a physical z = 1000 deep zoom needs MUSIC runs with the CLASS z_start transfer (`transfer = camb_file` from `lin_T`) — not done here.
* The 1D PM check is with 128 cells/λ; CIC+FD4 needs ≥ 256 cells/λ or PM-HA for 1e-3.
* θ_c is the N-body-gauge velocity (−𝓗 dδ_c^sync/dln a); horizon-scale gauge differences (k ≲ 0.05 at z = 1000) are not modelled; tests are sub-horizon.
* GPU zoom (`GPUZoom`) and BlockAMR's gas-side cosmology (MultiCode) have no radiation option; only the hybrid-zoom particle/frame path and the PMSim/GPUPeriodic PMs.
