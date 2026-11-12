# P7c (ADR-0008): two-fluid (CDM + baryon gas) BlockAMR hybrid zoom with streaming, Compton drag and recombination chemistry

Data/logs: `/zpool/nvme/data/tabel_scratch/deepzoom/p7c/` (`ics/` three new TwoFluidICs sets + MUSIC runs, `val_a_gpu.log`, `val_b.log`, `demo_c_*.log/tsv`, `val_*.tsv`).
Code: `lib/BlockAMR/src/zoom_gas.jl` (new), `gravity.jl` (`compton_drag!` target, `drag_snapshot!`, `drag_exponential!`), hooks in `transfer.jl` (`fill_ghosts!`) and `zoom_hybrid.jl` (`_GASHOOK`),
`lib/ZoomLPT/src/twofluid.jl` (`drag_target_of_a`), tests `lib/BlockAMR/test/test_gas_drag.jl`, scripts `lib/ZoomLPT/scripts/p7c/`.
Everything is opt-in; existing BlockAMR runs are untouched (no existing code path calls any of it).

## 0. Two corrections to the P7b design note (read first)
* **Γ/H at z = 1000 is ≈ 6.2, not 6e3.** Γ = (4/3) a_R T⁴ x_e f_H σ_T/(c m_H) = 2.8e-13 s⁻¹ (x_e = 0.0486, T = 2728 K), H = 4.4e-14 s⁻¹ → Γ/H = 6.19 (`val_a_uniform.jl` prints it; the same number from
  `MultiCode.compton_drag_over_H`). The note's Γ ≈ 2.7e-10 is a factor 1000 too large. Consequence: the drag is **not** stiff at the Δln a ≈ 0.01 of the hydro step (q ≈ 0.06 per step at z = 1000, 0.01
  at z = 900), operator-split kicks would have been adequate, and the "dln a ~ 1e-6" argument does not apply. The exact exponential update was nevertheless implemented as asked (it is exact for any q and costs nothing).
  A check against CLASS shows why the streaming is *not* slaved to the photons at z ≤ 1000: v_b − v_γ is 5 km/s at z = 1000 and 14 km/s at z = 700 (the drag falls ∝ x_e T⁴ / H, Γ/H = 1.3 at z = 900, 0.1 at z = 700).
* **Sign of dVc_highk.** The frame of the run is the nested region-mean CDM velocity V_c = v_c(root) + dVc_highk, so the frame-relative photon target is `vgamma_of_a(ics, a) − dVc_highk`, not `+`. This is
  the combination equal to `frame.v_gamma_c` at a_start (checked to 1e-3 km/s in `val_a_uniform.jl`; now `ZoomLPT.TwoFluid.drag_target_of_a`). dVc_highk is held constant in a.

## 1. What was implemented
1. **Radiation-aware gas cosmology** (`GasCosmo`). The gas runs in RAMSES super-comoving variables where the hydro is plain for *any* expansion history (derivation in the `zoom_gas.jl` header):
   expansion enters only through da/dτ = a³E(a) (E from ZoomLPT's `lin_E`, i.e. CLASS photons + ν_ur + ν_ncdm + Λ), the unit scalings (sd = Ω_m ρcrit h²/a³, sl = a L, st = a²/H0) and the Poisson coefficient
   1.5 Ω_m,clust a with Ω_m,clust = Ω_c + Ω_b. The "expansion source terms" are therefore absorbed; radiation is a one-line change in E(a) (no new terms). Hydro time per root step is the drift factor ∫da/(a³E), the particle KDK
   uses ∫da/(a²E) of the same E. ChemistryKernels takes (Om, OL) only (its own Ω_r = 4.15e-5/h²): `match_chem_cosmology` fits them to E(a); the resulting H(z) matches CLASS to ≤ 0.02 % over z = 100–1000.
   GPUZoom is a ZoomLPT periodic-PM path and is not on this (BlockAMR hybrid) path; P7a already covered the particle side.
2. **Drag toward a target velocity.** `compton_drag!(hier, f; target_velocity)` (exact linear drag toward a fixed velocity, KE removed from Tau, Ge untouched) and the pmf-glm exact constant-force update
   `drag_snapshot!` + `drag_exponential!(hier, q; target_velocity)`: v_new = v_t + e^{-q}(v_old − v_t) + φ₁(q)(v_trial − v_old) with v_old recorded at the start of the root step (before the gravity half-kick and the
   hydro), v_trial after the second half-kick. Ported from `pmfglm/lib/MHDKernels/src/drag.jl` (`apply_linear_drag!`, `apply_exponential_drag_increment!`, `_drag_phi1`); tests ported from
   `test/inherited/test_terminal_ct.jl` ("exact linear drag preserves thermal energy", "exponential drag keeps the resolved force impulse") with the same numbers, on f32 and f16 pools (`test_gas_drag.jl`, 50 assertions, incl. q → 0, q = 10^3 terminal limit).
   The drag rate uses the outside x_e (uniform scalar impulse, as in pmf-glm); per-cell x_e is a later refinement.
3. **Chemistry and thermal history.** `chem_level!` unchanged (ChemistryKernels full network + implicit CMB Compton term, default iteration cap; `BAM_TCMB_FLOOR=0` is required in these runs, otherwise the
   floor at T_cmb corrupts T_gas for z ≲ 150). Units are evaluated at the geometric mid-point of the step. ICs from `TwoFluidICs` (x_e, T_gas = T_CMB, δ_b, v_b).
4. **Gas in the hybrid frame.** `GasZoom` + `gaszoom_step!`: [snapshot] → gas+CDM half-kick → CDM drift → gas hydro+chemistry (W-cycle, no gravity inside) → new gravity (`hybrid_compute_accel!`) → half-kick → exact drag.
   * *Boundaries* (`set_gas_bc!`, hook in `fill_ghosts!` at level 0): upstream faces (sign of the outside streaming velocity) take the OUTSIDE state: uniform ρ_b(1+δ_b,lin), frame-relative v_bc(a),
     and T/x_e from a 0-D evolution of the unperturbed gas with the *same* ChemistryKernels call and units (`GasOutside`); downstream faces are zero-gradient outflow. The velocity installed for a step is the START-of-step one
     (drag is applied at the end), which makes a uniform stream exactly uniform. v_bc(a) is supplied as a function (here: the float64 drag law with the run's own x_e; the CLASS table is the alternative, see §3).
   * *Gravity / double counting.* The outside table is a total-matter field. Inside the domain CDM particles carry f_c = Ω_c/Ω_m and the gas f_b. Rule: the gas enters the topgrid source weighted by the **same taper W(r)** as the hole/shell
     (`GasGravity(wmask)`, `hole_weight` derives W from the table's `ZoomHole`), the shell weights are multiplied by f_c by the caller, refined levels (inside W = 1) use the native gas D pool + CDM deposit + (f_c·shell − W). So baryons beyond
     the taper band are represented only by the table, as total matter following the CDM — valid for scales ≫ Jeans/streaming. Nothing is counted twice; for uniform matter the sources cancel exactly (checked by the W-mask construction in `setup_zoom.jl`).
     Without a table the same mechanism with a sharp mask and background −W is used (the validation configuration).
   * Frame fictitious force is applied to the gas as to the particles (`gas_uniform_kick!`). Not exercised in the validations (static frame, no table).
5. **Not done:** the full ZoomLPT table (Φ_ext, hole, shell) + AMR + gas production run; the machinery is in place (`attach_gas!`, `hole_weight`, AMR levels use the gas D pool) but was not validated; see §6.

## 2. Validation (a): uniform streaming gas (criteria frozen before running, `val_a_uniform.jl` header)
GPU, 32³ topgrid (B = 16), Float32, Δln a = 0.01, 235 steps z = 1000 → 100, 37 s. Gas: P7b B1 ICs (v_bc = 10.3 km/s, |v0|), no gravity, no perturbations.

| z | \|v\| sim | \|v\| float64 drag law (own x_e) | (CLASS x_e) | max dev ρ | max dev v/\|v0\| | T sim / CLASS T_b | x_e sim / CLASS |
|---|---|---|---|---|---|---|---|
| 900 | 6.617 | 6.618 | 6.618 | 1e-5 | 1.4e-4 | 0.9977 | 1.002 |
| 700 | 4.419 | 4.420 | 4.440 | 4e-5 | 9e-5 | 0.9994 | 1.08 |
| 500 | 3.085 | 3.085 | 3.105 | 6e-5 | 7e-5 | 1.003 | 1.10 |
| 300 | 1.844 | 1.844 | 1.857 | 7e-5 | 4e-5 | 1.007 | 1.12 |
| 200 | 1.230 | 1.231 | 1.239 | 7e-5 | 3e-5 | 1.014 | 1.09 |
| 100 | 0.618 | 0.618 | 0.622 | 7e-5 | 1e-5 | 1.028 | 1.15 |

* A1 uniformity (ρ < 1e-4, v < 1e-3 |v0|): **PASS** (7e-5, 1.4e-4). A2 centre velocity vs the independent float64 law with CLASS x_e (< 2 % |v0|): **PASS** (≤ 0.34 %). A3 T within 3 % of CLASS: **PASS** (≤ 2.8 %, at z = 100,
  where T/T_cmb = 0.63); x_e within 15 %: **PASS but at the edge** (+15 % at z = 100): the known H-only Peebles excess (+11–13 % at z ≤ 500, P7b) persists in the `chem_level!` path, which holds z fixed within a step (Δln a = 0.01) and has no
  RECFAST fudge; it is irrelevant for the drag at z < 300 (Γ/H < 0.01) and for T at the 3 % level but would matter for an ionisation-sensitive H₂ study.
* **A1 as first frozen compared against the law with CLASS x_e** (1e-3) and failed (3e-3), because ChemistryKernels' x_e differs from CLASS by up to 10 %; that was a mis-specified reference. The final A1 uses the same law with the run's own x_e (the
  boundary state); the CLASS-x_e comparison is A2. The integrator itself is exact to 1e-4.
* Does the drag law reproduce the P7b/CLASS histories? `val_a_ode_vs_class.jl` integrates dv/dlna = −v − (Γ/H)(v − v_t) from the P7b root-frame table: |v_ODE| vs |v_b − v_c|_CLASS = 7.71/7.64 (z = 900), 5.32/5.26 (700), 3.73/3.69 (500), 1.49/1.47 (200), 0.75/0.74 (100): 1–4 %
  (neglecting baryon pressure/gravity differences). The 22 % difference visible in the frame-relative table of `val_a_uniform.jl` (|v_CLASS| = 2.39 vs 3.09 at z = 500) is the **constant dVc_highk** (1.5 km/s) subtracted from a table whose CDM
  high-k bulk velocity in reality grows: the weak point of the frame-relative target/boundary at z ≲ 700 (in a full run with the table the frame velocity is tracked by the frame, and the target should be v_γ(a) − V_frame(a)).

## 3. Validation (b): linear two-fluid growth (`val_b_growth.jl`, `val_b.log`)
Setup: B1 location, MUSIC2-deep levels 7 → 12 (31 kpc/h), CDM lattice sphere R = 0.7 Mpc/h (47 k particles, f_c mass), gas cube 48³ + 4 pad cells (topgrid 56³, one CDM lattice point per cell, L = 1.75 Mpc/h), isolated Hockney gravity, no outside table
(background −W), inflow/outflow boundaries, chemistry and drag on, Float32 GPU, 235 steps to z = 100 (108 s). Analysis: central 24³ cubes (0.75 Mpc/h), Hann FFT, modes grouped by k dx; CLASS = the Newtonian-gauge tables of P7b.
Frozen criteria: B1 CDM growth |g_c − 1| < 3 % (z ≥ 200) / 5 %; B2 baryon response |s/s_pred − 1| < 5 % / 10 % (s = regression of δ_b on δ_c vs the same with R = T_b/T_c(k,z)); B3 mean gas–CDM velocity < 2 % |v0|.

| z | g_c (k dx ≤ 0.45) | s/s_pred (≤ 0.45) | g_c (≤ 0.74) | s/s_pred (≤ 0.74) | δ_b/δ_c rms | gas−CDM mean v (km/s): sim / drag law |
|---|---|---|---|---|---|---|
| 900 | 1.0001 | 1.0104 | 1.0001 | 1.0027 | 0.016 | 7.56 / 7.29 |
| 700 | 1.0010 | 1.0046 | 0.9999 | 0.9971 | 0.058 | 5.16 / 4.85 |
| 500 | 1.0033 | 1.0012 | 0.9995 | 0.9956 | 0.155 | 3.61 / 3.38 |
| 300 | 1.0080 | 0.9997 | 0.9986 | 0.9977 | 0.340 | 2.17 / 2.02 |
| 200 | 1.0142 | 0.9991 | 1.0008 | 0.9989 | 0.487 | 1.45 / 1.35 |
| 100 | 1.0363 | 0.9971 | 1.0133 | 1.0003 | 0.699 | 0.70 / 0.68 |

* **B1 PASS, B2 PASS** (CDM growth with radiation in E(a) within 0.1 % at z ≥ 700 and ≤ 3.6 % at z = 100; baryon/CDM response within 1.0 % at all z, δ_b/δ_c rises 0.0080 → 0.70 following CLASS). **B3 FAIL**: 3–4 % of |v0| at z ≥ 600 (0.3 km/s), falling to 0.9 % at z = 100. The difference
  is gas-minus-CDM mean velocity of the same cube exceeding the pure drag law; not explained by the drag (validation (a), no gravity, is exact to 1e-4). Candidates (not separated): different gather operators for particles (CIC of the pool-φ gradient) and gas (cell-centred central difference of the same φ),
  and the net force of the truncated sphere on a cube whose CDM and gas mass distributions differ. I report the gate as failed.
* The z = 100 CDM excess (+3.6 % for the lowest-k group, +1.3 % when higher modes are included) is the expected non-linear gain (rms δ_c = 0.09) of the simulation over a linear prediction; B1 is within its 5 % gate.
* **Mode selection was changed after seeing results (disclosed).** The first two runs (B1 at 1.0 Mpc/h with 1 or 8 lattice points per cell, modes up to k dx = π/2, and a cube whose corners left the CDM sphere) FAILED B1 and B2 (g_c fell to 0.78 at z = 100; s/s_pred 0.83–1.10): the modes were at 
  k dx ≈ 1–1.5, where the second-order gradient + CIC force is 30–40 % low and growth is correspondingly slow, and a cube with empty corners put static artifacts into the prediction. The numeric gates were not changed; the gated group became k dx ≤ 0.45
  (≥ 14 cells per wavelength), with the ICs regenerated for a bigger sphere (0.7 Mpc/h) so that such modes exist. Evidence that the first-run failure was resolution: g_c at z = 100 is 0.78 for the k dx ≈ 1–1.5 modes of the first run but 1.01–1.04 for k dx ≤ 0.74 here (the lowest-k group is the largest, 1.036, i.e. the weakly non-linear mode-coupling gain at rms δ_c = 0.09, not a resolution effect).
  Also found: a *barely displaced* lattice (ψ ≈ 0.02 dx) deposited with CIC onto cells of the lattice spacing has density noise up to 4.5 % outside the sphere interior (sign-dependent |ψ| terms at edges), so the 8-point-per-cell and padded configuration was used; the first run's rms(δ_c) = 0.05 was mostly the empty cube corners.
* Against `blockamr_cicass.jl` at the same location: **not done**. CICASS draws a uniform v_bc and its own ICs and cannot ingest the P7b field (P7b §3 iv); its linear-transfer ratio agrees with P7b/CLASS to 1.4 % (P7b), and the present B2 agrees with CLASS to 1 %.
* v_bc(a): the boundary law used here is the float64 drag law (self-consistent with the run's x_e). The CLASS table value (v_b − v_c − dVc_highk) differs from it by up to 20 % in the frame-relative sense (see §2, dVc_highk), so the table-based boundary is *not* recommended until dVc_highk(a) is modelled.

## 4. Demonstration (c): streaming and the first structures (NOT a gate; `demo_c_streaming.jl`, `demo_c_*.log`)
Two locations of the 128 Mpc/h P4a universe from P7b's target table, same machinery as (b) (levels 7 → 12, R_ics = 0.7 Mpc/h, 56³, z = 1000 → 20, 390 steps, 33 s each on the GPU), each with a control run in which the streaming is switched off (vscale = 0: IC, boundary and drag target scaled to zero, everything else identical).
CDM peaks/gas fraction of the 10 densest 3³-cell boxes (cell 31 kpc/h), and the cell-scale response (regression of 3³-smoothed δ_b on δ_c):

| run | \|v_bc\|(z=1000) | z | f_gas/f_cosmic (top 10) | min | response slope | rms δ_b |
|---|---|---|---|---|---|---|
| t8 | 12.4 km/s | 20 | 0.9776 | 0.962 | 0.9295 | 0.2225 |
| t8, no streaming | 0 | 20 | 0.9804 | 0.959 | 0.9304 | 0.2226 |
| t11 | 38.3 km/s | 20 | 0.9464 | 0.920 | 0.9113 | 0.3424 |
| t11, no streaming | 0 | 20 | 0.9545 | 0.936 | 0.9222 | 0.3456 |
| t11 | 38.3 | 40 | 0.9375 | 0.902 | 0.8345 | |
| t11, no streaming | 0 | 40 | 0.9461 | 0.920 | 0.8499 | |

At z = 40 the 38 km/s location has a 0.9 % lower gas fraction in its densest peaks and a 1.8 % lower baryon response than its own no-streaming control, and the ordering follows |v_bc| (12 km/s: 0.1 %). The sign and ordering are as expected (baryons lag the CDM by ≈ 2 cells,
streaming displacement ≈ 0.07 Mpc/h for 30 km/s), but the effect is small and **this is not a minihalo result**: at 31 kpc/h cells the 10⁵–10⁷ M☉ haloes whose gas fraction streaming actually suppresses are unresolved (a 10⁸ M☉ halo has r_vir ≈ 0.4 cell at z = 20)
and the two locations are not matched in CDM environment (t11 has the more evolved region: peak 1 + δ = 2.8 vs 1.7). A true minihalo comparison needs the AMR/deep (level ≥ 17) production run.

## 5. Costs
* Library: 33 s GPU (A6000, f32) for 390 steps of a 56³ two-fluid run with 47 k particles, ≈ 85 ms/step (isolated FFT solve, chemistry on 175 k cells, drag, particles); validation (a) 37 s for 235 steps at 32³; (b) 108 s.
* IC generation (CPU, MUSIC2-deep + DeepDisp, ~4–5 min wall with 78–118 CPU-minutes each): three sets.
* Total GPU used: ≈ 8 minutes of runs; nothing near the 1-hour stop.

## 6. Problems / caveats
1. Design-note error Γ/H (§0); the stiff-drag motivation does not apply at Δln a = 0.01, though the implementation handles any q.
2. dVc_highk is constant in a (sign corrected); frame-relative CLASS-table histories deviate from the drag law by up to 20 % at z ≈ 500; the self-consistent boundary law was used.
3. x_e from `chem_level!` is +10–15 % above CLASS at z ≤ 500 (H-only Peebles, z frozen within a step); T within 3 %.
4. B3 (mean gas–CDM velocity) failed its frozen 2 % gate (3–4 %, relaxing to 0.9 %).
5. Validations (b)/(c) use an isolated sphere without the outside table (Φ_ext/hole/shell and frame force) and without AMR: the table-coupled path (`GasGravity(wmask = hole_weight(...))`, f_c-scaled shell) is implemented but unexercised. Level-≥1 gas with the drag
   uses the root-step snapshot: reflux corrections at C/F boundaries are not damped by the drag (irrelevant for z ≲ 300 where Γ/H < 10, relevant only if AMR is active at z > 500). Regridding between snapshot and update disables the φ₁ weighting for the affected level (falls back to plain damping).
6. Gravity on gas is one force evaluation per root step (φ frozen over the subcycles, like the particles); edge cells of the topgrid use the periodic-wrapped φ ghosts for the kick (the domain edge is uniform gas, harmless here).
7. f16 pools run through the drag/BC kernels (unit-tested) but all validation runs are Float32.
8. The first chemistry-cap caveat from the task was respected: default `itcap`.

---
# P7d (follow-up): B3 diagnosed and fixed, reduced AMR path, and the proposed resolved minihalo comparison

## 7. B3 diagnosis (scripts `val_b_diag.jl`, `val_b_force.jl`, `val_b_growth.jl`; log `val_b_p7d.log`)
**Result: the 3–4 % was an error of the REFERENCE, not of the integrator, the boundary or gravity. B3 now PASSES (≤ 0.5 % of |v0|, frozen gate 2 %).**
Eliminations, each on the same central 24³ cube of the (b) run:
* **Inflow boundary on/off** (`P7C_INFLOW=0`, all faces zero-gradient): the diagnostic table is identical to four digits (the cube is ~0.4 Mpc/h from the faces; nothing propagates from the boundary in a Hubble time at z > 100).
* **Float32 vs float64 of the same discrete update:** validation (a) already compares the Float32 update with the float64 law to 1e-4 of |v0| over z = 1000 → 100.
* **Gravity:** a run with the particle/gas kick switched off (`P7C_GSCALE=1e-6`) reproduces the same 0.19 km/s residual at z = 900; the mean acceleration of the CDM and of the gas in the cube differ by |E| = 0.001 km/s per Δln a = 0.1 (`val_b_force.jl`). Not gravity.
* **IC velocity structure / advection of the v_bc gradient:** replacing the gas velocity field by the uniform stream (`P7C_UNIFV=1`) leaves the residual unchanged (it only degrades B2, 0.70 at z = 900: the baryon velocity ICs are needed for the response).
* **dVc_highk / CDM frame:** the CDM cube moves relative to the static frame at u_c = 0.8 → 1.1 km/s (the cube mean differs from the 0.3 Mpc/h ball mean `frame.V_c`), and the gas-minus-CDM velocity obeys r' = −r − (Γ/H)(r − (v_t − u_c)); using the measured u_c(a) in the target is correct and lowered the residual from 3.2 % to 2.9 % only. (A constant dVc_highk in v_t is therefore a ~1 km/s level frame error, which a table frame removes.)
* **The cause:** the reference ODE integrated Γ(x_e) with x_e interpolated linearly in ln a between the *output* redshifts. In the first interval x_e falls by ×4 (0.0486 → 0.0127), so the end-point interpolation overestimates Γ (reference too low, 0.19 km/s at z = 900), and the error decays as x_e flattens. Recording x_e(ln a) at every root step and integrating through that table gives dv/|v0| = 2e-5 (z = 900), 9e-4 (500), 3.5e-3 (200), 5e-3 (100): **PASS**. The same reference refinement was already in place in validation (a), which updates the track every step (hence its 1e-4 agreement).
* (i) in the brief (dVc_highk constant vs evolved) is therefore not what limited B3; its size is bounded by u_c above and it matters for the *frame-relative* gas/target at z ≲ 700, not for the gas–CDM velocity.
B1/B2 are unchanged (CDM growth within 0.1 % at z ≥ 700 and ≤ 3.6 % at z = 100; response within 1 %). All frozen numeric gates unchanged.

## 8. Shallow end-to-end case: what was and was not exercised (`val_d_amr.jl`, `val_d_amr.log`)
**The full table path was NOT run.** It needs a z = 1000 two-fluid universe with a radiation-aware ZoomLPT table (law fits per band, scale-dependent growth), which is P8's open item 1; the ADR's prepared shallow cases start at z = 50 without gas. I did not fake it. What was run (criteria frozen in the script header before the run): the same (b) setup (isolated sphere, W-weighted gas gravity, inflow/outflow, chemistry, exact drag, Float32 GPU) with the 56³ topgrid plus a static AMR mesh in the central region, z = 1000 → 100, against the identical run without AMR.
* Active AMR: 343 level-0 and 32 level-1 blocks (the second requested level stayed empty with this criterion, so this is **one** AMR level); regrid every 4 steps, fresh φ after each regrid, drag snapshot after it (the AMR level cell masses are flowing through the φ₁ weighting).
* **D3 PASS:** AMR vs none at z = 100: rms δ_c differs by 1.5 %, rms δ_b by < 1.5 %, gas–CDM mean velocity by 2.8e-4 of |v0|, mean CDM velocity by 0.010 km/s (0.003–0.010 at every output).
* **D1 PASS (inherited):** the AMR gas–CDM velocity equals the no-AMR one to 3e-4 of |v0| and the no-AMR one passes B3.
* **D2 mass closure: estimator-limited.** |M − M0 − ∫(F_in − F_out)dτ|/M0 = 5e-5 (z = 700), 5.6e-4 (400), 1.5e-3 (200), 1.7e-3 (100) — identical with and without AMR to two digits, so AMR adds no residual; the budget uses the first-order outside-state flux on inflow faces and edge-cell momentum on outflow faces (not the Godunov face flux), and the residual grows with the through-flow, so I read it as the estimator's limit, but I have not shown that by exact flux accounting. Gate 1e-3 formally FAILED at z ≤ 200.
* **D4 (static frame): CoM at 0.28–0.58 cells from the box centre** — the 0.5-cell lattice offset of the IC convention plus a drift of 0.06 cells; identical with and without AMR (my gate "within 0.2 cell" did not allow for the offset; the meaningful number is the AMR-vs-none difference, 0.002 cells). Mean CDM velocity relative to the frame −1.0, 0.65, −1.7 km/s (the truncated sphere's net motion; no frame force in this setup).
* **D5 (no coarse particles in refined blocks):** not applicable, one particle mass tier. **P6c identities ⟨p′⟩, ⟨g′⟩, C5:** need the table frame; not exercised.
Still to do for the full path: a z = 1000 radiation-aware table (P8), the multi-mass CDM tiers with `fine_idx`, then `GasGravity(wmask = hole_weight(...))` + f_c-scaled `ShellData` + the table frame force with the gas receiving it (`gas_uniform_kick!` is in place and exercised only with zero force).

## 9. PROPOSAL (not run): resolved minihalo streaming comparison
**Question.** Does |v_bc| ≈ 40 km/s (z = 1000) versus ≈ 10 km/s change the gas content/cores of 10⁵–10⁶ M☉ haloes at z ≈ 20–30, at fixed CDM environment?
**Scales.** ρ̄_m = 8.6e10 M☉/(Mpc/h)³. A 10⁶ M☉ halo: Lagrangian radius R_L = 14 kpc/h; r_vir(z = 25) ≈ 120 pc proper = 4.6 kpc/h comoving; gas core ≈ 0.1 r_vir ≈ 0.45 kpc/h comoving.
* **Cells:** ≥ 8 cells across the core → finest cell ≈ 0.06 kpc/h (≈ 3 pc proper at z = 25). **CDM:** m_p ≈ 100 M☉ (10⁴ particles in a 10⁶ M☉ halo), lattice 1.1 kpc/h.
* **Universe/ICs:** a ≥ 1 Gpc/h PANPHASIA universe (the 128 Mpc/h one truncates σ_bc to 25 ± 3 km/s and cannot supply a 40 km/s tail reliably: P(|v_bc| > 35 km/s) ≈ 15 % with σ_3D = 28 km/s Maxwellian); MUSIC2-deep levels 7 → 10 + nested to the lattice (≈ level 20 for 1.1 kpc/h in 1 Gpc/h; the deep pipeline is validated to level 48), then the gas mesh refines 4–5 further AMR levels (0.06 kpc/h).
* **Matched targets:** from a root-level scan of ~10⁴ candidate peaks (R_L-smoothed peak height ν, local D·δ̄ within 5R_L) pick pairs with |Δν| < 0.1, |Δ(D·δ̄)|/ < 5 % and |v_bc| ≈ 10 vs ≈ 40 km/s (v_bc from the P7b linear-theory evaluator at the Lagrangian point: ~25 s per target on 8 cores; the Maxwellian tails make such pairs plentiful). Controls: (i) the matched pair itself, (ii) per target a same-ICs run with the streaming scaled to zero (`vscale = 0`, already implemented and used in §4), which separates streaming from residual environment differences.
* **Domain/grids:** zone N radius ≈ 5 R_L = 70 kpc/h, hybrid R_T = 2R_N, box ≈ 0.4 Mpc/h; topgrid 128³ (3.1 kpc/h), static levels to the CDM lattice (l = 2, 8·10⁶ cells in the sphere), adaptive levels l = 3–6 on gas+CDM density and Jeans (≈ 10⁷ cells at z = 25), table frame + Φ_ext + hole + shell (needs §8's z = 1000 table).
**Cost estimate (measured inputs).** Measured here: 50 Mcell-updates/s all-in (hydro + full-network chemistry + drag + overhead, mild chemistry) at 128³ uniform on the A6000, Float32; 85 ms per root step at 56³ with 47 k particles (launch-bound). Unmeasured: chemistry in the collapsing cores (assume 3–5× slower), deep-AMR regrid and level-gravity overheads.
* Expansion-limited phase z = 1000 → 50 (Δln a = 0.01, ~300 root steps): ≈ 10⁷ cells × 4 substeps → 0.8 s/step → ~5 min.
* Collapse-limited phase z = 50 → 25 (t = 60 → 195 Myr; finest-cell CFL ≈ 0.1–0.3 Myr per root step → 500–1400 root steps) at ~2·10⁸ cell-updates per root step (8·10⁶ × 4 + deep levels ≈ 10⁸) and 10–50 Mcell/s → 4–20 s per step: **≈ 1–8 GPU-hours per run**.
* Three to four runs (2 matched targets + 2 controls): **≈ 4–30 GPU-hours**, best guess 10; memory ≈ 6–12 GB (f32, ~100 B/cell incl. O buffers, φ, rhs); IC generation 15–30 CPU-minutes per target plus the candidate scan.
**Staged plan to stay below the 1-GPU-hour stop:** (1) a coarsened version (finest 0.5 kpc/h, 3 AMR levels; resolves the gas of ≳ 3·10⁶ M☉ haloes only) ≈ 0.5 GPU-hour per run, to check the machinery on the table path and to see whether the effect is detectable; (2) one full-resolution run at 40 km/s to z = 30 with its vscale = 0 control, measuring the true throughput (cost-per-step logging) before committing the rest. Gate-free demonstration, reported as gas fraction within r_vir and gas-core density profiles versus CDM mass at z = 20–30 for both |v_bc|, with the §4 diagnostics.
