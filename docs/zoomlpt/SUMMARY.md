# Zooms with N-body inside and LPT outside: summary (2026-11-11)

**Decisions and evidence:** `docs/adr/0007-zoom-lpt-outside.md`. **Stage reports:** `docs/zoomlpt/reports/`, copied from scratch. **Code:** `lib/ZoomLPT` on branch `zoom-lpt-outside`.

## What we built
- **`lib/ZoomLPT`:**
  - real solid-harmonic multipoles and Chebyshev tables in D;
  - a versioned, checksummed HDF5 table schema (`zoomlpt-table/1`);
  - smooth Lagrangian tapers with analytic background profiles;
  - a reference PM (CIC + 4th-order FD), periodic and isolated by Hockney's method, with an isolated kernel matched to the periodic spectral operator;
  - a zoom driver in parent coordinates, with an oracle control mode;
  - a table generator that splits zones from DiscoDJNative nLPT. Its far field combines an exact direct sum, a PCS periodic remainder and an image correction.
  - Everything is ported to the GPU in Float32. A 256³ table takes 2.8 s (CPU: ~3300 s), a 512³ table 31 s, and a zoom 1–10 s.
- **MUSIC2 / PANPHASIA conventions and loaders.** Two pitfalls: the zoom domain shift is only in MUSIC's log, and ZeroRadiation must match the parent's growth.
- **Test suite:** 316 CPU tests, plus GPU tests that are skipped when no GPU is present.

## What we found
1. **Pure "LPT outside" (one N-body region, the rest LPT):**
   - **Clusters at z = 0 need a buffer of 15 h⁻¹Mpc, R_N ≈ R_L + 15.** With 10 h⁻¹Mpc the frozen gate fails: halo mass at z ≥ 0.5 (3.2 %) and the inner density PDF at z = 0. At B = 15 every evaluable criterion passes over 10 clusters.
   - **At equal resolution it is 1.2–3× less accurate than conventional coarse N-body particles** (T3), and not cheaper per step.
   - The error comes from the LPT trajectories of the shell next to the region, not from the far-field table, which matches an Ewald sum to ~2e-5 of the zone-N force.
2. **Hybrid: nested N-body levels inside, the LPT table as isolated boundary conditions** (T6, proposed by T. Abel):
   - **Truncating the coarse levels at R_T = 2 R_N and replacing everything beyond with the table matches a full periodic nested zoom** on every criterion (T6 PASS), with 8.4× fewer particles.
   - **This is the method's contribution:** a finite, isolated zoom region consistent with an arbitrarily large PANPHASIA universe. There is no periodic coarse box, and long modes enter through the table.
   - **It brings no wall-clock gain in a 500 h⁻¹Mpc test box.** That box exists only to have a parent to compare against; the parity-only image solves cost time.
3. **Minihalos at z = 20** (T4, 1 h⁻¹Mpc box, 1e5–1e6 M☉):
   - Regions from the local criterion D·δ̄_lin(<r) = τ reproduce centres, displacements and drift to ≤ 0.01 cells.
   - **The frozen rule gives τ = 0.4, i.e. 4.3–6.7 R_L.** That is at the bottom of the τ grid, and set by a PDF criterion contaminated by inflow.
   - Report L's 7–10 R_L estimate is high at z = 20. Small boxes also miss 26–60 % of σ² at 10–50 R_L, which is exactly what PANPHASIA embedding fixes.
4. **The parent PM limits linear-regime parity at 1e-3 to 1e-4** (T1): the CIC growth deficit (9.7 %), and far-force anisotropy of ~2e-3 at 10 cells. Those T1 gates were closed by decision, and the oracle control verified the coupling machinery.

## Honest failures and caveats
- **Frozen gates that failed:**
  - T1b and T1c, and T1b′ (precondition) — reference-limited;
  - T2a at B = 10;
  - T3, where the LPT outside is worse than conv-merge in 5–6 of 15 cells;
  - T5, where the tide criterion E2 was ill-posed at z = 0. Its far-field part passes.
- **Criteria I froze badly:**
  - C3 (profiles) cannot be evaluated at PM resolution anywhere;
  - C6 mixes inflow from beyond the region into the zoom score;
  - E2 includes near-field N-body noise.
- **Bugs found and fixed:**
  - the image-correction dipole: a uniform l = 1 force error of 2.7e-3 g_N. The fix did not remove the LPT drift excess;
  - an even-mesh-factor node comb;
  - a missing dQ_F term in the reference;
  - a zone-taper overlap.
- **Small samples:** 3–10 halos, one realization per box. The τ_crit of T4 is a lower bound.

## What remains
- **T2b:** port to BlockAMR, so profiles (C3) can be measured at higher resolution.
- **Production embedding:** hybrid zooms whose table comes from a Gpc-scale PANPHASIA volume, through nested MUSIC2 fields (T5 proper).
- **The open questions:**
  - the source of the LPT drift excess;
  - a better-posed inflow-free C6 and tide metric;
  - resolving τ_crit below 0.4;
  - MUSIC2's empty `convex_hull` mask.
