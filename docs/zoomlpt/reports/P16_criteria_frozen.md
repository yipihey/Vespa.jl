# P16 criteria, FROZEN 2026-11-17 before any BlockAMR step of P16

Order (T. Abel): the 3σ, 1.07e6 M☉ P13c target in the 16384 h⁻¹Mpc PANPHASIA universe at **level 26 (1.85 M☉ particles)** with the
**smallest allowed fine region R_f = 2.6 R_L**, z = 200 → z_end ≈ 15.5 (just past the first M_200m = 1e6 M☉ moment), on the ADR-0009
BlockAMR (S1 overlap defaults, block-sparse MG, asynchronous movie tap); a level-25 companion at the same R_f and the same finest dynamic
cell; a level-26 movie; a level-27 estimate. Branch `blockamr-overlap`, worktree `~/Projects/Vespa.jl-overlap`.
Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p16/`. Scripts: `lib/ZoomLPT/scripts/p16/`. Budget: about 3 GPU-h in total.

Why a new level-25 reference: the P13c/P14/P15 runs used the dense level MG, which reverted or capped the finest-level solves (erratum to
P13c–P15, ADR-0008). Their finest force resolution was effectively the parent's, so P13c is not a level-25 reference for profiles.

## What was known before this file (no P16 BlockAMR step)
* `many_level_layout` tolerance fix (commit bc4a7fee): its test (`test_deepzoom.jl`, incl. the P16 regression) passed, 123/123.
* Layout (`layout16.jl`, CPU), R_L = 12.624 kpc/h, R_T = 27.6 R_L = 348.4 kpc/h (the P13c/P15 r_τ(0.4, z = 15) last crossing; re-derived by
  `prepare16.jl` from the embedded field and required to equal it to 0.1 R_L):

| | level 26 (main) | level 25 (companion) |
|---|---|---|
| R_f | 32.8247 kpc/h = 2.6003 R_L | same |
| tiers J, levels | 6, 26..21 | 5, 25..21 |
| r_out [R_L] | 2.6 4.17 6.69 10.73 17.21 27.6 | 2.6 4.69 8.47 15.29 27.6 |
| particles (tier 0) | 1.81e7 (1.02e7) | 3.35e6 (1.27e6) |
| m_p (tier 0) | 1.848 M☉ | 14.78 M☉ |
| NB, h_top, L_dom | 192, 7.8125 kpc/h, 1.5 h⁻¹Mpc | same |
| static finest cell | 0.244 kpc/h (5 static levels) | 0.488 kpc/h (4) |
| hard rules | shell 81 cells (≥ 17), coarse tile OK, Φ_ext R_union/R_valid 0.108/0.556 | shell 54 cells, OK, 0.108/0.556 |

  marg_fac = 3, B = 8, R_f ≥ 2.6 R_L: all hard errors in the library and re-checked by `prepare16.jl`.
* Level-25 old-solver reference for the Lagrangian reach (P13c, `minRf.py`): R_200 members' max |q|/R_L = 1.48 (z = 18), 1.70 (17),
  1.80 (16), 2.00 (15); 1e6 M☉ crossing at z ≈ 15.9. R_f = 2.6 R_L therefore holds every member to z = 15 with a margin of 1.3.

## Run matrix (declared)
Both levels: z_start = 200, dynamic frame (`:gathered`), all-matter Poisson source, fd4amr, lattice hole, compensated drift, dipole term
OFF, P13c step rule (`rho10`, η = 0.05), table valid to D(z = 14) at least, outputs z = 30, 25, 20, 18, 17, 16.5, 16, 15.5 (full snapshots:
xrel, qrel, prel, tier, ids, V) + `snap_Mcross.h5` at the first step with M_200m ≥ 1e6 M☉ (online tracker), tier-0 snapshots every Δz = 1.
* **A (level 26), NDYN = 1, finest cell 0.122 kpc/h**, refinement threshold NREF = 64 level-26 masses per cell (= 8 level-25 masses: the
  same physical density as level 25 with NREF = 8). Movie tap on every step (asynchronous).
* **B (level 25), NDYN = 2, finest cell 0.122 kpc/h**, NREF = 8. A and B have the same finest dynamic cell and the same physical refinement
  density at 0.122 kpc/h; they differ in mass resolution (8×) and in that A's 0.244 kpc/h level is static over tier 0.
* **C (level 26), NDYN = 2, finest cell 0.061 kpc/h**, NREF = 64: run only if A + B + preparation ≤ 2.3 GPU-h and C projects to fit the
  rest of the 3 GPU-h.

## Memory mode (decision rule, declared)
`:device` if `stream_plan(hier; budget = 42 GiB, touches = :global)` says the hierarchy fits at the start AND the projected late-time peak
(late block count × the measured device bytes per block + particles) is ≤ 40 GiB; otherwise `:stream` (which HybridZoom covers only for
a static streamed leaf: then the run is not made and the layout is reported). Late block counts are projected from the P13c level-25
snapshots (`blocks_est.py`) and the early measured bytes per block, not from a_start. Memory is logged at every output (`memory.log`).

## Cost gate (declared)
Total ≤ 3 GPU-h (preparation of both levels + runs + tests). The late-time step cost is projected from the ADR-0009 measured in-core
costs (N1 0.326 s/step for 67 k blocks / 12.6 M particles; M1 0.247 s/step) scaled by the projected late block and particle counts;
if a run's measured late step time exceeds 2× its projection or the remaining budget, it is stopped with a checkpoint (`P16_MAXWALL`)
and reported. Peak GPU memory > 42 GiB aborts.

## Pass/fail criteria (A and B; C if run)
* **K1 (main): ZERO tier ≥ 1 particles within R_200m at every full output and at the crossing snapshot** (spherical overdensity 200 ×
  mean matter density about the shrinking-sphere centre of the main FoF group, `analyze14.py` conventions). Outputs where no R_200m
  exists (no SO halo with ≥ 200 particles) are reported as "no halo", not as passes. Counts within 2 and 3 R_200 and the nearest
  coarse particle in units of R_200 are reported.
* **K2 mass**: particles tile {s < R_T} exactly (Σ V ratio − 1 ≤ 1e-12, count = table zone-N elements); grid mass drift ≤ 1e-4.
* **K3 containment**: u in (0, 1) at every output and at the end, Φ_ext footprint ratio < 1 at every output, no NaN/Inf.
* **K4 frame**: a_start identities <p′>/|p_f| ≤ 1e-9 and, on the dynamic frame, <g′>/|g_f| ≤ 4e-3 (table-frame value reported);
  |x_dyn − x_c(table)| ≤ 0.02 R_T at every output.
* **K5 (C5, phrased honestly)**: the IC carries a constant offset of the volume-weighted particle CoM from the frame centre (~1.1e-4 R_T
  in P15: the lattice-centroid offset of the tiered lattice, fixed at a_start, not a dynamical drift). Gated: the CHANGE of the vector
  CoM_V − x_dyn from its a_start value ≤ 1e-5 R_T at every output. The constant offset itself is reported, not gated.
* **K6**: tier-j particles in too-fine tiles at a_start ≤ 2 % per tier.
* **K7 MG health (new)**: from the solver's counters (`BlockAMR.bsmg_stats`, guard reverts counted with `BAM_BSMG_DIAG=1`, dense
  fallbacks from the MG dump hook), per output interval: ZERO reverted block-sparse solves, ZERO solves at the iteration cap (`capped`),
  ZERO dense-solver fallbacks. Solves, iterations per solve and entry exits are reported per output (`mg_health.csv`).
* **K8**: outputs written; the 1e6 M☉ crossing located (step, z, N_200) in A and B.

## Reported, not gated (definitions frozen)
* M_200m history and the z of the 1e6 M☉ crossing with N_200 (tracker every 4 steps, every step once M_200m > 0.7e6; snapshots).
* Members' max |q|/R_L (and 99/99.9 %) at each output, compared with the level-25 old-solver table above.
* Relaxation: centre offset (shrinking-sphere centre vs CoM within R_200) / R_200, virial ratio 2K/|W| within R_200, shape c/a, b/a.
* Density profiles at matched times (z = 16, 15.5 and each run's crossing): Power et al. (2003) convergence radius r_P per run;
  r_10 % = the smallest radius beyond which ρ_A/ρ_B stays within 10 % out to R_200 (A vs B: mass resolution at matched force
  resolution; A vs C: force resolution, if C runs). No inner slope is claimed inside max(r_P, r_10 %, 2 finest cells).
* Substructure census inside R_200: self-bound overdensity groups (kNN-density hill climbing on all particles within R_200, iterative
  unbinding against the group's own potential), counted above 32 particles of each run and above a common mass 1.5e3 M☉ (100
  level-25 particles), with masses and distances.
* Movie: `P15` renderer, 1080p H.264 yuv420p MP4 < 50 MB, poster at the crossing, ≤ 1280 px JPEG; frames inspected.
* Level-27 estimate (memory and cost from the measured level-26 numbers; `:stream` need; blocked restrictions). Not run.
