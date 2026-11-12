# P10 validation criteria, FROZEN 2026-11-12 (before any hybrid/BlockAMR run; parent, chaos parent, table and tier sets exist, no hybrid has been run)

## Setup (as built)
* Parent: PANPHASIA periodic box L = 0.5 h^-1Mpc, 1024^3 particles/mesh (h_mesh = 0.488 h^-1 kpc, m_p = 10.0 h^-1 Msun), descriptor `[Panph1,L10,(379,641,187),S1,CH-999,VESPA_P10_L05]`, Planck18 EE+BAO+SN, sigma_8 = 0.8102, CLASS, ZeroRadiation = yes (all-matter, legacy flat-LCDM E(a), as T4), z = 200 -> 20, 200 steps (T4 step rule), outputs z = 30, 25, 20; GPU PM: CIC + continuous -1/k^2 + FD4 + CIC + KDK (ZoomLPT.parent_pm, in-core).
* Target: FoF (b = 0.2) rank 5 at z = 20 ("T005"): 124 065 particles = 1.83e6 Msun, R_L = 30.9 cells, isolated (nearest more massive halo 499 cells). z_end = 20: R_T = r_tau(0.4, z=20) = 120.7 cells = 3.90 R_L; R_S = 1.64 R_T = 197.9 cells = 0.193 N (<= 0.35 N).
* Layout: R_f = 81 cells = 2.62 R_L (>= 60 cells, >= 2.6 R_L). H1 = all single particles to R_T (7 365 551); H2 = {1, 4^3}, shells [81, 120.7]; H3 = {1, 2^3, 4^3}, shells [81, 98.9], [98.9, 120.7] (widths 17.9 and 21.8 cells >= 16). Exact merged-lattice tilings of {s < R_T}.
* BlockAMR: topgrid h_top = 4 cells (outermost tier spacing; H1 uses the same), 2 static tier-following levels, lattice hole, Phi_ext validity R_S - t/2 >= 13.9 h_top + 2 h_top (hard rule), table t = 4 h_top, LPT order 2 (see report), k_c = 0.4 k_Nyq, Float32 particles, Float16 level pools, mode :frame, 200-step list.

## Metrics (ADR-0007/T2a definitions, scripts/t4/metrics.jl, applied by scripts/p10/analyze10.jl)
C1 centre (shrinking sphere), C2 FoF mass of the target group (n/e when the parent group has < 10 particles), C4 median particle displacement, C5 centre of mass, all on the fine-tier particles (size 1, s < R_f) matched ID by ID; C6 zone-N variant: KS of the CIC node densities of the fine-tier particles in the Eulerian sphere R_f/2 about the parent centre. C3 not evaluated (R_200 - 2h is checked in the report; reported only if >= 1 bin).
Distances in units of the PARENT mesh cell h (0.488 h^-1 kpc). The ADR-0007 thresholds are kept unchanged and measured in parent cells (a cell is 4x finer than in T4, and the halo is resolved by 31 cells per R_L instead of 6.8, so the same cell-unit thresholds are physically 4x tighter than in T4); no rescaling was attempted.

Thresholds (z = 30 / 25 / 20): C1 0.1 / 0.1 / 0.25 h; C2 0.01 / 0.01 / 0.03; C4 0.1 / 0.1 / 0.5 h; C5 0.1 h (all z); C6 0.02 (all z).

## Pass rules
* Q1 identity (a_start, each of H1, H2, H3): <p'>/|p_f| <= 4e-3 and <g'>/|g_f| <= 4e-3.
* Q2 H1 control (BlockAMR with all-fine particles, vs the parent): every evaluable value <= the thresholds; otherwise the BlockAMR path itself is not validated and the Q3-Q4 verdicts are void.
* Q3 H2 and H3 vs the parent: every value <= the thresholds at z = 30, 25, 20.
* Q4 H3 <= max(1.5 x H2, 0.25 x threshold) in every evaluable cell (H2 vs the parent).
* Q5 refinement restriction: fraction of tier-j particles inside refined tiles finer than l_j <= 2 % for every tier at every output.
* Q6 no coarse (block > 1) particle within 2 R_200 of the parent centre.
* Q7 no divergence over the 200 steps; |mass drift| <= 1e-4.
* Q8 H2, H3 vs the all-fine control H1 (same code and ICs, isolates merging): every value <= the thresholds.
Verdict "the many-level machinery is validated at depth 3 against a periodic parent" iff Q1-Q8 hold. Anything else is reported as failed with numbers; post-hoc scans are labelled.
Context (not a criterion): the parent chaos floor (parent_chaos: initial displacement + U(-1,1) 1e-6 cell) is reported alongside.
