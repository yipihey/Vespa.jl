# P10 Part B' criteria, FROZEN 2026-11-12 before any B' run (5-tier vs 2-tier of the SAME ICs, deep merged-lattice tiers, vs the 1024^3 parent)

Substitute for the microhalo Part B (reason in the report: five doubling tiers span only R_T/R_f <= 16, so they cannot reach r_tau ~ 1e3 R_L of a microhalo).
Target T005, ICs = the parent's own 2LPT ICs. R_f = 81 cells (2.62 R_L). R_T = 190 cells (> r_tau(0.4) = 120.7 cells: LPT is better beyond r_tau, so a larger R_T is allowed), R_S = 1.64 R_T = 311.6 cells = 0.30 N (<= 0.35 N).
* H5 = {1, 2^3, 4^3, 8^3, 16^3}: 5 tiers, geometric radii 81 -> 190 cells, shells 19, 24, 30, 37 cells (>= 2B+1 = 17).
* H2b = {1, 16^3}: fine tier + one coarse tier of spacing 16 d (mass ratio 4096) over [81, 190].
* BlockAMR: topgrid h_top = 16 cells (outermost tier spacing), NB = 64 (the domain is the box), 4 static tier-following levels, B = 8, one buffer tile, trim marg_fac = 3 (default), lattice hole, Phi_ext rule R_S - t/2 >= 13.9 h_top + 2 h_top (t = 4 h_top = 64 cells: 279.6 >= 254), FD4 gather on every AMR level (`gradient = :fd4amr`, ng = 3), Float16 pools, native table order 2 (a new table for R_N = R_T), 200 steps, outputs z = 30, 25, 20.
Metrics, thresholds, units: as P10_criteria_frozen.md (C1, C2, C4, C5, C6 zone-N, against the parent, on the fine-tier particles ID by ID, parent cells).
Pass rules (no all-fine control exists at R_T = 190: 28.7 M particles):
* B1 identity at a_start: <p'>/|p_f| <= 4e-3 and <g'>/|g_f| <= 4e-3 (each of H5, H2b).
* B2 H5 vs the parent: every value <= the thresholds (z = 30/25/20). Informative only if the BlockAMR configuration itself reaches the thresholds against the parent (not so in P10b with the fd4amr gather: C2 0.07/0.045, C6 0.005); a failure is reported as such.
* B3 (the consistency test proper) H5 <= max(1.5 x H2b, 0.25 x threshold) in every cell, and H5 vs H2b (C* of H5 against H2b, thresholds as B2) <= the thresholds.
* B4 refinement restriction at a_start <= 2 % of every tier (trim on, shell rule satisfied).
* B5 no coarse (block > 1) particle within 2 R_200; no divergence; |mass drift| <= 1e-4.
Particles and cost are reported. Post-hoc variants are labelled.
