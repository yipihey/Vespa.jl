# P9b validation criteria, FROZEN 2026-11-12 before any P9b run

Case: T4 B1 as in P9 (R_T = r_tau(0.4) = 29.4 cells, T4 B1_tau0.4 table, WL parent, z = 30/25/20), fine tier R_f = 18 cells = 2.6 R_L
(a value found POST HOC in P9, declared here), merged-lattice tilings H2 = {1,4^3}, H3 = {1,2^3,4^3}, H4 = {1,2^3,4^3,8^3}, plus the control H1 = all singles (106 503 particles).
Runner: BlockAMR HybridZoom (not ZoomRun), topgrid h_top = 8 h_parent (n_amr = 3), lattice hole ON (analytic hole off), TIER-FOLLOWING static refinement
(tier j refined to the level l_j = ceil(log2(h_top/d_j)), d_j = 2^j h_parent) plus the existing dynamic refinement on tier 0, Float32 particles, Float16 level pools as in P3/P6,
mode :frame, 200-step WL list. Cube-averaged softening on wherever block >= 1.5 h_level of the topgrid.
Measures: P9 definitions (C1, C2, C4, C5 on the fine-tier particles ID by ID vs the parent; C6 zone-N variant in the sphere R_f/2), thresholds (z=30/25/20): C1 0.1/0.1/0.25 h,
C2 0.01/0.01/0.03 (n/e when the parent group has < 10 particles), C4 0.1/0.1/0.5 h, C5 0.1 h, C6 0.02.
Pass rules:
 Q1 lattice hole (shallow_ode, a_start): NULL test (psi=0, no ext, frame=0) <g'> and max over particles |g'| <= 1e-6 |g_f| ("roundoff"; Float32 topgrid); and the real <g'>/|g_f| <= 4e-3.
 Q2 H1 control: BlockAMR discretisation. Reported; every H1 value <= the threshold, else the BlockAMR path itself is not validated and H2-H4 verdicts are void.
 Q3 absolute: H2, H3, H4 each <= threshold in every evaluable cell.
 Q4 relative: H3, H4 <= max(1.5 x H2, 0.25 x threshold) in every evaluable cell, where H2 is the BlockAMR 2-tier run.
 Q5 refinement restriction: counts of tier-j particles inside refined tiles of a level l > l_j, as a fraction of tier j: <= 2 % for every tier (interface layer of one tile); tier 0 particles are refined to l_0 (all).
 Q6 no coarse (block > 1) particle within 2 R_200 at any output.
 Q7 no divergence; mass drift <= 1e-4.
The many-level BlockAMR machinery PASSES iff Q1-Q7 hold (Q1 may be reported separately). Deviations are labelled post hoc.
