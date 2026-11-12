# P9 validation criteria, FROZEN 2026-11-12 before any many-level run (written before scripts/p9 runners existed)

Setup: ADR-0007 T4 periodic 1 h^-1 Mpc parent (WL, 512^3, z=200->20, outputs z=30,25,20), target B1, R_T = r_tau(tau=0.4, z=20) = 0.0574342 h^-1 Mpc (29.4 cells),
table = the T4 B1_tau0.4 table (R_N = R_T), fixed GPU generator, ZoomRun :lpt, spectral_matched kernel, parent-coordinate mode, ns_images, Float32, T4 step list (200 steps).
Fine tier: lattice points with s < R_f = 10 cells = 0.01953 (1.47 R_L; contains 100 % of the 1317 target FoF members, max s = 8.55 cells).
Variants (all exact tilings of {s < R_T}; fine points never merged; block accepted iff all points in [R_f,R_T) and centre s >= tier inner radius):
  H2  : 2 tiers  {1, 4^3}, inner radius of 4^3 = R_f                       (reference ii, "2-tier hybrid at the same R_T")
  H3  : 3 tiers  {1, 2^3, 4^3}, radii geometric R_f -> R_T
  H4  : 4 tiers  {1, 2^3, 4^3, 8^3}, radii geometric R_f -> R_T            (the many-level case; 16^3 does not fit in R_T = 29.4 cells)
  ALL : the existing T4 all-fine zoom (B1_tau0.4, 106503 particles), measured on its s < R_f subset (reference iii, information only).
Measures (ADR-0007 T2a metrics.jl, unchanged): C1, C2, C4, C5 on the fine-tier particles (ID by ID against the parent, ids_mask = the target FoF members);
C6 = zone-N variant: CIC density of the FINE-tier particles of the run vs the parent's same IDs in the Eulerian sphere R_f/2 about the parent centre (R_N -> R_f).
C3 not evaluable (R_200 < 2 cells). Reported additionally (not frozen as pass/fail): C6 with ALL particles (V-weighted) vs all parent particles.
Thresholds (z = 30 / 25 / 20): C1 0.1/0.1/0.25 h, C2 0.01/0.01/0.03 (not evaluable if the parent FoF group has < 10 particles), C4 0.1/0.1/0.5 h, C5 0.1 h, C6 0.02.
PASS (per variant, per evaluable cell):
  P1  absolute: measure <= threshold  (verdict reported per variant);
  P2  relative (the T6 rule): H3 and H4 value <= max(1.5 x H2 value, 0.25 x threshold) in every evaluable cell  -> "many-level is not worse than the 2-tier hybrid";
  P3  construction: |dM|/M, |dP|/P, displacement-moment <= 1e-12, exact tiling asserted, no divergence, particle-count saving vs ALL reported;
  P4  contamination: no coarse (block size > 1) mass within R_200 and 2 R_200 about the parent centre at any output (reported with the fine-sphere fraction).
The many-level machinery PASSES iff P1 holds for H4 at z=30,25,20 for all evaluable cells and P2 holds for H4 and H3, P3 and P4 hold.
Nothing is changed after seeing results; deviations are labelled post hoc.
