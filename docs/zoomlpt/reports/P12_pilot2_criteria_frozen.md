# P12 (pilot 2) criteria, FROZEN 2026-11-13 before any P12 run (low-resolution Lagrangian-region mapping pilot of the free-streaming microhalo zoom)

Purpose: map the Lagrangian region of the structure that collapses around the P8/P11 target at ONE particle per R_L, so that the production fine region can be sized.
It is not meant to resolve the microhalo (~4 particles at this resolution). No inner slope, profile or halo-mass-function claim will be made from it.

Setup (declared before running): same universe/target as P11 (`[Panph1,L2,(1,2,1),S1,CH-999,VESPA_MICROHALO_1]`, 1024 h^-1Mpc, target (509.4844044, 511.1737722, 513.7102154), R_L = 1.2e-6 h^-1Mpc),
z_start = 1000, CLASS x WIMP cutoff (100 GeV, T_kd = 30 MeV), A_s normalisation, smooth-baryon mode with radiation-aware E(a), rank-2 ODE growth law, GPU DeepDisp via StreamFFT, Float32.
Resolution: MUSIC2-deep levelmax = 30 (fine-tier spacing d_0 = 0.795 R_L = 1.26 particles per R_L; the smallest power-of-two spacing <= R_L), levelmin raised 8 -> 9 (MUSIC's half-box rule limits the padding
to 2^levelmin/4 cells; at d_0 ~ R_L the outer tiers need ~70-80), P11's 34 -> 30 = 4 levels fewer.
Tiers: R_f = 115 R_L (from the P11 Lagrangian-region data: 99 % of the particles within 1, 3, 10 R_L of the object at z = 28 have |q| <= 21, 41, 86 R_L), 9 tiers with spacing doubling per tier; tier radii grow by 1.77 per tier
(not 2.0: 9 tiers with exact doubling would exceed the particle budget), out to R_T = r_tau(0.4, z_end) measured on the embedded field (z_end = 28; if the table is not valid to z = 28, z_end = the last valid z, reported).
BlockAMR as P11: tier-following static refinement (marg_fac = 3, B = 8), lattice hole, gradient = fd4amr, compensated drift ON, periodic-dipole term OFF, dynamic refinement as P11 (tier-0 criterion).
Zero-mean-acceleration option ON (`set_zero_mean_accel!`): DECLARED a post-hoc frame fix (P11), acceptable for a pilot; the S1-type identity <g'>/|g_f| is REPORTED, not gated.
Outputs z = 100, 60, 45, 40, 35, 30, 28 with particle IDs (full snapshots) plus checkpoints; the P11 snapshot-tolerance bug (a_end slightly below the last output's a, so the last output was skipped) is fixed by a_end = max(table-valid a_end, a(z=28)) comparisons with relative tolerance 1e-6.
Budget: total particles <~ 3-4e7, GPU memory <= 44 GiB (JULIA_CUDA_HARD_MEMORY_LIMIT), one GPU job at a time.

## Cost gate
Run <= 50 steps; projected total (prep + run) must be <= 1.5 GPU-h (prep wall counted as is, run from the measured s/step and the step count to z_end by the adaptive step rule). Otherwise STOP and report.

## Pilot criteria (pass/fail reported plainly, no relaxation after the fact)
* P1 mass conservation: (a) the particle set tiles {cells with centre distance s < R_T} of the hierarchy exactly: |sum V_particles / sum V_{s<R_T} - 1| <= 1e-12 and equal to the table's zone-N element set (identical count);
  (b) BlockAMR grid mass drift max |M/M0 - 1| <= 1e-4 over the run.
* P2 domain containment: no particle leaves the isolated domain (u in (0,1) at every output and at the end), the refined union stays inside the Phi_ext validity sphere (`ext_footprint_check`, ratio < 1).
* P3 hard layout rules (library errors, no override): tier_shell_check, coarse_tile_check, Phi_ext validity, MUSIC patch used/inscribed <= 0.7 (0.76 reported as warning), table D_max >= D(z_end), root >= 128^3.
* P4 frame consistency with the declared option: |CoM_V(all particles) - x_c(a)| <= 0.02 R_T at every output; |x_c(hz) - table frame| <= 1e-6 R_T at the end.
* P5 no NaN/Inf in particle positions or momenta at any output or at the end of the run.
* P6 outputs: all seven output redshifts written (with particle IDs = IC order index, qrel, tier, V).

## Reported, not gated (this is what the pilot measures)
* Contamination of the traced region by coarse tiers (tier fraction of particles/mass within r = 1, 3, 10 x R_L of the main object at z = 28, 30, 35).
* Identity <g'>/|g_f| and <p'>/|p_f| at a_start; tier-in-too-fine-tile fraction at a_start (P11 S6); CoM drift.
* Everything in the analysis list (objects, Lagrangian |q| percentiles, convex hull and bounding ellipsoid, proposed production fine region and particle counts, collapse redshift, sheet orientation relative to the linear tide at q_c).
* Not validated (must be stated in the report): no second resolution, collapse of a sheet at one particle per R_L is below the resolution of the cut-off structure; point-particle fragmentation of sheets; the unreliable table law (rank-2 ODE for inside and outside).
