# P11 criteria, FROZEN 2026-11-12 before any P11 run (the first production microhalo zoom: P8 target, 13 tiers, BlockAMR, z = 1000 -> 30)

Target: P8 target (`deepzoom/p8/target/target.h5`), centre (509.4844044, 511.1737722, 513.7102154) h^-1Mpc, nu(R_L) = 3.25 sigma, env -0.10 sigma, R_L = 1.2e-6 h^-1Mpc, universe `[Panph1,L2,(1,2,1),S1,CH-999,VESPA_MICROHALO_1]` (1024 h^-1Mpc).
Setup: z_start = 1000, CLASS z=1000 CDM x WIMP cutoff (100 GeV, T_kd = 30 MeV), A_s normalisation, MUSIC2-deep (dc_fix, levelmin 8), GPU DeepDisp (all levels > 20), theta-based velocities,
smooth-baryon mode (Omega_c source, radiation-aware E(a)), R_f ~ 3 R_L, R_T = r_tau(0.4, z_end = 30), ~20 cells per R_L at the fine tier, tier-following static AMR (marg_fac = 3), lattice hole,
`gradient = :fd4amr`, dynamic refinement on tier-0 particles, periodic-dipole term OFF. Outputs z = 100, 60, 45, 40, 35, 30.

## Cost gate (before the full run)
* Short run <= 50 steps: s/step, memory, steps needed to z = 30 (from the step list, extrapolated with the measured per-step cost incl. dynamic levels).
* Proceed only if projected (prep + run) GPU+CPU wall <= 3 h. Otherwise STOP and report the plan.

## Sanity criteria (all frozen; pass/fail is reported plainly, no relaxation after the fact)
* S1 identities at a_start (P6c): <p'>/|p_f| <= 4e-3 and <g'>/|g_f| <= 4e-3 (V-weighted means over all particles, frame force included).
* S2 mass conservation: (a) the particle set tiles {cells with centre distance s < R_T} of the hierarchy exactly: |sum V_particles / sum V_{s<R_T} - 1| <= 1e-12 and the table's zone-N element set is the same set (identical element count);
  (b) BlockAMR grid mass drift |M(end)/M(start) - 1| <= 1e-4; (c) particle momentum/volume bookkeeping unchanged (volumes constant by construction).
* S3 domain containment: no particle leaves the isolated domain and no NaN/Inf at any step (the driver aborts otherwise); the refined union stays inside the Phi_ext validity sphere (hard error in the code, `ext_footprint_check`).
* S4 coarse-tier contamination: the halo = the most massive FoF group (b = 0.2 of the tier-0 mean spacing, tier-0 particles); R_200 = radius of the sphere (about the density peak / FoF centre of mass) with mean DM density 200 x rho_m(z).
  GATE: zero tier>=1 (coarser) particles within R_200 at every output at which the halo has >= 32 tier-0 particles. Also reported (not gated): the coarse-tier mass fraction within 2 R_200 and the nearest coarse particle in R_200.
* S5 frame consistency (C5): |CoM_V(all particles) - x_c(a)| <= 0.02 R_T at every output (x_c from the table's frame); the table's R_N equals R_T.
* S6 tier-in-too-fine-tile fraction at a_start <= 2 % of every tier (tier-following refinement restriction, `tier_refine_violations`); infall into finer tiles later is REPORTED, not gated.
* S7 layout hard rules (library errors, no override): tier-shell width >= (2B+1) finest cells, coarse-tile rule, Phi_ext validity of the refined union, table validity D_max >= D(z_end) (else the run is stopped at the last valid D and reported).

## Science outputs (reported, not gated)
* Collapse redshift: first output/snapshot (finer cadence if cheap) with a FoF group of >= 32 tier-0 particles. Halo mass (FoF, M_200) at each output.
* Spherically averaged density profile of tier-0 particles about the density maximum; inner log slope gamma(r) = -dlnrho/dlnr; comparison to the published first-microhalo rho ~ r^-1.5.
* Convergence radius r_conv: Power et al. (2003): the radius where the mean enclosed density is within 10 % of converged; with no resolution series available, the standard N(<r)-based estimate t_relax(r) = 0.6 sqrt(200/Delta(r)) (sqrt(N)/ln N) t_circ >= t_H(z)... evaluated with the tier-0 mass and the force resolution. Slopes are quoted ONLY at r > r_conv.
* Environment at z = 30: mass in the tier shells around the halo (FoF/over-density of the coarse tiers), tidal tensor from the table (l = 2 Phi_ext coefficients) and from the particle distribution within R_T.
* Contamination history: coarse-particle minimum distance to the halo centre and coarse mass within k R_200 versus z.
* Not converged/not validated (must be stated in the report): force-resolution/particle-number convergence (no second resolution), BlockAMR-at-13-tier depth validated only by P10 B' (5 tiers), CLASS-vs-smooth-baryon growth for k < 1e4 h/Mpc in the environment, Phi_ext large-R_T identity residual, early-formation at large R_N (P10d').
