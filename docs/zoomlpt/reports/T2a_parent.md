# ZoomLPT WP-G: T2a parent side (parent run, chaos floor, targets, online oracle data, LPT tables)

Code: `lib/ZoomLPT/scripts/t2a/` (`common.jl lib.jl music_t2a.jl parent_run.jl targets.jl fof.jl metrics.jl chaos_floor.jl oracle_run.jl tables.jl verify_oracle.jl oracle_summary.jl`).
No file of `lib/ZoomLPT/src`, `test` or any Project.toml of the package was touched. All runs used a **frozen copy of `lib/ZoomLPT`** (taken before WP-E's later edits; the PM,
generator and `far_field_core` are the versions of the working tree at 2026-11-10 12:15) at `/zpool/nvme/data/tabel_scratch/zoomlpt/wpG/ZoomLPT_snap`, env `/zpool/nvme/data/tabel_scratch/zoomlpt/wpG/env`. WP-E's later changes to `pm_sim.jl`/`pm_mesh.jl`
(`post!` hook, matched-kernel deconvolution switch) are off by default and do not change the parent numerics.
All data: `/zpool/nvme/data/tabel_scratch/zoomlpt/wpG/` (`WG` below). No zoom was run.

## 1. Initial field
- MUSIC2 (`format=generic`, 1LPT, unigrid level 8 = 256^3, L = 500 h^-1 Mpc, z_start = 49), `music_cosmology("Planck2018EE+BAO+SN"; normalization = 0.8102)`
  = Omega_m 0.3099, Omega_b 0.048891, h 0.67742, n_s 0.96822, **sigma_8 = 0.8102 normalisation with transfer = CLASS (CLASS ran; 10.7 s)**.
- PANPHASIA descriptor (fresh): `[Panph1,L8,(101,177,43),S1,CH-999,VESPA_T2A_L500]`.
- delta(D=1) = rho_MUSIC / D+_MUSIC(z=49), D+_MUSIC = 0.0256903 (read from the MUSIC log, radiation-aware; WP-C convention). The parent ICs use the matter+Lambda
  `growth_D(0.02) = 0.025482` (0.8 % lower), exactly as in the WP-C/WP-D convention, so the amplitude of the ICs is that of delta(D=1).
  The realisation has sigma_8(8 h^-1 Mpc tophat, k <= grid Nyquist) = 0.80998 (target 0.8102).
- `WG/delta_L500_N256.h5` (dataset `delta`, 256^3 Float64, cell-centred lattice (i-1+1/2)h) with attrs: descriptor, full `music.conf` text, MUSIC log, `MusicLib.build_info()`
  (source commit 4ee8666, PANPHASIA ON, CLASS ON), D+_start, sigma_8, transfer. MUSIC run in a fresh process with watchdog (27 s).

## 2. Parent run (reference PM)
- `PMSim(:periodic, N=256, h=500/256=1.953125, Omega_m=0.3099)`, ICs `parent_ics(field; a_start=1/50, Omega_m, order=2)` (2LPT, unfiltered, 26 s incl. the nLPT shapes).
- **Step list**: 200 steps from a = 0.02 (z = 49) to a = 1, *uniform in ln a within each of the three segments* z 49->1 (164 steps), 1->0.5 (15), 0.5->0 (21), so that the three
  output epochs are exact nodes (a plain uniform grid in ln a does not hit z = 1, 0.5; d ln a = 0.01918-0.01963). Saved: `WG/parent/steps.h5` (`a`, `z`, `step_seconds`).
- **`fft_flags = FFTW.ESTIMATE`** (not the PMSim default MEASURE): MEASURE chooses plans by wall-clock timing and made two identical runs differ at round-off level
  (SHA of the final positions differed under load). With ESTIMATE, two simultaneous runs and the later oracle rerun (different load) give **bit-identical** final Float64 positions (SHA-256 `cd8ebccc...47d`).
  Everything below (parent, chaos, oracle rerun) uses ESTIMATE. **The zoom runs must also use ESTIMATE for the "same solver" comparison to be meaningful at round-off level (not important at 1e-4).**
- Julia `-t 32`, FFTW serial, CPU. **Runtime: 175.4 s wall total (mean 0.865 s/step, median 0.83 s, max 4.5 s [first steps / I/O]); first force 2.9 s; snapshot I/O 2.1 s.** (machine shared with other jobs.)
- Snapshots at z = 1, 0.5, 0 (steps 165, 180, 201 of the 201 states): `WG/parent/snap_z{1.0,0.5,0.0}.h5`, `pos` (3 x 256^3 Float32, wrapped to [0,L)) and `mom` (Float32, a^2 dx/dt, H0 = 1, pm.jl convention),
  particle index e = i + 256(j-1) + 256^2(k-1) = lattice order, 403 MB each. `WG/parent/final_x64.h5`: final Float64 positions.

## 3. Chaos floor run
Same, with the ICs perturbed by x += U(-1,1) * 1e-6 h_mesh per coordinate (`MersenneTwister(20261110)`): `WG/chaos/` (wall 192 s, 0.95 s/step). Amplification is small:
Float64 z = 0 positions, chaos vs parent: **median |dx| = 1.07e-6 h_mesh (= the injected size), rms 1.7e-6, max 2.7e-5 h_mesh** over all 16.8 M particles (`final_x64.h5`).
The Float32 snapshots quantise positions at ~8e-6 h_mesh, so C1-C5 below are measured at the Float32 floor *and* from Float64 positions at z = 0.

## 4. Targets (`WG/targets.h5`, `WG/targets.md`)
FoF b = 0.2 (linking length 0.39 h^-1 Mpc, `scripts/t2a/fof.jl` = t4scout's grid-linked FoF adapted to take positions) on the z = 0 snapshot: 11 518 groups with >= 32 particles,
largest 4430 (2.8e15 h^-1 Msun; particle mass 6.41e11). The 10 most massive are all > 30 h^-1 Mpc apart (ranks 1-10, no skips). Random points: `MersenneTwister(20261117)`, R_L = 4 (32-38 particles).
Per target the HDF5 has: particle IDs (lattice index), q_c (min-image periodic mean of the members' lattice positions), R_L (90th percentile of |q - q_c|), mass, shrinking-sphere centres of the members
at z = 1, 0.5, 0 (shrink 0.95, stop at max(10, 10 %) particles), R_200c / R_200m at z = 0 (spherical overdensity about the z = 0 centre, all particles), and per B the zone numbers and `ids_in_N`.

| target | N_FoF | M [1e14 Msun/h] | R_L | R_200c | R_200m | q_c (x,y,z) | centre z=0 (x,y,z) | s.t. N_m(N) B=5/10/15 | R_N (B=5,10,15) | R_S (B=5,10,15) | R_S+t/2 max | < 0.4L ? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| halo01 | 4430 | 28.39 | 20.22 | 1.54 | 3.18 | (488.6, 231.9, 265.6) | (486.1, 238.5, 260.8) | 4430/4430/4430 (of 4430) | 25.2, 30.2, 35.2 | 41.4, 49.6, 57.8 | 61.7 | yes |
| halo02 | 3191 | 20.45 | 19.94 | 1.17 | 2.25 | (69.2, 215.6, 155.9) | (74.0, 219.1, 155.9) | 3182/3191/3191 (of 3191) | 24.9, 29.9, 34.9 | 40.9, 49.1, 57.3 | 61.2 | yes |
| halo03 | 2916 | 18.69 | 18.56 | 1.25 | 2.59 | (327.6, 329.1, 152.2) | (324.2, 323.9, 158.4) | 2916/2916/2916 (of 2916) | 23.6, 28.6, 33.6 | 38.6, 46.8, 55.0 | 58.9 | yes |
| halo04 | 2795 | 17.91 | 18.07 | 1.54 | 2.93 | (138.0, 213.8, 276.7) | (135.5, 214.7, 272.7) | 2795/2795/2795 (of 2795) | 23.1, 28.1, 33.1 | 37.8, 46.0, 54.2 | 58.1 | yes |
| halo05 | 2755 | 17.65 | 18.76 | 1.25 | 2.45 | (84.7, 32.6, 364.4) | (84.8, 30.6, 365.5) | 2755/2755/2755 (of 2755) | 23.8, 28.8, 33.8 | 39.0, 47.2, 55.4 | 59.3 | yes |
| halo06 | 2300 | 14.74 | 18.69 | 1.17 | 2.42 | (301.9, 181.9, 207.8) | (298.7, 186.4, 208.8) | 2300/2300/2300 (of 2300) | 23.7, 28.7, 33.7 | 38.9, 47.1, 55.3 | 59.2 | yes |
| halo07 | 2228 | 14.28 | 17.46 | 0.83 | 2.03 | (238.2, 140.3, 407.0) | (234.0, 144.6, 407.9) | 2228/2228/2228 (of 2228) | 22.5, 27.5, 32.5 | 36.8, 45.0, 53.2 | 57.1 | yes |
| halo08 | 2143 | 13.73 | 17.36 | 1.22 | 2.64 | (301.4, 300.2, 186.8) | (297.6, 303.9, 186.0) | 2139/2143/2143 (of 2143) | 22.4, 27.4, 32.4 | 36.7, 44.9, 53.1 | 57.0 | yes |
| halo09 | 2027 | 12.99 | 18.05 | 0.99 | 2.50 | (370.2, 60.4, 447.3) | (373.2, 62.2, 444.1) | 1998/2027/2027 (of 2027) | 23.1, 28.1, 33.1 | 37.8, 46.0, 54.2 | 58.1 | yes |
| halo10 | 2018 | 12.93 | 16.77 | 1.12 | 2.48 | (107.6, 150.5, 479.4) | (109.1, 152.8, 473.4) | 2018/2018/2018 (of 2018) | 21.8, 26.8, 31.8 | 35.7, 43.9, 52.1 | 56.0 | yes |
| rand01 | 34 | 0.22 | 4.00 | NaN | NaN | (6.7, 102.1, 273.8) | (11.8, 103.6, 274.5) | 34/34/34 (of 34) | 9.0, 14.0, 19.0 | 14.8, 23.0, 31.2 | 35.1 | yes |
| rand02 | 36 | 0.23 | 4.00 | NaN | NaN | (110.1, 245.7, 499.7) | (117.4, 249.1, 13.2) | 36/36/36 (of 36) | 9.0, 14.0, 19.0 | 14.8, 23.0, 31.2 | 35.1 | yes |
| rand03 | 32 | 0.21 | 4.00 | NaN | NaN | (57.9, 368.3, 35.8) | (59.0, 360.3, 37.1) | 32/32/32 (of 32) | 9.0, 14.0, 19.0 | 14.8, 23.0, 31.2 | 35.1 | yes |
| rand04 | 38 | 0.24 | 4.00 | NaN | NaN | (421.2, 197.0, 360.0) | (429.7, 194.0, 366.8) | 38/38/38 (of 38) | 9.0, 14.0, 19.0 | 14.8, 23.0, 31.2 | 35.1 | yes |
| rand05 | 32 | 0.21 | 4.00 | NaN | NaN | (34.3, 307.2, 315.3) | (42.2, 310.7, 311.8) | 32/32/32 (of 32) | 9.0, 14.0, 19.0 | 14.8, 23.0, 31.2 | 35.1 | yes |

(N_m(N) = FoF members with Lagrangian s < R_N; w = 0.64 R_N, t = 4 h_mesh = 7.8; R_S+t/2 is the outer edge of zone S.)

- **R_S + t/2 < 0.4 L = 200 for every target and B** (max 61.7); 2(R_S + t/2) < L, so no zone overlaps its periodic image; zone S lies well inside R_out = 0.4 L (taper to 0.45 L), so the far-field inner/remainder split is clean.
- **R_200 finding (matters for C3)**: with h_mesh = 1.95 h^-1 Mpc the clusters are essentially unresolved: R_200c = 0.8-1.5, R_200m = 2.0-3.2 h^-1 Mpc, i.e. ~ 1-1.6 cells. See C3 below.
- Random points: no FoF halo; their "mass" is just the lattice-site count in the R_L = 4 sphere; centre = shrinking sphere of those sites; R_200 undefined (NaN).

## 5. Oracle data (online, deterministic rerun) — `WG/oracle/<target>_B<BB>.h5` (45 files, 10.0 GB)
Rerun of the parent in 5 processes (-t 32 each; each runs the same deterministic PM and a 9-job share of the 45 (target, B) jobs; 3 jobs in flight per process). **Final Float64 positions of all 5 reruns are bit-identical
to run 2 (SHA-256 match logged by every rank)**, so the stored oracle data are exactly those of the parent whose snapshots/targets are on disk. Wall 4.5 h (16 000-16 500 s/process; PM 0.9 s/step; oracle ~80 s/step/process on the shared machine).
Per file (201 states = initial state + 200 steps, list `a`, `z`, `D` = `growth_D(a)`): `S_idx`, `S_w` (taper weights), `S_pos[3,nS,201]` Float64 parent positions of zone S (wrapped [0,L), as in the PM; Lagrangian R_N <= s < R_S + t/2),
`alm[625,201]` (l_max = 24; real Racah, index l^2+l+m+1) about `xc[3,201]` = `frame_center(ZoomSetup order 3, k_c = 0.245, n = 6)` at D(a), `N_com[3,201]` (zone-N parent COM, unwrapped about x_c), `N_idx`, `N_pos_out`/`N_mom_out` (zone-N parent positions
(unwrapped about x_c(D)) and momenta at z = 1, 0.5, 0), `R_valid`, `R_proj`, `R_zero`, per-step PM and oracle seconds, provenance attrs.
- **Entry point used**: `ZoomLPT.far_field_core(S, Xrel, xc)` (generator.jl) with `Xrel` = minimum-image(parent position - x_c) of the zone-F elements and the **same dynamic R_proj rule as `zoom.jl::_oracle_far_generator`**
  (R_zero from the actual parent positions, R_proj = min(0.5(R_S+R_zero), R_zero - 0.25(R_zero - R_N)); stored per step, 83-121 h^-1 Mpc). The wrapper is `oracle_eval` in `oracle_run.jl`; ZoomSetups are the production ones (`ZoomSetup(f; q_c, R_N, w = 0.64 R_N, t = 4h, order = 3, k_c = 0.245, n = 6, l_max = 24)`,
  defaults R_out = 0.4 L, t_out = 0.05 L, mesh_factor 2, PCS, image correction on), the heavy per-element lattice arrays being dropped from the in-memory setup copies (memory only).
- Checks (`verify_oracle.jl`, halo01 B=10): stored S/N positions and momenta equal the independent Float32 snapshots to the Float32 quantisation (7.8e-6 h_mesh; momenta 3e-8 rel.); a_lm **recomputed from the Float32 snapshot** equals the stored one to |dl=1| 2.5e-8 (of 5.13), 7e-10 (of 2.5e-2) for l = 2, ... (Float32 rounding).
  **x_c(D) (filtered 3LPT) vs the parent zone-N COM, max over steps: halos 0.19 (B = 5), 0.11 (B = 10), 0.07 (B = 15) h_mesh; random points up to 0.56 h_mesh (B = 5)** (`WG/oracle_summary.md`) — the LPT frame is a good proxy for C5 (<= 0.1 h) only for halos at B >= 15 (B = 10 marginal).
  LPT-table a_lm(D=1) vs oracle a_lm (halo01, B=10): |da_l|/|a_l| = 0.5 % (l=1), 3.3 % (l=2), 11 % (l=3), 36 % (l=6) — this is what the LPT zoom has to live with.
- **Region-of-validity flag**: R_valid (nearest F element with weight > 1e-3 to x_c) falls below the Eulerian maximum radius of zone N in 105 of 135 (file, z) pairs at z <= 1; at z = 0, B = 10, halos: R_valid / max|x_N - x_c| = 0.61-0.96 (median 0.76), random points down to 0.29; at B = 15, halos 0.63-0.94.
  These are single nearest elements / single outermost particles (infall brings F matter inside the original R_N), so the interior-series convergence assumed by D-lmax is *not* guaranteed at z = 0 — the oracle has the exact same data, so it measures this, but it is the first suspect for large errors of zooms with B = 5 or random points.

## 6. LPT tables (`WG/tables/`, 90 files, 387 MB, mean 141 s each, all `write_table` -> `read_table` checksum-verified, round trip equal)
`<target>_B{05,10,15}.h5` (order 3, k_c = 0.245, n = 6, N_t = 16, D in [D(a=0.02), 1] = [0.02548, 1], l_max = 24, defaults as above); B = 10 only: `_o2` (order 2), `_o7` (order 7), `_unf` (k_c = Inf, order 3; the same filter parameters otherwise).
Order 2 tables store a zero psi_3 (see problems). Sizes 4.6 MB (halo01 B5) - 14 MB (order 7).

## 7. Metrics module and the chaos floor (`scripts/t2a/metrics.jl`, `chaos_floor.jl`)
C1-C6 as frozen; choices left open by the frozen text (listed at the top of `metrics.jl`): target particles = z = 0 FoF members inside zone N; centre = shrinking sphere; C2 = FoF (b=0.2) on the run's zone-N particles, target group = the one holding most of the target IDs;
C3 = rms over 12 log bins in [h, R_200 - 2h] of ln(rho_run/rho_ref) (shell counts of zone-N particles about the reference centre); C4 = median |x_run - x_ref| of the target IDs; C5 = |COM_N(run) - COM_N(ref)|; C6 = KS distance of the CIC node densities (cell h) inside the Eulerian sphere R_N/2 about the reference centre.
Medians over the 10 halos (B = 10 is the primary, others for reference), parent vs perturbed parent, Float32 snapshots, in h_mesh / fractions:

| z | B | C1 [h] | C2 | C3 (frozen) | C3 diag [h,8h] | C4 [h] | C5 [h] | C6 (zone-N particles) | C6 (all particles) |
|---|---|---|---|---|---|---|---|---|---|
| halo z=0.0 | 5 | 7.21e-07 | 0.00e+00 | NaN | 0.00e+00 | 0.00e+00 | 2.44e-07 | 1.16e-03 | 1.26e-03 |
| halo z=0.5 | 5 | 6.58e-07 | 0.00e+00 | NaN | 0.00e+00 | 0.00e+00 | 1.42e-07 | 1.16e-03 | 1.22e-03 |
| halo z=1.0 | 5 | 8.39e-07 | 0.00e+00 | NaN | 0.00e+00 | 0.00e+00 | 1.03e-07 | 1.17e-03 | 1.17e-03 |
| halo z=0.0 | 10 | 7.21e-07 | 0.00e+00 | NaN | 0.00e+00 | 0.00e+00 | 1.73e-07 | 1.24e-03 | 1.24e-03 |
| halo z=0.5 | 10 | 6.47e-07 | 0.00e+00 | NaN | 0.00e+00 | 0.00e+00 | 1.17e-07 | 1.22e-03 | 1.25e-03 |
| halo z=1.0 | 10 | 8.39e-07 | 0.00e+00 | NaN | 0.00e+00 | 0.00e+00 | 8.96e-08 | 1.20e-03 | 1.20e-03 |
| halo z=0.0 | 15 | 7.21e-07 | 0.00e+00 | NaN | 0.00e+00 | 0.00e+00 | 1.28e-07 | 7.70e-04 | 7.70e-04 |
| halo z=0.5 | 15 | 6.47e-07 | 0.00e+00 | NaN | 0.00e+00 | 0.00e+00 | 8.70e-08 | 7.67e-04 | 7.67e-04 |
| halo z=1.0 | 15 | 8.39e-07 | 0.00e+00 | NaN | 0.00e+00 | 0.00e+00 | 7.60e-08 | 7.85e-04 | 7.85e-04 |
| random z=0.0 | 5 | 1.31e-06 | 0.00e+00 | NaN | 0.00e+00 | 1.95e-06 | 6.04e-07 | 1.92e-02 | 1.92e-02 |
| random z=0.5 | 5 | 7.55e-07 | 0.00e+00 | NaN | 0.00e+00 | 1.95e-06 | 2.89e-07 | 1.92e-02 | 1.92e-02 |
| random z=1.0 | 5 | 1.56e-06 | 0.00e+00 | NaN | 0.00e+00 | 1.34e-06 | 2.98e-07 | 1.89e-02 | 1.89e-02 |
| random z=0.0 | 10 | 1.31e-06 | 0.00e+00 | NaN | 0.00e+00 | 1.95e-06 | 3.13e-07 | 5.10e-03 | 5.10e-03 |
| random z=0.5 | 10 | 7.55e-07 | 0.00e+00 | NaN | 0.00e+00 | 1.95e-06 | 2.74e-07 | 5.13e-03 | 5.13e-03 |
| random z=1.0 | 10 | 1.56e-06 | 0.00e+00 | NaN | 0.00e+00 | 1.34e-06 | 2.08e-07 | 5.38e-03 | 5.38e-03 |
| random z=0.0 | 15 | 1.31e-06 | 0.00e+00 | NaN | 0.00e+00 | 1.95e-06 | 1.68e-07 | 2.09e-03 | 2.09e-03 |
| random z=0.5 | 15 | 7.55e-07 | 0.00e+00 | NaN | 0.00e+00 | 1.95e-06 | 1.40e-07 | 2.08e-03 | 2.08e-03 |
| random z=1.0 | 15 | 1.56e-06 | 0.00e+00 | NaN | 0.00e+00 | 1.34e-06 | 1.52e-07 | 2.08e-03 | 2.08e-03 |


Float64 positions, z = 0 only (`chaos64_*`):

| z | B | C1 [h] | C2 | C3 (frozen) | C3 diag [h,8h] | C4 [h] | C5 [h] | C6 (zone-N particles) | C6 (all particles) |
|---|---|---|---|---|---|---|---|---|---|
| halo z=0.0 | 5 | 6.04e-07 | 0.00e+00 | NaN | 0.00e+00 | 1.64e-06 | 1.96e-07 | 1.32e-03 | 1.32e-03 |
| halo z=0.0 | 10 | 6.01e-07 | 0.00e+00 | NaN | 0.00e+00 | 1.64e-06 | 1.54e-07 | 1.21e-03 | 1.21e-03 |
| halo z=0.0 | 15 | 6.01e-07 | 0.00e+00 | NaN | 0.00e+00 | 1.64e-06 | 1.14e-07 | 7.70e-04 | 7.70e-04 |
| random z=0.0 | 5 | 1.87e-06 | 0.00e+00 | NaN | 0.00e+00 | 2.36e-06 | 4.03e-07 | 1.92e-02 | 1.92e-02 |
| random z=0.0 | 10 | 1.87e-06 | 0.00e+00 | NaN | 0.00e+00 | 2.36e-06 | 2.82e-07 | 5.10e-03 | 5.10e-03 |
| random z=0.0 | 15 | 1.87e-06 | 0.00e+00 | NaN | 0.00e+00 | 2.36e-06 | 1.44e-07 | 2.08e-03 | 2.08e-03 |


**Reading**: against the frozen thresholds (C1 <= 0.1/0.25 h, C2 <= 1/3 %, C3 <= 0.02/0.05, C4 <= 0.1/0.5 h, C5 <= 0.1 h, C6 <= 0.02) the chaos floor is **~1e-6 h_mesh for C1, C4, C5 (Float32-quantisation limited, <= 2e-5), C2 = 0, C6 = 8e-4-1.3e-3 (halos)** i.e. four orders of magnitude below the thresholds; the PM is not chaotic at this resolution.
C6's floor is KS-discreteness (1/N_nodes ~ 5e-4 for the R_N/2 sphere at B = 10); for the random points at B = 5 (sphere R = 4.5 h^-1 Mpc, ~50 nodes) it is 1.9e-2, i.e. **at the C6 threshold already** (a 1-node difference), so C6 cannot discriminate there.
**C3 is empty as frozen**: R_200m - 2 h_mesh < h_mesh for all halos (R_200m <= 3.2 h^-1 Mpc, 2 h = 3.9), so no radial bin "at least 2 cells inside R_200" exists (NaN). The diagnostic `C3diag` (bins in [h, 8h]) has floor 0. The frozen C3 therefore cannot be evaluated at 256^3 in 500 h^-1 Mpc; whoever reads the zoom results should either keep it as "n/a" or amend the criterion openly (not done here).

## 8. Problems / deviations (honest list)
1. Output epochs z = 1, 0.5 are not on a single uniform-ln-a grid; used three uniform segments (200 steps total). The zoom must use `step_list()` (in `common.jl`; also `WG/parent/steps.h5`).
2. PMSim default `FFTW.MEASURE` is non-reproducible at round-off level; ESTIMATE used (see 2). Not a src edit.
3. `ZoomTable` `_validate` (src/schema.jl:102) throws for an empty `psi_higher` (order-2 table via `generate_table`): `("psi_higher", s.psi_higher...)` is a 1-tuple. Worked around in the script by storing a zero psi_3 (provenance note); to be fixed by WP-A.
4. C3 empty (above); C6 floor/threshold issue for tiny regions.
5. Random-point "FoF mass" for C2 is meaningless (no halo); reported but not interpretable.
6. R_200 = R_200m (first-reading convenience) — R_200c also stored; both < 2 cells + something.
7. Far-field oracle runs at 80 s/step/process on this machine because the box is shared and the FFT part (3 x 512^3 serial FFTs per job) scales poorly across threads in one process; this is why 5 processes were used.
8. The ICs use the matter+Lambda D(a_start) while delta comes from MUSIC's radiation-aware D+: 0.8 % in the ICs' amplitude at z = 49 (WP-C convention, identical for parent and zoom).

## 9. Reproduce
`julia -t 32 --project=$WG/env`: `music_t2a.jl CLASS`; `parent_run.jl parent|chaos` (`T2A_F64FINAL=1` for final Float64 positions); `targets.jl`; `chaos_floor.jl` (and with `T2A_F64=1 ... parent chaos chaos64`);
`T2A_RANK=r T2A_NPROC=5 T2A_NW=3 oracle_run.jl` (r = 0..4); `T2A_RANK=r T2A_NPROC=2 T2A_NW=1 tables.jl`; `verify_oracle.jl halo01 10`; `oracle_summary.jl`.
