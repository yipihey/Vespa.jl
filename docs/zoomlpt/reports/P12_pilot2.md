# P12 (pilot 2): Lagrangian region of the structure that collapses around the P8 microhalo target, at ONE particle per R_L

Criteria frozen before any run: `P12_pilot2_criteria_frozen.md` (commit cae358b8). Scripts: `lib/ZoomLPT/scripts/p12/{prepare_p12.jl,run_p12.jl,analyze_p12.py,post_p12.py,plot_p12.py,dgrowth.jl,production_layouts.jl,tiered.jl}`. Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p12/run1/` (snapshots `prim/snap_z*.h5` with IDs, qrel, tier, V; `prim/fine_z*.h5`; `analysis/`); logs and JSON in `P12_data/`.

## Headline
The pilot ran cleanly (all six frozen criteria pass). **The structure that collapses at the target is not an R_L-scale object.** The whole fine sphere (R_f = 115 R_L) falls into a clump of radius ~10–30 R_L by z = 28, and the material ending within 1 R_L of the density peak is drawn from a Lagrangian region of radius **~150 R_L (99 % of particles), ~460 R_L (99 % of the mass)**, extending to 514 R_L; the 99 %-mass ellipsoid is 517 x 387 x 322 R_L. The coarse tiers carry 29 % of the mass at 1 R_L and 72 % at 10 R_L. No uniform fine region that covers this Lagrangian region fits on the GPU at >= 2 particles per R_L (section 3). At this resolution the object is a ~30:23:19 R_L blob (rho > 100) whose short axis lies along the linear-tide eigenvector of strongest collapse (|cos| = 0.98-0.99). Nothing about the inner structure of a microhalo is claimed.

## 1. Setup as run
* Same universe and target as P11 (`[Panph1,L2,(1,2,1),S1,CH-999,VESPA_MICROHALO_1]`, 1024 h^-1Mpc, R_L = 1.2e-6); z_start = 1000, CLASS x WIMP (100 GeV, 30 MeV), A_s normalisation, smooth-baryon mode with radiation-aware E(a), rank-2 ODE law (as P11), GPU DeepDisp via StreamFFT, Float32.
* **Resolution:** MUSIC2-deep **levelmax 30** (P11: 34; four levels fewer): fine spacing d_0 = 0.795 R_L = 1.26 particles per R_L (the power-of-two lattice closest to, and not coarser than, R_L; 29 would give 1.6 R_L, below the cutoff Nyquist). k_Nyq = pi/d_0 = 3.3e6 h/Mpc against k_fs = 2.5e6: the cutoff is just resolved.
* **levelmin 9** (P11: 8). MUSIC's half-box rule limits the padding to 2^levelmin/4 cells (63 at levelmin 8) and the outer tiers need ~84 cells at this resolution.
* **Tiers:** R_f = 115 R_L (P11 data: of the particles within 1, 3, 10 R_L of the object at z = 28, 99 % have |q| <= 21, 41, 86 R_L (single outliers to 380 R_L); mass-weighted this was too small, see below). **9 tiers**, spacing doubling per tier, radii growing x1.77 per tier (exactly doubling radii would need 8 tiers and 5.7e7 particles at R_f = 115, beyond the budget), boundaries 115, 202, 354, 620, 1087, 1906, 3341, 5859, **R_T = 10272 R_L** (= r_tau(0.4, z = 28) measured on the embedded field; 9720 R_L at z = 30).
* **Particles: 34 463 974** (tier 0 13.09M, then 7.22M, 4.89M, 3.31M, 2.25M, 1.53M, 1.04M, 0.70M, 0.43M); partition equals the table's zone-N set exactly. Zone S 2.0M elements, table 238M-element hierarchy, valid to D_max = 0.02761 (z = 27.6) >= D(z = 28) = 0.02624.
* BlockAMR: NB = 224, h_top = 203.5 R_L, 8 static tier-following levels (finest cell = d_0, so no dynamic level: NDYN = 0), marg_fac 3, B = 8, lattice hole, fd4amr, compensated drift, dipole term OFF. **Zero-mean-acceleration ON** (declared post-hoc frame fix).
* Fixed P11's snapshot-tolerance bug: outputs matched with a relative tolerance 1e-6 and a_end snapped to the last output; all seven outputs written, with IDs (index order of the ICs, `ids` dataset), qrel, tier, V, plus `ckpt_latest.h5` and 24 tier-0 `fine_z*.h5` snapshots.
* The step rule of P11 (core rho10) was kept with the core redefined as tier-0 particles within 4 R_L of q_c (552 particles; the R_L core has ~8). Its noise cut dlna to ~1e-3 near the collapse: **574 steps** (P11: 230).

## 2. Cost and timing
| stage | wall |
|---|---|
| MUSIC inside / outside (16 threads) | 1493 s / 1474 s (P11: ~530 s each; the box was at load 30-137 from other jobs) |
| DeepDisp GPU inside / outside | 1256 s / 1136 s (P11: 514 / 412 s, same cause) |
| table | 165 s |
| **prep total** | **4395 s = 1.22 h** |
| cost test (50 steps) | 1.93 s/step, 17.4 GiB |
| full run (574 steps) | 1334 s = 0.37 h, 2.2 s/step, **19.1 GiB** |

Cost gate: projected prep + run at the gate = 1.22 h + ~0.17 h (about 250 steps expected from P11) = 1.4 h <= 1.5: passed. Actual total 1.59 h wall (the noisy step rule needed 574 steps); GPU-only time ~1.1 h (DeepDisp 0.67 h + run 0.37 h). GPU memory vs particles (P11 8.2M: 6.96 GiB, P12 34.5M: 19.1 GiB): ~0.46 GiB per 1e6 particles + ~3.2 GiB, i.e. the 44 GiB card holds about 8.8e7 particles in this configuration (I use N_total <~ 7e7 as the practical limit below).

## 3. Frozen criteria
| | result | |
|---|---|---|
| P1 mass | partition: count equal, sum V ratio - 1 = 0.0; grid mass drift max 8.06e-6 (gate 1e-4) | pass |
| P2 containment | u in [0.2874, 0.7125]; Phi_ext footprint ratio 0.350 | pass |
| P3 hard layout rules | tier_shell_check, coarse_tile_check, Phi_ext validity, used/inscribed 0.699 <= 0.7, D_max >= D(28), root 512^3 | pass |
| P4 frame (declared zero-mean option) | CoM - x_c = 4.7e-5 R_T at every output (gate 0.02); frame error 1.7e-13 | pass |
| P5 NaN/Inf | none at any output or at the end | pass |
| P6 outputs | z = 100, 60, 45, 40, 35, 30, 28, with IDs | pass |

Reported, not gated: <p'>/|p_f| = 1e-15; **<g'>/|g_f| = 2.3e-2 (same ~2 % table l = 1 / frame inconsistency as P11, not fixed)**; tier-in-too-fine-tile fraction at a_start 0.3 % (tier 1; P11: 9.5 %); at the end 3 %, 30 %, 17 %, 5 %, 3 %, 4 % in tiers 3-8 (infall, reported as in P11).

## 4. Analysis
### 4.1 Objects (figures `P12_density_projection.png`, `P12_density_projection_wide.png`)
* **FoF on all tiers** (b = 0.2 of the finer spacing of each pair, 300 R_L about the core): **one group percolates**: n = 24.2M / 25.0M / 25.2M particles, mass 27 / 44 / 55 Msun/h at z = 35 / 30 / 28 (within the 300 R_L region), containing all 541 core particles; the next group has <= 2e4 particles. Its inertia axes are 81 : 28 : 11 R_L (z = 35) -> 97 : 47 : 18 R_L (z = 28): a pancake. FoF is not a useful object finder here.
* **Mass-weighted density peaks** (0.5 R_L cells, smoothed): one dominant peak, rho/rho_m = 3.4e4 (z = 35), 3.7e4 (z = 30), 1.4e4 (z = 28), at 5 R_L from the median position of the Lagrangian core (tier-0 particles within 4 R_L of q_c); secondary peaks within 10 R_L of it. Mass within 1 / 3 / 10 R_L of the peak at z = 28: 9.0e-3 / 0.17 / 2.2 Msun/h (the R_L ball at mean density is 6.2e-7).
* **Dense structure (rho > 100 in the +-60 R_L box)** inertia axes [R_L]: 27.6 : 19.3 : 13.7 (z = 35), 31.0 : 21.7 : 16.8 (z = 30), 32.7 : 22.8 : 18.6 (z = 28); mass >= 22 / 34 / 40 Msun/h (lower bound: cut at +-60 R_L). Within 3 R_L: 1.3 : 1.2 : 1.1 R_L (round, softening/sampling dominated). P11 (20 per R_L) resolved a 1.1 x 0.25 x 0.1 R_L pancake; at 1.26 per R_L the sheet thickness is below the particle spacing and only the blob is seen.
* Environment: all tier-0 particles end within 30 R_L of the peak; 63-76 % within 10 R_L.

### 4.2 Lagrangian region of the particles within r of the peak (q relative to q_c; `analysis/traced_*.npz`, `P12_qspace_z0{28,35}_r{3,10}.png`)
| z = 28 | within 1 R_L | within 3 R_L | within 10 R_L |
|---|---|---|---|
| particles | 89 510 | 1.47M | 10.04M |
| tiers 0 / 1 / 2 / 3 (mass fraction) | 0.71 / 0.17 / 0.10 / 0.02 | 0.62 / 0.26 / 0.11 / 0.01 | 0.28 / 0.44 / 0.26 / 0.02 |
| coarse (tier >= 1) mass fraction | 0.29 | 0.38 | 0.72 |
| \|q\| percentiles 50/90/99/100 (count) [R_L] | 87 / 110 / 152 / 514 | 91 / 113 / 173 / 519 | 95 / 149 / 223 / 527 |
| \|q\| percentiles (mass-weighted) | 95 / 215 / 462 / 514 | 105 / 218 / 351 / 519 | 153 / 290 / 409 / 527 |
| \|q - <q>\| 50/90/99/100 (count) | 57 / 102 / 158 / 545 | 71 / 111 / 179 / 547 | 92 / 146 / 221 / 534 |
| convex hull volume incl. cells [R_L^3] | 9.4e7 | 1.15e8 | 1.68e8 |
| bounding ellipsoid (MVEE of the hull) axes [R_L] | 510 x 388 x 305 | 507 x 388 x 317 | 517 x 387 x 322 |

z = 30 and z = 35 give the same picture (1 R_L aperture, |q| 99 %: 137 / 125 R_L count; hull 5.5e7 / 4.0e7 R_L^3). Cumulative fractions within |q| < (72, 115, 150, 200, 300, 400) R_L, 1 R_L aperture at z = 28: count (0.32, 0.95, 0.99, 1, 1, 1), mass (0.23, 0.70, 0.83, 0.88, 0.95, 0.98); 10 R_L aperture: mass (0.08, 0.27, 0.48, 0.71, 0.91, 0.99). The bounding ellipsoid's long axis is within 20-30 deg of the tide eigenvector e1 of strongest collapse (|cos| 0.85-0.90), its short axis along e3 (0.91).
The q-space maps show a folded, spiral structure: fine material from the R_f sphere in the middle, caustic arms of tiers 1-3 out to 300-500 R_L. **Contamination (reported):** the central object is 29 % coarse by mass, the clump is 72 % coarse; the pilot's tier-0 region (R_f = 115 R_L) was too small by factor ~4 in radius for the mass, ~1.3 for the particle count.

### 4.3 Proposed production fine region
Buffer = +20 % on all lengths (radius 1.2x, volume 1.73x), the fine region centred on the traced region. "Actual" particles per R_L are the power-of-two lattices that exist: 2 / 4 / 8 / 20 per R_L can only be realised as levelmax 31 / 32 / 33 / 34 = 2.52 / 5.03 / 10.07 / 20.13 per R_L.

| fine region (+20 %) | V [R_L^3] | N_fine at 1.26 (pilot) | 2.52 | 5.03 | 10.07 | 20.13 |
|---|---|---|---|---|---|---|
| sphere, 99 % particles, 1 R_L aperture (R = 152 -> 182) | 2.5e7 | 5.1e7 | 4.1e8 | 3.2e9 | 2.6e10 | 2.1e11 |
| sphere, 99 % mass (462 -> 554) | 7.1e8 | 1.4e9 | 1.1e10 | 9.1e10 | 7.3e11 | 5.8e12 |
| sphere, 100 % (514 -> 617) | 9.8e8 | 2.0e9 | 1.6e10 | 1.3e11 | 1.0e12 | 8.0e12 |
| convex hull, 1 R_L aperture | 1.6e8 | 3.3e8 | 2.6e9 | 2.1e10 | 1.7e11 | 1.3e12 |
| convex hull, 10 R_L aperture | 2.9e8 | 5.8e8 | 4.6e9 | 3.7e10 | 3.0e11 | 2.4e12 |
| bounding ellipsoid, 1 R_L aperture | 4.4e8 | 8.7e8 | 7.0e9 | 5.5e10 | 4.4e11 | 3.6e12 |

* **None fits.** The GPU holds ~7e7 particles in total; with the many-level tiers around a sphere (total = 2.75 x tier 0 at this layout) that is tier 0 <= 2.5e7, i.e. a spherical fine region with R_f x (particles per R_L) <= ~180: R_f <= 145 R_L at 1.26 per R_L, **72 at 2.5, 36 at 5, 18 at 10, 9 R_L at 20 per R_L**. Even the smallest option (the 99 %-count sphere) at the pilot's 1.26 per R_L exceeds the card (5.1e7 fine, ~1.4e8 total).
* **Many-level layout feasibility** (`many_level_layout`, MUSIC half-box rule on the padding, levelmin <= 10): the needed padding is ~0.35-0.4 R_f/d_0, limited to 2^levelmin/4; R_f/d_0 <= ~310 (levelmin 9) or ~630 (levelmin 10, a 1024^3 root). Layouts for R_f = 115 / 150 R_L exist at 2.5 per R_L (levelmin 9: 1.5e8 / 3.3e8 total) and at 5 per R_L (levelmin 10: 1.2e9 / 2.6e9), but not at 20 per R_L (padding 512 breaks the half-box rule) nor for R_f >= 270 at >= 8 per R_L. Cases with R_f 72 R_L at 2.5 per R_L fail the same rule at levelmin 9, while 60 R_L works (4.0e7 total with 9 tiers).
* Reading: the production run cannot be a uniform fine region over the traced Lagrangian region. Either (a) accept ~1.3 per R_L over R_f <~ 145 R_L and recognise that 70 % of the clump's mass then comes from coarser tiers (this pilot), (b) run at 2.5-20 per R_L only over R_f <~ 72-9 R_L, so that the high-resolution material is a small fraction (|q| < 72 R_L is 23 % of the 1 R_L aperture's mass) and the rest is coarse and contaminating, or (c) a multi-GPU/out-of-core run (1e9-1e10 particles). A two-stage procedure, in which this pilot (or a better one) provides the time-dependent boundary of the central ~10 R_L region for a second, higher resolution run, is possible but untested here. I make no recommendation between these: it is T. Abel's decision.

### 4.4 Pilot-level physics (resolution caveats below)
* **Linear tide at q_c** (displacement-gradient fit to the ICs, -d psi/d q at a_start, per-radius): eigenvalues (0.0482, 0.0351, 0.0157) for r <= 1.5-30 R_L, (0.0469, 0.0333, 0.0146) at 100 R_L, (0.0434, 0.0298, 0.0133) at 200 R_L; trace 0.099 (r <= 30). With the run's growth law (D(28)/D(z_start) = 20.6): **Zel'dovich collapse of the strongest axis at z = 27.8** (r <= 30 R_L) and 26.9 / 24.6 (100 / 200 R_L); the other two axes collapse after z = 20. Spherical collapse of the trace (delta_c = 1.686) at **z = 34.9** (r <= 10 R_L), 33.2 (100), 29.9 (200 R_L), in agreement with the P8 target (z ~ 34).
* **Collapse seen in the particles is much earlier than the smooth-tide ZA:** the tier-0 FoF group containing the core percolates over ~1e7 particles by z = 52 (a 6.9M group at z = 56, 2.0M at z = 60, 0.2M at z = 64); the 32-neighbour density of the core particles (median / max, rho_m) is 3.0/3.2 (z = 100), 22/29 (60), 696/1822 (52), 4.8e3/1.6e4 (44), 1.1e4/3.6e4 (34), 1.1e4/4.8e4 (30), 2.9e3/2.1e4 (28). The sheet therefore forms at z ~ 55 +- 5 in the particles. The ZA values above use the displacement gradient smoothed over >= 1.5 R_L (30 particles) and do not contain the cutoff-scale modes, which have larger local gradients; I did not compute the per-particle Jacobian, so the cause of the 52 vs 28 difference (cutoff-scale shell crossing, or lattice discreteness at 1.26 per R_L) is not established.
* **Orientation:** the shortest axis of the dense structure (rho > 100) lies along the linear-tide eigenvector of strongest collapse e1: |cos| = 0.99-1.00 (z = 35), 0.98-0.99 (z = 30), 0.98-0.99 (z = 28) for the tide fitted at 3, 10 and 100 R_L; e2: 0.04-0.16, e3: 0.01-0.13. The FoF pancake normal agrees to 0.90-0.98. This is the expected Zel'dovich pancake orientation.
* **Mass in the collapsed structure:** the 1 R_L aperture holds 9.0e-3 Msun/h (z = 28), the 3 R_L 0.17, the 10 R_L 2.2 Msun/h; the dense (rho > 100) structure in the +-60 R_L box 22 / 34 / 40 Msun/h at z = 35 / 30 / 28 (lower bound), the percolated FoF group 27 / 44 / 55 Msun/h. For comparison the R_L ball of the P8 target is 6.2e-7 Msun/h, the M_cut mass 1e-6.

## 5. Caveats (what this pilot cannot say)
* Single resolution (1.26 per R_L), single run; no time-step, force-resolution or particle-number convergence. P11's run-to-run scatter (core radius +-8-10 %) was not re-measured.
* The object finder (FoF at b = 0.2) percolates and the "object" is sampled by ~1e5-1e7 particles with softening 0.33 R_L; **sheet fragmentation by point particles at the cutoff is expected** and the dense clump (peak 1.4e4-3.7e4 rho_m, more concentrated than P11's 628 within 10 R_L at z = 28) may be partly a resolution effect. The phase-space-sheet method remains the candidate for the physics (T. Abel's decision from P11).
* The zero-mean-acceleration option is a post-hoc frame fix (declared). Identity <g'>/|g_f| = 2.3 % is unchanged from P11 (table l = 1 vs frame force).
* The outside table uses the inside rank-2 ODE growth law (4-47 % off CLASS for k < 1e4), as in P11.
* Mass-weighted statistics of the traced region mix cells of 0.8 to 200 R_L; cell centres are used for |q| and cell corners for the hulls. Coarse particles being "traced" means the cells whose representative particle ended near the peak.
* The tier-0 history FoF for z < 48 was skipped (percolated), `n_group_core` is meaningless there. Step count 574 comes from the noisy core-density step rule.

## 6. Suites (full runs at the end, as asked; they also cover P11's library change)
ZoomLPT `lib/ZoomLPT/test/runtests.jl`: **517 / 517 pass** (16 min). BlockAMR `lib/BlockAMR/test/runtests.jl`: **2924 / 2924 pass** (4 min 42 s, CPU and CUDA backends).
