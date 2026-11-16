# P15: a shareable zoom movie of the deep-zoom run (part 1) and a slightly larger refinement region (part 2)

Branch `zoom-lpt-outside` (worktree `~/Projects/Vespa.jl-zoomlpt`). Criteria frozen before the part-2 runs: `P15_criteria_frozen.md` (commit 8dccc814). Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p15/`. Scripts: `lib/ZoomLPT/scripts/p15/`. Small result files: `P15_data/`.

## Summary
* **Movie.** The zoom-movie machinery (e5e12591) never fired in HybridZoom (global KDK, no `advance_level_w!`); a tap at the end of `hybrid_step!` now feeds the NGP DM layers, weighted by the tier masses, to the stream writer. Full rerun z = 200 -> 12 (814 steps, **1.71 GPU-h**, taps **2.4 %** of the wall): stream 595 MiB, 1080p H.264 MP4 of 10.1 MB (815 frames, 34 s), poster, player folder. The halo agrees with P14 B1: M_200m 1.452e6 vs 1.461e6 Msun (z = 15, -0.6 %), 2.498e6 vs 2.561e6 (z = 12, -2.5 %).
* **Larger region.** R_f = 59.08 kpc/h = **4.68 R_L = 1.30 x** the P13c/P14 value (J = 5, 12.6e6 particles, R_T unchanged). With NDYN = 1 (0.244 kpc/h) the run z = 200 -> 10 costs **0.73 GPU-h** (27 GiB) plus 0.5 GPU-h of preparation. **Zero coarse particles inside R_200 at z = 10** (P14: 152 / 431) and at every output; the nearest is 1.23 R_200 (P14: 0.05). The margin is thin: the farthest R_200 member of z = 10 started at 0.936 R_f, so this region is just sufficient for z = 10 and no more.
* GPU: part 1 about 1.8 h (1.71 run + 0.08 passivity tests), part 2 about 1.4 h (prep 0.45-0.5, NDYN = 1 run 0.73, NDYN = 0 run 0.20); total about 3.2 h of the 6 h budget.

## Part 1. The movie

### Integration (what the hooks do in HybridZoom)
`stepping.jl:285,472` are inside `advance_level_w!` (the subcycling AMR driver); `hybrid_step!` (global KDK, every level on the common clock) never calls it, so no tap fired. Changes (`lib/BlockAMR`):
* `zoommovie_writer.jl`: `HybridMovieTap`, `HYBRIDMOVIE` Ref, `zoommovie_hybrid_attach!(w, a0; every, dlna)`, `zoommovie_hybrid_tap!(w, hz)`, `zoommovie_hybrid_detach!()`. `hybrid_step!` ends with one Ref test (`HYBRIDMOVIE[] === nothing || _hybrid_movie_hook!(hz)`); zero overhead when off. A tap stamps t = ln(a/a0), re-projects every level with `zoommovie_dm!` using **`hz.mass` (the per-particle tier mass V/L^3) as `mass_code`**, so coarse tiers carry their true surface density, and streams what left the error budget (5 % DM). The gas layers are skipped (the hierarchy is `gravity_only`, no `Ge`); no fake gas.
* The writer gained `axes` (stream only the listed line-of-sight axes; the run streams z only: 3x smaller) and `box_length`/`length_unit` (manifest; the player scale bar reads comoving kpc/h). `player.html`: starts on the dark-matter quantity and enables only the streamed axes for DM-only / one-axis movies.
* "Exact integer camera": the hierarchy is fixed in the box (the halo moves inside it), so the player's integer (UInt128) camera and footprint keys apply unchanged; the halo path (box fractions) is recorded in `halo_track.csv`.
* **Tests** (`test_zoommovie.jl`, last testset, CPU and CUDA, 28 checks): with three tiers of masses 1 : 8 : 64, the level-0 subtree layer S_0 of every axis equals a direct mass-weighted column projection of the particles onto the level-0 pixel grid to < 1e-4 (f32 atomic sums), the sum of S_0 over the domain equals the total mass to 1e-5 (conservation through the E/S restriction over all levels), an unweighted count would differ (S_0 spread > 5x), the stream decodes within the 5 % DM budget, the timeline is stamped t = ln(a/a0), cadence thinning (`every`) and detach work. BlockAMR suite on the CPU 823/823 pass; the zoom-movie file on CUDA all pass; full BlockAMR suite on CPU + CUDA 1547/1547 pass (P14: 1519; +28 new checks).
* **Overhead**: one readback of the footprint images per tap, gated by the writer's error budget. Measured on the real run: 149 s of 6157 s = **2.4 %** (6.4 % in the cheap NDYN = 1 run); 0.18 s per tap on average (0.15 s early); gate was 10 %.
* **Passivity** (M1): two 40-step runs with the tap on / off give positions that differ by rms 8.1e-9 h^-1Mpc (max 1.3e-6) and momenta by 1.3e-9, and two tap-off runs differ from each other by the same amount (8.3e-9, 1.8e-6; GPU atomics are not deterministic), so the tap is passive to run-to-run noise.

### Run
`runM1.sh` (P13c layout, P14 table, dynamic frame, NDYN = 2, z = 200 -> 12, a tap every step, halo tracker every 4 steps). 814 steps, 6157 s = **1.71 GPU-h** (P14 B1 to z = 12: 1.63 + taps), 24.3 GiB, mass drift 5.8e-7. Cost gate (2.5 GPU-h) passed: the full-cadence option was used. Rerunning from z = 200 with the dynamic frame differs from P14 B1 (table frame to z = 15, dynamic frame after); the halo agrees (frozen M5: M_200m within 5 % / 8 %):

| | z = 15 | z = 12 |
|---|---|---|
| M_200m movie run / P14 B1 [Msun] | 1.452e6 / 1.461e6 (-0.6 %) | 2.498e6 / 2.561e6 (-2.5 %) |
| R_200 [kpc/h] | 2.390 / 2.395 | 2.864 / 2.887 |
| coarse inside R_200 | 0 | 0 (within 3 R_200: 12; P14: 4) |
| nearest coarse [R_200] | 6.7 (P14 6.8) | 2.6 (P14 2.7) |

(M_200m of the on-the-fly tracker and of `analyze14.py` agree.) Roundoff-level agreement is not possible by design (different frame history, chaotic assembly); passivity itself is M1.

### Outputs
* **Player folder** `/zpool/nvme/data/tabel_scratch/deepzoom/p15/movie/` (631 MB): `index.html` (the player), `manifest.json`, `index.bin`, `chunks.bin`, `seg_0000[0-2].bin`, `README.txt` (opening instructions), plus the MP4, poster, `halo_track.csv`, per-frame camera. 815 taps, 2.37M records, 595 MiB compressed (1170 MiB raw). The stream is bigger than the MP4 by 60x because it keeps the data (any zoom, any time); at 5 % budget the NGP noise of ~1 particle per cell is re-sent every step. **The player was not run in a browser in this session** (the sandbox refused the headless-browser launch); the stream was decoded and verified through the Julia reader (`zoommovie_replay`, the renderer, the tests); the player patches are small (scale-bar unit, DM default, axis list).
* **MP4** `/zpool/nvme/data/tabel_scratch/deepzoom/p15/movie/z200_z12.mp4`: 10.1 MB, H.264 yuv420p, 1920x1080, 815 frames at 24 fps = 34.0 s, **one frame per simulation step** (= per recorded tap; no interpolation). Rendered by decoding the stream in Julia (`render15.jl`) and encoding with `encode15.py` (ffmpeg 4.2.8 libx264 crf 20): log10 comoving surface density Sigma [h Msun kpc^-2], **fixed limits 3.7-5.9**, overlay with z, a, cosmic time, M_200m of the halo (tracker), R_200m circle, comoving scale bar, line-of-sight depth, colour bar and progress bar. Camera: starts on the whole isolated region (0.8 h^-1Mpc wide) and zooms (smoothstep^0.7 in log width) to 40 comoving kpc/h on the halo (R_200 circle at the centre), the camera following the halo track. Until the view fits inside the next finer region the line of sight is the whole region (+-750 ckpc/h); afterwards the far-field column of the coarse tiers is dropped (+-39 ckpc/h at the end, stated on each frame).
* **Poster** `/zpool/nvme/data/tabel_scratch/deepzoom/p15/movie/z200_z12_poster.png` (1920x1080, 690 kB); repo copy `docs/zoomlpt/reports/P15_movie_poster.png` (1280x720).
* **Visual check** (frames 1, 150, 300, 450, 600, 700, 780, 815 and the poster looked at): no blank frame, nothing exploding. The pyramid composition (S_l base + zero-mean detail, `render15.jl`) removes the dip/step at tier edges that interpolating the exclusive layers gave; **faint footprint-block (8 x 8 pixels) texture of a few per cent remains in the mid frames (z ~ 15-18)**: NGP shot noise (~1 particle per cell) quantised at the writer's 5 % budget, below the visibility of the fixed 2.2-dex range but not zero. Sigma smoothing is Gaussian of 0.6 level pixel (and 2^(l-4) x that at the dynamic levels), i.e. half the particle spacing.

## Part 2. A slightly larger refinement region

### Sizing from P14 data (`size15.py`, B1 z = 10, centre and R_200m from `p14_analysis.json`)
| set at z = 10 | N | max |q| [R_L] | 99.9 % | tier >= 1 |
|---|---|---|---|---|
| within 1 R_200 (3.32 kpc/h) | 261 670 | 4.22 | 3.65 | 152 (|q| 3.66-4.22) |
| within 2 R_200 | 418 771 | 6.78 | 4.48 | 1 715 |
| within 3 R_200 | 644 625 | 7.23 | 5.97 | 10 943 |

At z = 12 the R_200 members reach 2.58 R_L, at z = 14 2.19 R_L: the Lagrangian region outgrows the 3.6 R_L sphere between z = 12 and 10. **R_f = 4.68 R_L (59.08 kpc/h), factor 1.300 with respect to P13c** (11 % over the largest P14 R_200 member, over the 99.9 percentile of the 2 R_200 set). (The first attempt, R_f = 59.0786 kpc/h, hit a floating-point equality in `many_level_layout` (r_out[1] <= 0.7 G[end] with G[end] = R_f / 0.7 exactly) and looped to the half-box error; 59.08 passes. Worth a tolerance in the library.)

### Layout (`layout15.jl`, `prepare15.jl`)
J = 5 tiers, levels 25..21, radii 4.7, 7.3, 11.4, 17.7, 27.6 R_L, **R_T = 27.6 R_L unchanged** (r_tau(0.4, z_end = 15), the P13c/P14 choice; the LPT validity at R_T degrades by z = 10 as in P14: y = 0.58), NB = 192, L_dom = 1.5 h^-1Mpc, h_top = 7.8125 kpc/h, **12 617 046 particles** (tiers 7.70M, 2.72M, 1.30M, 0.63M, 0.27M; x1.82 of P14), MUSIC padding 66 (P14 67). All hard rules pass (logged in `prep/driver.log`): `tier_shell_check` min width 0.033 vs required 0.0083, `coarse_tile_check` R_union 0.184 < R_valid 0.540, `ext_validity_check` R_union 0.108 < R_valid 0.556, marg_fac = 3, R_f >= 2.6 R_L, tiles at a_start 0.05 % (gate 2 %); particles tile {s < R_T} exactly (sum V ratio - 1 = 0); table regenerated from D(a_start) with the growth law to z = 8: valid to D_max = 0.1279 (z = 8.16), run end D_run = 0.10687 (z = 9.98) >= D(z = 10).
Estimates before the run (memory cap 44 GiB): NDYN = 2 would project to ~6 GPU-h and ~55 GiB (P14: 2.8 h, 30.3 GiB at 6.9M particles) -> **not run**; NDYN = 1 projected 0.75 GPU-h, 25-35 GiB. Preparation: MUSIC inside/outside on the CPU (634 s + 623 s, run while the movie run used the GPU), DeepDisp in/out 758 s + 697 s, table 154 s on the GPU (1897 s wall, ~0.45 GPU-h).

### Run (NDYN = 1, finest cell 0.244 kpc/h; `runP2.sh`)
956 steps, 2614 s = **0.73 GPU-h**, 27.2 GiB peak, mass drift 2.4e-5, u in [0.287, 0.707], no NaN, Phi_ext footprint ratio <= 0.62; a second zoom movie z = 200 -> 10 (957 frames, 39.9 s, 11.8 MB MP4, 658 MB stream, taps 6.4 % of wall) in `p15/movie2/`; poster `p15/movie2/z200_z10_poster.png`. A second force resolution, NDYN = 0 (finest cell 0.488 kpc/h): 868 steps, 710 s = 0.20 GPU-h, 7.2 GiB. (NDYN = 2 is out of reach, see above.)

### Frozen criteria
| | result |
|---|---|
| **N1 zero tier >= 1 inside R_200 at z = 10 and every output <= 15** | **PASS** (z = 15, 12, 11, 10: 0; also 0 within 2 R_200 for z >= 11) |
| N2 Lagrangian reach | the R_200 members of z = 10 have max \|q\| = 4.38 R_L = **0.936 R_f** (99.9 %: 0.896 R_f); the nearest tier >= 1 particles start at 1.01 R_f (4.73 R_L); the 2 R_200 set reaches 1.49 R_f (tail beyond R_f) |
| C1 | <p'>/\|p_f\| = 9e-15; <g'>/\|g_f\| table frame 4.5e-3 (above the 4e-3 gate, as P14's 4.27e-3), **dynamic frame 2.0e-8** (the frame in use) pass |
| C2 | V tiling exact; mass drift 2.4e-5 <= 1e-4 pass |
| C3 | u in (0.287, 0.707); Phi_ext ratio <= 0.620; finite pass |
| C5 | \|x_dyn - x_c(table)\| = 2.4e-3 R_T at z = 10 (<= 0.02) pass; \|CoM_V - x_dyn\| = **1.111e-4 R_T**, constant from a_start to z = 10 (no drift; P14 B1, restarted from a checkpoint, 3e-8): literal threshold 1e-4 missed by 11 %; the offset is the V-CoM of the ICs relative to x_c(a_start), also present in P13c (1.111e-4) |
| C6 | 5e-4 (tier 4) <= 2 % pass |
| C7 | hard rules pass; D_max >= D(z = 10) pass |
| C8 | snapshots z = 30, 20, 15, 12, 11, 10 + checkpoints written (the full z = 14, 13 set of P14 is not repeated; tier-0 snapshots every unit z) |

### Comparison with P14 (`P15_data/p15_compare_z10.json`, `P15_compare.png`)
| z | M_200m [Msun] larger R_f (NDYN 1) | P14 B2 (NDYN 1) | P14 B1 (NDYN 2) | R_200 [kpc/h] | coarse in R_200 / 2 R_200 / 3 R_200 (new) | (B1) |
|---|---|---|---|---|---|---|
| 15 | 1.446e6 | 1.433e6 | 1.461e6 | 2.387 | 0 / 0 / 0 | 0 / 0 / 0 |
| 12 | 2.481e6 | 2.435e6 | 2.561e6 | 2.857 | 0 / 0 / 0 | 0 / 0 / 4 |
| 10 | 4.065e6 | 4.017e6 | 3.883e6 | 3.368 | **0 / 1075 / 8097** | 152 / 1715 / 10943 |

The same-resolution comparison (B2) agrees to 0.9 / 1.9 / 1.2 %: the larger region does not change the halo, it only removes the contamination (B2 had 431 coarse particles inside R_200 at z = 10). NDYN = 0 gives 1.418e6, 2.571e6, 3.610e6 (-2 %, +3.6 %, -11 % of NDYN = 1; the late-time difference is a merger-timing / resolution sensitivity), also clean inside R_200 (nearest 1.09 R_200 at z = 10).

### Relaxation, profile, Power radius (N1 run, z = 10 unless stated)
* **Not relaxed** (same as P14): 2K/|W| = 1.26 (z = 15), 1.31 (12), 1.31 (11), 1.45 (10); centre offset 0.05-0.13 R_200 (0.08 at z = 10); axis ratios b/a 0.44 / 0.73 / 0.68, c/a 0.28 / 0.36 / 0.39 within 0.3 / 0.5 / 1 R_200, triaxiality T = 0.88 / 0.54 / 0.63 (prolate to triaxial). No NFW/Einasto concentration is quoted (chi2/dof ~ 150-170: fit not meaningful, centre offset and virial ratio above the stated limits).
* **Profile convergence** between NDYN = 1 and NDYN = 0 (`cmp15.py`): the density agrees to 12 % **only for r >= 0.78 R_200 (z = 12) and 0.69 R_200 (z = 10)**, i.e. there is no converged radius inside 0.7 R_200 (P14: 0.53 R_200 for NDYN 2 vs 1 at z = 12). The ratio NDYN 0 / NDYN 1 is 0.62-0.75 between 0.14 and 0.5 kpc/h at z = 10 (the coarser force resolution makes the inner halo less dense). Slope between 0.5 and 1 R_200: 1.34 (NDYN 1), 1.98 (NDYN 0); between the resolved radius (2.5 finest cells = 0.61 kpc/h = 0.18 R_200) and 0.25 R_200: 1.30 (NDYN 1). **No inner slope or cusp statement is possible.**
* **Power et al. radius** (kappa >= 0.6, comoving): 0.092 kpc/h (z = 15), 0.093 (12), 0.097 (11), 0.110 (10) = 0.033-0.038 R_200, **smaller than the finest cell 0.244 kpc/h**, so the force softening, not the particle count, limits the profile.
* Environment: the 2 R_200 contamination at z = 10 (1075 particles, nearest 1.23 R_200) shows the halo has reached the new boundary too: **a run beyond z = 10 needs R_f > 4.7 R_L**.

### Problems and limits
* The R_200 members reach 94 % of R_f at z = 10: the region is exactly sized for z = 10; "slightly larger" (1.30) is the smallest factor that contains them with margin, not a safe margin for later times.
* NDYN = 2 on the larger region is not affordable in memory; only NDYN 1 / 0 were done, so the force-resolution test is at coarser resolution than P14's.
* C5 literal threshold missed by 11 % (constant, see above).
* Movie: stream 595-660 MB (5 % budget on NGP noise); the player was not browser-tested here; mid-frame block texture of a few per cent; the hold at the end is absent by design (strict one frame per step).
* The decision to keep R_T = 27.6 R_L (not r_tau at z_end = 10) is the P14 choice: LPT validity at R_T degrades to y = 0.58 by z = 10.

## GPU accounting
Part 1: 3 short passivity runs ~0.08 h, movie run 1.71 h = **1.8 GPU-h**. Part 2: preparation ~0.45 h (GPU stage), NDYN = 1 run 0.73 h, NDYN = 0 run 0.20 h = **1.4 GPU-h**. Total **~3.2 GPU-h** of ~6. The CPU work (MUSIC x2, analysis, rendering) ran alongside.
