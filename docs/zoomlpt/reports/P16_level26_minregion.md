# P16: the 3σ 1e6 M☉ minihalo at level 26 (1.85 M☉ particles), smallest allowed fine region, on the ADR-0009 BlockAMR

Criteria frozen before any BlockAMR step: `P16_criteria_frozen.md` (commit da2c7ebc). Branch `blockamr-overlap`. Scripts: `lib/ZoomLPT/scripts/p16/`
(`layout16.jl`, `prepare16.jl`, `prep16_{music,gpu}.sh`, `prep16_l25_{music,gpu}.sh`, `run16.jl`, `run16.sh`, `analyze16.py`, `compare16.py`, `mp4_16.sh`).
Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p16/` (`prep/` level 26 + runs A, C; `prep25/` level 25 + run B; `anaA/B/C.json`, `analysis/`, `movie/`).

## 0. Preliminaries
* The `many_level_layout` tolerance fix (bc4a7fee) passes its test: `test_deepzoom.jl` 123/123 (the stopped attempt's test had been killed, not failed).
* The partial data of the stopped attempt: `prep/music_inside/ic.hdf5` was 14 KB (MUSIC killed before writing; `music.done` had been written
  unconditionally by the script). Both MUSIC runs were regenerated; the scripts now write `*.done` only on success. Old logs in `old_attempt/`.
* The erratum to P13c–P15 was carried over to this branch's ADR-0008.

## 1. Layout and ICs
| | level 26 (runs A, C) | level 25 (run B) |
|---|---|---|
| R_f | 32.8247 kpc/h = 2.6003 R_L | same |
| R_T (r_τ(0.4, z = 15), last crossing, re-derived) | 27.60 R_L = 348.4 kpc/h | 27.60 R_L |
| tiers (levels), r_out [R_L] | 6 (26..21): 2.6 4.2 6.7 10.7 17.2 27.6 | 5 (25..21): 2.6 4.7 8.5 15.3 27.6 |
| particles | **18 853 066** (tier 0: 10 524 672, 1.848 M☉) | 3 575 447 (tier 0: 1 358 144, 14.78 M☉) |
| NB, h_top, static finest cell | 192, 7.8125 kpc/h, 0.244 kpc/h (5 static levels) | 192, 7.8125, 0.488 (4) |
| hard rules | shell 81 cells ≥ 17; coarse tile R_union 0.158 / R_valid 0.540; Φ_ext 0.108 / 0.556; marg_fac 3; S6 0.0007 | shell 54; same; S6 0.0004 |
| table | D ∈ [0.00634, 0.07849], valid to z = 13.97 (> z_end = 15.5) | same domain |
| preparation (GPU stage) | 3337 s = **0.93 GPU-h** (DeepDisp in 1773 s, out 1057 s, table 152 s) | 2949 s = 0.82 GPU-h (1556 / 934 / 151 s) |

MUSIC2-deep (one at a time, 16 threads): 646 + 647 s (level 26), 612 + 596 s (level 25). Particle partition exact (Σ V ratio − 1 = 0) in both.
DeepDisp cost hardly depends on the particle level (level 25: 2490 s, level 26: 2830 s); the preparation of the 25 companion therefore cost almost as
much as the main one.

## 2. Memory mode and cost
`stream_plan(budget 42 GiB, :global)` at the start: fits (grid 3.3 GiB incl. 1.5 GiB reserve) → **`:device`** for all runs. Late-time projection
(declared method): ~52k blocks (P13c's level-25 late hierarchy with level 5 static over tier 0) and 18.9 M particles against N1's 0.326 s/step for
67k blocks / 12.6 M particles → **0.3–0.45 s/step, ≤ 25 GiB**. Measured:

| run | particles | finest cell | steps | s/step mean (last 50) | late blocks | peak CUDA | loop wall | GPU-h |
|---|---|---|---|---|---|---|---|---|
| A (L26, NDYN 1, NREF 64, movie) | 18.85 M | 0.122 kpc/h | 407 | **0.224 (0.256)** | 52 084 | 10.1 GiB | 620 s | 0.215 |
| B (L25, NDYN 2, NREF 8) | 3.58 M | 0.122 | 399 | 0.096 (0.107) | 32 174 | 4.5 GiB | 104 s | 0.063 |
| C (L26, NDYN 2, NREF 64) | 18.85 M | 0.061 | 411 | 0.240 (0.283) | 59 189 | 10.1 GiB | 628 s | 0.213 |

s/step = `hybrid_step!` + device sync. Old code for comparison: P13c (level 25, R_f 3.6 R_L, 6.9 M, NDYN 2, same step rule) 5.69 s/step mean, 7.7
late; P14's projection for this level-26 layout on the old code was 0.9 s at the start, 9–10 s late. **A is 35–40× faster than that projection at
late times**, below the N1-based projection (0.26 vs 0.3–0.45). Memory is far from the limit (10 GiB of 44; grid 2.6 GiB, the rest particles,
the isolated top-grid FFT and the CUDA.jl pool). The loop wall is dominated by diagnostics, not physics: the online halo tracker (every step once
M_200m > 0.7e6 M☉, host transfers of 18.9 M positions), core statistics, 9 full and 29 tier-0 snapshots take 529 of A's 620 s.
Movie taps: 1.7 s (0.28 % of the loop). MG diagnostics (`BAM_BSMG_DIAG=1`, one sync per solve) are inside the step times above.

## 3. Criteria (frozen) — all pass, for A, B and C
| | A | B | C |
|---|---|---|---|
| K1 coarse (tier ≥ 1) within R_200m, every output + crossing snapshot | **0** | **0** | **0** |
| K2 partition / grid mass drift | exact / 4.0e-7 | exact / 1.8e-8 | exact / 4.0e-7 |
| K3 u range, Φ_ext footprint ratio, NaN | [0.283, 0.717], ≤ 0.457, 0 | same, 0 | same, 0 |
| K4 <p′>/|p_f|; dynamic-frame <g′>/|g_f| (table frame); max |x_dyn − x_c| | 1.3e-14; 2.5e-8 (4.18e-3); 1.73e-3 R_T | 4.0e-15; 8.2e-9 (4.69e-3); 2.17e-3 R_T | as A; 1.73e-3 R_T |
| K5 change of CoM_V − x_dyn since a_start (gate 1e-5 R_T); constant offset | 9.1e-10; 1.111e-4 R_T | 2.9e-9; 1.111e-4 | 7.5e-10; 1.111e-4 |
| K6 tier tiles at a_start | 0.0007 | 0.0004 | 0.0007 |
| K7 MG: capped / reverted / dense fallbacks (every output interval) | 0 / 0 / 0 (2375 solves, 10.8 it/solve) | 0 / 0 / 0 (2262, 10.6) | 0 / 0 / 0 (2730, 10.7) |
| K8 outputs, crossing located | yes | yes | yes |

The table-frame value of <g′>/|g_f| (4.2–4.7e-3) is the known table floor of P14 (reported, not gated); the dynamic frame is the one used.
C5 phrased honestly: the 1.111e-4 R_T offset of the volume-weighted CoM from the frame is the IC's lattice-centroid offset; it does not move
(changes ≤ 3e-9 R_T).

## 4. Contamination (tier ≥ 1 particles) and Lagrangian reach
| z | A: N in R_200 / 2 / 3 R_200, nearest coarse [R_200] | B: same | A members' max |q|/R_L (p99.9) | B | P13c old solver (level 25, R_f 3.6 R_L) |
|---|---|---|---|---|---|
| 30 | 0/0/0, 33.3 | 0/0/0, 33.9 | 0.77 (0.76) | 0.76 | |
| 25 | 0/0/0, 19.7 | 0/0/0, 20.4 | 0.95 (0.93) | 0.93 | |
| 20 | 0/0/0, 11.8 | 0/0/0, 12.3 | 1.16 (1.14) | 1.16 | |
| 18 | 0/0/0, 8.22 | 0/0/0, 8.69 | 1.47 (1.40) | 1.46 | 1.48 |
| 17 | 0/0/0, 6.67 | 0/0/0, 7.09 | 1.70 (1.63) | 1.67 | 1.70 |
| 16.5 | 0/0/0, 6.11 | 0/0/0, 6.50 | 1.75 (1.68) | 1.74 | |
| 16 | 0/0/0, 5.58 | 0/0/0, 6.04 | 1.80 (1.74) | 1.79 | 1.80 |
| crossing | 0/0/0, 5.33 | 0/0/0, 5.68 | 1.82 (1.76) | 1.82 | |
| 15.5 | 0/0/0, 4.86 | 0/0/0, 5.37 | **1.89** (1.82) = 0.73 R_f | 1.85 | (2.00 at z = 15) |

The tracker (every 4th step, every step after 0.7e6 M☉) never saw a coarse particle within R_200 (nearest 4.84 R_200 in A, 5.37 in B, 4.84 in C).
The Lagrangian reach agrees with the old-solver level-25 values to ≤ 0.03 R_L: the members' Lagrangian region is set by the large-scale collapse,
not by the finest force or the mass resolution. Margin at z_end: 2.6 / 1.89 = 1.38; extrapolating the growth (~0.1 R_L per Δz = 0.5), R_f = 2.6 R_L
holds the R_200 members to z ≈ 12–13, not to z = 10.

## 5. Halo: M_200m history and the 1e6 M☉ crossing
| z | A M_200m [M☉] (N_200) | B (N_200) | C |
|---|---|---|---|
| 30 | 2.57e4 (13 883) | 2.61e4 (1 768) | |
| 25 | 9.38e4 (50 755) | 9.17e4 (6 201) | |
| 20 | 2.61e5 (141 471) | 2.58e5 (17 427) | |
| 18 | 5.47e5 (296 121) | 5.28e5 (35 691) | |
| 17 | 7.65e5 (413 953) | 7.64e5 (51 663) | |
| 16 | 9.42e5 (510 059) | 9.34e5 (63 209) | 9.40e5 |
| 15.5 | 1.190e6 (644 117) | 1.108e6 (74 927) | 1.206e6 |

**Crossing (online tracker, first step with M_200m ≥ 1e6 M☉):**
* **level 26 (A): z = 15.77 (step 388; 15.79 with the analysis conventions), N_200 = 546 063** (snapshot: M_200m = 1.009e6, N_200 = 545 960, R_200 = 2.117 comoving kpc/h);
* **level 25 (B): z = 15.70 (step 386), N_200 = 67 914**;
* C (level 26, finest cell 0.061): z = 15.75, N_200 = 544 805.
The two mass resolutions agree on M_200m within 1–4 % for z ≥ 16; at z = 15.5 A is 7 % above B (an infalling clump crossing R_200 at
slightly different times in an unrelaxed halo). The crossing redshifts differ by Δz = 0.07 (P13c, old solver: z ≈ 15.9).

Relaxation at the crossing (A / B): centre offset 0.016 / 0.050 R_200, 2K/|W| 1.32 / 1.31, c/a 0.36 / 0.36 (b/a 0.55), σ_1D 3.0 km/s.
Over z = 20 → 15.5: 2K/|W| 1.30–1.52, c/a 0.21–0.51, offsets up to 0.1 R_200. **Not relaxed** at the first 1e6 M☉ moment (as in P13c–P15).

## 6. Density profiles: first comparison with converged finest-level gravity
Common comoving bins (48 log bins, 0.01–20 kpc/h), each run about its own shrinking-sphere centre. r_10 % = the smallest radius beyond which every
bin out to R_200 agrees within 10 % (density; and for the enclosed mass M(<r)). Power et al. (2003) radius r_P (κ = 0.6). Figures:
`analysis/cmp_A_B.png`, `analysis/cmp_C_A.png`; numbers `analysis/cmp_*.json`.

| z | R_200 [kpc/h] | **force resolution** (C 0.061 vs A 0.122 kpc/h, both level 26): r_10 % ρ / M(<r) | **mass resolution** (A L26 vs B L25, both 0.122 kpc/h): r_10 % ρ / M(<r) | r_P A / B [kpc/h] |
|---|---|---|---|---|
| 20 | 1.35 | 0.19 / 0.20 | 0.48 / 0.52 | 0.045 / 0.085 |
| 18 | 1.72 | 0.78 / 0.33 | 0.91 / 0.52 | 0.038 / 0.099 |
| 17 | 1.93 | 0.19 / 0.28 | 0.12 / 0.13 | 0.038 / 0.072 |
| 16.5 | 2.00 | 0.41 / 0.24 | 0.91 / 0.72 | 0.038 / 0.085 |
| 16 | 2.07 | **0.19 (0.09 R_200)** / 0.28 | 0.78 / 0.09 | 0.038 / 0.085 |
| crossing | 2.12 | 0.35 / 0.33 | (B at z = 15.70, not matched) — / 0.61 | 0.038 / 0.085 |
| 15.5 | 2.24 | **0.22 (0.10 R_200)** / 0.33 | none in ρ (bins at 0.5–1 kpc/h off by 10–20 %) / 0.52 (0.23 R_200) | 0.038 / 0.085 |

* **Force resolution at level 26:** with the block-sparse solver the profile is converged against halving the finest cell down to
  ~0.2 kpc/h ≈ 0.1 R_200 (1.6 cells of A) at z = 16 and 15.5. P14/P15 (old dense MG, erratum) found only r ≥ 0.53–0.7 R_200: the earlier
  non-convergence was the solver, as the erratum suspected.
* **Mass resolution at matched force resolution:** levels 25 and 26 agree within 10 % in M(<r) beyond ~0.5 kpc/h (0.23–0.36 R_200 at most
  outputs; down to 0.1 kpc/h at z = 17 and 16 in the enclosed mass). Bin-by-bin density differences of 10–30 % between 0.3 and 1 kpc/h are
  dominated by the unrelaxed state (clumps at different phases), not by a systematic trend: the sign of the ratio changes from output to output.
* Inside ~0.15 kpc/h both level-26 profiles flatten at ρ ≈ 2–4e4 ρ̄_m: this is the finest cell (0.122 / 0.061 kpc/h), not a physical core.
  r_P (0.038 kpc/h at level 26, 0.085 at level 25) is below the finest cell, so the force resolution, not two-body relaxation, limits the centre.
  **No inner slope or concentration is claimed** (unrelaxed halo; resolved range max(r_P, r_10 %, 2 cells) ≈ 0.2–0.5 kpc/h).

## 7. Substructure census inside R_200 (self-bound groups: kNN-density watershed on all particles within R_200 + iterative unbinding against the group's own potential, Hubble flow included)
| | A (L26), groups ≥ 32 particles (≥ 59 M☉) | largest | ≥ 1.5e3 M☉ | B (L25), ≥ 32 particles (≥ 473 M☉) | largest | ≥ 1.5e3 M☉ |
|---|---|---|---|---|---|---|
| z = 20 | 21 | 309 particles (571 M☉) | 0 | 10 | 3.07e3 M☉ | 2 |
| z = 18 | 11 | 292 M☉ | 0 | 7 | 2.82e3 | 2 |
| z = 16 | 8 | 327 M☉ | 0 | 4 | 1.06e3 | 0 |
| crossing | 8 | 155 particles (286 M☉) | 0 | 4 | 1.39e3 | 0 |
| z = 15.5 | 11 | 272 M☉ | 0 | 3 | 710 | 0 |

C (finest cell 0.061) finds 10–18 groups ≥ 32 particles, largest ~400 M☉. Bound substructure holds 0.1–0.2 % of M_200 at z ≤ 16 in A. At the
1e6 M☉ moment the halo has **no subhalo above 1.5e3 M☉ in either run** and a handful of 60–400 M☉ bound clumps at level 26; the level-25 run
has fewer, more massive groups at z ≥ 16.5 (≥ 32 particles is ≥ 473 M☉ there), which do not survive to z = 15.5. The census uses the halo's own
potential only (no tidal radius), so it is an upper bound on what is bound.

## 8. Movie (level 26)
`/zpool/nvme/data/tabel_scratch/deepzoom/p16/movie/`: **`p16_level26.mp4`** (1920×1080, H.264, yuv420p, 408 frames = one per step, 24 fps,
17 s, **5.6 MB**), **`p16_level26_poster.png`** (frame at z = 15.77, M_200m = 1.01e6 M☉, 519 KB) and **`p16_level26_poster.jpg`** (1280×720, 83 KB, for iOS).
Stream: `movie_stream/` (223 MiB compressed, asynchronous tap, 931k records). Renderer: P15 (`render15.jl` + `encode15.py`, fixed log Σ limits
3.7–5.9); additions: `--poster_z` (poster at a chosen redshift) and `P15_DLEV` (the level whose cell is d_0; default 4 as in P15, kept for the
final movie; 5 tried and gave the same look). Frames inspected at z = 123, 23, 17.8, 16.2, 15.5 and the poster: no blank frames, no tier seams,
no exploding pixels. **Known limitation:** in the last ~2 seconds (z < 16.5) the halo shows nested-square artefacts at the 0.5–2 kpc/h block
scale; the P15 movie shows the same at z = 15.5 (checked), so it is a property of the renderer's level composition near the finest levels,
not of the async tap or of level 26. Not fixed.

## 9. Level-27 estimate (0.231 M☉; not run)
Layout (`P16_LEVEL=27 layout16.jl`, all hard rules pass): R_f = 2.6 R_L, J = 7 (levels 27..21), NB 192, **1.20e8 particles (8.14e7 in tier 0)**;
MUSIC finest patch 4.5e8 cells (~770³, 8× level 26).
* **Device memory.** Measured at the start of A and B: non-grid device memory 7.27 GiB (18.85 M particles) and 2.82 GiB (3.58 M) →
  0.291 GiB per million particles (≈ 313 B/particle) + 1.8 GiB. This is an upper bound (it includes the CUDA.jl pool's cached temporaries and the
  top-grid FFT). Level 27: **~37 GiB for particles** + grid ≈ 47 KB/block × (L6 static over tier 0 ≈ 8 × 12.5k + L5 over tiers 0–1 ≈ 40k at the start,
  ×1.6 late as in A, + L7 if NDYN = 1) ≈ 7 GiB at the start, 10–14 GiB late → **~45–51 GiB: above the 44 GiB card on this upper-bound accounting;
  ~25–30 GiB if the intrinsic per-particle footprint is ~100 B**. A one-step memory probe after the preparation (~5 GPU-min) decides.
* **Does `:stream` help? No, as built.** (i) particles are device-resident (S3) and dominate; compact particles (12 B) would remove the problem
  but are opt-in and not accurate enough to be a default (ADR-0009 S2); (ii) the only large grid level is the static L6 over tier 0, which is the
  parent of the dynamic level whenever NDYN ≥ 1 — **streamed parent levels are unsupported** (restriction 1 of S6); (iii) with NDYN = 0 L6 is a
  static leaf and could stream, but HybridZoom's streamed-leaf coverage has no regrid, no movie tap and no `dm_from_parent!` (restriction 2), and
  the finest force cell would then be 0.122 kpc/h, no finer than A.
* **Cost.** Late step time from A and B (t ≈ c + 9.8 ns × N_particles, plus ~4 µs/block from C − A): ~1.3 s + 0.6 s for ~150–200k blocks ≈
  **2 s/step**; ~420 steps → ~0.25 GPU-h of stepping; the diagnostics scale with N (A: 529 s → ~1 h at 1.2e8 unless the tracker is thinned
  to every 4th step and runs on the device only). Preparation: DeepDisp barely grew from level 25 to 26 (2490 → 2830 s), the finest MUSIC
  patch grows 8×: ~1–1.5 GPU-h + 2 MUSIC runs (CPU, ~15–30 min each, check host RAM for 770³). **Total ~2–3 GPU-h.** The ADR-0009 cost model
  (`stream_predict`) applies to the gas + DM W-cycle class, not to HybridZoom's global KDK; only its bytes-per-block counts were used.

## 10. GPU time
Preparation 0.93 (L26) + 0.82 (L25); runs A 0.215, B 0.063, C 0.213 (process walls incl. setup) → **2.24 GPU-h of ~3**. CPU: tests (ZoomLPT
deepzoom 6 min), 4 MUSIC runs (~42 min), analysis, movie rendering.

## 11. Problems and notes
1. The stopped attempt's `music.done` was written even though MUSIC had been killed; fixed in the scripts (done-marker only on success).
2. The level-25 companion's preparation cost nearly as much as level 26's (DeepDisp is dominated by the outer levels).
3. Diagnostics (online tracker every step near the crossing) cost 6× the physics in A; thin them for level 27.
4. Movie: nested-square artefacts near the finest levels at z < 16.5 (shared with P15).
5. The halo is unrelaxed at its first 1e6 M☉ moment; R_f = 2.6 R_L leaves margin 1.38 at z = 15.5, enough to ~z = 12–13, not to z = 10.
6. `ZoomLPT` suites were not re-run: no library code changed (scripts only; the renderer/encoder are scripts).
