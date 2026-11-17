# P17b: the 3σ 1e6 M☉ minihalo at level 27 (0.231 M☉ particles, 1.226e8 particles) on the merged streaming branch

Criteria frozen before any production step: `P17b_criteria_frozen.md` (commit a7c4d7c7). Branch `blockamr-stream` (merge f8f87096 of ADR-0009
S0–S7 + P17 + ic-fast). Scripts: `lib/ZoomLPT/scripts/p17/` (`run17.jl`/`run17.sh` with the new `P17_PSTREAM` option, `render17.jl`, `mp4_17.sh`,
`summ17.py`, new `subs17.py`) and `p16/analyze16.py`, `p16/compare16.py`. Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p17/`: ICs `prep_fast/`,
run `run/runL27/` (trimmed snapshots, checkpoint at z = 15.5, logs), probes `run/probe_dev`, `run/probe_ps`, movie stream `run/movie_stream/`,
movie `movie/`, suites and analysis `p17b/`.

## 1. Merged-branch check
| suite | result | time |
|---|---|---|
| BlockAMR (CPU + CUDA, one thread) | **2095 / 2095** | 19.0 min |
| ZoomLPT | **582 pass + 2 known broken** (GPU-subprocess tests skip, pre-existing) | 16.5 min |
| StreamFFT (CPU + GPU) | **56 / 56** | 1.0 min |

No merge-induced failure. Two environment problems (gitignored Manifests, nothing to commit): the worktree's `lib/ZoomLPT/test` had no Manifest
(copied from `-icfast`, instantiated), and the `scripts/p10` run environment was stale — ic-fast added `KernelAbstractions` to ZoomLPT's deps, so
`run17.jl` failed to load until `Pkg.resolve()`. `scripts/gpufft` (the StreamFFT header's environment) has no Manifest either; the suite was run in
`scripts/p10` (has CUDA + StreamFFT + FFTW).

## 2. Memory probe and mode decision (3 steps at z = 200, `P17_PROBE=3`)
| | `:device` (`probe_dev`) | streamed particles, tile 2^22, K 3 (`probe_ps`) |
|---|---|---|
| setup (HybridZoom + tiers + tier refinement + lattice hole) | 112 s | **515 s** (host-side setup on the pinned store) |
| device: CUDA pool used / reserved, device total | **41.4 / 43.75 GiB, 44.05 of 44.4 GiB** | **15.5 / 28.4 GiB**, 28.7 GiB |
| intrinsic per-particle device arrays (length n) | 73 B/particle = 8.3 GiB (x, v, compensated low parts, a, mass, lattice-hole q, tier main mass, VDEV) | 0 (tile sets 0.6 GiB) |
| static tier-refinement selection cache (7 arrays per static level 0–5, lazily cached device copies) | **≈ 15 GiB (128 B/particle)** | pinned stores (positions + mass only) |
| grid (`memory_report`) | 10.7 GiB (126.7k blocks at level 6) | same |
| pinned host | – | 17.0 GiB = 149 B/particle |
| s/step (steps 2–3) | 1.14 | 1.10 |

Intrinsic vs pooled: 73 B/particle intrinsic + 128 B/particle of static-selection copies + 3–5 B/particle of tracker index arrays ≈ 205 B/particle
device-resident in `:device` mode (P16's 313 B/particle upper bound included the pool's temporaries). **Late peak:** P16 A grew its grid levels
by ×1.2–1.6 from start to end; the projected `:device` peak (41.4 GiB at the start + 2–4 GiB grid growth) is > 40 GiB, so by the declared rule
→ **streamed particles**. (Measured afterwards: with NDYN = 0 the level-27 hierarchy did not grow at all — 215 166 live blocks from z = 200
to 15.5 — so `:device` would have sat at the card limit, not above it; the rule was applied as declared.) With streaming the device stayed at
28.7 GiB the whole run.

## 3. Run
z = 200 → 15.5, dynamic frame, **finest cell 0.122 kpc/h = P16 run A's finest dynamic cell**: at level 27 that is the static tier-0 level 6
(the tier-0 interparticle spacing), so NDYN = 0 and NREF = 512 L27 masses per cell (dthresh 1.95e-3, the same physical threshold as A and B).
Thin on-device tracker (every 8 steps + bracket; with streamed particles the host positions are uploaded per call), asynchronous snapshots and
movie tap on every step, `numactl --cpunodebind=6 --preferred=6`, `julia -t 16`, OPENBLAS 4, FFTW 1, `JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB`.

| | L27 (this run) | P16 A (L26) | P16 B (L25) |
|---|---|---|---|
| particles | 1.226e8 (streamed) | 1.885e7 | 3.58e6 |
| steps | 398 | 407 | 399 |
| s/step mean (z ≤ 20) | **1.39 (1.39)**, flat (1.2 s, 2.1 s on regrid steps) | 0.224 (0.256 late) | 0.096 |
| live blocks start → end | 215 166 → 215 166 | 36.7k → 52.1k | – |
| device peak | 28.7 GiB | 10.1 GiB | 4.5 GiB |
| physics / diagnostics / loop wall | 555 s / 115 s (20.7 %: tracker + core 80 s, snapshots 35 s) / 744 s | 91 / 529 / 620 s | |
| movie taps | 2.7 s (398 taps, 620 MiB stream) | 1.7 s | |
| process wall | 23 min (setup ~9.5 min) | | |

## 4. Frozen criteria — all pass
| | L27 |
|---|---|
| K1 coarse (tier ≥ 1) within R_200 / 2 / 3 R_200, every output + crossing snapshot | **0 / 0 / 0** at all 7 snapshots; tracker (63 calls) never saw one; nearest coarse ≥ 4.67 R_200 (z = 15.5) |
| K2 partition / grid mass drift | exact (IC) / **1.09e-5** (gate 1e-4; P16 A 4.0e-7 — 27× larger, see §8) |
| K3 u range, Φ_ext footprint ratio, NaN | [0.2769, 0.7250], 0.464, 0 |
| K4 <p′>/|p_f|; dynamic <g′>/|g_f| (table frame); max |x_dyn − x_c| | 4.6e-12; 1.4e-8 (3.31e-3); 5.78e-4 R_T |
| K5 change of CoM_V − x_dyn (gate 1e-5 R_T); constant offset | ≤ 1.64e-9 R_T; 1.111e-4 R_T |
| K6 tier tiles at a_start | 0.003 (tier 1) |
| **K7 MG: capped / reverted / dense fallbacks** | **0 / 0 / 0** in every interval |
| K8 outputs, crossing | yes, step 382 |

MG health per output interval (`mg_health.csv`): z = 30: 630 solves, 14.4 it/solve; 20: 570, 11.0; 18: 348, 10.8; 17: 252, 10.9; 16: 402, 10.9;
15.5: 192, 10.8; whole run 2394 solves, 11.8 it/solve, 0 entry exits.

## 5. Halo at three mass resolutions (matched finest cell 0.122 kpc/h)
**1e6 M☉ crossing (online tracker, first step with M_200m ≥ 1e6 M☉):**
| | z | N_200 | M_200m [M☉] | analysis conventions (analyze16: z interpolated, snapshot) |
|---|---|---|---|---|
| L25 (B) | 15.70 | 67 914 | | 15.71; 67 902 |
| L26 (A) | 15.77 | 546 063 | 1.0055e6 | 15.79; 545 960 |
| **L27** | **15.748 (step 382)** | **4 365 335** | 1.0048e6 | 15.78; 4 365 295, R_200 2.116 kpc/h |

N_200 grows by 8.0× per level; the crossing redshift agrees to Δz ≤ 0.07 across the three levels.

**M_200m history [M☉] (N_200) and members' max |q|/R_L (p99.9):**
| z | L25 | L26 | L27 | L27 max |q|/R_L |
|---|---|---|---|---|
| 30 | 2.61e4 | 2.57e4 | 2.76e4 (119 325) | 0.77 (0.76) |
| 20 | 2.58e5 | 2.61e5 | 2.58e5 (1 118 475) | 1.17 (1.14) |
| 18 | 5.28e5 | 5.47e5 | 5.62e5 (2 435 022) | 1.53 (1.43) |
| 17 | 7.64e5 | 7.65e5 | 7.68e5 (3 324 259) | 1.71 (1.63) |
| 16 | 9.34e5 | 9.42e5 | 9.49e5 (4 109 177) | 1.81 (1.74) |
| crossing | 1.004e6 | 1.009e6 | 1.008e6 (4 365 295) | 1.84 (1.77) |
| 15.5 | 1.108e6 | 1.190e6 | 1.176e6 (5 089 784) | **1.91** (1.82) = 0.73 R_f |

M_200m agrees across the three levels within 1–3 % for z ≤ 20 (7 % at z = 30, where R_200 is 5 cells); the Lagrangian reach agrees with L26 to
≤ 0.06 R_L (margin at z_end 2.6/1.91 = 1.36).

**Relaxation (L27):** centre offset 0.05–0.12 R_200, 2K/|W| 1.29–1.54, c/a 0.13–0.51; at the crossing 0.082 R_200, 1.30, 0.34 (L26: 0.016, 1.32,
0.36). **Not relaxed** at the first 1e6 M☉ moment, as at L25/L26.

## 6. Profile convergence (`compare16.py`, common bins, each run about its own centre; `p17b/ana/cmp_L27_L26.{png,json}`)
L27 vs L26 (mass resolution at matched 0.122 kpc/h cell): r_10 % = the smallest radius beyond which every bin agrees within 10 % out to R_200.
| z | ρ r_10 % [kpc/h] (R_200) | M(<r) r_10 % | ρ_27/ρ_26 at 0.05 / 0.1 / 0.2 / 0.5 R_200 | r_P L27 / L26 / L25 [kpc/h] |
|---|---|---|---|---|
| 20 | 0.41 (0.31) | 0.52 (0.39) | 0.79 / 1.00 / 1.22 / 1.09 | 0.020 / 0.045 / 0.085 |
| 18 | 0.91 (0.52) | 0.45 (0.26) | 0.68 / 0.88 / 1.07 / 1.06 | 0.020 / 0.038 |
| 17 | 0.16 (0.08) | 0.33 (0.17) | 0.78 / 0.94 / 1.04 / 1.05 | 0.017 / 0.038 |
| 16 | 2.0 (0.97) | 1.16 (0.56) | 0.99 / 0.94 / 0.87 / 1.07 | 0.020 / 0.038 |
| crossing | 2.0 (0.95) | 0.72 (0.34) | 0.82 / 0.87 / 0.87 / 1.00 | 0.020 / 0.038 |
| 15.5 | 0.35 (0.16) | 0.52 (0.24) | 0.57 / 0.80 / 1.06 / 1.01 | 0.020 / 0.038 |

* **Enclosed mass converges** between levels 26 and 27 beyond 0.33–0.72 kpc/h (0.17–0.39 R_200; 0.56 R_200 at z = 16), the same range as
  L26 vs L25 in P16 (≈ 0.5 kpc/h, 0.23–0.36 R_200).
* **Inside ~0.3 kpc/h (≈ 2.5 finest cells) the L27 density is systematically LOWER than L26** by 10–45 % from z = 20 on (sign the same at every
  output — unlike L26/L25, whose sign alternated). The isolated ρ r_10 % ≈ R_200 at z = 16 and the crossing come from single bins at 0.8–1.5
  kpc/h (infalling clumps at different phases), not from a trend. The Power radius (0.020 kpc/h at L27) is far below the cell, so two-body
  relaxation of L27 is not the cause; whether the L26 centre is artificially dense (8× fewer particles per finest cell) or the L27 one is
  diluted cannot be decided without a finer-force run. **No inner slope or concentration is claimed** inside max(r_P, r_10 %, 2 cells) ≈ 0.3–0.7 kpc/h.

## 7. Substructure at three mass resolutions
The P16 census (`analyze16.py`: kNN density with k = 32, watershed over the 16 nearest neighbours, iterative unbinding against the group's own
potential) at its own settings finds at L27 only 6–14 bound groups ≥ 32 particles, **all ≤ 50 M☉** (largest 21 M☉ at the crossing), against
8–11 groups up to ~300 M☉ at L26 and 3–8 up to ~1.4e3 M☉ at L25. **This is a property of the census, not of the halo:** k = 32 fixes the
smoothing in particle number, so the smoothing MASS is 8× smaller per level and the watershed fragments real clumps into basins that are not
bound on their own (73 541 basins at L27 vs 8 115 at L26 at the crossing). `subs17.py` re-runs the same census at a fixed smoothing mass:

| crossing snapshot (z ≈ 15.7–15.8), bound groups inside R_200 | smoothing mass | ≥ 60 / 200 / 500 / 1500 M☉ | largest [M☉] |
|---|---|---|---|
| L25, k = 32 (P16 B) | 473 M☉ | 6 / 6 / 4 / 0 | 1 389 |
| L26, 1/8 subsample, k = 32 | 473 M☉ | 5 / 5 / 4 / 0 | 1 020 |
| L26, k = 256 | 473 M☉ | 11 / 6 / 4 / 1 | 3 867 |
| L26, k = 32 (P16 A) | 59 M☉ | 8 / 1 / 0 / 0 | 286 |
| L27, 1/8 subsample, k = 32 | 59 M☉ | 8 / 2 / 0 / 0 | 209 |
| L27, k = 256 | 59 M☉ | 7 / 1 / 0 / 0 | 258 |
| L27, k = 32 (analyze16) | 7.4 M☉ | 0 / 0 / 0 / 0 (14 groups ≥ 7.4 M☉) | 21 |
| L27 z = 15.5: k = 256 / 1/8 subsample | 59 M☉ | 11 / 3 / 0 / 0 ; 8 / 1 / 0 / 0 | 282 ; 281 |

At matched smoothing mass the three resolutions agree: ~6–8 bound clumps ≥ 60 M☉ (largest ~200–300 M☉) at 59 M☉ smoothing, ~4–6 clumps of
200–1400 M☉ at 473 M☉ smoothing. Bound substructure is ≤ 0.5 % of M_200 at the crossing. The P16 statement "no subhalo above 1.5e3 M☉" holds
at the census's own setting but depends on the smoothing (one 3.9e3 M☉ group at L26 with 473 M☉ smoothing). The census remains an upper bound
on what is bound (own potential only, no tidal radius) and is a hill-climbing census, not a subhalo finder; a smoothing-mass-matched mass
function is the comparable quantity across resolutions.

## 8. Movie
`/zpool/nvme/data/tabel_scratch/deepzoom/p17/movie/`: **`p17_level27.mp4`** (1920×1080, H.264, yuv420p, 399 frames = one per step, 24 fps,
16.6 s, **5.0 MB**), **`p17_level27_poster.png`** (z = 15.75, M_200m = 1.01e6 M☉, 535 KB), **`p17_level27_poster.jpg`** (1280×720, 80 KB).
`render17.jl` splat composite, render + encode ~1 min on 8 threads. Frames inspected at z = 200, 31, 20, 17, 15.75, 15.5: filaments, the
infalling clumps and the halo's inner structure are visible; no nested squares, no tier seams, no blank or exploding frames; z = 200 shows the
faint texture change where the finer levels begin (as in P17 §1).

## 9. GPU time and data
Suites 0.61 h (BlockAMR 19 min on the GPU, ZoomLPT mostly CPU), probes ≈ 0.35 h (device 5 min; streamed 2 × ~9.5 min, the first failed in the
script's acceleration read-back after setup), production 0.39 h → **≈ 1.35 GPU-h of the ~4 budgeted.** Snapshots trimmed after the analysis
to the particles within max(20 kpc/h, 1.2 × the nearest coarse distance) of the halo centre (`snap_*.trim.h5`); the z = 15.5 checkpoint
(5.9 GB, full state) is kept for a continuation.

## 10. Problems and notes
1. **`:device` was at the card limit at level 27**, mostly from the static tier-refinement selection cache (7 particle arrays per static level,
   ≈ 15 GiB; positions and mass would suffice for the deposits it serves — a ~6 GiB library saving not attempted here). Streamed particles
   removed it at no step-time cost (1.10 vs 1.14 s/step) but at +400 s of host-side setup.
2. `run17.jl` read particles through `hz.parts`/`hz.ax` (zero-length with streamed particles): now `pos_host`/`part_host`/`acc_host` (the
   positions read flushes only position-moving pending ops). Probe's `CUDA.memory_status(io)` had no IO method (fixed).
3. Grid mass drift 1.09e-5 (gate 1e-4) is 27× P16 A's 4e-7; it grows monotonically (1.5e-6 at z = 30). Plausible causes: the Float32 top-grid
   sum over 8× more particles, or the tile-wise re-association of the streamed deposits; not investigated.
4. The P16 substructure census is not resolution-consistent (fixed k); §7 gives the matched-smoothing version (`subs17.py`).
5. L27 inner density 10–45 % below L26 inside ~0.3 kpc/h at matched force cell, consistently; open (§6).
6. Environment: stale/missing gitignored Manifests after the merge (§1).
