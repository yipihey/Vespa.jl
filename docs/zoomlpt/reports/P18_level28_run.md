# P18: the 3σ 1e6 M☉ minihalo at level 28 (0.029 M☉ tier-0 particles, 8.78e8 particles)

Criteria frozen before any production step: `P18_criteria_frozen.md` (commit b9207256). Branch `blockamr-stream`. Data
`/zpool/nvme/data/tabel_scratch/deepzoom/p18/`: ICs `prep2/` (8 tiers), run `run2/runL28/` (trimmed snapshots, z_end checkpoint, logs;
`run2/drift32/` = the Float32 arm of step 2; `run2/ckpt_step249.h5` = the restart point), analysis `ana/`, figure `figs/`, movie `movie/`,
layout tests `layout/`, logs `logs/`. Scripts: `lib/ZoomLPT/scripts/p18/` (`layout18.jl`, `mklay18.jl`, `depmass18.jl`, `analyze18.py`,
`subs18.py`), `p17/run17.jl` (+ P18 options), `p16/compare16.py`. Supervisor / lock wrappers in `p18/bin/` (`supervise.sh`, `run18.sh`, `chain18.sh`).

## 1. Step 1: the outer-tier layout (K6)

**Cause.** The 9-tier levelmin-10 ICs failed K6 for tiers 7/8 (22.8 / 92.5 %). Each static level's footprint is at least the next finer level's
plus a nesting rim: projection rim R = 3 cells, then the g = R + nbuf = 5 parent-cell dilation of the forced tiles, both rounded out to B = 8
blocks, i.e. ≈ 13–29 cells of that level, about a fixed number of the tier's OWN spacings. Geometric tier shells (radius ratio 1.343 per tier, spacing
×2) shrink in own spacings outward: 538, 92, 62, 42, 28, 19, 12.6, 8.5, 5.7 for tiers 0–8. When the shell of tier j−1 is narrower than ~18 own
spacings, level l_j + 1's tiles cover tier j. The P10c rule (≥ 2B + 1 FINEST cells) and the coarse-tile check do not see this. Measured level
unions (corner radii, 9 tiers): level 1 0.472, level 2 0.258 h⁻¹Mpc against tier inner radii 0.259 (tier 8) and 0.193 (tier 7).

**Tool.** `layout18.jl` builds a synthetic lattice (one particle per flagging cell, ψ = 0) and runs the run's own static refinement
(`regrid!` with the frozen per-level selections and the marg_fac rim trim), CPU only, ~10 min. It reproduces the real 9-tier result:
R_union 0.4719 (real 0.4719), blocks within 1 %, K6 tiers 7/8 28 / 92 % (real 22.8 / 92.5 %).

**Choice: 8 tiers at levelmin 10** ("fewer tiers, wider spacing"; valid per IC_fast4 §1). Ratio 1.401; shells in own spacings 538, 108, 76, 53,
37, 26, 18.2, 12.8; h_top 7.8125 kpc/h, NB 192, L_dom 1.5. All hard rules: shell ≥ 2B+1 (min 108 finest cells), coarse_tile_check (R_union
0.158 ≤ 0.540), ext_validity_check, marg_fac 3, R_f = 2.60 R_L, half-box 2 G[2] = 5408 ≤ 8192 (padding 169). Synthetic K6 max 0.79 %.
A run-time-only fix was rejected. Level 1 must contain level 2 plus its ~100–230 kpc/h rim, so keeping it inside r_in(tier 8) = 0.259 would put
tiers 3–6 on levels coarser than their spacing; nbuf = 0 still leaves level 1 at ~0.29 > 0.259.

**ICs** (`prep17_fast.sh`, `P17_LEVEL=28 P17_NTIERS=8`, **`P17_NOISE_GEN=music`** = MUSIC's PANPHASIA dump, the validated noise path):
878 332 176 particles (tier 0 = 6.570e8 at 0.029 M☉, identical to the 9-tier ICs), S2(a) partition exact, tiling err 0, table valid to z =
13.97, GPU stage 55.7 min, peak RSS 1.12 TB (MUSIC noise reused from the first attempt). Tier-0 particles agree with the 9-tier ICs to
1.4e-3 of the displacement.

**Four failed IC attempts (2.4 GPU-h).** All four failed at the same place, CUFFT_INTERNAL_ERROR at plan creation in the level-27
coarse-footprint solve. The 8-tier level 27 is n = 1120, so P = 1120 and the resident pruned solve needs 20.96 GiB, just under the 24-GiB
`DEEPDISP_KA_FFT_GIB` budget. Its four cuFFT plans' work areas live outside the CUDA.jl pool and did not fit next to it. The 9-tier level 27,
P = 1068, fitted. The first loss looked like a silent kill: the log had been overwritten and the juliaup shim returns exit 1. The next
attempts (detached; pool limit 36 GiB) failed identically. The fourth set `DEEPDISP_KA_FFT_GIB=20`, but that knob was baked in at precompile time (a
`const Ref(get(ENV …))` initializer), so it was ignored. Fix: `DeepDisp.__init__` re-reads it (commit bc439e54); with 20 GiB that one solve
goes to the parity / Path-B route (same DFT, round-off only).

**K6 on the real ICs (a_start): max 0.63 %** (tier 7; tier 2 0.32 %, others 0), gate 2 %, PASS. Φ_ext footprint ratio **0.493** (9 tiers: 0.874).

## 2. Step 2: the grid mass drift is the Float32 top-grid deposit

"Grid mass drift" = Σρ of the top grid relative to its a_start value (`run17.jl` `msum`). Only the particles' (and softened sub-points') CIC
deposit feeds it, and in exact arithmetic Σρ = Σm (no particle near the box edge: `bad` = 0). Test on the 8-tier ICs, same 16 steps:

| step | 1 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|
| Float32 atomics (`drift32`) | −2.12e-7 | −8.42e-7 | −1.70e-6 | −2.62e-6 | **−3.54e-6** |
| TOPDEP64 (production, first 16 steps) | +1.9e-10 | +1.2e-10 | +2.6e-10 | +4.2e-10 | **−1.4e-10** |

The Float32 drift is strictly monotonic (−2.2e-7 per step), and an aborted production start reproduced it to ~1e-9. So it is systematic, not
atomic-order noise: the smallest CIC contributions fall below half an ulp of the large Float32 cell sums and are lost. Extrapolated over the
504 steps it is ≈ −1e-4, at the K2 gate. **Fix** (`BlockAMR.TOPDEP64`): the particles are deposited in 2^20-particle chunks of the global index
into a Float32 partial grid. Each completed chunk is added into a Float64 accumulator, which is rounded once. No FP64 atomics. Chunks are
aligned to the global index and carried across calls, so streamed ≡ device-resident. Cost **+0.35 s on an 8.4 s step (+4 %)** →
**default on** (`BAM_TOPDEP64=0` restores the old deposit). The production run's log confirms it at run time: *"top-grid deposit: Float32 partial grids +
Float64 accumulation (BAM_TOPDEP64, chunk 1048576)"*. Whole run: **max |ΔM/M| = 2.6e-8** (gate 1e-4; P17b 1.09e-5). Tests:
`test_topdep64.jl` (per-cell error 1e2× below Float32 atomics, chunk-size checks) plus the subset BlockAMR suite (tiers, overlap, pstream,
topdep64; CPU + CUDA) **248/248**. The same precompile-time env bug affected `BAM_TOPDEP64`; the first production start therefore ran
Float32 and was stopped after 10 steps. Fixed in `BlockAMR.__init__`.
The deposit-only order test (`depmass18.jl`) was stopped: its single-threaded HDF5 read held the GPU lock with the card idle.

## 3. Step 3: the run

Settings as frozen. Streamed particles (2^22 × 3), finest cell 0.122 kpc/h (`P18_LSTAT_MAX=6`: tiers 0 and 1 on static level 6), NDYN 0,
NREF 512, dynamic frame, async movie tap, `numactl --cpunodebind=6 --interleave=all`, BLAS 4, every GPU job under
`flock /zpool/nvme/data/tabel_scratch/gpu.lock`, detached (`setsid`) with a signal-logging supervisor.

| | value |
|---|---|
| steps | **504** (L27: 398; the rho10 step rule takes dlna down to 4e-4 in the denser L28 core) |
| s/step (physics) | **9.0 median** (normal 8.6–9.6, regrid every 4th 15–17 s); mean incl. diagnostics 11.0 (segment b) |
| diagnostics | 45 % of the physics in segment a. A **false tracker bracket** (step 96, M_200m 1.4e4 M☉, dlnM/dlna 45) ran the tracker every step at 7.4 s/call. Now gated: `P17_BRACKET_MIN` = 3e5 M☉. |
| device | 39.8 GiB at the start, then **44.4 GiB (the cap) from z ≈ 22** → **OOM at step 249 (z = 19.0)** in the tracker's sortperm (1.6e8 selected particles) |
| restart | from the failure checkpoint at step 249, tracker RSEL 12 → 8 kpc/h (still > 3 R_200 at z = 15.5), bracket floor 3e5 M☉. The restart re-freezes the static tier mesh at the current positions (run17's restart semantics): level 6 has 184k blocks instead of 373k; finest cell unchanged, Φ_ext ratio 0.533; device 34.8 GiB to the end |
| GPU time, production | 1.57 h (segment a, incl. setup) + 1.50 h (segment b) = **3.07 GPU-h** |
| GPU time, session total | ≈ 7.7 GPU-h: IC 0.93 + failed IC attempts 2.38 + step 2 0.51 + aborted Float32 production start 0.3 + production 3.07 + tests 0.1 + deposit test 0.18 (held lock) |

## 4. Frozen criteria

| criterion | L28 | |
|---|---|---|
| K1 coarse (tier ≥ 1) within R_200 / 2 / 3 R_200, all 6 outputs + crossing | **0 / 0 / 0** everywhere; nearest coarse 27.5 (z = 30) → 3.31 R_200 (z = 15.5) | PASS |
| K2 partition / grid mass drift | exact / **2.6e-8** | PASS |
| K3 u range; Φ_ext ratio; non-finite | [0.2718, 0.7310]; 0.493 → 0.533 (after the restart); 0 | PASS |
| K4 <p′>/\|p_f\|; dynamic <g′>/\|g_f\| (table frame); max \|x_dyn − x_c\| | 9.7e-12; 1.2e-8 (1.36e-3); 1.1e-3 R_T | PASS |
| K5 change of CoM_V − x_dyn | ≤ 2.1e-9 R_T | PASS |
| K6 tier tiles at a_start | **0.63 %** max (tier 7) | PASS |
| K7 MG capped / reverted / dense fallbacks | 0 / 0 / 0 in every interval (1536 solves, 11.1 it/solve) | PASS |
| K8 outputs; crossing | all 7 written; **step 369** | PASS |

## 5. The halo across levels 25–28, and why level 28 is early

**Crossing (first M_200m ≥ 1e6 M☉, tracker):** L28 **z = 16.97, N_200 = 3.48e7** (analysis 3.477e7, R_200 2.113 kpc/h); L27 15.75 / 4.37e6;
L26 15.77 / 5.46e5; L25 15.70 / 6.79e4. N_200 per mass follows ×8 per level, but **level 28 crosses Δz ≈ 1.2 earlier**.

| z | 30 | 20 | 18 | 17 | crossing | 16 | 15.5 |
|---|---|---|---|---|---|---|---|
| M_200m L28 [M☉] | 4.04e4 | 3.38e5 | 8.04e5 | 9.94e5 | 1.004e6 (z 16.97) | 1.58e6 | 1.75e6 |
| M_200m L27 | 2.76e4 | 2.58e5 | 5.62e5 | 7.68e5 | 1.008e6 (z 15.75) | 9.49e5 | 1.18e6 |
| L28 members max \|q\|/R_L (p99.9) | 0.79 (0.77) | 1.28 (1.22) | 1.71 (1.63) | 1.81 (1.74) | 1.82 (1.75) | 2.00 (1.91) | 2.07 (1.98) = 0.80 R_f |
| L28 offset/R_200, 2K/\|W\|, c/a | 0.03, 1.55, 0.43 | 0.03, 1.55, 0.38 | 0.05, 1.39, 0.51 | 0.05, 1.35, 0.37 | 0.05, 1.35, 0.37 | 0.11, 1.30, 0.31 | 0.04, 1.34, 0.47 |

From z = 22 on, L28 is 30–45 % above L27 at fixed z. Levels 25–27 agreed to 1–3 %.

**Diagnosis (CPU checks during the run):**
1. **The inside ICs agree.** Tier-0 linear Lagrangian overdensity from the a_start radial displacements, δ_L(<0.5/1/2 R_L) = 0.21440 / 0.16010 /
   0.07842 at L28 vs 0.21434 / 0.16004 / 0.07837 at L27 (≤ 0.06 %). The mean velocities in those spheres agree to 3 digits (`ana/icshell.py`). The
   8-tier and 9-tier L28 ICs agree to 0.14 %.
2. **The external field does not.** The outside (far-field) transfer is low-pass filtered at **k_c = 0.5π·2^levelmin/L**
   (`p13b/lin13.jl:50`). levelmin 10 doubles it, 0.049 → 0.098 h/Mpc (outside σ8 key 0.156 → 0.331), so the level-28 table carries the
   64–128 h⁻¹Mpc band that levels 25–27 never had. Table multipoles at a_start (and at every D node), L28 / L27: l = 1 **1.5×**, l = 2 (tidal)
   **2.2–2.3×**, l = 3 4×. The frame acceleration differs ((35, −288, 47) vs (115, −273, −207)), and so does the FRAME (i) outside mean
   displacement.
3. Not the cause: the layout (2 above), the deposit (the drift is 1e-8), the restart (after z = 19; the excess is already present at z = 30/20),
   the matched force cell (0.122 kpc/h in all four).

**Conclusion.** Level 28 at levelmin 10 is not the same external realization as levels 25–27. The early crossing is attributed, provisionally,
to the doubled outside k_c (a 2.3× stronger tidal field and a different bulk flow), and the matched-z comparisons below are not convergence
tests. The decisive test is level-28 ICs with k_c pinned to 0.049 h/Mpc (or levels 25–27 re-run at levelmin 10): ≈ 1 h IC + ≈ 2.5 h run.
`write_tfs13` should take k_c as an explicit parameter.

**Profiles (`compare16.py`, common bins, `ana/cmp_L28_L27.*`):**
- **At matched mass (each run's crossing), M(<r) L28 vs L27 agrees within 10 % beyond 1.16 kpc/h (0.55 R_200), and ρ beyond 2.0 kpc/h
  (0.95 R_200).** Inside ~0.3 kpc/h L28 is denser than L27, by +17–19 % at 0.1–0.2 R_200 and ×1.9 at 0.05 R_200. That makes L28 resemble
  L26 more than L27 there (figure), but its halo is at a different epoch and environment.
- At matched z there is no r_10 % (the halos differ by 30–60 % in mass).
- The Power radius is ≤ 0.011 kpc/h (the first bin) at every output, far below the 0.122 kpc/h cell. No inner slope is claimed inside
  max(r_P, r_10 %, 2 cells).

**Figure:** `figs/profiles_Mcross_L28.jpg` (1080 px; PNG alongside), extended from `p17/figs/profiles.py` (`figs/profiles.py`). It shows
L25/L26/L26-finer/L27/L28 at each run's crossing, as ratios to L27.

**Substructure at fixed smoothing mass** (`subs18.py`, the subs17 method with subsamples, crossing snapshot, bound groups inside R_200):

| | smoothing mass | ≥ 60 / 200 / 500 / 1500 M☉ | largest |
|---|---|---|---|
| L28, 1/64 subsample, k = 32 | 59 M☉ | 5 / 1 / 0 / 0 | 229 M☉ |
| L27 (P17b, 1/8 subsample / k = 256) | 59 M☉ | 8 / 2 / 0 / 0 ; 7 / 1 / 0 / 0 | 209 ; 258 |
| L28, 1/512 subsample, k = 32 | 473 M☉ | 4 / 4 / 1 / 0 | 1005 M☉ |
| L25 / L26 (P16, P17b) | 473 M☉ | 6 / 6 / 4 / 0 ; 5 / 5 / 4 / 0 | 1389 ; 1020 |

The counts are consistent with levels 25–27 at the same smoothing mass. The full-sampling k = 32 census is not run at L28 (3.5e7 members);
it is not resolution-consistent anyway (P17b §7).

**Relaxation:** not relaxed at the crossing (offset 0.05 R_200, 2K/|W| 1.35, c/a 0.37), as at L25–L27.

## 6. Movie

`movie/p18_level28.mp4` (1920×1080 H.264, 5.7 MB, 19.8 s, 24 fps). Two stream segments (steps 1–249 and 250–504; the restart) are
concatenated, with segment b rendered at the final camera width so that the junction is continuous. Segment a's stream lost its last ~29 taps
(z ≈ 20.5 → 19.0) to the OOM. Poster at the crossing: `movie/p18_level28_poster.png` and **`p18_level28_poster.jpg`** (1280 px). Frames
inspected at z = 157, 21, 18.5, 17.8, 17.0, 15.5: filaments, infalling clumps, no tier seams or nested squares. A first rendering of segment b
restarted the zoom at the junction and washed out the colours; it was re-rendered.

## 7. Problems and open items

1. **Outside k_c tied to levelmin** (§5): level 28 is not comparable with levels 25–27 at fixed z until it is re-run with k_c pinned.
2. **Precompile-time env knobs** (`DEEPDISP_KA_FFT_GIB`, `BAM_TOPDEP64`): fixed in `__init__`. Other `const Ref(get(ENV…))` initializers
   should be audited.
3. **cuFFT work areas outside the pool**: the routing budget does not count them. The 8-tier level 27 needed `DEEPDISP_KA_FFT_GIB=20`;
   `prep17_fast.sh` does not set it yet.
4. **Device at the cap at level 28**: the grid (8-tier: 30 GiB incl. reserve) plus the tracker's full-selection sortperm. With RSEL 8 kpc/h and
   the bracket floor the restart ran at 34.8 GiB, but its static mesh was re-frozen. A from-scratch level-28 run should check headroom
   (`P15_RSEL`, `P17_BRACKET_MIN`).
5. `analyze16.py` FoF overflows scipy's int32 graph at L28 (> 2^31 links in the core). `analyze18.py` seeds the centre with a 1/8-subsample
   FoF.
6. The diagnostics were 45 % of the physics because of the false bracket. That is fixed for future runs, but this run paid ~0.5 GPU-h for it.

## 8. P18b: rerun with the deposit fix (a1ac17ee, a4c45e32), 2026-11-19

Same frozen criteria and ICs (`prep2`); amendment committed before the run. Single segment z = 200 -> 15.5, 409 steps, `run3/runL28b/`, tracker `P15_RSEL` = 8 kpc/h and `P17_BRACKET_MIN` = 3e5 M☉ from the start (no OOM; device at the 44.4 GiB pool cap from step 75, no failure). Wrappers `p18/prod18c.sh`, `run_ana18b.sh`, `trim18b.py`, `profiles18b.py`. Data: analysis `ana_b/`, movie `movie_b/`, figure `figs/profiles_Mcross_L28b.jpg`. Wall 6267 s loop (11.1 s/step mean, 9.4 median) + ~7 min setup = **~1.97 GPU-h** (0.15 h over the 1.8 budget; the run was not stopped because the crossing came at step 393 and the end 16 steps later).

**Crossing (first M_200m >= 1e6 M☉, tracker):**

| level | z | N_200 |
|---|---|---|
| L25 | 15.70 | 6.79e4 |
| L26 | 15.77 | 5.46e5 |
| L27 | 15.75 | 4.37e6 |
| **L28b (P18b)** | **15.72** | **3.49e7** (step 393, analysis 3.486e7, R_200 2.115 kpc/h) |
| L28 (P18, superseded) | 16.97 | 3.48e7 |

The early collapse is gone: L28b agrees with L27 to 0.1-1.5 % in M_200m at every output (z = 30: 2.733e4 vs 2.756e4; 20: 2.547e5 vs 2.583e5; 18: 5.40e5 vs 5.62e5 (-4 %); 17: 7.59e5 vs 7.68e5; 16: 9.39e5 vs 9.49e5; 15.5: 1.173e6 vs 1.175e6). So the P18 §5 diagnosis (outside k_c, levelmin) is superseded by the deposit bug; the level-28 ICs are consistent with levels 25-27.

**Criteria:** K1 **0 / 0 / 0** tier >= 1 particles within R_200 / 2 / 3 R_200 at all 6 outputs and the crossing (nearest coarse 32 R_200 at z = 30, 5.0 at the crossing, 4.6 at z = 15.5); K2 grid mass drift max **3.98e-8**; K3 u in [0.2827, 0.7164], Phi_ext ratio 0.494, 0 non-finite; K4/K5 CoM - x_c 1.1e-4 R_T (gate 0.02), |x_c(hz) - table| 3.5e-4; K6 0.63 % (as P18, same ICs); K7 0 capped / reverted / dense fallbacks in all 8 intervals; K8 outputs written, crossing at step 393. All PASS. Relaxation at the crossing: offset 0.043 R_200, 2K/|W| 1.32 (not relaxed, as L25-L27).

**Profiles at matched mass (`ana_b/cmp_L28b_L27.out`, common bins, 0.122 kpc/h cell in both):** rho within 10 % of L27 beyond r_10% = 0.57 kpc/h (0.27 R_200); M(<r) beyond 0.61 kpc/h (0.28 R_200). Inside, L28b is denser by +14 % (0.2 R_200), +22 % (0.1), +73 % (0.05 R_200); in M(<r) +21 / +63 / +66 %: the same sense as the L26 -> L27 trend (resolved inner cusp; compare the L25/L26 lines in the figure). At z = 16 r_10% = 2.0 kpc/h (0.97 R_200), at 15.5 0.35 kpc/h. Power radius 0.0108 kpc/h (first bin), far below the cell; no inner slope claimed. Figure `figs/profiles_Mcross_L28b.jpg` (1016 px) with L25-L27, P18 L28 (dotted) and L28b.

**Substructure at fixed smoothing mass** (`subs18.py`, crossing, bound groups in R_200, counts >= 60 / 200 / 500 / 1500 M☉): 59 M☉ (1/64 subsample, k = 32): 5 / 0 / 0 / 0, largest 142 M☉ (L27: 8/2/0/0 and 7/1/0/0, largest 209-258); 473 M☉ (1/512): 2 / 2 / 0 / 0, largest 488 M☉ (L25: 6/6/4/0, L26: 5/5/4/0). Somewhat fewer than levels 25-27 (and than P18's 4/4/1/0 at 473 M☉), small-number statistics of one halo (one group changes the count by 1); not resolved further here.

**Movie:** `movie_b/p18b.mp4` (1920x1080, 17.1 s, 410 frames, single segment, no junction) and `p18b_poster.jpg` (1280 px, z = 15.7, M_200m = 1.01e6 M☉). Poster and sampled frames show filaments and infalling clumps, no tier seams. Snapshots trimmed to 20 kpc/h as P18; `ckpt_latest.h5` kept.
