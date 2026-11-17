# P17: movie renderer fix, thin diagnostics, level-27 memory probe (and run)

Branch `blockamr-overlap` (worktree `~/Projects/Vespa.jl-overlap`). Scripts: `lib/ZoomLPT/scripts/p17/`. Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p17/`
(level-27 preparation `prep/`, level-26 diagnostics re-run `l26chk/`, renderer tests `rtest/`, movie products `movie/`); the re-rendered P16 movie is in
`p16/movie_v2/`. Order agreed with T. Abel: (1) renderer artefacts, (2) thin diagnostics, (3) level-27 memory probe, (4) level-27 run if it fits.

## 1. Movie renderer: the nested-square artefacts

**Symptom.** The P16 poster (z = 15.8) and the last ~2 s of the P15/P16 movies show concentric squares at the 0.25–2 kpc/h block scale around the
halo (`p17/movie/renderfix_before_p16_poster.jpg`; halo crop left half of `renderfix_halo_crop_before_after.jpg`).

**Cause (renderer, not the stream).** `render15.jl` composited the column as a Laplacian pyramid: `bilinear(S_g0) + Σ_l bilinear(D_l)`, with
`D_l = S_l − (2×2 mean)` the zero-mean detail of each finer subtree layer. Two things go wrong together:
1. The detail is defined against a *piecewise-constant* (2×2-mean) prolongation, but it is added on top of a *bilinear* prolongation of the coarser
   level. Around a peak, the bilinear base already carries the gradient inside each parent pixel and the 2×2 detail adds it a second time, with a
   step at every parent-pixel edge. Repeated over 2–3 levels this gives one square ring per parent pixel per level, nested around the peak.
   Rendering with smoothing switched off (`P15_SMOOTH=0`) still shows the squares (tested, `rtest/pyr_nosm`), so this is the primary cause.
2. Every level window was smoothed with σ = 0.6 d_0 (d_0 = the cell of level `P15_DLEV` = 4, 0.49 kpc/h) **before** its detail was taken. At the
   end of the zoom the level-5/6 details were therefore nearly zero and the image was essentially the bilinear interpolant of the level-4 grid
   (23 screen pixels per cell), whose iso-contours around the peak are squares. (`P15_DLEV=6` removes the blur but not the squares, `rtest/pyr_dlev6`.)

Not the cause: the asynchronous tap, the per-level clocks, or the stream contents (the player's exact nearest composite of the same records is
blocky but has no rings; the NGP layers are mass-exact).

**Fix (renderer; stream format unchanged, so `player.html` is unaffected).** `p17/render17.jl` (`P17_COMPOSITE=splat`, the default) never
interpolates a level pixel. Level pixels are mass elements, piecewise constant on their pixel, convolved with a Gaussian of that level's resolution:

    Σ = K_g0 * (S_g0 − f E_g0) + Σ_{g0<l≤p} [ K_l * (W_l S_l) − K_{l−1} * (W_l S_l) ]

* K_l: Gaussian σ_l = `P15_SIGMA` × dx_l (0.8 level pixels; fully adaptive: the dynamic levels refine on particle count, so dx_l follows the local
  interparticle spacing), computed as three box passes on a k-fold upsampled copy of the level window (upsampled cell ≤ 2 screen pixels), then
  sampled bilinearly on the screen (the sampled field is already smooth on that grid).
* The base holds ALL the mass of the column at the coarse kernel; each finer level only moves its own subtree material from kernel l−1 to kernel l
  (zero net mass), so there is no double counting and no gap.
* W_l = product of smooth tapers (0 at the edge of each level's footprint region, 1 after 4 level pixels). Without it, splitting the material
  sharply at a footprint edge leaves a ±ripple ring at every level boundary (visible at z = 200, where the field is smooth; first attempt,
  `rtest/s8b/f00001.jpg`); with the taper the hand-over is gradual (`rtest/s9/f00001.jpg`: a faint change of texture remains where finer particles
  begin, which is real).
* Depth gating (`g0`, `f`) as in P15/P16. The old composite stays available (`P17_COMPOSITE=pyramid`).

**Re-render of P16 (renderer-only, from the existing stream).** `mp4_17.sh` → `p16/movie_v2/p16_level26.mp4` (1920×1080, H.264, yuv420p, 408
frames, 24 fps, 5.0 MB), `p16_level26_poster.png` (z = 15.77, 577 KB) and `p16_level26_poster.jpg` (1280×720, 88 KB). Rendering the whole movie
takes ~1 min on 8 threads. Frames inspected at z = 200, 76, 31, 23, 20, 18.5, 17, 16.5, 16.3, 15.8 (crossing), 15.6, 15.5: filaments, the
infalling clumps and the halo's inner structure are visible; no nested squares, no tier seams, no blank or exploding frames.
Before/after pair: `p17/movie/renderfix_before_p16_poster.jpg`, `p17/movie/renderfix_after_p16_poster.jpg`, and the 600×500 halo crop side by side
`p17/movie/renderfix_halo_crop_before_after.jpg`.

No library code changed for the fix (the renderer is a script), so no library test was added for it.

## 2. Thin diagnostics (`p17/run17.jl`)

P16 run A spent 529 of 620 s of loop wall in diagnostics (physics, i.e. `hybrid_step!` + sync, 91 s): the halo tracker copied the ~3e6
particles within 12 kpc/h to the host and ran the shrinking sphere and the SO search there, every step once M_200m > 0.7e6 M☉; plus 9 full
and 29 tier-0 snapshots.

Changes (script-only; the physics, the step rule and the outputs' content are those of P16):
* **On-device tracker**: same algorithm as P15/P16 (seed = median of the Lagrangian core; selection within 12 kpc/h; volume-weighted shrinking
  sphere, frac 0.9, nmin 200; cumulative SO at 200 ρ̄_m beyond the first 200 particles; coarse census within R_200/2 R_200; nearest coarse),
  done with device `findall`/`mapreduce`/`sortperm`/`cumsum`; only scalars and the core seed (~6e5 positions) come back. Checked against the host
  algorithm on a synthetic halo: identical R_200, M_200, i_200 (synthetic 3e6-particle test, harness not kept). One-time kernel compilation (~16 s)
  is now done before the loop and reported separately.
* **Cadence**: every `P17_TRACK_EVERY` = 8 steps, plus an **adaptive bracket**: after each call the last two (ln a, ln M_200m) predict ln M at the
  next scheduled call; if that is within 3 % of ln 1e6 the tracker runs every step until the crossing is found, then returns to every 8th step.
  The core statistics that drive the step rule keep the P16 cadence (every 4th step, every step once M_200m > 0.7e6 M☉), so the step sequence is
  P16's.
* Tier-0 ("fine") snapshots off (unused by the analysis); snapshot HDF5 writes on a background thread (the device→host copy stays synchronous);
  checkpoints only if ≥ 100 steps since the last one (and at the end).

**Measured (level 26, P16 run A re-run with the thin tracker, `p17/l26chk/runA17`, no movie, 6 full outputs + the crossing):**

| | P16 A | P17 re-run |
|---|---|---|
| physics (hybrid_step! + sync) | 91 s | 100.5 s |
| tracker + core statistics | ≈ 480 s (every step late, host) | 10.4 s steady (58 tracker calls ≈ 0.1 s each + 185 core calls ≈ 26 ms) + 16 s one-time compile |
| snapshots | 9 full + 29 tier-0 | 6 full + crossing: 12.5 s (synchronous writes; now asynchronous) |
| checkpoints | every output + every 100 steps | 13.2 s (now thinned) |
| loop wall | 620 s | 162 s |
| **diagnostics / physics** | **≈ 580 %** | **10 % tracker+core; 23 % incl. the synchronous snapshot writes** (the run used synchronous writes; the background writes added afterwards remove most of the 12.5 s) |

Crossing located identically: P16 A step 388, z = 15.7718, M_200m = 1.0055e6, N_200 = 546 063; re-run step 388, z = 15.7717, M_200m = 1.0057e6,
N_200 = 546 149 (GPU reduction order). The bracket switched on at step 376 (M = 9.49e5) and tracked every step to the crossing; the per-step
growth near the crossing is ~0.6 % in M_200m, so the crossing is located to < 1 % in M_200m. All MG health counters zero, as in P16.
At level 27 the tracker scales with the ~8× larger selection (expect ~0.5 s per call, ~60 calls) against ~8× the physics, so the fraction
stays ≈ 5–10 %.

## 3. Level-27 preparation: STOPPED by T. Abel (no memory probe, no run)

**Scope changes during P17 (T. Abel, via the coordinator):** (i) task 4 (the level-27 run) dropped: the streaming work comes first and the
level-27 run becomes its acceptance test (separate worktree `~/Projects/Vespa.jl-stream`); (ii) then the level-27 IC preparation itself was
stopped (the coordinator killed `prep17_gpu.sh` / `prepare16.jl` during DeepDisp-inside), because the IC pipeline is being sped up first:
MUSIC writes 8 fields when only the density is read; the outside run resolves 27 levels of a field filtered at k_c = 0.05 h/Mpc; and DeepDisp is
CPU-bound with the GPU idle. A separate agent does that in a new worktree. **The memory probe was therefore not taken**; `run17.jl` carries the
probe (`P17_PROBE=k`: device inventory of every array reachable from the HybridZoom and the BlockAMR registries, per-particle vs other,
against CUDA.jl's pool used/reserved, plus `memory_report`) for whoever runs it on the new ICs.

What exists (kept on disk for the IC and streaming agents), `/zpool/nvme/data/tabel_scratch/deepzoom/p17/`:
* `prep_target.toml` (the P13c 3σ target, copy of P16's).
* Layout (`P16_LEVEL=27 layout16.jl`, all hard rules pass): R_f = 32.8247 kpc/h = 2.6003 R_L, J = 7 tiers (levels 27..21),
  r_out = 2.6 3.85 5.71 8.47 12.56 18.62 27.6 R_L, NB 192, h_top 7.8125 kpc/h, **1.2005e8 particles (tier 0: 8.144e7, 0.231 M☉)**; shell
  130 cells (≥ 17), coarse tile R_union/R_valid 0.158/0.540, Φ_ext 0.108/0.556. `prepare16.jl` re-derived R_T = r_τ = 27.60 R_L and passed
  the same checks (`prep/driver.log`); `prep/rtau_profile.csv`.
* **MUSIC2-deep outputs**: `prep/music_inside/` (128 GB) and `prep/music_outside/` (127 GB), 16 threads, one at a time: 2895 s + 2892 s
  (1 h 38 min wall), **peak host RSS 76 GB**; levels 9..27, finest patch 856³ in MUSIC's hybrid Poisson step (tiered sources: level 27 patch
  792³ → 8.28e7 cells inside R_f, level 26 600³ → 2.36e7). `music.done` written on success. Cached for the GPU stage by layout fingerprint
  (`music_*/layout.txt`).
* No `cache/src_in.jls`, no `table.h5`, no `ics.h5` (DeepDisp-inside never completed).
* Scripts: `lib/ZoomLPT/scripts/p17/prep17_music.sh`, `prep17_gpu.sh` (`P17_PREP_GIB` for the device limit), using `../p16/prepare16.jl`.

**A library bug found on the way (fixed, committed e42a8647):** the first GPU-stage attempt died after 45 min in DeepDisp-inside with
`DimensionMismatch: new dimensions (162, 1200, 1200) must be consistent with array length 233342208` in `StreamFFT` pass 2: the filter stage
reshaped a POOLED host buffer that an earlier call had allocated larger than the current c·P2·P3. Now it wraps exactly the first c·P2·P3
elements; regression test (filtered apply, engine reused with a smaller block) in `lib/StreamFFT/test/runtests.jl`, 56/56. This bug would hit
any DeepDisp whose level sizes shrink between calls on one engine (level 27 was the first to trigger it). The second attempt (with the fix)
had been running ~40 min, still in DeepDisp-inside, when it was stopped.

**Memory estimate (unchanged from P16 §9, not measured):** intrinsic per-particle device arrays in this configuration are px,py,pz, vx,vy,vz,
the compensated low parts cx,cy,cz, ax,ay,az, mass, the tier mass, the movie level byte and the tier-0 drive index ≈ 60–70 B/particle →
~8 GB for 1.2e8 particles, against P16's 313 B/particle measured with the CUDA.jl pool included (cached temporaries of N-length broadcasts,
deposits and the old host tracker). The probe in `run17.jl` is the measurement that decides; grid late ≈ 10–14 GiB (P16 §9).

## 4. GPU time
Level-26 diagnostics re-run 0.06 GPU-h (incl. one failed start: closure-capture compile error in the first device tracker, 2 min);
level-27 GPU stage 45 min (failed: StreamFFT bug) + ~40 min (stopped) ≈ 1.4 GPU-h; StreamFFT test ~1 min. **Total ≈ 1.5 GPU-h.**
CPU: MUSIC 1 h 38 min (16 threads), renderer tests and the P16 re-render (~1 min per full movie, 8 threads).

## 5. Problems and notes
1. The P15/P16 renderer's nested squares were a compositing error (bilinear base + piecewise-constant details), not the data; fixed in
   `render17.jl`; the P15 movie can be re-rendered the same way (`mp4_17.sh`) if wanted.
2. StreamFFT pooled-buffer reshape bug (fixed, tested).
3. First device-tracker version failed to compile (closures capturing reassigned variables are boxed, not isbits); fixed with explicit-argument
   helpers and checked against the host algorithm.
4. Level-27 preparation stopped by T. Abel (IC pipeline speed-up first); no probe, no run; MUSIC outputs kept.
