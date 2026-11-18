# P18: BlockAMR smoke run on the level-28 ICs (streamed particles), memory, s/step, projection

Branch `blockamr-stream` (commits 87821e76, f02dad31 + the IC_fast4 §11–12 fixes). ICs `deepzoom/p18/prep/` (IC_fast4 §4: 826,804,027 particles,
9 tiers, levelmin 10, tier 0 = 6.570e8 at 0.029 M☉, NB 112, h_top 15.625 kpc/h, table valid to z = 14). Runs `deepzoom/p18/run/`:
`probe28/` (memory probe, 3 steps), `smoke28/` (12 steps through the production loop), logs in `deepzoom/p18/logs/`. Script
`lib/ZoomLPT/scripts/p17/run17.jl` / `run17.sh` (P17b) with the P18 options below. `numactl --cpunodebind=6 --interleave=all`, `julia -t 16`,
OPENBLAS 4, FFTW 1, `JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB`, `P17_PSTREAM=4194304,3` (streamed particles, ADR-0009 S7).

## 1. Configuration: the P16 A / P17b finest cell at level 28

At level 28 the tier-0 interparticle spacing is 0.061 kpc/h = static level 8 of the hierarchy (h_top / 2⁸). The matched force resolution of P16 A
and P17b (0.122 kpc/h) is level 7: **`P18_LSTAT_MAX=7`** caps the static tier levels at 7 (`d_tier` clamped to h_top/2⁷), so tiers 0 and 1 both
refine to level 7 (tier 1 = 0.231 M☉ = P17b's tier 0, on the same 0.122 kpc/h cell); NDYN = 0; **NREF = 4096** tier-0 masses per cell
(dthresh = 4096/8⁷ = 1.95e-3, the physical threshold of P16 A, B and P17b). Frozen-criteria style of P17b (K2 mass, K3 containment, K4 frame,
K6 tiles, K7 MG health); K1 (contamination) is trivially satisfied at z ≈ 200.

## 2. Memory probe (3 steps at z = 200, `probe28/`)

| | level 28 (this) | P17b level 27, streamed |
|---|---|---|
| particles | 8.268e8 | 1.226e8 |
| read table + ics (93 GB) | 57 s | – |
| setup (HybridZoom, tiers, tier refinement, lattice hole, 8 regrids, frame) | **473 s** (first attempt: > 12 min inside the first regrid, killed; §5) | 515 s |
| S6 check (tier_refine_violations, host) | 171 s | 22 s |
| s/step, steps 2–3 (step 1) | **8.85, 8.90 (21.8)** | 1.10 (6.2) |
| live blocks per level 0…7 | 2744, 888, 1368, 2570, 6997, 24073, 90957, **326407** | 13824 … 126741 (level 6) |
| grid (`memory_report`) | **22.2 GB** (level 7: 15.3 GB) | 10.7 GiB |
| device: pool used / reserved; device total | 34.2 / 36.7 GiB; 37.2 GiB of 44.4 | 15.5 / 28.4; 28.7 GiB |
| of which the run script's O(N_part) tracker arrays (VDEV, TDEV, t0dev, coredev) | 6.6 GB (removed for streamed runs, §5) | 0.9 GB |
| device tile sets (K = 3 × 2²² particles) | 0.6 GiB | 0.6 GiB |
| pinned host (particle stores incl. the static selections) | **136.4 GiB = 177 B/particle** | 17.0 GiB = 149 B/particle |
| host RSS after the steps / peak (VmHWM) | 337 GB / **390 GB** | – |

Level 7 has 2.6× P17b's level-6 blocks: the cap puts tier 1 (out to r_out[1] = 44.1 kpc/h) on level 7 together with tier 0 (32.8 kpc/h),
(44.1/32.8)³ = 2.4× the volume. The grid fits on the device with room: **streamed particles alone suffice at the matched cell**; no grid level
streams (`stream_plan(42 GiB)`: fits, grid 23.7 GiB incl. reserve).

Identities at a_start: <p′>/|p_f| = 5.3e-12 (K4 gate 1e-9), <g′>/|g_f| = 9.6e-4 table frame, **2.4e-8 dynamic frame** (gate 4e-3).
Φ_ext footprint: R_union 0.472 / R_valid 0.540 h⁻¹Mpc, **ratio 0.874** (K3 < 1; P17b 0.464: close to the limit at this layout).

## 3. K6 fails for the two outermost tiers (a layout finding, not caused by the cap)

S6 at a_start, tier-j particles in tiles finer than l_j: tiers 0–6 ≤ 0.4 % (tier 2: 0.41 %), **tier 7: 21.8 %, tier 8: 92.5 %** (gate 2 %).
Tier 8 lives in [0.259, 0.348] h⁻¹Mpc (l_j = 0), tier 7 in [0.193, 0.259] (l_j = 1). At NB 112 a level-1 block is 8 × 7.8 = 62.5 kpc/h, the
policy dilates by `nbuf = 2` blocks, and the tier-7 rim trim margin is `marg_fac (B/2 − 1 + nbuf) h₁` = 3 · 5 · 7.8 = 117 kpc/h — wider than the
whole tier-7 shell (66 kpc/h), so level 1 is driven by tiers ≤ 6 and its tiles + dilation reach r ≈ 0.47 h⁻¹Mpc: all of tier 7 and almost all of
tier 8 (4.9e5 M☉ particles, 15.6 kpc/h spacing) sit in 7.8 kpc/h cells. The P10c shell rule (`tier_shell_check`) only tests the finest level's
cells; the 9-tier levelmin-10 layout satisfies it but not the coarse tiles. Consequence: shot-noise-resolved forces of the most massive tiers
at > 15 R_L from the target (> 100 R_200 at z = 15.5) — far from the halo, but a criteria failure by P17b's K6. Options (not applied, a
layout / policy decision): `nbuf = 1` on levels ≤ 2, a per-level trim margin `marg_fac · nbuf · h_l` without the B/2 term, or a K6 exemption
for l_j ≤ 1 tiers declared in the frozen criteria. The uncapped run (static level 8) has the same coarse levels, hence the same K6 result.

## 4. Smoke run: 12 steps through the production loop (`smoke28/`, z = 200 → 157.1)

Same configuration, `run17.sh … 0 4096 smoke28 - 12` (dynamic frame, P13c step rule, tracker every 8 steps, no movie, no outputs before z = 30).

| | value | criterion (P17b style) |
|---|---|---|
| wall to the first step (read 54 s, setup 471 s, S6 check 169 s, core / C5 / tracker compile ≈ 90 s) | 13.7 min | – |
| s/step: normal steps / regrid steps (every 4th) / step 1 | **8.86–9.05 / 17.1 / 21.2** (mean 11.35, median 9.00) | – |
| particle-stream traffic per step (loop) | **H2D 80.4 GB, D2H 50.4 GB** (97 / 61 B per particle, 46 passes in 12 steps) | – |
| device after the run (total used, incl. pool reserve) | **34.6 GiB** of 44.4 (no O(N_part) script arrays; tracker uploads only its selection, 3.8e7 particles) | ≤ 44 GiB |
| host RSS / pinned | 337 GB / 146.5 GB (VmHWM 390 GB in the probe) | ≤ 1.4 TB |
| MG health (91 block-sparse solves, 16.1 it/solve, 13 per level 1–7) | **0 capped, 0 reverted, 0 entry exits, 0 dense fallbacks** | K7 pass |
| grid mass drift max \|M/M0 − 1\| | **7.85e-6** | K2 pass (gate 1e-4), see the risk below |
| u range, non-finite; Φ_ext footprint ratio | [0.3066, 0.6928], 0; 0.874 | K3 pass |
| <p′>/\|p_f\|; dynamic <g′>/\|g_f\|; \|x_dyn − x_c(table)\| | 5.3e-12; 1.2e-8; 1.13e-5 R_T | K4 pass |
| C5 constant offset \|CoM_V − x_frame\| at a_start | 3.96e-4 R_T (reported) | – |
| tier tiles at the end (K6) | tiers 0–6 ≤ 1.1 %, **tier 7 22.8 %, tier 8 92.5 %** | K6 **fails** (§3) |
| contamination | trivially none (no halo at z ≈ 160: tracker R_200 = NaN, 3.8e7 particles in the selection) | K1 n/a |
| diagnostics: tracker 3.7 s/call (host selection over 8.3e8 + upload), core 2.9 s/call | 19.2 s = 14 % of the physics | – |

**The grid mass drift is the risk for the full run.** It is already 5× P17b's value at z = 30 (1.5e-6) after 12 steps; P17b ended at 1.09e-5,
27× P16 A, and attributed it tentatively to the Float32 top-grid deposit (P17b §10.3). At level 28 the tier-0 mass (6.6e8 particles) lands in
~70 top-grid cells (R_f spans ~4 top cells), i.e. ~1e7 Float32 atomic additions per cell, 8× P17b's: the summation error of those cells, which
changes as the particles move, is the plausible source. If it grows with the step count as at level 27, the gate (1e-4) is reached before
z = 15.5. Not investigated further here (a short run with `mass` logged per step and a Float64 / compensated top-grid deposit would decide).

## 5. What blocked or would have blocked, and what was fixed

1. **Setup boxing (fixed, 87821e76):** `_ps_set_tier_refinement!` gathered the frozen static selections from the `Dict{Symbol,Any}` host store
   with one boxed value per element, single-threaded: the first attempt was still inside the first `tier_regrid!` after 12 min (profile peek:
   `jl_new_bits` under `g` at particle_stream.jl:441; projected ~40 min of GPU-held setup). Function barriers + order-preserving threaded
   find / trim / gather: each regrid 21–43 s, setup 473 s. Bit-identical selections (BlockAMR subset 129/129 incl. streamed ≡ device).
2. **Device: the run script, not the library (fixed, f02dad31):** with streamed particles `run17.jl` still kept VDEV/TDEV/t0dev/coredev on the
   device (6.6 GB) and the tracker uploaded all positions per call (9.9 GB): 34.2 + 9.9 > 44 GiB at the first tracker call. Now host-side
   selection; the run sits at 34.6 GiB including the pool's reserve.
3. **Static-level particle cache (fixed, 87821e76; the P17b ~15 GiB item):** in `:device` mode the frozen selections now hold positions + mass
   (4 of 7 arrays). With streamed particles they were already pinned-host stores (positions + mass), so this does not change level 28's device
   numbers; it is the `:device`-mode saving (~6 GiB at level 27).
4. **Grid levels on the device: no blocker at the matched cell.** The grid (22.2 GB) fits next to the streamed particles; no grid level streams.
5. **Shared GPU (process, not code):** the PANPHASIA agent's level-28 GPU stage started twice while my run was in its first minute (reading the
   ICs / precompiling, no CUDA context yet, so `nvidia-smi` showed an idle card); one of my runs died with an OOM, the other I stopped.
   `run17.jl` now creates its CUDA context before the IC read.

## 6. Projection: the full run z = 200 → 15.5 at the matched 0.122 kpc/h cell

Steps: P16 A 407, P17b 398 with the same step rule → **~400 steps**. Time per step: normal 9.0 s, regrid 17.1 s at z = 200; P17b's normal steps
grew 1.10 → 1.2 s and its regrid steps stayed ≈ 2.1 s with a static hierarchy (NDYN = 0: no block growth at level 27; the same here) →
~9.8 / ~18.5 s late, **≈ 12 s/step averaged over the regrid cycle → ≈ 80 min of physics**. Diagnostics: ~50 tracker calls × 3.7 s, ~100 core
calls × 2.9 s, 7 snapshots (P17b 35 s at 1.2e8 → ≈ 4 min), 4 checkpoints, reports ≈ 15 min. Setup 14 min. **Total ≈ 1.8–1.9 GPU-h** (P17b
0.39 h); device ≈ 35 GiB flat; host ≈ 340–400 GB + snapshot transients; disk ≈ 7 × 40 GB snapshots + checkpoints ≈ 450 GB before trimming.
The step is transfer-bound: 131 GB of particle traffic per step ≈ 5.5–6.5 s at the measured 20–25 GB/s copy-engine rates, partly hidden.
Levers not taken: caching the static levels' flags (the topology never changes with NDYN = 0: the regrid step's +8 s re-deposit of the static
selections, ≈ 2 s/step averaged, −18 %), and `--preferred=6` for the pinned stores (interleaved pinned pages cross the inter-socket link;
at 390 GB peak the swap storm of IC_fast4 §3 should not recur, but this was not measured).

**One level finer (static level 8 = 0.061 kpc/h, the tier-0 spacing; NREF 32768):** not run. Level 8 would cover the tier-0 sphere at 2× finer
cells: ≈ 8 × P17b's level-6 count ≈ 1.0e6 blocks × 46.7 KB/block (level 7 here: 15.26 GB / 326.4k) ≈ **47 GB for level 8 alone**, ≈ 69 GB of
grid: it does not fit the 44 GiB card. It would need level 8 streamed **together with** streamed particles, which ADR-0009 S7 does not support
(`_stream_deposit_ps!`: *"streamed particles deposited into a streamed grid level are not supported yet"*, restriction 1: needs the particle sort
on the host store so that a grid chunk's particles are one range); resident particles are impossible (73 B/particle = 60 GB). Also the
~8× step cost of a 1e6-block finest level (S7 (b) streamed-level costs) makes it a multi-GPU-hour run.

## 7. GPU time (this session) and problems

GPU ≈ 1.4 h in total: suites and race work ≈ 0.5 h (IC_fast4 §11–12), probe ≈ 0.25 h + the killed first attempt 0.27 h, smoke 0.32 h + the two
shared-GPU aborts 0.1 h. Problems: the K6 failure of the outer two tiers (§3, a layout decision); the mass-drift trend (§4); the shared GPU (§5.5);
the S6 check (`tier_refine_violations`) takes 170 s on the host at 8.3e8 particles (GPU idle; reported, not optimised).
