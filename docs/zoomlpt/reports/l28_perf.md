# Level-28 DM HybridZoom speed-up (branch `l29-run`, P20, 28 Nov 2026)

Physics unchanged. Same ICs (v2 copy of `prep2`), P18b settings, lean streamed store (65 GB pinned). Data and scripts: `deepzoom/p20/` (`run.sh`, `full.sh`, `chain*.sh`, per-run `*.out`, `timers_*.txt`, `r3nsys`/`r6nsys`/`r8nsys` nsys reports).

## 1. Profile (late checkpoint z = 15.5, 30 steps, lean store; baseline = l29-run HEAD)
Steady step 10.3 s, every 4th step (regrid) 17.8 s, mean 11.97 s; PCIe 87.0 H2D / 53.4 D2H GB per step (`P20_TIMERS=1`, per-pass bytes via `ps.stats[:<tag>_h2d]`, nsys over 3 steps).
- **GPU busy 95 %**: it was never PCIe bound. Kernel time per step: top-grid CIC deposit (`_cic_top_k!`, main + lattice hole) 4.5 s, per-level deposit (`_pdeposit_mm_k!`, 6 levels) 3.6 s, partial-grid flush 0.4 s, everything else (gather, kick, drift, MG) ~1.5 s. Cause: thousands of consecutive (Lagrangian-ordered) tier-0 particles hit the same cell, so the atomics serialise in L2.
- Regrid step = +7.5 s: six static-selection passes over the whole store (74 GB H2D, 6.6 s; this is the +17 % of the lean store) + host flags. All 6 regrids in a segment changed 0 blocks.
- Lattice-hole deposit (`ps_lathole`, q, 11.4 GB) is recomputed every step (dynamic-frame shift), 2.4 s.
- Pass A 43 GB H2D + 31 GB D2H, pass B 11 GB + 10.5 GB.
- Host: `core_state` (step rule, every 4 steps) 3.5 s per call = 0.9 s/step (sort of 3.7e7 doubles); 194 calls = 926 s of P18b's 6267 s (with the tracker).

## 2. Changes (23-step means, steps 411-433 of the z = 15.5 restart; each exact unless noted)
| step | change | s/step | H2D / D2H GB/step |
|---|---|---|---|
| 0 | baseline | 11.97 (10.3 steady, 17.8 regrid) | 87.0 / 53.4 |
| 1 | regrid skipped when provably a no-op (all flagged levels static must-refine, previous regrid changed no block); fused one-pass static deposit (one load of fx,fy,fz,mcls,rtier for all 6 levels: 74 → 12 GB, regrid 7.5 → 1.1 s when forced); no flush for frozen-position selections; dead pass-A write-back of `a` removed | 10.48 (steady) | 68.1 / 43.9 |
| 2 | run-aggregated CIC deposits (top grid + level; `BAM_DEPRUN`): consecutive particles summed in registers, one atomic set per cell change | 4.90 | same |
| 3 | pinned store on socket-local nodes (`--interleave=0-7` instead of `all`): duplex copy 23.6 → 41 GB/s | 4.61 | same |
| 4 | shared-memory staged (coalesced) deposit: top deposit 4.5 → 0.18 s, level deposit 3.6 → 0.53 s per step | 3.86 | same |
| 5 | threaded, type-stable `core_state` / tracker seed (quickselect, same order statistics): 3.5 → 0.65 s per call | **3.80** | **66.5 / 42.7** (full-run mean) |
Final: 3.15x. nsys after step 4: kernels 2.4 s/step; H2D engine busy 80 % (66 GB at 22.4 GB/s) = the new floor with this pass structure; chunk size 4M for the Float64 partial-grid flush gave nothing (3.83) and was dropped.

Not done / rejected: c (compensated drift) kept (drift per step ~ ulp(x); dropping it changes results); store already 74 B/particle (q, fx are the remaining recomputable fields, but they are not on the hot per-step path except q, 11 GB; closed form is not bit-identical); fusing pass B(n) with pass A(n+1) is not exact (the frame force g needs a global sum before the kick); S9 bins (item 5) not attempted (deposits are no longer the bottleneck, bins do not cut H2D).
**Adaptive regrid with cascade (item 4):** not ported. For the P18b configuration (`NDYN = 0`, `lstat = lmax = 6`) every flagged level is a must-refine level driven by the frozen selection, so the mesh is a fixed point after setup; the exact rule above replaces the cadence (live block counts identical to P18b at all 409 steps; 102 of 103 regrids skipped; refinement can never lag because the criterion cannot change). With dynamic levels (`NDYN > 0`) the fixed cadence stays; the gas-side trigger needs a device deposit of live positions (another full pass) and was not ported. The on-device tracker and diagnostics exist in `run17.jl` since P17.

## 3. Bug found: lattice-hole buffers leaked
Since the c_b-shift fix (e66b1f0f) `_ps_qdep!` runs every step and allocated fresh arrays whose `_TOP64BUF` accumulators stayed referenced: ~0.3 GB/step, OOM at step 70 (first full-run attempt, `l28full_oom`). Fixed (persistent buffers, `_PS_QBUF`). 24-step segments cannot see it.

## 4. Validation
- Segments (z = 15.5 -> 15.19, 24 steps) vs baseline: halo centre within 1.1e-8 box units (2e-5 kpc/h), R_200 and M_200 within 4e-6, N_200 within 3e-6 (150 of 4.9e7; the variants that differ only in Float32 summation order differ from each other by the same ±150, base-vs-base-with-timers differed by 3); per-step grid mass drift |dM| <= 2e-9 (baseline 4e-9); step-rule values identical to 5 digits.
- **Full run z = 200 -> 15.5** (`p20/full/l28full`, no movie taps), vs P18b: crossing z 15.7226 vs 15.7228 (step 393 both), N_200 3.4875e7 vs 3.4865e7 (+2.7e-4), M_200 1.0034e6 vs 1.0032e6, R_200 2.1153 vs 2.1151e-3 h^-1Mpc; M_200(z) at z = 30/20/18/17/16/15.5: -2.8e-4, -1.2e-4, +2.3e-4, +4.0e-4, +0.8e-4, +5.1e-4 (all 61 tracker calls: median 1.6e-4 at z < 25, max 1.5e-3; worst 1.1 % at z = 41 with N_200 ~ 1e5); centre within 0.008 kpc/h (0.07 cell); live blocks per step identical; dlna sequence identical; grid mass drift 5.95e-9 (P18b 3.98e-8, gate 1e-4); u range [0.2827, 0.7164]; coarse particles within R_200: 0; MG health: 0 capped / reverted / dense fallbacks.
- Differences vs P18b include the v2 IC rounding (3e-8, level29.md) and Float32 summation order; no bit-identity claimed for the deposits (atomic order was already arbitrary; `test_topdep64` per-cell accuracy still passes, and the per-cell sums are now more accurate).
- Tests (CPU): `test_overlap`, `test_pstream` (+ new P20 test: fused static deposit, A write-back skip and regrid skip == reference, dynamic-level policy never skips), `test_topdep64`, `test_particles` (run-aggregated vs per-particle level deposit to 1e-5), `test_pbins` (needs `BA.LEAN[] = false`: the lean store rejects S9 plans, as before this work). Full suite CPU: 1458 pass, 1 error (that same `test_pbins` lean-store limitation). Full suite CPU + CUDA (one process): 2776 pass, 2 errors (`test_pbins`, lean store, cpu + cuda; passes with `BA.LEAN[] = false`), 1 marginal fail: `TOPDEP64 all deposit paths conserve mass` total-mass gate 1e-9 read 1.1e-9 in this run (CPU-side test; passed 1e-9 in the CPU-only suite run and the earlier CPU runs; rounding of the final Float32 grid, not re-tuned).

## 5. Full run, P18b vs P20
| | P18b | P20 |
|---|---|---|
| loop wall | 6267 s (incl. movie taps 242 s) | **2943 s** |
| physics (hybrid_step!) | 4535 s (11.1 s/step) | 1855 s (4.5 s/step) |
| diagnostics (tracker + core + snapshots) | 1240 s | 640 s |
| checkpoints (5) | 212 s | 229 s |
| PCIe per step | 94.8 / 53.0 GB | 66.5 / 42.7 GB |
| GPU-h (setup + loop) | 1.97 | **0.9** (setup 3 min) |
Early steps (z > 70) cost 4.8 s, late steps 3.7-4.4 s.

## 6. GPU budget
About 4.7 GPU-h of 5 (profiling/benchmark segments ~3.4 h, full run 0.9 h, CUDA suite ~0.4 h).

## Merge into `blockamr-stream` (gas runs): speed check
`l29-run` (lean store, run-aggregated CIC deposits `BAM_DEPRUN=32` default, regrid no-op skip, threaded `core_state`, hole-buffer leak fix) merged into `blockamr-stream` without conflicts; the gas driver `run_gas.jl` takes the aggregated deposits by default (resident particles; the lean store is for streamed particles only). Suites after the merge: BlockAMR 2806/2806 (CPU + CUDA), ZoomLPT 1301/1301, ChemistryKernels 1267/1267.
Gas restart from `n2/ckpt_z22.jls` (J32, JRAD 45, baryon frame, adaptive regrid, level-step parent-first), 40 steps (269 -> 309), pre-merge tree vs merged tree, same GPU/node: wall 262.9 s vs 262.5 s (mean 5.742 vs 5.721 s/step; hydro 230 s vs 229 s). **No gas-step speedup**: the step is gas-hydro dominated (230 of 263 s), the particle deposit is a few percent; the l28/l29 gains apply to the DM-only deep-zoom runs. Physics unchanged (dM, Eth identical to 4 digits).
