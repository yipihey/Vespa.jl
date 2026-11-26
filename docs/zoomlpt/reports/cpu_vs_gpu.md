# CPU (64 cores) vs GPU (A6000): n2 first-star gas run

Same driver (`lib/ZoomLPT/scripts/gas/run_gas.jl`, new `GAS_BACKEND=cpu|cuda`, `GAS_TIMERS=1`), same n2 configuration (`bench_run.sh`; baryon frame, B=8, NREF 32, regrid every step, per-level steps, full_f32 chemistry with HD, Float32), restarted from checkpoints, 6-7 timed steps after a JIT warm-up step. GPU: A6000 under `gpu.lock`, node 6, 8 Julia threads. CPU: KernelAbstractions CPU backend, `julia -t 64`, numactl nodes 2,3,4,9,10,11,12,13 (interleaved; other users' load on those nodes ~0 before the run), OPENBLAS 2 threads, FFTW 1 thread/plan.
Checkpoints: **collapse** = n2 final (z = 21.547, n_H,max 1.5e6, 19 levels, 75 k blocks); **early** = z = 40 (step 165, 6 levels, 32.9 k blocks; generated for this test by `n2_run.sh`-config run `n2e40`, 0.23 GPU-h).

## Result: `gaszoom_step!` (the physics step), seconds per step

| | GPU | CPU-64 | CPU/GPU |
|---|---|---|---|
| collapse (75 k blocks) | 2.42 | 44.7 | **18.4x** |
| early z=40 (33 k blocks) | 1.62 | 28.2 | **17.4x** |

Per phase, collapse (s/step: GPU / CPU / ratio); early in brackets (ratio):

| phase | GPU | CPU | ratio |
|---|---|---|---|
| hydro (RK2 W-cycle, ghosts, reflux) | 0.67 | 9.0 | 13 (13) |
| gravity: level MG solves + top solve | 0.43 | 15.6 | 37 (29) |
| particle deposit (top, levels, hole) | 0.25 | 11.5 | 47 (62) |
| particle gather/kick/drift/frame | 0.06 | 0.9 | 14 (24) |
| chemistry | 0.06 | 2.4 | 40 (58) |
| regrid (tables, flag, rebuild, compact) | 0.79 | 3.3 | **4.2 (3.8)** |
| untimed rest | 0.17 | 2.0 | |

(Timers are sync-accurate per phase; they are the new `:hydro`/`gz_*` timers in `stepping.jl`/`zoom_gas.jl` for the RK2 path, uncommitted lib edits. The earlier n2 production run, no timers, had 3.4-3.7 s/step on the GPU at collapse.)

## Outside the physics step (host-bound, no GPU benefit)

* Periodic host diagnostics (`gas_diag`, `core_conc`, `gas_profile`, `vprof`; every `GAS_DIAGN`=20 steps): **one print = 66 s (early) to 90 s (collapse) on the GPU run, 105 s on the CPU run**: same cost on both. At the production cadence this is 3-4.5 s/step amortised, i.e. as large as, or larger than, the GPU physics step.
* Jeans limiter `jeans_update!` (every step while n_H > 30): 1.2 s/step on GPU (8.3 s / 7 steps), 1.2 s on CPU.
* Total measured wall per step including one diagnostic print in the window: GPU 18.5 / 12.9 s, CPU 64 / 43 s (ratio only 3.5x / 3.4x) - dominated by the diagnostics, not the solver.

## Correctness
CPU and GPU end states (`compare_ckpt_tol.jl`) have identical block sets on all 19 levels, identical step and a (1e-11), rms relative differences per field 1e-8..1e-5 (D, S, Tau, Ge, phi, particles), max ~1e-3..1e-2 in individual cells of Ge/Tau at the deepest levels (Float32 reassociation + atomic order, chemistry amplification). Same physics.

## Energy / cost (assumed, not measured)
A6000 ~300 W + ~100 W for the 8 host threads = ~0.4 kW; 64 EPYC cores ~0.3 kW. Collapse: GPU ~1.0 kJ/step vs CPU ~13 kJ/step, i.e. ~13x less energy on the GPU. A 64-core slice of the machine is taken for 18x longer.

## Is the GPU worth it? Where to optimise
Yes for the solver (~18x, 30-60x on deposit/chemistry/MG). The GPU wall is now limited by host-side work:
1. **Host diagnostics** (above): 3-4.5 s/step amortised. Cheapest big win: raise `GAS_DIAGN` to 100 and `GAS_DIAGX`; or move `gas_profile`/`core_conc`/`gas_diag` reductions on-device (the on-device-reduction trick of the CICASS run).
2. **Regrid** (0.8 s of 2.4 s at collapse, 0.75 of 1.6 early; only 4x faster than CPU): table rebuild (`rg_tables` is 30 % of the early step) and flagging are host-side; regrid every step (`GAS_REGRID=1`) is the cause - a cadence of 2 (with the jeans-driven growth safeguard) or incremental table updates would cut ~25 %.
3. **Jeans limiter** host pass (1.2 s/step in collapse): put the contour/mass sums on device.
4. Hydro is the least GPU-friendly device phase (13x, not 40x): block-based W-cycle with many small deep levels (~350 blocks per level 9-18) under-fills the card; the fixed launch cost per level substep dominates there. Batching the deep levels in one launch is the lever.
Limits of this test: 6-7 steps each (no long-run trend), one CPU node placement, GPU timers perturb overlap slightly. Data/logs: `deepzoom/gas/deep/n2/bench/` (`gpu_*.out`, `cpu_*.out`, `compare_*.txt`). GPU used ~0.5 GPU-h in total (0.23 for the z=40 checkpoint, 0.27 benchmark incl. one discarded run without hydro timers).

---
# Follow-up (24 Nov, GPU): device diagnostics / limiter + adaptive regrid trigger

Code: `lib/ZoomLPT/scripts/gas/diag_fast.jl` (new; old host versions kept as `*_ref`, `GAS_DIAGOLD=1`, `GAS_DIAGCHECK=1` compares), `run_gas.jl`; `lib/BlockAMR/src/zoom_gas.jl` (`RegridTrigger`, `set_adaptive_regrid!`), `regrid.jl` (`grow_only`, `BAM_RGSTAT`), `zoom_tiers.jl`. Driver switches: `GAS_RGMODE=adaptive` (default `every` = old), `GAS_RGMARGIN` (check margin, 0.05), `GAS_RGBUILD` (build margin, 0.25), `GAS_RGGROWTH` (2.0), `GAS_RGMAXINT` (16), `GAS_RGVERIFY=1` (strict violation count at every step start, must be 0), `GAS_RGFULL` (grow-only regrids between full ones; off).

## 1. Diagnostics and Jeans limiter (device selection + gather, typed host loops)
Whole-level host copies are replaced by: device mask (leaf & interior & rho>floor) + `findall` + gather of the selected cells; sphere diagnostics visit only the blocks that intersect the sphere; the per-cell host arithmetic is a type-stable threaded kernel (the old loops ran on untyped globals, ~1 us/cell). Same cells, same order, same host formulas, so results are identical (`DIAGCHECK`, n2 collapse snapshot step 364, 2.19 M dense cells, and z=22 snapshot):

| piece | old | new | check |
|---|---|---|---|
| limiter cell list (`dense_cells`) | 5.0 s | 0.12 s | identical arrays; nH_ff, M(>), M_J, T_w, nH_max identical to 9 digits (both snapshots) |
| `gas_diag` (levels.csv rows, cmax_out) | 5.9 s | 0.15 s | identical |
| `core_conc` | 13.4 s | 0.07 s | rel diff 3e-14 (sum order) |
| `gas_profile` | 66 s | 0.47 s | identical |
| `vprof` | 0.40 s | 0.05 s | identical |

One periodic print: ~86 s -> ~1 s at collapse. Limiter: 3.5 s/step (HOSTDIAG, in-run, old) -> 0.18 s/step incl. the contour (was 1.2 s/step in the first benchmark at fewer cells); the 0.12 s cell list is the floor with host binning; a device histogram would be the next step. dt is unchanged (same nH_ff).

## 2. Adaptive regrid
Trigger (`_regrid_due!`): regrid when (first), (d) `maxint` steps, (b) max gas density on any level > 2x the value at the last regrid, or (a/c) the REGRID'S OWN criterion flags (`_criterion_flags`: gas density, DM / tier / must-refine presence, gas Jeans lambda_J/dx < N_J) with every threshold tightened by (1+margin) flag any LEAF cell (not covered by a finer level) on a refinable level inside the zoom spheres. The check is the flag kernel + coverage mask (device, one count per level to host). The regrid builds with thresholds tightened by (1+build_margin), so a regrid is only needed again after the fields grew by (1+build)/(1+margin) = 1.19x. Guarantee: with margin >= 0 the criteria hold on the mesh every step starts with (same guarantee as regrid-every-step). After 3 consecutive criteria regrids the check itself is skipped 3 of 4 steps (backoff, still conservative).
Cost: check 0.1-0.2 s; skipped regrid saves ~0.8-2.4 s (table rebuild of the 4 large levels L5-L8 dominates: 50 % of a step at z=22).
Findings: near collapse a strict (margin 0) check fires every step (2-17 flagged cells per step), so only the build margin makes regrids rarer; the DM/tier levels L5-L8 change by 20-500 blocks every regrid (adds from the particle-following mesh), so grow-only regrids (kept as an option, `GAS_RGFULL`) save almost nothing. Incremental table updates were NOT done.

## 3. Validation (restart from the n2 checkpoints, A6000, same config as bench_run.sh, GAS_DIAGN=20; `bench/val_*`)
Late phase: `n2/ckpt_z22.jls` (z=22, step 269, n_H,max ~ 1e2) to n_H,max = 1e6 (per-step probe stop).

| | old (every-step regrid, old diag) | new (adaptive, new diag, strict verify on) |
|---|---|---|
| steps | 89 | 98 |
| regrids | 89 | 40 (reasons: 35 criteria, 4 growth, 1 first; 58 steps none) |
| wall / step (incl. diagnostics, limiter, 4 snapshots) | 12.6 s | 8.2 s (verify costs ~0.15 s/step of this) |
| gaszoom_step mean | 4.9 s | 4.7 s (incl. checks 0.4 s/step and 25 % more blocks: 80 k vs 64 k) |
| limiter / periodic diagnostics, cumulative | 250 s / 102 s (to step 340) | 18 s / 18 s |
| collapse z at n_H,max = 1e6 | 21.551 | 21.570 (production n2: 21.547, n2t: 21.44) |
| core at the last print | n_H 9e7 (rho 9.5e7): T 597 K, xH2 1.9e-3, L17 | rho 3.4e8: T 571 K, xH2 2.1e-3, L18 (production n2 rho 2.5e8: T 562, xH2 2.1e-3) |

Strict violation count at the start of every step (flagged leaf cells with the exact thresholds, `RGVERIFY ... :post`): 0 in all 98 steps. End-of-step min lambda_J/dx on levels < Lcap in the last print: 3.9 (new) vs 2.1 (old) (both post-hydro; not the guarantee metric).
Early segment: `n2e40/ckpt.jls` (z=40, step 165) 50 steps: old wall 373 s (diag 175 s, steps 3.80 s), new 256 s (diag 30 s, steps 4.33 s incl. checks): regrids 50 -> 39, i.e. little gain in the particle-following phase; 5 steps showed 1-6 residual flagged leaf cells right after a regrid (not investigated: the check keeps blocks the regrid's zoom-sphere/nesting filter legitimately drops, so it is conservative there; they cost an extra regrid, not a violated mesh).
The clump (DM) was not compared; trajectories differ at the 1e-3 level in a (the finer anticipatory mesh collapses slightly earlier), inside the spread of the existing runs.

## Open / next
* The 4 snapshot writes (`write_snapshot`, host loops over all leaf cells) are now the largest unaccounted host cost (~300 s of the late runs in both modes) - same fix pattern as above.
* Build margin 0.25 costs 25 % more blocks; 0.10-0.15 probably better (untested, GPU budget).
* Incremental `build_level_tables!` for large mostly-unchanged levels would remove the remaining regrid cost.

## Tests
BlockAMR suite (CPU + CUDA, once): all pass except `test_pstream.jl:204` ("particles born in host memory", d = 1.5e-3 > 1e-5, cpu and cuda), which fails identically on the untouched baseline (checked with the source diff reverted, CPU) - pre-existing, not touched. New test `grow_only regrid never removes blocks, margin policy is a superset` (test_regrid.jl) passes on both backends.

---
# Follow-up (25 Nov, GPU): regrid lag guarantee, test_pstream fix, snapshot off the critical path

## 1. Regrid guarantee (the 1-6 flagged cells right after a regrid)
Diagnostic `GAS_RGWHERE=1` (with `GAS_RGVERIFY=1`) prints every violating cell with the regrid's own filters. Early segment (z = 40 checkpoint, steps 165-205, A6000), `bench/where_ad.out`:
* All 11 violating cells (steps 181, 182, 192, 193, 199) sit on **L5, 0.037-0.043 box from the zoom centre vs a keep radius 0.125** (sphere 1 inside, no sphere 2, Lcap = lmax = 18): NOT the zoom-sphere edge, NOT the level cap, NOT nesting/buffer, NOT the Jeans region, NOT the DM criterion as such. In every case the block holding the cell was **born in that very regrid** (`born=true`).
* Cause: **cascade lag**. A regrid derives level l+1 only from the cells flagged on the mesh it started from; a block it creates cannot be flagged (-> level l+2 children) until it exists, so one regrid advances one level at the front. It is a property of `regrid!`, not of the trigger: the old every-step regrid (`GAS_RGMAXINT=1 GAS_RGBUILD=0`, no cascade closure, `bench/where_ev.out`) shows it too: 5 of 40 steps, 3-14 flagged cells (steps 186, 198, 200, 201, 202), also all on freshly created blocks. In the old driver the lag simply went unmeasured (verify runs only with the trigger) and was repaired one step later by the next regrid.
Fix (trigger path, physics unchanged): after each regrid the trigger's own check (margin) is repeated and the regrid re-run (build margin) until it passes (`_regrid_cascade!`, <= Lcap rounds, stops early if a round changes no block). The check now excludes legitimately unrefinable cells **exactly**: a flagged cell counts only if the child block holding it (octant of its block) survives the regrid's depth-shrunk zoom-sphere 1/2 filter (`_zoom_octant_mask`, same arithmetic as `regrid!`; the former slot mask was conservative and could chase dropped blocks) and the `newlev_delay` gate is open; the level cap (`lmax`/`Lcap`) is excluded by the level loop and the Jeans region by the flags themselves. `GAS_RGCASCADE=0` restores the old behaviour (baseline). Result on the same segment (`bench/fix_ad.out`): strict violations at every step start **0 of 40 (before 5 of 40)**, 5 cascade rounds in the same 5 steps, regrids unchanged (29), wall 208 s (vs 256 s earlier validation; the check/regrid cost is small).
Tests (test_regrid.jl, CPU+CUDA): `regrid cascade lag is detected and closed` (one regrid leaves flagged leaf cells in the new level, <= 3 repeats close them to 0, nesting holds); `flagged cells whose child block the zoom sphere drops are excluded` (raw count > 0 without the octant mask, 0 with it). The core check was split out as `_flag_violations(hier, pol0, pol, kw)` so it can be tested on a bare hierarchy.

## 2. Broken test `test_pstream.jl:204` (S7 host-born particles, dynamic-frame config)
Bisect (single testset, CPU, 1 thread): 3b7bb814 passes, **fc00ae7b (baryon rest frame) fails** (d = 1.47e-3 vs spread 0): the non-streamed `_lattice_hole!` now shifts the frozen lattice image to the expansion centre c_b (`_lattice_parts`), but the streamed path (`particle_stream.jl`) kept a cached un-shifted deposit (`ps.qdep`), so streamed != resident whenever c_b != window centre (the dynamic-frame config; physically a real bug for streamed + baryon-frame runs). Fix in the code, not the test: `_ps_qdep!` deposits the image shifted in Float64 and Float32-rounded exactly like `_lattice_parts`, and the cache is keyed by the shift (`_PS_QSHIFT`), rebuilt when c_b moves. The testset is 6/6 again.

## 3. Snapshot off the critical path
`write_snapshot` (run_gas.jl): old host loops kept as `write_snapshot_ref` (`GAS_SNAPOLD=1`). New: pass 1 (densest cell in/out of the target region) = a device first-maximum per level (`BA.leaf_cell_densest`); pass 2 = device ordered selection of the leaf cells in the SNAPR box (`BA.leaf_cells_in_box`, widened bound), one readback of the selected cells, then the exact host box test and a threaded per-cell kernel with the old formulas; the data tuple is self-contained and `Serialization.serialize` + move run on a background task (`snap_flush()` at the end / on failure). Same cells, same order, same arithmetic => identical file. `GAS_SNAPCHECK=1` writes both and `cmp`s: late checkpoint z = 21.99 (n_H,max 3e1; 4.67 M leaf cells, 5 levels, 575.7 MB): **byte-identical** (575675556 bytes). Critical path **55.8 s -> 12.5 s (first call, includes compilation) / 5.0 s (second); file write 0.1-0.5 s in the background** (the old writer's serialize+IO was part of its 55.8 s). Per-level selection logic is tested in test_leaf_select.jl (CPU+CUDA, ties, chunk boundaries, inside/outside split) against the host loops.
Not done: the 5 s is now mostly the device passes + readback of the 4.7 M selected cells and the threaded per-cell physics; a device-side T/decode kernel would remove most of it.

## Tests
Full BlockAMR suite, backends (:cpu, :cuda), 8 threads: **2759/2759 pass** (20.5 min; was 2687 + the new tests). GPU used this session: ~0.9 GPU-h incl. the suite.
