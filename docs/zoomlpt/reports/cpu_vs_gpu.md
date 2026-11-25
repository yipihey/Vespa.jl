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
