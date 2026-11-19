# ADR-0009 overlap benchmarks — baselines (S0) and the S1 remeasure

Measured 16 Nov 2026 on the shared A6000 (46 GB, 44 GiB usable under `JULIA_CUDA_HARD_MEMORY_LIMIT`), CUDA.jl 5.11.3,
Julia 1.12.6, `-t 8`, FFTW threads 1.  Raw logs, TOML summaries and dmon traces: `/zpool/nvme/data/tabel_scratch/overlap/{a,b}/`.
"ref" = `BAM_OVERLAP=ref` (every S1 switch off = the pre-ADR path, arithmetic unchanged); "s1" = the S1 defaults.

## How to run

```
# (a) in-core: P15 HybridZoom restart (N1 = the larger-region primary run, M1 = the NDYN = 2 movie run)
BAM_OVERLAP=ref|s1 JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB FFTW_NUM_THREADS=1 julia -t 8 --project=lib/ZoomLPT/scripts/p10 \
    lib/BlockAMR/bench/overlap/bench_incore.jl N1|M1 <outdir> <tag>
#   segments: 4 warm-up, 8 with phase timers + host-wait counters, 8 under the CUPTI profiler (busy fraction, syncs, bytes), 8 plain
#   BENCH_NT/NP/NW/WARM segment lengths, BENCH_MOVIE=0 drops the zoom-movie tap, BENCH_EQUIV=1 ref-vs-ref-vs-s1 position check,
#   BENCH_NSYS=1 four steps inside CUDA.@profile external=true (run under nsys --capture-range=cudaProfilerApi)
# (b) out-of-core: synthetic DM + gas W-cycle hierarchy under :managed memory (BENCH_MEM=device for the device-mode control)
BAM_OVERLAP=ref|s1 JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB FFTW_NUM_THREADS=1 julia -t 8 --project=lib/ZoomLPT/scripts/p10 \
    lib/BlockAMR/bench/overlap/bench_ooc.jl fit|full|over|tiny <outdir> <tag> [nroot = 3]
```

## (a) In-core: P15 checkpoint, late in the run

There is no checkpoint inside the late part of either run except at its last step (N1 `ckpt_latest.h5` is z = 10 = a_end of its
table; M1 is z = 12 = its a_end), so both cases restart from the late full snapshots: **N1 `prep/runN1/snap_z012.h5` (z = 12,
production step 672)** and **M1 `m1/run/snap_z013.h5` (z = 13, step 655)**.  The bench reproduces run15's restart path with two
fixes found while validating it against the production `steps.csv`: (1) the tier-following static levels freeze the a_start (IC)
positions, as the production run did — freezing the snapshot positions builds a ~40 % smaller hierarchy; (2) repeated regrid
passes until the block count converges, because the production hierarchy grew over ~170 regrids.  The restarted N1 hierarchy then
matches production to 0.2 % (blocks per level `[13824, 1219, 2389, 5876, 18178, 25485]` vs `[13824, 1219, 2389, 5886, 18198, 25511]`)
and so does its cost (1.73 s / 4.56 s on normal / regrid steps vs production 1.88 s / 4.44 s).

**The 7–10 s steps are M1, not N1.**  Production N1 (NDYN = 1, 12.6 M particles) costs 1.88 s per step late in the run (4.44 s on
every 4th, regrid step); M1 (NDYN = 2, 6.9 M particles, one level deeper) costs 8.4 s (10.4 s).  Both are measured.

### N1 (z = 12 → 11.8, 28 steps), reference path

| per step (timer segment, 8 steps incl. 2 regrids) | s |
|---|---|
| level MG solves `hz_lsolve` (L4 0.70, L5 0.64, L3 0.26, L2 0.02, L1 0.01) | 1.63 |
| regrid `hz_regrid`, per regrid 1.65 s: tables 1.20, compaction 0.30, rebuild 0.11, flags 0.03, φ rings 0.01 | 0.41 |
| MG cluster cache rebuild after a regrid `mg_cache`, per regrid 1.02 s (L5 0.41, L4 0.36, L3 0.21) | 0.26 |
| zoom-movie tap `hz_movie` | 0.18 |
| particle deposits on the levels `hz_ldeposit` | 0.04 |
| topgrid solve + Φ_ext + hole, topgrid deposit, lattice hole, gather, kicks, drift, frame, Rmax | 0.05 |
| **wall, plain segment: mean / normal step / regrid step** | **2.44 / 1.73 / 4.56** |

* **GPU busy fraction 0.58** (CUPTI: union of kernel intervals / wall).  **37.2 k kernel launches per step**, 33 k of them the MG
  red-black relax — **the MG is launch-bound**: ~250 launches per V-cycle, 160 of them the `nub = 80` sweeps of the ≤ 6-cell-thick
  coarsest grid.
* **Host waits: 324 per step** (driver: 691 synchronizing calls per step, 0.86 s of the 2.4 s spent inside them): MG convergence
  tests `mg_phimax` 144 + `mg_r1` 144 (2 per V-cycle, ~144 V-cycles per step), `mg_rhsmax` 10, `mg_r0` 5; the movie tap's
  `to_host` 12; dynamic frame 4; regrid 2.4; `bad` 1; Rmax 1.
* PCIe initiated by BlockAMR: H2D 52 MB/step (table uploads, mostly at regrids), D2H 10 MB/step (movie images).
* **Regrid steps cost 2.8 s more than normal steps: 31 % of the wall time is host-only regrid work with the GPU idle.**

### M1 (z = 13 → 12.85, 16 steps), reference path

* **9.3 s per step** (timer segment; plain segment 10.8 s, production 8.4 s): **the finest level L6 MG solve alone is 7.5 s.**
  L6 (8.4 k blocks) falls apart into ~53 small clusters; each runs to the 60-cycle cap (`BAM_MGMAXCYC`) without reaching
  `mgeps = 1e-5`: 3084 V-cycles per step, **634 k kernel launches per step, GPU busy 0.29**.  L5 0.40, L4 0.38, L3 0.19, L2 0.15 s;
  regrid 0.37 s/step + cluster caches 0.22 s/step; movie 0.27 s.
* Host waits 6350 per step (12.5 k synchronizing driver calls per step).

### N1 and M1 after S1

| | N1 ref | N1 s1 | M1 ref | M1 s1 |
|---|---|---|---|---|
| wall per step, plain mean (normal / regrid) | 2.44 (1.73 / 4.56) | **2.03 (1.64 / 3.19)** | 10.8 (10.8 / 13.2) | **5.0 (4.98 / 6.69)** |
| wall per step, timer segment | 2.30 | 1.98 | 9.33 | **4.74** |
| GPU busy fraction | 0.58 | **0.70** | 0.29 | **0.59** |
| kernel launches per step | 37.2 k | **14.5 k** | 634 k | **153 k** |
| synchronizing driver calls per step | 691 | **208** | 12 510 | **231** |
| site-counted host waits per step | 324 | 156 (138 of them overlapped MG reads) | 6350 | 319 (298 overlapped) |
| host-only regrid time exposed per regrid | 2.8 s | **1.5 s** | — | — |

(The second N1 s1 run with per-table worker tasks, `s1b`, is within noise of `s1`: 2.10 s mean, regrid 3.5 / 3.2 s.)

## (b) Out-of-core: synthetic DM + gas W-cycle under `:managed`

L0 512³ (32 768 blocks of 16³), L1 and L2 centred cubes tiled by lattice-aligned children, CTU hydro (f16), masked-MG gravity
(levels ≥ 1, `mgeps = 1e-6`, ≤ 6 cycles), 32 M DM particles deposited on every level and gathered from the finest; one root step =
1 + 2 + 4 level substeps.  PCIe bytes from NVML (`nvidia-smi dmon -s ut`, 1 s samples, driver paging included).

| size (pools + MG pyramids) | mode | root step | PCIe H2D + D2H per root step | SM busy (NVML) | host waits / root |
|---|---|---|---|---|---|
| fit, 77 k blocks, 32 GB + 3.3 GB (0.8×) | device | **2.3 s** | 0.1 GB | 0.66 | 71 |
| fit (0.8×) | managed | 5.4 s | 27 + 33 GB | 0.80 | 71 |
| full, 98 k blocks, 41 GB + 4.4 GB (1.05×) | managed | 9.1 s | 83 + 48 GB | 0.74 | 73 |
| **over, 176 k blocks, 74 GB + 9.5 GB (1.9×)** | managed | **83 s** | **1101 + 574 GB** (13 / 7 GB/s) | 0.95 | 69 |
| fit (0.8×), S1 | managed | 5.7 s | 53 + 9 GB | 0.79 | 34 |
| over (1.9×), S1 with :mgpipe/:mgfuse | managed | 155 s | 1196 + 770 GB | 0.90 | 30 |

* Even when everything fits (0.8×), `:managed` costs 2.3× over device mode: the pools are advised host-preferred and the
  per-level prefetch/evict moves ~60 GB per root step; the W-cycle kernels themselves take the same 2.5 s in both modes.
* At 1.9× the managed path moves **1.7 TB per root step, 7× the ideal** (each level's pools once per substep each way:
  4×46.6 + 2×13.8 + 13.7 ≈ 228 GB per direction).  NVML "SM busy" reads 0.95 because kernels stalled on page faults count as busy.
* S1 in the W-cycle: the MG convergence reads go from 49 to 31 per root step (the rest are overlapped); no wall-time change at
  0.8×.  At 1.9× the S1 MG extras (a φ-sized snapshot buffer, one speculative V-cycle per solve, the single-workgroup coarse
  smoother walking managed pages) made the root step **2× slower** (grav_kick L2 12 → 55 s: the extra unified allocations
  change the driver's eviction pattern).  They are therefore **off under `:managed` memory** (`overlap(:mgpipe)`/`(:mgfuse)` return
  false there; `set_overlap_managed!(true)` forces them), which restores the reference W-cycle path in managed mode; this guarded
  configuration was not re-measured (GPU budget).

## nsys

`nsys` is installed (`/opt/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin/nsys`) but no timeline was taken (GPU budget); the busy
fractions above come from the CUPTI device timeline (`BlockAMR.profile_device`), the same data nsys records.
`BENCH_NSYS=1` in bench_incore.jl wraps 4 steps in `CUDA.@profile external = true` for an nsys capture.

## S5: block-sparse multigrid (16 Nov 2026)

Raw logs and TOML summaries: `/zpool/nvme/data/tabel_scratch/overlap/s5/{a,b,dump}/`.  "s5" = the S5 defaults (block-sparse MG with CG and
communication-avoiding smoothing on top of the S1 switches); "dense" = `BAM_MGSOLVER=dense` (the S1 path).

```
# level-solve dump of one step (inputs of every level MG solve + the dense result), then the offline CPU study of both solvers
BENCH_DUMP=1 BENCH_MOVIE=0 ... bench_incore.jl N1|M1 <outdir> dump          # -> <outdir>/mgdump_<case>_L<l>.h5
FFTW_NUM_THREADS=1 julia -t 8 --project=lib/ZoomLPT/scripts/p10 lib/BlockAMR/bench/overlap/bsmg_offline.jl <dump.h5> [dense = 1]
#   BSMG_SWEEP="W0=1.3,WC=1.3;NU1=3,NU2=3;KRYLOV=0" runs a parameter sweep (BAM_BSMG_* variables) from the same state
# production-trajectory checks: BENCH_EQUIV=1 BENCH_EQUIV_SOLVER=1 (dense, dense, sparse) | =tight (sparse 1e-5, sparse 1e-5, sparse 1e-6)
# W-cycle: BENCH_MANAGED_FORCE=1 (set_overlap_managed!(true)), BENCH_MGHIST=1 (per-solve defect history)
```

### Offline: the dense solver on the dumped production solves (one step, CPU)

| level solve | blocks | dense clusters: cycles, outcome | sparse CG iterations (ρ per it) | max\|φ_sparse − φ_dense\| / max\|φ\| |
|---|---|---|---|---|
| M1 L2 | 1 624 | 1 cluster, 60 (cap), not at tol (f32 floor) | 8 (0.17) | 8·10⁻⁶ |
| M1 L5 | 18 244 | 1 cluster, 23 cycles, **REVERTED** (φ = parent interpolation) | 9 (0.17) | 4.4·10⁻³ |
| M1 L6 | 8 348 | 51 clusters, all 60 (cap), none at tol | 9 (0.16) | 8·10⁻⁶ |
| N1 L1 | 1 219 | 1 cluster (production defect 1.7·10⁻⁷ > tol) | 8 (0.16) | 1.4·10⁻⁵ |
| N1 L4 | 18 213 | 1 cluster, 60 (cap), not at tol | 9 (0.19) | 2.6·10⁻⁵ |
| N1 L5 | 25 563 | 2 clusters: 15 cycles + **REVERTED** (25 547 blocks) | 9 (0.17) | **1.8·10⁻²** |

Sparse CPU parameter sweep, iterations to 1e-5 on M1 L6 / N1 L5: ω = 1.6 (default) 9 / 9; ω 1.3 10 / 10; ω 2.0 10 / 10; ω 1.0 12 / 13;
ν = 1 15 / 16; ν = 3 7 / 7; 4 coarsest sweeps instead of 12: 9 / 9; stationary V-cycle 11 / 11 (ρ 0.25); stationary ν = 3 8 / 9.

### (a) N1 and M1 after S5

| | N1 s1 | N1 s5 (no CA) | **N1 s5** | M1 s1 | M1 s5 (no CA) | **M1 s5** |
|---|---|---|---|---|---|---|
| wall per step, plain mean (normal / regrid) | 2.03 (1.64 / 3.19) | 0.647 (0.408 / 1.36) | **0.648 (0.381 / 1.45)** | 5.0 (4.98 / 6.69) | 0.556 (0.395 / 1.04) | **0.556 (0.361 / 1.14)** |
| level MG `hz_lsolve` per step | 1.21 | 0.151 | **0.112** | ≈ 3.9 (L6 ≈ 3.5) | 0.124 | **0.106** (L6 0.017) |
| MG cluster cache per regrid | 1.02 | 0.006 | 0.006 | 0.22 /step | 0.007 | 0.006 |
| GPU busy fraction | 0.70 | 0.36 | 0.32 | 0.59 | 0.30 | 0.26 |
| kernel launches per step | 14.5 k | 3.76 k | **2.27 k** | 153 k | 4.36 k | **2.75 k** |
| synchronizing driver calls per step | 208 | 92 | 96 | 231 | 106 | 121 |
| MG iterations per solve (capped / reverted) | ≤ 60 cycles per cluster | 8.4 (0 / 0) | 10.2 (0 / 0) | 60 per L6 cluster | 8.0 (0 / 0) | 10.3 (0 / 0) |

(CA with ν = 3 on N1: 9.8 iterations, 0.598 s/step mean, normal 0.368 — same as ν = 2.)  The busy fraction falls because the step is no longer
MG-bound: N1's 0.38 s normal step is ≈ 0.11 MG, 0.2 movie tap, the rest frame/deposit/gather/kick; the regrid (≈ 0.5–0.55 s exposed per
regrid on the main thread) is now the largest single item.

Production trajectories, N1, 8 steps from the restart (`EQUIV`): dense vs dense 3.2·10⁻⁹ h⁻¹Mpc, **dense vs sparse 2.9·10⁻⁵** (the dense
L5 solve is reverted); sparse 1e-5 vs sparse 1e-5 1.9·10⁻⁹, **sparse 1e-5 vs sparse 1e-6 2.0·10⁻⁹** (converged).  Timing of these runs:
dense 2.0 s/step vs sparse 0.41 s/step without the movie tap.

### (b) The W-cycle after S5 (B = 16: per-sweep smoothing; mgeps 1e-6, ≤ 6 iterations)

| size | mode | solver | root step | PCIe H2D + D2H per root step | grav_solve / ghost / grav_kick (root 2) |
|---|---|---|---|---|---|
| fit 0.8× | device | dense (S0 ref) | 2.3 s | — | 1.32 / 0.75 / 0.14 |
| fit 0.8× | device | dense (S5 code) | 2.9 s | — | 1.46 / — / — (solves REVERT on L1 + L2, `BAM_NANSTAGE=1`) |
| fit 0.8× | device | **sparse CG** | 3.4 s | 0.1 GB | 1.84 / 0.75 / 0.14 (36 it, 3 of 6 solves capped) |
| fit 0.8× | managed | dense ref (S0) / S1 | 5.4 / 5.7 s | 27 + 33 / 53 + 9 GB | |
| fit 0.8× | managed | dense, `set_overlap_managed!(true)` | 7.0 s | 41 + 28 GB | 1.46 / 0.75 / 0.14 |
| fit 0.8× | managed | sparse CG | 8.5 s | 43 + 52 GB | 1.83 / — / 0.14 |
| over 1.9× | managed | dense ref (S0) | 83 s | 1101 + 574 GB | 13.2 / 24.6 / 11.9 |
| over 1.9× | managed | dense, `set_overlap_managed!(true)` | 169 s | 1182 + 850 GB | 27.5 / 41.1 / 48.0 |
| over 1.9× | managed | sparse CG | 172 s | 1103 + 782 GB | 26.8 / 43.3 / 53.9 |
| over 1.9× | managed | **sparse stationary (managed default)** | **124 s** | 1015 + 660 GB | 17.0 / 35.8 / 26.8 |

The sparse solver does real work where the dense reverts (entry defect 0.27‖rhs‖ on the first substep of a level → 5·10⁻⁵ after the 6-iteration
cap), so the device-mode W-cycle is slower, not faster.  Under `:managed` memory every extra GB of freshly touched unified pages
(the S1 pyramid extras, the CG vectors) shows up in the phases after the solve (ghost, grav_kick), which page the 46 GB L2 pools back; the
3-vector stationary iteration halves that.  The guarded S1 dense configuration (mgpipe/mgfuse off under managed) is the S0 reference MG path.

### Tests and GPU time (S5)

Full suite CPU + CUDA: **1781/1781** (1689 at the end of S1, 92 new: test_bsmg.jl), 7.5 min.  GPU time used by S5: ≈ 1.5 h (dumps 8 min, N1/M1 benchmarks and variants 25 min,
production EQUIV 7 min, W-cycle 50 min, tests).

## S3/S4: the pinned staging executor (16 Nov 2026)

Raw logs, TOML summaries, dmon traces: `/zpool/nvme/data/tabel_scratch/overlap/s3/` (`run_*.out`, `stream_<size>_<mode>.{log,toml,dmon}`,
`a/` for the in-core restarts).

```
# (b) the synthetic DM + gas W-cycle under :device | :managed | :stream (bench_stream.jl; bench_ooc.jl's hierarchy, Morton-compacted
#     L1/L2 in every mode, stationary V-cycle in every mode = BAM_BSMG_KRYLOV=0)
numactl --cpunodebind=6 --preferred=6 env BAM_BSMG_KRYLOV=0 JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB FFTW_NUM_THREADS=1 \
    julia -t 8 --project=lib/ZoomLPT/scripts/p10 lib/BlockAMR/bench/overlap/bench_stream.jl fit|over|big device|managed|stream <outdir> 4
#   stream: BENCH_BUDGET (GiB, default 44) for the S4 plan, BENCH_FORCE=1 stream L2 although it fits, BENCH_CHUNK_GB (1), BENCH_K (3),
#   BENCH_NRES (resident chunks), BENCH_NP particles (32 M), BENCH_S2 the L2 side; over/big build L2 pool-less (defer_pools)
# (a) in-core no-regression: BENCH_MEM=stream bench_incore.jl N1|M1 <outdir> <tag>  (the plan finds that everything fits)
# time bins: BENCH_EQUIV=1 BENCH_EQUIV_SOLVER=bins BENCH_NE=16 BENCH_MOVIE=0 bench_incore.jl N1 <outdir> bins
```

### (b) W-cycle, s per root step (root steps 2–4; CUPTI on root step 3)

Sizes (all pools as if device-resident, 12 f32 gas + φ/rhs/dm): fit 39 GiB (0.9× of 44 GiB; S0 called it 0.8×), over 79 GiB (1.8×; S0's
"1.9×" with the dense pyramids), big = L0 256³, L1 512 (all), L2 960: 113 GiB (2.6×; L2 side 1024 = 3.0× does not fit: the resident set
+ the 3 compact MG vectors of a 262 k-block level exceed 44 GiB).  `:stream` streams L2 (the leaf) with the plan's chunking (0.6 GiB of
classes per chunk → 1737 blocks), L0/L1 resident; 16 M particles in big (32 M elsewhere).

| size | mode | s / root | PCIe per root H2D / D2H (GB) | ideal per direction | achieved GB/s (H2D / D2H, active) | GPU busy | copies hidden behind kernels |
|---|---|---|---|---|---|---|---|
| fit 0.9× | device | **2.94** | — | — | — | 0.998 | — |
| fit 0.9× | managed | 6.85 | 27–54 / 18–40 (NVML) | — | — | 0.52 | — |
| fit 0.9× | stream (plan: fits → bypassed) | **2.94** | 0 | — | — | 0.998 | — |
| fit 0.9× | stream, forced (13 chunks) | 3.96 | 33.9 / 19.4 | 12.9 | 24.8 / 22.2 | 0.81 | 0.59 |
| over 1.8× | device | does not fit | | | | | |
| over 1.8× | managed | 78.5 | 949–986 / 605 (NVML) | | 12.1 / 7.7 (NVML average) | 0.68 | — |
| over 1.8× | **stream** (64 chunks) | **14.8** | 171 / 97.5 | 64.9 | 24.7 / 22.0 | 0.77 | 0.62 |
| big 2.6× | stream (125 chunks, K = 2) | **27.4** | 334 / 190 | 126.7 | 24.8 / 22.2 | 0.74 | 0.61 |

* "ideal per direction" = every streamed pinned host pool (L2: 6 gas + φ + dm, gas/dm packed to their B³ actives) crossing once per L2
  substep (4 per root step).  The executor moves 2.6× that H2D and 1.5× D2H: per L2 substep the gas crosses twice (stage B for the K1
  kick + face export, stage C for the hydro), φ three times (A, B, C), and the restriction (stage D, 2 per root step) reloads the gas.
* Managed at 1.8× is 78.5 s here (124 s in S5): the Morton compaction this benchmark now applies in every mode helps the pager.
  `:stream` is **5.3× faster than `:managed`** at 1.8× and moves 3.4× fewer bytes (268 vs ~1560 GB per root step).
* The copy engines run at the PCIe ceiling while active (24.8 GB/s H2D, 22 GB/s D2H, pinned, NUMA node 6); both directions are busy at
  the same time for ~1/3 of the copy time.  The streamed root step is transfer-bound: H2D active 7.2 s of 14.8 s at 1.8×.
* The S1/S5 "ideal" of 228 GB per direction (all of every level once per substep, unpacked) is beaten in D2H and matched in H2D at 1.8×.

Phase times at 1.8× (timer root step, s): L2 gravity 7.9 (stage A 1.2, stage B 2.6, the resident MG iterations ≈ 4.1), L2 hydro stage C
4.2, restriction stage D 0.8, deposit 0.2 + fold 0.09, gather 0.13; device mode at 0.9× spends 0.91 s in L2 gravity and 0.15 s in L2 hydro.

### (a) In-core no-regression (P15 restarts, `BENCH_MEM=stream`: the S4 plan finds everything fits, nothing streams)

| | N1 device | N1 `:stream` | M1 device | M1 `:stream` |
|---|---|---|---|---|
| plain mean s/step (normal / regrid) | 0.653 (0.370 / 1.50) | 0.586 (0.383 / 1.20) | 0.566 (0.382 / 1.12) | 0.543 (0.362 / 1.08) |
| profiled kernels / launches / syncs per 8 steps | 19 170 / 18 135 / 767 | 19 170 / 18 135 / 767 | 23 472 / 21 997 / 964 | 23 472 / 21 997 / 961 |
| H2D / D2H MB per 8 steps | 398 / 88 | 398 / 88 | 322 / 104 | 322 / 104 |

Identical launch, sync and transfer counts: the executor is bypassed (one `haskey` per level op); the wall-time differences are the
box's run-to-run noise on the regrid steps (S5 measured 0.648 / 0.556 for the same restarts).

### Per-tier time bins (opt-in, HybridZoom; N1 restart, 16 steps; bins: tier 0 → 0, tier 1 → 1 (2 steps), tier ≥ 2 → 2 (4 steps))

| particles | n | \|Δx\| bins vs reference: rms / max (h⁻¹Mpc) | reference vs reference (run-to-run): rms / max |
|---|---|---|---|
| tier 0 inside R_L (the halo region) | 72 264 | 6.8·10⁻¹⁰ / 1.7·10⁻⁹ | 6.6·10⁻¹⁰ / 1.8·10⁻⁹ |
| all tier 0 | 7 702 976 | 1.4·10⁻⁸ / 1.2·10⁻⁶ | 5.6·10⁻¹⁰ / 3.7·10⁻⁹ |
| tier 1 (bin 1) | 2 717 248 | 2.0·10⁻⁷ / 4.3·10⁻⁶ | 4.8·10⁻¹⁰ / 4.8·10⁻⁹ |
| tier 2 (bin 2) | 1 303 489 | 7.4·10⁻⁷ / 2.4·10⁻⁵ | 3.8·10⁻¹⁰ / 4.3·10⁻⁹ |
| tier ≥ 3 (bin 2) | 893 333 | 3.6·10⁻⁷ / 1.6·10⁻⁵ | 1.8·10⁻¹⁰ / 3.3·10⁻⁹ |

The fine particles near the halo do not see the change (inside the run-to-run spread); the coarse tiers move by up to 2.4·10⁻⁵ h⁻¹Mpc
over 16 steps (z 12 → 11.88) — the size of the S5 sparse-vs-dense solver change (2.9·10⁻⁵), 10⁻⁴ of a topgrid cell.  Wall time is
unchanged (6.6 vs 6.3 s per 16 steps): the kicks are cheap and every force evaluation still gathers all particles — the bins pay off only
once S2/S6 skip the deposit/gather/stream of inactive tiers.  Not the default.

## S2/S6: sorted + compact particles, asynchronous movie, regrid host work, cost model (16 Nov 2026)

Raw logs and TOMLs: `/zpool/nvme/data/tabel_scratch/overlap/s2/` (N1/M1 `bench_*_final.*`, `compact_N1_compact.*`, `stream_over_*`).
Run lines (all `numactl --cpunodebind=6 --preferred=6`, `JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB FFTW_NUM_THREADS=1`):

```
# (a) in-core, S2 features: async movie tap (BENCH_MOVIE_ASYNC=1), optional sorted particles (BENCH_PSORT=1)
BENCH_MOVIE_ASYNC=1 BENCH_NP=4 julia -t 8 --project=lib/ZoomLPT/scripts/p10 lib/BlockAMR/bench/overlap/bench_incore.jl N1|M1 <outdir> <tag>
BAM_RGPROF=1 ...            # + per-table host-build durations (regrid_async.jl)
# accuracy study (sorted / compact vs reference vs run-to-run), 16 steps from the N1 restart
BENCH_COMPACT=1 BENCH_MOVIE=0 julia -t 8 ... bench_incore.jl N1 <outdir> compact
# (b) W-cycle, sorted particles in the streamed level's deposit / gather; cost model; auto-tuner
BENCH_PSORT=1 | BENCH_AUTOTUNE=1  BENCH_CHUNK_GB=0.6 BENCH_NRES=0 [BENCH_K=2 BENCH_S2=960 BENCH_NP=16000000]  bench_stream.jl fit|over|big stream <outdir> 4
```

### (a) In-core, N1 / M1 (P15 restarts), plain wall per step, 8 steps, `-t 8`

| | N1 | M1 |
|---|---|---|
| S0 reference | 2.44 | 10.8 |
| S1 | 2.03 | 5.0 |
| S5 (default device mode) | 0.648 (0.381 normal / 1.45 regrid) | 0.556 (0.361 / 1.14) |
| S2: + async movie tap | 0.395 (0.192 / 1.01) | |
| S2: + fast compaction + threaded table builds (final) | **0.326** (0.215 / 0.66) | **0.247** (0.161 / 0.51) |
| GPU busy fraction (CUPTI), S5 → final | 0.32 → 0.60 | 0.26 → 0.60 |

* **Movie tap** `hz_movie` 1.52 s per 8 steps → 0.10 s (the 12 readbacks are pinned async copies; the encoder runs on a worker).  The stream
  is byte-identical (test).  Normal N1 steps 0.37 → 0.19 s.
* **Regrid** (per regrid, N1; 4 regrids in the timer segment): compaction 0.29 → 0.09 s (`:fastcompact`: the registries were cleared and
  re-registered, 1.0 of 1.15 s per four regrids was that Dict work), table await 0.24 → 0.065 s at `-t 8` (0.035 s at `-t 24`; chunked
  threaded sibling / face / prolongation builds: the L5 prolongation table was a 0.33 s single-threaded straggler), rebuild 0.11 s and flags
  0.03 s unchanged.  A regrid step costs +0.45 s over a normal step (S5: +1.07 s).  Not done: the topology change on a copy during the
  previous step (see the ADR).
* `BAM_RGPROF` table-build times at 8 threads (mean / max s): L5 prolong 0.33 / 0.57, L4 prolong 0.24 / 0.39, L5 sibf 0.15 / 0.27 (before chunking).

### Sorted particles (opt-in) — in-core N1 (12.6 M particles) and the streamed W-cycle

| | unsorted | sorted |
|---|---|---|
| N1 normal step | 0.192 s | 0.227 s |
| `hz_psort` / `hz_ldeposit` / `hz_gather` (s per 8 steps) | — / 0.30 / 0.072 | 0.240 / 0.395 / 0.022 |
| W-cycle 1.8× (32 M particles, 64 chunks): deposit + gather + sort | 0.57 s | 0.32 + 0.048 s |
| W-cycle 1.8× root step | 14.78 s | 14.60 s |
| W-cycle 1.8×, 16 M particles | 14.89 s (0.43 s deposit + gather) | 14.78 s (0.32 + 0.033) |

In-core the sort costs 0.03 s per step and the deposit gets slower (sorted particles hit the same cells: device atomics collide) while the
gather speeds up 3×: a net loss of 0.035 s/step, so sorting stays opt-in and is meant for streamed levels, where the per-chunk range cuts
the particle visits from `nchunks × N` (64 × 32 M = 2·10⁹ per pass) to `N`.  The gain at 64 chunks is 0.2 s of 14.7 (the step is
transfer-bound); it grows linearly with the chunk count.

### Accuracy of the sorted and compact paths (N1 restart, 16 steps; |Δx| in h⁻¹Mpc against the reference; `ref2` = a second reference run)

| set (n) | ref2 (run-to-run) rms / max | sorted rms / max | compact positions rms / max | compact f16 velocities: |Δx| rms / max, \|Δp\|/\|p\| rms | both |
|---|---|---|---|---|---|
| tier 0, r < R_L (72 264) | 6.6e-10 / 1.7e-9 | 7.2e-10 / 2.0e-9 | 5.9e-8 / 2.5e-7 | 5.2e-7 / 2.4e-6, 1.7e-3 | 5.3e-7 / 2.4e-6 |
| tier 0 (7.7 M) | 5.6e-10 / 3.6e-9 | 5.6e-10 / 3.8e-9 | 7.3e-8 / 8.5e-7 | 8.3e-7 / 8.7e-6, 2.8e-3 | 8.4e-7 / 8.6e-6 |
| tier 1 (2.7 M) | 4.9e-10 / 5.2e-9 | 4.8e-10 / 5.0e-9 | 3.3e-7 / 2.6e-6 | 8.5e-7 / 8.3e-6, 2.7e-3 | 9.1e-7 / 8.3e-6 |
| tier 2 (1.3 M) | 3.8e-10 / 6.8e-9 | 3.7e-10 / 6.5e-9 | 1.1e-6 / 5.4e-6 | 8.5e-7 / 5.5e-6, 2.8e-3 | 1.4e-6 / 5.7e-6 |
| tier ≥ 3 (0.9 M) | 1.8e-10 / 3.6e-9 | 1.8e-10 / 3.5e-9 | 3.5e-6 / 1.2e-5 | 9.1e-7 / 5.5e-6, 2.7e-3 | 3.6e-6 / 1.2e-5 |

The compact state is applied after EVERY step (re-quantised each step: the worst case; a streamed SoA is re-read once per step).  The
sorted path is inside the run-to-run spread everywhere.  The compact 16-bit positions are 2.4·10⁻⁴ of a covering-level cell (half of that
as the rounding error) but their error is 10²× the run-to-run spread for the fine particles and 10³–10⁴× for the coarse tiers (whose
blocks are the big level-0 cells); the f16 velocities (11 significand bits against the block's largest |v|) give 1.7–2.8·10⁻³ relative
momentum error against a 2·10⁻⁶ spread.  Neither is below the spread: **compact stays opt-in, not the default.**

### S6: the cost model (`stream_predict`), `:stream` W-cycle root steps, predicted vs measured

| size | chunks (K, resident) | predicted | measured | error | H2D / D2H GB (model = executor) |
|---|---|---|---|---|---|
| fit 0.9× forced | 8 (3, 0) | 4.69 s | 4.03 s | +16 % | 34 / 19 |
| over 1.8× | 64 (3, 0) | 15.09 s | 14.90 s | +1.2 % | 171 / 97 |
| big 2.6× | 125 (2, 0) | 26.56 s | 27.44 s | −3.2 % | 334 / 190 |
| over 1.8× autotuned (`BENCH_AUTOTUNE=1`) | 153 (2, 3) | 14.81 s | 15.13 s | −2.1 % | 168 / 96 |

Constants (`STREAM_CAL`): kernel 21 µs per touch-weighted block (U = Σ blocks_l 2^l), 0.3865 / 0.2204 MB per L2 block-substep H2D / D2H
(identical at all three sizes), 24.8 / 22.0 GB/s, 62 % of the copy time hidden, 55 % of the D2H time concurrent with H2D.  The 1.8× point
calibrated the kernel constant (the 0.9× device run costs 18 µs per unit, which is the +16 %).  The auto-tuned plan (smaller chunks,
K = 2, three resident chunks) is within 2 % of the hand-tuned plan: the optimum is flat.

## S7 — general streaming (17 Nov 2026, branch `blockamr-stream`)

Data: `/zpool/nvme/data/tabel_scratch/overlap/s7/` (`p16_*.h5`, `wc/stream_*_L12*.{log,toml,dmon}`).

**(a) HybridZoom P16 level 26, streamed particles under a forced device budget** (`bench_s7_hz.jl`):
```
JULIA_CUDA_HARD_MEMORY_LIMIT=8GiB S7_MODE=stream numactl --cpunodebind=6 --preferred=6 julia -t 16 \
  --project=lib/ZoomLPT/scripts/p10 lib/BlockAMR/bench/overlap/bench_s7_hz.jl /zpool/nvme/data/tabel_scratch/deepzoom/p16/prep out.h5
```
Restart of run A from `runA/ckpt_latest.h5` (z = 15.5), 20 steps of Δln a = 0.003, 18 853 066 particles.

| mode | median s/step | mean (steps 2–20) | device peak | PCIe per step |
|---|---|---|---|---|
| device (two runs) | 0.138 / 0.137 | 0.191 / 0.177 | 8.18 / 8.61 GiB | — |
| stream, 8 GiB limit, tile 2^22, K 3 | 0.168 | 0.270 | 5.24 GiB | H2D 1.63 GB, D2H 1.15 GB |

Final positions vs device: max 1.76e-6, rms 6.54e-9 (device run-to-run: 1.92e-6, 6.49e-9, box units); momenta max
2.07e-5 (spread 6.86e-6), rms 3.25e-8 (3.22e-8).  Live blocks identical.

**(b) Synthetic W-cycle with L1 and L2 streamed** (`bench_stream.jl <size> stream <out> 4` with `BENCH_LEVELS=1,2`,
`BAM_BSMG_KRYLOV=0`):

| size | blocks L0/L1/L2 | pools | root step (2–4) | H2D / D2H vs ideal | busy | NVML SM busy |
|---|---|---|---|---|---|---|
| over | 32768 / 32768 / 110592 | 78.8 GiB | 27.2 / 29.8 (CUPTI) / 27.3 s | 433 / 149 GB vs 82 | 0.389 | 0.93–0.96 |
| big (x4 at NB 256) | 4096 / 32768 / 262144 | 133.7 GiB | 56.8 / 62.9 / 57.9 s | 917 / 283 vs 171 | 0.393 | 0.96–0.97 |
| x4 (NB 384, K 2, 0.5 GB, 16 M part.) | 13824 / 110592 / 262144 | 172.8 GiB | 73.1 / 81.4 s | 1187 / 405 vs 210 | 0.344 | 0.95–0.99 |
| x4 with L2 side 1152 (5×) | 13824 / 110592 / 373248 | ~200 GiB | OOM (resident MG vectors) | | | |

Host pinned: 28.8 / 49.5 / 81.9 GiB.  Configure 24 / 35 / 56 s.  MG: 6 solves per root step, all at the 6-cycle cap
(BAM_MGMAXCYC = 6, as in S3).

## S8 — streamed particles + streamed grid levels (18 Nov 2026, branch `stream-combo`)

```
# (a) level-28 ICs (P18 prep, 8.27e8 particles) with the uncapped static level 8 (finest cell 0.061 kpc/h), L7 + L8 streamed,
#     particles streamed (tile 2^22, K 3), chunks of 16384 blocks, K 3; 5 clean steps from z = 200 at dln a = 0.02 + 2 timed steps
S8_STREAM=7,8 /zpool/nvme/data/tabel_scratch/overlap/s8/l28/run_a.sh <tag> 5      # (flock gpu.lock, numactl --cpunodebind=6 --interleave=all, -t 16)
```

### (a) run 1 (`s8/l28/s78`, misplacement = any bucket change, single-buffered sort)

| | value |
|---|---|
| live blocks L0…L8 | 2744, 888, 1368, 2570, 6997, 24073, 90957, **326407 (streamed, 20 chunks)**, **1116255 (streamed, 69 chunks)** |
| configure | L7 13.1 s, L8 39.3 s (chunk host build 27.6 s) |
| setup to the first step (IC read 56 s) | 10.0 min |
| device | **42.54 GiB** of 44 (pool incl. reserve), flat over the steps |
| pinned particle stores | 158.9 GB (192 B/particle incl. the stamps and the static selections) |
| host RSS / HWM | 221–251 GB / 270 GB |
| s/step: normal / regrid / step 1 | **36.3–39.0 / 50.3 / 54.8** |
| PCIe per normal step | particles H2D 127.6 / D2H 75.3 GB; grid H2D 38.5 / D2H 30.6 GB |
| host re-sort | every step (overflow 7.0–8.0 M > cap 4.2 M), 13.9 s per sort |
| per step (timed): pass A 10.3 s (incl. topgrid + resident deposits), sort 13.9, L8 solve 5.0, L7 solve 1.35, streamed gathers 2.7 (L8 1.29, L7 1.38), streamed deposits 1.6, pass B + resident gather 3.9 | |
| cost model (uncalibrated, copy-bound constants) | 12.6 s/step without the sort vs 22.5 measured (−44 %): the particle passes run at 7 GB/s (kernel-bound: topgrid CIC atomics), not at the copy rate |

### (a) run 2 (`s8/l28/s78b`: misplacement = a change of chunk on some level, double-buffered pinned sort)

| | value |
|---|---|
| s/step: normal / regrid / step 1 | **31.8–33.3 / 44.2 / 48.8** |
| device | **39.73 GiB** of 44 (the CG MG vectors of L8: 6 × 2.3 GB; L0–L6 resident 6.9 GB) |
| host RSS / HWM; pinned | 291–311 / 324 GB; particle stores 159 GB + one spare copy for the sort (~159 GB) + L7/L8 pools |
| host re-sort | still every step (overflow 7.0–8.0 M: real chunk crossings, not gap moves), **9.4 s per sort** (was 13.9) |
| PCIe per normal step | unchanged: particles 127.6 + 75.3 GB, grid 38.5 + 30.6 GB |
| per step (timed) | pass A 10.3, sort 9.4, L8 solve 5.0, L7 1.5, streamed gathers 2.6, streamed deposits 1.1, pass B + resident gather 3.9 s |
| cost model | per-pass, calibrated on this run (kp = 2.8e-9 s/particle-visit, kb = 4.4e-7 s/block-visit): 25.1 s vs 22.6 measured without the sort (+11 %, in-sample); S6-style copy-bound constants: −44 % |

Projection to z = 15.5 (≈ 400 steps, 3 normal : 1 regrid): 35.4 s/step → **≈ 3.9 h of steps + 10 min setup ≈ 4.1 GPU-h** at 0.061 kpc/h
(the P18 0.122 kpc/h projection: 1.9 h).  Levers measured here: the per-step re-sort (9.4 s; a larger overflow capacity or an
overflow list bucketed by chunk), pass A (10.3 s for 73 GB: kernel-bound, the topgrid CIC atomics of 6.6e8 tier-0 particles).
