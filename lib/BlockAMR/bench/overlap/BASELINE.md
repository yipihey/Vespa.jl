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
