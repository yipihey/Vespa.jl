# IC-fast 4: level-28 deep-zoom ICs with host memory as the limit (ADR-0008, P1d pipeline)

Branches: Vespa `blockamr-stream` (commits 6bd1474b … see `git log --grep "IC-fast 4"`), MUSIC `music2-deep-fast` (ee5359a).
Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p18/prep/` (the level-28 ICs), `icfast/r4/` (runs, logs, ledgers: `l28final/`, `l28m10/`, `l26*/`, `l27/`).

## 1. Level 28 needs a new layout: levelmin 10, 9 tiers

The round-3 settings (levelmin 9, R_f = 32.8 kpc/h, design R_T = 33 R_L) have **no valid level-28 layout** (`icfast/r4/layout.jl`):
- MUSIC's half-box rule (2 G[2] ≤ L/2) needs ≥ 10 tiers at levelmin 9 (pad 126, 2 G[2] = 8064);
- 10 tiers put h_top = 0.03125, and the final layout at R_T = r_tau = 27.6 R_L then breaks the Φ_ext coarse-tile rule (R_union 0.533 > R_valid 0.449;
  a first level-28 run stopped there after 5 min of MUSIC + the densities).
With **levelmin 10** both 8 and 9 tiers are valid at the design and the final R_T; 9 tiers (pad 144 / 133) are used: coarse levels 578³ (17 levels),
26: 824³, 27: 1068³, 28: 1560³, top grid 1024³.  Launchers: `prep17_fast.sh`, `prep17_fast3_gpu.sh` set `P13_LEVELMIN=10 P13_NTIERS=9` at level 28.
Level 29 has no layout at levelmin 9 either; at levelmin 10 it needs 10 tiers (pad 251: 2 G[2] = 8032, coarse levels 1004³, finest 3094³).

## 2. What was made out of core

| piece | file | selection | result vs in-core |
|---|---|---|---|
| StreamFFT Path B **device multiplier callback** `kmul(io, y, x, i0, c)` per pencil block, output groups | `lib/StreamFFT/ext/StreamFFTCUDAExt.jl` `apply_kmul!`, `pass2!` | caller | = built-in multipliers 1e-13 (F64) / 5e-6 (F32) |
| **convolution** levels beyond the device (Float64 Path B; MUSIC's splice folded into one spectrum: F = N X T exactly, so y' = IFFT[(1-b) X T + b 8 e^{iφ} C / N]); the top grid too | `src/musicconv.jl` `_conv_ooc_k!`, `music_conv` | `_conv_bytes > DEEPDISP_CONV_GIB` (24) | **≤ 8e-15** on all 20 levels × 2 TFs of the level-28 dump |
| **DeepDisp host-resident levels**: fields as host Float32 arrays, coarse-footprint solves on the device, fine solves through Path B with `_kmulB_k!` (= `_kmul_k!`), fine evaluation / S / footprint blocks / gathers on z-slabs | `src/deepdisp_ooc.jl` `ka_level_host!`, `_iso_ooc!`, `_fit_eval_host!`, `_S_host` | `ka_level_bytes > DEEPDISP_KA_RESIDENT_GIB` (34) | **bit-identical** (unit test; level-26 finest + root forced host: outputs identical to the in-core run on the same densities) |
| **host-resident periodic root** (1024³): Path B periodic solves, the 3/2-rule S as Path B spectral resizes 1024 → 1536 → 1024 | `ka_root_host!` | `ka_root_bytes` | bit-identical (unit test) |
| solve routing next to the level's fields (resident pruned only if fields + buffers ≤ DEEPDISP_KA_DEV_GIB = 28) | `deepdisp_ka.jl _iso_ka!` | auto | levels 26/27 route as round 3 |
| **table** with streamed element sets: pinned host chunks (64 Mi elements), each uploaded once, all D nodes per chunk, per-node meshes | `ext/ZoomLPTCUDAExt.jl _far_fields_nested_stream` | `_nest_bytes > ZOOMLPT_NEST_RESIDENT_GIB` (30) | direct sum and R_valid bit-identical; deposits Float32-order (Δalm/alm ≤ 3e-8) |
| waiting chains' carried states on the host from the first big level on (sticky) | `scripts/icfast/fastsrc.jl` | `P17_OFFLOAD_CELLS` (2.5e8) | bit-identical |
| particles / ics writes on a host task (round 3), HDF5 from the arrays (no copies but `level`) | `deepzoom.jl` | – | – |

Old paths stay selectable: `DEEPDISP_CONV_GIB`, `DEEPDISP_KA_RESIDENT_GIB`, `DEEPDISP_KA_DEV_GIB`, `ZOOMLPT_NEST_RESIDENT_GIB` large = round 3; `DEEPDISP_KA_HOST_N`, `ZOOMLPT_NEST_STREAM=1` force the new paths (tests).

## 3. Problems found on the way (all fixed or worked around)

- **Swap storm under `--preferred=6`.** At ~0.8 TB the GPU-stage process filled node 6 and its neighbours, and the kernel's per-node reclaim swapped **474 GB of it out while 1.2 TB was free** (swap-in 0.19 GB/s, GPU idle). The level-28 GPU stage now runs with `numactl --cpunodebind=6 --interleave=all` (`P17_GPU_MEMPOLICY`; levels ≤ 27 keep `--preferred=6`). This deviates from the standing `--preferred=6` rule for level ≥ 28 only.
- **Kernel warm-up race.** The round-3 warm-up task (device kernels compiled on a spawned task while PANPHASIA runs) changed level-26 outputs when it overlapped the device convolution differently (1e-6 … 0.9 relative; most likely cross-task reuse of freed device memory). Without it the outputs are bit-identical to round 3; `P17_WARMUP` is now **off by default**. A variant that also warmed the host-level path crashed one level-28 attempt in a GC finalizer ("attempt to switch to exited task"). The `l28m10/` ICs were made with the warm-up on and are superseded by `l28final/`.
- **Device OOMs at level 28's 578³ coarse levels**: the resident pruned solve needs 96 B/cell next to the fields (13 GB + 25 GB); fixed by the routing rule above. The CUFFT handle cache keeps work areas outside the pool (~9 GiB at the peak; freed by `CUDA.reclaim` under pressure).
- **Float32 gathered blocks** (`P17_GATHER32`): bit-identical in the unit test, but changed the level-26 inside sources in the full pipeline during the bisection (confounded with the warm-up race, not re-tested in isolation): left **off**.

## 4. Level 28 (`icfast/r4/l28final/` → `deepzoom/p18/prep/`)

8.268e8 particles (t0 6.570e8, t1 1.178e8, t2 3.60e7, … t8 2.46e4), 9 tiers, levelmin 10; outside sources 2.163e9 elements (1.070e9 of them the
1024³ root), inside 8.268e8; table: zone N 8.268e8, S 1.94e5, inner 6.08e8, remainder 8.37e8; D in [0.00634, 0.07849] (to z = 13.97).

| stage (GPU stage on the dumped noise, warm-up off) | s | peak RSS / pinned / device* GB |
|---|---|---|
| densities (convolution: top grid, 27, 28 out of core) | 280 | 318 / 104 / 47.7 |
| rtau + profile | 48 | 249 / 0 / 15 |
| DeepDisp (4 chains; root 197 s, levels 11–25 ~31 s each, 26: 172, 27: 388, 28: 595 s; Path B solves 727 s of it) | 2154 | **1060** / 378 / 47.7 |
| checks, mean_psi, nested_setup, frames | 60 | 595 / 0 / 30 |
| table (streamed, 22 chunks; direct 85 s) ‖ valid range 81 s, particles 62 + ics writes 30 s on host tasks | 280 | 795 / 98 / 30 |
| **total GPU stage** | **2848 (47.5 min)** | **1064 (Sys.maxrss)** |

*device = total − available (pool reservations and CUFFT work areas included); the live pool after each chain step is logged (`[dev]` lines: ≤ 26.6 GB).
MUSIC noise (level 28, 64 cell / 32 other threads on 8 nodes): 698 s noise, 12.1 min wall, 184 GB. An end-to-end run with MUSIC overlapped was not
made (GPU budget); projected: the densities wait for the level-28 noise (~700 s) instead of 280 s, i.e. **≈ 56 min wall**.
Checks: tiling err 0, S2(a) partition exact (826,804,027 particles = zone-N elements, ΣV ratio − 1 = 0), max used/inscribed 0.699, FRAME (i) lines logged,
law range to z = 8.16, nested_valid_range Dmax = grid end. **Reproducibility:** two level-28 runs (`l28m10`, warm-up on; `l28final`, warm-up off) give
bit-identical ics.h5 (7/7) and ics_tiers.h5, table 21/23 (far/alm 2.3e-2 run to run, as at level 27). A BlockAMR smoke run was not made (GPU budget).

## 5. Validation

- **Level 26** (`l26old/` = fresh noise, round-4 code) vs round 3 (`icfast/l26r3/`): ics 7/7, ics_tiers 4/4 **bit-identical**, table 21/23 (far/alm 3.7e-2 run to run).
  With all round-4 memory changes and the warm-up off (`l26d/`): again 7/7, 4/4, 21/23.
- **Out of core vs in core at level 26** (`l26ooc/`: every convolution level OOC, root + finest DeepDisp level host-resident on all 4 chains, table
  streamed): DeepDisp identical given the same densities; the 1e-15 density change of the OOC convolution flips Float32 roundings: xrel 1.0e-8, p 4.4e-8,
  prel 2.6e-7, table frame ≤ 9.4e-9, shell ≤ 2.0e-7, alm_lattice 1.4e-9 (round-3 accuracy class: xrel 7e-9, prel 5e-7).
- **Level 27** (`l27/`, noise from the 64/32-thread MUSIC) vs round 3 (`p17/prep_fast3/full/`): ics_tiers bit-identical; xrel 1.1e-9, p 4.5e-9, prel 2.7e-8,
  frame ≤ 1.6e-14, shell ≤ 2.8e-13, alm_lattice 2.0e-9 (the finest convolution level now goes out of core at the 24-GiB conv budget). 452 s GPU stage.
- **Convolution OOC vs in-core** on the real level-28 dump: ≤ 8.3e-15 relative, 20 levels × 2 TFs (`scripts/icfast/test_conv_ooc.jl`, 60/60).
- **MUSIC split threads:** level-26 noise of the split build (64 cell threads) is **bit-identical** to the old build at 32 threads (all 18 levels + tf tables).
- Unit tests (`scripts/icfast/test_fast4_gpu.jl`: 135/135 IC-fast 4 assertions, plus the included round-2 geometry / KA-oracle sets 49/49): host-resident levels and root == in-core chain (bit-identical; CPU-oracle error unchanged),
  slab size independence, multi-field sweep with host levels + offload == in-core (bit-identical), streamed table: direct sum and R_valid bit-identical,
  rem/img within Float32 deposit order (Δalm ≤ 1e-6 |alm|). StreamFFT kmul test (12 new assertions).

## 6. Speed items

- **(i) MUSIC 64 cell / 32 other threads** (`[execution] panphasia_cell_threads`, `P17_MUSIC_CELL_THREADS`): bit-identical noise. On 8 NUMA nodes with
  `OMP_PROC_BIND=spread` the 32-thread FFT/build phases slow down (L26: cells 36 → 20 s, FFT+build 35 → 52 s, no net gain); with `OMP_PROC_BIND=close`
  (the 32-thread team packed on 4 nodes) L26 noise 82 → **75 s**, L27 184 → **145 s** (cells 117 → 65 s). Launchers: `P17_MUSIC_CELL_THREADS=64`, 8 nodes,
  `P17_MUSIC_BIND=close` (`icfast/r4/music_stage.sh`); `prep17_fast.sh` keeps 32 threads / 4 nodes unless set.
- **(ii) FFT-friendly padded grids** (`DEEPDISP_KA_SMOOTHPAD=1`: smallest 7-smooth P' ≥ P with P'/2 smooth, cubic levels, ≤ +25 %; e.g. 818 → 882,
  1010 → 1050, 3120 → 3136): implemented, **not measured** (GPU budget) and therefore **opt-in**; its accuracy against the ~1e-6 DeepDisp budget is open.

## 7. Memory: measured ledger, the particle floor, savings

Instrumentation: `prepare17.jl` writes `mem_timeline.csv` (1 s: stage, DeepDisp level/field tag, VmRSS, pinned pool bytes, device) and `ledger.csv`
(every large array: tag, name, eltype, shape, bytes measured with `sizeof` / `Base.summarysize`, host / pinned, alloc / free / live). Level 28 (`l28final/`):

**Peak 1060 GB at t = 2063 s (DeepDisp level 28, inside order-2 chain, ψ2 solve).** Live at that instant (measured):

| item | type, shape | GB | where |
|---|---|---|---|
| StreamFFT out-of-core pools (spectrum H + 3 output spectra of P = 3120, staging) | ComplexF32 | 378 | pinned |
| the host level's fields: ψ (3), T (6, freed with `GC.gc(false)` only after S), Sw, ψ2 (3) | Float32 1560³ × 13 | 198 | host |
| gathered source blocks, all chains, both fields, levels 10–27 (+ level 28 growing) | Float64 3 × n_e | 121 → 215 | host |
| tier geometry inside / outside (sel Int64 + qm 3×Float64) | 19 levels | 26 + 69 | host |
| waiting chains' carried footprint states (780³ × 14 / 10 per chain) | Float32 | ~65 | host |
| MUSIC δ of level 28, inside + outside (levels ≤ 27 already freed) | Float64 1560³ × 2 | 61 | host |
| δ/D copy of the level | Float64 1560³ | 30 | host |
| **sum of the ledger** | | **≈ 950** | |
| unexplained (GC slack of just-dropped level arrays, Julia runtime/code, allocator) | | ≈ 110 | |

Other stages: convolution 318 GB (all levels' Float64 densities 2 × 79 GB + the level-28 noise 2 × 31 GB + Path B pools 104 GB pinned); after DeepDisp
NestedSources inside 93 GB + outside **244 GB**, NestedSetup indices/weights 68 GB, table pinned chunks 57 GB, particles (xrel, p, prel, qrel Float64, V, level
Int64) **93 GB** — table stage 795 GB. Before the round-4 memory changes the DeepDisp peak was **1329 GB** (`l28m10/`, within ~130 GB of the free-memory
headroom); the changes made since (δ of each level freed after its last chain, the pinned pools released before the assembly, blocks freed slot by slot,
selections freed, a GC after every chain-level step) are bit-identical and brought it to **1060 GB**, the table stage 994 → 795 GB.

**Elements materialized (level 28):** outside 2.163e9 + inside 0.827e9 = **2.99e9** source elements (113 B each as NestedSources + 80 B as blocks during the
sweep + 32 B geometry), of which only n_N = 8.27e8 are particles and n_S = 1.9e5 the table shell; 1.34e9 outside elements exist only for the table
(inner 6.08e8 + remainder 8.37e8, the remainder ~all of the 1.07e9-cell root).

**Floor.** Particle storage: 8.27e8 × (Float32 x, v + Int8 tier = 25 B) = **21 GB** (the written ics.h5 is 92.6 GB = 112 B/particle: Float64 xrel, p, prel,
qrel, V, Int64 level). Minimal working sets: MUSIC 6 × the largest Float64 noise patch (184 GB; PANPHASIA's 5 component arrays + R); DeepDisp one level and one
chain at a time: the finest level's δ (Float32 15 GB) + ψ, ψ2 (91 GB; T only as a source of S, formable slab-wise) + Path B pools (one output group: 122 GB
pinned, half with y-pruning) ≈ 230 GB, plus the particles' gathered ψ in Float32 (30 GB) and the table accumulators (meshes + partials, < 5 GB). A pipeline
at **~300 GB** for level 28 is conceivable, i.e. ~14× the particle floor (MUSIC excluded); the current peak is **50×**.

**Ranked savings at the 1060 GB peak** (not yet implemented unless marked):

| # | item | saved at the peak | effort | accuracy risk |
|---|---|---|---|---|
| 1 | Path B output groups of 1 (host budget per output) and y-pruning of pass 2/3 | 120 GB (+~150 GB with pruning) | small / medium | none (same transforms) |
| 2 | **no table-only elements** (§8): the far field from per-level grids | ~150 GB here, ~300 GB at the table stage; 1.34e9 elements never formed | large | summation order only |
| 3 | host level: never hold T (S formed in the T solve's pass 3 slab by slab), free fields with an explicit `GC.gc(true)` | 91 GB | medium | none |
| 4 | Float32 gathered blocks (`P17_GATHER32`, implemented, off: one discrepancy at level 26 to be re-tested now that the warm-up race is gone) | 107 GB | done | bit-identical in the unit test |
| 5 | drop the geometry's qm (recompute from sel at assembly) | 72 GB | small | none |
| 6 | store δ/D as Float32 after the convolution (what the device consumes) | 46 GB here, 79 GB at the convolution | small | ac/af sums at 1e-8 |
| 7 | waiting chains' states as Float32 on disk-backed mmap | 65 GB | small | none |
| 8 | particles written as produced, Float32 x/v + tier (ics format change; BlockAMR reader) | 70 GB at the table stage, file 93 → 23 GB | medium | Float32 xrel ~3e-4 dx_f |
| 9 | freeing densities after the convolution (done: per level after their last chain) | (done) 79 GB | done | none |

## 8. "No table-only elements" (T. Abel): audit and design (not implemented in this round)

What the table and frame read from outside zone N (`generator.jl` `nested_setup`, `gpu_far_fields_nested`, `nested_valid_range`, `nested_mean_psi`):
- **frame:** `nested_mean_psi(src_out, R_T)` — the mean ψ of the zone-N elements of the OUTSIDE (filtered) field (zone N only);
- **shell:** the zone-S elements (R_N ≤ s < R_S, 1.9e5) with their ψ;
- **far field a_lm(D):** zone F = s > R_S − t/2 with weight 1 − W_S: the *inner* part (T_out weight) as a direct multipole sum plus the image correction
  on a 3 × 48³ mesh, the *remainder* (1 − T_out) deposited on an M³ = 54³ PCS mesh, at 32 D nodes and the lattice pass; positions
  x = q + Σ_o w_o(D)(ψ_o + bulk_o − frame_o);
- **mesh / validity:** `_nested_rmin` (minimum remainder radius over D) and `nested_valid_range` (r² extrema of zone N and F over 120 D values).
Zone N enters the far field only through the frame; the 1.34e9 table elements are zone F.

Design: accumulate zone F per level during the DeepDisp sweep, from the level's device fields, without element arrays — the provider already has, per
level, the gathered selection; instead of returning 3 × n_F blocks for zone F it would (a) deposit / direct-sum them into per-node accumulators (33 × 54³ and
3 × 48³ meshes, the 625-coefficient partials) on the device, and (b) keep per-level running extrema for the valid range and r_min. Two points need care:
the frame offsets (V_level − V_finest, bulk) are known only after the finest level — the per-level contributions are linear in a uniform shift only for the
deposits' centring, so the zone-F ψ of each level would be kept as Float32 grids (or the three outside chains run first and the table accumulated in a
second short sweep); and the three outside chains of a level must be combined, so their zone-F fields have to coexist for that level. Expected: elements
materialized ≈ n_N + n_S (8.27e8 + 1.9e5) instead of 2.99e9; peak at the table stage −300 GB, at DeepDisp −150 GB (with #1 and #3: ~600 GB total).
Validation plan: table (a_lm, shell, frame, alm_lattice, l ≥ 2 far field) vs the current path at levels 26/27 within the Float32 deposit tolerance
(Δalm ≤ 1e-6 |alm|, frame / shell ≤ 1e-7), particles bit-identical.

## 9. Planner (`ZoomLPT.ic_layout`, `ic_layout_meta`, `ic_plan`, `print_plan`; `scripts/icfast/icplan.jl`; calibration `icfast/r4/plan_cal.jl`)

The planner reproduces the layout rules (and refuses layouts that break them), selects per stage what stays in core and what streams (the run-time rules),
and predicts host / pinned / device peaks and the wall time; host terms are the array bytes of §7 scaled per stage by the level-28 measurement (MUSIC 0.98,
convolution 1.28, DeepDisp 1.34, table 1.30). It refuses plans over any budget.

| level | layout | conv OOC | DeepDisp host | table | peak host / pinned / device | wall | verdict |
|---|---|---|---|---|---|---|---|
| 28 (measured counts) | lmin 10, 9 tiers, finest 1560³ | 10, 27, 28 | 10, 26–28 | streamed, 22 chunks | 1060 GB / 243 GB / 40 GiB (measured 1060 / 378 / 47.7*) | 42 min (measured 47.5) | OK |
| 29 (estimated counts) | lmin 10, 10 tiers, finest 3094³, coarse 1004³ | all | all | streamed, 93 chunks | 6.3 TB / 725 GB / 277 GiB | ~6 h | **REFUSED** |

**Level 29 does not fit the 1.4-TB host with this pipeline**, and the dry run stops at the planner: MUSIC's PANPHASIA alone needs 1.42 TB (6 Float64 arrays
of the 3114³ noise patch), the densities 2.1 TB, DeepDisp 6.3 TB, and the finest level's carried footprint state (14 × 1549³ Float32 = 208 GB) does not fit the
device. The largest level that fits is **28**. Level 29 needs: PANPHASIA in z-slabs (MUSIC), Float32 densities streamed level by level into DeepDisp, the
footprint state and coarse solves out of core, and §8 + savings 1/3/5/6; with all of them the planner's terms give ~1.2–1.5 TB, borderline.

## 10. Tests, suites, GPU time, problems

- New tests: `scripts/icfast/test_fast4_gpu.jl` (135 IC-fast 4 assertions + 49 included), `test_conv_ooc.jl` (60 on the level-28 dump), StreamFFT kmul (12, not executed: see Suites).
- Suites: **ZoomLPT 701 pass / 2 broken** (the pre-existing GPU-subprocess skips; CPU-only run, `CUDA_VISIBLE_DEVICES=`). The StreamFFT suite did **not run**:
  its `scripts/gpufft` environment fails to load FFTW (environment, not a test failure), so the new kmul assertions are unexecuted there; the kmul path
  is exercised by `test_fast4_gpu.jl` (host levels/root, 135 pass) and `test_conv_ooc.jl` (60 pass). BlockAMR (code unchanged) not re-run (GPU budget).
- **GPU time: ≈ 5.0 h** (level 28: two complete runs 47 + 47 min and four failed attempts ≈ 70 min: the layout stop, two device OOMs, the finalizer crash, the
  swap-bound run; level 26: 7 runs ≈ 28 min incl. the warm-up bisection; level 27 8 min; tests and the conv test ≈ 45 min).
- Open: Path B pools (378 GB pinned at level 28) are the largest single item; the warm-up race is avoided, not explained; `P17_GATHER32` and
  `DEEPDISP_KA_SMOOTHPAD` need their measurements; §8 is designed, not built.

## 11. Follow-up (P18 session, 18 Nov 2026): the StreamFFT / GPU-subprocess test environments

**Cause.** `Manifest.toml` is gitignored repo-wide (`.gitignore`: `Manifest.toml`, `lib/*/Manifest.toml`), and nothing instantiated
`lib/ZoomLPT/scripts/gpufft` or `scripts/gpu_gen` in this worktree: `using FFTW` there failed with *"Package FFTW is required but does not seem
to be installed — run Pkg.instantiate()"*. That is the "fails to load FFTW" of §10, and the reason the two ZoomLPT GPU-subprocess tests skipped
(`!isfile(joinpath(envdir, "Manifest.toml"))` → `@test_skip`). Ruled out: an FFTW_jll vs AOCL clash (with the aocl module's
`/opt/aocl-linux-gcc-3.1.0/3.1.0/lib` on `LD_LIBRARY_PATH`, `Libdl.dllist()` shows only the JLL artifact's `libfftw3.so`/`libfftw3f.so`: the JLL
dlopens by absolute path), a `[sources]` key missing from `[deps]` (all present), a precompile-cache mismatch (none once instantiated).

**Fix** (commit c02e6cd5):
- `lib/StreamFFT/test/Project.toml` — the suite's own environment (CUDA, FFTW, StreamFFT via `[sources] = ".."`, Test), per the CLAUDE.md
  rule; run `julia --project=lib/StreamFFT/test -t 8 lib/StreamFFT/test/runtests.jl` (instantiate once in a fresh worktree; the header says so).
- `lib/ZoomLPT/test/gpuenv.jl` — `gpu_env_ready(envdir)` instantiates a missing subprocess Manifest once (offline resolve against the depot;
  `ZOOMLPT_GPU_ENV_INSTANTIATE=0` opts out), `gpu_free_mib()` treats `CUDA_VISIBLE_DEVICES=""` as no GPU; the skip message names its reason.
  Used by `test_deepdisp.jl` (gpufft) and `test_generator_gpu.jl` (gpu_gen).
- The round-4 kmul test had never run: `host_budget = 1` (meant to force output groups of one) fails the up-front *"spectrum plus one output"*
  check. It now uses the smallest budget the check admits (`estimate_bytes(...).host_one_out`) and asserts the group count through a new
  `B_groups` stat (1 group unbounded, 3 at the minimum). Note for saving #1 of §7: Path B forms its output groups from the outputs' bytes
  alone (the resident spectrum H is not subtracted), so `host_budget` bounds H + one group only approximately; production
  (`DEEPDISP_*_HOST_GIB = 200`, 2 outputs per group at level 28) relies on that behaviour, so it was not changed.

**Suites:** StreamFFT **112/112** (incl. the 16 kmul assertions; 114 with §12's test); ZoomLPT **704/704, 0 broken** (was 701 + 2 broken: the GPU
DeepDisp subprocess (52 assertions inside) and the GPU table generator subprocesses now run and pass).

## 12. Follow-up: the kernel warm-up race (P18 session)

**Reproducer** (`lib/ZoomLPT/scripts/icfast/race_repro.jl`; data `icfast/race/`). The round-3/4 level-26 noise dumps had been deleted, so the
dump was synthesised with the real level-26 layout (`l26old/music_noise/meta.txt`: levels 9–26, top grid 512³, patches 288–424³, the real TF
tables; Gaussian noise, 4.7 GiB). `music_conv` (in-core at level 26, the round-3 path) runs sequentially (twice: deterministic) and with a load
started 2 s before it on another task; every level of both TFs is compared bit for bit with the first sequential run.

| concurrent load (another task) | convolutions | corrupted |
|---|---|---|
| none (sequential) | 6 | 0 (bit-identical, run to run) |
| `ka`: the warm-up's KA DeepDisp chain (root + 3 levels, order 2 and 1, resident and parity routing via `KA_FFT_BUDGET`), first-call compilation included | 3 | 0 |
| `gc`: device allocation / free / `GC.gc` storm (finalizers of the main task's objects run on the load task) | 1 | 0 |
| `fft`: CUFFT plans of the convolution's own sizes created, executed and dropped (GC) on the load task, CUDA.jl's release | **8** | **3** — whole levels, e.g. tf1 L22 2.4e7 elements rel 1.9; tf2 L26 7.2e7 elements rel 8e12; tf1 L25 rel 8e5 |
| `fft` with the fix below | 8 | **0** (3038 ordered releases) |

**Cause.** CUDA.jl 5.11 caches cuFFT handles process-wide (`CUFFT.idle_handles`, a `HandleCache` keyed by context, types, dims and region).
`unsafe_free!(::CuFFTPlan)` — run by the plan's finalizer, i.e. by whichever task triggers a GC — pushes the handle back **without ordering
against the plan's stream**; `cufftGetPlan` pops it for the next plan of the same key on *any* task, does `cufftSetStream(handle, stream())` and
the new plan executes while the previous execution may still be in flight. Both use the handle's single internal (auto-allocated) work area.
On one task with one stream this is harmless (stream order), which is why every sequential run is bit-identical; it needs two streams
(two tasks, or a task stream and StreamFFT's slot streams) creating plans of the same key. CuArray memory is NOT the problem: CUDA.jl frees
on the stream that last used the memory and synchronizes on ownership changes (the `gc` load is clean).

**Fix** (`lib/StreamFFT/ext/StreamFFTCUDAExt.jl`): a more specific `Base.push!` for the CUFFT handle cache (a new method, not an overwrite;
it then `invoke`s CUDA.jl's generic one) that calls `cuCtxSynchronize()` before the handle becomes reusable — a blocking driver call, so safe
inside finalizers (the round-4 crash *"attempt to switch to exited task"* came from a yielding call in a finalizer). Releases are per plan
(hundreds per pipeline), so the cost is small; with the fft load the convolution even got faster (9.5 vs 11–30 s: no corrupted retries of the
work area). `STREAMFFT_CUFFT_SAFE_RELEASE=0` restores CUDA.jl's behaviour (tests). Active in every process that loads StreamFFT with CUDA
(ZoomLPT, the IC pipeline, run17 via ZoomLPT).

**Enforced exclusion** (`src/deepdisp_ka.jl` `_ka_owner!`, `ka_release_owner!`): the DeepDisp chain steps also share process-global routing
state — they read `KA_FFT_BUDGET`, `KA_HOST_N`, `KA_DEVTOT` and the lazily-read env switches, and `ka_level!` *writes* `KA_FIELDS` (the routing of
the level's own resident vs parity vs host solves); `warmup_gpu` flips `KA_FFT_BUDGET` / `KA_HOST_N` from its task. Two tasks stepping chains at
once would route each other's solves (different round-off, or an OOM). `ka_level!`, `ka_root!`, `ka_level_host!`, `ka_root_host!` now error when
called on a task while another live task owns the sweep; the owner passes on when the old task has finished (the warm-up is fetched before
the main sweep) or explicitly.

**What is and is not established.** The CUFFT mechanism is real, reproduced and fixed. Whether it produced the historical level-26 differences
(1e-6 … 0.9) is **not proven**: the original warm-up's plans (32³ levels, pads, the 3/2 root resize) share no key with the in-core level-26
convolution (512³, 288–424³, coarse blocks 144–256³), and the plain KA warm-up load is clean here; the original dumps are gone, so the exact
historical run cannot be replayed. `P17_WARMUP` therefore **stays off by default**; re-enabling it needs one level-26 GPU stage with the
warm-up on, compared with `l26d` (≈ 5 GPU-min plus a MUSIC noise run).

**Other concurrent paths checked for the same pattern:**
- *StreamFFT Path B (3 slot streams):* every slot creates its own plans inside `CUDA.stream!(slot.stream)` and keeps them in `slot.bufs` for the
  pass (live plans hold distinct handles); `freeslots!` synchronizes each slot stream before dropping them; host staging buffers are reused only
  after `CUDA.synchronize(slot.stream)`. Clean; slot-plan releases are now ordered as well.
- *ADR-0009 executor (StEngine, particle stream):* only copies run on the H2D/D2H streams (no FFTs); tile / chunk buffers are created before
  the pass and persist (S7's fix of the zero-fill race), event-ordered `evh/evc/evf`; pointer conversions mark the task stream as owner, so a
  free of a tile buffer would be ordered on the task stream, not the copy stream — safe only because the buffers live as long as the stream
  store and `_ps_sync!` precedes host reads (unchanged, noted). BlockAMR's other tasks (async table builds, regrid workers, the movie encoder)
  are host-only; the movie hand-off waits on events.
- *Table ‖ `nested_valid_range` ‖ `make_ics` (P17_OVERLAP):* the valid range is CPU by default; with `P17_VR_GPU=1` it runs reductions (no
  CUFFT) on its own task stream and arrays — safe under the stream-ordered allocator. Shared mutable state there is instrumentation only: the
  memory ledger (`DD.ledger!` from `make_ics` and the main task) and prepare17's `MEM` dict (the 1 s sampler task and `tic`/`toc`) are mutated
  from two tasks without a lock (a Dict race; can corrupt the ledger / crash the sampler, not the outputs) — not fixed here (prepare17.jl is
  shared with the PANPHASIA work).
- *DeepDisp's own host tasks:* `prefetch_fits` builds QR entries on a host task under `_QR_LOCK`, but `harm_basis` (`_HARM`) and the CPU
  `harmfit_eval` (`_QR_CACHE` / `_DESIGN_CACHE`) touch shared Dicts without that lock; on the KA path both tasks only insert the same key
  (`harm_basis(17)`), so this is benign in practice but unsynchronised (noted).

**Tests:** `scripts/icfast/test_race_gpu.jl` (4: ordered release at 288³ with a same-key load task; a chain step on a second live task errors;
explicit hand-over works; the main task resumes after the other finished), StreamFFT smoke test of the ordered release across tasks (160³;
the unordered case did not corrupt at that size, so it is reported, not gated). GPU time for §11–12: ≈ 35 min.
