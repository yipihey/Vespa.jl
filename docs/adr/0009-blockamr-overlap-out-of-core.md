# ADR-0009: BlockAMR — overlap of transfer and compute, host memory as the capacity limit

- Status: Accepted (implementation in progress, branch `blockamr-overlap`)
- Date: 2026-11-16
- Deciders: T. Abel
- Extends: ADR-0001 (architecture: fixed-point positions, single host), roadmap Track E (E0/E1), ADR-0008 (deep zooms: the first consumer)

## Goal

BlockAMR must keep the GPU busy on problems whose state is far larger than device memory, with host RAM (2 TB here) as the capacity limit. When a problem fits on the device, the code must be at least as fast as now. When it does not, the throughput loss must be bounded by PCIe bandwidth, with transfer hidden behind compute wherever the arithmetic intensity allows.

**Metrics** (measured by `bench/overlap/`, reported by `memory_report`/`timer_report`):

- **GPU busy fraction:** wall time with a kernel running, divided by wall time.
- **PCIe bytes per step** and the **achieved overlap:** transfer time hidden behind kernels.
- **Host waits per step:** blocking device→host reads and synchronizations.

## State before this ADR (July 2026 Phase 0/0.5, commits 2c7e15c9…4c210894)

- **Out-of-core is CUDA unified memory with whole-level prefetch/evict on the compute stream.** That serializes PCIe and compute. `cuMemPrefetchAsync` to host is a no-op on this driver, so eviction does not free the device. The Phase-0.5 verdict was already "pivot to explicit pinned staging (Phase 2)"; this ADR is that pivot.
- **Particles are one unsorted SoA tiled by index range.** Every tile touches every block; the gather is level-outer/tile-inner, so the SoA is read once per level.
- **MG uses dense bounding-box pyramids per cluster.** This dominates memory (the 14.8 GiB OOM, P12) and cannot be streamed.
- **Host waits inside every step:**
  - Rmax `maximum`;
  - the `bad` counter readback;
  - `sum(mass)`;
  - MG convergence checks;
  - host-side regrid every `regrid_every` steps with the GPU idle.
- **HybridZoom uses a global KDK:** every level and tier every step.

## Decisions

1. **Pinned staging executor replaces managed memory as the out-of-core path.** `:managed` stays as a legacy mode.
   - Host pools are pinned, pooled and first-touched on the GPU's NUMA node (6).
   - The device holds K chunk slots.
   - A chunk is a Morton-contiguous range of one level's blocks.
   - Three streams carry H2D(i+1), compute(i) and D2H(i−1), ordered by CUDA events with no host synchronization. Reuse the StreamFFT engine patterns (`lib/StreamFFT`): pooled pinned buffers, NUMA binding, direct DMA.
   - Inline ghosts make a filled chunk self-contained for stencil kernels. Ghost fill becomes an export/import pass through a device-resident face buffer.
2. **Residency follows touches per byte.** Under subcycling, level l is touched 2^l times per root step: keep the hot, small fine levels resident and stream the cold, large coarse ones. Classes a phase does not read never move (gas pools in gravity-only phases).
3. **Particles are sorted by owner block in Morton order at regrid.** A particle tile = the particles of one block chunk. A fused per-chunk pass does deposit/gather/kick/drift, so each byte crosses PCIe once.
4. **Streamed bytes are compact.**
   - Particles: block id plus 16-bit fixed-point offsets in the block (ADR-0001), and f16 velocities with per-block power-of-two scales, about 12–14 B instead of 28 B.
   - Gas: stays f16.

   Precision must be shown not to change the physics: the gates in the existing tests, plus a P15-checkpoint comparison.
5. **Gravity becomes stream-friendly.**
   - Block-sparse MG on the block pools replaces the dense per-cluster pyramids.
   - Communication-avoiding smoothing: deeper halos and several sweeps per chunk visit.
   - The isolated topgrid FFT goes through StreamFFT's out-of-core path when it does not fit.
6. **No host waits inside a step.**
   - Reductions run on the device and are read one step late via an async copy and an event.
   - Constant sums are cached.
   - Regrid (topology, tables) is built on CPU threads concurrently with the GPU step and swapped at the step boundary.
7. **Per-tier time bins in HybridZoom (opt-in):** coarse tiers kick and drift less often. This is a physics change, so it is validated against the P15 run before becoming a default.
8. **A cost model** (bytes, kernel time, achieved overlap per phase) chooses the chunk size and K and decides residency. The GPU busy fraction is reported.

## Rules for the implementation

- Every stage keeps the existing path as the reference, with a bit-identical test where the arithmetic is unchanged, or a stated tolerance where it is not (compact particles, time bins).
- Every stage keeps the full BlockAMR suite (CPU+CUDA) green.
- **Acceptance benchmarks:** (a) in-core, a P15 checkpoint for N steps; (b) out-of-core, a synthetic DM+gas hierarchy of about 2× device memory. Both are run before and after each stage.
- The A6000 is shared:
  - one GPU job at a time, `JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB`;
  - Float32 on the device;
  - FFTW threads 1, never MKL;
  - large data only under `/zpool/nvme/data/tabel_scratch/`.

## Stages

S0 instrumentation and baselines → S1 host-wait removal and concurrent regrid → S2 sorted, compact particles and the fused per-chunk particle pass → S3 the pinned staging executor → S4 the residency policy and per-tier time bins → S5 block-sparse MG, communication-avoiding sweeps and the StreamFFT topgrid → S6 the cost model and auto-tuning → rerun ADR-0008 P16 with the new code.

Results are appended per stage below.

## Results

### S0 — instrumentation and baselines (16 Nov 2026)

Instrumentation (all opt-in; off = one `Ref` test per site):
- `enable_instrumentation!` / `instrumentation()` / `instrumentation_report` (`src/instrument.jl`): host waits per site (`_hw!`, `_hwa!` at
  every host-read reduction and readback in HybridZoom, the MG solve, regrid, `max_signal`/`max_accel`, `to_host`), H2D/D2H bytes and counts
  initiated by BlockAMR (`to_device`, `to_host`).
- Phase timers (`enable_timers!`) now cover HybridZoom (`:hz_frame`, `:hz_rmax`, `:hz_deposit_top`, `:hz_shell_bad`, `:hz_lathole`, `:hz_topsolve`,
  `:hz_ldeposit` and `:hz_lsolve` per level, `:hz_gather`, `:hz_tiergather`, `:hz_frameforce`, `:hz_kick`, `:hz_drift`, `:hz_regrid`, `:hz_movie`),
  the regrid sub-phases (`:rg_flag/rebuild/compact/tables/phi`, nested inside `:hz_regrid`) and the MG cluster cache (`:mg_cache`).
- `profile_device(f)` (CUDA ext): CUPTI device timeline → busy fraction (union of kernel intervals / wall), synchronizing driver calls (the ground
  truth of host waits), launches, H2D/D2H/D2D bytes, top kernels and API calls.
- `lib/BlockAMR/bench/overlap/`: `bench_incore.jl` (benchmark (a)), `bench_ooc.jl` (benchmark (b)), `BASELINE.md` (all numbers, how to run).

Baselines (details in `bench/overlap/BASELINE.md`):
- (a) The late-run checkpoints are the last steps of each run, so (a) restarts from the late snapshots: N1 z = 12 (step 672), M1 z = 13 (step 655).
  The restarted N1 hierarchy and step cost match production to 0.2 % / 8 % once the static levels freeze the IC positions and the regrid is iterated
  to convergence (a naive restart builds a 40 % smaller hierarchy and runs 2× too fast).
- **N1: 2.44 s per step (1.73 normal, 4.56 on the every-4th regrid step).**  MG level solves 1.63 s/step (L4 0.70, L5 0.64, L3 0.26); regrid 1.65 s
  + MG cluster-cache rebuild 1.02 s per regrid, host-only with the GPU idle = **31 % of the wall**; movie tap 0.18 s/step.  **GPU busy 0.58**,
  37 k kernel launches per step (the MG is launch-bound: ~250 launches per V-cycle, 160 of them the coarsest grid's `nub = 80` RB sweeps),
  **324 host waits per step** (288 of them the two MG convergence reads per V-cycle; 691 synchronizing driver calls), H2D 52 MB/step.
- **The 7–10 s late steps are M1 (NDYN = 2), not N1: 9.3 s per step, of which the finest-level (L6) MG solve is 7.5 s.**  L6 falls apart into ~53
  small clusters that each run to the 60-cycle cap without reaching `mgeps`: 3 k V-cycles, 634 k launches per step, GPU busy 0.29.
- (b) Synthetic W-cycle under `:managed`: 0.8× of device memory 5.4 s per root step vs 2.3 s in device mode (managed costs 2.3× even when it fits:
  host-preferred advice + per-level prefetch/evict move 60 GB per root step); 1.05× 9.1 s, 130 GB; **1.9× (74 GB pools + 9.5 GB pyramids) 83 s
  per root step, 1.7 TB over PCIe — 7× the ideal per-substep streaming volume** (228 GB per direction); 69–73 host waits per root step.

### S1 — no host waits inside a step, concurrent regrid (16 Nov 2026)

Switches (`src/overlap.jl`; `set_overlap!(:ref | :s1)`, `set_overlap!(; kw...)`, ENV `BAM_OVERLAP=ref|s1|-switch,…`), all **bit-identical**, all on by default:
- `:nowait` (zoom_hybrid.jl `hybrid_compute_accel!`, `_dyn_external_accel!`, `_zero_mean_accel!(hz)`; zoom_external.jl `_rev2_k!`): Rmax never leaves the
  device (a 1-thread kernel forms Rev² with the host arithmetic, `_ext_pot_k!` reads it from device memory); the edge counter `bad` is copied into a
  pinned buffer and checked at the next force evaluation / `hybrid_check!` / the output readers (`LaggedRead`; the error names the evaluation's a);
  the dynamic-frame force is three device reductions read back once (4 waits → 1; the frame is a host-integrated KDK particle, so one read per force
  evaluation is a true dependency); the zero-mean option runs fully on the device; Σm is cached (`invalidate_mass_cache!`; `set_tiers!` invalidates;
  regrid does not touch masses).
- `:cache` (gravity.jl `_proint_table!`, particles.jl `dm_from_parent!`): topology-keyed MG interior-seed and dm-injection tables.
- `:mgpipe` (gravity.jl `_mg_cluster_pipe!`): the masked-MG convergence test of cycle block i is read (pinned async copy + event) while block i+1 —
  launched speculatively behind a D2D φ snapshot — already runs; "stop" restores the snapshot.  Same decisions, same bits.  The entry r0 and ‖rhs‖
  come back in one read.  Cost: one φ copy per block (16 GB/step D2D on N1, ~25 ms) and one discarded block per solve.
- `:mgfuse` (gravity.jl `_mgd_coarse_k!`, GPU only): the coarsest MG level's 2·nub RB passes in one single-workgroup launch (`@synchronize` between
  colours).  Found by S0, not in the plan: −61 % launches on N1, −76 % on M1.
- `:asyncregrid` (regrid_async.jl; regrid.jl `defer_tables`): **no lag** — the reference already regrids at the start of step n+1 from the positions
  at the end of step n, and so does this.  The topology change stays on the calling thread; the per-level host builds (sibling/face/prolong/restrict
  tables, geometry, particle lookup, interior seed, dm injection, MG cluster geometry — the cluster cache was split into `_mgd_clusters_host`/
  `_mgd_clusters_device`) are spawned per level and per table and installed (uploads on the compute stream, by the main task; workers never touch
  the device) when the force evaluation first reaches the level (`_ensure_tables!`).  The reference's regrid-time φ ring refresh is skipped: under
  HybridZoom's `init = :parent` solves everything it writes is overwritten before it is read.  Gas (W-cycle) regrids keep the synchronous path.
- `_devreduce!` (overlap.jl, CUDA ext): GPUArrays' full `mapreduce` without the final scalar read — same init, same `mapreducedim!`, same bits.
- Under `:managed` memory `:mgpipe` and `:mgfuse` are off unless `set_overlap_managed!(true)`: at 1.9× oversubscription they made the root step 2× slower.

Tests (`test/test_overlap.jl`): `_devreduce!` == `mapreduce` (6 reductions), `LaggedRead`, counters/bytes, instrumentation on == off, every switch alone
and all together vs `:ref` on a synthetic HybridZoom (dynamic regrid, masked MG, dynamic frame) and with the MG variants (`BAM_MGCHECK`, `BAM_MGEPS2`,
`BAM_MGEPSREL`, split clusters, `BAM_MGMAXCYC`), zero-mean acceleration, the cached mass sum, the lagged edge error, the managed guard, and an
atomics-free MG fixture on which `:mgpipe`/`:mgfuse` are bit-identical on CPU and CUDA.  CPU (one thread) comparisons are `==`; GPU HybridZoom runs are
compared within the reference's own run-to-run spread (the CIC deposits use device atomics, so two reference runs already differ in the last bits).
Full BlockAMR suite, CPU + CUDA: 1547/1547 at the start of S0, **1689/1689** at the end of S1 (142 new).  GPU time used by S0+S1: ≈ 1.9 h (budget 1.5 h;
the CUPTI processing of M1's 2.5 M kernel records and the longer suite took the excess); no nsys timeline was taken.

Results (before → after, `bench/overlap/BASELINE.md`):
- **N1: 2.44 → 2.03 s per step (−17 %)**; normal steps 1.73 → 1.64, regrid steps 4.56 → 3.19 (exposed host regrid 2.8 → 1.5 s per regrid);
  GPU busy 0.58 → 0.70; launches 37.2 k → 14.5 k per step; synchronizing calls 691 → 208 per step; site-counted waits 324 → 156, of which 138 are
  MG reads that overlap a running cycle (the device does not drain).
- **M1: 9.3 → 4.7 s per step (timer segment; plain 10.8 → 5.0, −2×)**; busy 0.29 → 0.59; launches 634 k → 153 k; synchronizing calls 12.5 k → 231.
- (b) at 0.8×: 5.4 → 5.7 s (noise; MG reads 49 → 31 per root step); at 1.9× see the managed guard above (guarded configuration not re-measured).

What S2–S6 should know:
- **Where the in-core time goes now:** N1 1.64 s normal steps are 70 % level MG (L4+L5 1.16 s), 12 % movie tap (0.2 s/step, host compression +
  12 readbacks — make it asynchronous), regrid 1.5 s exposed per regrid (≈ 0.6 s topology change on the main thread + ≈ 0.8 s of table builds not
  yet hidden); on M1, L6 MG is 73 % of the step.
- **The MG is the in-core bottleneck, and it is launch- and convergence-bound, not bandwidth-bound**: many small clusters per level each with its
  own pyramid, cycling to the cap.  S5 (block-sparse MG; all clusters of a level in one launch; communication-avoiding sweeps) matters most for
  in-core speed — more than S2–S4.  A cheap intermediate: batch the clusters of a level into one launch per pyramid stage.
- **Contradictions of the ADR's "State before":** the host waits per se cost little (~20–50 µs of drain each, < 3 % of the step on N1); what kept
  the GPU idle was host-only regrid work (31 % of N1's wall) and kernel-launch overhead (37 k–634 k launches per step).  Busy fraction is the right
  metric; "host waits per step" is a proxy.  Rmax and `sum(mass)` were single waits per step, not a cost.
- **Managed memory is worse than the ADR assumed:** 2.3× slower than device mode even at 0.8× of the device, and 7× the ideal PCIe volume at 1.9×.
  S3's staging executor should target ~228 GB per direction per root step for the 1.9× case (≈ 20 s at 12 GB/s, 4× faster than managed).
- Under subcycled W-cycles L2 (the largest level) dominates every phase at 1.9×; residency (S4) should stream it and keep L0/L1 resident.
- GPU timings are not reproducible bit-for-bit (atomic CIC deposits): equivalence tests on device need a run-to-run spread, or atomics-free
  fixtures.
