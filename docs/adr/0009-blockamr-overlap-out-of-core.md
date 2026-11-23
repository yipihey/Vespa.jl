# ADR-0009: BlockAMR — overlap of transfer and compute, host memory as the capacity limit

- Status: Accepted (implemented on branch `blockamr-overlap`; S0–S6 done, with the restrictions listed in the final summary; S7 general streaming on branch `blockamr-stream`, see "Results S7")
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

### S5 — block-sparse multigrid, communication-avoiding smoothing (16 Nov 2026; done before S2–S4, see S1's findings)

Design (`lib/BlockAMR/src/gravity_bsmg.jl`; selected by `set_mgsolver!(:sparse | :dense)` / ENV `BAM_MGSOLVER`, **default `:sparse`**;
`solve_gravity_level_mg!` dispatches after its unchanged pre-pass — rhs, Dirichlet ring from the parent, `init = :parent` seed):
- **Hierarchy from the blocks** (`_bsmg_host`, O(blocks) on the host, built by the asynchronous-regrid worker): MG level 0 is the level's pool;
  level 1 is one C³ block (C = B/2) per pool block; level k + 1 agglomerates C³ blocks 2:1 (key ÷ 2, keys shifted ≥ 0) with child, parent and
  face-neighbour tables; it stops at the first level where no block has a neighbour (every component is one C³ block, solved by a palindromic
  sweep sequence in one workgroup per block, `_bs_coarsest_k!`).  Stencils read across block faces through the face table; where there is no
  sibling the pool's own ghost is the Dirichlet value — no ghost exchange inside the solve.  Non-B-aligned origins (hand-placed `add_block!`
  offsets; the regrid never makes them) fall back to the dense solver.
- **Galerkin coarse operators for piecewise-constant aggregation** (`_bs_gal1_k!`, `_bs_galc_k!`, on the device): variable-coefficient 7-point
  stencils whose diagonal counts every fine face leaving an aggregate's masked children, including faces into Dirichlet cells, so the coarse
  problem knows where the irregular union ends.  The dense solver's rediscretised coarse grids with the expansive mask put a Dirichlet-0 wall a
  coarse cell beyond the true boundary — the non-contraction that 236f542b's guard catches.  Restriction Pᵀ (sum), correction × ω = 1.6.
- **Defect correction:** r0 = rhs − Lφ once, solve L e = r0 with homogeneous BCs on compact (nb·B³, ghost-free) vectors, φ += e.  The dense
  solver iterates on φ itself, and a f32 φ has a residual floor ~6ε|φ| that is ABOVE mgeps·‖rhs‖ on the deep levels (|φ| ≫ h²ρ) — the other half
  of the 60-cycle cap.
- **All clusters of a level are one system: one launch per smoother / residual / transfer step per MG level, whatever the number of clusters.**
- The symmetric V-cycle (RB pre-sweeps, BR post-sweeps, ν = 2) preconditions **CG** (`BAM_BSMG_KRYLOV=1`, default; `=0` stationary V-cycle).
  CG scalars live on the device; the convergence test (‖r‖∞ ≤ mgeps‖rhs‖∞ over the level + the BAM_MGEPS2/EPSREL legs) is read one iteration
  late while the next is already queued (an extra CG iteration only improves e, nothing is restored).  **Monotone guard kept, on the device**
  (`_bs_guard_k!`): e is applied only if finite, bounded and the explicit defect ‖r0 − L e‖∞ did not grow (or meets tol).  Residual
  replacement was tried and dropped: once the explicit residual sits at its f32 floor, replaced CG diverges.
- **Communication-avoiding smoothing** (`_bs_relax0_ca_k!`, `_bs_relaxc_ca_k!`; `BAM_BSMG_CA=1`, default on GPU for B = 8): all half sweeps of a
  smoothing phase in ONE launch per MG level — one workgroup per block holds the block and its 6 face halos in shared memory, halos frozen for
  the phase (block-local GS, block Jacobi across faces; pre/post pair stays symmetric), ping-pong output so no workgroup reads a partial update.
- Memory: per level the integer tables and the coarse coefficients (≈ 0.75 of one compact fine vector); the fine work vectors (CG: x r z p q
  [+ CA temp]; stationary: x r z; the default under `:managed` memory) are ONE set shared by all levels (`_bs_scratch`).  The cluster cache (`:mgd`, 1 s per regrid on N1) is gone.

Offline study first (`bench_incore.jl BENCH_DUMP=1` dumps one step's level-solve inputs; `bench/overlap/bsmg_offline.jl` runs both solvers on the
CPU): **the production dense solves were not converging, and on the finest levels they were not applied at all.**
- M1 L6: 51 clusters, every one at the 60-cycle cap, none at tolerance (the defect sat at the f32 φ floor).
- **N1 L5 (25.5 k of 25.6 k blocks) and M1 L5 (all 18 k blocks): the monotone guard REVERTED the solve** — the level φ stayed the parent's
  trilinear interpolation.  The converged φ differs from it by 7.7·10⁻⁴ (1.8 % of max|φ|) on N1 L5.  N1 L4 and the L1–L3 solves hit the cap at the
  f32 floor (agreement with the sparse solve 2·10⁻⁷–1·10⁻⁶ in φ, i.e. converged up to that floor).  The P15 runs (ADR-0008) therefore ran with
  their finest level's φ from the parent level on (at least) these steps; worth a look before P16.
- Block-sparse on the same inputs: 7–9 CG iterations to 1e-5 on every level, contraction 0.16–0.19 per iteration (CPU, per-sweep smoothing).
  ω sweep (M1 L6 / N1 L5): ω 1.0 → 12–13 it, 1.3 → 10, **1.6 → 9**, 2.0 → 10; ν = 1 → 15–16, **ν = 2 → 9**, ν = 3 → 7 (same cost per
  solve as ν = 2); stationary V-cycle 11 (ρ 0.25); coarsest sweeps 4 vs 12: no change.

Tests (`test/test_bsmg.jl`): hierarchy tables (child/parent/face symmetry, isolated coarsest, non-aligned → `nothing`); sparse ≡ dense to
tolerance on the compact fixture (φ 2e-5, gradient 2e-3 relative), the fixed-cycle mode, the Schwarz-split stress (dense split to single-block
parts, 10 passes), a percolated sponge (35 %) and a fragmented one (4 %, ≥ 3 clusters); contraction per iteration (CPU CG 0.20 / 0.09, stationary
0.41 / 0.15; CUDA with CA 0.27 / 0.17, stationary 0.53 / 0.32) with zero reverts and caps and the explicit defect at tolerance or its f32 floor;
CA ≡ per-sweep launches to tolerance (CUDA); the non-aligned fallback bit-identical to dense; HybridZoom 7 steps sparse vs dense: positions
6·10⁻⁸ (box units) = the dense solver's own run-to-run spread on CUDA, accelerations 1.7·10⁻⁵ relative.  The S1 bit-identity gates of
`:mgpipe`/`:mgfuse` and the split-cluster gravsolve test now force `:dense` (those are dense-solver features).

Results (`bench/overlap/BASELINE.md`, S5 section):
- **N1: 2.03 → 0.65 s per step (normal 1.64 → 0.38, regrid 3.19 → 1.45)**; level MG 1.2 → 0.11 s/step; cluster cache 1.0 → 0.006 s per regrid;
  launches 14.5 k → 2.3 k per step; synchronizing calls 208 → 96; 10.2 CG iterations per solve, none capped, none reverted.
- **M1: 5.0 → 0.56 s per step (normal 4.98 → 0.36, regrid 6.69 → 1.14)**; L6 MG ≈ 3.5 → 0.017 s/step; launches 153 k → 2.8 k; 10.3 it/solve.
- GPU busy fraction drops (N1 0.70 → 0.32, M1 0.59 → 0.26): the step is now regrid- and host-bound (N1: regrid 0.53 s per regrid exposed,
  movie tap, syncs), not MG-bound.  Communication-avoiding smoothing: −40 % launches, −27 % MG time, +25 % iterations (8.4 → 10.2);
  ν = 3 with CA: 9.8 it, same time.
- Production trajectories (N1, 8 steps, `BENCH_EQUIV_SOLVER`): sparse vs dense 2.9·10⁻⁵ h⁻¹Mpc vs the dense run-to-run 3.2·10⁻⁹ — NOT within the
  spread, because the dense L5 solve is reverted (physics fix, not noise); **sparse at mgeps 1e-5 vs 1e-6: 2.0·10⁻⁹, inside the run-to-run
  spread (1.9·10⁻⁹)**: the sparse solve is converged.
- (b) W-cycle (B = 16, so per-sweep smoothing; mgeps 1e-6, cap 6): device mode 0.8× 2.3 → 3.4 s per root step — the sparse solver does the work
  the dense one skipped (the dense W-cycle solves REVERT on L1 and L2 every substep, `BAM_NANSTAGE=1`; sparse: 5–6 CG iterations per solve,
  entry defect 0.27 → 5·10⁻⁵ of ‖rhs‖ on the cold substeps).  Managed 0.8×: 8.5 s (dense ref 5.4, S1 5.7, dense with `set_overlap_managed!(true)`
  7.0).  Managed 1.9×: CG 172 s (dense ref 83 — its solves revert; the guarded S1 configuration runs the same reference MG path, not re-measured; **dense with `set_overlap_managed!(true)` 169 s**); the extra time is in
  the phases AFTER the solve (ghost 25 → 43 s, grav_kick L2 12 → 54 s): any MG working set of ~10 GB of fresh unified pages (pyramids + S1
  extras, or the sparse work vectors) changes the driver's eviction of the 46 GB L2 pools.  With the stationary V-cycle (3 work vectors instead of 5)
  the 1.9× root step is **124 s**, so that is the default under `:managed` (`BAM_BSMG_KRYLOV` overrides).  Managed memory stays the legacy path;
  S3's explicit staging is the answer.
- Topgrid: the isolated Hockney topgrid holds ≈ 14·Np³ bytes (Np = good_size(2N + 4); pad + spectrum + Ĝ + cuFFT work): N = 192 (P15) ≈ 1 GB,
  the largest deep-zoom configuration so far N = 224 ≈ 1.3 GB, N = 512 ≈ 15 GB; it exceeds the 44 GB device only at N ≳ 730, and S0 measured it
  well under 0.06 s/step.  **In-core-bounded and small: the StreamFFT (Path B) route is deferred** until a configuration needs N ≳ 700.

What S2–S4 need from the gravity side:
- Every block-sparse kernel is block-local plus face-neighbour reads; levels ≥ 1 of the MG hierarchy are ≤ 1/8 of the fine data and can stay
  resident.  A chunk (Morton range of blocks) plus the 1-cell face halo of its neighbours is sufficient for the defect, a k-sweep CA smoothing
  phase (exactly what `_bs_relax0_ca_k!` reads), the level-1 restriction and the prolongation — the seam S3's chunk streaming needs.
- The pool φ/rhs are read twice per solve (entry defect, exit apply + guard); the iterations touch only compact vectors (1/5.4 of the pool
  volume at B = 8, ng = 3; 1/2 at B = 16, ng = 2).  CG adds two global dot products per iteration (per-chunk partial sums are enough); the
  stationary V-cycle needs only the convergence norm and three vectors — the better choice when the level is streamed.
- Per iteration ≈ 12 fine-level passes (ν = 2 with CA: pre 1 + restrict 1 + prolong 1 + post 1 + A·p 1 + 2 dots + 3 vector updates, each reading
  1–3 vectors); 8–10 iterations per cold solve.  Under S4's per-tier time bins the solves warm-start and exit at entry more often.
- B = 16 levels (the W-cycle) run per-sweep smoothing: the CA kernel needs a 2-D tiled variant (16³ = 4096 > 1024 threads per workgroup).
- Remaining host waits: one entry read + one lagged read per iteration (overlapped with the next iteration); none in fixed-cycle mode.

Full BlockAMR suite, CPU + CUDA: **1781/1781** (1689 at the end of S1; 92 new).  GPU time used by S5: ≈ 1.5 h (budget 2.5 h).

### S3 — the pinned staging executor (16 Nov 2026)

Design (`lib/BlockAMR/src/stream.jl`; memory mode `set_memory_mode!(:stream)`, `:device` and `:managed` unchanged):
- **A streamed level** (`stream_level!(hier, l; chunk_blocks, K, nresident)`, or the S4 plan `stream_apply!(hier, stream_plan(...))`)
  keeps its pools in **pinned host memory** (`_st_host_alloc`: allocated, first-touched by the run's threads, `CUDA.pin`; bind the run
  with `numactl --cpunodebind=6 --preferred=6`, the GPU's node).  The level is Morton-compacted first (`compact_level!`: live = 1:n),
  so a **chunk** = a contiguous slot range = one DMA per class.  `defer_pools(f)` builds a level's topology/tables without device
  pools, so a level larger than the device is born on the host (`stream_map!` fills it).
- **Chunk Levels**: every chunk carries a `Level` of its own (chunk-local slots 1:n, chunk-local scales, every job table remapped:
  intra-chunk sibling copies, ghost/interior prolongation and restriction against the resident parent, geometry, particle lookup,
  C/F register entries + their global indices, the block-sparse MG face table).  The existing level functions (`fill_ghosts!`,
  `ctu_level!`, `capture_fine!`, `grav_kick_level_pool!`, `chem_level!`, `restrict_level!`, `deposit_particles_level!`, the MG pre-pass
  of `solve_gravity_level!`) run unchanged on a proxy hierarchy whose level l is the chunk Level — **the arithmetic is the reference's**.
- **Pipeline** (`_st_pass!`; CUDA engine `StEngine` in the extension): K slot sets; H2D on one stream, compute on the task stream,
  D2H on a third, ordered by per-set events (H2D(i+1) | compute(i) | D2H(i−1)); no host synchronisation inside a pass.  A pass loads
  only the classes its phase reads and writes back only the classes it modified (gravity passes never move the gas they do not kick;
  the MG never stores rhs; the hydro stage never loads O).  **Packed transfers**: gas, species and dm cross PCIe (and live on the host)
  as their B³ active cells (4096 of 8000 at B = 16): their ghost frames are scratch every stage rewrites before reading.  φ keeps
  its ghosts.  The O twins are shared by the streaming sets (compute-only once the new R is packed).
- **Cross-chunk data** goes through device-resident face buffers holding exactly the sibling rectangles whose source lies in another
  chunk: exported from the source chunk while it is resident, imported into the destination's ghosts (scaled with the level's global
  per-block scales: the arithmetic of `_rect_copy_sc_k!`).  Gas faces are exported after K1 (stage B) and read by the hydro stage C
  (ping-pong only for gravity-free hydro); φ faces are exported at every MG exit (ping-pong; the exit adds the neighbour's correction
  `+ e` from the resident compact vector, i.e. the reference's `φ += e` then copy); the dm fold's cross half is a second pass.  The
  block-sparse MG's face table points cross-chunk faces at the block's own ghost, which holds exactly the neighbour's value.
- **Stages** of a streamed (leaf) level's W-cycle substep: A gravity entry (rhs, ring, [seed], entry defect into the resident compact
  r; the defect is parked chunk-wise in pinned memory on the D2H stream for the guard); the MG iterations on the resident compact
  vectors and coarse MG levels (unchanged S5 code); B gravity exit + K1 + gas face export; C ghost fill, CTU, fine capture (register
  gathered/scattered by entry index), swap, K2, chem, max signal (cached for the next `compute_lambda!`); D the restriction into the
  resident parent (the parent's substep).  Particles: deposit (deposit + intra fold; cross fold), gather.
- **Residency debug** (`stream_debug!(true)`): the streamed level's own pools become NaN-poisoned full-size arrays and are verified
  untouched after every pass; every class a pass does not load — and the ghost frames of the packed classes — is poisoned before each
  compute.  Operations that bypass the executor (`fill_ghosts!`, `ctu_level!`, `capture_fine!`, `chem_level!`, `update_scales!`,
  `swap_buffers!`, `regrid!`, `dm_from_parent!`, `solve_gravity_level!` red-black) error on a streamed level.
- **Coverage / limits of S3**: a streamed level is l ≥ 1, a leaf with a resident parent, CTU, block-sparse MG (B-aligned), static
  topology while streamed (`stream_unconfigure!` → regrid → `stream_level!`).  HybridZoom: deposit, the `init = :parent` solve and the
  gather on a streamed leaf (`refresh_phi_ghosts!` is a no-op there: every ghost it writes is rewritten by the solve).  Not covered:
  streamed parents (the shallow static zoom levels — S6), gravk cadence, MG2, RK2, the zoom-movie tap, `dm_from_parent!`, topgrid-φ kicks.

Tests (`test/test_stream.jl`, chunks of 3–6 blocks, K = 2–3, one resident chunk): **bit-identical (`==`) to `:device` on CPU and CUDA**
for the gravity-free hydro W-cycle, the gas + self-gravity W-cycle (stationary and CG MG, reflux, 3 levels subcycled, two chunkings),
the chemistry W-cycle, the residency-debug run, a pool-less (deferred) level; DM deposit + gather W-cycle and the HybridZoom
deposit/solve/gather within the reference's atomic run-to-run spread (the dm fold adds the cross-chunk half after the in-chunk half);
the residency plan; per-tier time bins (all-zero bins ≡ global KDK; bins ≥ 1 a small change).

Results (`bench/overlap/BASELINE.md`, S3/S4 section; synthetic DM + gas W-cycle, stationary V-cycle in every mode):

| size (pools as if resident) | `:device` | `:managed` | `:stream` | PCIe per root, stream (H2D / D2H) vs ideal per direction | GB/s active | busy | hidden |
|---|---|---|---|---|---|---|---|
| fit, 39 GiB (0.9×) | 2.94 s | 6.85 s | 2.94 (bypassed) / 3.96 forced | 34 / 19 GB vs 13 | 24.8 / 22.2 | 0.81 | 0.59 |
| over, 79 GiB (1.8×) | — | 78.5 s | **14.8 s** | 171 / 98 GB vs 65 | 24.7 / 22.0 | 0.77 | 0.62 |
| big, 113 GiB (2.6×) | — | (not run) | **27.4 s** | 334 / 190 GB vs 127 | 24.8 / 22.2 | 0.74 | 0.61 |

- **`:stream` is 5.3× faster than `:managed` at 1.8×** (and 1.35× slower than `:device` when everything would fit but is forced to
  stream); the copy engines run at the measured PCIe ceiling (24.8 GB/s H2D, 22 GB/s D2H); ~60 % of the copy time is hidden behind
  kernels; the streamed step is transfer-bound.  Scaling 1.8× → 2.6× (×1.95 L2 blocks) costs ×1.85 in time.
- The traffic is 2.6× the ideal H2D (1.5× D2H): gas crosses twice per substep (B for K1 + face export, C for the hydro), φ three times
  (A, B, C), and stage D reloads the gas twice per root step.  The next levers (S6): fuse B into C with deeper φ face halos (K1 at the
  chunk's ghost cells), fold the restriction into the second substep's stage C (a resident L(l+1)/8 buffer), pack φ for A/B.
- 2.6× is the largest W-cycle that fits this plan: at L2 side 1024 (3.0×) the resident L0+L1 plus the three compact MG vectors of a
  262 k-block level exceed 44 GiB — streaming the compact MG vectors (or the coarse levels) is S6's job.
- **In-core (P15 restarts, `:stream` selected, the plan finds everything fits): N1 0.586 s/step vs 0.653 device, M1 0.543 vs 0.566 —
  identical launch, sync and transfer counts; no regression** (differences = regrid-step noise).

### S4 — residency policy and per-tier time bins (16 Nov 2026)

- **Plan** (`stream_plan(hier; budget, chunk_bytes, K, touches = :wcycle | :global)` → `stream_apply!`): levels ranked by touches per
  byte (2^l per root step under the W-cycle, 1 under a global KDK); everything resident (executor bypassed, zero overhead) when the
  hierarchy + MG work vectors fit; otherwise the finest level streams (S3's leaf restriction) and the remaining budget keeps chunks of
  it resident (fractional residency at chunk granularity, `nresident`).  `memory_report` prints the plan (ranking, chunks, resident
  chunks, slot sets, pinned host bytes, transfer counters).  For the 1.8× W-cycle the unconstrained ranking is L1 (0.135 touches/GiB) >
  L2 (0.081) > L0 (0.068): an S6 cost model that can stream a parent would keep L1 and part of L2 resident and stream L0 instead.
  On this box the plan's resident estimate is within ~1 GiB of the device at 1.8×, so the benchmark runs with no resident chunk.
- **Per-tier time bins** (`set_time_bins!(hz; tier, bmax, tmin)` / `clear_time_bins!`, zoom_hybrid.jl; opt-in physics change, NOT the
  default): a bin-b particle takes one KDK per 2^b base steps — first half kick at the start of its long step (kick factor to a predicted
  midpoint, the long step's end extrapolated from the current adaptive base step), second half kick at its end (from the predicted
  midpoint to the true end: the total kick factor is exact); it drifts every base step, which equals one drift at constant momentum, so
  every force evaluation sees current positions.  All-zero bins ≡ the global KDK (test).  N1 restart, 16 steps, tier 1 → bin 1,
  tier ≥ 2 → bin 2: the fine particles inside R_L move by 6.8·10⁻¹⁰ h⁻¹Mpc rms (the run-to-run spread, 6.6·10⁻¹⁰); the coarse tiers
  by 2–7·10⁻⁷ rms, ≤ 2.4·10⁻⁵ max (the size of S5's solver change).  No wall-time gain yet (kicks are cheap; every evaluation still
  deposits/gathers all particles): it becomes a lever once S2/S6 skip inactive tiers' particle traffic.

What S2 and S6 need:
- **S2 (sorted, compact particles; regrid hiding):** the streamed deposit and gather loop over ALL particles per chunk (the chunk-local
  lookup rejects the others): fine at 32 M particles (0.2 s per root step at 64 chunks) but O(N_part × N_chunks).  Sorting by owner block
  in Morton order makes a chunk's particles a contiguous range = one more packed class in the same pipeline.  Streamed topologies are
  static: regrid of a streamed level needs a host-side (or chunked) slot compaction + the chunk-table rebuild on the async-regrid worker
  (`stream_level!`'s table build is pure host work over the level topology, ≈ 18 s at 110 k blocks, single-threaded today).
- **S6 (cost model):** stream parents (the shallow static zoom levels are the big ones in deep zooms; the W-cycle ranking above wants
  L0 streamed), stream or shrink the compact MG vectors, choose chunk size/K from measured per-stage compute vs bytes (the 1.8× step is
  transfer-bound: 7.2 s of H2D for 14.8 s), the fusions listed in S3, and the time-bin–aware particle residency.

Full BlockAMR suite, CPU + CUDA (one thread): **1838/1838** (1781 at the end of S5; 57 new: test_stream.jl), 14.6 min.  GPU time used by S3+S4: ≈ 1.6 h (budget 3 h): tests ≈ 30 min, out-of-core benchmarks ≈ 45 min (four OOM restarts while sizing the resident set at 1.8× and 2.6×), in-core + time bins ≈ 20 min.


### S2 — sorted and compact particles, asynchronous movie, regrid host work (16 Nov 2026)

**What changed** (files in `lib/BlockAMR/src/`):
- `particle_sort.jl` (new): **particles sorted by owner block**, opt-in `enable_psort!(hz)` (HybridZoom, `psort!` at line 196 runs inside
  `hybrid_compute_accel!`, zoom_hybrid.jl:198) and `psort_particles!(hier, parts)` (hierarchy-level callers, the synthetic W-cycle).
  Every particle gets the ordinal of the finest block covering it; ordinals number the blocks of all levels in pre-order of the octree
  (Morton code of the origin on the finest lattice, coarser level first), so the particles inside ANY block at any level are one contiguous
  range, and a chunk of a streamed level (a Morton-compacted slot range) is one range of the SoA.  A COUNTING sort (classification through
  the existing per-level lookup tables, histogram, scan, scatter; no comparison sort) runs at every force evaluation from the final
  positions — particles cross block boundaries every step, so a sort that is only refreshed at regrid would give wrong ranges — and
  permutes every per-particle array IN PLACE (the same array objects stay valid for every holder of `hz.parts`).  `ids` keeps slot →
  original index; `hybrid_positions*`, `hybrid_momenta*`, the tier diagnostics and `set_tiers!`/`set_time_bins!`/`set_lattice_hole!`/
  `set_tier_refinement!` work in ORIGINAL indices (`_orig_host`, `_slot_host`, `_slots_of`); index-valued state (`fine_idx`, the tier groups)
  is remapped through the sort's destination array, particle-valued state (mass, tier masses, time bins, lattice-hole positions) is permuted.
  The streamed deposit and gather (`_stream_deposit!`, `_stream_gather!`, stream.jl:967, 992) launch ONE range per chunk
  (`psort_slot_range`); the work of a pass is O(N_part) instead of O(N_part × N_chunks).  `transient = true` (used by `psort_particles!`)
  frees the sort's device temporaries after each sort (the 1.8× benchmark runs within 0.3 GiB of the limit).
- `particle_compact.jl` (new): the **compact format**, opt-in (`compact_pack`, `compact_unpack!`, `compact_roundtrip!`): per particle three
  UInt16 block offsets (fixed point, the ADR-0001 form: block/65536) and three Float16 velocities with one power-of-two exponent per block
  = **12 B** (the block id is the position in the sorted SoA: 0 B), against 36 B with the compensated drift.
- `zoommovie_writer.jl`: **asynchronous movie tap** (`zoommovie_async!(w)`).  A level write is now a snapshot (`_zm_snapshot`: E/S of
  every streamed axis as pinned-memory async copies with events, footprint keys, index, substep and root counters) plus the unchanged
  encoder (`_zm_write_snap!`: tolerances, delta coding, zlib); the snapshots whose events are done are handed in order to ONE worker
  task (`_zm_pump!`; workers never touch the device); `flush`, `close`, `zoommovie_sync!` and every synchronous write drain the queue.
  The stream is byte-identical (test: segments, index, chunk table, manifest).
- `regrid.jl`, `tables.jl`, `regrid_async.jl`: the regrid's host work.  **`:fastcompact`** (`overlap.jl`, default on, bit-identical):
  `compact_level!` renumbers the tilemap/byorigin registries in place instead of clearing and re-registering every block.  **Chunked,
  threaded table builds** (`_par_build`, tables.jl:100): the sibling, sibling-face and prolongation builders split the block list into
  contiguous chunks built on CPU threads and concatenated in order (the tables are the serial ones entry for entry).  `BAM_RGPROF=1`
  prints per-table build times and the compaction sub-timers `rg_cp_*`.

**Results** (`bench/overlap/BASELINE.md`, S2/S6 section):
- **In-core, N1 0.648 → 0.326 s/step, M1 0.556 → 0.247 s/step** (S5 numbers; plain mean over 8 steps incl. 2 regrids, `-t 8`; the S5 code
  measured again at the start of S2 gave N1 0.566, the regrid steps being the noisy ones); GPU busy 0.32 → 0.60 and 0.26 → 0.60.  Of the
  N1 gain, the asynchronous movie tap is 0.566 → 0.395 (the 12 readbacks and the zlib encoding are off the critical path: normal steps
  0.37 → 0.19 s), the regrid host work 0.395 → 0.326 (a regrid step costs +0.45 s over a normal step, was +0.79 s; compaction 0.29 → 0.09 s
  per regrid, table await 0.24 → 0.065 s).
- **Sorted particles are not a win in-core** (12.6 M particles): the sort costs 0.03 s/step, the gather gets 3× faster (0.072 → 0.022 per 8
  steps) and the deposit slower (0.30 → 0.395: neighbouring sorted particles hit the same cells, the device atomics collide; warp-aggregated
  atomics would be the remedy, not tried), a net +0.035 s/step.  Opt-in.  In the streamed 1.8× W-cycle (64 chunks, 32 M particles) deposit +
  gather fall from 0.57 to 0.32 s plus 0.048 s of sort: 14.78 → 14.60 s per root step (−1.2 %; the step is transfer-bound, the gain scales
  with the chunk count).  Sorted ≡ unsorted within the run-to-run spread of the device atomics (N1 restart, 16 steps: 7.2·10⁻¹⁰ vs 6.6·10⁻¹⁰
  h⁻¹Mpc rms for the fine core; ids and tier bookkeeping consistent: tests).
- **Compact format: NOT the default.**  Positions in 16 bits are 2.4·10⁻⁴ of a cell of the covering level (rounding error half that), and
  f16 velocities have 11 significand bits against the block's largest |v|.  Re-quantised after every step (N1 restart, 16 steps; table in
  BASELINE.md): positions alone move the fine core by 5.9·10⁻⁸ h⁻¹Mpc rms (90× the 6.6·10⁻¹⁰ run-to-run spread), the coarse tiers (large
  level-0 blocks) by 1–3.5·10⁻⁶; f16 velocities add 1.7–2.8·10⁻³ relative momentum error (spread: 2·10⁻⁶) and 5·10⁻⁷–10⁻⁶ in position.
  The rule of the ADR (below the spread) is not met by one to three orders of magnitude; physically the fine core still moves by < 10⁻⁷
  h⁻¹Mpc in 16 steps, but a production decision needs a longer comparison of halo properties (not done).  A cheaper intermediate that does
  meet the rule is untested: keep f32 positions relative to the block (not the box) and f32 velocities, 24 B.

**Not done, with reasons:**
- *Regrid topology change on a copy during the previous step* (and with it hiding the whole ~0.45 s per regrid): `regrid!` is one 450-line
  host algorithm that flags on the device, reads the octant bits back, and mutates the live hierarchy (slot allocation, parent
  prolongation of new blocks, compaction) in place; a decision made at the end of step n cannot be applied before step n+1 starts, so
  hiding it needs a lagged decision (flags from step n−1) plus a double-buffered topology and a split of `regrid!` into plan (host,
  worker) and apply (device, main).  The part that was a measurable host straggler (compaction registries, table builds) is fixed;
  what remains per regrid (N1): rebuild 0.11 s, compaction 0.09 s (sort 0.03 + the Morton order of 25 k blocks), flags 0.03 s, table
  await 0.065 s (0.035 at `-t 24`), the first MG solves on new tables ≈ 0.15 s.
- *Particles as a packed class of the streamed executor / the fused per-chunk deposit → solve → gather → kick/drift pass*: the ranges
  exist (`psort_slot_range`), but the particle SoA stays device-resident (28 B × N: 0.9 GB at 32 M, negligible against a 40+ GiB hierarchy; it
  matters from ~10⁹ particles).  A single fused pass is impossible across the solve: a chunk's φ needs the converged global MG, so deposit
  and gather are separate passes by construction (both are O(N_part) now); only the kick/drift can be fused into the gather pass, and that
  needs the particles on the host.
- *Coalesced atomics / block-range check in-core*: the deposit got slower when sorted; not pursued (no measured win).

### S6 — cost model, auto-tuning, and what was not lifted (16 Nov 2026)

`stream_model.jl` (new): root-step time of a streamed W-cycle `T = K + X − η·min(X, K)` with `K = k_unit·U` (U = Σ blocks_l 2^l), copy
time `X` from the byte counts (`h_unit·S`, `d_unit·S`, S = streamed block-substeps × (1 − resident fraction)) and the measured copy-engine
rates, plus the pipeline ramp.  `stream_predict(hier; plan)`, `stream_predict_counts(blocks; …)`, `calibrate_stream!(hier, wall; …)`,
`stream_autotune(hier; budget)` (chunk size × K scan, resident chunks from the remaining budget, 1 GiB safety margin because
`stream_plan`'s resident estimate was 0.9 GiB low on the 1.8× case), and the predicted/measured line in `memory_report`
(`stream_set_measured!`).

**Validation** (fresh runs, 4 root steps each; bytes per block-substep identical at all sizes, so the model's byte counts equal the
executor's counters): fit 0.9× forced 4.69 s predicted vs 4.03 measured (+16 %), over 1.8× 15.09 vs 14.90 (+1.2 %, the calibration
point), big 2.6× 26.56 vs 27.44 (−3.2 %), auto-tuned 1.8× (153 chunks, K = 2, 3 resident) 14.81 vs 15.13 (−2.1 %) — within the 30 %
target; the autotuned plan is within 2 % of the hand-tuned one (the optimum is flat: the step is transfer-bound at ~1.7× the kernel time
hidden to 62 %).  Applies to the gas + DM W-cycle class; HybridZoom's global KDK has another pass structure.

**Restrictions of S3 not lifted** (each needs more than a local change; none was needed for the P15 runs, which fit in 8.2 GiB):
1. *Streaming parent levels* (the shallow static levels of a deep zoom): the executor assumes a resident parent (prolongation sources,
   restriction targets and the Dirichlet rings come from the parent's device pool), a leaf (no child restriction into a streamed level), and
   one set of compact MG vectors.  A streamed parent needs its children's ring/prolongation reads to go through chunked staging of the
   parent's φ (two-level chunk dependency) and a chunked restriction target.  The cost model says what it buys: the W-cycle touch ranking
   (L1 0.135 > L2 0.081 > L0 0.068 touches/GiB) would keep L1 and part of L2 resident and stream L0.
2. *HybridZoom coverage*: a streamed leaf supports deposit, the `init = :parent` solve and the gather; the regrid of a streamed level
   (topology is static, configure ≈ 18 s at 110 k blocks), gravk cadence, MG2, RK2, the movie tap and `dm_from_parent!` are not covered.
3. *S3 traffic* (2.6× the ideal H2D, 1.5× D2H): fusing stage B into C with deeper φ halos and folding the restriction into stage C is a
   change of the stencil footprints of the MG exit (K1 at the chunk's ghost cells needs φ two cells deeper) and of the restriction target;
   by the model, removing B's gas round trip (49 KB per block-substep of ~155 KB H2D in the class counts) and the φ crossing would cut the
   copy time ~30 % and the root step by ~8–10 % at 1.8×.  A prediction, not a measurement.

### Final summary

**What each stage achieved** (plain wall per step / per root step; baselines in `bench/overlap/BASELINE.md`):

| | S0 | final | stage that did it |
|---|---|---|---|
| N1 in-core (12.6 M particles), s/step | 2.44 (1.73 normal / 4.56 regrid) | **0.326** (0.215 / 0.66) | S1 no host waits + async tables (2.03), S5 block-sparse MG (0.65), S2 async movie + regrid host work |
| M1 in-core (6.9 M), s/step | 10.8 | **0.247** | S1 (5.0), S5 (0.56), S2 |
| GPU busy, N1 / M1 | 0.58 / 0.29 | 0.60 / 0.60 | |
| kernel launches per step, N1 / M1 | 37 k / 634 k | ≈ 2.3 k / 2.8 k (S5) | S1 mgfuse, S5 |
| out-of-core W-cycle, 1.8× device memory | 83 s (`:managed`, 1.7 TB over PCIe) | **14.8 s** (`:stream`, 268 GB) | S3, S4 |
| out-of-core 2.6× | not runnable | 27.4 s | S3 |
| in-core, nothing to stream | — | no regression (executor bypassed) | S4 |

**Remaining restrictions**: streamed levels are leaf levels with a resident parent and a static topology (regrid = unconfigure → regrid →
configure); HybridZoom's streamed-leaf coverage is deposit / `init = :parent` solve / gather; particles stay device-resident; compact
particles are opt-in and not accurate enough to be a default; the regrid is ~0.45 s per regrid exposed (host topology change not hidden);
the gas W-cycle regrids synchronously; `:managed` remains as a legacy mode.  GPU results are not bit-reproducible (device atomics): every
equivalence test on the device compares to the reference's own run-to-run spread.

**How to use (production runs)**
- Binding and threads: `numactl --cpunodebind=6 --preferred=6 julia -t 16 …` (the GPU's NUMA node; pinned host pools are first-touched by
  the run's threads on that node; more threads shorten the asynchronous table builds and the movie encoder: `-t 8` → `-t 24` takes the
  table await from 0.065 to 0.035 s per regrid).  `JULIA_CUDA_HARD_MEMORY_LIMIT=<device GiB - margin>`, `FFTW_NUM_THREADS=1`, never MKL.
- Mode selection: everything fits (the planner says so) → `:device` (default; `:stream` selected costs nothing: the executor is bypassed).
  Otherwise `BlockAMR.set_memory_mode!(:stream)`, build the oversized finest level pool-less (`defer_pools`) if it cannot exist on the
  device, `plan = stream_autotune(hier; budget = …)`, `stream_apply!(hier, plan)`, `memory_report(hier)` for the plan and the predicted
  step time; `stream_sync!(hier)` before reading streamed fields (`stream_field`).  `:managed` only for comparison.
- In-core flags (all default on, bit-identical): `BAM_OVERLAP=ref|s1|-switch,…` (nowait, cache, mgpipe, asyncregrid, mgfuse, fastcompact);
  `BAM_MGSOLVER=sparse|dense`; the asynchronous movie: `zoommovie_async!(w)` before `zoommovie_hybrid_attach!`; sorted particles
  (streamed levels, opt-in): `enable_psort!(hz; fetch_cum = true, transient = true)` or `psort_particles!(hier, parts)` before each deposit;
  compact particles: `compact_roundtrip!(hz)` (study only); time bins `set_time_bins!` (physics change, off).
- Diagnostics: `enable_timers!`/`timer_report`, `enable_instrumentation!`/`instrumentation_report`, `profile_device(f)` (busy fraction, syncs,
  copy/kernel overlap), `BAM_RGPROF=1`, `stream_stats`, `memory_report`.  Benchmarks: `bench/overlap/` (README in `BASELINE.md`).

**Tests and GPU time (S2 + S6).**  Full BlockAMR suite, CPU + CUDA (one thread): **1940/1940** (1838 before; 102 new: `test_psort.jl` — sort
permutation / order / ranges / original-order readers, sorted ≡ unsorted within the atomic spread with tiers, fine_idx and time bins,
setup-after-sort bookkeeping, compact round trip and fixed point, `:fastcompact` registries, chunked table builds; `test_zoommovie.jl` —
async tap byte-identical; `test_stream.jl` — sorted streamed deposit / gather with per-chunk ranges and the particle-visit bound, the cost
model on the three benchmark sizes, calibration, the auto-tuner), 15.9 min.  GPU time used by S2 + S6 ≈ 2.8 h (budget 4 h): tests ≈ 45 min,
in-core benchmarks and the accuracy study ≈ 1.2 h, out-of-core benchmarks ≈ 50 min (two OOMs from the 1 GiB margin: the sorted-particle
temporaries, then the planner's 0.9 GiB under-estimate that the auto-tuner now carries as a margin).

### Results S7 — general streaming (17 Nov 2026, branch `blockamr-stream`)

Goal: lift the S3–S6 restrictions so that production runs (deep HybridZoom zooms, gas W-cycles) are bounded by host RAM.

**1. Particles as a streamed class** (`src/particle_stream.jl`).  `enable_particle_stream!(hz; tile, K)` after the setup
calls, or `HybridZoom(...; pstream = (tile, K))` (the SoA is born in pinned host memory; `set_tiers!`,
`set_lattice_hole!`, `set_tier_refinement!`, `set_time_bins!`, `set_dynamic_frame!` work on the host store).  Every
per-particle array — positions, compensated low parts, velocities, accelerations, masses, the tiers' main mass, the
refinement-driving mass, time bins, the Lagrangian positions — lives in pinned host memory in the original order; the
device holds K tile slot sets (`_ps_pass!`, StEngine copy streams, buffers created before the pass).  Per step: pass A
= the deferred per-particle ops (K2 with the frame / zero-mean subtraction, K1, drift, recentring) + Rmax + topgrid
CIC + cube-averaged tier sub-points (per-tile group lists, one accumulator per group = the reference's `rhoext`) + all
level deposits l ≤ ldm; pass B = gather + tier gather + frame forces + the frame's Σm·a partial sums.  The K2 kick is
deferred to the next pass A; the readers flush it.  The lattice hole's particle deposit is computed once (cached);
the static tier selections live in their own pinned stores (deposited by streaming at regrid); the movie DM tap
streams (`zoommovie_dm!(mv, hier, ::PSel)`).  The f32 format is kept.  Every kernel is the reference kernel on tile
views: **bit-identical on one CPU thread** (also with tiers, time bins, lattice hole, static refinement, host-built
setup); with the dynamic frame / zero-mean the Float64 sums are re-associated over tiles (within the spread).

**2. Streamed parents** (`src/stream_parent.jl`).  Any level ≥ 1 may stream, leaf or not (configure parents first).
A child unit (a chunk of a streamed child, or a whole resident child) reads a streamed parent through a WINDOW Level
holding exactly the parent blocks it needs (prolongation / Dirichlet ring / :parent seed / dm-injection sources); its
tables are built against the window.  Windows load per chunk on the child's copy stream, or once per parent state for
a resident child (`_st_with_parent!`, also wrapping the HybridZoom level loop and `advance_level_w!`).  A streamed
parent stores its gas and species R **and** O unpacked (children read the parent's ghost frames; θ·O must see the
reference's O — exact zeros keep their sign), captures the coarse fluxes into the children's register in stage C,
and runs stage D' per chunk: the children's restriction through a resident 1/8 buffer (children write the 2³ means
exactly as `_rect_restrict_sc_k!` / `_rect_restrict_sp_k!` compute them before the store; the parent pass divides by
its scale and narrows) + the reflux of the register entries targeting the chunk (groups contiguous: the register is
sorted by target block).  `dm_from_parent!` on streamed levels.  Parents keep no resident chunks.

**3. Dynamic topology** (`src/stream_regrid.jl`).  `regrid!` with streamed levels in place: chunk-wise criterion
flags (flag + export the cross rectangles; recompute + import + intra copy + dilate + octants), the topology change
treats a streamed level as pool-less (metadata, registries, scales; `:st_regrid`), then every streamed level whose
topology or parent changed is RE-STREAMED coarse → fine: pinned pools migrated by block origin (threaded block
copies), new blocks prolonged from the parent exactly as `_rebuild_level!` (resident parent or window), chunk
machinery rebuilt (`stream_level!(…; host_in)`); resident levels under a streamed parent get their new blocks through
the window; the streamed φ ring is refreshed (`_stream_refresh_phi!`).  Packing rule (`_st_pack_rule`): gas packs only
on levels that can never have children (l = Lcap); gravity-only levels pack dm unless they have children.

**Bugs found on the way (reference changes, all levels / modes):**
- **MG face table / dense clusters cut wide unions** (`_bsmg_host`, `_mgd_clusters_host`): block keys were unwrapped
  about the FIRST block ± P/2, so any union wider than half the level period lost the faces across anchor + P/2 (they
  read stale ghosts as Dirichlet values).  Now unwrapped at the largest cyclic gap — identical where the old keys
  were right.  Production deep zooms are near the limit (P16 L1 spans ≈ 0.47 of the box).
- **Compaction left O twins unpermuted** (`compact_level!`): after a regrid the O twins held other blocks' frames, and
  children read them as parent ghost frames after the parent's next swap.  Now O := R after the permutation.
- S3 `:parent` chunk solves were already exact; S3 particle tile buffers raced their zero fill (fixed in S7 code).

**Tests** (`test/test_pstream.jl`, `test/test_stream_parent.jl`): streamed particles ≡ device (bit-identical on one
CPU thread; within spread on CUDA) incl. tiers/bins/lattice hole/static refinement/movie tap/residency debug/host
build; W-cycle hydro, gas+gravity, chemistry with L1 or L1+L2 streamed **bit-identical on CPU and CUDA**; DM and
HybridZoom (resident and chunk windows, dm injection) within the spread; **gas + gravity W-cycle with L2, L1, L1+L2
streamed and two regrids between root steps bit-identical**; HybridZoom dynamic regrid with L1 / L1+L2 streamed
within the spread.  Residency debug extended to particles (poisoned SoA, store-only tile buffers) and windows
(poisoned outside the loaded runs).

**Benchmarks** (`bench/overlap/bench_s7_hz.jl`, `bench_stream.jl BENCH_LEVELS=1,2`; data `/zpool/.../overlap/s7/`):

(a) P16 level 26, run A restarted from its last checkpoint (z = 15.5), 20 steps on a fixed a-sequence, 18.85 M
particles, NDYN 1, dynamic frame, tiers, lattice hole, static refinement:

| | s/step median (mean after step 1) | device peak | PCIe per step | positions vs device (max / rms) |
|---|---|---|---|---|
| `:device`, 44 GiB | 0.137 (0.18) | 8.2–8.6 GiB | — | spread 1.9e-6 / 6.5e-9 (box units) |
| streamed particles, **8 GiB hard limit** | 0.168 (0.27) | **5.24 GiB** | H2D 1.63 GB, D2H 1.15 GB, 4 passes, 5 tiles of 4.2 M | 1.8e-6 / 6.5e-9 |

Momenta 2.1e-5 max vs spread 6.9e-6 (rms equal).  The extra time is the regrid steps (the static selections are
re-deposited by streaming every 4 steps, one pass per static level) — caching the static levels' flags removes it.

(b) Synthetic gas + DM W-cycle (B = 16, stationary V-cycle, L1 AND L2 streamed — the S7 capability; S3 streamed L2
only, 14.8 s at 1.8×):

| pools as if resident | s / root step | H2D / D2H per root step vs ideal per dir | GB/s active (H2D/D2H) | busy | copies∩kernels | model |
|---|---|---|---|---|---|---|
| 78.8 GiB (1.8×) | 27.3 | 433 / 149 GB vs 82 | 20.5 / 21.5 | 0.39 | 0.27 | 15.3 (−46 %) |
| 133.7 GiB (3.0×) | 57.9 | 917 / 283 vs 171 | 20.7 / 22.1 | 0.40 | 0.28 | 32.1 (−45 %) |
| 172.8 GiB (3.9×; K = 2, 0.5 GB chunks, 16 M particles) | 77.3 | 1187 / 405 vs 210 | 20.6 / 22.1 | 0.34 | 0.23 | 35.3 (−54 %) |
| ~5× / 8× | OOM | — the resident fine MG work vectors (3 × 6–14 GB), MG coarse levels and the 1/8 restriction buffer | | | | |

The streamed parent costs: a parent is stored unpacked with both twins (children read its ghost frames), so L1's
stage C moves ~4× the bytes of a packed leaf; H2D is 5.3–5.6× the ideal (S3, L2 only: 2.6×).  The S6 cost model
knows one streamed level only (its −45…−54 % here).  Configure: 24–56 s (single-threaded host tables).

**Level 27 (P17).**  The P17 level-27 ICs/table did not exist during S7 (`deepzoom/p17/prep` has the MUSIC output and a
finished GPU stage log but no `ics.h5`/`table.h5`), so no probe was run.  Projection from (a): with
`HybridZoom(...; pstream)` nothing O(N_part) is on the device, so the device holds the grid (7–14 GiB, P16 §9) + the
NB 224 topgrid (≈1.3 GB) + 0.6 GiB of tile sets ⇒ **~10–16 GiB, well inside 44 GiB**; pinned host ≈ 122 B/particle
(P16 measured 2.15 GiB for 18.85 M) ⇒ ~15 GiB for 1.2e8; PCIe ≈ 147 B/particle/step ⇒ 17.6 GB/step (~0.75 s at
the copy-engine rates, partly hidden) on top of the ~2 s/step projected in P16 §9.  Recipe: `pstream = (tile = 2^22,
K = 3)` in `HybridZoom(...)`, the setup calls unchanged, `numactl --cpunodebind=6 --preferred=6`.

**Remaining restrictions (with a plan):**
1. *Streamed particles together with streamed GRID levels* (`_stream_deposit_ps!` errors): needs the particle sort
   on the host store (per-tile ordinal keys on the device, host counting-sort scatter of the classes on CPU threads,
   ~1 s per 1e8 particles; or bucket by the coarsest streamed level's chunk only) so a grid chunk's particles are one
   range of the store.  Resident particles + streamed grid levels (any level ≥ 1, parents included) work.
2. *MG work vectors* (restriction 5, not done): the fine compact vectors (stationary x r z, 3 × nb·B³ f32) stay
   resident; they cap the W-cycle at ~4× (5× OOMs at 3 × 6 GB + coarse + buffers).  Plan: park x on the host
   (its update `x += z` fused into the smoother pass), stream z/r per chunk inside the V-cycle's fine-level steps
   (block-local + face halos — the same face-buffer pattern), coarse levels resident.
3. *Traffic* (restriction 6, not done): a streamed parent moves R+O unpacked (exactness of the children's ghost
   reads); the bit-exact alternative to storing O is to store only R's ghost shell; the fusions of S6 (B into C, the
   restriction pass (a) into the child's last stage C) remain unmeasured.  Extend the cost model to several streamed
   levels (its error here is −45…−54 %).
4. *Movie tap on streamed GRID levels* (restriction 4): the DM tap works with streamed particles; the per-level
   projection layers (`zl.cnt`, the gas moments) of a streamed grid level are not chunked yet.
5. Resident (S4) chunks are disabled on levels that are parents or under a streamed parent (windows and D' read the
   host stores); level 0 cannot stream; `BAM_EVAR=internal`, `BAM_PSPREAD=1` with streamed particles, `enable_psort!`
   with streamed particles, gravk / MG2 / RK2 on streamed levels error as before.
6. Configure / re-stream is single-threaded host table work (24–56 s at 110–260 k blocks); the regrid of a streamed
   level re-streams it whole.  Threading the per-chunk host builds (uploads on the main task) is the next step; the
   migration itself is threaded.

**Suite and GPU time (S7).**  Full BlockAMR suite, CPU + CUDA (one thread): **2095/2095** (1940 at the start; 155 new:
`test_pstream.jl`, `test_stream_parent.jl`; the existing S5 sparse-vs-dense HybridZoom gate passes again after the
dense-cluster unwrap fix), 29.5 min.  GPU time ≈ 1.5 h of the 5 h budget: tests ≈ 45 min, P16 runs ≈ 15 min, W-cycle
benchmarks ≈ 35 min (three OOM attempts while sizing the 4× and 5× cases).

### Results S8 — streamed particles together with streamed grid levels (18 Nov 2026, branch `stream-combo`)

Goal: S7 restriction 1 — a deep zoom whose finest level(s) AND particles are larger than the device (the level-28 zoom one
level finer: finest cell 0.061 kpc/h, ~69 GB of grid next to 8.27e8 particles).

**1. Particles sorted by grid chunk on the host** (`src/particle_stream_grid.jl`).
- Key of a particle = the Morton code of its block-lattice coordinate at the deepest streamed level Lk, computed with the
  deposit kernel's own Float32 arithmetic (`trunc(x·N_Lk) ÷ B`; fl(x·N_l) = fl(x·N_Lk)/2^(Lk−l) exactly, so key and owner
  block agree at every level ≤ Lk).  A level-l block is one key interval; a chunk (Morton-compacted slot range, `_morton` =
  the same interleave) is one interval [klo, khi).
- The union of all chunk bounds of all streamed levels cuts key space into buckets; `_psg_sort!` COUNTING-sorts the pinned
  store by bucket on CPU threads (static slices: each thread histograms and scatters its own contiguous slice, so the
  first-touched pages stay with their thread) and permutes every class in place (the pinned arrays stay the same objects).
  `cum` gives every (level, chunk) its slot range (`_psg_range`).  `ids`/`inv` keep slot ↔ original index: every host reader
  (`hybrid_positions*`, `hybrid_momenta*`, `_hz_host`, the new `_ps_host_orig`) returns the original order; `set_tiers!`,
  `set_lattice_hole!`, `set_time_bins!`, `set_tier_refinement!` un-sort first (`_psg_unsort!`); the static selections are
  gathered through `inv`; the softened tier groups are re-split per tile after every sort.  Static-selection stores are
  sorted separately (once per layout).
- **Migration.**  Pass A (after the drift) computes every particle's bucket on the device and appends the particles that
  left their slot's home bucket (slot, position, mass) to a device-resident OVERFLOW list (`_psg_misplace_k!`, one host
  read of the count per step).  Every chunk of every streamed level processes its range AND the list (the chunk's own
  lookup rejects everything else); a list particle whose home slot lies in the chunk's own range — possible on a coarser
  level, whose chunks span several buckets — deposits zero mass through the list (`_psg_mask_k!`), so nothing is counted
  twice.  The store is re-sorted when the list overflows (`BAM_PSG_OVF`, default clamp(N/64, 4096, 4M)) or when the chunk
  layout changes (regrid / re-stream: `_psg_ensure!` compares the bounds).
- **Deposit** (`_stream_deposit_ps!`): one grid pass (dm stored), each chunk runs a NESTED particle pass over its range
  (`_ps_pass!(…; rng, nested = true)`: no compute wait unless it created buffers, the previous pass's D2H waited for only on
  the first chunk) + the overflow, then the reference fold passes.  **Gather** (`_stream_gather_ps!`): streamed levels fine →
  coarse, each chunk gathers its range (positions in; accelerations + a UInt32 STAMP = the evaluation counter out) and the
  overflow; inside its tiles a streamed level first gathers the resident levels finer than itself (the finest covering
  level wins, any interleaving of streamed and resident levels); pass B scatters the overflow's claims into its tiles and
  gathers the resident levels for the unclaimed particles only (`gather_accel_particles!(…; done, skip_streamed, lmin)`).
  Kick and drift stay in pass A (streamed).  Regrid flags of streamed levels deposit through the same path (main store with
  the driving mass, static selections).
- Softened tier particles inside a streamed level (tests only; production keeps them far outside) gather their sub-points
  through `_stream_gather!` grid passes per tile (correct, slow; warned once).

**2. Other blockers of deep central refinement.**
- Pool-less levels born in the regrid that fills them: `defer_level!(hier, l)` makes an existing empty level pool-less;
  `_rebuild_level!` treats a deferred, not-yet-streamed level as metadata-only; pool-less levels skip the level-wide device
  job tables (`_poolless`, `build_level_tables!`, `_host_tables`) — at 1.4e6 blocks the ghost-shell tables exceed the
  Int32 job index (3e9 cells; `to_device_table` now checks the bound, host prefixes wrap).
- Pack rule: gravity-only streamed levels pack dm only at l = Lcap, so a level streamed before its children exist serves
  their windows without a re-stream.
- MG work vectors: `BAM_STREAM_MG = cg | stat | stat1` picks the MG variant of streamed levels (6 / 4 / 3 compact vectors
  at B = 8 with CA); the shared scratch is sized per vector index by the largest level that uses it.  Streaming the
  vectors themselves (chunked V-cycle with face halos) is NOT done (see the restrictions).
- `stream_level!` host build threaded per chunk (`chunk_host`, uploads on the calling task): 262 k blocks 5.6 → 3.9 s
  (CPU, `-t 16`); per-stage timers with `BAM_STPROF=1`.
- Cost model for a streamed HybridZoom step (`stream_passes_hz`, `stream_predict_hz`, `calibrate_stream_hz!`,
  stream_model.jl): per-PASS byte inventory (particle passes A/B; per streamed level deposit, fold, MG entry/exit incl.
  parent windows, gather) checked byte-exact against the executors' new per-tag counters on the test fixture, time per pass
  = max(H/bw_h2d, D/bw_d2h, kernel) + pipeline ramp, plus a resident remainder.

**Benchmarks** (`bench/overlap/bench_s8_l28.jl`, `BASELINE.md` S8; data `/zpool/.../overlap/s8/l28/`):

(a) Level-28 ICs, static level 8 (0.061 kpc/h, P18 + 1 level), L7 (326 k blocks, 20 chunks) and L8 (1.12 M blocks, 69 chunks)
streamed, 8.27e8 particles streamed, 44 GiB hard limit, 7 steps from z = 200:
- device **39.7 GiB**; pinned host ≈ 159 GB particle stores + one spare copy for the sort + 25 GB of L7/L8 pools; RSS
  HWM 324 GB; configure L7 13 s, L8 41 s; setup to the first step 10 min.
- **32–33 s per normal step, 44 s per regrid step** (run 1, before the two sort fixes: 36.5 / 50); PCIe per step 128 + 75 GB
  particles, 39 + 31 GB grid; host re-sort every step (7–8 M chunk crossings per step against a 4.2 M overflow
  list) 9.4 s; pass A 10.3 s (kernel-bound: topgrid CIC atomics); L8 MG 5 s.
- Projection to z = 15.5: ≈ 400 steps × 35.4 s ≈ **4.1 GPU-h** (0.122 kpc/h production: 1.9 h).
- Cost model: the S6-style copy-bound estimate −44 %; per-pass calibration +11 % (in-sample: no second configuration fits
  the GPU budget).

(b) Synthetic W-cycle at 4× / 8×: not rerun — the MG work vectors are not streamed (below), so 5× and 8× still do not fit
and 4× is the S7 configuration.

**Remaining restrictions:**
1. MG fine work vectors stay resident (6 / 4 / 3 × nb·B³ f32 with `BAM_STREAM_MG`); a level 9 at 0.03 kpc/h (≈ 9e6 blocks,
   18 GB per vector) needs a chunked V-cycle with face halos and streamed coarse levels — the blocker for 0.03 kpc/h.
2. Re-sort cost: the overflow list is processed by every chunk and re-sorted when it overflows (every step here); an
   overflow bucketed by chunk and an incremental re-sort are the next levers.
3. Traffic fusions (parents packed, stage B into C) not done; gravity-only parents store φ and dm unpacked.
4. Movie tap on streamed grid levels; softened-tier sub-points inside a streamed level take grid passes per tile.
5. The cost model is validated in-sample only.

**Suite and GPU time (S8).**  Full BlockAMR suite, CPU + CUDA (one thread): **2198/2198** (2129 at the start; 69 new:
`test_pstream_grid.jl` — keys vs the kernels' owner blocks, streamed particles + L2 / L1+L2 streamed ≡ device within the
spread incl. a forced-overflow run with re-sorts every step, tiers / time bins / lattice hole / static refinement / dynamic
frame, residency debug).  GPU ≈ 1.8 h: suites ≈ 0.75 h, benchmark (a) ≈ 1 h incl. three failed setups (two OOMs from the
L7/L8 creation order, one Int32 job-table overflow at 1.1 M blocks).

### S9 — hierarchical (block) particle time steps (20 Nov 2026, branch `blockamr-stream`)

**Why.**  The level-28 run (P18b) takes ONE global KDK step set by the halo core (Δln a 0.014 → 7·10⁻⁴), and every one of the 8.78·10⁸ streamed
particles is deposited, gathered and kicked at every step, although only ≈10⁸ particles in and near the halo need the finest step.  S4 already had
per-tier power-of-two bins (`set_time_bins!`); S9 makes them self-adjusting from a local criterion and lets the streamed store skip inactive work.

**Design** (`particle_bins.jl`, opt-in `set_particle_bins!(hz; bmax, fac, qref, dlna_cap)`; `bmax = 0` is a no-op ⇒ bit-identical global KDK;
needs the dynamic frame).

* *Bins and the criterion.*  τᵢ = sqrt(εᵢ/|aᵢ|), εᵢ = cell size of the finest block covering the particle, aᵢ the peculiar acceleration (frame subtracted).
  binᵢ = clamp(⌊log₂(fac·τᵢ/τ_ref)⌋, 0, B); τ_ref = the `qref`-quantile of τ (default 0.3 %: the core particles that the ρ₁₀ rule of the global
  step is built on).  B = min(bmax, ⌊log₂(dlna_cap/Δln a_global)⌋): a bin-b step never exceeds `dlna_cap`, and B = 0 while the global step is large
  (early times) ⇒ the global code path runs untouched.
* *Synchronisation.*  A period is 2^B base steps; bins are (re)assigned ONLY at its start (all long steps end together), so a particle never
  changes bin in between (test).  Inside the period the S4 machinery applies: K1 at the start of a bin's long step with the factor to a predicted midpoint
  (the long step's end extrapolated from the current Δln a), K2 at its end with the true remaining factor (the total kick factor is exact), constant momentum in between.
  Time-centring error: O((2^b Δt)²) as for any KDK with a smooth force; the change of Δln a during a long step only moves the midpoint split.
* *Drift and the deposit.*  Drift stays global in effect: positions of inactive particles are PREDICTED, x + v·Σdf, from their last write-back (drift on demand;
  one compensated drift over the accumulated Σdf — identical to the per-step drifts for constant v).  The deposit therefore always sees current positions; there is
  no deposit-time error.  Streamed: a per-tile epoch `dfacc[k]`; an inactive tile is loaded (x, c, v, m), drifted in the tile scratch, deposited and NOT written back.
* *Force time-centring, energy and momentum.*  The force a particle is kicked with is evaluated at its synchronisation (K2 of the old long step = K1 of
  the next: the same gather).  Energy/momentum: the integrator is symplectic per particle (KDK with a fixed long step inside a period; steps change only at syncs), so the
  energy error is that of a KDK with the long step (Plummer test below); the total momentum is conserved only to O((2^bΔt)²) because pair forces are evaluated at different times (inherent to block steps).
* *Dynamic frame.*  The frame force g = ⟨a⟩_m needs a over all particles; inactive ones are not gathered.  g uses per-bin sums S_b = Σ_{i∈b} mᵢaᵢ refreshed when bin b
  synchronises (stale, ≤ 2^b steps old, for the others); at a rebin the sums are re-initialised from the fresh accelerations.  Cost: the frame position/momentum
  differ from the global run (|x_dyn − x_c| 1.7·10⁻³ R_T global; 2–4·10⁻³ fac 1, up to 2·10⁻² fac 3 at L26); the halo relative to its own centre is unaffected (below).
  *Considered and rejected:* a "frame-relative drift correction" for inactive particles, df(p_d,s − p_d,j)/L per step: the KDK mid-long-step velocity already
  contains the frame's half kick over the whole long step, so the correction double-counts (it made the L26 halo 3 % too fast; reverted).
* *The table's D(a).*  Unchanged: the frame/table are evaluated at every global step; the kick factors use the same `kick_factor(a₁, a₂)` between the actual scale factors.
* *Tiers.*  Bins are per particle; the softened coarse tiers' sub-point gather/average runs inside a gathered tile (their kick uses the particle's own bin).  A tier's S4
  tier-bin is just a special case (`set_time_bins!` keeps working and S9 reuses its storage and kick kernel).
* *Streamed store.*  Per tile: minimum bin `tmin[k]`; a tile is kicked/gathered only at multiples of 2^tmin[k]; otherwise pass A loads (x, c, v, m) only, writes
  nothing back, and pass B skips the tile (no gather, no A write-back).  The rebin criterion rides on pass B of the last step of a period (all tiles are gathered then):
  τ is stored per particle next to the accelerations, the quantile is a threaded histogram on the host, the new bins go to `bin2`, and pass A of the first step applies
  K2 with the old and K1 with the new bins and swaps them — no extra pass over the particles at a rebin.  Regrid deposits and diagnostics read predicted positions
  (`fresh`) or materialise the epochs (`_ps_flush!`).  Tile purity is improved by ordering the particles by Lagrangian radius (`P19_SORT=1` in run17.jl; any order is correct).

**Tests** (`test_pbins.jl`, 15 checks CPU): `bmax = 0` ≡ global (`==`); bins never change between syncs; streamed-binned ≡ in-core-binned (1.7·10⁻¹⁸); Plummer test of the real
`_binned_factors!` (energy 7.6·10⁻¹³ vs 7.3·10⁻¹³ global, 18 % fewer kicks with 4 octaves of bins).

**Level 26 (P16 run A setup, 18.9 M particles, in-core unless noted; reference crossing a = 0.059624, z = 15.772; global rerun in this harness 0.059622).**
See `docs/zoomlpt/reports/tbins.md` for the tables.

**Level 28 (restart from the P18b checkpoint, z = 15.5, 48 steps, streamed 4 M tiles, 44 GiB).**  See the report.

### S10 — per-level adaptive time steps (23 Nov 2026, branch `blockamr-stream`)

**Why (measured, `docs/zoomlpt/reports/timestep_rework.md`).**  The strict 2:1 W-cycle runs every level at `λ·dx_l` with ONE `λ = dt_root/dx_0`, and the gas zoom sets the root step by the DM core-density rule
(dlna ≈ 8·10⁻⁴ at z = 14).  The gas CFL of each level, `cfl·dx_l/max|v+c_s|_l`, is 1.1–19 root steps for L0–L5 and 0.55–0.08 for L6–L9 (t3, z = 14): the 2:1 cycle takes 2^l substeps at L9 (512) where the level's own CFL allows ~16.
Chemistry follows the same count (one call per substep).

**Level step and alignment (implemented, `set_levelstep!`).**  Each level takes its OWN stable step `own_l = cfl·dx_l/s_l` (`s_l` = max signal over the level's grids, one device reduction).  A level-`l` step of length `dt_l` runs
`n = clamp(ceil(dt_l/own_{l+1}), 1, nmax)` child substeps of `dt_l/n` each (equal division: the last substep ends exactly at the parent time; Enzo's "own step, last shortened" is the same up to the split of the
remainder and costs up to 2× more substeps at a ratio just above an integer).  `n` is re-evaluated at EVERY level step from the child's current state (Enzo `ComputeTimeStep` per level), so a deepening collapse raises n
at the next parent step; the child's `λ_c = λ·(dx_l/dx_{l+1})/n`.  The root step is `min(root cap, own_0)` (the cap = expansion limit, DM rule and gravity as before); the global-max-signal `compute_lambda!` is not used.
For n = 2 `λ_c = λ` exactly and the code path is the 2:1 cycle bit for bit (test).  Opt-in via `BlockAMR.set_levelstep!(hier; nmax)` (driver `GAS_LEVELSTEP=1`); `clear_levelstep!()` restores 2:1.

**Flux registers with dt weights (implemented).**  The (l−1, l) register holds Σ_stage Σ_substeps w·F: coarse captures keep `w = ½` per RK2 stage (1 for CTU); fine captures take `w = ½/n` per stage (CTU `1/n`) = RK average × dt_f/dt_c.
`reflux_apply!` still multiplies the coarse λ.  Round-off conservation of M, P, E with n = 1, 3, 5 is tested.

**Ghosts and φ in time (NOT implemented; design).**  The cycle stays FINE-FIRST (children run before the parent's step, parent frozen at its start-of-step state): the C/F ghost is piecewise-constant in time over the whole parent step —
a lag of at most `dt_l(1 − 1/n)`, up to a full parent step for the last of many substeps (the 2:1 reference lags ≤ ½).  Enzo's parent-first order (parent advances to t+dt_l, saving the old state; children interpolate `(1−θ)U_old + θU_new`,
θ = (t_child + ½ dt_c)/dt_l, in the ghost prolongation) needs (i) a saved copy of the parent's start state (the `θ`-blend of `R`/`O` exists in `_rect_prolong_*`, `fill_ghosts!(θ, buf)`, but `O` is the RK2 stage buffer, not the end state),
(ii) the child flux registers filled AFTER the parent step so the apply weights stay as above.  Gravity: level `l ≥ 1` solves its own Poisson at its own substep (existing `selfgrav` path, dt from `λ_l`); the Dirichlet ring comes from the parent φ,
frozen at the parent's step start; the time-interpolated ring is `φ_p(t) = φ_old + θ(φ_new − φ_old)` once the parent-first order exists.  The gas zoom (`gaszoom_step!`) kicks gravity once per ROOT step (half-kicks around the W-cycle), unchanged: the DM rule keeps
resolving the force evolution, so the hydro-only change is accuracy-neutral for gravity.

**Particles (NOT implemented; design).**  Enzo moves a particle with the step of the finest level covering it, KDK on that level's step, with the level-`l` acceleration (gather from the level-`l` φ and parent-interpolated ring).  Assignment: `particle_levels!`
(finest covering level) at each level-`l` step (`lmax_dm` as now); migration: a particle leaving its grid onto a coarser level is simply picked up by the coarser level's list at that level's next step (its kick/drift is advanced to the
coarser level's time first: drift by the remaining Δt, kick with the coarse acceleration), a particle entering a finer region is advanced by the coarse step to the fine level's sync time and then belongs to the finer list from the next fine step
(Enzo `Grid_MoveSubgridParticlesFast` + `CommunicationTransferParticles`; no mid-step teleport, so the deposit at time t needs the particles of finer levels drifted to t — the S9 "predict" machinery).  Measured potential (census) is none at z = 14:
particle updates per unit time 0.87–0.89× (per-level DM steps are 0.5–16× the global rule, the finest levels demand SMALLER steps than the global rule), so this part was not built; S9 time bins remain the DM mechanism.

**Dynamic frame and table.**  D(a) and the frame acceleration are evaluated at the ROOT times (a, a_next) in `gaszoom_step!` and the gas hydro uses super-comoving τ with a constant λ per level over the root step, so per-level steps need no per-level D(a).  A particle/gravity
per-level scheme needs D at each level's substep times: `gc.kick(a_i, a_j)`/`drift` already take arbitrary a pairs; `_frame(spec, a)` is a function of a.  The Φ_ext table range (D ≤ 0.0785, z = 14 for prep25) limits restart tests.

**Chemistry cadence.**  Per substep with that level's dt (as 2:1).  With the per-level count (L9: ~16 instead of 512 calls per root step at z = 14) the call count drops by the same factor as the hydro; an accumulate-until-own-timescale rule
(`chemk` generalised from a count to Σdt ≥ f·t_chem,min) is the follow-up (needs the min chemistry time per level, one reduction).

**`:stream` compatibility.**  `set_levelstep!` refuses `memory_mode() === :stream`: `_stream_advance_w!` recurses with the 2:1 pair and `stream.jl:1004` hard-codes the capture weight.  Lifting it = pass `nsub`/`λ_c` through `_stream_advance_w!` and the chunk captures (weights are plain scalars).
