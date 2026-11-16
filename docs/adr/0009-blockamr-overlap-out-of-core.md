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
