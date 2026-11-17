# P17b criteria, FROZEN 2026-11-17 before any production step of the level-27 run

Order (T. Abel): the P13c 3σ, 1.07e6 M☉ target in the 16384 h⁻¹Mpc PANPHASIA universe at **level 27 (0.231 M☉ particles)**, R_f = 2.6 R_L,
z = 200 → 15.5 (just past the first M_200m = 1e6 M☉ moment), on the merged integration branch `blockamr-stream` (ADR-0009 S0–S7 + P17 +
ic-fast, merge f8f87096). Worktree `~/Projects/Vespa.jl-stream`. Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p17/` (ICs `prep_fast/`,
run `run/`, movie `movie/`, suites/probe logs `p17b/`). Scripts: `lib/ZoomLPT/scripts/p17/` (`run17.jl`, `run17.sh`, `render17.jl`,
`mp4_17.sh`, `summ17.py`) and the P16 analysis tools (`p16/analyze16.py`, `p16/compare16.py`). Budget: about 4 GPU-h in total.

## Known before this file (no production step)
* ICs (fast IC pipeline, `IC_fast.md`): 122 636 270 particles, J = 7 tiers (levels 27..21), tier 0 = 0.231 M☉, R_f = 32.8247 kpc/h
  = 2.6003 R_L, R_T = 27.6 R_L, NB 192, h_top 7.8125 kpc/h, table valid to z = 13.97, S2(a) partition exact.
* The tier-0 static level is level 6 of the hierarchy (cell 0.122 kpc/h = the tier-0 interparticle spacing).
* Suites after the merge (BlockAMR 2095/2095, ZoomLPT 582 + 2 known broken, StreamFFT 56/56) and the memory probe (3 steps at
  z = 200, `run/probe_dev`, `run/probe_ps`) were taken before this file was committed; details in `P17b_level27_run.md` §1–2.
* **Probe → mode decision (applied with the rule below): `:device` is already at 41.4 GiB used / 43.75 GiB reserved of 44.4 at the
  start** (intrinsic per-particle arrays 73 B/particle = 8.3 GiB; the static tier-refinement selection cache, 7 arrays per static
  level 0–5, ≈ 15 GiB; grid 10.7 GiB; FFT/tables/scratch 5.8 GiB), so the projected late peak exceeds 40 GiB → **streamed particles
  (`P17_PSTREAM=4194304,3`)**: 15.5 GiB live / 28.4 GiB reserved on the device, 17.0 GiB pinned host (149 B/particle), 1.10 s/step at
  z = 200 (device mode 1.14 s/step).

## Run (declared)
z_start = 200, dynamic frame (`:gathered`), all-matter Poisson source, fd4amr, lattice hole, compensated drift, dipole term OFF,
P13c step rule (`rho10`, η = 0.05, dlna ∈ [2e-4, 0.02]), block-sparse MG (`BAM_MGSOLVER=sparse` default, `BAM_BSMG_DIAG=1`).
* **Finest cell 0.122 kpc/h = P16 run A's finest dynamic cell (matched force resolution with P16 A (L26) and B (L25)).** At level 27
  that cell is the static tier-0 level, so **NDYN = 0**; the dynamic criterion on the static levels keeps the same physical density
  threshold as A and B: **NREF = 512 level-27 masses per cell** (dthresh = NREF/8^lstat = 1.95e-3, identical to A's 64/8^5 and B's 8/8^4).
  One level finer (0.061 kpc/h) is not run.
* Outputs z = 30, 20, 18, 17, 16, 15.5 (full snapshots) + `snap_Mcross.h5` at the first tracked step with M_200m ≥ 1e6 M☉ (thin
  on-device tracker every 8 steps + adaptive bracket, P17); asynchronous movie tap on every step; thin diagnostics.
* Binding `numactl --cpunodebind=6 --preferred=6`, `julia -t 16`, OPENBLAS threads 4, FFTW threads 1, no MKL, Float32 on the device,
  `JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB`, one GPU job at a time.

## Memory mode (decision rule, declared)
`:device` if the probe's projected late peak (measured device bytes at the start, after k steps, including the CUDA.jl pool, plus the
late grid growth projected from P16 A's per-level block growth start → end applied to the probe's measured bytes per block) is
≤ 40 GiB; otherwise streamed particles (`P17_PSTREAM=4194304,3`, ADR-0009 S7). Same physics either way.

## Cost gate (declared)
Total ≤ 4 GPU-h (suites + probe + run). The late step time is measured early (s/step at z ≈ 30 and z ≈ 20, scaled by the
block-count growth of P16 A from those redshifts to z = 15.5); if the projected remaining run exceeds the remaining budget, the run
stops at the crossing (z ≈ 15.8) or with a checkpoint (`P16_MAXWALL`) and is reported. Device memory above 44 GiB aborts.

## Pass/fail criteria (as P16)
* **K1 (main): ZERO tier ≥ 1 particles within R_200m at every full output and at the crossing snapshot** (SO 200 × mean matter density
  about the shrinking-sphere centre of the main FoF group, `analyze16.py`). "No halo" outputs are reported as such, not as passes.
  Counts within 2 and 3 R_200 and the nearest coarse particle in units of R_200 are reported; the online tracker's count is reported for
  every tracked step.
* **K2 mass**: particle partition exact (from the IC); grid mass drift ≤ 1e-4.
* **K3 containment**: u in (0, 1), Φ_ext footprint ratio < 1 at every output, no NaN/Inf.
* **K4 frame**: <p′>/|p_f| ≤ 1e-9 at a_start; dynamic-frame <g′>/|g_f| ≤ 4e-3 (table-frame value reported); |x_dyn − x_c(table)|
  ≤ 0.02 R_T at every output.
* **K5 (C5, phrased honestly)**: the IC carries a constant volume-weighted CoM offset from the frame centre (lattice-centroid offset,
  ~1.1e-4 R_T in P15/P16, fixed at a_start). Gated: the CHANGE of CoM_V − x_dyn from its a_start value ≤ 1e-5 R_T at every output.
  The constant offset is reported, not gated.
* **K6**: tier-j particles in too-fine tiles at a_start ≤ 2 % per tier.
* **K7 MG health**: per output interval, from the solver counters (`bsmg_stats`, guard reverts with `BAM_BSMG_DIAG=1`, dense fallbacks
  from the MG dump hook): ZERO capped, ZERO reverted, ZERO dense fallbacks (`mg_health.csv`).
* **K8**: outputs written; the 1e6 M☉ crossing located (step, z, N_200).

## Reported, not gated (definitions as P16)
* M_200m history; z and N_200 of the 1e6 M☉ crossing at levels 25 (P16 B), 26 (P16 A), 27.
* Members' max |q|/R_L (p99, p99.9) at each output.
* Relaxation: centre offset / R_200, 2K/|W|, c/a, b/a.
* Density profiles (common bins, `compare16.py`) at z = 16, 15.5 and the crossings: L27 vs L26 (A) and L26 vs L25 at the matched
  0.122 kpc/h finest cell: r_10 % (ρ and M(<r)); Power radius per run. No inner slope inside max(r_P, r_10 %, 2 finest cells).
* Substructure inside R_200 (`analyze16.py`: kNN watershed + iterative unbinding against the group's own potential): counts above 32
  particles of each run and above common masses (60, 200, 500, 1500 M☉), mass functions, at the three mass resolutions (`summ17.py`).
* Movie (`render17.jl`, 1080p H.264 yuv420p < 50 MB, poster at the crossing as PNG + ≤ 1280 px JPEG), frames inspected.
