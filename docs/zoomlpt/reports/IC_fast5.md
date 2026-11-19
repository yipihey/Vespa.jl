# IC-fast 5: towards level 29 — Float32 noise, the PANPHASIA → convolution hand-off, the memory census of level 29 (ADR-0008, P1d pipeline)

Branch: Vespa `ic-l29` (worktree `~/Projects/Vespa.jl-l29`, from `blockamr-stream` c0ce6fae), commits f4a78fea, 48f1d04e, ac0c6056, 7875daf8, dd462166 (+ this report).
Data: `/zpool/nvme/data/tabel_scratch/icfast/r5/`.  MUSIC: unchanged (the GPU noise path needs only `noise_external`).

**Bottom line.** Steps 1, 2 and 5 (Float32 noise spectra, the spectrum hand-off, the cropped splice spectrum), the qm-free geometry, Path B
one-output groups, `malloc_trim`, and the compact IC format (step 6, `deepzoom-ics/2`, 31 B/particle, written as produced) are implemented and
unit-tested; the full-pipeline level-26 runs are NOT yet run (GPU given to P18; §3).  **Level-29 ICs were not generated**: the planner, now with every round-5
term, still needs **≈ 4.0 TB host, 674 GB pinned, 297 GiB device** (§5).  The census below shows why no combination of the listed savings can
reach 1.4 TB at level 29 with the present data flow: the finest DeepDisp level alone (3098³ = 3.0e10 cells) holds 1.5 TB of Float32 fields,
and the per-element arrays of 1.5e10 source elements hold 1.2–1.7 TB.  Level 29 needs a *level-streamed, disk-backed* pipeline (§6).

## 1. Float32 PANPHASIA spectra (task 1; T. Abel: "F32 is plenty for noise")

`Panphasia.level_noise(...; Ts = Float32)`: the three (or two) half-spectra A0, A1, G are STORED in Complex{Ts}; all device arithmetic (cells,
FFTs, the combination) stays Float64.  Conversions on the device (`_put!`, `_get!`, `_blk_h2dc!`/`_blk_d2hc!`, a staging buffer per precision).
Default in `prepare17.jl`: `P17_PAN_TS = 32` (64 = round 4).  Host term at level 29: 0.48 TB (nspec 2, Float64) → **0.24 TB**.
Accuracy (unit tests, CPU and CUDA, 40³ wrapping patch and 64³ level-38 patch): noise max |Δ| / max |noise| **< 3e-7** (one Float32 rounding
of the spectrum), > 0 (it is not silently Float64).

## 2. The spectrum hand-off (task 2) and the out-of-core convolution at level 29 (task 5)

The convolution's first step is the FFT of the noise, i.e. PANPHASIA's own N(k) (up to the Hermitian projection: rfft(brfft(N)/n³) = N).
- **In-core levels** (`Panphasia.level_spectrum`): pass 2 without its inverse x-FFT, no pass 3; music_conv takes the device half spectrum as X
  (no noise array, no upload, no forward FFT).  Levels whose spectra do not fit next to the carried coarse grids fall back to the noise array.
- **Out-of-core levels** (`Panphasia.level_spectrum_blocked` + `spec_fill!`, `StreamFFT.spectral_apply_fill!`): the spectra are stored in
  StreamFFT Path B's blocked layout (kz blocks of c rows, each a contiguous (c, n, n) array, pinned).  Path B runs without an input array and
  without pass 1: per pencil block the device fill callback loads the block of A0/A1(/G), does the x-FFTs and the PANPHASIA combination,
  `kmul` applies the transfer function and the splice (the round-4 `_conv_ooc_k!`), the inverse x-FFT follows, and the **output spectra overwrite
  the noise spectra block by block** (TF 1 → A0, TF 2 → A1: block b is written only after its own fill on the same stream).  Pass 3 inverts
  per TF into the density arrays.  So per out-of-core level: no noise array (8 np³), no Path B input spectrum, no Path B output pool, and one
  forward/inverse transform pair less.  nspec 2 (default `P17_PAN_NSPEC_FUSED`): Legendre combination per kz block, G added in the fill.
  Output spectra are kept in the storage precision (Float32 by default, converted on the device).
- **Cropped splice spectrum** (task 5): the splice reads the coarse spectrum C only where the Meyer weight is > 0 (|f_a| < (2/3)(nc_a/4)), so only
  that corner ((K1+1)(2K2+1)(2K3+1), ~1/27) is kept on the device — the same values, bit-identical.  When block + spectrum exceed
  `DEEPDISP_CONV_CDEV_GIB` (12) the coarse block's FFT runs out of core (StreamFFT, host spectrum).  Level 29's finest level: 2 × 30 GB → 2 × 1.1 GB.
- Switches: `P17_PAN_FUSED = 1` (default with `P17_NOISE_GEN = gpu`), 0 = the round-4 noise array path.

Host bytes at the out-of-core levels: level 28 finest (1578³): noise array 31 + Panphasia host spectra 94 (F64, 3) + Path B pools 104 → **31 GB**
pinned (2 Float32 spectra, aliased outputs).  Level 29 finest (3114³): 0.24 TB + 0.73 TB Path B → **0.24 TB**.

Accuracy (unit tests): spectrum hand-off N == rfft(noise) 1e-13; blocked spectra == standard spectra (Float64) 1e-13, (Float32) 3e-7, for
nspec 2/3, c = 1…21; `spectral_apply_fill!` == `spectral_apply!` + kmul (Float64 1e-13, Float32 store 5e-6) with aliased and pooled stores.
GPU pipeline test `scripts/icfast/test_fast5_gpu.jl` (small dump, levels 7–11, both TFs): (a) in-core hand-off vs noise array **1.1e-15**;
(b) out-of-core hand-off (Float64 spectra, nspec 2 and 3, all 5 levels fused) vs the round-4 out-of-core convolution **7.6e-16**;
(c) Float32 vs Float64 spectra **4.9e-8** (nspec 2) / 4.4e-8 (nspec 3); (d) Float32 noise (non-fused path) vs Float64 noise **4.3e-8** — max |Δ| / max |δ| over
all levels of both TFs (9/9 pass).

## 3. Validation status (level 26 pipeline; GPU)

Done on the GPU: `test_fast5_gpu.jl` 9/9 (§2: hand-off == round-4 paths to 1e-15; Float32 4-5e-8 on the densities), Panphasia suite 69/69 (CUDA incl.),
StreamFFT 143/143.  **Not run** (the GPU went to P18's level-28 production; queue stopped on request): the four level-26 GPU stages
(`icfast/r5/queue5.sh`: `l26_def` = round-5 defaults, `l26_ts32` = task 1 alone, `l26_oocf64` vs `l26_oocr4` = the out-of-core hand-off in Float64 vs
round 4 with every level forced out of core) compared by `icfast/r5/cmp26.sh` against `panphasia/l26gpu` (round-4 GPU noise path, same base commit);
expected from the unit results: ics xrel ~1e-8, p ~5e-8, prel ~3e-7 (Float32 flips of Float32 roundings, as GPU vs MUSIC noise in Panphasia_GPU.md §3),
ics_tiers bit-identical; and `test_cardroute_gpu.jl` (§4b).  Levels 27/28 were not re-measured (the level-28 calibration run waits for P18).

## 4. DeepDisp and other savings (task 4)

| item | status | level-28 effect (planner) | accuracy |
|---|---|---|---|
| geometry without qm (sel + per-axis offsets; qrel formed at assembly) | done | −50 GB at the DeepDisp peak (geo 32 → 8 B/elt/field) | identical values |
| Path B ≤ 1 output per group (`StreamFFT.Engine(group)`, `DEEPDISP_OOC_GROUP = 1`) | done (opt-in, default 0 until timed) | pinned 244 → 122 GB | identical (same transforms) |
| `malloc_trim` after every freed level / assembled slot | done | GC/allocator slack (not separately measured) | none |
| particles written as produced (deepzoom-ics/2, `P17_ICS_FORMAT = 2`) | done (subagent), default 1 until a GPU run17 smoke | −93 GB at the table stage | Float32 positions 2e-6 dx_f (about the cell centre), prel 6e-8 |
| y-pruning of Path B passes 2/3 | not done | −120 GB pinned | – |
| never holding T (S from the T solve's pass 3) | not done: T also feeds the fitted correction and the child footprint blocks | −91 GB | – |
| Float32 δ after the convolution | not done: DLevel / the chain sums are Float64 (ac/af, coarse means) | −46 GB (−497 GB at level 29) | ~1e-8 |
| streaming the finest levels (host fields, Path B, slab-wise) with ≤ 44 GiB device | not done: the finest level's carried footprint state is 14 (n/2)³ Float32 = 208 GB at level 29 | – | – |
| no table-only elements (task 3, IC_fast4 §8) | not done | −150 GB DeepDisp / −300 GB table | – |

## 5. Planner (task 7): every round-5 term, levels 26–29

`ic_plan(...; noise_gen = :gpu, pan_nspec = 2, pan_ts = 4, pan_fused = true, geo_qm = false, cropC = true, ooc_group = 1, ics_v2 = true)`;
`scripts/icfast/icplan.jl` prints each step.  Peak host / pinned / device:

| level | round 4 (gpu, nspec 2) | + F32 spectra | + hand-off | + no qm | + crop C | + group 1, ics v2 |
|---|---|---|---|---|---|---|
| 28 conv stage | 314 / 94 / 42.9 | 298 / 94 | **220 / 31** | 220 / 31 | 220 / 31 | 220 / 31 |
| 28 peak | 797 / 244 / 40.0 | 797 | 797 | **747** | 747 | 747 / **122** / 40.0 |
| 29 conv stage | 2108 / 725 / 81.9 | 1987 | **1383 / 242** | 1383 | 1383 / 242 / **42.9** | 1383 |
| 29 peak | 4745 / 725 / 277 | 4745 | 4745 / 674 | **4007** | 4007 | 4007 / 674 / 297 → REFUSED |

**Calibration** (`scripts/icfast/plan_cal5.jl`, now in `IC_PLAN_CAL`): host factors fitted to the round-4 GPU stages of levels 26 (l26d), 27 (l27), 28
(l28final) with measured counts — convolution 1.274 (per level 0.66 / 1.17 / 1.28), DeepDisp and assembly 1.335 (1.07 / 0.90 / 1.34), table 1.291
(1.14 / 1.17 / 1.30); fits dominated by level 28.  Calibrated predictions with all round-5 steps: **level 28 peak 986 GB** (assembly; DeepDisp 862,
convolution 277 / 31 pinned, table 674; round 4 measured 1060), level 29 (counts scaled from level 28: 6.3e9 particles) **5.3 TB → REFUSED**.
The round-5 level-28 terms are predictions until the level-28 calibration run (deferred: GPU).

## 6. Level 29: the census, and what it needs

Level 29 (levelmin 10, 10 tiers, pad 251): 20 levels, 18 of them ~1010³; Σ cells **6.1e10**, finest 3098³ = **3.0e10**; elements: outside 8.9e9,
inside 6.4e9 (estimated; = particles), table inner + remainder 8.9e9.

| term (present data flow) | level 28 | level 29 |
|---|---|---|
| densities, all levels, both TFs (Float64) | 158 GB | **993 GB** |
| finest DeepDisp level's host fields (ψ 3, T 6, S, Sw, ψ2 3, Float32) | 198 GB | **1546 GB** |
| Path B pools of the finest solve (H + 1 output, P = 2n) | 122 GB | **952 GB** (476 with y-pruning) |
| finest level's carried footprint state (device) | 26 GB | **208 GB** |
| gathered blocks (all chains, both fields) | 242 GB | **1229 GB** |
| NestedSources (both fields) | 341 GB | **1736 GB** |
| particles (v1 / v2 file) | 93 / 26 GB | 721 / 200 GB |

Each of the four largest terms is at or above the 1.4 TB rule on its own, so no subset of the round-4 ranked savings closes the gap; the data
flow has to change.  A level-streamed design that fits:
1. **noise → convolution → DeepDisp per level** (both TFs, all four chains), δ Float32, the level freed after its chains (MUSIC's finishing is
   causal but for the finest → lmax−1 restriction: hold lmax−1 until lmax is done; the top-grid mean is known first): densities 993 → ~0.3 TB.
2. **per-level outputs to NVMe instead of element arrays**: each level's gathered ψ (Float32, all chains) written as it is produced; the frame
   shifts (V_l − V_fin, bulk) applied in a second, streaming pass (particles: deepzoom-ics/2 blocks); the table's zone-F contributions
   accumulated per level (task 3 / IC_fast4 §8): blocks + NestedSources 3.0 TB → O(level).
3. **the finest level on disk-backed fields**: δ, ψ (needed for fit/eval/gather) in memory (0.48 TB), T (0.71 TB) and ψ2 on NVMe, S formed
   slab-wise; Path B with y-pruning (476 GB pinned); the footprint state host-resident with the coarse-footprint solves through Path B.
   Estimated peak ≈ 1.1–1.3 TB host, ≈ 0.5 TB pinned, ≤ 40 GiB device, ~1.5 TB NVMe scratch.
4. Wall: DeepDisp at the round-4 rate (1.6e-7 s per cell, 4 chains) ≈ 2.7 h + convolution/noise ≈ 1.1 h + table ≈ 0.5 h ≈ **4.5–5 GPU-hours**
   for one level-29 attempt — on its own most of this round's 6-hour budget.

## 7. Run-side memory at level 29 (projection; BlockAMR is another agent's code)

Measured at level 28 (P18_smoke): pinned 177 B/particle, RSS 407 B/particle.  Now: L28 337 GB; **L29 2.0 TB (5e9) / 2.6 TB (6.44e9): does not
fit.**  With the lean v2 read (done in run17: `P17_ICS_LEAN = 1`) and the BlockAMR changes listed below: ~12 B/particle host + ~88 pinned →
L29 **0.50 / 0.64 TB**.  Changes (bytes/particle): lean v2 read −105; drop xrel0/prel0/ic after setup −24; QREL32/IDS32 written lazily −16;
Int8 tier −8, Int32 tier0 −3, no VDEV host copy −4 (run17); in BlockAMR: free the px/py/pz copies captured by the static-selection closure −12,
Float32 tier block sizes −8, mass from the tier byte −11 (pinned), free qx/qy/qz after the lattice-hole deposit −12 (pinned), static selections as
one frozen Float32 copy + Int32 index lists −67 (pinned); and fill the pinned store straight from `deep_zoom_ics_chunks` (the setup transient
of HybridZoom, ~110 B/particle = 0.7 TB at 6.44e9, becomes O(chunk)).

## 8. Tests, suites, GPU time, problems

- New tests: Panphasia (Float32 spectra, hand-off spectrum, blocked layout, nspec 2/3, c = 1…21; CPU + CUDA), StreamFFT (`spectral_apply_fill!`, aliased and
  Float32 stores; `Engine(group = 1)`), `scripts/icfast/test_fast5_gpu.jl` (9), `test_cardroute_gpu.jl` (written, not yet run), ZoomLPT `test_ics2.jl` (559).
- Suites: **Panphasia 69/69** (CUDA), **StreamFFT 143/143** (CUDA), **ZoomLPT 1260 pass / 2 broken** (CPU-only; the 2 = GPU-subprocess skips).
- GPU time ≈ 0.25 h (tests only).
- Problems: (1) my first queue started test_fast5 9 s after P18's level-28 prep was SIGKILLed (not by me; my scripts send no signals) — all GPU work
  now runs under `flock gpu.lock`; (2) the queue's l26_def entry had a word-splitting bug (no-op) — fixed in queue5.sh; (3) `BlockedSpec` release
  wrote `nothing` into a typed field (caught by the GPU test, fixed); (4) StreamFFT's pinned registry does not know CUDA.pin'd arrays (check dropped);
  (5) P18's CUFFT_INTERNAL_ERROR: the DeepDisp routing now counts cuFFT work areas (§4b).

### 4b. cuFFT work areas in the device routing (P18 bug, commit 23a326d1)
cuFFT allocates plan work areas outside the CUDA.jl pool (~15 GB for the level-27 coarse-footprint solve, P ≈ 1160).  `_iso_ka!` keeps a solve resident
only if pool (solve + the level's fields) + `cufftEstimateMany` work of its plans (pruned: 2-D R2C/C2R + 2 × 1-D C2C; full: 3-D R2C/C2R) +
`DEEPDISP_KA_CARD_RESERVE_GIB` (4) ≤ the card's memory, else the parity / Path-B solve (logged once per grid).  `ic_plan(...; cufft_frac)` adds the
term to the device estimate (fraction to be set from the test's printed estimates).
