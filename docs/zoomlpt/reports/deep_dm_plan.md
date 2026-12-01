# Deep-DM plan for the C5b collapse halo: Lagrangian region, confined refinement, m_DM < 0.01 Msun, out-of-core gaps (30 Nov 2026)

CPU only (<= 8 threads, off node 6), no GPU used.  Data: C5b `snap_nH1e+06` (z = 21.738, host M200m 1.749e6, R200 165.5 pc, N200 = 14 839), C5 `snap_nH1e+05` (z = 21.792), C5b `1e+03` (z = 21.997); flattened with `chemfix_dump.jl`, particle q from `v2/q.h5`; outputs `deepzoom/gas/deep/n3/chemfix/{v4,v5,v6}/`.  Scripts (`lib/ZoomLPT/scripts/gas/`): `deepdm_lagrangian.py` (§1), `deepdm_blocks.py` (§2), `deepdm_nref_model.py` (§2), `deepdm_budget.py` (§3).
**Corrections to the brief.** (i) The tier-0 set is the whole Lagrangian ball of radius ~151 kpc/h (15.63e6 particles, 1.55e9 Msun); the 855 824 particles with |q| < 57.5 kpc/h are only the tracker's `coreidx` subset (V = 7.97e5 (kpc/h)^3).  (ii) 99.2 Msun is the DM mass (V = f_c dx^3, dx = 1/1024 Mpc/h = 0.977 kpc/h); the halo finder and IC reports use total matter, 117.85 Msun (M200m = 14 839 x 117.85).  (iii) "Level" numbering: C5b's ICs are L24 (dx 0.977 kpc/h); mass falls 8x per level: **L28 = 0.0242 Msun (DM; 0.0288 total) misses the target; L29 = 0.00303 (0.00360) meets it**.  L28 is what `p19/l28v2` has (0.029 total).  So 4-5 more levels from L24 means L28/L29, not 29-33; L30+ is not needed.

## 1. Lagrangian region of the host (tier-0 particles within k R200 of the host centre, mapped to q)
Volumes in (kpc/h)^3; lengths in comoving kpc/h; patch = tier-0 ball (V = 1.455e7) / |q| < 57.5 ball (7.97e5).  Mask = occupied lattice cells (0.977 kpc/h), dilated by 1 / 2 cells.

| set (1e6) | N | M_DM / M_tot [Msun] | q centroid | bbox | R_bound / r99 | ellipsoid axes, V | hull V | mask V / +1 / +2 | mask+2 as fraction of tier-0 / 57.5-ball |
|---|---|---|---|---|---|---|---|---|---|
| 1 R200 | 14 838 | 1.47e6 / 1.75e6 | (-10.1, -9.4, 32.7) | 49 x 29 x 23 | 25.8 / 22.5 | 25.1, 16.4, 11.5; 1.98e4 | 1.44e4 | 1.38e4 / 1.90e4 / 2.50e4 | 1.7e-3 / 3.1e-2 |
| 2 R200 | 23 533 | 2.33e6 / 2.77e6 | (-9.8, -9.6, 32.9) | 55 x 34 x 30 | 28.3 / 25.9 | 28.8, 19.2, 13.5; 3.12e4 | 2.25e4 | 2.19e4 / 2.88e4 / 3.67e4 | 2.5e-3 / 4.6e-2 |
| 3 R200 | 47 898 | 4.75e6 / 5.65e6 | (-13.5, -6.4, 36.8) | 67 x 45 x 43 | 39.0 / 34.2 | 39.4, 25.2, 18.2; 7.55e4 | 5.00e4 | 4.46e4 / 5.65e4 / 6.94e4 | 4.8e-3 / 8.7e-2 |

Stability (1e3, z = 21.997, R200 = 160.6 pc, N200 = 14 036): the 1e3 sets (N = 14 035 / 22 373 / 42 241; mask V 1.31e4 / 2.08e4 / 3.93e4) are exact subsets of the 1e6 sets (all 14 035 of 14 838, 22 373 of 23 533, 42 241 of 47 898 included; centroids within 0.1-2 kpc/h).  The centroid moves by <= 1 kpc/h (|c| 35.4 -> 35.5 for 1 R200, 38.8 -> 39.7 for 3 R200) and the set grows by 6-13 %, so the 1e6 mask contains the earlier one; later stages need the dilation (+2 cells = 2 kpc/h) as headroom.  The region is a 2.5:1:1 filament, so **a spherical tier-0 region at R_bound would cost 3-6x the particles** (3 R200: 2.5e5 vs mask 4.5e4).

## 2. Grid blocks outside the Eulerian region E of the 3 R200 set
E = level-5 cells (0.977 kpc/h) occupied by the set's particles at the snapshot, dilated by 2 cells: 5 710 cells = 5.3e3 (kpc/h)^3 (bbox 24 kpc/h = 1.6 kpc proper); dilated by 8: 2.7e4.  Snapshots hold leaf cells only within +-35 kpc/h of the densest cell, so "inside E" is counted there (blocks = 8^3 cells, leaf blocks + parents of finer blocks) and "outside" = `levels.csv` total at the step - inside.  C5b 1e6 (step 520 totals; E dil 2):

| level l (dx kpc/h) | blocks | in E | outside | leaf cells | outside |
|---|---|---|---|---|---|
| 0-4 (31 ... 1.95) | 11 614 | 0 | 100 % | 4.29e6 | 100 % |
| 5 (0.977) | 16 993 | 36 | 99.8 % | 6.46e6 | 100 % |
| 6 / 7 / 8 / 9 | 35 046 / 19 447 / 6 089 / 1 340 | 157 / 617 / 853 / 582 | 99.6 / 96.8 / 86.0 / 56.6 % | 16.7e6 / 9.57e6 / 3.03e6 / 0.66e6 | 99.9 / 97.7 / 86.8 / 59.0 % |
| 10-18 (Jeans) | 5 191 | 5 085 | 2.0 % | 2.36e6 | 2.1 % |
| **all** | **95 720** | 7 330 | **92.3 %** | 43.06e6 | **92.5 %** |

C5 1e5 (z = 21.79, NREF 16): 134 562 blocks, 128 963 outside (**95.8 %**), leaf 60.46e6, 96.0 % outside; l = 6-9: 44 515 / 31 506 / 13 587 / 3 084 blocks, in E 157 / 661 / 904 / 578.  Dilation 8 changes the kept blocks by +1.7k.  In E the block count is almost independent of NREF (16 vs 24: 2 300 vs 2 209 at l = 6-9), i.e. E is set by gas/nesting, the outside by the DM threshold.
**Memory saved.**  Calibration: 30.3 GiB in use / 95.7k blocks (minus 1.5 GiB particles) = 315 kB per B = 8 block (pool reserved 41.4 GiB at 101k, OOM at 135k = 330 kB/block).

| scenario (C5b 1e6) | blocks kept | grid GiB (in use) | saved | C5 1e5 kept / saved |
|---|---|---|---|---|
| now | 95 720 | 28.1 | - | 134 562 |
| A: levels >= 6 confined to E; l <= 5 as now | 35 900 | 10.5 | 17.5 GiB (62 %) | 44 000 / 26.6 GiB |
| B: also level 5 confined to E | 18 900 | 5.5 | 22.5 GiB (80 %) | 19 800 / 33.7 GiB |

Implementation without kernel changes: give particles outside the mask zero refinement-driving mass (`:mfine` exists in the store, `zoom_tiers.jl:331`; GasZoom's `pol` path must be checked to use it).  Levels <= 4 stay (whole box, 11.6k blocks).
**NREF / exponent for ~35 GiB.**  Budget: 35 GiB / 1.25 pool factor = 28 GiB in use.  Block counts in E from an NGP model of the tier-0 particles (flag n >= 0.4 NREF 2^(e (l-5)), NBUF 2, parents; kappa 0.4 fitted: l = 6-9 model/actual 0.38, 0.51, 0.61, 0.99; relative scaling only), E-fill bound = uniform refinement of E: l <= 9: 52k blocks (16 GiB, 4 pc proper), l = 10: 365k (no).

| (NREF [L24 tier-0 masses], e) | model in-E blocks l = 6-9 | x baseline | est. in-E blocks (all l >= 6) | grid A / B [GiB] |
|---|---|---|---|---|
| (24, -0.3) now | 547 | 1 | 7.3k | 10.5 / 5.5 |
| (24, -0.6) | 2 953 | 5.4 | 17k | 13.4 / 8.4 |
| (8, -0.3) | 3 888 | 7.1 | 20.8k | 14.5 / 9.5 |
| **(8, -0.6)** | 45 584 (= E-fill) | saturated | 57k | 25.1 / **20.1** |

(8, -0.6) puts E at ~4 pc proper resolution (level 9) everywhere and leaves ~3 GiB (A) or ~8 GiB (B) of the 28 GiB for resident particles; NREF 8 / e -0.45 is the safer first step (~12-15 GiB).  In physical mass: threshold 943 Msun at l = 5 falling 2^(-0.6 (l-5)).  With L29 particles the same M_ref stays valid (6e4 particles per cell at threshold); NREF must be re-expressed in Msun, not in new tier-0 masses.

## 3. Budget for m_DM < 0.01 Msun (new tiers confined to the Lagrangian mask)
Tier j covers tier j-1 plus a buffer b x spacing_j (b = 1-2 coarse cells, as in the brief); finest region = mask + S lattice cells.  Such shells are thin (total buffer 1.9 b kpc/h) so the finest tier dominates; the as-built L28 tiering has radius ratios 1.39 per tier, which would add x1.31.  New-particle counts (S = 2, b = 1 / 2; net of the removed L24 particles; per tier at L29, S = 2, b = 2, 3 R200: 2.44e9 / 6.1e6 / 1.5e6 / 3.8e5 / 9.7e4 for L29 ... L25):

| set | L29 (3.0e-3 Msun) N | + wide shells x1.31 | L28 (2.4e-2 Msun) N | + wide | spherical region at R_bound, L29 |
|---|---|---|---|---|---|
| 1 R200 | 8.9e8 | 1.2e9 | 1.1e8 | 1.5e8 | 2.5e9 |
| 2 R200 | 1.3e9 | 1.7e9 | 1.6e8 | 2.1e8 | 3.3e9 |
| 3 R200 | 2.45e9 | 3.2e9 | 3.1e8 | 4.0e8 | 8.7e9 |

(S = 1 reduces by 25 %; the full per-tier table is `v6/budget.md`.)  Bytes use the lean store: pinned host 74 B/particle (`particle_lean.jl`, measured at L28: 65 GB for 8.3e8), host RSS after setup ~163 B (135 GB), IC file 31 B, device-resident 73 B (P17b) or 0.6 GiB of tile sets when streamed, PCIe 158 B/particle/step (97 H2D + 61 D2H, P18 at ~11 GB/s effective).

| case | N | pinned host | RSS at setup | device if resident | PCIe per step / time (C5b needed 1 494 steps) |
|---|---|---|---|---|---|
| L28, 2 R200 | 2.1e8 | 16 GB | 34 GB | 15 GB | fits resident (with grid B 5.7-10 GiB: ~21-25 GiB) |
| L28, 3 R200 | 4.0e8 | 30 GB | 65 GB | 29 GB | resident only with grid B; else stream |
| L29, 2 R200 | 1.7e9 | 126 GB | 280 GB | 124 GB (impossible) | 270 GB, ~25 s/step, ~10 h (S9 time bins may cut) |
| L29, 3 R200 | 3.2e9 | 237 GB | 520 GB | 234 GB | 510 GB, ~46 s/step, ~19 h |

All fit the 2 TB host; only L28 fits the 46 GB card resident.
**Gas at matching resolution.**  Min. gas mass per cell = (f_b/f_c) NREF m_DM = 0.188 x 8 x m_DM: **4.6e-3 Msun (L29), 3.7e-2 Msun (L28)**.  Gas inside R200 is 1.30e5 Msun (C5b 1e6), ~4.5e5 inside 3 R200 (assuming the same ~50 % baryon fraction); a uniform mass-resolved grid needs M/m cells: L29 2.8e7 (R200) / 9.8e7 (3 R200); L28 3.6e6 / 1.2e7.  At 700 B per leaf cell (315 kB per block, 450 leaf cells/block): L29 **20 GB / 69 GB** (3 R200 does not fit 35 GiB), L28 **2.5 / 8.5 GB**.  The collapse needs far less: the Jeans-refined cores (n_H 1e6-1e7) hold ~0.1-0.2 Msun per cell, so the physical-mass threshold of §2 (not NREF 8 at 3e-3 Msun) sets the cell count; deeper particles buy Poisson noise, not extra cells.
**IC pipeline.**  Level L29 in the existing design (`level29.md`, IC_fast5 §6): levelmin 10, 10 tiers, finest DeepDisp 3098^3 = 3.0e10 cells, 6.44e9 particles, PANPHASIA to level 29 (limit 50, MUSIC2-deep 64-bit patched, depth not an issue), host 1.29 TB peak, pinned 0.48 TB, NVMe 2.8 TB, 6.5 GPU-h (IC_fast5: 4.5-5 h) - **the level-streamed / disk-backed pipeline is not implemented ("weeks"), the planner refuses it without that design**.  Our region is smaller: finest patch cube ~2 330^3 (2 R200) to 2 720^3 (3 R200) = 0.42-0.67 of 3098^3, so scaling the plan: ~0.5-0.8 TB host, 2-4 GPU-h, ~1.2-2 TB NVMe (unvalidated).  L28 uses the validated pipeline as is (finest 1560^3, 47 min GPU, 1.06 TB host peak, 8.3e8 particles; our region needs ~1400^3).  **New requirement either way: tiers are spherical (`R_f`, `tier_rout`), a mask/ellipsoid-shaped tier-0 region needs generator support (`nested_setup` zone test); est. 1-2 weeks + validation (not checked in code)**.  Also the 1e3-1e6 growth means choosing the target mask from the latest snapshot (1e6) plus 2 cells.

## 4. Out-of-core status for GasZoom collapse runs (blockamr-stream, ADR-0009 S3-S10)
Available in the branch beyond the "Final summary": any level >= 1 can stream, parents included (S7); regrid in place on streamed levels (`stream_regrid.jl`, chunk-wise flags, re-stream by block origin incl. `mass_exponent`/Jeans flags); streamed particles together with streamed grid (S8); particle time bins (S9).  `run_gas.jl` uses none of it (`scheme = :rk2`, resident particles and tracker arrays).

| # | gap (file anchor) | answer / effect | work (estimate) |
|---|---|---|---|
| G1 | RK2 hydro: `stream.jl:341, 1144` require `:ctu` | collapse runs cannot stream gas blocks at all; either port RK2 stage buffers + stage-1 face exports to the chunk hydro, or switch GasZoom to CTU (physics change: rerun C5b ~1.6 GPU-h + convergence check) | 2 wk (port) / 4-5 d (CTU switch + validation) |
| G2 | per-level steps: `set_levelstep!` refuses `:stream` (ADR S10; weights hard-coded `stream.jl:~1004`) | GAS_LEVELSTEP=1 is on in all C runs; pass n, lambda_c through `_stream_advance_w!` and the captures | 3-4 d |
| G3 | regrid every step (GAS_REGRID=1, cascade, `_regrid_due!` returns `nothing` -> always regrid, `zoom_gas.jl:1162-1166`) | streamed regrid exists but costs ~0.45 s+ per call and re-streams changed levels (host migration scales with blocks); C5b steps take 3.8 s: need the chunk-wise flag count (`_stream_criterion!`) as the adaptive trigger, `grow_only`/`build_margin` through `stream_regrid` | 3-4 d |
| G4 | diagnostics / snapshots / checkpoint read device pools: `leaf_cells_in_box`, `leaf_cell_densest`, `_cov_mask!`, `gas_diag`, `save_checkpoint`, `gas_restart_state` (errors with streamed particles, `zoom_gas.jl:1063`) | need host-pool (or chunk-wise) variants | ~1 wk |
| G5 | particles: `HybridZoom(pstream)` + S8 exist, but `run_gas.jl` indexes `hz.parts` (coreidx, VDEV, `_upos`, `core_state`, contam monitor, snapshot px/py/pz) | run17.jl already did the O(chunk) rewrite; port it | 3-4 d |
| G6 | lean store (74 B) is rejected with S8 streamed grid levels (`particle_lean.jl` header: static selections sorted per sub-store) | with streamed grid + streamed particles one must use `BAM_PLEAN=0`: 160-177 B/particle pinned (L29 2 R200: 270-300 GB, 3 R200 500-570 GB; fits 2 TB), or make the selection predicate sort-compatible | 0 (accept) / 1-2 wk |
| G7 | MG work vectors stay resident (S8 restriction 1): oversubscription cap ~4x | 35 GiB device -> ~140 GiB of grid at best; the confined grid of §2 (6-22 GiB) never needs it | none needed |
| G8 | streamed level must be static during its W-cycle; parent resident or windowed; core levels 10-18 (6k blocks) too small to stream | stream only l = 6-9 (61k blocks = 19 GiB now) - which confinement already removes | n/a |

Answers: **gas blocks: not streamable in collapse runs today (G1, G2, G3); particles: streamable in the store but not in `run_gas.jl` (G5, G6); the every-step regrid is the thing that breaks (G3: trigger returns `nothing` for streamed levels, re-stream cost per regrid)**.  Total to make GasZoom stream gas + particles: ~5-7 weeks of work (G1-G6), ~1 wk for diagnostics/snapshots alone, plus GPU validation (>= 4 h).

## Recommended path
1. **Confine DM/gas refinement to E** (§2, scenario B, 22 GiB saved): 1-2 days (mfine mask + per-level test); no streaming needed; take NREF 8, e -0.45..-0.6 -> ~4 pc resolution over the whole 3 R200 image.  Re-run C5b with it (1.6 GPU-h) before any new ICs.
2. **L28 ICs on the 2-3 R200 mask** (1.6-4e8 particles, resident 12-29 GB): needs mask/ellipsoid tier support in the IC generator (1-2 wk) and the existing L28 pipeline (~1 GPU-h); gives 0.024 Msun (2.4x above target; test whether the collapse changes between L24 and L28 before paying for L29).
3. L29 only if step 2 still shows DM-noise sensitivity: needs the unimplemented level-streamed IC pipeline (weeks, 2-4 GPU-h) and G1-G6 (5-7 weeks) for 1.3-2.4e9 particles.
