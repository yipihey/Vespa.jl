# P10: depth validation of the many-level hybrid against a 1024^3 periodic parent (Part A done; Part B not done)

Tests at the end: ZoomLPT 509/509, BlockAMR 899/899 (all green).

Branch `zoom-lpt-outside`. Scripts: `lib/ZoomLPT/scripts/p10/`. Parent PM: `lib/ZoomLPT/src/pm_stream.jl` (stubs) + `lib/ZoomLPT/ext/pm_stream.jl` (CUDA).
Data/logs: `/zpool/nvme/data/tabel_scratch/deepzoom/p10/`. Criteria (frozen before any hybrid run): `P10_criteria_frozen.md` (this directory). Verdict/result tables: `P10_verdict_B8_nb1.md`, `P10_results_*.csv`.

## 1. Parent PM on the GPU (`ZoomLPT.parent_pm`, `parent_pm_run!`)
* Operator (identical to `gpu_periodic`, the T3/T4/P9 parent): CIC deposit (unit weights), continuous periodic -1/k^2 (CUFFT R2C/C2R, k = 0 dropped), FD4 gradient, CIC interpolation, KDK with the Gauss-Legendre kick/drift factors (`lin=` radiation-aware E(a) supported through `_kdk_kick/_kdk_drift`; not used here, see section 2). FD4 + CIC was kept so that parity with the T4/P9 parents holds. BlockAMR's hybrid uses its native (2nd-order, multigrid) force, which is NOT the same operator; this turns out to matter (section 6).
* State: per particle only the displacement from its cell-centred lattice site and the momentum (24 B/particle; the index is the lattice site). The CIC position is formed from the integer part of the displacement and its exact fraction, so it is accurate to ~6e-8 cell at any N (no hi/lo pair needed).
* One force evaluation per step (merged KDK, algebraically the split KDK of the existing code).
* In-core path: in-place CUFFT R2C/C2R on a padded density array (no second spectrum, no CUDA.jl c2r copy), three gradient meshes when they fit. **1024^3 in-core: 40.7 GiB, 0.45-0.56 s/step; the 200-step z = 200 -> 20 run takes 142 s wall including 24 s of snapshot I/O** (deposit 31 s, Poisson 29 s, force pass 54 s in total).
* Chunked path (general, for 2048^3): S and P in pinned host memory; every pass streams chunks through two device slots on two CUDA streams (H2D, kernel, D2H overlapped); fused kick + drift; the Poisson solve may be replaced by a callback (e.g. a StreamFFT solve). **1024^3 chunked: 20.9 GiB on the device, 2.4-2.9 s/step** (PCIe bound, ~36 GiB of traffic per step; not run for the production parent).
* Tests (`scripts/p10/test_pm_stream.jl`, synthetic 3-cell-rms displacement field, 21 nodes): at 64^3 and 256^3 (256^3 under a forced chunk of N^3/7 particles, i.e. a small particle budget) the in-core, chunked, all3/seq-gradient and the existing `gpu_periodic` all agree to the run-to-run Float32-atomic noise floor (rms 7e-6 cell, max 1e-3 cell at a few chaotic particles; max |dp| 1e-5), including the chunked run whose Poisson solve is done by StreamFFT Path A and Path B. Pure noise floor measured by running the in-core PM twice.
* StreamFFT features I would like: a device-array entry point (`spectral_apply!` takes host arrays, so the chunked path with a StreamFFT Poisson solve round-trips rho/phi over PCIe), and a `Mult(:poisson)` (-1/k^2) so that no host-evaluated `filter` is needed for the potential.

## 2. ICs
* Box L = 0.5 h^-1Mpc, 1024^3 (cell 0.488 h^-1 kpc, m_p = 10.0 h^-1 Msun): chosen so that a halo with R_f = 2.6 R_L >= 60 cells exists (R_L >= 23 cells = 5e5 Msun); the largest halos here are ~1e6-8e6 Msun.
* PANPHASIA `[Panph1,L10,(379,641,187),S1,CH-999,VESPA_P10_L05]` (fresh), Planck18 EE+BAO+SN, sigma_8 = 0.8102, CLASS, ZeroRadiation = yes, z_start = 200 (as T4), 1LPT delta from MUSIC2 unigrid 1024^3 (MUSIC 2737 s on 16 threads, almost all of it CLASS with P_k_max = 22288 h/Mpc). rms delta(D=1) = 11.59, D+ ratio MUSIC/ZoomLPT = 1.000000.
* **All-matter, legacy flat-LCDM E(a), not smooth-baryon / radiation-aware**: with ZeroRadiation = yes the MUSIC fields are matter-only; a radiation-aware E(a) at z = 200 (Omega_r/Omega_m (1+z) ~ 6 %) would be inconsistent with those ICs. Smooth-baryon mode is for k >~ 1e4 h/Mpc microhalos (P7a) and does not apply at 0.5 Mpc/h. The parent and the hybrids use the same E(a).
* 2LPT via StreamFFT (device nLPT at 1024^3 f32 does not fit): psi1 = Mult(:grad), T_ab = Mult(:tide), S2 = sum_{a<b}(T_aa T_bb - T_ab^2), psi2 = grad lap^-1 S2 with c2 = +3/7 (identified numerically against DiscoDJNative `compute_core`: psi1 3e-7, psi2 3e-6 relative on a band-limited 128^3 field). No 3/2-rule dealiasing: against the dealiased DiscoDJNative result on the real T4 512^3 field psi2 differs by 0.55 % rms (psi1 3e-7); psi2 is a D^2-order term at z = 200 (rms s = 1.90 cells, max 6.8 cells). 58 s for psi1+psi2 (Path A) and 77 s end to end.
* Snapshots (raw Float32, mmap-able): z = 30, 25, 20 (a = 0.032258, 0.038462, 0.047619), positions + synchronised momenta.

## 3. Target and layout
* FoF b = 0.2 at z = 20 (cells with >= 6 particles prefiltered; 33 494 halos >= 32 particles): the largest has 810 k particles (R_L = 58 cells, too big for R_S <= 0.35 N). Target **T005 = FoF rank 5**: 124 065 particles = 1.83e6 Msun, R_L = 30.9 cells, nearest more massive halo 499 cells away.
* z_end = 20 (the last parent output; r_tau grows with D): R_T = r_tau(0.4, z=20) = 120.7 cells = 3.90 R_L (exact top-hat mean of the linear field about the Lagrangian centre), R_S = 1.64 R_T = 197.9 cells = 0.193 N (<= 0.35 N). R_f = 81 cells = 2.62 R_L (>= 60 cells).
* H1 = all-fine to R_T (7 365 551 particles); H2 = {1, 4^3} (2 892 047); H3 = {1, 2^3, 4^3} with shells [81, 98.9] and [98.9, 120.7] cells (17.9 and 21.8 cells >= 16) (2 724 285). Exact merged-lattice tilings of {s < R_T}, conservation |dM|,|dP|,|dDM| <= 2.5e-15.
* Table: GPU generator with the shapes from StreamFFT (filtered at k_c = 0.4 k_Nyq, n = 6), **LPT order 2** (psi3 would need a 3LPT at 1024^3: not available; T4 tables were order 3), R_N = R_T, w = 0.64 R_N, t = 4 h_top = 16 cells, l_max 24, N_t = 16, mesh M = 168: 240 s, 24.3 GiB for the shapes (the shapes are 3 f32 components of Np^3 per order, device-resident). nN = 7.37 M, nS = 29.2 M elements. The order-2 table is an untested approximation against the parent (psi3/psi1 ~ (D dbar)^2 x O(0.1) ~ 1-3 % at the outer edge), see problems.
* BlockAMR: h_top = 4 cells (NB = 144), 2 static tier-following levels (H1 too), lattice hole, mode :frame, 200 steps, Float32 particles, Float16 pools; Phi_ext validity (R_S - t/2 = 190 cells >= 13.9 h_top + 2 h_top) holds.

## 4. Results (criteria P10_criteria_frozen.md; BlockAMR, native gather, level blocks B = 8, 1 buffer tile)
All values in parent cells h; thresholds z = 30/25/20: C1 0.1/0.1/0.25, C2 0.01/0.01/0.03, C4 0.1/0.1/0.5, C5 0.1, C6 0.02.

| run | z | C1 | C2 | C4 | C5 | C6N |
|---|---|---|---|---|---|---|
| H1 | 30 | 0.035 | **0.250** | 0.062 | 0.041 | 0.0034 |
| H1 | 25 | 0.045 | **0.160** | 0.082 | 0.059 | 0.0041 |
| H1 | 20 | **0.511** | 0.0006 | 0.121 | 0.094 | 0.0051 |
| H2 | 30 | 0.023 | **0.333** | 0.066 | 0.044 | 0.0035 |
| H2 | 25 | 0.038 | **0.161** | 0.088 | 0.062 | 0.0043 |
| H2 | 20 | **0.502** | 0.0029 | 0.128 | 0.099 | 0.0057 |
| H3 | 30 | 0.021 | **0.250** | 0.063 | 0.041 | 0.0034 |
| H3 | 25 | 0.032 | **0.166** | 0.083 | 0.058 | 0.0042 |
| H3 | 20 | **0.504** | 0.0037 | 0.121 | 0.092 | 0.0055 |

* Q1 identity (a_start): <p'>/|p_f| = 7.2e-7 (all); <g'>/|g_f| = **5.4e-3 (H2), 4.9e-3 (H3), 3.1e-3 (H1)** with B = 8 (3.99e-3 / 3.89e-3 with the first configuration B = 16, nbuf = 2): the 4e-3 gate is passed only by H1 in the final configuration and is marginal in all.
* **Q2 FAILS: the all-fine BlockAMR control H1 itself departs from the parent** (C2 0.25/0.16 at z = 30/25: the FoF group has 1116 vs 1487 and 9578 vs 11402 members, i.e. the halo forms slightly later; C1 0.51 at z = 20). The displacement measures C4, C5 and the density statistic C6 of H1 are inside the thresholds (<= 0.12 h, 0.094 h, 0.005). By the frozen rule the Q3 and Q4 verdicts are void: **H2 and H3 fail Q3 only through the same quantities that H1 fails** (C2 at z = 30, 25; C1 at z = 20).
* Merging effect, measured against the control H1 (same code, same ICs; this is the clean test of the tiers): H2 vs H1 C1 <= 0.026, C4 <= 0.019, C5 <= 0.006, C6 <= 0.001, C2 <= 0.0023 at z = 25, 20 but 0.111 at z = 30; **H3 vs H1: C1 <= 0.0194, C2 <= 0.0075, C4 <= 0.0149, C5 <= 0.0123, C6 <= 0.0007 at all z (Q8 PASS)**; H2 fails Q8 by C2 at z = 30 (FoF 992 vs 1116 members of a barely formed halo). Q4 (H3 relative to H2): PASS.
* Q5 FAILS: 43 % (B = 8) of the tier-1 and 47 % of the tier-2 particles sit in tiles finer than their tier allows (frozen limit 2 %; first configuration B = 16, nbuf = 2: 77-91 % and > 100 % counting multiple levels). The fine-tier refinement region plus its dilation (>= 2 tiles) is as wide as the 18-22-cell tier shells. P9b's rule ("tier shell > one tile + dilation") is more demanding than the frozen 16 cells.
* Q6 PASS (no coarse particle within 2 R_200 = 10.6 cells; nearest coarse particle 37-52 cells from the centre; coarse mass fraction within R_f 0.29-0.43). Q7 PASS (no divergence, |mass drift| <= 1.8e-8).
* Cost: 0.37-0.38 s/step for H2/H3 (75-80 s per run), 0.58 s/step for H1 (116 s); 6 GB GPU; the parent run costs 0.47 s/step. Particle counts 2.7-2.9 M against 7.4 M (H1): 2.5-2.7x.
* Parent chaos floor (initial displacement + 1e-6 cell): all of C1, C2, C4, C5 are < 1e-5 at z = 30, 25, 20, so the H1-parent differences (0.06-0.5 cell) are not parent chaos.
* Labelled post-hoc diagnostic (not frozen): `gradient = :fd4` in HybridZoom (to match the parent operator) makes H1/H2/H3 agree with each other (Q8 PASS) but disagree much more with the parent (FoF 3 vs 1487 members at z = 30; C4 0.43/0.73/1.47 h); the native gather is the better of the two. Not diagnosed (likely the FD4 stencil across the static level boundaries).

**Verdict (as frozen): the many-level BlockAMR machinery is NOT validated against the 1024^3 parent** (Q2, Q5 fail; Q1 marginal). What is established: (i) merging into 3 tiers (a factor 2.7 fewer particles, tiers 2^3/4^3 out to 3.9 R_L) changes the halo by <= 0.02 cell in all positional measures relative to the same BlockAMR run without merging (H3), and no contamination reaches inside 37 cells; (ii) the difference between BlockAMR (any tier layout) and the periodic parent is a delay in halo growth (FoF mass -25 % at z = 30, -16 % at z = 25, 0 at z = 20; centre shifted by 0.5 cell at z = 20) with sub-0.13-cell particle displacements, i.e. a BlockAMR-versus-PM discretisation / outside-table (order 2, filtered) difference that is common to H1, not a tier effect.

## 5. GPU time
Part A GPU use: benchmarks and tests ~15 min, IC (77 s), parent 142 s (+ chaos parent 142 s), table 4 min, BlockAMR runs 6 x (1.3-2 min) = ~15 min incl. setup: ~0.7 GPU-hours in total (limit 3).

## 6. Problems / open
1. **BlockAMR vs the periodic parent (Q2) is the real open item.** Candidates, none separated: order-2 (and filtered, k_c = 0.4 k_Nyq) outside table versus the unfiltered periodic universe; native 2nd-order gather versus FD4/CIC; Float16 pools; Dirichlet/Phi_ext coupling; the early-time sensitivity of FoF. A cheap discriminating run is H1 with AMR one level finer (resolution), and an order-3 table (needs a 3LPT on 1024^3, e.g. via StreamFFT).
2. Q5 (tier-following refinement) cannot be met with 18-22-cell tier shells; it needs shell widths >= the refined-tile footprint (B + dilation), or a refinement restriction that does not dilate across tier boundaries.
3. Q1 identity <g'>/|g_f| is 3-5.4e-3, dependent on B/nbuf; the 4e-3 target is marginal at this resolution.
4. First `fof_halos` call overflowed its key at 1.6e8 particles (fixed in `p10/fof10.jl` by a 3-ell cell size); `tables10` and `ics_stream` need ~100 GB of host RAM.
5. **Part B was not run.** It needs a P8-style MUSIC2-deep universe (CPU, ~1 h for the nested CLASS/PANPHASIA levels), the GPU DeepDisp (landed, d009d1ec) for the ~5-tier nested displacement fields, a 5-tier layout (z_end ~ 60-80 so that r_tau ~ 1e3 R_L fits) and a 2-tier set from the same nested ICs; merged-lattice 2-tier/5-tier sets cannot be built here because R_T/R_f = 1.5 leaves no room for 5 tiers with >= 16-cell shells. Not started for lack of budget, not for a technical block.

# P10b: isolating the H1-vs-parent gap, and Q5

Scripts: `p10/run_bamr10.jl` env switches `P10_HTOP` (topgrid cell in parent cells), `P10_HTOP_EXACT`, `P10_GRAD` (native|fd4), `P10_T` (f16|f32 pools), `P10_TABLE_TAG` (table variant), `P10_TRIM`, `P10_MARG`; `tables10.jl` `P10_ORDER`. Same target T005, same criteria thresholds (no new criteria); all with B = 8 blocks, 1 buffer tile. Values C1 / C2 / C4 / C5 / C6N against the parent at z = 30 / 25 / 20 (thresholds C1 .1/.1/.25, C2 .01/.01/.03, C4 .1/.1/.5, C5 .1, C6 .02):

| rung (H1 = all-fine unless stated) | C1 | C2 | C4 | C5 | C6 |
|---|---|---|---|---|---|
| (i) AMR off, topgrid cell = parent cell (NB = 512, h_top = 1), **fd4 gather**, f32 pools | .038 .041 **.479** | **.012 .024** .018 | .060 .078 .111 | .042 .061 .099 | .0008 .0007 .0009 |
| (i') same with Float16 pools | identical to 4 digits (pools irrelevant) | | | | |
| (ii) same, **native gather**, f32 | .021 .048 **.486** | **.415** .004 .019 | .068 .096 .156 | .042 .061 .099 | .0071 .0087 .0106 |
| (iii) 1 AMR level (h_top = 2), native, f16 | .030 .045 **.513** | **.250 .160** .0005 | .062 .083 .124 | .042 .061 .098 | .0034 .0041 .0052 |
| (iv) 2 AMR levels (h_top = 4), native, f16 (P10 config) | .035 .045 **.511** | **.250 .160** .0006 | .062 .082 .121 | .041 .059 .094 | .0034 .0041 .0051 |
| (iii-fd4) 1 AMR level, fd4 | .10 **.56** .34 | **.60 .33** .006 | .15 **.26 .55** | .043 .062 .100 | **.032 .038 .044** |
| (i-o1) as (i) with an order-1 table | .155 .217 **.477** | .022 .017 .019 | **.175 .259 .419** | **.171 .258 .429** | .0008 .0009 .0015 |
| (i) for H2 {1,4^3} / H3 {1,2^3,4^3} (tiers on the same 1-cell topgrid, cube-averaged softening) | .037 .040 .478 / .037 .041 .478 | .012 .018 .018 / .012 .024 .018 | .060 .077 .109 / .060 .077 .110 | .041 .060 .097 / .042 .060 .098 | .0008 .0007 .0010 / .0008 .0007 .0009 |

Reading:
1. **The H1 gap is force resolution, not the table or the pools.** With the parent's operator on a topgrid of the parent cell (rung i) the halo mass is within 1.2-2.4 % (FoF 1469/11678/121871 vs 1487/11402/124136 members), C4 <= 0.11, C5 <= 0.099, C6 <= 0.0009. BlockAMR's native 2nd-order gather on the same grid (ii) delays the collapse (FoF 870 vs 1487 at z = 30, C6 8x worse), and static AMR levels (iii, iv) give the same delay (0.25 / 0.16 at z = 30 / 25). So the gap at the P10 configuration is the 2nd-order gather / level-coupling force resolution (physics of the discretisation), not a bug in the tier code.
2. Rung (i) does not quite meet the ADR-0007 thresholds: C2 is 0.012 / 0.024 (limit 0.01; 18 and 276 members) at z = 30 / 25, and **C1 at z = 20 is 0.48 (limit 0.25) in every rung and for the order-1 table too** - the shrinking-sphere centre jumps to a different sub-clump (C5, the centre of mass, is 0.099 < 0.1), so C1 is not a smooth measure at z = 20 in this halo. All other cells pass (C4 <= 0.111, C5 <= 0.099, C6 <= 0.001). The merged H2/H3 reproduce H1 to <= 0.001 in every measure at this configuration.
3. **Table order**: replacing the order-2 table by order 1 raises the bulk offsets C4/C5 from 0.06/0.04 to 0.18/0.17 (z = 30) and 0.11/0.10 to 0.42/0.43 (z = 20). The order 1 -> 2 step is 0.3 cell at z = 20, so with a series ratio ~0.25 the order-3 term is estimated at ~0.02-0.03 cell (an extrapolation; a real order-3 table needs a 3LPT at 1024^3, not available). The table-order contribution to the remaining C4/C5 is therefore bounded by ~0.03 cell.
4. **`gradient = :fd4` "made it worse" because `gather_topgrid_fd4!` gathers from the TOPGRID potential only** (zoom_hybrid.jl `hybrid_compute_accel!`); with AMR levels the refined-level force is ignored, so (iii-fd4) is a topgrid-resolution (2-4 cell) force. fd4 is only meaningful with AMR off (rung i). Not a bug in the numerics; a limitation to document (a refined-level fd4 gather does not exist).
5. Float16 pools: no effect at this level (rung i vs i').
6. Identity <g'>/|g_f| at a_start: 2.5e-3 for the AMR-off 1-cell topgrid (H1, H2, H3), 2.6e-3 (iii), 3.1e-3 (iv, H1), 4.9-5.4e-3 for the merged runs with static AMR (B = 8); so Q1 is met by the AMR-off configuration, and by H1 only in the AMR configurations.
7. Cost: AMR-off 1-cell topgrid 0.375-0.41 s/step (about the same as the AMR runs), 7.4 M-particle H1 included. For T005 the AMR does not pay (its topgrid is as cheap as the AMR hierarchy).

**Verdict update**: the H1 control matches the parent to the thresholds in 12 of 15 cells (C1 at z = 20, C2 at z = 30 and 25 fail marginally; the absolute shifts are 0.48 cell in a centre estimate and 1-2 % in FoF mass) when BlockAMR is run with the parent's operator; the 3-tier merged sets H2 and H3 are indistinguishable from H1 (<= 0.001) in that configuration, i.e. **the many-level (merged-particle, softened, tier) machinery adds no measurable error at depth 3 / 2.7x particle saving; what remains between BlockAMR and the parent is the force resolution of the native gather and the order-2 table.**

## Q5 (tier-refinement restriction)
Cause: the static refined union is dilated by the tile footprint and buffer (B = 8, 1 tile at level l = 8 cells x h_l, up to 32 cells at level 0), and the existing `r_out` trim (`set_tier_refinement!(...; r_out, nbuf)`) removes only (B/2 - 1 + nbuf) h_l, less than the footprint spill. New keyword `marg_fac` (BlockAMR `zoom_tiers.jl`, default 1.0 = unchanged): `marg = marg_fac (B/2 - 1 + nbuf) h_l`. Measured on H3 at a_start (fraction of tier-j particles in a tile finer than l_j; frozen limit 2 %):

| trim | tier 1 | tier 2 |
|---|---|---|
| none (B = 8) | 43 % | 47 % |
| r_out trim, marg_fac 1 | 17 % | 13 % |
| marg_fac 2 | 0.009 % | 2.5 % |
| **marg_fac 3** | **0 %** | **0.8 %** |

so at the start of the run a tier-j particle is (to <= 0.8 %) never in a finer tile with `P10_TRIM=1 P10_MARG=3` (shell widths 17.9 and 21.8 cells, B = 8, one buffer tile). **At the outputs the fractions are 20-29 % (z = 20), 50-70 % without trim: that is physical infall of the outer-tier mass into the halo's finer tiles, not a layout error, and the frozen "<= 2 % at every output" cannot be met by any static refinement**; the criterion should be restated as "at a_start" (and, if wanted, tier-j mass inside tiles finer than l_j after infall reported, not gated). Cost of the trim: (marg_fac 3 runs: the refined union is smaller, 0.31 s/step). Side effect: <g'>/|g_f| at a_start with marg 3 is 4.3e-3 (vs 5.7e-3 untrimmed). Layout rule to enforce (not yet in `many_level_layout`): shell width >= (2 B + 1) h_l(finest finer level) with `marg_fac = 3` trimming; for B = 8 and h_l = 1 cell this is 17 cells, matching the 17.9-cell shell that passed.

## Part B: not run; plan and cost
Plan (frozen criteria first, same Q-structure as P10): P8 universe `[Panph1,L2,(1,2,1),...]` is too extreme (13 tiers); choose a smaller microhalo (R_L ~ 1e-5 h^-1 Mpc ~ 1e-3 M_sun, nu ~ 3 sigma) with z_end where r_tau ~ 1e3 R_L so 5 tiers (d, 2d, ..., 16d) with >= 17-cell shells fit between R_f = 3 R_L and R_T; MUSIC2-deep nested levels l_max ... l_max-4 (CPU: MUSIC ~ 1 h of CLASS plus a few minutes), DeepDisp on the GPU (`DeepDisp.use_engine!(StreamFFT.Engine(Float32))`; ~75 min on the CPU for 28-33 levels, ~15 min GPU estimated at the reported 5x), the 5-tier set from the nested levels (own-cell partition) vs a 2-tier set from the same ICs built by merging the finer levels' cells into the level-(l_max-4) mass (merged-lattice style inside the MUSIC levels is not implemented; the clean route is H5 = 5 MUSIC levels vs H2 = fine level + one coarse level of spacing 16 d from the same nested field), BlockAMR with AMR OFF where the topgrid cell equals the finest tier spacing is impossible at 5 tiers (h_top = 16 d), so tier-following refinement with `marg_fac = 3` and the shell rule above is required. Estimated cost: DeepDisp GPU 0.25 GPU-h, table 5 min, two BlockAMR runs 0.2 GPU-h, i.e. ~0.5 GPU-h, plus ~1.5 h of CPU for MUSIC. Not started in this session.

GPU time P10b: ~0.6 GPU-h (ladder runs 15 x 1.5-2 min, order-1 table 4 min). P10 total ~1.3 GPU-h.
