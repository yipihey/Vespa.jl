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

# P10c: FD4 gather on every AMR level, tier-shell rule, Part B'

Suites after P10c: ZoomLPT 513/513, BlockAMR 921/921.

## 1. `gradient = :fd4amr` (BlockAMR `particles.jl`, `zoom_hybrid.jl`)
`gather_accel_particles!(...; order = 4)` (kernel `_pgather4_k!`): -(1/12h)[8(phi_{+1}-phi_{-1}) - (phi_{+2}-phi_{-2})] at the 8 CIC corner cells of the finest covering level, then trilinear, each level from its own phi pool. The native ghost ring (ng = 2) is one layer too thin for the +-2 taps at the first half-cell of a block, so the hierarchy needs **ng = 3** (`AMRHierarchy(; ng = 3)`; the gather refuses ng = 2 with an error). `HybridZoom(...; gradient = :fd4amr)`; `run_bamr10.jl` sets ng = 3 automatically. Opt-in (it does NOT meet the parent thresholds, see below, so it is not made the default).
Unit test (`test/test_particles.jl`, CPU and CUDA, 11 assertions each): a level-1 block in a 32^3 topgrid, phi = cos cos cos on all cells including ghosts; at cell centres (no interpolation error) FD4 is >5x more accurate than the 2nd-order gather and within the Float32 floor of the analytic gradient, also in the first/last half-cell of the block and on a level-0-only cell; an off-centre point in the first half cell is within the trilinear error; ng = 2 raises.

Ladder rungs (iii) and (iv) with the new gather (H1, native -> fd4amr), against the parent, z = 30 / 25 / 20:

| rung | C2 | C4 | C5 | C6 | FoF members z=30/25 (parent 1487 / 11402) |
|---|---|---|---|---|---|
| (i) AMR off, fd4 (reference of P10b) | .012 .024 .018 | .060 .078 .111 | .042 .061 .099 | .0008 | 1469 / 11678 |
| (iii) 1 level, native | .250 .160 .0005 | .062 .083 .124 | .042 .061 .098 | .0034 | 1116 / 9575 |
| **(iii) 1 level, fd4amr** | .070 .046 .006 | .066 .088 .138 | .042 .060 .098 | .0053 | 1591 / 11922 |
| (iv) 2 levels, native | .250 .160 .0006 | .062 .082 .121 | .041 .059 .094 | .0034 | 1116 / 9578 |
| **(iv) 2 levels, fd4amr** | .072 .045 .0065 | .065 .087 .136 | .041 .059 .094 | .0053 | 1594 / 11916 |

The delay is gone (C2 .25/.16 -> .07/.045) but the halo is now ~5-7 % ahead (more mass than the parent) and C6 is 0.005, i.e. 5-6x worse than rung (i): the remaining AMR-vs-no-AMR difference is not the gather (candidates: the Dirichlet ring from a trilinear parent prolongation, the 2nd-order Laplacian on refined levels vs the spectral topgrid kernel, level-boundary mass deposit). C1 at z = 20 is again 0.49. Merged tiers on top of fd4amr + trim (marg 3), vs the all-fine H1: H2 C1 <= .018, C2 <= .003, C4 <= .022, C5 <= .015, C6 <= .0033; H3 C1 <= .0093, C2 <= .0025, C4 <= .0155, C5 <= .0157, C6 <= .0034: **Q8 PASS for both (the z = 30 C2 failure of H2 with the native gather is gone)**; Q4 PASS; <g'>/|g_f| 5.1e-3 (H2), 4.2e-3 (H3), 3.0e-3 (H1); Q5 at a_start H3 0 % / 0.8 %. Because rung (iv) still fails C2/C6 against the parent, `:fd4amr` stays opt-in.

## 2. Tier-shell rule (hard error)
`ZoomLPT.tier_shell_check(; r_out, dx_f, B)`: every tier shell must be >= (2B+1) finest cells (B = 8: 17); called by `many_level_layout` (keywords `check_tiles = true`, `tile_B = 8`, `tile_nbuf = 1`) and by `BlockAMR.set_tier_refinement!` when `r_out` is given (uses the hierarchy's B). `set_tier_refinement!` default `marg_fac = 3`. Tests: `test_deepzoom.jl` "P10c" (T005 layout passes at B = 8, B = 16 is refused with the numbers 17.9 / 33, the layout refuses narrow shells and `check_tiles = false` overrides). The rule is stated for doubling tiers; a 2-level jump between neighbours (e.g. the merged-lattice H2 = {1,4}) needs about (2B+1)(2^n - 1) cells: H2 (39.7-cell shell) gives 29 % violations at a_start, as measured.

## 3. Part B' (substitute; the microhalo Part B was not run)
**Why the planned microhalo Part B does not work as specified**: five doubling tiers span R_T/R_f <= 2^4 = 16 (geometric radii, shells >= 17 cells), so with R_f = 3 R_L they reach 48 R_L, not r_tau ~ 1e3 R_L (reaching 1e3 R_L needs ~9 tiers, and r_tau(0.4) of a 3-sigma microhalo is 1e4 R_L at z = 30). With R_T = 48 R_L the tau criterion is not met at the tier edge (the table beyond is not in its LPT-valid regime), so only a self-consistency comparison would be possible, and each step of the pipeline (target at 1e-3 Msun, nested MUSIC2-deep to level ~31 with ~25 levels, GPU DeepDisp, own-cell 5-level tier ICs, a 2-level set that skips 3 MUSIC levels) is new and untested; not started. The test of 5 tiers vs 2 tiers can instead be made with the P10 parent as the reference, which is stronger (a periodic parent, exact merged tiers up to 16^3 blocks):

**B' setup** (criteria `P10Bprime_criteria_frozen.md`, frozen before the runs; amended once, before any result: h_top = 4 cells instead of 16 because with B = 8 a 16-cell topgrid puts the refined level-1 union at 0.162-0.166 > R_valid = 0.1365 (Phi_ext rule) for B = 8 and for B = 6, so the 4-cell topgrid is used and the 8- and 16-cell blocks are handled by the cube-averaged softening, refinement tier clipped to the h_top tier): target T005, ICs = parent ICs, R_f = 81, R_T = 190 cells (> r_tau = 120.7), R_S = 311.6 cells = 0.30 N, new table (R_N = 190, order 2, 177 s, 108 M shell elements).
* **H5** = {1, 2^3, 4^3, 8^3, 16^3}, radii 81 / 100.2 / 124.1 / 153.5 / 190 cells (shells 19-37), **3 053 651 particles** (2.63 M singles incl. 0.40 M skin, 324 601 2-blocks, 79 486 4-blocks, 18 918 8-blocks, 2 132 16-blocks) against 28.7 M all-fine: 9.4x fewer.
* **H2b** = {1, 16^3}: 8 092 314 particles, of which only 5 040 are 16-blocks (5.86 M singles beyond R_f: 16-blocks fit only where a whole 16-cube lies in the shell, and without intermediate sizes the spherical boundaries are skins of singles). H2b is therefore a poor 2-tier set; the cost advantage of the 5-tier set over it is 2.7x.
* BlockAMR: fd4amr gather (ng = 3), static levels 2, B = 8, nbuf 1, trim marg 3: 0.34 s/step each (69 and 67 s), mass drift <= 3.5e-9.

Results (parent cells; thresholds C1 .1/.1/.25, C2 .01/.01/.03, C4 .1/.1/.5, C5 .1, C6 .02):

| run vs parent | z | C1 | C2 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| H5 | 30 / 25 / 20 | .137 .160 **.584** | **.112 .347** .011 | .141 .187 .262 | .137 .180 .252 | .0053 .0060 .0050 |
| H2b | 30 / 25 / 20 | .126 .148 .315 | .128 .360 .010 | .129 .172 .246 | .127 .171 .244 | .0049 .0059 .0044 |
| **H5 vs H2b** | 30 / 25 / 20 | .0225 .0186 **.275** | **.0185** .0094 .0006 | .027 .029 .034 | .022 .019 .019 | .0006 .0008 .0014 |

* B1 FAILS: <g'>/|g_f| at a_start is 1.85e-2 (H5) and 1.75e-2 (H2b) (<p'>/|p_f| 4e-7); the force balance of the R_N = 190 table (|g_f| = 7.4e-4) is 4-5x worse than the R_N = 120.7 table (3-5e-3). Not diagnosed. It plausibly causes the common-mode shift of both sets against the parent (C4/C5 0.13-0.26 cell, C2 up to 0.35 at z = 25: the halo forms early), so B2 (H5 vs the parent) FAILS and says nothing about the tiers.
* **B3, the consistency test: partly met.** H5 vs H2b (same ICs, same code): positions agree to C4 <= 0.034 cell, C5 <= 0.022, C6 <= 0.0014 at all z (limits .1/.1/.02), the FoF mass to 0.6-1.9 %, but C1 at z = 20 is 0.275 (limit 0.25; the shrinking-sphere centre jump again) and C2 at z = 30 is 0.0185 (limit 0.01); the relative rule "H5 <= max(1.5 H2b, 0.25 thr)" FAILS on C1 at z = 20 (0.58 vs 0.31). The merged tiers of 5 levels (mass ratio 4096) therefore reproduce the 2-tier set to a few hundredths of a cell and 1-2 % in FoF mass, with the exceptions named.
* B4: at a_start 0 %, 0 %, 0.2 % of the three refinement tiers (trim + rule), at z = 20 17.5 % and 5.5 % (infall). B5: no coarse particle within 37 cells of the centre (R_200 = 5.3 cells), no divergence.

## 4. Problems and open items
1. Parent-parity at depth is not reached in any BlockAMR configuration with AMR; only AMR-off + fd4 on a parent-cell topgrid (rung i) matches (12 of 15 cells). The AMR residual (fd4amr: halo 5-7 % ahead, C6 0.005) is not isolated.
2. The R_N = 190 table's force balance (<g'>/|g_f| = 1.8e-2) is unexplained; before more microhalo-style layouts with R_T >> r_tau, run the P6c identity decomposition (self/shell/hole/ext/frame) on it.
3. Deep tiers on a coarse topgrid need B <= 8 and h_top <= 4 cells here (Phi_ext rule); the refined-union radius grows with B h_top (B = 8, h_top = 16: 0.162 vs 0.1365 allowed). A layout rule that bounds B h_top (the level-0 tile) against R_S would be the next hard check.
4. The microhalo Part B needs ~9 tiers to reach 1e3 R_L (or a lower R_L / earlier z_end); the 5-tier microhalo cannot be validated physically (see 3).
5. GPU time P10c: unit tests + 7 BlockAMR runs (~1.5 min each) + 2 tables (6 min) = ~0.35 GPU-h; P10 total ~1.7 GPU-h.

# P10d: the <g'>/|g_f| = 1.8e-2 identity residual at large R_T (diagnosis), coarsest-tile rule

Scripts: `p10/run_bamr10.jl` with `P10_DECOMP=1 P10_DECOMP_ONLY=1 P10_LSTAT=0` (P6c decomposition at a_start, topgrid only), `p10/shell_exact.jl` (direct sum of the table's zone-S elements at the frame centre), `p10/far_exact.jl`, `p10/images_NS.jl`, `tables10.jl` env `P10_IMESH/P10_MESH/P10_ROUT/P10_TOUT/P10_ORDER/P10_RT_CELLS`, `ics_stream.jl` env `P10_ZSTART/P10_ICSUB`.

## Decomposition at a_start (V-weighted mean acceleration on all particles, units of |g_f|; target T005, z_start = 200, topgrid h_top = 4 cells, AMR off)
| R_T (cells) | R_S/L | \|g_f\| | self | shell (mesh) | hole | ext (table l>=1) | TOTAL = <g'>/\|g_f\| (absolute) |
|---|---|---|---|---|---|---|---|
| 100.0 (H3) | 0.160 | 1.09e-3 | 8e-4 | - | - | - | **2.1e-3** (2.3e-6) |
| 120.7 (H3) | 0.193 | 1.02e-3 | 8.5e-4 | 0.216 | 2e-4 | 0.792 | **4.2e-3** (4.3e-6) |
| 150.0 (H3) | 0.240 | 8.9e-4 | - | 0.247 | - | 0.784 | **8.8e-3** (7.9e-6) |
| 190.0 (H5) | 0.304 | 7.4e-4 | 8.5e-4 | 0.270 | 2.4e-4 | 0.839 | **1.85e-2** (1.36e-5) |
The self-force (a pure CIC/mesh mean-force error) and the lattice hole are < 1e-3 at every R_T; the residual is the small difference of two large terms, ext + shell vs the frame force.

## What is excluded
* **Self term, lattice hole**: <= 8.5e-4 |g_f|, independent of R_T.
* **Shell CIC smearing on the coarse topgrid**: the mesh shell net force equals the direct sum over the table's 108 M shell elements to 3e-6 (R_T = 190: mesh (1.770, -0.816, 0.386)e-4 vs exact (1.799, -0.813, 0.398)e-4; R_T = 120.7: 2e-6). h_top = 4 -> 2 cells at R_T = 150 changes <g'> 8.8e-3 -> 7.6e-3 only (the shell part improves by 1 %); the rest is not mesh error.
* **Table far-field numerics**: the table's l = 1 coefficients are identical to 4 digits when the remainder mesh goes M = 270 -> 420, the image mesh 48 -> 96, or R_out/t_out 0.40/0.05 -> 0.44/0.04 L (the l = 1 of the far field is carried by the direct inner sum). The mesh ext mean reproduces the table l = 1 to 1.3e-6.
* **LPT-closure (nonlinear) error**: the identity residual is **linear in D**: the same R_T = 190 hybrid started at z = 800 (D four times smaller; rms s 0.48 cells) has |g_f| = 1.84e-4 and <g'>/|g_f| = 1.86e-2, unchanged. It is therefore not a D^2 term (3LPT/2LPT truncation), nor related to the 2LPT dealiasing of the ICs.
* **Tier layout**: H5, H2b, H3 give the same value (1.85e-2, 1.75e-2) at a given R_T.
* **Nearest periodic images of N+S** (perturbed minus lattice, 26 images): 3e-7 (R_T = 120.7) and 3.3e-6 (R_T = 190), i.e. 7 % and 24 % of the residual, with the wrong direction pattern: not the explanation (the sum is conditionally convergent; no full Ewald was done).
* A minimum-image cube sum over the F zone is useless as an independent check (conditionally convergent: it differs from the table by 40 %); a proper Ewald evaluation of the F-zone l = 1 is still needed to say whether the table or the frame carries the error.
The consistent facts: the table's l = 1 and the frame force agree to 2e-6 at R_T = 120.7 (R_S/L = 0.19) and disagree by 1.0e-5 (1.4 % of |g_f|) at R_T = 190 (R_S/L = 0.30); the discrepancy scales as ~(R_S/L)^3 (<g'> absolute 2.3, 4.3, 7.9, 13.6 e-6 for R_S/L = 0.160, 0.193, 0.240, 0.304), i.e. as the volume (mass) of the excluded region.

## Consequence for microhalos
Because the residual scales with the volume fraction (R_S/L)^3 of the isolated region in its periodic universe, it is a property of the 0.5 h^-1 Mpc validation box (R_S = 0.3 L), not of the method for R_T ~ 1e4 R_L: a microhalo hybrid has R_S/L ~ 1e-8 in a 1 Gpc/h universe, where the same law gives < 1e-20. The identity is satisfied to 2e-3 - 4e-3 for R_S/L <= 0.2 (below the 4e-3 gate). **No fix was made**; the cause of the (R_S/L)^3 term is not isolated (candidates: the table's cube-vs-sphere remainder geometry near the box faces for R_out = 0.4 L; the frame definition by the zone-N mean of the filtered psi; the missing Ewald images of the excluded ball), and the B' common-mode shifts vs the parent (R_T = 190: C4/C5 0.13-0.26 cell) are not re-measured. A frame-consistency projection (removing the a_start residual from the table l = 1) would hide, not explain, it; it was not applied.

## Coarsest-tile rule (hard error)
`ZoomLPT.coarse_tile_check(; R_f, h_top, B, R_S, t, nbuf = 1)` (called by `many_level_layout`, keyword `check_union`): R_union = R_f + (1 + nbuf) B h_top must stay below R_S - t/2 - margin h_top. Predicted 337 vs measured 332 cells for (B = 8, h_top = 16, R_f = 81), which BlockAMR refused (0.162 > 0.1365), and the refusal for B = 6 (predicted 273 / measured 339 cells... both over the limit); passes for B = 8, h_top = 4 (145 cells) and for the 5-tier microhalo layout. Tests: `test_deepzoom.jl` "P10d" (121 assertions in the file pass).

## Not done
Item 3 (the fd4amr AMR-vs-no-AMR residual, level-coupling Dirichlet ring order) was not attempted for budget. GPU time P10d ~0.7 GPU-h (7 tables of 3-4.5 min, 14 decomposition runs, 1 IC); P10 total ~2.4 GPU-h.

# P10d': the tin-foil dipole hypothesis (coordinator) - confirmed, opt-in term added

Test (`p10/dipole_test.jl`, CPU): p = sum over the shell of w (D psi1 + D^2 psi2 - (x_c - q_c)) (the zone-N part vanishes by the definition of x_c); prediction p/(3 L^3) vs the measured a_start residual TOTAL:

| R_T (cells) | predicted p/(3L^3) (x,y,z) | measured TOTAL (x,y,z) |
|---|---|---|
| 100 | (-5.4, 12.2, -8.8)e-7 | (-4.3, 19.4, -11.8)e-7 |
| 120.7 | (-1.69, 1.98, -1.91)e-6 | (-2.07, 2.54, -2.83)e-6 |
| 150 | (-4.71, 2.87, -2.87)e-6 | (-5.69, 2.86, -4.80)e-6 |
| 190 | (-10.3, 4.63, -2.18)e-6 | (-11.8, 3.25, -5.87)e-6 |
Same sign pattern, same ~R^3 growth, magnitudes within 20-40 % per component (the rest is the ~3e-6 mesh error of the shell and the neglected zone-N part): the missing term is the tin-foil uniform field of the isolated region's own dipole in its periodic universe, which BlockAMR's isolated solve does not have.

`BlockAMR.set_periodic_dipole!(hz; L_box, shell, coef = -1/3)` (opt-in, off by default; `run_bamr10.jl` `P10_PERDIP=1`): adds the uniform acceleration coef * p(D) / L_box^3 each force evaluation, p(D) = sum_n D^n (sum_s w psi_n) - (x_c - q_c) sum_s w from the table shell (zone-N dipole neglected). The sign was fixed by the data (the magnitude 1/3 was not tuned).
Identity <g'>/|g_f| at a_start, off -> on: R_T = 100: 2.1e-3 -> 7.3e-4; 150: 8.8e-3 -> 2.3e-3; 190: 1.85e-2 -> **5.6e-3** (residual 3.3x smaller; still above 4e-3 at R_T = 190; the rest is the shell mesh error, ~3e-6 absolute, and the zone-N dipole).

B' H5 / H2b vs the parent with the term on (same configuration as P10c B'), z = 30 / 25 / 20:
* H5: C1 .052 .048 .427 (before .137 .160 .584), C4 .057 .076 .119 (before .141 .187 .262), C5 .042 .057 .083 (before .137 .180 .252), C6 .0053 .0062 .0049; C2 .110 .348 .010 unchanged (the halo still forms early at R_N = 190: FoF 1323/15369/125393 vs 1487/11402/124136).
* H2b: C1 .061 .057 .437, C4 .062 .081 .124, C5 .046 .060 .090.
* **H5 vs H2b**: C1 .0235 .0190 .0221 (z = 20 was .275), C4 .027 .029 .034, C5 .022 .019 .019, C6 <= .001, C2 .0216 .0052 .0011 (only C2 at z = 30 above its .01 limit). B3 relative rule: PASS except nothing else; B2 vs the parent: the positional measures (C4, C5) now pass at all z, C1 at z = 20 (.43 vs .25) and C2 at z = 30, 25 (halo early) still fail.
So the common-mode shift of P10c B' was mostly this term; the early halo formation (C2) is a separate, unexplained AMR/gather effect (cf. P10c section 1). GPU time for this step ~0.1 h (3 identity runs, 2 B' runs); P10 total ~2.5 GPU-h.
