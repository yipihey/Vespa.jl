# P9: the many-nested-level hybrid (layout, tiers, validation against a periodic parent, microhalo plan)

Branch `zoom-lpt-outside`. Scripts: `lib/ZoomLPT/scripts/p9/`. Data and logs: `/zpool/nvme/data/tabel_scratch/deepzoom/p9/` (`ics/`, `runs/`, `analysis/`, `logs/`, `CRITERIA_FROZEN.md`).
Code: `lib/ZoomLPT/src/deepzoom.jl` (layout, tiling), `lincosmo.jl` (law selection), `lib/BlockAMR/src/zoom_tiers.jl` (tiers in the hybrid driver).
All runs were done from a frozen snapshot of `lib/ZoomLPT` at HEAD plus these changes (`p9/snap`), because `deepdisp.jl`/`StreamFFT` were being edited in the working tree by the GPU agent.

## 1. Layout API (`ZoomLPT.many_level_layout`, `tier_radii`, `merged_lattice_tiling`, `tier_softening`)

`many_level_layout(; R_f, R_T, dx_f, L, n_tiers, growth=2, mode=:geometric|:equal_count, N_tier, levelmin=7, deep_pad=16, used_frac=0.7)` returns the tiers
j = 0..J-1 (tier 0 = fine): spacing d_j = 2^j dx_f (mass 8^j), MUSIC level l_j = lmax - j, shell [r_in, r_out), continuum particle count, softening, and MUSIC cells; plus the MUSIC `padding`,
fine-patch half-extent E_f and `ref_extent`. Radii: `:geometric` (r_j = R_f g^j, g <= `growth` re-solved so that the last radius is exactly R_T) or `:equal_count` (each shell holds `N_tier`
particles, default the fine count). dx_f is snapped down to L/2^lmax. `padding` is the smallest integer >= 16 for which every tier's r_out is <= 0.7 of the guaranteed half-extent of its own
MUSIC level (P1d rules, `music_patch_extents`), and the call fails with the numbers if the level-(levelmin+1) patch would exceed half the box.

Tier = one MUSIC level's own cells inside its sphere; tier boundaries are spherical in Lagrangian space.
`merged_lattice_tiling(N, h, sfun, cfun, sizes, r_in, R_f, R_T)` is the exact tiler used for the periodic-parent validation (merges 2^3, 4^3, 8^3 ...). A block of side b is ONE particle iff all
its points have R_f <= s < R_T and its centre has s >= the inner radius of its tier; otherwise it is split into the next smaller size (down to single points, accepted iff s < R_T). A cell
straddling a boundary therefore goes to the finer tier, the set tiles {s < R_T} exactly (asserted against the T4 table's excluded set), and the skin is hierarchical. Mass, momentum and
displacement-moment conservation: <= 1.5e-14 for every set.

Softening rule (`tier_softening`): a tier-j particle stands for a cube of side d_j, so eps_j = d_j / 2.38 (Plummer-equivalent of a uniform cube), the same eps/d on every tier, eps_j = 2^j eps_0, floored by the
finest AMR cell for tier 0. On the grid this is implemented in BlockAMR (below) as the cube-averaged force.

## 2. Physics choices per tier (BlockAMR, `zoom_tiers.jl`, opt-in)

* `set_tiers!(hz, tier; block, drive, soften)`: registers tiers; `hz.fine_idx` := the driving tier-0 particles, so refinement sees the fine tier only.
* Softening: a particle whose block is >= 1.5 h_top (h_top = L/N the topgrid cell) is deposited on, and gathered from, ns^3 sub-points filling its block, ns = clamp(round(d/h_top), 2, 4) (same sub-points for deposit and gather: the adjoint pair, so CIC momentum conservation is kept). ns = 1 (block < 1.5 h_top) costs nothing. Unit test (CPU): mass conserved to 1e-5, cube peak density < 0.7 of the point CIC peak, a linear force field is reproduced exactly.
* Diagnostics: `tier_contamination(hz, radii)` (coarse count, V-weighted coarse mass fraction, nearest coarse distance within given radii: use R_200, 2 R_200, R_f) and `tier_refined_overlap(hz)` (tier-0 and coarse particles inside refined tiles per level, `by_tier` matrix).
* Time stepping: a GLOBAL adaptive KDK (the existing one) is enough; tier-wise individual steps are NOT implemented. Reason: the per-step cost is dominated by the topgrid/AMR solves, which are global; a particle-only individual step would save at most the particle part, measured at 1.06 M particles (P8 `shallow_ode`, topgrid 32^3 + 1 AMR level, shared GPU) at 20 ms/step total, i.e. ~19 ns per particle-step. The fine tier needs more steps than the coarse tiers only after collapse of the halo core, and the run stops ~1 dynamical time after z_c.
* **Design consequence found while doing this (not a code defect).** With a single isolated topgrid of cell h_top, a 12-level hierarchy cannot have h_top <= d_j for all tiers (the box would need 1e4 R_L / h_top cells). Tier j with d_j < h_top is OVER-softened by the grid (eps = h_top), and the P6a rule "no coarse particle in a refined block" cannot also hold for the intermediate tiers. The microhalo run therefore needs TIER-FOLLOWING refinement: tier j's sphere refined to the level with cell ~ d_j/ (1-2), each tier's particles only in its own level (the generalisation of C8, now checkable with `tier_refined_overlap(...).by_tier`). Cells per tier are constant (~60^3), so the AMR cost per tier is constant. This is not implemented (policy API is not in my files); it is the first item for the next stage. On the P8 `shallow_ode` case the layout was built for topgrid-only runs: all 1.06 M particles are inside the refined tiles (as expected for tile1 = 6.3 > R_T = 3.9) and the check correctly reports `ok = false`.

## 3. Laws: inside per tier, outside table

* `lincosmo.jl`: `tier_dominant_k(d) = 0.5 pi/d`, `tier_law_kind(d; k_ode=1e4)` (:ode for k_dom >= 1e4, else :class), `law_for_band(lt, kband, arange)` (ODE law for bands above k_ode, else the lowest-rank CLASS SVD law meeting tol). For the P8 tiers (d_0 = 5.96e-8 h^-1Mpc, d_j = 2^j d_0): tiers 0..11 are :ode (k_dom = 5e7 ... 1.3e4), tier 12 (k_dom 6.4e3) and the outside table are :class. generator.jl was NOT changed: the table already accepts a per-call law (`nested_sources_law`), and one law per table is what the stored `/growth` schema holds; per-band tables would need a schema change.
* Residual inconsistency: the inside N-body has one Poisson source (Omega_c, smooth baryons). Against CLASS the ODE growth law is 5.6e-4 for k >= 1e4, 4 % (1e3-1e4), 12 % (10-1e3), 14 % (0.1-10), 47 % (1e-3-0.1). Mixed laws affect the frame identity <g'> = g_f only through the V-weighted MEAN displacement of the set (the frame is x_c = q + sum W_o m_o): if m_o is evaluated with the table's CLASS law (as it is), the identity is unchanged by the tier laws, which then only change the zero-mean (differential) displacements; the bound on the effect is err(band) x (that tier's share of m_o): 5.6e-4 for tiers with k_dom >= 1e4. What is NOT consistent: dynamics at k < 1e4 (outermost tiers, and the table's long modes seen as Phi_ext) use Omega_c while CLASS has partial baryon clustering; a mass boost (Omega_m/Omega_c) f_b(k_tier) for the outermost tiers is the candidate fix, not implemented. Not measured end to end (needs the P8 microhalo ICs).

## 4. The <g'> floor (P8: ~7e-4 absolute): cause found

Probe `p9/floor_probe.jl` on the P8 `shallow_ode` case (1.06 M particles, NB 32, |g_f(a_start)| = 1.385e-2, <g'>/|g_f| = 5.65e-2 = 7.83e-4):

* Decomposition of the mean force: self 3.9e-8 (zero), shell 3.35e-3, hole (3.74e-4, 3.74e-4, 3.74e-4), ext 1.12e-2.
* The suspicious hole term is exactly <q_rel>/3 with <q_rel> = V-weighted centroid of the particle set about the table centre = 1.123e-3 (1,1,1) (3.743e-4 x 3). Cause of the centroid: the coarse MUSIC levels' lattices are offset by half a finer cell from q_ref, so the sphere selection |q|<R_T is not symmetric on levels 9 and 10 (per-level centroids 0.154 and -0.0447 along (1,1,1); level 11 is symmetric to 1e-15). The analytic hole is a sphere about q_ref, so it pulls the set with force (r - cb)/3.
* NULL TEST of the geometry (uniform universe: psi = 0 for particles and shell, no ext, frame = 0, D -> 0): <g'> = 7.0e-4 (components -2.0, -4.75, -4.75 e-4). This reproduces the floor (7.8e-4 at a_start) without any perturbation, so it is D-independent by construction and it is pure geometry. Shifting the set to put its centroid on the hole centre removes the hole term (4e-7) but makes the shell part 1.22e-3 (the net is 1.2e-3, worse): the hole centroid effect is partly cancelled by the shell and is not the cause of the floor.
* Cause: the deposited mass distribution (particles + shell elements, both ragged unions of cells of several levels) is not cancelled by the analytic spherical hole (the -1 background): at D -> 0 the sum is not uniform, and its dipole and ragged outer boundary exert a net force on the set. The three pieces have separately 6.5e-4 (hole), 1.3e-3 (shell) and 7e-4 net.
* Effect: it is an (almost) uniform acceleration of the whole set, i.e. a bulk shift: it does not distort the internal structure. It is the C5 of the P6c/P8 runs (0.002 R_N). In relative terms it falls as g_f grows: 5.4 % at a_start, 1.2 % at z = 24 (P8 GSERIES), and a further 33x growth of g_f from z=1000 to 30.
* Proposed fix (not implemented, in BlockAMR zoom_hybrid, not my table code): replace the analytic hole by a LATTICE hole: deposit, for every particle and shell element, the compensating -V (weights as the shell) at its Lagrangian position q, so that at D = 0 the source is identically zero; the analytic taper is then only needed beyond the shell. The null test above is the acceptance test (<g'> -> 0).

## 5. Validation against the periodic parent (ADR-0007 T4, target B1)

Criteria frozen before any many-level run: `/zpool/nvme/data/tabel_scratch/deepzoom/p9/CRITERIA_FROZEN.md` (copied below).
Setup: WL parent (1 h^-1 Mpc, 512^3, z 200 -> 20, outputs 30/25/20), B1, R_T = r_tau(tau=0.4, z=20) = 0.05743 h^-1Mpc = 29.4 cells = 4.3 R_L (R_L = 6.8 cells). The table is the existing T4 `B1_tau0.4` table (R_N = R_T), so the many-level sets tile exactly its excluded set. GPU Float32, `ZoomRun :lpt`, matched kernel M = 4N, parent-coordinate mode, ns_images, 200 steps. Fine tier R_f = 10 cells (1.47 R_L; 100 % of the 1317 target members, max s = 8.55 cells).
Variants (all exact tilings, conservation <= 1.5e-14): H2 = {1, 4^3}; H3 = {1, 2^3, 4^3}; H4 = {1, 2^3, 4^3, 8^3} (geometric radii R_f -> R_T); ALL = the T4 all-fine zoom (106 503 particles).
**Depth limit:** R_T/R_f = 2.9 here, so at most 4 tiers fit (8^3 blocks need centres within 22.5 cells and radii > 20; 16^3 does not fit R_T = 29.4 cells at all). The requested 4-6 tiers are not reachable in this parent with the requested R_T; 4 was the maximum. It tests the machinery at depth 4, not 9.
Measures: ADR-0007 C1, C2, C4, C5 on the fine-tier particles ID by ID, C6 zone-N variant (fine-tier density of run and parent in the Eulerian sphere R_f/2), C3 not evaluable (R_200 = 1.16 cells). Thresholds (z=30/25/20): C1 0.1/0.1/0.25 h, C2 0.01/0.01/0.03 (n/e if the parent group has < 10 particles: z=30), C4 0.1/0.1/0.5 h, C5 0.1 h, C6 0.02.
Pass: P1 absolute; P2 many-level <= max(1.5 x H2, 0.25 x thr) in every cell; P3 construction; P4 no coarse mass within R_200 and 2 R_200.

### Frozen result (R_f = 10 cells): FAIL
| variant | particles | z=20: C1 / C2 / C4 / C5 / C6N [h, -, h, h, -] | P1 | note |
|---|---|---|---|---|
| ALL | 106 503 | 0.0015 / 0 / 0.0015 / 0.0015 / 0.0038 | pass | |
| H2 | 31 344 | 0.0323 / 0.0106 / 0.0224 / 0.0258 / **0.0227** | FAIL | C6 > 0.02 at z=20 only |
| H3 | 17 953 | 0.0340 / **0.0942** / 0.0169 / 0.0155 / **0.0511** | FAIL | C6 at 30, 25, 20; C2 at 20 |
| H4 | 16 721 | 0.0282 / **0.0714** / 0.0289 / 0.0265 / **0.0511** | FAIL | C6 at 25, 20; C2 at 25 (0.0114) and 20 |

* P2 FAILS for H3 and H4 (C6N is 1.7-2.3x H2's at every z; C2 at z=20). P3 holds, P4 holds (zero coarse particles within R_200 and 2 R_200 in every run), but coarse mass is 59-61 % of the fine sphere (R_f = 10 cells) at z=20 for H3/H4 (H2: 47 %) and the nearest coarse particle is 3.7 cells from the centre (H2: 6.1) = 3.2 R_200.
* Reading: at R_f = 1.47 R_L the fine region is too small for ANY merged tier, not only for the many-level ones: H2 itself fails C6 by 14 %. The displacement measures (C1, C4, C5) are all <= 0.037 h, i.e. 3-20x inside the thresholds; the failures are C6 (a KS statistic on a 5-cell sphere) and C2 (1317 vs 1411-1441 members). H3/H4 are closer to the halo than H2 because H2's 4^3 blocks cannot touch the sphere (straddling blocks become singles, which makes H2's effective fine region larger, see the particle counts: H2 has 26 k singles beyond R_f, H3/H4 9 k).

### Labelled post hoc scan of the fine radius (not frozen; same code, 5 s of GPU per run)
| R_f | variant | particles | P1 (z = 30, 25, 20) | P2 vs H2 | z=20 C4 / C5 / C6N | coarse mass in R_f sphere (z=20) |
|---|---|---|---|---|---|---|
| 14 cells (2.1 R_L) | H2 | 41 613 | FAIL (C2 z=25: 3 of 263 members, 0.0114 > 0.01) | - | 0.0137 / 0.0120 / 0.0090 | 0.37 |
| | H3 | 26 640 | PASS | FAIL (C6N z=20 0.0187 vs 0.0090) | 0.0108 / 0.0105 / 0.0187 | 0.50 |
| | H4 | 25 408 | FAIL (C2 z=25 as H2) | FAIL (C6N z=20 0.0180) | 0.0186 / 0.0180 / 0.0180 | 0.49 |
| 18 cells (2.6 R_L) | H2 | 57 741 | PASS | - | 0.0100 / 0.0084 / 0.0049 | 0.31 |
| | H3 | 40 892 | PASS | PASS | 0.0068 / 0.0057 / 0.0043 | 0.42 |
| | H4 | 39 681 | PASS | PASS | 0.0084 / 0.0074 / 0.0043 | 0.42 |

* At R_f >= 2.6 R_L all variants pass and the many-level sets are at least as accurate as the 2-tier set (every measure within a factor 1.3 of H2, mostly lower). The fine region must be >~ 2.6 R_L ("a few R_L" is the right number).
* **Particle-count savings are modest in this test** (H4: 2.7x at R_f = 18, 6.4x at R_f = 10) and are dominated by an artefact of the test: the exact tiling of the T4 table's excluded set (a lattice sphere) forces a skin of fine singles at R_T (8.9-11 k particles, more than all coarse tiers together: the 8^3 tier holds 0-40 particles). With MUSIC-style own-cell partitioning (the production path, `hybrid_particles`: each cell belongs to its own level by the centre rule) there is no skin. H3 and H4 differ by < 2 k particles because the 8^3 tier barely exists at 29 cells.
* Cost: 19-27 ms/step (140^3 mesh, 424 k zone-S elements) against 33 ms/step for ALL; dominated by the table shell and the isolated solve, not by the particle count.
* Contamination (R_f = 18): no coarse particle within R_200 or 2 R_200 at any output; nearest coarse particle 10.4-11.6 cells (z = 20).

### Verdict
The many-level MACHINERY (layout, exact tiling and conservation, table hand-off, 4 tiers) works and, for a fine region >= 2.6 R_L, reproduces the parent as well as the 2-tier hybrid (P1, P2, P3, P4 pass; C1, C4, C5 <= 0.033 h, C6 <= 0.0046). The criteria as FROZEN (R_f = 10 cells = 1.47 R_L) are NOT met, by H2 as well, because that fine region is too small; the failure is a property of R_f, not of the number of tiers. This parent cannot test depth > 4 (R_T = 4.3 R_L).

## 6. Microhalo plan (P8 target, not run)

Target: 3.25 sigma, z_c ~ 34, z_end = 30, R_L = 1.2e-6 h^-1Mpc, universe `[Panph1,L2,(1,2,1),S1,CH-999,VESPA_MICROHALO_1]` (L = 1024), fine level 34 (20.1 cells per R_L), R_T = r_tau(30) = 1.0e4 R_L = 1.2e-2 h^-1Mpc. R_f = 3 R_L (the scan above says >= 2.6 R_L). `p9/microhalo_layout.jl`, output `analysis/microhalo_layout.txt`:

| tier | MUSIC level | d [R_L] | mass x fine | r_out [R_L] | particles |
|---|---|---|---|---|---|
| 0 | 34 | 0.050 | 1 | 3.0 | 9.2e5 |
| 1 | 33 | 0.099 | 8 | 5.9 | 7.6e5 |
| 2 | 32 | 0.199 | 64 | 11.6 | 7.2e5 |
| 3 | 31 | 0.40 | 512 | 22.8 | 6.9e5 |
| 4 | 30 | 0.79 | 4.1e3 | 44.8 | 6.5e5 |
| 5 | 29 | 1.59 | 3.3e4 | 88 | 6.2e5 |
| 6 | 28 | 3.2 | 2.6e5 | 173 | 5.9e5 |
| 7 | 27 | 6.4 | 2.1e6 | 341 | 5.6e5 |
| 8 | 26 | 12.7 | 1.7e7 | 669 | 5.3e5 |
| 9 | 25 | 25.4 | 1.3e8 | 1316 | 5.0e5 |
| 10 | 24 | 50.9 | 1.1e9 | 2587 | 4.8e5 |
| 11 | 23 | 101.7 | 8.6e9 | 5087 | 4.5e5 |
| 12 | 22 | 203.5 | 6.9e10 | 10000 | 4.3e5 |

13 tiers, total 7.9e6 particles (the constant-per-level equal-count variant: 11.4e6). Softening eps_j = d_j/2.38 (0.021 R_L ... 85 R_L). MUSIC: padding 42 (not 16: the tiers need 60 cells of own level inside 0.7 of the patch), fine patch half-extent 4.34 R_L, 6.2e7 MUSIC cells over the 13 levels. **levelmin must be 8** (a 256^3 root): with levelmin 7 the pad 32 already breaks MUSIC's half-box rule at level 8 (the layout call fails with that message); R_f = 5 R_L needs pad > 64 and fails even at levelmin 8 (use fewer cells per R_L or a smaller box). Other z_end: 45 -> 4.8e6 particles, 60 -> 6.7e6 (11 tiers).

Cost (estimate, from the 1.06 M-particle timing run and the P8/P6 logs): 7.9e6 particles x 19 ns = 0.15 s/step for particles; isolated topgrid (NB ~ 192) ~0.1 s; 13 tier-following AMR levels ~ 0.3 s; so ~0.5-1 s/step x 300-600 steps = 3-10 GPU-minutes (< 0.2 GPU-hour), memory < 5 GiB. The run stage is cheap; the prep dominates: DeepDisp on the GPU (CPU: 75 min for 28-33 levels; port estimate 20-50x) x ~4 provider calls (law components + 2LPT) = 6-16 min GPU, table ~1-2 min, MUSIC2-deep 13 levels (CPU, one at a time). Total GPU < 0.5 GPU-hour. Blocking items: (1) tier-following refinement (section 2), (2) the lattice-hole fix for the <g'> floor (section 4), (3) levelmin = 8 MUSIC-deep run on the P8 descriptor, (4) a table at R_T = r_tau(30) with CLASS per-band law.

## 7. Tests
See the commit message / final summary for the suites run (ZoomLPT CPU suite incl. new `deepzoom P9` and `lincosmo P9` testsets; BlockAMR suite incl. new `test_tiers.jl`).

## 8. Problems / not done
* Depth of the periodic test: 4 tiers, R_T/R_f = 2.9 (see section 5); the skin of fine singles at R_T dominates the particle counts; frozen criteria fail at R_f = 1.47 R_L; the passing fine radii were found post hoc.
* Softening is implemented and unit-tested, and runs in the driver on the real P8 IC (1.06 M particles), but in that IC every block is smaller than the grid cell so no particle is actually softened; the cube-averaged force has not yet been exercised on a case where it acts (needs the microhalo or a dedicated test with h_top < d_j).
* Tier-following refinement, lattice hole, per-tier gravity source for the outer tiers: designed, not implemented.
* `generator.jl` unchanged; per-band laws in one table need a schema change.

---
# Addendum P9b (2026-11-12): lattice hole, tier-following refinement, validation attempt, measured cost

Criteria frozen BEFORE the runs: `P9b_criteria_frozen.md`. Code: `lib/BlockAMR/src/zoom_tiers.jl` (+ 4 lines in `zoom_hybrid.jl`), scripts `p9/{lattice_hole_probe,run_bamr,synthetic_tiers}.jl`. `deepdisp.jl`/`StreamFFT` untouched. The GPU DeepDisp had not landed (no commit in `git log`) when this was written.

## 1. Lattice hole (opt-in `set_lattice_hole!`, analytic hole kept as the default)
The source gets −V at the Lagrangian position q (+ c_b L) of every particle and −V·W of every shell element, deposited with the same kernels (and the same sub-points for softened tiers), also in the refined-level `rho_ext`. Probe on the P8 `shallow_ode` case (`lattice_hole_probe.jl`):

| | analytic hole | lattice hole |
|---|---|---|
| NULL test (psi = 0, no ext, frame = 0): ⟨g′⟩ | 7.0e-4 (5.1e-2 \|g_f\|) | **7.1e-9 (5.2e-7 \|g_f\|)** |
| NULL: max over particles \|g′\| | 1.8e-3 (0.13 \|g_f\|) | **9.6e-8 (7.0e-6 \|g_f\|)** |
| real, a_start: ⟨g′⟩/\|g_f\| | 5.65e-2 | **6.8e-3** |
| real, evolved to a = 0.041 (24 steps) | (P8: 1.2e-2) | 1.5e-2 – 1.7e-2; CoM − x_c ≤ 0.0028 R_N (analytic: 0.002) |

* Q1 verdict: the geometric floor is gone (8.3x lower at a_start; the null test is at Float32 level). Against the frozen numbers: the null MEAN passes (5e-7 < 1e-6), the null MAX misses my 1e-6 by 7x (7e-6, Float32 Hockney roundoff); the real ⟨g′⟩/\|g_f\| = 6.8e-3 **misses the 4e-3 target**, and later in the run it is 1.5e-2, i.e. not better than before. So what remains is a D-DEPENDENT inconsistency (grows with g_f), not geometry; its likely source is the discretisation of the shell/Φ_ext force on the 32^3 topgrid (h = 0.78 vs R_N = 2), unexamined. C5 did not improve (0.0028 R_N).

## 2. Tier-following refinement (opt-in `set_tier_refinement!`, `tier_regrid!`, `tier_refine_violations`)
Tier j is refined to l_j = ceil(log2(h_top/d_j)); level l+1 is flagged (static, frozen IC positions, via the existing `static_parts` function hook of `regrid!`, no change to the policy API) where particles of tiers with l_j >= l+1 are present. `set_tier_refinement!(...; r_out)` additionally trims the outer rim of the outermost driving tier by the footprint spill ((B/2 − 1 + nbuf) cells of the level), so the refined union stops at the tier boundary.
**Design rule found: h_top = the OUTERMOST tier's block.** The particle set's outer boundary must lie on level 0, because the zone-S shell enters refined levels only at topgrid resolution; with refined cells at the boundary the edge particles run away.
**Geometry constraint found:** a tier shell must be wider than the refinement tile (8 cells of the level, plus dilation). Microhalo-like geometry (60 fine cells in R_f, doubling radii, so every shell is 30 own-cells wide) satisfies it; the T4 B1 parent (R_f = 18, R_T = 29 cells, shells 5-12 cells wide) does not.

Synthetic microhalo-like test (`synthetic_tiers.jl`, nested lattice at psi = 0, 60 cells per R_f, doubling tiers):
| case | particles | static levels | live blocks / level | tier-j particles in tiles finer than l_j | per-step (global KDK) |
|---|---|---|---|---|---|
| 5 tiers, h_top = d_3 (tier 4 = 2 h_top, softened ns = 2: 791 856 particles) | 4.07 M | 3 | 5832, 184, 184, 184 | 0.55 % per tier (12 % without the rim trim) | 0.59 s |
| **13 tiers, h_top = d_12 (microhalo-like)** | **10.4 M** | **12** | 729, 184 x 12 | **0.55 % per tier** | **1.21 s** (116 ns/particle-step, 4.1 GiB) |
Q5 (<= 2 % per tier): PASS in this geometry. Softening acts for the first time (tier 4, ns = 2) and the run is stable. Tier 0 loses its outer rim to level 11 (717 760 of 904 960 particles reach l_0 = 12): the fine region is resolved to d_0 only inside R_f minus ~1 tile.

## 3. T4 B1 validation in BlockAMR (frozen file): NOT COMPLETED, Q1-Q4 void
Runner `run_bamr.jl` (T4 B1 table, R_f = 18 cells, H1 all singles / H2 / H3 / H4, lattice hole, tier-following refinement, h_top = outermost block) runs, but every refined configuration diverges (H1 and H4 at step ~88, a = 0.0135, z = 73): a few outer-edge particles accelerate away ("particles within 2 cells of the box edge"). Diagnosis (`P9_DEBUG`): with the tile-granularity constraint above the refined footprint covers the whole R_T = 29 cell region, so tier-3 particles (mass x512) sit in blocks of their own spacing/8; the median |p| grows 6x faster than Zel'dovich from the first steps. The topgrid-only runs (h_top = 8 cells) complete but are unresolved (C4 1-3 h) and say nothing. Controls H1 (no tiers) fails equally, so this is not tier-specific: it is BlockAMR with 3 static levels on a 3.7 h_top region. Q5 on this geometry: 94 %/194 %/265 % of tiers 1/2/3 in too-fine tiles at IC time. Verdict: the T4 parent is the wrong size for tier-following AMR; the machinery test is the synthetic one above (no dynamics) and the ZoomRun validation of P9 (tiers on a uniform mesh). The BlockAMR path with real dynamics at depth is still unvalidated against a parent; the next test needs a parent with >= 60 cells per R_f (e.g. 1024^3 in 1 h^-1 Mpc, 8 GB of ICs) or the microhalo itself against a P8-style forced-fine reference.

## 4. Microhalo cost (measured at scale, ψ = 0 synthetic, 12 static levels)
13 tiers, 1.04e7 particles (doubling radii; the planned geometric g = 1.97 layout has 7.9e6): **1.21 s per global KDK step** (topgrid 144^3, 12 tier-following levels, no table physics). Scaled to 7.9e6 particles: ~0.9-1.0 s/step; 300-600 steps = 5-10 GPU-minutes (the earlier 3-10 min estimate stands). Table/Φ_ext/shell terms add a few % (T4: 20 ms/step). The DeepDisp prep estimate (6-16 min) remains unmeasured: update when the GPU port lands.

---
# Addendum P9c (2026-11-12): the refined-run divergence, the depth-validation feasibility, the residual ⟨g′⟩

Scripts: `p9/{floor_direct,deep_shallow}.jl` (+ debugging variants described below), code: `refined_union_radius`, `ext_footprint_check` (BlockAMR `zoom_tiers.jl`), guard in `zoom_hybrid.jl`.

## 1. The divergence of refined hybrid runs: cause found and guarded
**Cause: the refined level-1 union reaches beyond the validity sphere of Φ_ext.** Φ_ext is an interior multipole series, valid only inside the sphere free of explicit sources (≈ `hole.rl`, here 0.090 h⁻¹Mpc). T4 H4/H1 with h_top = 8 h and 3 static levels have 64 level-1 blocks (the footprint cascade fills the whole box, 0.5): the union reaches r = 0.433, 4.8× the validity radius. The divergent series is then written into the Dirichlet rings of the refined levels and corrupts every refined solve (the solve is global over the union).
Evidence (T4 H1 ICs at a_start, force differences refined − topgrid-only, physical force without the frame term):
* self-gravity only (ψ=0): the refined levels reproduce the uniform-ball field to 1e-3 (gradient −0.3333 per r at lstat 1, 2, 3): the level solves, MG and gather are correct. Lattice hole and shell+analytic hole at ψ=0: residual 1e-4 – 2e-4 for any lstat.
* real ψ with lattice hole and no shell, Φ_ext off: lstat 1, 2, 3 agree with the topgrid to 6e-4 (resolution). Φ_ext on: lstat 3 differs by 1.35e-2 (median; bulk shift (5e-3, −2e-4, 3e-3) = the size of g_f), lstat 1 by a 1e-3 bulk shift.
* the same test with h_top = 2 h (NB = 160, union well inside the sphere): Φ_ext on and off agree with the topgrid to 5e-5 at lstat 1 and 2. So the refinement machinery, the P6c ring fix, the taper hole on refined levels (shell + hole at lstat 3 vs 0: 5.7e-4, resolution level) and the per-level momentum kick are fine; (c) the timestep criterion plays no role (the forces are wrong at the first evaluation, before any step).
* the run-time symptom: median |p| grows ~6x faster than Zel'dovich from the first steps and a few outer particles run away at step ~88 (z = 73).
Fix: `hybrid_compute_accel!` now warns once when the union radius exceeds `hole.rl` ("refined-level forces are WRONG"; `ext_footprint_check(hz)` gives the numbers; unit test of `refined_union_radius`). The T4 B1 refined runs are therefore invalid by construction, not a hybrid bug. **Layout rule:** with B = 16 a level-1 block is 8 h_top wide and the cascade fills at least 2^3 of them, so Φ_ext validity needs R_valid ≳ 14 h_top (with the rims, more). With h_top = the outermost tier's block this means R_S = 1.64 R_T ≳ 14 d_outer: the outermost tier block must be ≲ R_T/9, i.e. the hierarchy needs R_T ≥ ~9 outer-tier blocks, with many levels cascade-spill larger. The microhalo layout (R_T = 60 d_12) satisfies it; the T4 B1 case (R_T = 3.7 d_outer) cannot. A policy `zoom_r` sphere is the tool to enforce it when the geometry allows.
`deep_shallow.jl` (P8 shallow_ode ICs, NB = 64, tier-following, lattice hole) confirms by failing the same way: union 16.2 vs R_valid 6.7 (ratio 2.4), ⟨g′⟩/|g_f| = 0.5, 4.3 s/step (17 k level-5 blocks). Those MUSIC-level ICs are not shell-like tiers (every level reaches R_T), so they are not a tier-following test geometry either.

## 2. Validation at depth against a fresh periodic parent: NOT DONE (infeasible as specified), no criteria file written
Requirements from the findings: fine region ≥ 60 cells, each coarse tier shell ≥ 16 own cells (tile 8 + trim), table feasibility R_S = 1.64 R_T ≤ 0.35 N (periodic images).
* 4 tiers {1, 2^3, 4^3, 8^3}: R_T ≥ 60 + 16·2 + 16·4 + 16·8 = 284 fine cells -> N ≥ 284·1.64/0.35 = 1330, i.e. a 2048^3 parent (ICs ~200 GB, particle state ~100 GB).
* 3 tiers {1, 2^3, 4^3}: R_T ≥ 156 cells -> N ≥ 731, i.e. 1024^3 (ICs 51 GB Float64, particle state 25 GB Float32 + a periodic mesh: above the 20 GiB limit).
* at the requested 512^3: R_T ≤ 109 cells; R_f = 60 leaves 49 cells for the coarse tiers: 2 tiers at most. A 0.25 h⁻¹Mpc box additionally puts R_L ≈ 23 cells at 4.5 % of the box.
So the stated target (≥ 4 tiers, shells ≥ 16 cells, 512^3, 20 GiB) cannot be met; it would take either a >2048^3 parent on more than one GPU, or a forced-fine reference run (the same microhalo ICs with all tiers set to the fine mass in a smaller test region). Proposal: validate depth with a forced-fine BlockAMR run of a smaller microhalo (R_T ≈ 200 R_L-scale, 5 tiers, 5e6 particles, 0.5 GPU-hour), compared with the H2-style 2-tier run of the same ICs.

## 3. The residual ⟨g′⟩ that grows with g_f: isolated (`floor_direct.jl`, shallow_ode, lattice hole, topgrid-only)
Mesh force vs a direct sum at the particle positions (20 000 random particles; shell elements as points, Φ_ext from the stored a_lm via `eval_accel`):
| | NB = 32 (h = 0.78) | NB = 64 (h = 0.39) |
|---|---|---|
| Φ_ext, mean diff mesh − direct, a_start / end | 5.2e-4 / 5.5e-4 \|g_f\| | 1.3e-4 / 1.4e-4 \|g_f\| |
| shell, mean diff, a_start / end | 3.4e-2 / 6.4e-3 \|g_f\| (4.7e-4 / 2.2e-3 abs) | 9.9e-3 / 1.8e-3 \|g_f\| (1.4e-4 / 6.2e-4 abs) |
| shell, rms per-particle diff, end | 0.127 \|g_f\| | 0.039 \|g_f\| |
| **⟨g′⟩/\|g_f\|, end of run** | **1.6e-2** | **2.7e-3** |
| ⟨g′⟩/\|g_f\|, a_start | 6.8e-3 | 1.6e-2 (abs 2.3e-4 vs 9.5e-5) |
* Both terms scale as h^1.8-2 (second order): the residual is MESH DISCRETISATION. The CDM mean acceleration through Φ_ext is right to 1e-4–5e-4 |g_f|; the zone-S shell is the dominant piece: the CIC-smeared shell mass next to the particle boundary (elements within ~h of the particles) and the second-order gradient give a per-particle error of 4–13 % and a mean error of 0.2–0.6 % of |g_f| at NB = 32 that follows g_f.
* With NB = 64 the ≤ 4e-3 target is met at the end (2.7e-3) without any code change. The a_start value (absolute ~2e-4, 1.6e-2 of a small g_f) is a different, small, non-g_f-scaling piece (a few hundred ppm of the force scale; not isolated).
* Unattributed: at NB = 32 the shell + ext mean differences (2.2e-3 + 1.9e-4) are ~40 % of the end residual 5.6e-3; the rest is probably the ragged particle set's self-force and gradient error at the same order. The remedy is resolution: choose h_top so that d_outer/h is large near the particle/shell interface, or evaluate the shell by direct sum within a few h of the interface.

## 4. Cost note
13-tier synthetic: 1.21 s/step at 1.04e7 particles (unchanged). The refined runs with an invalid footprint are not a timing basis.
