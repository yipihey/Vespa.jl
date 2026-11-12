# P3: BlockAMR coupled to the ZoomLPT outside table (hybrid zooms)

(report written in stages; the FROZEN CRITERIA below were committed before any parity or AMR result was looked at)

## FROZEN criteria (2026-11-11, before any parity run)

Unit tests (a): pass thresholds
- isolated topgrid: matches the Float64 ZoomLPT `IsolatedPoisson` (same matched kernel, same mesh source) to max|Δφ|/max|φ| < 2e-5; direct summation of 300 point masses: relative potential error < 2e-2 at nodes >= 3 cells from every particle; corner-node potential < 1e-2.
- Φ_ext on a refined level: rms |g_level − g_analytic| / rms |g| < 1e-2 and not worse than the topgrid (level 0) value.
- uniform ball + taper: max |g| with the analytic hole < 1e-2 of the max |g| of the same set without the hole.
- frame: world → box → world round trip < 1e-3 cells in position, < 1e-5 relative in momentum; d p_f/da = −1.5 Ωm g_frame/(a²E) to 1e-5.

Parity (b): halo01, R_T = 2 R_N (33 930 particles), BlockAMR with no refinement, topgrid spacing = the reference mesh spacing h = 500/256 = 1.953 h⁻¹Mpc (N = 144 cells, the reference has 138; an integer 3-cell shift of the window, same lattice), 200 KDK steps of the reference step list, outputs z = 1, 0.5, 0.
Reference: the ZoomLPT GPU hybrid run (T6 settings, parent-coordinate mode, CIC + FD4, matched kernel) RE-RUN WITHOUT the N∪S periodic-image term (the isolated BlockAMR domain has no parent box). The image term's own effect is measured separately (ref with − ref without images) and quoted.
Differences between the codes, in order of expected size:
1. gradient stencil: BlockAMR's native gather is a 2nd-order central difference of φ, trilinearly interpolated; the reference uses a 4th-order stencil. A mode (`gradient = :fd4`) uses the reference's operator on the BlockAMR topgrid, which removes this difference.
2. frame: `:frame` (box centred on x_c, fictitious force; the AMR-compatible mode requested) integrates the analytic x_c while the reference integrates in parent coordinates with whole-cell mesh jumps (`:cells` mode here reproduces that). The reference ADR-0007 found the frame-mode difference falls as steps⁻² (leapfrog error of x_c); it is mostly a rigid shift.
3. Φ_ext and the hole enter through node potentials (FD, trilinear/CIC) instead of the analytic gradient at the particle; Float32 atomics; kernel periodic size M = 576 versus 552.
Expected floors (frozen; positions in mesh cells, vector norm over all 33 930 particles, mass in collapsed objects makes the max chaotic at z = 0):
- cells + fd4 (operator-matched; tests the coupling): rms <= 0.02 cell at z = 1, 0.5 and <= 0.05 at z = 0; max <= 0.2 (z = 1, 0.5) and <= 1.0 (z = 0).
- cells + native (BlockAMR's own 2nd-order gather): rms <= 0.15 (z = 1), 0.3 (z = 0.5), 0.6 (z = 0); max <= 2, 4, 10 cells.
- frame + fd4: extra over cells + fd4 consists mostly of a rigid shift: |COM shift| <= 0.1 cell, rms after COM removal <= 0.05 cell.
Consistency verdict: (b) is consistent if cells+fd4 meets its floor (coupling correct), native meets its floor (own operator), and frame meets its floor.

AMR demonstration (c): not a gate; reported as measured.

---
# RESULTS (written after the runs; the criteria above are unchanged)

Data and logs: `/zpool/nvme/data/tabel_scratch/deepzoom/p3/` (`unit_tests.log`, `parity_*.txt/h5`, `ref_*.h5`, `amr_*.h5`, `profile_halo01*.txt`, `blockamr_tests.log`). Scripts: `lib/ZoomLPT/scripts/p3_blockamr/` (`p3_unit_tests.jl`, `run_ref_noimg.jl`, `run_parity.jl`, `run_amr.jl`, `analyze_profile.jl`, `hybrid_ics.jl`; project `Project.toml`). Code: `lib/BlockAMR/src/{isolated_topgrid,zoom_external,zoom_hybrid}.jl`, `lib/BlockAMR/ext/BlockAMRZoomLPTExt.jl`.

## Design

1. **Isolated topgrid** (`isolated_topgrid.jl`): zero-padded Hockney FFT (cuFFT, Np = good_size(2N+4)), kernel = `ZoomLPT.matched_green_octant` (M = good_size(4N)). BlockAMR's periodic topgrid operator (`PoissonKernels._greens_periodic`) is the continuous spectral −1/k²; the matched octant is the real-space form of exactly that function (background and Madelung constant removed), so BlockAMR's own operator IS the matched kernel and no new kernel is introduced. Refined levels keep their Dirichlet rings from the coarser φ (`phi_from_global!`, then `solve_gravity_level_mg!`).
2. **External potential** (`zoom_external.jl`): Φ_ext = Σ_{l≥1} a_lm R_lm(x − x_c) evaluated at every topgrid node inside the particle ball (+4 cells) by a KernelAbstractions kernel (per-thread three-term recurrence in l, coefficients pre-scaled by ρ0^l so Float32 is safe to l = 24) and ADDED to the topgrid φ only. Levels inherit it through the Dirichlet rings; verified below.
3. **Zone-S deposit and taper**: shell elements x = q + Σ Dⁿψₙ − x_c with weights V·W_S are CIC-deposited each force evaluation (analytic positions rebuilt on the device from Float32 offsets about x_c). The taper hole is applied analytically: potential Φ_hole(r) (cubic-Hermite table on the taper band, closed form inside/outside) added to the topgrid φ, and as a density −W(r) in the source `rho_ext` of the refined-level solves (so levels see the same hole). All in box-normalised code units (box = 1; φ_code = Φ̂/L², v_code = p/L).
4. **Frame**: `mode = :frame` — box centred on x_c(D), p′ = p − p_f, fictitious acceleration −[D x_c′ + a⁵E²D′²/(1.5Ωm) x_c″] from `ZoomLPT.frame_force` added to the particle acceleration (so the kick law of the reference, p += 1.5Ωm ∫da/(a²E) g, is unchanged); the box-corner trajectory W(a) is logged (`hz.Wlog`) and world = u·L + W. `mode = :cells` is the reference's parent-coordinate mode (no fictitious force, the box origin jumps by whole topgrid cells). The second mode exists because the frame discretisation could not otherwise be separated from the mesh phase (see parity).
5. **Hybrid ICs** (`hybrid_ics.jl`): `read_hybrid_ics` reads the T6 files; `build_t6_hybrid_ics` rebuilds them with T6's own `build_blocks`/`make_particles`; MUSIC2 nested reader is a stub.
6. **Gather**: native BlockAMR (finest covering level, 2nd-order central difference of φ, trilinear) or `gradient = :fd4` (FD4 + CIC on the topgrid = the reference PM's operator). The `:fd4` mode is an opt-in control; it exists so the coupling can be validated separately from the stencil.

## (a) Unit tests (all pass; `p3_unit_tests.jl`, GPU, 19/19)

| test | criterion | measured |
|---|---|---|
| isolated topgrid vs Float64 `IsolatedPoisson` (same kernel, same source) | < 2e-5 | 2.7e-7 |
| 300 particles, direct sum, nodes >= 3 cells from any particle (3642 nodes) | < 2e-2 | 9.8e-4 |
| corner-node potential | < 1e-2 | 1.0e-3 |
| Φ_ext on refined level 1 (random l = 1..4, 400 probes) rms \|Δg\|/rms\|g\| | < 1e-2, not worse than level 0 | level 1: 2.1e-3 (topgrid level 0: 1.0e-2), MG defect 8e-10 |
| uniform ball + taper (R = 18, t = 8), max \|g\| with hole / without | < 1e-2 | 4.5e-5 (max g 2.5e-4 vs self-gravity 5.4) |
| zone-S deposit: mass, centre of mass vs host Float64 (149 199 table elements) | 1e-5; 1e-4 cell | 6e-8; 1.3e-6 cell |
| frame round trip (both modes) | 1e-3 cell; 1e-5 | 1.9e-6 cell; 5.8e-8 |
| dp_f/da = −1.5Ωm g_frame/(a²E) (a = 0.05, 0.2, 0.7) | 1e-5 | 4e-10, 8e-10, 5e-9 |

Existing BlockAMR tests (topology, transfer, hydro, gravity, gravsolve, particles; CPU and CUDA): 194/194 green with the new files included (`blockamr_tests.log`).

## (b) Parity with the ZoomLPT reference PM (halo01, R_T = 2 R_N, 33 930 particles, 200 steps, mesh 144^3 vs the reference's 138^3, h = 1.953)

Reference = T6 GPU hybrid run re-run without the N∪S image term (identical otherwise). Differences in mesh cells (vector norm, all particles; `max / rms`):

| run | z = 1 | z = 0.5 | z = 0 | frozen floor | verdict |
|---|---|---|---|---|---|
| cells + fd4 (operator-matched) | 3.3e-3 / 5e-4 | 4.3e-3 / 7e-4 | 4.9e-3 / 9e-4 | rms 0.02, 0.02, 0.05; max 0.2, 0.2, 1.0 | PASS (20-50x below) |
| cells + native (BlockAMR 2nd-order gather) | 2.35 / 0.302 | 3.11 / 0.382 | 3.98 / 0.501 | rms 0.15, 0.30, 0.60; max 2, 4, 10 | FAIL at z = 1 (both) and z = 0.5 (rms); pass at z = 0 |
| frame + fd4 | 2.78 / 0.399 | 3.41 / 0.476 | 3.92 / 0.582 | COM <= 0.1, rms after COM <= 0.05 | COM PASS (0.002), rms FAIL (0.4-0.6) |
| frame + native | 2.47 / 0.483 | 3.35 / 0.587 | 4.64 / 0.731 | (no separate floor) | - |
| control: cells + fd4, mesh phase shifted by (0.37, 0.21, 0.58) cells | 2.18 / 0.375 | 2.70 / 0.449 | 3.27 / 0.553 | - | - |
| cells + fd4 against the reference WITH images (the frozen T6 run) | 0.044 / 0.008 | 0.055 / 0.010 | 0.061 / 0.013 | - | image term = 0.01 cell rms |

Reading (honest):
- The coupling (isolated topgrid, Φ_ext + hole through node potentials, zone-S deposit, tables, KDK) reproduces the reference to **5e-4 .. 9e-4 cell rms, 5e-3 cell max** when the gradient stencil is the reference's. COM shifts are 0.000 cells.
- BlockAMR's native 2nd-order gather differs by 0.3-0.5 cell rms (median 0.16-0.31) and 2.3-4.0 cells max. That is the whole operator effect (the fd4 control is identical otherwise). My frozen floors for this row were too optimistic at z = 1 and 0.5 (frozen 0.15 / 0.30 rms, measured 0.30 / 0.38; max 2.35 > 2.0). Not hidden; the floor was set from the (kh)²/6 scaling without a measurement.
- The frame mode fails the frozen "rms after COM removal <= 0.05" by a factor 8-12, but the reason is NOT the fictitious force: the rigid (COM) part is only 0.002 cell, and an ordinary `:cells` run whose mesh is shifted by a fixed sub-cell phase differs from the phase-aligned reference by the same amount (0.38-0.55 rms). The reference PM's forces on a lattice of spacing h are mesh-phase dependent at the 0.4-cell level; in `:frame` mode the mesh phase relative to the particle lattice drifts with x_c, so the run is a different (statistically equivalent) PM realisation. The frozen criterion mis-identified the error source. The leapfrog / x_c component that ADR-0007 worried about is bounded by the COM shift, <= 0.004 cell.
- Verdict for (b): the coupling is consistent with the reference to 1e-3 cell. Frame mode and the native gather are consistent with the reference only up to PM mesh-phase and stencil noise (0.3-0.7 cell rms), which is a property of the PM operator, not of the coupling.

## (c) AMR demonstration (not a gate; 3 levels, dynamic regrid every 4 steps on the finest-tier particle density, dthresh = 3 particles / base cell, zoom sphere r = 0.2 box, frame mode, native gather, raw deposit to level 2, `BAM_PSPREAD` top-hat clouds, masked-MG level solves)

Blocks per level at z = 0: [729, 142, 47, 3]; 48-50 s for 200 steps including ~25 s of kernel set-up (GPU peak 1.2 GiB). Mass-density profile about the parent halo centre at z = 0 (`profile_halo01.txt`): the parent PM (256^3, same mesh) and the BlockAMR hybrid without AMR agree within particle noise at all radii 0.5-14 h^-1 Mpc; with AMR the shells at 1.15-2.0 h^-1 Mpc (R200c = 1.5) become 1.5-1.7x denser and the 2.65-3.5 shell 0.58x as dense, outside 4 h^-1 Mpc within 3-14 %. Position change vs no AMR: median 0.07 cell, rms 0.53, max 3.5. A single refinement level (L1) gives the same pattern (0.65x, 1.46x), so it is the first level (0.98 h^-1 Mpc cells) that matters, not the depth. The particle spacing is the parent's 1.95 h^-1 Mpc, so the profile inside ~2 cells is force-resolution-limited rather than mass-resolution-limited; this run shows that the machinery works under refinement (no instabilities, boundary-consistent Φ_ext), not that the AMR profile is more accurate. No conventional nested BlockAMR zoom was run for comparison.

## Changes to existing BlockAMR / MultiCode files (all opt-in)

- `BlockAMR.jl`: three `include`s and exports; `Project.toml`: weakdep `ZoomLPT` + extension `BlockAMRZoomLPTExt`. No existing function was modified; MultiCode untouched (the CICASS driver is not hooked: the hybrid driver is `HybridZoom` in BlockAMR, DM-only).
- Existing BlockAMR GPU-light tests green (194/194).

## Open problems

- DM-only: no gas, no hydro coupling in the hybrid driver yet; no checkpoint of W(a)/x_c log.
- Particle positions are box-normalised Float32 (resolution 6e-8 of the box): fine for these tests, NOT for the 10^-6 M_sun target (needs the integer + fraction positions used for blocks, and the 21-bit key limits `particle_lmax`).
- Φ_ext is evaluated on nodes inside the particle ball only; the FD2/trilinear gather of a high-l field is 2e-3..1e-2 accurate (level 1 / level 0).
- Merged coarse particles deposit as point masses on refined levels (only mitigated by `BAM_PSPREAD`); the AMR profile change in (c) needs a nested-zoom control with finer fine particles to be interpreted.
- The refinement criterion counts mass, not particles; the demo restricts it to the finest-tier particles through `fine_idx`.
- Mesh-phase noise (0.4 cell rms) in the reference PM itself limits what any comparison of a continuous-frame run can show; an AMR-compatible way to keep the mesh lattice-aligned (whole-cell box jumps with block re-anchoring) is not implemented.
- N∪S periodic images (parity-only) are not in BlockAMR; their effect on the reference is 0.01 cell rms.
- Level 2/3 solves use `init = :parent` every step (no warm start); cost not optimised.
