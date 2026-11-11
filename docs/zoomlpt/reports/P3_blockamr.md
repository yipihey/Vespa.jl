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
