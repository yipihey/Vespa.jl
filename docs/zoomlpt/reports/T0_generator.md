# ZoomLPT WP-D: table generator (T0)

Code: `lib/ZoomLPT/src/generator.jl`, `lib/ZoomLPT/ext/ZoomLPTDiscoDJExt.jl` (nLPT, weak dependency), `schema.jl` (`taper_t`);
tests `lib/ZoomLPT/test/test_generator.jl` (63 tests, ~47 s at -t 16; `ZOOMLPT_GEN_REPORT=1` prints the numbers below). Full suite 267/267.

## Conventions
- Lattice q=(i-1+offset/2)h, offset=1 (cell-centred, PM-recommended), V=h^3, element index e=i+Np(j-1)+Np^2(k-1). Positions are unwrapped about q_c (min. image), so x_j=q_j+Psi_j and x_c share one frame; `nshift` maps back to the box.
- nLPT D-time: Psi=sum D^n psi_n (DiscoDJNative `compute_core`, EdS recursion, D(1)=1). Verified: div psi_1=-delta (1e-10), div psi_2=-(3/14)[(tr grad psi_1)^2 - tr (grad psi_1)^2] (1e-8): standard 2LPT with D_2=-3/7 D^2 (the -3/7 is inside psi_2).
- Momentum p=a^3 E D'(a) sum n D^(n-1) psi_n (pm.jl convention dx/da=p/(a^3E)); verified against a finite difference of x(a) (1e-5). For n=2 the growth rate is 2f (D-time; exact for EdS).
- Filter applied to delta before nLPT (psi_1,f = W psi_1 verified to 1e-9). `frame_accel` = d^2x_c/dD^2.
- x_c(D)=q_c+sum D^n mean_N(psi_n filtered); polynomial in D, derivatives exact (checked by finite differences).

## Far field: design deviations (flagged)
1. **Image correction (added).** The plain (i) direct + (ii) periodic remainder split drops the periodic images of the inner (direct) part. At R_out=0.4L this is NOT small: error vs Ewald 9.7e-2 / 9.9e-2 of rms(g_F) (D=0.3/1). Fixed with `image_correction=true`: Phi_per,L - Phi_per,3L (zero-padded) of the inner source (CIC minus its analytic profile (1-W_S)T_out) on a coarse mesh (min(Np,48)), projected like the remainder. Default in the test; the default of `ZoomSetup` is `false` (cheap) -- the user should turn it on for R_out ~ 0.4L.
2. R_proj is D-independent by default (0.5(R_S+R_out-t_out/2-max|Psi_rel(1)|-sqrt3 h)): a D-dependent radius made a_lm(D) non-smooth.
3. Remainder profile (1-T_out) is centred at x_c(D) (Eulerian), as specified; the Ewald reference uses the lattice shifted by x_c-q_c, which samples the same profile. A profile centred at q_c is wrong by a large l=1 term.
4. `nlpt_shapes(delta; L, order)` takes the real field (filter done in the generator), not delta-hat.

## Validation (Np=32, L=64, h=2, sigma_delta=0.6, 3LPT, R_N=6, R_S=14, t=8, R_out=25.6, t_out=3.2, l_max=16)
Reference = Ewald sum (alpha L=5, exact to ~1e-10; independent of multipoles and mesh) of displaced F elements minus the profile lattice; field of the full LPT field of all elements by Ewald for the scale. 24 random points in zone N.

| D | max abs(dg)/rms(g_full) | /rms(g_F) | rms(g_F)/rms(g_full) | R_valid | R_zero | R_proj |
|---|---|---|---|---|---|---|
| 0.3 | 6.9e-4 | 7.7e-3 | 0.089 | 10.47 | 19.83 | 15.51 |
| 1.0 | 1.0e-3 | 5.7e-3 | 0.183 | 9.96 | 18.11 | 15.51 |

- Without image correction 9.7e-2 / 9.9e-2 of rms(g_F). Insensitive to l_max 16->24 and to CIC deconvolution; mesh_factor 2 gives 5.9e-3 / 3.7e-3 of rms(g_F). The residual is the mesh/interpolation error of the remainder (Np=32: sources 4-5 cells from the projection sphere); standalone remainder agrees with Ewald to 3e-3 of itself.
- The remainder source vanishes exactly (mx=0) at all mesh nodes with r < R_zero = min(R_out-t_out/2, min_rem|x_j-x_c|) - sqrt3 h_mesh.
- Region edge r=R_N, rms acceleration: D=0.3: l=1 0.156, l=2 0.047, l>=3 0.0108; D=1: l=1 0.494, l=2 0.154, l>=3 0.0366. (l>=3 = 23-24 % of l=2.) l=1 is the bulk force (to be cancelled by the frame term in the driver).
- R_valid margin: R_valid/R_N=1.66-1.75 at Np=32 (R_N=6); at Np=64 (R_N=6,w=10) 13.3-14.2 (min margin 7.3 = 2.2 R_N); at Np=128 (R_N=12,w=16) 25.2-26.2 (margin 13.2).
- Time table (16 Chebyshev nodes, D in [0.05,1], off-node D=0.137/0.52/0.93): **direct-sum part 5e-14 (WP-A level)**; full a_lm 1.0e-6 / 1.6e-5 / 5.2e-6 relative. NOT 1e-10: the mesh parts (remainder, image) are only C^0 in D (CIC kinks when an element crosses a node plane); isolated 1e-5 level, still << the 5e-3 method error. A TSC/PCS assignment would smooth it (not done).
- Frame at random D and its first/second D-derivatives agree with direct means / finite differences (1e-13, 1e-7, 1e-4).
- Round trip write_table -> read_table (checksum verified), all fields and taper_t equal; 374 kB at Np=32/l_max=16.

## Size and runtime (16 threads, order 3, l_max 24, N_t=16, image correction on)
| Np | shell (S) elements | F elements (inner/rem) | table file | setup | generate_table | 3LPT shapes |
|---|---|---|---|---|---|---|
| 64 (L=64, R_N=6, w=10) | 23 552 | 250 608 (72 832/204 288) | 2.5 MB | 2.5 s | 8.3 s | 15.5 s (incl. compile) |
| 128 (L=128, R_N=12, w=16) | 105 896 | 2 023 328 (600 440/1 633 752) | 11.1 MB | 5.8 s | 9.0 s | 6.0 s |
parent_ics (2LPT, incl. shapes) 0.6 s (64), 2.8 s (128). The a_lm block is 80 kB; the shell dominates the file.

## Open issues
- Mesh error of the remainder limits the far field to ~0.6 % of rms(g_F) (7e-4..1e-3 of rms(g_full)) at Np=32; check at larger Np / with `mesh_factor=2` in T1.
- a_lm(D) Chebyshev interpolation 1e-5 (mesh parts), see above.
- Image correction uses a coarse mesh and costs a 3M^3 FFT per node; fine at M<=48.

## Addendum (follow-up): defaults, B-spline assignment, T1-configuration sweep
Scripts: `lib/ZoomLPT/scripts/wpd/{sweep,cheb2,diag2}.jl` (+`ewald_thr.jl`).
- Defaults now: `image_correction=true`, `assign=:pcs` (cubic B-spline, C²), `mesh_factor=2`, no deconvolution (the B-spline smoothing of the remainder is spherical to leading order; CIC deconvolution changed nothing measurable earlier). TSC/CIC selectable (`assign=:tsc|:cic`).
- **Bug found by the sweep**: the remainder profile was (1−T_out) instead of (1−W_S)(1−T_out); invisible in the first test geometry (R_out−t_out/2 > R_S+t/2) but wrong when the F taper overlaps the R_out taper (the T1 geometry). Fixed. R_proj default is now min(½(R_S+R_zero), R_zero−¼(R_zero−R_N)), D-independent; the margin R_zero uses √3·(order/2)·h_mesh.
- Reference for the sweep: Ewald of the displaced F elements (k=0 dropped) + the periodic field of the analytic W_S ball (iso ball + Q_b(g_Ewald,pt − g_iso,pt)); the profile is analytic, as in the zoom, not a lattice. 16 points uniformly in the ball r<R_N, D=1, scale = rms of the full LPT field (Ewald of all elements) there.
- T1 configuration: Np=64, L=128 (h=2), R_N=32, w=15.4, t=8, order 3, l_max=24, R_out=51.2, t_out=6.4. max|Δg|/rms(g_N), rms(g_N)=0.66 (σ=0.05) / 2.57 (σ=0.6):

| mesh_factor | assign | σ_δ=0.05 | σ_δ=0.6 | far_field time/node |
|---|---|---|---|---|
| 1 | CIC | 9.2e-5 | 4.0e-4 | 0.4 s (3 s first call) |
| 1 | TSC | 9.4e-5 | 1.8e-4 | 0.4 s |
| 1 | PCS | 8.7e-5 | 1.8e-4 | 0.4 s |
| 2 | CIC | 4.1e-4 | 1.7e-4 | 0.4 s |
| 2 | TSC | 6.8e-5 | 1.6e-4 | 0.4 s |
| 2 | PCS | 7.0e-5 | 1.6e-4 | 0.4 s |
| 3 | CIC | 8.0e-5 | 1.7e-4 | 0.7 s |
| 3 | TSC | 6.3e-5 | 1.6e-4 | 0.7 s |
| 3 | PCS | 6.4e-5 | 1.6e-4 | 0.7 s |

  Everything with mesh_factor ≥ 2 and TSC/PCS is ≤ 2e-4 (the far-field budget); the CIC mf=2 σ=0.05 entry (4e-4) shows CIC's irregularity. The σ=0.6 floor (1.6e-4, ≈1.2e-3 of rms g_F) does not move with mesh or assignment (the rest of the error is the image-correction/direct part, ~4e-5 abs, and the nonlinear field); an Ewald-evaluated remainder (item 4) was therefore NOT implemented.
- At D≈0 (undisplaced lattice, exact field ≈ 0) the method returns |g| ≤ 2.6e-5 (mf=3 PCS), i.e. the discretisation floor of the profile bookkeeping.
- Chebyshev off-node (N_t=16, D∈[0.05,1], three off-node D): T1 σ=0.6 PCS mf2: 1.4e-7 / 1.5e-7 / 7.5e-9; T1 σ=0.05: 4.3e-8 / 3.6e-8 / 3.1e-8; Np=32 test config 5.7e-8 / 6.1e-8 / 1.7e-8 (was 1e-6..3e-5 with CIC). N_t=24, 32 saturate at the same 4e-8..1e-7 (C² kinks), so ≲1e-8 is not reached; this is ~1e-3 of the method error.
- Timings (16 threads): T1 table, 16 nodes: 9.5 s (σ=0.6), 5.1 s (σ=0.05), Np=32 test config 3.4 s.
- Np=32 test configuration vs Ewald (PCS mf2): 3.2e-4 / 6.2e-4 of rms(g_full) at D=0.3 / 1 (was 6.9e-4 / 1.0e-3 with CIC).

## Addendum 2: WP-E's F-only discrepancy (table vs Ewald at a_start) -- located and fixed
Script `lib/ZoomLPT/scripts/wpd/repro.jl` (WP-E geometry: Np=64, L=64, R_N=16, w=0.16L=10.24, t=4, 3LPT, l_max=24; 1500 random zone-N element positions incl. r -> R_N; Ewald with nmax=12 (nmax=8 gives the same); scale g_N = D rms|psi_1|, the linear-theory force on zone N, = 2.9e-3 at D=0.04, sigma_delta=0.05). My earlier 7e-5 used 16 points and a larger g_N (the full LPT field at D=1); the small-D, edge-point metric is much harsher.

**Reproduced** (old defaults: PCS, mesh_factor 2, image mesh 48), D=0.04, units rms g_N: max 2.9e-3, rms 1.1e-3; per radius bin r/R_N [0,.25) 2.7e-4, [.25,.5) 5.3e-4, [.5,.75) 1.1e-3, [.75,.9) 1.8e-3, [.9,1] 2.7e-3 (rms 1.6e-3 at the edge); per l at r=R_N: l=4 1.3e-3, l=6 6e-4, l=8 6.6e-4, l=2 3.4e-4, l=10-12 ~2e-4, l=1 4.6e-5 (WP-E: l=4 3.7e-3).

**Causes (toggles, D=0.04):** three independent contributions.
1. *The reference, not the table* (largest, defines the old floor 2e-6 absolute = 7e-4 g_N): the mean-dropped periodic field of (F + W_S ball - 1) contains a LINEAR background dQ_F x/(3L^3), dQ_F = sum_F V w_F - (L^3 - Q_b) = +0.097 (lattice vs analytic ball mass; 1.3e-6 relative). It is not harmonic (it is the field of a uniform density in the cavity) so no a_lm can contain it, and it cancels exactly against the equal and opposite N+S term (dQ_S = -dQ_F) which the isolated zoom solve also lacks. The residual (table - ref) at D->0 is c x with c = -1.233e-7 = -dQ_F/(3L^3) to 4 digits; after removing it the D->0 residual is 6e-8 absolute. Both my Ewald reference and WP-E's `e_fonly.jl` carry this term (1.97e-6 at R_N = 6.7e-4 g_N at a_start). Fix: subtract dQ_F x/(3L^3) from the reference; the generator now stores dQ_F in `/region criterion_dQ_F`.
2. *Even mesh_factor with the cell-centred lattice* (l=4,6,8 comb): mesh_factor = 2 puts every element exactly on a mesh node; the assignment comb gives 1.1e-3 (l=4), 6.7e-4 (l=6), 6.8e-4 (l=8) of g_N at the edge, independent of everything else. Odd factors put the elements midway between nodes (partition-of-unity symmetric) and remove it: default is now mesh_factor = 3 (a warning is issued for even factors with offset 1).
3. *Profile smoothing* (minor, kept): the subtracted profile is now convolved with the same B-spline as the elements (`_profile_smooth`, midpoint sub-sampling, only in the taper layers); the previous point-sampled profile left a small anisotropic mismatch (2.9e-3 -> 2.7e-3 alone).
Not causes: image mesh size (48 -> 96: unchanged); l_max 24 -> 40 (identical); R_proj 16.5-21 (unchanged); CIC deconvolution (worse, ringing). The image correction itself matters: img off gives 2.5e-3 (l=1 5.8e-4, l=4 1.3e-3) -> 7e-4 on (mesh_factor 3, before the reference fix); with the reference fixed the on-state error is 6.9e-5, l=4: 3.5e-5.

**After (PCS, mesh_factor 3, image correction on; reference with dQ_F removed), units rms g_N, all 1500 points:**

| sigma_delta | D | max | rms | per-radius max (bins above) |
|---|---|---|---|---|
| 0.05 | 0.04 | 6.9e-5 | 2.9e-5 | -- |
| 0.05 | 1.0 | 2.3e-5 | 2.1e-5 | -- |
| 0.6 | 0.04 | 2.5e-5 | 2.1e-5 | -- |
| 0.6 | 1.0 | 2.2e-5 | 1.9e-5 | 2.0e-5 ... 2.2e-5 (flat in r) |
For comparison mesh_factor 1 PCS: 1.7e-4 (0.05, 0.04); mesh_factor 2: 3.0e-3 (0.05, 0.04) and 1.3e-4 (0.05, 1.0). Target <= 2e-4 met with 3x margin. Remaining error is l=1 ~2e-5 g_N (coherent, ~1e-4 of g_F) and l=4 3e-5.

The analytic lattice-sum image correction (multipole translation tensors) was NOT implemented: the mesh image correction is not the limiting term (see toggles), and its l=4 residual is 3.5e-5 g_N.

**Chebyshev (N_t = 16, [0.05, 1], PCS mf 3, three off-node D):** T1 geometry sigma 0.6: 2.0e-9 / 1.0e-8 / 2.6e-9; sigma 0.05: 1.6e-11 / 1.3e-10 / 8.4e-12; WP-E geometry sigma 0.05: 1.1e-11 / 4.3e-11 / 6.5e-12 (was 1e-7 with mesh_factor 2: the aligned comb also spoiled the smoothness). Table generation 17-22 s (16 nodes, Np=64, l_max 24, includes the image meshes).

**For WP-E:** (a) subtract dQ_F x/(3L^3) from `e_fonly.jl`'s exact reference (or compare to `gref - table` only after that); (b) use `mesh_factor=3` (default now; the zoom's N+S image term is a separate, still-missing piece: periodic images of the N and S particles are not in the isolated zoom solve).
