# P13a criteria (frozen before any validation run, 2026-11-15)

Stage P13a of ADR-0008: a GPU LPT peak-patch target finder (`lib/ZoomLPT/src/peakpatch.jl`). Validation is against the FoF catalogues of the periodic parents P10 (1024^3, 0.5 h^-1Mpc, z = 30/25/20) and T4 (512^3, 1 h^-1Mpc, z = 30/25/20). The finder sees only the linear field (delta at D = 1) and the cosmology. FoF: b = 0.2, >= 32 particles (P10 catalogue: top 400 groups only, complete above Np = 3824).

Method choices fixed in advance: top-hat smoothing on a logarithmic radius ladder (>= 12 radii per decade); Bond & Myers (1996) homogeneous-ellipsoid collapse with linear external tide, per-axis freeze-out at a_i/a = 0.178 (= 178^-1/3 of the initial comoving radius), collapse = freeze of the third axis, tabulated in (lambda2/lambda1, lambda3/lambda1) and calibrated so that the sphere gives delta_c = 1.6865; patches = peaks of the collapse field at each radius, exclusion (a patch whose centre lies inside a larger accepted patch is dropped), M = rho_m 4 pi R_p^3 / 3 with R_p the largest ladder radius collapsed by z. Parameters (exclusion factor, freeze fraction, ladder density) are NOT tuned on the results; a single sensitivity table is reported, not used to select.

## (a) Mass function
Bins of 0.25 dex in M over the range where FoF has >= 20 halos and Np >= 300 (P10: Np >= 3824 from the catalogue limit; T4: Np >= 300), at each of z = 30, 25, 20 (patches found for z_end = that z; FoF at that z where a catalogue exists).
* PASS: patch/FoF ratio of dn/dlnM within [0.5, 2] in every such bin, and the median bin ratio within [0.7, 1.4], at z = 20 for both parents. z = 25/30 are reported the same way (gate: median within [0.5, 2]).
* Reported: ratio vs mass slope (a trend > a factor 2 across the range is a failure of the mass definition, reported as such).

## (b) One-to-one matching (z = 20)
Samples: the 20 most massive FoF halos of each parent, and all FoF halos with 0.5-2e6 Msun/h (>= 20 of them; P10 from the catalogue, T4 from its halos file). A FoF halo is matched to the nearest patch (periodic) in Lagrangian centre of mass distance, accepted if the distance < 1 R_p.
* PASS: >= 70 % of each sample matched; for matched pairs, median |dq|/R_p <= 0.5; median M_patch/M_FoF in [0.5, 2] and 16-84 % range within a factor 3.
* z_c: for matched halos classify FoF first appearance (present at 30, at 25, at 20, none) against the patch z_c(q_c, R_p) (>= 30, 25-30, 20-25). PASS: >= 70 % agree in class (reported with the confusion table; limited to parents where the z = 30/25 catalogue exists).

## (c) Infall region
For T005 (P10, 1.83e6 Msun/h) and the T4 targets A1, A2, B1, B2 (as in `targets.h5`), predicted region = lattice points whose truncated-2LPT position (Gaussian truncation R_s = 0.1 R_p, 2LPT, D at z_end) lies within 3 x the Eulerian radius 0.178 R_p of the displaced patch centre. Actual = the Lagrangian lattice positions of the FoF members at z_end.
* PASS: recall (fraction of FoF members inside the predicted region) >= 0.8 for >= 4 of 5 targets; the predicted-region volume <= 5 x the volume of the actual set (precision >= 0.2); the 90th percentile of |q - q_c| of the predicted set within a factor 1.5 of the actual.
* Reported: Jaccard overlap, 50/90/99 percentiles of |q|, hull and ellipsoid axes.

## (d) P12 stress test
Run the finder on the P12 nested patch (the linear delta of the deepest levels, frame-relative). The P12 result (`P12_pilot2.md`): the structure collapsing at the target draws from a Lagrangian region of radius ~150 R_L (99 % of particles), median |q| = 87 R_L, a pancake.
* PASS: the finder reports a patch whose centre is within 1 R_p of the Lagrangian centroid of the particles ending within 3 R_L of the density peak, with R_p within [30, 400] R_L, z_c >= 28 for z_end = 28, and the predicted region's median |q| within a factor 2 of 87 R_L.
* Honest outcome allowed: if the limiting resolution (cell size vs R_L, the single-ellipsoid assumption for a sheet-like collapse) prevents the finder from resolving the coherent collapse, the verdict is "not predicted" and the reason is reported.

## Cost
Reported, not gated: GPU seconds per 1e9 patch-volume cells for the ladder scan; GPU memory <= 20 GiB gate.
