# Zoom simulations embedded in a PANPHASIA universe: summary (November 2026)

## Purpose

A cosmological zoom simulation follows one small region, say a galaxy cluster, a dwarf galaxy or one of the first star-forming halos, at very high resolution, while the rest of the universe is represented coarsely. It still has to feel the gravity of that rest of the universe: the large-scale tides that shape it and the matter that falls into it.

The standard method, implemented for example in MUSIC (Hahn & Abel 2011):
- surround the region with nested shells of ever heavier particles, out to a periodic box that represents the whole universe;
- evolve all of these particles with N-body gravity.

Two limitations follow:
1. **The periodic box must be simulated in full.** For extreme zooms, such as the first halos or the smallest dark-matter halos allowed by the free streaming of the dark-matter particle, the box cannot be large enough to contain all the long-wavelength modes that matter. In a 2 h⁻¹Mpc box we measured 26–60 % of the density variance missing on scales of 10–50 times the halo's Lagrangian radius.
2. **Every coarse particle must be time-stepped,** although far from the region its motion is nearly linear and therefore predictable.

PANPHASIA (Jenkins 2013) provides a single, published Gaussian white-noise field defined on an octree of practically unlimited depth. Any sub-volume at any resolution can be generated with the same phases. That makes it possible to place a zoom in a universe far larger than any simulated volume, as long as the gravity of everything outside can be supplied without simulating it.

Our aim was to supply that gravity from Lagrangian perturbation theory (LPT), which is accurate far from the region, and to test, against complete simulations, how close to the region it can be used.

## What was built (Vespa.jl, `lib/ZoomLPT`)

1. **An outside-gravity table.** Inside a region with no outside mass, the outside's potential obeys Laplace's equation, so it is exactly a sum of regular solid harmonics, Σ a_lm(t) r^l Y_lm.
   - The coefficients follow from third-order LPT of the same initial field, so they can be computed before the simulation and stored as smooth functions of the linear growth factor: Chebyshev polynomials, accurate to better than 10⁻⁸.
   - A table holds a few hundred numbers per time node. Its file format is versioned and checksummed, and carries the cosmology and PANPHASIA provenance.
   - The far-field sum combines three parts:
     - an exact direct sum over the nearby outside mass;
     - a smooth-kernel mesh solve for the distant remainder;
     - a correction for the periodic images of the parent box.
   - Checked against an independent Ewald summation, the error is about 2 × 10⁻⁵ of the typical force in the region.
2. **A smooth transition** between the simulated region and the outside: a C²-smooth taper in Lagrangian radius, with the analytic potential of the subtracted mean density. A sharp spherical edge on a mesh produced spurious forces of ~3 % of the region's self-gravity; the taper reduces them to ~3 × 10⁻⁶.
3. **A reference particle-mesh N-body code.** It runs both periodic and isolated (zero-padded FFT), with an isolated Green's function constructed to reproduce the periodic one exactly at short range. That makes zoom-versus-parent comparisons a clean test of the outside representation alone.
4. **GPU implementations** (Float32) of the table generator and the zoom integrator.
   - A table for a 256³ parent takes 3 s (an hour on the CPU), and one for a 512³ parent 31 s.
   - A zoom run takes 1–10 s.
5. **MUSIC2/PANPHASIA conventions and loaders,** with two pitfalls documented:
   - the domain shift of nested runs is recorded only in MUSIC's log;
   - the treatment of radiation in MUSIC's growth factor must match that of the N-body code.

## Findings

1. **LPT alone, right up to the edge of the simulated region, works but is not competitive.**
   - **Setup:** 10 massive galaxy clusters (1.3–2.8 × 10¹⁵ M☉) in a 500 h⁻¹Mpc box, evolved to the present.
   - **Buffer needed:** the region must extend about 15 h⁻¹Mpc (comoving, Lagrangian) beyond the cluster's own Lagrangian volume. With that, cluster positions, particle trajectories, the motion of the region, halo masses and the local density distribution all agree with the full simulation to within tight tolerances. With 10 h⁻¹Mpc, halo masses at early times and the density distribution today deviate measurably.
   - **Against a conventional zoom:** at the same resolution, a conventional zoom with coarse N-body particles is 1.2–3 times more accurate than LPT for the outside, and not slower.
   - **The cause is the nearby outside matter,** where LPT trajectories become inaccurate as structures collapse. The distant field computed from LPT is accurate.
2. **The design that works: nested N-body shells near the region, LPT beyond.**
   - Keep one or two shells of coarse N-body particles out to twice the radius of the high-resolution region, and replace everything beyond with the LPT table.
   - The result is as accurate as a conventional zoom that simulates the entire periodic box, with 8.4 times fewer particles.
   - The simulated volume becomes finite and isolated. The rest of the PANPHASIA universe, including modes larger than any feasible box, enters through the table.
   - In our 500 h⁻¹Mpc test box there was no wall-clock saving: the coarse levels are cheap there, and the comparison with a periodic parent costs extra. The benefit grows with the ratio of universe size to region size, which is exactly the regime of extreme zooms.
3. **First halos at redshift 20** (10⁵–10⁶ M☉, 1 h⁻¹Mpc box):
   - **Region size:** regions sized by the local linear overdensity around each halo were tested. The region extends to where the extrapolated linear overdensity falls to 0.4, corresponding to 4–7 halo Lagrangian radii.
   - **Accuracy:** with that size, the halo's trajectory and its particles are reproduced to better than 1 % of a mesh cell.
   - **Comparison:** this is smaller than our earlier estimate of 7–10 radii, which was made for redshift 30.
4. **Testing limits.**
   - The finite resolution of any N-body reference limits how precisely such comparisons can be made. In the linear regime the reference code's own growth error (up to ~10 % on the smallest scales) exceeded the tolerances we had set, so those early tests measured the reference rather than the method.
   - Several of our pass/fail measures were poorly chosen:
     - inner density profiles cannot be resolved at the test resolution;
     - one density measure counts matter that has fallen in from outside the region;
     - a tidal-field measure was dominated by numerical noise at the halo centre.

   These are recorded with the measured numbers in the design record.

## Errors found and corrected along the way
- **A spurious uniform force,** about 0.3 % of the typical force, from treating a periodic potential as isolated in the image correction. Fixing it did not change any conclusion.
- **Mesh-node aliasing** for particular mesh sizes.
- **A missing background term** in the reference solution.
- **An overlap of two transition tapers.**

## What it enables, and what remains
The method allows zooms of arbitrary depth inside a single PANPHASIA universe, at the cost of a finite isolated region. Examples:
- the first halos with their full large-scale environment;
- the smallest dark-matter halos at the free-streaming scale;
- several zooms that share one universe.

The next step is a production pipeline in Vespa's adaptive-mesh code BlockAMR, which will also allow halo density profiles to be resolved.

Open questions:
- why trajectories in the LPT-only design drift slightly more than with coarse particles;
- better-posed accuracy measures for infall and tides;
- the exact region-size threshold for first halos, since the smallest value tested still passed.

Design record with all measurements: `docs/adr/0007-zoom-lpt-outside.md`. Stage reports: `docs/zoomlpt/reports/`.
