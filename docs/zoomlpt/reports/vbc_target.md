# v_bc at the P16 target (3σ, 1e6 Msun minihalo, 16384 Mpc/h PANPHASIA universe)

Route = P7b (b): MUSIC2-deep run B (theta_c, theta_b CLASS tables, same descriptor `[Panph1,L12,(3668,1732,3177),S1,...]`, levels 9 -> 20, finest cell 15.6 kpc/h,
0.9 Mpc/h patch around `target_centre`), DeepDisp, v = (c/h) psi[theta]; v_bc = V_b - V_c (Newtonian gauge, gauge invariant). 0 GPU-h, CPU only (16 MUSIC threads, off NUMA 6).
Level 20 suffices: v_bc varies on >=Mpc scales, the patch covers R_T = 348 kpc/h; levels 21-26 add < 0.1 km/s of small-scale CDM velocity, not v_bc. sigma_8 calibration (P7b method) z=1000: 1.0231; z=200: 0.8561 (P16 single-fluid ICs: 0.8538).
Scripts: `lib/ZoomLPT/scripts/vbc/{vbc_target.jl,analyze_vbc_target.py}` (`--project=lib/ZoomLPT/scripts/p10`; FFTW threads = 1, threaded FFTW segfaulted). Data: `deepzoom/vbc/` (patch h5, `vbc_target.json`).
Members = particles of the A snapshot at the crossing within R200 of the density centre (622k, mass-weighted by V; slightly more than the tracker's N200 = 546k: centre/definition difference), at their `qrel`; trilinear sampling.

| | z = 1000 | z = 200 |
|---|---|---|
| v_bc, members mean (km/s) | (20.86, -2.06, -39.16) | (4.67, -0.85, -7.88) |
| \|v_bc\| | **44.4** | **9.20** |
| sigma_bc (CLASS, 3D) | 28.59 | 6.22 |
| \|v_bc\|/sigma_3D ; /sigma_1D | 1.55 ; 2.69 | 1.48 ; 2.56 |
| Maxwellian percentile (speed CDF) | 93.5 % | 91.3 % |
| rms vector spread, members / R_f / R_T | 0.26 / 0.41 / 2.6 km/s | 0.064 / 0.095 / 0.58 |
| max angle to the mean, members / R_L / R_f / R_T | 0.56 / 0.06 / 0.74 / 6.4 deg | 0.59 / 0.06 / 0.79 / 6.7 deg |
| \|mean\| over R_L / R_f / R_T | 44.30 / 44.42 / 44.88 | 9.17 / 9.20 / 9.29 |

* Coherence: across the halo's Lagrangian volume v_bc is uniform to 0.6 % (rms angle 0.24 deg); over R_T (0.35 Mpc/h) 6 % rms, 6.4 deg max (CLASS xi(0.7 Mpc/h) > 0.99). It is a uniform streaming velocity for all practical purposes.
* z scaling: 1/a from 1000 gives 8.92 km/s; direct z = 200 field 9.20 (ratio 1.03, direction 3.7 deg off); scaling with CLASS sigma_bc(200)/sigma_bc(1000) gives 9.67 (direct/scaled 0.95). Linear theory (per-mode) is therefore within ~3-5 % of 1/a for this target.
* Direction (unit vector at z=200): (0.51, -0.09, -0.86), 2 of 3 sigma-level coordinates in the box frame. Angle to the Lagrangian inertia-ellipsoid axes (members, sqrt eig/R_L = 0.62, 0.49, 0.39; b/a 0.79, c/a 0.62): 38 deg to the major, 69 deg to the intermediate, 60 deg to the minor axis (no alignment).
  Frame bulk velocity V_c (Newtonian gauge, at z=200): (-36.2, 29.5, 63.8) km/s; v_bc is anti-parallel to it (angle 163 deg; at z = 1000 165 deg), which is a property of the Newtonian-gauge velocity field of one large-scale mode, not of the halo. V_b at z=200: (-31.5, 28.7, 55.9).
* The halo sits at ~1.5 sigma_3D, the 91-94th percentile of the Maxwellian: a strongly streaming, non-typical region (typical 0.9 sigma_3D median), and is not a statistical outlier of the cosmic distribution (CLASS sigma_bc is for the infinite volume; modes below k = 2pi/16384 are negligible).
* Direction at z = 200: unit vector (0.51, -0.09, -0.86) in the box frame (stable to 3.7 deg between z = 1000 and 200).

## Expected effect (literature; the five papers verified as refereed on NASA ADS/SciX via `scix`, see below; the quantitative statements are from memory of the papers and were not re-read here, so treat them as order of magnitude)
v_bc(z) = 9.2 x (1+z)/201 km/s = 1.4 / 1.0 / 0.8 km/s at z = 30 / 20 / 15.8 (always ~1.5 sigma_bc, sigma_bc = 30 km/s at z=1000 in the papers' convention; ours 28.6, so 44 km/s = 1.55 sigma_3D = 1.48 sigma_bc(30)).
Literature results are parametrised in units of sigma_bc, so the relevant input is ~1.5 sigma. For a 1e6 Msun halo (T_vir ~ 1000 K, v_circ ~ 2-3 km/s) at z ~ 20-30 the streaming is comparable to the circular velocity and ~ the gas sound speed (a few km/s), i.e. it is *not* negligible:
* Tseliakhovich & Hirata 2010: the flow is supersonic at recombination and suppresses gas in the first objects, shifting the minimum halo mass up.
* Naoz, Yoshida & Gnedin 2012/2013 (sims with stream velocity): the halo abundance is reduced and, at ~1-2 sigma, the gas fraction of 1e5-1e6 Msun halos is reduced by tens of percent (larger at lower mass, convergent to the cosmic fraction above ~1e7).
* Stacy, Bromm & Loeb 2011 and Greif et al. 2011: v_bc ~ 1-2 sigma delays the collapse/cooling of the first minihalos, raising the critical mass by a factor of ~ a few (the 1e6 halo is near that threshold), and offsets the gas peak from the DM centre by up to ~ the virial radius at 2 sigma.
* Fialkov et al. 2012: the cooling mass grows with v_bc as ~ (v_bc-dependent) factor 2-4 at 1-2 sigma, delaying the first star formation by Delta z of order unity.
Expectation for our halo: at 1.5 sigma, a gas fraction lower by ~20-40 % than at v_bc = 0 at the crossing, a possible gas-DM offset, and delayed/weakened H2 cooling; the 3 sigma density peak (early collapse, deep potential) partly offsets this, so the halo is likely still a viable Pop III host. A two-fluid run is needed to quantify (P7c).

ADS/SciX-verified refereed bibcodes: 2010PhRvD..82h3520T (Tseliakhovich & Hirata), 2012ApJ...747..128N and 2013ApJ...763...27N (Naoz et al. I, II; first-author match; co-authors not re-checked), 2011ApJ...730L...1S (Stacy et al.), 2011ApJ...736..147G (Greif et al.), 2012MNRAS.424.1335F (Fialkov et al.).
Not verified: the numerical effect sizes above (no full-text access).
