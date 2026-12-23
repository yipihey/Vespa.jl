# R7/R8 species definition (read from Vespa.jl-l29 lib/ZoomLPT/src/species.jl, scripts/species/species_ics.jl; Vespa.jl-r8 scripts/r8/{r8_species,species_post,cmp_species_r8}.jl)

Linear fields (ONE PANPHASIA noise, z_start = 200, N-body gauge of lin_T / lin_theta, CLASS P13 run `p13b/class`):
  dc = T_c, db = T_b (density contrast, growing sign);  Gc = -theta_c, Gb = -theta_b = -(theta_b,rel + theta_c) [1/Mpc];  dm = f_c dc + f_b db, Gm = f_c Gc + f_b Gb  (by linearity, not convolved)
  kernel_X(k) = (2pi)^(-3/2) sqrt(2 pi^2/k^3 A_s (k h/k_piv)^(n_s-1)) X(k)  (species.jl kernel_table, A_s = 2.1064e-9, tabulated 65536 nodes in ln k, extended beyond CLASS kmax with the run's tf1.bin shape;
  reproduces MUSIC tf1.bin to 1e-6).  One convolution pass per level with `tabs = [dc db Gc Gb]`.
Per species X: displacement-like potential  psi_X = grad lap^-1(-f_X)  [h^-1 Mpc]  (R7: nested DeepDisp spectral, order 1;  M2G: MUSIC MG + FD6 + finest hybrid, order 1, no 2LPT).
Quantities written to species.jls (struct fields):
  per-particle (all 4 + dm, Gm): psi at the particle's cell on its own level (frame: absolute, finest-frame offsets included)
  mean_abs[X]  = V-weighted particle-set mean of psi_X
  v_bc  = cf (mean_abs[Gb] - mean_abs[Gc])  [km/s], cf = c/h;   d_b = mean_abs[db] - mean_abs[dc]  [h^-1 Mpc];   v_cm = cf (mean_abs[Gc] - mean_abs[Gm])
  kx, kp = regression slopes of the ICs' (x - q, p) on psi[dm], psi[Gm] (informational);  kx_lin = 1, kp_lin = a0 cf/100
  xrel_new = xrel + kx_lin (dpm(dc) - dpm(dm)),  prel_new = prel + kp_lin (dpm(Gc) - dpm(Gm))   [dpm = particle mean removed]  -> the CDM ICs rewritten with the species-resolved CDM field
  crops per level lamr0..lmax (stored species db, Gb only; dense on L19-24, 8^3-block sparse on L25-27) on the level lattice:
     sb = psi_db - mean_abs[dc]  [h^-1 Mpc, CDM frame]            (kernel: dc, db -> displacement of the baryon pattern, incl. d_b)
     vb = cf (psi_Gb - mean_abs[Gc])  [km/s, CDM frame]          (kernel: Gc, Gb)
     rb = 1/det(I + d psi_db/dq) - 1  (Zel'dovich Eulerian baryon density on the Lagrangian lattice; 4th-order central differences, species.jl inv_jacobian_delta)
     rc, rm, sc, sm, vc, vm = nothing (SPEC_STORE = "b")
Comparison (cmp_species_r8.jl): overlap-aware rel. rms of rb, sb, vb per level; CDM-correction rel. diff; v_bc, d_b, kx, kp.
