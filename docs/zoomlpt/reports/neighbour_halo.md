# Neighbour-halo zoom (n1): first-star gas run centred on the larger halo next to the original target

Branch `blockamr-stream`; data `deepzoom/gas/{n1prep24,species/L24n1,deep/n1}`; scripts `lib/ZoomLPT/scripts/gas/n1_*`; JPEGs in `deepzoom/gas/deep/n1/out/`.

## 1. Identification (t6c snapshots z = 13, 12, 11.74; `n1_halos.py`)
Variable-b FoF (link 0.2 x tier spacing, all tiers) + spherical overdensity M200m about the shrunk centre; mass = V rho_m / f_c.
| z | M200m [Msun/h] | R200m [ckpc/h] | members by tier 0/1/2/3 (mass %) |
|---|---|---|---|
| 13.0 | 4.65e7 | 8.7 | 0.2 / 37 / 62 / 0.9 |
| 12.0 | 8.2e7 | 10.5 | 0.3 / 26 / 62 / 12 |
| 11.74 | 1.53e8 | 12.9 | 0.3 / 16 / 63 / 21 |
At 11.74 it is 109 ckpc/h from the target core, 99.7 % coarse-tier (42 k tier-0 vs 455 k coarse particles): the t6 run of it was untrustworthy, as suspected.
Lagrangian region (ics.h5 qrel of the SO members): centre q_c = q_ref + (-0.053, -0.013, -0.109) Mpc/h (min-enclosing, 99.5 % radius 0.116, max 0.144; R_L(M200m) = 0.075 at 11.74, 0.051 at 13). v_bc (species fields, mean over |q| < R_f of the new layout) = (4.52, -0.84, -7.92) km/s, |v_bc| = 9.16 km/s at z = 200 (run uses the full-set mean 9.08).
Expected collapse of the *halo itself* (t6: n_H = 441 at z = 11.74, free-fall ~2 Myr): n_H = 1e6 at z ~ 11.4-11.6.

## 2. New layout (`n1_layout.jl`, `n1_prep.sh`)
Level 25 (14.8 Msun) would need R_f = 0.15 Mpc/h: 1.2e8 tier-0 / 1.6e8 total particles (10x the t6 run, 16.5 M), far beyond 5 GPU-h and the 44 GiB card. **Level 24 (118 Msun, dx_f 0.98 ckpc/h)**: R_f = 0.15 Mpc/h (1.2 x p99 of the members' |q|; covers 100 % of them), R_L = 0.0575 Mpc/h (so R_f = 2.61 R_L), 6 tiers to R_T = r_tau(0.4, z = 10) = 0.788 Mpc/h (13.7 R_L), NB 112, h_top 31.25 ckpc/h, 20.8 M particles (tier 0: 15.6 M). tier_shell, coarse_tile, ext_validity, R_f >= 2.6 R_L, marg_fac 3 all OK; table valid to z = 10. Prep 3.6 min wall, species ICs 10 min (ratios db/dc, Gb/Gc within 0.6 % of CLASS).
Gas-run consequences: **B = 8 is mandatory** (B = 16: the tier-trim margin 27 h_l exceeds the shell widths, levels 4-5 stay empty; B = 16 would need R_T/R_f < 2); B = 8 costs 33.4 GiB static (32.9 k blocks), so DM refinement `GAS_NREF = 32` (NREF = 8: 77 k blocks, 44 GiB cap hit at z = 28), NDYN = 12 (same finest cell as before, 0.24 pc/h), `GAS_JRAD = 45` ckpc/h Jeans region about the target (the tier-0 centroid is 75 ckpc/h from the halo).

## 3. DM-only check (`run17.sh`, NDYN 3, z -> 11.7, 3.5 min, 0.06 GPU-h)
The halo forms at the expected place: M200m = 1.42e8 (z = 12.5) and 2.93e8 Msun/h (z = 11.7), R200m 12.6 / 16.0 ckpc/h, **100 % / 99.5 % tier-0**, 0 particles of tier >= 2, 0.15 % of its Lagrangian members outside R_f (`n1_halos_h5.py`). It is 2x heavier than in t6 (there truncated by coarse tiers). Reported K6 `tier-in-too-fine-tile` fractions [2.19, 1.02, 0.40, 0.27, 0.50, 0.91] (reported, not a gate).

## 4. Gas run z = 200 -> n_H = 1e6 (`n1_run.sh`, `run_gas.jl`)
Defaults as requested (GAS_LEVELSTEP = 1, :full_f32, no T_CMB floor, XH2_0 = 5e-7, Jeans 32 in the region, GAS_TGTR pinning). Runs `n1f` (z 200 -> 20), restarts `n1g`, `n1h` (-> n_H = 1e6); `n1i` re-runs z 200 -> 21.6 for the z = 40/30/25/22 snapshots.
**Finding: the first Jeans-unstable core is not in the big halo but in a progenitor minihalo of it.** With TGTR = 0.4 R_L the run missed it (`OTHER dense object` n_H = 785 at z = 20, 25 ckpc/h from the Lagrangian-patch centre); restarting from the z = 20 checkpoint with TGTR = 1.0 R_L followed it:
| z | n_H,max | T [K] | x_H2 | x_HD |
|---|---|---|---|---|
| 19.994 | 9.2e2 | 119 | 1.4e-3 | 5.1e-6 |
| 19.954 | 1.8e4 | 304 | 1.4e-3 | 4.2e-7 |
| 19.931 | 1.6e5 | 357 | 1.7e-3 | 2.6e-7 |
| 19.918 | **1.07e6** | 605 | 1.9e-3 | 2.3e-7 |
Host at n_H = 1e6: M200m = 1.9e6 Msun/h (2.8e6 Msun), R200m 2.99 ckpc/h, N200 = 24 017 all tier 0 (no coarse particles: uncontaminated; no WARNING; next-densest object n_H = 9 at >45 ckpc/h). Its Lagrangian centre is 60 ckpc/h from that of the big halo (whose members extend to 143), so it is a progenitor. DM core rho10 = 8.7. M200m(z): R200m 0.9 (z = 25), 1.9 (22), 3.0 (20) ckpc/h.
Clump vs Bonnor-Ebert at n_H = 1e6: rho > 0.1 rho_max: M_gas 1.56e3 Msun, <T> 336 K, M_BE 243 Msun (M/M_BE = 6.4, unstable); n_H > 1e3 contour: 2.4e4 Msun vs M_BE 176 Msun. Gas peak 4.9 ckpc/h from the DM centre (1.6 R200). Jeans contour at n_H,ff = 2.1e4: M(>) 1.7e3 vs M_J 1.3e3 Msun. min lamJ/dx at the core (cap level) 24-60 (>= 32 held until n_H ~ 4e5, 24 at 6.4e5); the any-level minimum of ~2.8 belongs to leaf cells inside the target sphere (57 ckpc/h) but outside the Jeans region (45) (cosmetic, not core).
Cost: hydro 0.9 s/step (z > 30), 3-10 s/step (z 26-20), 5-6 s/step in the collapse (84 k blocks, 41.6 GiB). Total GPU lock time ~4 GPU-h including ~1.5 h of aborted/test starts (B = 16 layout failure, NREF = 8 memory, JRAD/TGTR fixes) -- within the 6 h budget.
Host diagnostics made cheap in `run_gas.jl`: leaf count/mass of `gas_diag` on the device and block prefilter (`dense_slots`: only blocks above the Jeans floor go to the host; mass budget bit-identical to the host loop), limiter via `dense_cells` only (gather of candidate blocks), probe reuses the limiter result, heavy extras (core_conc, gas_profile, ...) every `GAS_DIAGX`-th print (5-25), timers printed as `HOSTDIAG`. Periodic diagnostics: 40 s -> ~0 s (gas_diag), 100 s -> 100 s / 25 prints (profile). Remaining: in the collapse the limiter's per-cell host loop over the ~5 M dense cells costs ~12 s/step (2x hydro); a device kernel would remove it. The regrid every step (GAS_REGRID = 1) is the other ~10 s/step.

## 5. Outputs (`deepzoom/gas/deep/n1/out/`)
`n1_z19.92_nH1e6_zoom{1_20kpch,2_2kpch,3_0.2kpch}.jpg` (per-zoom log n_H ranges -3..3.5 / -1.5..5.5 / 0..6, centred on the densest cell), `n1_phase_track.jpg` (n_H,max vs T, x_H2, x_HD with the one-zone track; n_H > 900 only), `n1_profiles_vs_z.jpg` (DM + gas profiles about the followed minihalo, z = 40 ... 19.92), `n1_timeseries.jpg` (n_H, T, lamJ/dx, rho10, s/step, dlna; sparse before z = 20 because of the diagnostic cadence). Logs `n1f/g/h/i.out`, `out/n1_all.out`.

## 6. Caveats
* The big halo itself was not followed past z = 19.9 (stop at the first n_H = 1e6); a continuation to its own collapse (z ~ 11.5) would be ~700 steps at 20-30 s (4-6 GPU-h with the present host loops) -- over budget.
* DM resolution 118 Msun/particle (level 24), not 14.8 Msun; the gas resolution is the AMR one (0.24 pc/h finest cell) as before.
* NREF = 32 and B = 8 differ from the t5/t6 defaults for memory reasons (section 2).
* The pre-z = 20 part used TGTR = 0.4 (diagnostics/limiter only; the trajectory is the same until the limiter becomes active at n_H > 1e3 > z = 20, where the restart changed TGTR).

## 5. Is the core refinement-limited? (n1 level maps, `n1_levels.jl`, rerun `n1k`)

At n_H = 1.07e6 (n1h) the core (cell level 17 = `Lcap`, dx 0.238 pc/h) is **cap-limited**: 6668 cells within 10 λ_J have λ_J/dx < 32, all at level 17 (min 21.1, run-time 24.5 at 6.4e5); no cell below the cap violates the criterion. Region boundaries are not the cause: the core is 24.8 ckpc/h from the Jeans-region / target-sphere centre (edges 20.2 and 32.7 ckpc/h away; R = 45 and 57.5), 117.6 from the tier-0 envelope edge. The blocky pixels in the 0.2 ckpc/h slice are level 13-16 cells of the filament around a tiny level-17 pocket (the criterion is satisfied there, λ_J/dx 33-41). The cap first binds at n_H ~ 3.5e5 (λ_J/dx = 32); at 1e5 / 1e4 only 14 / 8 level-15/16 cells within 10 λ_J are under-resolved (regrid cadence lag, inside the region).
Fix: `GAS_NDYN=13` (cap 18) from `n1g/ckpt_s274` (n_H ~ 5e4; identical state, level 17 empty there) with `ldm = min(lmax, particle_lmax)` in `run_gas.jl` (level 18 exceeds the 21-bit particle-lookup key at 112/B8; it injects the parent dm). Result `n1k` (336 steps, 28 min): min λ_J/dx at the cap 42.5, no deficit cells at n_H = 1.31e6 (peak T 664 K, x_H2 1.82e-3; n1h at 1.07e6: 605 K, 1.87e-3; clump B M/M_BE 143 vs 134). Figures: `deepzoom/gas/deep/n1/out/levels/`.
