# P9 step 6: many-level layout of the P8 microhalo target (no run): tiers, particles, MUSIC levels/padding, R_T = r_tau(z_end).
#   julia --project=<snap>/lib/ZoomLPT/scripts/gpu_gen lib/ZoomLPT/scripts/p9/microhalo_layout.jl
using ZoomLPT, Printf
const ZL = ZoomLPT
L = 1024.0; RL = 1.2e-6; LMIN = parse(Int, get(ENV, "P9_LEVELMIN", "8"))   # levelmin 7 fails the MUSIC half-box rule for 13 tiers at 60 cells/tier (see the report)
function show(nm; Rf, RT, per_RL = 20, kw...)
    lay = ZL.many_level_layout(; R_f = Rf, R_T = RT, dx_f = RL / per_RL, L, R_L = RL, levelmin = LMIN, kw...)
    @printf("\n== %s: R_f = %.2f R_L, R_T = %.0f R_L (%.3e h^-1Mpc), dx_f = L/2^%d = %.3e (%.1f cells/R_L), %d tiers, growth %.3f\n", nm, Rf / RL, RT / RL, RT, lay.lmax, lay.dx_f, RL / lay.dx_f, lay.J, lay.growth)
    println("tier level  d[R_L]  mass x   r_in[R_L]  r_out[R_L]   particles   eps[R_L]   MUSIC cells   used/G")
    for t in lay.tiers
        @printf("%3d  %4d  %7.4f  %.1e  %9.1f  %9.1f  %10.3e  %8.4f  %10.3e  %.2f\n", t.j, t.level, t.d / RL, t.mass_ratio, t.r_in / RL, t.r_out / RL, t.n_part, t.eps / RL, t.n_cells_music, t.used)
    end
    @printf("total particles %.3e (all-fine would be %.3e: saving %.2e); MUSIC padding %d, E_f = %.2f R_L, ref_extent %.3e, MUSIC cells (all levels) %.3e, lowest tier level %d, mass ratio fine:coarsest 8^%d\n",
            lay.n_total, lay.n_allfine, lay.saving, lay.padding, lay.E_f / RL, lay.ref_extent, lay.n_cells_music_total, lay.lowest_tier_level, lay.J - 1)
    return lay
end
RT30 = 1.0e4 * RL
show("P8 target, doubling tiers, R_f = 3 R_L, R_T = r_tau(z=30)"; Rf = 3RL, RT = RT30)
show("equal-count tiers (N_tier = fine count)"; Rf = 3RL, RT = RT30, mode = :equal_count)
show("R_f = 3 R_L, z_end = 45 (r_tau = 6.5e3 R_L)"; Rf = 3RL, RT = 6.5e3 * RL)
show("R_f = 3 R_L, z_end = 60 (r_tau = 2.5e3 R_L)"; Rf = 3RL, RT = 2.5e3 * RL)
try; show("R_f = 5 R_L (more conservative fine region), R_T = r_tau(30)"; Rf = 5RL, RT = RT30); catch e; println("\n== R_f = 5 R_L, R_T = r_tau(30): ", sprint(showerror, e)); end
