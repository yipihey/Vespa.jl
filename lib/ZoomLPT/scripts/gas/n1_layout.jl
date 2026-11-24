# n1_layout.jl: layout + IC-plan estimate for the neighbour-halo zoom (CPU).  usage: julia --project=../p10 n1_layout.jl LEV RF_MPC RL_MPC RT_MPC [NT]
using ZoomLPT, Printf
const ZL = ZoomLPT
LEV = parse(Int, ARGS[1]); Rf = parse(Float64, ARGS[2]); RL = parse(Float64, ARGS[3]); RT = parse(Float64, ARGS[4]); L = 16384.0 * 0 + 3.5
L = 16384.0
h = 0.6766; rho = 0.3084961 * 2.775366e11
for J in (isempty(ARGS[5:end]) ? (LEV-20, LEV-19, LEV-18) : (parse(Int, ARGS[5]),))
    try
        lay = ZL.many_level_layout(; R_f = Rf, R_T = RT, dx_f = L / 2.0^LEV, L, R_L = RL, levelmin = 9, w_factor = 0.64, n_tiers = J)
        @printf("LEV %d J %d lmax %d R_f %.4f = %.2f R_L  total %.3e part (tier0 %.3e)  m_p %.2f Msun  h_top %.2f kpc/h NB %d L_dom %.3f pad %d r_out %s\n", LEV, J, lay.lmax, Rf, Rf / RL, lay.n_total, lay.tiers[1].n_part, rho * (L / 2.0^LEV)^3 / h, lay.h_top * 1e3, lay.NB, lay.L_dom, lay.padding, string(round.([t.r_out for t in lay.tiers], digits = 3)))
        try
            pl = ZL.ic_plan(lay; noise_gen = :gpu)
            println("   ic_plan ok=", pl.ok, " peak host GB ", round(pl.host_peak / 1e9, digits = 1), " wall(s) ", round(pl.wall_total, digits = 0))
        catch e; println("   ic_plan: ", first(split(sprint(showerror, e), '\n'))); end
    catch e
        @printf("LEV %d J %d: %s\n", LEV, J, first(split(sprint(showerror, e), '\n')))
    end
end
