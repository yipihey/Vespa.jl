# P14 part C: layout/memory/cost options for the level-26 (1.85 Msun) run of the P13c target (CPU only; hard rules enforced by many_level_layout).
#   julia --project=../p10 layout26.jl
using ZoomLPT, Printf, TOML
const ZL = ZoomLPT
include(joinpath(@__DIR__, "..", "p13b", "common13.jl"))
OUT = "/zpool/nvme/data/tabel_scratch/deepzoom/p13c"; tg = TOML.parsefile(joinpath(OUT, "target13c.toml"))
RL = tg["R_L_of_M_hMpc"]; L = BOX13; RT = 27.6 * RL
Rf0 = 0.04544510674286004
@printf("R_L = %.3f kpc/h, R_T = %.1f kpc/h, P13c R_f = %.2f kpc/h = %.2f R_L ; hard rule R_f >= 2.6 R_L = %.2f kpc/h ; the R_200 members' Lagrangian region reaches 25.2 kpc/h (P13c)\n", RL * 1e3, RT * 1e3, Rf0 * 1e3, Rf0 / RL, 2.6RL * 1e3)
for (lev, Rf, lab) in ((25, Rf0, "P13c (level 25)"), (26, Rf0, "level 26, same R_f"), (26, 2.6RL * 1.0001, "level 26, R_f = 2.6 R_L (smallest allowed)"), (26, 0.0303, "level 26, R_f = 30.3 kpc/h (REFUSED by the 2.6 R_L rule, for reference)"))
    for J in (5, 6, 7)
        try
            lay = ZL.many_level_layout(; R_f = Rf, R_T = RT, dx_f = L / 2.0^lev, L, R_L = RL, levelmin = 9, w_factor = 0.64, n_tiers = J)
            @printf("%-60s J=%d lmax %d levels %d..%d particles %.3e (m_p %.2f Msun)  h_top %.3f kpc/h  NB %d  L_dom %.3f  tiers n = %s\n", lab, J, lay.lmax, lay.lowest_tier_level, lay.lmax, lay.n_total, RHO_M * lay.dx_f^3 / H13, lay.h_top * 1e3, lay.NB, lay.L_dom,
                    string([round(t.n_part / 1e6, digits = 2) for t in lay.tiers]))
        catch e
            @printf("%-60s J=%d: %s\n", lab, J, first(split(sprint(showerror, e), '\n')))
        end
    end
end
