# P15 part 2: tier layouts for a slightly larger refinement region of the P13c/P14 target (CPU only; the hard rules of ADR-0008 are enforced by many_level_layout
# (shell width >= (2B+1) cells, coarse-tile check, Phi_ext validity) and re-checked below; marg_fac = 3, R_f >= 2.6 R_L).
#   julia --project=../p10 layout15.jl
using ZoomLPT, Printf, TOML
const ZL = ZoomLPT
include(joinpath(@__DIR__, "..", "p13b", "common13.jl"))
OUT = "/zpool/nvme/data/tabel_scratch/deepzoom/p13c"; tg = TOML.parsefile(joinpath(OUT, "target13c.toml"))
RL = tg["R_L_of_M_hMpc"]; L = BOX13; RT = 0.3484124850285937            # P13c/P14 R_T = 27.6 R_L
Rf0 = 0.04544510674286004
@printf("R_L = %.4f kpc/h, R_T = %.2f kpc/h = %.2f R_L, P13c/P14 R_f = %.2f kpc/h = %.3f R_L\n", RL * 1e3, RT * 1e3, RT / RL, Rf0 * 1e3, Rf0 / RL)
for fac in (1.0, 1.15, 1.25, 1.3, 1.35, 1.4, 1.5)
    Rf = fac * Rf0
    for J in (5, 6, 7)
        try
            lay = ZL.many_level_layout(; R_f = Rf, R_T = RT, dx_f = L / 2.0^25, L, R_L = RL, levelmin = 9, w_factor = 0.64, n_tiers = J)
            sh = ZL.tier_shell_check(; r_out = [t.r_out for t in lay.tiers], dx_f = lay.dx_f, B = 8)
            ct = ZL.coarse_tile_check(; R_f = Rf, h_top = lay.h_top, B = 8, R_S = lay.R_S, t = 4lay.h_top, nbuf = 1)
            ev = ZL.ext_validity_check(; h_top = lay.h_top, R_S = lay.R_S, t = 4lay.h_top, n_amr = J - 1)
            @printf("x%.2f R_f %.2f kpc/h = %.2f R_L  J=%d  particles %.3e (tier-0 %.2e)  h_top %.3f kpc/h NB %d L_dom %.3f  r_out/R_L %s  tiers n %s  rules OK (shell, tile, ext)\n", fac, Rf * 1e3, Rf / RL, J, lay.n_total, lay.tiers[1].n_part, lay.h_top * 1e3, lay.NB, lay.L_dom,
                    string([round(t.r_out / RL, digits = 1) for t in lay.tiers]), string([round(t.n_part / 1e6, digits = 2) for t in lay.tiers]))
        catch e
            @printf("x%.2f R_f %.2f kpc/h J=%d: %s\n", fac, Rf * 1e3, J, first(split(sprint(showerror, e), '\n')))
        end
    end
end
