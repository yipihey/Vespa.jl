# P16: level-26 (and level-25 companion) layout at the smallest allowed fine region R_f = 2.6 R_L (CPU only; hard rules enforced by many_level_layout and re-checked here).
#   P16_LEVEL=26|25 julia --project=../p10 layout16.jl
using ZoomLPT, Printf, TOML
const ZL = ZoomLPT
include(joinpath(@__DIR__, "..", "p13b", "common13.jl"))
OUT = "/zpool/nvme/data/tabel_scratch/deepzoom/p13c"; tg = TOML.parsefile(joinpath(OUT, "target13c.toml"))
RL = tg["R_L_of_M_hMpc"]; L = BOX13; RT = 0.3484124850285937            # P13c/P15 R_T = 27.6 R_L
@printf("R_L = %.5f kpc/h, R_T = %.3f kpc/h = %.2f R_L ; 2.6 R_L = %.4f kpc/h\n", RL * 1e3, RT * 1e3, RT / RL, 2.6RL * 1e3)
LEV = parse(Int, get(ENV, "P16_LEVEL", "26")); println("particle level ", LEV)
for fac in (1.0, 1.0001, 1.001), J in (LEV - 21, LEV - 20, LEV - 19)
    Rf = 2.6RL * fac
    try
        lay = ZL.many_level_layout(; R_f = Rf, R_T = RT, dx_f = L / 2.0^LEV, L, R_L = RL, levelmin = 9, w_factor = 0.64, n_tiers = J)
        sh = ZL.tier_shell_check(; r_out = [t.r_out for t in lay.tiers], dx_f = lay.dx_f, B = 8)
        ct = ZL.coarse_tile_check(; R_f = Rf, h_top = lay.h_top, B = 8, R_S = lay.R_S, t = 4lay.h_top, nbuf = 1)
        ev = ZL.ext_validity_check(; h_top = lay.h_top, R_S = lay.R_S, t = 4lay.h_top, n_amr = J - 1)
        @printf("fac %.4f R_f %.4f kpc/h = %.4f R_L J=%d levels %d..%d particles %.4e (tier0 %.3e) m_p %.3f Msun h_top %.3f kpc/h NB %d L_dom %.3f padding %d ; r_out/R_L %s ; tiers n/1e6 %s ; MUSIC cells/1e6 %s\n",
                fac, Rf * 1e3, Rf / RL, J, lay.lmax, lay.lowest_tier_level, lay.n_total, lay.tiers[1].n_part, RHO_M * lay.dx_f^3 / H13, lay.h_top * 1e3, lay.NB, lay.L_dom, lay.padding,
                string([round(t.r_out / RL, digits = 2) for t in lay.tiers]), string([round(t.n_part / 1e6, digits = 2) for t in lay.tiers]), string([round(t.n_cells_music / 1e6, digits = 1) for t in lay.tiers]))
        @printf("    rules OK: shell min width %.1f cells (need %d), coarse tile, ext validity R_union %.3f / R_valid %.3f\n", sh.min_width / lay.dx_f, 17, ev.R_union, ev.R_valid)
    catch e
        @printf("fac %.4f J=%d: %s\n", fac, J, first(split(sprint(showerror, e), '\n')))
    end
end
