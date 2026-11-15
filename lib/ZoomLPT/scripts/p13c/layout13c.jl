# P13c task 2: layout options for the chosen target (hard rules enforced by many_level_layout; reports tiers, particles, levels, padding, NB, memory).
#   julia --project=lib/ZoomLPT/scripts/p10 layout13c.jl [R_T_RL=28]
using ZoomLPT, Printf, TOML
const ZL = ZoomLPT
include(joinpath(@__DIR__, "..", "p13b", "common13.jl"))
OUT = "/zpool/nvme/data/tabel_scratch/deepzoom/p13c"; tg = TOML.parsefile(joinpath(OUT, "target13c.toml")); inf = TOML.parsefile(joinpath(OUT, "infall13c.toml"))
RL = tg["R_L_of_M_hMpc"]; p99 = inf["p99"]; Rf = 1.2 * max(3RL, p99); RTrl = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 28.0; RT = RTrl * RL; L = BOX13
@printf("R_L = %.3f kpc/h, 3 R_L = %.2f, p99 predicted |q| = %.2f -> R_f = 1.2 max = %.2f kpc/h = %.2f R_L ; design R_T = %.1f R_L = %.1f kpc/h\n", RL * 1e3, 3RL * 1e3, p99 * 1e3, Rf * 1e3, Rf / RL, RTrl, RT * 1e3)
for J in (3, 4, 5, 6)
    try
        lay = ZL.many_level_layout(; R_f = Rf, R_T = RT, dx_f = L / 2.0^25, L, R_L = RL, levelmin = 9, w_factor = 0.64, n_tiers = J)
        @printf("J=%d  growth %.3f  lmax %d  levels %d..%d  particles %.3e (all-fine %.2e, saving x%.0f)  h_top %.3f kpc/h = %.2f R_L  NB %d (L_dom %.3f Mpc/h)  padding %d  R_S %.1f kpc  MUSIC cells %.2e\n",
                J, lay.growth, lay.lmax, lay.lowest_tier_level, lay.lmax, lay.n_total, lay.n_allfine, lay.saving, lay.h_top * 1e3, lay.h_top / RL, lay.NB, lay.L_dom, lay.padding, lay.R_S * 1e3, lay.n_cells_music_total)
        for t in lay.tiers; @printf("     tier %d level %d d %.3f kpc/h m_p %.1f Msun  r %.1f-%.1f kpc/h (%.2f-%.2f R_L; shell %.1f kpc = %.0f fine cells)  n %.3e\n", t.j, t.level, t.d * 1e3, RHO_M * t.d^3 / H13, t.r_in * 1e3, t.r_out * 1e3, t.r_in / RL, t.r_out / RL, (t.r_out - t.r_in) * 1e3, (t.r_out - t.r_in) / lay.dx_f, t.n_part); end
        @printf("     GPU memory estimate (P12 scaling 3.2 GiB + 0.46 GiB/1e6) %.1f GiB\n", 3.2 + 0.46 * lay.n_total / 1e6)
    catch e
        println("J=$J: ", sprint(showerror, e)[1:min(end, 400)])
    end
end
