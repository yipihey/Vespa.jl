# P18: candidate tier layouts at level 28 (ZoomLPT.many_level_layout with all its hard rules) -> TOML for layout18.jl
#   julia --project=../p10 mklay18.jl <n_tiers> <R_T [h^-1Mpc]> <out.toml> [levelmin=10]
using ZoomLPT, TOML, Printf; const ZL = ZoomLPT
J = parse(Int, ARGS[1]); RT = parse(Float64, ARGS[2]); lmin = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 10
L = 16384.0; RL = 0.012623640761905568; Rf = 0.0328247
lay = ZL.many_level_layout(; R_f = Rf, R_T = RT, dx_f = L / 2.0^28, L, R_L = RL, levelmin = lmin, w_factor = 0.64, n_tiers = J)
@printf("J=%d: h_top %.4f kpc/h NB %d L_dom %.3f R_S %.4f padding %d 2G[2] %.0f (L/2 %.0f) R_union_min %.4f R_valid %.4f growth %.3f n_total %.4e\n", J, lay.h_top*1e3, lay.NB, lay.L_dom, lay.R_S, lay.padding, 2lay.G[2], L/2, lay.R_union_min, lay.R_valid, lay.growth, lay.n_total)
println("r_out ", [t.r_out for t in lay.tiers]); println("n_part ", round.(Int, [t.n_part for t in lay.tiers]))
cr = ZL.coarse_tile_check(; R_f = Rf, h_top = lay.h_top, B = 8, R_S = lay.R_S, t = 4lay.h_top, nbuf = 1); println("coarse_tile_check ", cr)
open(ARGS[3], "w") do io; TOML.print(io, Dict("r_out" => [t.r_out for t in lay.tiers], "d" => [t.d for t in lay.tiers], "h_top" => lay.h_top, "NB" => lay.NB, "lstat_max" => round(Int, log2(lay.h_top / 1.220703125e-4)))); end
