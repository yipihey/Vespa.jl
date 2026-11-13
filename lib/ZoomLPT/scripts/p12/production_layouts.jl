# Many-level layouts for candidate production fine regions: for each enclosing-sphere radius R_e [R_L] and each requested resolution n [particles per R_L] return the power-of-two lattice actually used,
# the tier-1.. particle counts (tier 0 replaced by the region's own volume in the Python post-processing), feasibility (MUSIC half-box padding rule, Phi_ext/tile rules) and the smallest feasible levelmin.
#   julia --project=../p10 production_layouts.jl <R_T in R_L> <out.csv> R_e1 R_e2 ...
using ZoomLPT, Printf
const ZL = ZoomLPT
RL = 1.2e-6; L = 1024.0; RT = parse(Float64, ARGS[1]) * RL
open(ARGS[2], "w") do io
    println(io, "R_e_RL,n_req,lmax,n_act_per_RL,levelmin,n_tiers,ok,N_sphere_tier0,N_outer_tiers,N_total_sphere,padding,NB,h_top_RL,msg")
    for Re in parse.(Float64, ARGS[3:end]), n in (2, 4, 8, 20)
        done = false
        for lm in (9, 10, 11), nt in -4:4
            done && break
            try
                J0 = ceil(Int, log2(RT / (Re * RL))) + 1 + nt
                lay = ZL.many_level_layout(; R_f=Re * RL, R_T=RT, dx_f=RL / n, L, R_L=RL, levelmin=lm, n_tiers=J0)
                outer = sum(t.n_part for t in lay.tiers[2:end])
                @printf(io, "%.1f,%d,%d,%.3f,%d,%d,true,%.4e,%.4e,%.4e,%d,%d,%.1f,\n", Re, n, lay.lmax, RL / lay.dx_f, lm, lay.J, lay.tiers[1].n_part, outer, lay.n_total, lay.padding, lay.NB, lay.h_top / RL)
                global done = true
            catch e
                (lm == 11 && nt == 4) && @printf(io, "%.1f,%d,,,,,false,,,,,,,%s\n", Re, n, replace(first(sprint(showerror, e), 120), "," => ";"))
            end
        end
    end
end
