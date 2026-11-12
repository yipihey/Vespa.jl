# P10 step 3b: targets.h5 for chosen FoF ranks (from halos_z20.h5) and r_tau(tau, z_end) from the exact top-hat mean of the linear field (D = 1 delta file) about the Lagrangian centre.
#   delta_bar(<r) = mean of delta over the lattice cells whose centres lie within r of q_c (radial bins of 0.5 cell, cumulative); r_tau = first downward crossing of D(z) delta_bar = tau beyond 0.5 R_L.
# usage: julia -t 16 --project=lib/ZoomLPT/scripts/p10 select10.jl rank1 rank2 ...
using HDF5, Printf, Statistics, ZoomLPT
include(joinpath(@__DIR__, "common10.jl")); include(joinpath(@__DIR__, "..", "t4", "metrics.jl"))
ranks = parse.(Int, ARGS)
const TAUS = [0.4, 0.5, 0.6]
const ZENDS = [30.0, 25.0, 20.0]
MP_MSUN = MP_HMSUN / HLITTLE
δ = h5open(f -> read(f["delta"]), joinpath(WL, "delta_P10_N1024.h5"), "r")
hf = h5open(joinpath(WL, "halos_z20.h5"), "r")
function rprofile(δ, qc, rmax_cells)
    c0 = ntuple(c -> floor(Int, qc[c] / H_MESH), 3); m = ceil(Int, rmax_cells) + 2
    nb = ceil(Int, 2rmax_cells) + 4
    sum_ = zeros(nb); cnt = zeros(Int, nb)
    for dk in -m:m, dj in -m:m, di in -m:m
        d2 = 0.0
        ci = (c0[1] + di, c0[2] + dj, c0[3] + dk)
        for c in 1:3
            d = (ci[c] + 0.5) * H_MESH - qc[c]; d2 += d * d
        end
        r = sqrt(d2) / H_MESH
        r < rmax_cells + 1 || continue
        b = floor(Int, 2r) + 1
        b <= nb || continue
        sum_[b] += δ[mod(ci[1], NP)+1, mod(ci[2], NP)+1, mod(ci[3], NP)+1]; cnt[b] += 1
    end
    cs = cumsum(sum_) ./ max.(cumsum(cnt), 1)
    return (0.5:0.5:0.5nb) .* 1.0, cs                     # bin upper edges in cells, delta_bar(<r)
end
function crossing(r, y, tau; rstart)
    i0 = findfirst(>=(rstart), r)
    for i in i0:length(r)-1
        y[i] >= tau && y[i+1] < tau && return r[i] + (y[i] - tau) / (y[i] - y[i+1]) * (r[i+1] - r[i])
    end
    return NaN
end
Dz = Dict(z => ZoomLPT.growth_D(1 / (1 + z); Ωm = OMEGA_M) for z in ZENDS)
h5open(joinpath(WL, "targets.h5"), "w") do th
    a = attrs(th); a["L"] = L_BOX; a["N"] = NP; a["h_mesh"] = H_MESH; a["particle_mass_Msun"] = MP_MSUN; a["Omega_m"] = OMEGA_M; a["fof_b"] = 0.2
    open(joinpath(WL, "rtau.csv"), "w") do io
        println(io, "target,rank,Np,M_Msun,R_L_cells,z_end,tau,r_tau_cells,r_tau_over_RL,R_T_cells,R_S_cells,RS_over_N")
        for rk in ranks
            ids = Int.(read(hf[@sprintf("ids/%03d", rk)])); np = length(ids); qc = read(hf["q_c"])[:, rk]
            name = @sprintf("T%03d", rk)
            RL = (3np / 4π)^(1 / 3)
            r, δb = rprofile(δ, qc, 400.0)
            g = create_group(th, name)
            g["ids"] = Int32.(ids); g["q_c"] = qc; g["profile_r_cells"] = collect(r); g["profile_dbar_D1"] = δb
            ga = attrs(g); ga["Np"] = np; ga["M_Msun"] = np * MP_MSUN; ga["R_L_vol_cells"] = RL; ga["R_L_vol"] = RL * H_MESH; ga["rank_in_fof"] = rk
            @printf "%s: Np=%d M=%.3e Msun  R_L=%.2f cells; D(20)*dbar at R_L,2,3,4,6,10 R_L: %s\n" name np np * MP_MSUN RL join([@sprintf("%.3f", Dz[20.0] * δb[clamp(round(Int, 2m * RL), 1, length(δb))]) for m in (1, 2, 3, 4, 6, 10)], " ")
            for z in ZENDS, τ in TAUS
                rt = crossing(collect(r), Dz[z] .* δb, τ; rstart = 0.5RL)
                RS = 1.64rt
                @printf io "%s,%d,%d,%.4g,%.2f,%.0f,%.1f,%.2f,%.3f,%.2f,%.2f,%.3f\n" name rk np np * MP_MSUN RL z τ rt rt / RL rt RS RS / NP
                τ == 0.4 && @printf "   z_end=%.0f tau=0.4: r_tau = %.1f cells = %.2f R_L; R_S = %.1f cells (%.3f N)\n" z rt rt / RL RS RS / NP
            end
        end
    end
end
say("DONE")
