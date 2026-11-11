# WP-L step 4a: top-hat-smoothed linear overdensity D(z=20) * dbar_lin(<r) about q_c of each target (exact spectral evaluation, env2.jl),
# and the first-crossing radii r_tau for tau in {0.4, 0.5, 0.6, 0.7}.   usage: julia -t 8 --project=lib/ZoomLPT/scripts/t4 env_t4.jl
using ZoomLPT, HDF5, FFTW, Printf, Statistics, LinearAlgebra
include(joinpath(@__DIR__, "common.jl")); include(joinpath(@__DIR__, "env.jl")); include(joinpath(@__DIR__, "env2.jl"))
LinearAlgebra.BLAS.set_num_threads(8)
const TAUS = [0.4, 0.5, 0.6, 0.7]
Dz20 = ZoomLPT.growth_D(1 / 21; Ωm = OMEGA_M)
δ = h5open(f -> read(f["delta"]), joinpath(WL, "delta_L1_N512.h5"), "r")
F = rfft(δ)
tg = h5open(joinpath(WL, "targets.h5"), "r"); names = sort(collect(keys(tg)))
qc = hcat([read(tg[n]["q_c"]) for n in names]...)
# delta is cell-centred: delta[i] = delta_phys((i-1/2)h) while rfft assumes (i-1)h  ->  evaluate at q - h/2
qeval = qc .- 0.5 * H_MESH
radii = exp.(range(log(0.003), log(0.49), length = 160))
t = @elapsed S, _ = points_filtered2(F, NP, L_BOX, qeval, radii; tensor = false)
@printf "environment: %.0f s;  D(z=20) = %.7f\n" t Dz20
prof = Dz20 .* S                                   # nt x nr
function crossing(r, y, tau; rstart)
    i0 = findfirst(>=(rstart), r)
    for i in i0:length(r)-1
        if y[i] >= tau && y[i+1] < tau
            f = (y[i] - tau) / (y[i] - y[i+1]); return exp(log(r[i]) + f * (log(r[i+1]) - log(r[i])))
        end
    end
    return NaN
end
profat(r, y, rr) = rr < r[1] || rr > r[end] ? NaN : (i = searchsortedlast(r, rr); i >= length(r) ? y[end] : y[i] + (y[i+1] - y[i]) * (log(rr) - log(r[i])) / (log(r[i+1]) - log(r[i])))
h5open(joinpath(WL, "env_t4.h5"), "w") do f
    f["radii"] = radii; f["S_D1"] = S; f["Dz20"] = Dz20; f["q_c"] = qc; f["names"] = names
    attrs(f)["note"] = "S_D1 = top-hat dbar_lin(<r) at D=1, evaluated at q_c - h/2 (cell-centred delta); multiply by D(z=20)"
end
open(joinpath(WL, "rtau.csv"), "w") do io
    println(io, "target,Np,M_Msun,R_L_vol,R_L_90,tau,r_tau,r_tau_over_RLvol,r_tau_over_RL90,R_S,R_S_plus_t2,RS_t2_over_L,flag_RS_gt_0.35L")
    for (it, n) in enumerate(names)
        g = tg[n]; ga = attrs(g); RLv = ga["R_L_vol"]; RL9 = ga["R_L_90"]; Np = ga["Np"]; M = ga["M_Msun"]
        y = prof[it, :]
        @printf "%s Np=%d M=%.3e R_L=%.5f/%.5f  D*dbar(<r) at R_L, 2,5,10,20,50 R_L: %s\n" n Np M RLv RL9 join([@sprintf("%.3f", profat(radii, y, m * RLv)) for m in (1, 2, 5, 10, 20, 50)], " ")
        for τ in TAUS
            rt = crossing(radii, y, τ; rstart = 0.5 * RLv)
            RS = 1.64 * rt; tt = 4H_MESH
            @printf io "%s,%d,%.4g,%.6g,%.6g,%.1f,%.6g,%.4f,%.4f,%.6g,%.6g,%.4f,%d\n" n Np M RLv RL9 τ rt rt / RLv rt / RL9 RS RS + tt / 2 (RS + tt / 2) / L_BOX (RS + tt / 2) > 0.35 * L_BOX
            @printf "   tau=%.1f  r_tau = %.5f h^-1Mpc = %.2f R_L(vol) = %.2f R_L(90);  R_S = %.4f, (R_S+t/2)/L = %.3f %s\n" τ rt rt / RLv rt / RL9 RS (RS + tt / 2) / L_BOX ((RS + tt / 2) > 0.35 * L_BOX ? "  FLAG > 0.35 L" : "")
        end
    end
end
