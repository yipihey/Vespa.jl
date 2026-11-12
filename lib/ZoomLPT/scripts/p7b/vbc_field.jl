# v_bc field of a periodic MUSIC unigrid run B (DM_rho = t_c, BA_rho = t_b): v = (c/h) psi[t_b - t_c], psi_k = i k F_k / k^2.   Also CLASS expectations.
include(joinpath(@__DIR__, "common.jl"))
using FFTW
FFTW.set_num_threads(8)

"Velocity field (3 arrays, km/s) of the difference of the two species fields Fa - Fb in a periodic cube of side L (Mpc/h)."
function vel_from_fields(Fa::Array{<:Real,3}, Fb::Array{<:Real,3}, L)
    n = size(Fa, 1); D = Float64.(Fa) .- Float64.(Fb); Dk = fft(D); D = nothing
    kf = 2π / L; kg = [i <= n ÷ 2 ? i : i - n for i in 0:n-1] .* kf
    out = ntuple(_ -> Array{Float32}(undef, n, n, n), 3)
    tmp = similar(Dk)
    for comp in 1:3
        Threads.@threads for c in CartesianIndices(Dk)
            kv = (kg[c[1]], kg[c[2]], kg[c[3]]); k2 = kv[1]^2 + kv[2]^2 + kv[3]^2
            tmp[c] = k2 == 0 ? 0im : im * kv[comp] / k2 * Dk[c]
        end
        out[comp] .= Float32.(real(ifft(tmp)) .* (CLIGHT / COSMO.h))
    end
    out
end

"Expected <v^2> (3D, km/s^2) for the species-difference field `t` (vector over cl.k) on the periodic lattice of an n^3 grid in a box L: discrete mode sum, and its cosmic variance."
function expected_v2(cl, tdiff, L, n)
    kf = 2π / L; kg = [i <= n ÷ 2 ? i : i - n for i in 0:n-1]; V = L^3
    s = 0.0; s2 = 0.0
    for i in eachindex(kg), j in eachindex(kg), l in eachindex(kg)
        m2 = kg[i]^2 + kg[j]^2 + kg[l]^2; m2 == 0 && continue
        k = kf * sqrt(m2); k > cl.k[end] && continue
        t = interp_log(cl.k, tdiff, max(k, cl.k[1]))
        Pv = (CLIGHT / COSMO.h)^2 * 2π^2 * PR(k) * t^2 / k^3 / k^2
        s += Pv / V; s2 += (Pv / V)^2
    end
    (; mean=s, var=2 * s2)        # var(sigma^2) for Gaussian modes: 2 sum_all (P_v/V)^2
end

"Infinite-volume sigma^2 (km/s)^2 from k_lo to k_hi [h/Mpc]."
function sigma2_cont(cl, tdiff; k_lo=0.0, k_hi=Inf)
    m = (cl.k .>= k_lo) .& (cl.k .<= k_hi); k = cl.k[m]; kM = k .* COSMO.h
    f = [PR(kk) * (CLIGHT * t / (COSMO.h * kk))^2 for (kk, t) in zip(k, tdiff[m])]   # dimensionless-P_R * (c theta/k_Mpc)^2 ; k_Mpc = h k_h
    f = [PR(kk) * (CLIGHT * t / (h_ * kk))^2 for (kk, t, h_) in zip(k, tdiff[m], fill(COSMO.h, length(k)))]
    sum(0.5 * (f[i] + f[i+1]) * log(k[i+1] / k[i]) for i in 1:length(k)-1)
end
