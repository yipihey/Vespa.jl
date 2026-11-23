# halo_gasfrac.jl <snap.jls> : gas mass and gas fraction inside R200m of the target halo (same P16 finder as c9d_slices.jl), + tier-0 region / contamination.  julia --project=../p10
using Serialization, LinearAlgebra, Printf
snap = deserialize(ARGS[1]); L = snap.L; px, py, pz, Vp = Float64.(snap.px), Float64.(snap.py), Float64.(snap.pz), Float64.(snap.V); Vall = Vp ./ snap.fc
function shrink(c, r0, w; nmin = 200)
    r = r0
    while true
        m = (px .- c[1]) .^ 2 .+ (py .- c[2]) .^ 2 .+ (pz .- c[3]) .^ 2 .< r^2
        count(m) < nmin && return c, r
        c = [sum(w[m] .* p[m]) / sum(w[m]) for p in (px, py, pz)]; r *= 0.9
    end
end
c, _ = shrink(collect(snap.core.c), 0.012, Vall)
dp = sqrt.((px .- c[1]) .^ 2 .+ (py .- c[2]) .^ 2 .+ (pz .- c[3]) .^ 2); o = sortperm(dp); dsr = dp[o]; cmm = cumsum(Vall[o]) ./ L^3
rr = cmm[201:end] ./ (4π / 3 .* max.(dsr[201:end], 1e-12) .^ 3); j0 = findfirst(>=(200.0), rr); bel = findfirst(<(200.0), rr[j0:end]); N200 = 200 + j0 + (bel === nothing ? length(rr) - j0 : bel - 2)
R200 = dsr[N200]; M200 = cmm[N200]; Mu = snap.Omega_m * 2.775366e11 * L^3 / snap.h
function gasmass(snap, c, R200)
    Mg = 0.0
    for ce in snap.cells, i in eachindex(ce.X)
        (ce.X[i] - c[1])^2 + (ce.Y[i] - c[2])^2 + (ce.Z[i] - c[3])^2 < R200^2 && (Mg += snap.fb * Float64(ce.rho[i]) * ce.dx^3)
    end
    return Mg
end
Mg = gasmass(snap, c, R200)
@printf("z=%.4f  M200m = %.3e Msun (R200 = %.3f ckpc/h, N200 = %d); gas in R200 = %.3e Msun -> M_gas/(f_b M200m) = %.3f (1 = cosmic); rho10 = %.1f\n", snap.z, M200 * Mu, R200 * L * 1000, N200, Mg * Mu, Mg / (snap.fb * M200), snap.core.ρ10)
@printf("peak n_H (in tier-0 region) = %.3e cm^-3, outside = %.3e cm^-3; region R = %.1f ckpc/h\n", snap.nHmax, snap.contam.nH, snap.region.radius * L * 1000)
