# Diagnostic: analytic PS / ST expectation with the realization's sigma(R) vs FoF counts (T4, z = 20)
include("common.jl")
par = PARENTS["t4"]; L = par.L; mp = mpart(par); D = 0.06066977029823618
R = h5open(f -> read(f["radii"]), joinpath(OUT, "patches_t4.h5"), "r"); σ = h5open(f -> read(f["sigma"]), joinpath(OUT, "patches_t4.h5"), "r")
fNp = h5open(f -> read(f["Np"]), "/zpool/nvme/data/tabel_scratch/zoomlpt/wpL/halos_z20.h5", "r")
lnM = 3 .* log.(R) ; ρ = PP.RHO_CRIT * OMEGA_M
dσ = diff(log.(σ)) ./ diff(lnM)                                  # dlnσ/dlnM (negative)
Mc = exp.((lnM[1:end-1] .+ lnM[2:end]) ./ 2) .* (4π / 3 * ρ); σc = sqrt.(σ[1:end-1] .* σ[2:end])
function counts(f)
    edges = 10 .^ (log10(300):0.25:log10(maximum(fNp) * 1.3)); out = zeros(length(edges) - 1)
    for b in 1:length(edges)-1, i in eachindex(Mc)
        m = Mc[i] / mp; edges[b] <= m < edges[b+1] || continue
        out[b] += f(σc[i]) * abs(dσ[i]) * (ρ / Mc[i]) * L^3 * (lnM[i+1] - lnM[i]) / 1   # dn/dlnM dlnM
    end
    return edges, out
end
ps(s) = (ν = PP.DELTA_SC / (D * s); sqrt(2 / π) * ν * exp(-ν^2 / 2))
st(s) = (ν = PP.DELTA_SC / (D * s); a = 0.707; 0.3222 * sqrt(2a / π) * ν * (1 + (a * ν^2)^-0.3) * exp(-a * ν^2 / 2))
e, nps = counts(ps); _, nst = counts(st)
for b in 1:length(nps)
    cf = count(x -> e[b] <= x < e[b+1], fNp)
    @printf("Np %8.0f-%8.0f  FoF %4d   PS %7.1f   ST %7.1f\n", e[b], e[b+1], cf, nps[b], nst[b])
end
