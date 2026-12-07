# restrict_consistent: per-level change of the fine source f_{L+1}: P_new/P_old per band of k/k_Nyq(level) and the R f_fine - f_coarse residual of the new hierarchy.
#   julia -t 16 rc_power.jl <meta dir (noise dump)> <MUSIC dump dir with <pfx>f_coarsened_L*.f64 and <pfx>f_rcons_L*.f64> [pfx=""]
using Printf, FFTW, LinearAlgebra
include(joinpath(@__DIR__, "ar_common.jl"))
FFTW.set_num_threads(16)
md, dd = ARGS[1], ARGS[2]; pfx = length(ARGS) >= 3 ? ARGS[3] : ""
m = meta(md); levs = sort(collect(keys(m))); lmin = minimum(levs)
rdf(f, n) = (A = Array{Float64,3}(undef, n[3], n[2], n[1]); read!(f, A); A)
bands = [0.0, 0.1, 0.25, 0.5, 0.75, 1.01]
function pk(A)
    n = size(A); Fk = abs2.(rfft(A .- sum(A) / length(A))); out = zeros(length(bands) - 1); cnt = zeros(length(bands) - 1)
    for i in axes(Fk, 3), j in axes(Fk, 2), k in axes(Fk, 1)
        kk = (min(k - 1, n[1] - k + 1) / (n[1] / 2), min(j - 1, n[2] - j + 1) / (n[2] / 2), min(i - 1, n[3] - i + 1) / (n[3] / 2))
        q = sqrt(sum(abs2, kk)) / sqrt(3); b = findfirst(e -> q < e, bands[2:end]); b === nothing && continue
        out[b] += Fk[k, j, i]; cnt[b] += 1
    end
    return out ./ max.(cnt, 1)
end
println("per level: bands of k/(k_Nyq sqrt3):  ", bands[1:end-1], "  -> P_new/P_old,  and var ratio")
for l in levs[2:end]
    n = m[l].p_n; o = rdf(joinpath(dd, @sprintf("%sf_coarsened_L%02d.f64", pfx, l)), n); nw = rdf(joinpath(dd, @sprintf("%sf_rcons_L%02d.f64", pfx, l)), n)
    po = pk(o); pn = pk(nw)
    @printf("L%d  P_new/P_old: %s   var ratio %.5f  rms(f_new-f_old)/rms f_old %.3e\n", l, join([@sprintf("%.4f", a / b) for (a, b) in zip(pn, po)], " "), sum(abs2, nw .- sum(nw) / length(nw)) / sum(abs2, o .- sum(o) / length(o)), norm(nw .- o) / norm(o))
end
# R f_{L+1} - f_L of the new hierarchy (covered cells), from the dumps
mx = 0.0
for l in levs[2:end]
    n = m[l].p_n; F = rdf(joinpath(dd, @sprintf("%sf_rcons_L%02d.f64", pfx, l)), n); np = m[l-1].p_n; C = rdf(joinpath(dd, @sprintf("%sf_rcons_L%02d.f64", pfx, l - 1)), np)
    r = cov(m, l); nz, ny, nx = size(F) .÷ 2; d = 0.0
    for i in 1:nx, j in 1:ny, k in 1:nz; d = max(d, abs(0.125 * sum(F[2k-1:2k, 2j-1:2j, 2i-1:2i]) - C[r[1][k], r[2][j], r[3][i]])); end
    @printf("L%d: max|R f_L - f_(L-1)| (after) = %.3e\n", l, d); global mx = max(mx, d)
end
println("max over levels ", mx)
