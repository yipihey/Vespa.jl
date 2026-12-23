# audit_restrict: (1) own f_{l-1} vs R f_l on covered cells, per level and geometry; (2) L9 composite source (R f_10 on covered, own f_9 elsewhere)
# for geometries A and B, spectral periodic Poisson on L9, gradient difference on the L10 comparison region.
#   julia -t 32 ar_analyze.jl <dumpA> <fA dir> <dumpB> <fB dir>
using Printf, Statistics, FFTW; FFTW.set_num_threads(32)
include(joinpath(@__DIR__, "ar_common.jl"))
dA, fA, dB, fB = ARGS; mA = meta(dA); mB = meta(dB)
lv = sort(collect(keys(mA))); lmin = lv[1]; lmax = lv[end]
FA = Dict(l => rd(fA, l, mA[l].p_n) for l in lmin:min(lmin + 3, lmax)); FB = Dict(l => rd(fB, l, mB[l].p_n) for l in lmin:min(lmin + 3, lmax))
println("(1) own f_{l-1} vs R f_l on the covered cells: rms(R f_l - f_{l-1}) / rms(f_{l-1})   [mean(R f_l - f_{l-1})]")
for (nm, F, m) in (("A", FA, mA), ("B", FB, mB)), l in lmin+1:lmin+3
    c = cov(m, l); a = F[l-1][c...]; r = R(F[l]); d = r .- a
    @printf("  %s L%d->L%d  covered %s  rel %.3e  mean diff %.2e  rms f %.3e\n", nm, l, l - 1, string(size(a)), sqrt(mean(abs2, d) / mean(abs2, a)), mean(d), sqrt(mean(abs2, a)))
end
@printf("  own f_%d A vs B (full box): rel %.3e (const offset %.2e)\n", lmin, sqrt(mean(abs2, FA[lmin] .- FB[lmin]) / mean(abs2, FA[lmin])), mean(FA[lmin] .- FB[lmin]))
# (2) L9 composites
comp(F, m) = (c = copy(F[lmin]); c[cov(m, lmin + 1)...] .= R(F[lmin+1]); c)
cA = comp(FA, mA); cB = comp(FB, mB); fown = FA[lmin]
@printf("(2) composite L%d means: A %.3e  B %.3e  own %.3e\n", lmin, mean(cA), mean(cB), mean(fown))
function grad(c)
    n = size(c, 1); ck = rfft(c .- mean(c)); kz = [i <= n ÷ 2 ? i : i - n for i in 0:n-1]; kr = 0:n÷2
    gs = Array{Float64,3}[]
    for ax in 1:3
        g = similar(ck)
        @inbounds for i in 1:n, j in 1:n, k in 1:n÷2+1
            kv = (kr[k], kz[j], kz[i]); k2 = kv[1]^2 + kv[2]^2 + kv[3]^2
            g[k, j, i] = k2 == 0 ? 0 : im * kv[ax] * ck[k, j, i] / k2
        end
        push!(gs, irfft(g, n))
    end
    return gs
end
gA = grad(cA); gB = grad(cB); go = grad(fown)
# L10 comparison region (cmp_pad_levels, margin 8 L10 cells) mapped to L9 cells: intersection of the two L10 boxes
lo = max.(mA[lmin+1].p_abs, mB[lmin+1].p_abs) .+ 8; hi = min.(mA[lmin+1].p_abs .+ mA[lmin+1].p_n, mB[lmin+1].p_abs .+ mB[lmin+1].p_n) .- 8
rg = ntuple(a -> (lo[4-a] ÷ 2 + 1):(hi[4-a] ÷ 2), 3)
st(x, y) = (num = sum(sum(abs2, (x[a] .- y[a])[rg...] .- mean((x[a] .- y[a])[rg...])) for a in 1:3); den = sum(sum(abs2, y[a][rg...]) for a in 1:3); sqrt(num / den))
@printf("  L%d spectral grad on the L10 compare region %s: rel rms(gB-gA)/rms(gA) %.3e ; own-only vs A %.3e ; own-only vs B %.3e\n", lmin, string(length.(rg)), st(gB, gA), st(go, gA), st(go, gB))
