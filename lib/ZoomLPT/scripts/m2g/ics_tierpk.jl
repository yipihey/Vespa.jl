# Per-tier P(k) gate (step 1b): CIC density of the particles of ONE tier on that tier's own lattice (cell dx_l; the mask holes are identical in both sets), Hann window;
# ratio P_new/P_dense and cross-correlation r in bins of k / k_Nyq(l); with a meta dir also the covered / uncovered subsets of each tier (rows 'cov'/'unc').
#   julia -t 16 --project=lib/ZoomLPT/scripts/p10 ics_tierpk.jl <dense ics.h5> <new ics.h5> <out.txt> [meta dir]
using ZoomLPT, FFTW, Statistics, Printf
include(joinpath(@__DIR__, "ics_common.jl"))
const ZL = ZoomLPT
out = length(ARGS) >= 3 ? open(ARGS[3], "w") : devnull
lg(args...) = (s = string(args...); println(s); println(out, s); flush(out))
A = ZL.read_deep_zoom_ics(ARGS[1]); B = ZL.read_deep_zoom_ics(ARGS[2]); L = 16384.0
depth = length(ARGS) >= 4 ? cover_depth(read_m2g_meta(ARGS[4]), dense_cells(ARGS[1])) : nothing
XA = A.x_c0 .+ A.xrel; XB = B.x_c0 .+ B.xrel
nb = 9; edges = collect(range(0.1, 0.9; length=nb + 1))
lg("tier level | P_new/P_dense (r) in bins of k/kNyq(l):  ", join([@sprintf("%.2f-%.2f", edges[j], edges[j+1]) for j in 1:nb], "  "))
for l in filter(l -> !haskey(ENV, "TIERPK_LEVELS") || l in parse.(Int, split(ENV["TIERPK_LEVELS"], ",")), sort(unique(A.level); rev=true))
    for (tag, id) in (("all", findall(==(l), A.level)), ("cov", depth === nothing ? Int[] : findall(e -> A.level[e] == l && depth[e] >= 1, eachindex(A.level))), ("unc", depth === nothing ? Int[] : findall(e -> A.level[e] == l && depth[e] == 0, eachindex(A.level))))
    isempty(id) && continue; (tag != "all" && (length(id) == count(==(l), A.level))) && continue; dx = L / 2.0^l
    lo = vec(minimum(XA[:, id]; dims=2)) .- 3dx; hi = vec(maximum(XA[:, id]; dims=2)) .+ 3dx
    n = ceil.(Int, (hi .- lo) ./ dx); N = maximum(n); n3 = (N, N, N)
    function cic(X)
        ρ = zeros(n3...)
        for e in id
            g = ntuple(a -> (X[a, e] - lo[a]) / dx - 0.5, 3); i0 = ntuple(a -> floor(Int, g[a]), 3); fr = ntuple(a -> g[a] - i0[a], 3)
            all(a -> 1 <= i0[a] && i0[a] + 1 <= N, 1:3) || continue
            for dz in 0:1, dy in 0:1, dxx in 0:1
                ρ[i0[1]+dxx, i0[2]+dy, i0[3]+dz] += (dxx == 0 ? 1 - fr[1] : fr[1]) * (dy == 0 ? 1 - fr[2] : fr[2]) * (dz == 0 ? 1 - fr[3] : fr[3])
            end
        end
        ρ
    end
    hann(m) = [sin(π * (i - 0.5) / m)^2 for i in 1:m]; w = hann(N) .* reshape(hann(N), 1, :) .* reshape(hann(N), 1, 1, :)
    ra = cic(XA); rb = cic(XB); FA = rfft((ra ./ mean(ra) .- 1) .* w); FB = rfft((rb ./ mean(rb) .- 1) .* w)
    fx(i) = i - 1 > N ÷ 2 ? i - 1 - N : i - 1
    pa = zeros(nb); pb = zeros(nb); pc = zeros(nb)
    for k3 in 1:N, k2 in 1:N, k1 in 1:size(FA, 1)
        kk = sqrt(fx(k1)^2 + fx(k2)^2 + fx(k3)^2) / (N / 2); (kk >= edges[1] && kk < edges[end]) || continue
        j = clamp(searchsortedlast(edges, kk), 1, nb); pa[j] += abs2(FA[k1, k2, k3]); pb[j] += abs2(FB[k1, k2, k3]); pc[j] += real(FA[k1, k2, k3] * conj(FB[k1, k2, k3]))
    end
    lg(@sprintf("t%d L%d %s | ", 27 - l, l, tag) * join([@sprintf("%.3f (%.3f)", pb[j] / pa[j], pc[j] / sqrt(pa[j] * pb[j])) for j in 1:nb], "  "))
end
end
close(out)
