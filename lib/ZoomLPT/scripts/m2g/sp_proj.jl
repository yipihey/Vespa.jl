# Stage D helper: needed-tile statistics per level from a dense tier layout (absolute frame, no Poisson-box clipping), for several halos.
#   julia -t 8 --project=../p10 sp_proj.jl <ics.h5 (qidx layout)> [lmin_sparse=10]
using HDF5, Printf
using HDF5: attributes
include(joinpath(@__DIR__, "ics_common.jl"))
const B = 16
d = dense_cells(ARGS[1]); lmax = d.levs[end]; lmin = 9; lmin_sp = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 10
println("layout ", ARGS[1], " levels ", d.levs, " lmax ", lmax)
# local coordinates with cref_L = cref_19 * 2^(L-19) so that coarsening is exact (floor(c/2))
l0 = d.levs[1]; i0 = findfirst(==(l0), d.lev); cref0 = [d.tt[a, i0] for a in 1:3]
function tiles_level(l)
    idx = findall(==(l), d.lev); nl = 2^l; cref = cref0 .* 2^(l - l0); S = Set{NTuple{3,Int}}()
    for e in idx
        t = ntuple(a -> (r = mod(d.tt[a, e] - cref[a] + nl ÷ 2, nl) - nl ÷ 2; fld(r, B)), 3); push!(S, t)
    end
    return S, length(idx)
end
dilate(S, m) = (o = Set{NTuple{3,Int}}(); for t in S, dz in -m:m, dy in -m:m, dx in -m:m; push!(o, (t[1] + dx, t[2] + dy, t[3] + dz)); end; o)
ghostcount(S) = (g = Set{NTuple{3,Int}}(); for t in S, dz in -1:1, dy in -1:1, dx in -1:1; q = (t[1] + dx, t[2] + dy, t[3] + dz); q in S || push!(g, q); end; length(g))
tier = Dict{Int,Any}(); ntier = Dict{Int,Int}()
for l in d.levs; tier[l], ntier[l] = tiles_level(l); end
# dense box per level (MUSIC recurrence, padding 70): finest box = tier bbox at lmax + margin 32 (as production 766 at L27: bbox 488 -> 766 is the region box; use the region box 765*2^(lmax-27))
nfin = Int(ceil(765 * 2.0^(lmax - 27) / 2) * 2); box = Dict{Int,Int}(lmax => nfin); for L in lmax-1:-1:lmin+1; box[L] = 2 * cld(box[L+1] ÷ 2 + 140, 2); end
for H in (32, 48, 64)
    m = H ÷ B; D = Dict{Int,Set{NTuple{3,Int}}}()
    for L in lmax:-1:lmin_sp
        occ = haskey(tier, L) ? copy(tier[L]) : Set{NTuple{3,Int}}()
        if L < lmax; for t in D[L+1]; push!(occ, (t[1] >> 1, t[2] >> 1, t[3] >> 1)); end; end
        D[L] = dilate(occ, m)
    end
    @printf("\n== H = %d (B=%d): level  tier cells | needed interior cells (tiles), ghost tiles | dense box cells | fill\n", H, B)
    tot = 0.0; totd = 0.0; totg = 0.0
    for L in lmin_sp:lmax
        nt = length(D[L]); ncell = min(nt * B^3, box[L]^3); gt = ghostcount(D[L]); dense = Float64(box[L])^3
        tot += ncell; totg += min(gt * B^3, dense); totd += dense
        @printf("L%02d %12d | %14d (%7d tiles) ghost tiles %6d | %14.4e | %.3f\n", L, get(ntier, L, 0), ncell, nt, gt, dense, ncell / dense)
    end
    @printf("sum over L%d..L%d: needed %.3e (+ghost %.3e)  dense %.3e  ratio dense/needed %.2f\n", lmin_sp, lmax, tot, totg, totd, totd / tot)
end
