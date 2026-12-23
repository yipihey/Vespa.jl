# Compare per-level x, v of leaf (tier) particles of two dumps in the dense layout (test layout: L27 tiers with the L26 finest level = L26 U coarsened L27).
#   julia -t 16 --project=../p10 cmp_sp.jl <noise dir> <xv dir A (reference)> <xv dir B> [<H> <lsp>]     (with H, lsp: also binned by distance to the boundary of B's sparse set)
using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "sp_geom.jl"))
nd, xA, xB = ARGS[1:3]; H = length(ARGS) >= 5 ? parse(Int, ARGS[4]) : 0; lsp = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 0
ICS = get(ENV, "M2G_ICYML", "/zpool/nvme/data/tabel_scratch/deepzoom/gas/maskic/l27/ics.h5"); B = 16
meta = read_m2g_meta(nd); lmax = maximum(keys(meta.lev)); d = test_layout(ICS, lmax)
XA, VA = gather_xv(meta, d, xA; cmode="mg"); XB, VB = gather_xv(meta, d, xB; cmode="mg")
function st(a, b, idx)
    da = a[:, idx]; db = b[:, idx]; df = da .- db
    sp = sum(abs2, da .- mean(da; dims=2)); mr = sqrt(sum(abs2, df .- mean(df; dims=2)))
    return sqrt(sum(abs2, df) / sum(abs2, da)), mr / sqrt(sum(abs2, da)), mr / sqrt(sp)
end
@printf("%-5s %9s | x: raw/rms  mean-removed/rms  mean-removed/spread | v: same\n", "lev", "N")
w = 0.0
for l in sort(unique(d.lev))
    idx = findall(==(l), d.lev); sx = st(XA, XB, idx); sv = st(VA, VB, idx); global w = max(w, sx[2], sv[2])
    @printf("L%-4d %9d | %.3e %.3e %.3e | %.3e %.3e %.3e\n", l, length(idx), sx..., sv...)
end
@printf("worst mean-removed / rms %.3e\n", w)
if H > 0
    # binned by tile distance to the boundary of the sparse set of run B
    include(joinpath(@__DIR__, "sp_geom.jl"))
    geoN = Dict(L => (n=meta.lev[L].pn,) for L in keys(meta.lev))
    # parent-relative offsets from meta.txt (columns 11:13)
    off = Dict{Int,NTuple{3,Int}}(); for ln in eachline(joinpath(nd, "meta.txt")); t = split(ln); (!isempty(t) && t[1] == "L") && (v = parse.(Int, t[2:end]); off[v[1]] = Tuple(v[11:13])); end
    geoG = Dict(L => (n=meta.lev[L].pn, off=off[L]) for L in keys(meta.lev))
    cells = Dict(L => local_cells(meta, d, L) for L in lsp:lmax)
    D = mask_tiles(L -> cells[L], geoG, lsp, lmax, B, H)
    @printf("\nrel rms (mean-removed/rms) of x and v by tile distance to the boundary of the sparse set (tile = %d cells; bin k: distance in [(k-1)B, kB))\n", B)
    for l in lsp:lmax
        idx = findall(==(l), d.lev); S = D[l]; nt = ntuple(a -> cld(meta.lev[l].pn[a], B), 3)
        # L-inf BFS distance (tiles) from outside of S
        dist = Dict{NTuple{3,Int},Int}(); frontier = NTuple{3,Int}[]
        for t in S
            for dz in -1:1, dy in -1:1, dx in -1:1
                q = (t[1] + dx, t[2] + dy, t[3] + dz); q in S || (dist[t] = 1; push!(frontier, t); @goto next)
            end
            @label next
        end
        while !isempty(frontier)
            nf = NTuple{3,Int}[]
            for t in frontier, dz in -1:1, dy in -1:1, dx in -1:1
                q = (t[1] + dx, t[2] + dy, t[3] + dz); (q in S && !haskey(dist, q)) && (dist[q] = dist[t] + 1; push!(nf, q))
            end
            frontier = nf
        end
        cl = local_cells(meta, d, l); bins = Dict{Int,Vector{Int}}()
        for (e, ix) in enumerate(idx); t = (cl[1, e] ÷ B, cl[2, e] ÷ B, cl[3, e] ÷ B); k = get(dist, t, 99); push!(get!(bins, min(k, 12), Int[]), ix); end
        s = ""
        for k in sort(collect(keys(bins))); ix = bins[k]; sx = st(XA, XB, ix); sv = st(VA, VB, ix); s *= @sprintf("  [d%d n=%d x %.2e v %.2e]", k, length(ix), sx[2], sv[2]); end
        @printf("L%d:%s\n", l, s)
    end
end
