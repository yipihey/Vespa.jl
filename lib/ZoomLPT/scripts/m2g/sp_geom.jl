# Block-sparse geometry (step 4b): tier cells of the test layout, needed-tile sets per level, comparison layout.
using HDF5, Printf
include(joinpath(@__DIR__, "ics_common.jl"))

"""
    test_layout(ics27, lmax_run) -> d

Dense-layout-like NamedTuple (lev, tt, levs, N) for a run with finest level `lmax_run` built from the production L27 tiers:
levels < lmax_run as in the L27 layout, level lmax_run = its tier cells UNION all finer tier cells coarsened to it (the finest level of the shortened run holds the whole region).
tt = absolute true-frame cell index (mod 2^level), ascending level order.
"""
function test_layout(ics27::AbstractString, lmax_run::Int)
    d = dense_cells(ics27); lsrc = d.levs[end]; @assert lsrc >= lmax_run
    lev = Int[]; cols = Vector{Matrix{Int}}()
    for l in d.levs
        l > lmax_run && continue
        idx = findall(==(l), d.lev); tt = d.tt[:, idx]
        if l == lmax_run && lsrc > lmax_run
            allc = tt
            for l2 in l+1:lsrc; allc = hcat(allc, d.tt[:, findall(==(l2), d.lev)] .>> (l2 - l)); end
            key = [(Int128(allc[1, e]) << 52) | (Int128(allc[2, e]) << 26) | Int128(allc[3, e]) for e in 1:size(allc, 2)]
            u = unique(key); sort!(u)
            tt = Matrix{Int}(undef, 3, length(u))
            for (e, k) in enumerate(u); tt[3, e] = Int(k & (2^26 - 1)); tt[2, e] = Int((k >> 26) & (2^26 - 1)); tt[1, e] = Int(k >> 52); end
        end
        append!(lev, fill(l, size(tt, 2))); push!(cols, tt)
    end
    tt = hcat(cols...)
    return (; lev, tt, levs=[l for l in d.levs if l <= lmax_run], L=d.L, N=length(lev))
end

"local box cell coordinates (0-based, level box [0,pn)) of the tier cells of level l; asserts they lie inside the Poisson box"
function local_cells(meta, d, l)
    idx = findall(==(l), d.lev); st = true_start(meta, l); pn = meta.lev[l].pn; nl = 2^l
    out = Matrix{Int}(undef, 3, length(idx))
    for (e, ix) in enumerate(idx), a in 1:3
        r = mod(d.tt[a, ix] - st[a], nl); r >= nl ÷ 2 && (r -= nl)
        (r >= 0 && r < pn[a]) || error("tier cell of L$l outside the Poisson box (axis $a: $r of $(pn[a]))")
        out[a, e] = r
    end
    return out
end

"tile occupancy (Set of tile coords) of local cells"
tiles_of(cells, B) = Set{NTuple{3,Int}}((cells[1, e] ÷ B, cells[2, e] ÷ B, cells[3, e] ÷ B) for e in 1:size(cells, 2))
function dilate_tiles(S, m, nt)       # Chebyshev dilation by m tiles, clipped to the level box tile range nt
    out = Set{NTuple{3,Int}}()
    for t in S, dz in -m:m, dy in -m:m, dx in -m:m
        q = (t[1] + dx, t[2] + dy, t[3] + dz)
        (q[1] >= 0 && q[2] >= 0 && q[3] >= 0 && q[1] < nt[1] && q[2] < nt[2] && q[3] < nt[3]) && push!(out, q)
    end
    return out
end
"""
    mask_tiles(cellsfn, geo, lsp, lmax, B, H) -> Dict L => Set of tiles (levels lsp..lmax)

Needed tiles of level L: dilate_{H}( tiles(tier cells of L) U coarsen(needed tiles of L+1) ).  B = 16: H a multiple of 16 is exact in tile units.
"""
function mask_tiles(cellsfn, geo, lsp, lmax, B, H; extra=nothing)
    D = Dict{Int,Set{NTuple{3,Int}}}()
    for L in lmax:-1:lsp
        m = cld(H isa Function ? H(L) : H, B)          # halo (tiles) of level L: M2G_HLOW (levels < M2G_HLOWMAX) or H
        pn = geo[L].n; nt = ntuple(a -> cld(pn[a], B), 3)
        occ = tiles_of(cellsfn(L), B)
        extra === nothing || union!(occ, extra(L, pn, nt))
        if L < lmax
            # coarsen the level L+1 tiles: tile (tx,ty,tz) of L+1 covers cells [t*B/2, (t+1)*B/2) of the level-L cell lattice shifted by the box offset (parent cells = off + i/2)
            off = geo[L+1].off
            for t in D[L+1]
                lo = ntuple(a -> off[a] + (t[a] * B) ÷ 2, 3); hi = ntuple(a -> off[a] + ((t[a] + 1) * B - 1) ÷ 2, 3)
                for z in lo[3]÷B:hi[3]÷B, y in lo[2]÷B:hi[2]÷B, x in lo[1]÷B:hi[1]÷B; push!(occ, (x, y, z)); end
            end
        end
        D[L] = dilate_tiles(occ, m, nt)
    end
    return D
end
