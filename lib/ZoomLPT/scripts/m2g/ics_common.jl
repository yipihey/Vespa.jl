# m2g -> deep-zoom ICs: shared helpers (meta.txt of the noise dump, dense layout reader, per-level cell geometry).
using HDF5, Printf
struct M2GLevel; l::Int; pn::NTuple{3,Int}; poff_abs::NTuple{3,Int}; end
function read_m2g_meta(dumpdir)
    lev = Dict{Int,M2GLevel}(); shift = (0, 0, 0); lmin = 0; L = 0.0
    for ln in eachline(joinpath(dumpdir, "meta.txt"))
        t = split(ln); isempty(t) && continue
        t[1] == "shift" && (shift = Tuple(parse.(Int, t[2:4])))
        t[1] == "levelmin" && (lmin = parse(Int, t[2]))
        t[1] == "boxlength" && (L = parse(Float64, t[2]))
        if t[1] == "L"; v = parse.(Int, t[2:end]); lev[v[1]] = M2GLevel(v[1], Tuple(v[17:19]), Tuple(v[14:16]), ); end
    end
    return (; lev, shift, lmin, L)
end
"true-frame lattice start (mod 2^l) of the Poisson interior of level l (musicfields.jl music_true_start)"
true_start(meta, l) = ntuple(a -> mod(meta.lev[l].poff_abs[a] - meta.shift[a] * 2^(l - meta.lmin), 2^l), 3)
"deepzoom-ics/1 (Float64 qrel per particle, e.g. the block-local production L29): same result as the /2 reader; tt = Ic + nr with nr = round(qrel/dx - 1/2 + f), f = frac(q_ref/dx)"
function dense_cells_v1(h, a)
    lev = Int.(read(h["level"])); N = length(lev); levs = sort!(unique(lev))
    ql = Int(read(a["q_ref_level"])); idx2 = parse.(Int128, split(read(a["q_ref_idx2"]), ',')); L = Float64(read(a["boxlength"]))
    tt = Matrix{Int}(undef, 3, N); qd = h["qrel"]; CH = 1 << 24
    for c0 in 1:CH:N
        c1 = min(c0 + CH - 1, N); q = qd[:, c0:c1]
        Threads.@threads for e in c0:c1
            l = lev[e]; k = ql - l; nl = 2^l; dx = L / nl
            for ax in 1:3
                if k >= 0; Ic, r = fldmod(idx2[ax], Int128(2)^(k + 1)); f = Float64(r) / Float64(Int128(2)^(k + 1))
                else Ic = idx2[ax] * Int128(2)^(-k - 1); f = 0.0; end
                nr = round(Int, q[ax, e - c0 + 1] / dx - 0.5 + f)
                tt[ax, e] = Int(mod(Ic + nr, nl))
            end
        end
    end
    return (; lev, tt, levs, L, ql, idx2, N)
end
"dense layout (deepzoom-ics/2): per particle level, absolute true-frame cell index tt (mod 2^level) per axis"
function dense_cells(ip)
    h5open(ip, "r") do h
        a = attributes(h)
        haskey(h, "qidx") || return dense_cells_v1(h, a)
        lev = read(h["level"]); qidx = Int.(read(h["qidx"])); fc = read(h["level_fc"]); levs = Int.(read(a["levels"]))
        ql = Int(read(a["q_ref_level"])); idx2 = parse.(Int128, split(read(a["q_ref_idx2"]), ',')); L = Float64(read(a["boxlength"]))
        N = length(lev); tt = Matrix{Int}(undef, 3, N)
        pos = Dict(l => i for (i, l) in enumerate(levs))
        Ic = Dict{Int,NTuple{3,Int}}()
        for l in levs
            k = ql - l; nl = Int128(2)^l
            Ic[l] = ntuple(ax -> k >= 0 ? Int(mod(fldmod(idx2[ax], Int128(2)^(k + 1))[1], nl)) : Int(mod(idx2[ax] * Int128(2)^(-k - 1), nl)), 3)
        end
        Threads.@threads for e in 1:N
            l = Int(lev[e]); c = Ic[l]; nl = 2^l
            for ax in 1:3; tt[ax, e] = mod(c[ax] + qidx[ax, e], nl); end
        end
        return (; lev=Int.(lev), tt, levs, L, ql, idx2, N)
    end
end

"number of consecutive finer MUSIC Poisson boxes (l+1, l+2, ..) that cover each particle cell completely (all 2^j x 2^j x 2^j descendants inside the box interior); 0 = uncovered"
function cover_depth(meta, d)
    N = d.N; lmax = d.levs[end]; depth = zeros(Int8, N)
    Threads.@threads for e in 1:N
        l = d.lev[e]; m = 0
        for j in 1:(lmax - l)
            lj = l + j; haskey(meta.lev, lj) || break; st = true_start(meta, lj); pn = meta.lev[lj].pn; nlj = 2^lj; s = 2^j; ok = true
            for a in 1:3
                r = mod(s * d.tt[a, e] - st[a], nlj); r >= nlj ÷ 2 && (r -= nlj)
                (r >= 0 && r + s <= pn[a]) || (ok = false; break)
            end
            ok || break; m = j
        end
        depth[e] = m
    end
    return depth
end

using Mmap
"tile-format level dump of sp_ic.jl (<name>.tiles): B^3 tiles of the sparse set D, Float32 cells in (z, y, x) order; cells outside D read NaN"
struct TileLevel
    B::Int; n::NTuple{3,Int}; lo::NTuple{3,Int}; nt::NTuple{3,Int}; tab::Array{Int32,3}; d::Array{Float32,4}
end
function open_tiles(path; copy::Bool=false)
    io = open(path, "r"); h = read!(io, Vector{Int64}(undef, 8)); B = Int(h[2]); ni = Int(h[3]); tc = read!(io, Matrix{Int32}(undef, 3, ni)); pos = position(io); close(io)
    d = open(io -> Mmap.mmap(io, Array{Float32,4}, (B, B, B, ni), pos), path, "r")
    lo = ntuple(a -> Int(minimum(tc[a, :])), 3); hi = ntuple(a -> Int(maximum(tc[a, :])), 3); nt = ntuple(a -> hi[a] - lo[a] + 1, 3)
    tab = zeros(Int32, nt[3], nt[2], nt[1])
    for s in 1:ni; tab[tc[3, s]-lo[3]+1, tc[2, s]-lo[2]+1, tc[1, s]-lo[1]+1] = s; end
    return TileLevel(B, (Int(h[4]), Int(h[5]), Int(h[6])), lo, nt, tab, copy ? Array(d) : d)
end
@inline function tslot(t::TileLevel, i, j, k)          # 0-based box cell -> slot (0 = not stored)
    x = (i >> 4) - t.lo[1] + 1; y = (j >> 4) - t.lo[2] + 1; z = (k >> 4) - t.lo[3] + 1
    (x < 1 || x > t.nt[1] || y < 1 || y > t.nt[2] || z < 1 || z > t.nt[3]) && return 0
    return Int(@inbounds t.tab[z, y, x])
end
@inline function tget(t::TileLevel, i, j, k)
    s = tslot(t, i, j, k); s == 0 && return NaN32
    return @inbounds t.d[(k&15)+1, (j&15)+1, (i&15)+1, s]
end
"open one level/component dump: the dense padded file (<base>.f32, Mmap) or the tile file (<base>.tiles)"
function open_level(base, pn; NB=4)
    isfile(base * ".tiles") && return open_tiles(base * ".tiles")
    dims = (pn[3] + 2NB, pn[2] + 2NB, pn[1] + 2NB)
    return open(io -> Mmap.mmap(io, Array{Float32,3}, dims), base * ".f32")
end
@inline lvget(A::TileLevel, i, j, k; NB=4) = tget(A, i, j, k)
@inline lvget(A::AbstractArray, i, j, k; NB=4) = @inbounds A[k+1+NB, j+1+NB, i+1+NB]
"""
    fine_average(A, prev, st, pn, nl, prev_st, prev_pn, prev_l) -> A'

cmode "fine": every cell of level l whose 8 children (level l+1 data `prev`, already averaged) lie inside the level-(l+1) box becomes their mean (dense or tile levels).
"""
function fine_average(A, prev, st, pn, nl, pst, ppn, pl; NB=4)
    n1 = 2^pl; hn = n1 ÷ 2
    function child_mean(i, j, k)
        ri = mod(2 * mod(st[1] + i, nl) - pst[1], n1); ri >= hn && (ri -= n1); (ri >= 0 && ri + 1 < ppn[1]) || return NaN32
        rj = mod(2 * mod(st[2] + j, nl) - pst[2], n1); rj >= hn && (rj -= n1); (rj >= 0 && rj + 1 < ppn[2]) || return NaN32
        rk = mod(2 * mod(st[3] + k, nl) - pst[3], n1); rk >= hn && (rk -= n1); (rk >= 0 && rk + 1 < ppn[3]) || return NaN32
        a = 0.0
        for dk in 0:1, dj in 0:1, di in 0:1; a += lvget(prev, ri + di, rj + dj, rk + dk; NB); end
        return Float32(a / 8)
    end
    if A isa TileLevel
        d2 = Array(A.d); B = A.B
        # tile coordinates of each slot
        tc = Vector{NTuple{3,Int}}(undef, size(d2, 4))
        for z in 1:A.nt[3], y in 1:A.nt[2], x in 1:A.nt[1]; s = A.tab[z, y, x]; s > 0 && (tc[s] = (x - 1 + A.lo[1], y - 1 + A.lo[2], z - 1 + A.lo[3])); end
        Threads.@threads for sl in 1:length(tc)
            t = tc[sl]
            for k in 0:B-1, j in 0:B-1, i in 0:B-1
                gi = t[1] * B + i; gj = t[2] * B + j; gk = t[3] * B + k
                (gi < pn[1] && gj < pn[2] && gk < pn[3]) || continue
                v = child_mean(gi, gj, gk); isnan(v) || (@inbounds d2[k+1, j+1, i+1, sl] = v)
            end
        end
        return TileLevel(A.B, A.n, A.lo, A.nt, A.tab, d2)
    end
    dims = size(A); Bm = Array{Float32,3}(undef, dims); copyto!(Bm, A)
    Threads.@threads for i in 0:pn[1]-1
        for j in 0:pn[2]-1, k in 0:pn[3]-1
            v = child_mean(i, j, k); isnan(v) || (@inbounds Bm[k+1+NB, j+1+NB, i+1+NB] = v)
        end
    end
    return Bm
end
"""
    gather_xv(meta, d, xvDir; cmode="fine") -> (X, V)   (3 x N Float64, box units)

x, v of every particle cell of the dense layout `d` from a run's per-level dumps (x_c_Lxx.f32 dense or .tiles sparse); covered cells = 8-mean of the finest covering level (cmode "fine", as ics_write.jl), "mg" = the dump as is.
"""
function gather_xv(meta, d, xvDir; cmode="fine", NB=4)
    N = d.N; X = zeros(3, N); V = zeros(3, N); ranges = Dict(l => findfirst(==(l), d.lev):findlast(==(l), d.lev) for l in d.levs)
    for c in 0:2, (nm, dst) in (("x", X), ("v", V))
        prev = nothing
        for l in sort(d.levs; rev=true)
            st = true_start(meta, l); pn = meta.lev[l].pn; nl = 2^l; r = ranges[l]
            A = open_level(joinpath(xvDir, @sprintf("%s_%d_L%02d", nm, c, l)), pn; NB)
            if cmode == "fine" && prev !== nothing && l <= d.levs[end] - 2
                pv, pst, ppn, pl = prev
                A = fine_average(A, pv, st, pn, nl, pst, ppn, pl; NB)
            end
            Threads.@threads for e in r
                i = mod(d.tt[1, e] - st[1], nl); j = mod(d.tt[2, e] - st[2], nl); k = mod(d.tt[3, e] - st[3], nl)
                @inbounds dst[c+1, e] = lvget(A, i, j, k; NB)
            end
            prev = (A, st, pn, l)
        end
    end
    return X, V
end

"""
    gather_level!(dst, c, A, tt, rr, st, nl, scale, NB)

dst[c+1, e] = scale * Float64(A at the cell of particle e) for e in rr (threaded, type-stable behind a function barrier: the script-level loops were dynamically dispatched, 4-20x slower).
`A` = TileLevel or a dense padded Float32 array; cell = mod(tt[:, e] - st, nl).
"""
function gather_level!(dst::Matrix{Float64}, c::Int, A, tt::Matrix{Int}, rr::UnitRange{Int}, st, nl::Int, scale::Float64, NB::Int)
    n = length(rr); nch = max(1, min(8 * Threads.nthreads(), n ÷ 4096))
    Threads.@threads for ch in 1:nch
        e0 = first(rr) + div((ch - 1) * n, nch); e1 = first(rr) + div(ch * n, nch) - 1
        @inbounds for e in e0:e1
            i = mod(tt[1, e] - st[1], nl); j = mod(tt[2, e] - st[2], nl); k = mod(tt[3, e] - st[3], nl)
            dst[c+1, e] = scale * Float64(lvget(A, i, j, k; NB))
        end
    end
    return nothing
end
"C[ix, jy, kz, c+1] = Float32(scale * A(r0 + (ix, jy, kz) - 1)) over the crop window (threaded over kz)"
function fill_crop!(C::Array{Float32,4}, c::Int, A, r0, n, scale::Float64, NB::Int)
    Threads.@threads for kz in 1:n[3]
        @inbounds for jy in 1:n[2], ix in 1:n[1]
            C[ix, jy, kz, c+1] = Float32(scale * lvget(A, r0[1] + ix - 1, r0[2] + jy - 1, r0[3] + kz - 1; NB))
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------------------------------------------------------
# OUT-OF-CORE post-pass helpers (step 7): the dense particle layout is read in particle chunks (no N-sized Int/Float64 arrays), the per-level dumps are gathered level by level
# (descending: fine_average needs the finer level) in particle chunks, and every N-sized intermediate lives in a file-backed Mmap scratch array (page cache, not anon).
# ---------------------------------------------------------------------------------------------------------------------------------------------
"dense layout (deepzoom-ics/1 or /2 file) read in chunks: per-particle level bytes + the per-level lattice constants; `layout_chunk!` gives tt (absolute cell index) and qrel of a particle range"
struct StreamLayout
    h::HDF5.File
    v2::Bool
    N::Int
    lev::Vector{UInt8}
    levs::Vector{Int}
    ranges::Dict{Int,UnitRange{Int}}
    L::Float64
    Ic::Dict{Int,NTuple{3,Int}}          # lattice cell of q_ref per level (mod 2^l)
    fv1::Dict{Int,NTuple{3,Float64}}     # v1: fractional offset per level
    lat::Any                             # v2: ZoomLPT DZLattice
    a_start::Float64; RT::Float64; RN::Float64; q_c::Vector{Float64}
    origin::Any
end
function open_layout(ip)
    h = h5open(ip, "r"); a = attributes(h); fmt = read(a["format"]); v2 = fmt == "deepzoom-ics/2"
    lev = UInt8.(read(h["level"])); N = length(lev); levs = sort!(unique(Int.(lev)))
    ranges = Dict{Int,UnitRange{Int}}()
    for l in levs; ranges[l] = findfirst(==(UInt8(l)), lev):findlast(==(UInt8(l)), lev); end
    issorted(lev) || error("dense particle order is not level-ascending")
    ql = Int(read(a["q_ref_level"])); idx2 = parse.(Int128, split(read(a["q_ref_idx2"]), ',')); L = Float64(read(a["boxlength"]))
    Ic = Dict{Int,NTuple{3,Int}}(); fv1 = Dict{Int,NTuple{3,Float64}}()
    for l in levs
        k = ql - l; nl = Int128(2)^l
        if v2
            Ic[l] = ntuple(ax -> k >= 0 ? Int(mod(fldmod(idx2[ax], Int128(2)^(k + 1))[1], nl)) : Int(mod(idx2[ax] * Int128(2)^(-k - 1), nl)), 3)
        else      # v1: Ic as dense_cells_v1 (fldmod / exact product), then mod nl at use
            Ic[l] = ntuple(ax -> k >= 0 ? Int(mod(fldmod(idx2[ax], Int128(2)^(k + 1))[1], nl)) : Int(mod(idx2[ax] * Int128(2)^(-k - 1), nl)), 3)
            fv1[l] = ntuple(ax -> k >= 0 ? Float64(fldmod(idx2[ax], Int128(2)^(k + 1))[2]) / Float64(Int128(2)^(k + 1)) : 0.0, 3)
        end
    end
    origin = (; level=ql, idx2=Tuple(idx2), boxlength=L)
    lat = v2 ? ZoomLPT._dz2_lattice(h) : nothing
    return StreamLayout(h, v2, N, lev, levs, ranges, L, Ic, fv1, lat, Float64(read(a["a_start"])), Float64(read(a["R_T"])), haskey(a, "R_N") ? Float64(read(a["R_N"])) : NaN, Float64.(read(a["q_ref"])), origin)
end
"fill tt[:, 1:m] (Int) and qrel[:, 1:m] (Float64) for the particles r (global indices) of the layout"
function layout_chunk!(tt::Matrix{Int}, qrel::Matrix{Float64}, lay::StreamLayout, r::UnitRange{Int})
    m = length(r); lev = lay.lev; Ic = lay.Ic; L = lay.L
    if lay.v2
        qi = Int.(lay.h["qidx"][:, r]); lat = lay.lat
        Threads.@threads for i in 1:m
            @inbounds begin
                l = Int(lev[first(r)+i-1]); nl = 2^l; c0 = Ic[l]
                for ax in 1:3
                    tt[ax, i] = mod(c0[ax] + qi[ax, i], nl)
                    qrel[ax, i] = (Float64(qi[ax, i]) + 0.5 - lat.fc[ax, l+1]) * lat.dx[l+1]
                end
            end
        end
    else
        q = lay.h["qrel"][:, r]; fv1 = lay.fv1
        Threads.@threads for i in 1:m
            @inbounds begin
                l = Int(lev[first(r)+i-1]); nl = 2^l; dx = L / nl; c0 = Ic[l]; f = fv1[l]
                for ax in 1:3
                    qrel[ax, i] = q[ax, i]
                    nr = round(Int, q[ax, i] / dx - 0.5 + f[ax])
                    tt[ax, i] = mod(c0[ax] + nr, nl)
                end
            end
        end
    end
    return nothing
end
"call f(rr, tt, qrel, m) for the particles r in chunks of `chunk` (tt, qrel are reused buffers; columns 1:m valid)"
function foreach_chunk(f, lay::StreamLayout, r::UnitRange{Int}; chunk::Int=1 << 22)
    cap = min(chunk, max(length(r), 1)); tt = Matrix{Int}(undef, 3, cap); qrel = Matrix{Float64}(undef, 3, cap)
    for c0 in first(r):cap:last(r)
        rr = c0:min(c0 + cap - 1, last(r)); layout_chunk!(tt, qrel, lay, rr); f(rr, tt, qrel, length(rr))
    end
    return nothing
end
"file-backed scratch array (Mmap, created/overwritten): page cache, not anonymous memory"
function scratch_array(path, ::Type{T}, dims...) where {T}
    io = open(path, "w+"); A = Mmap.mmap(io, Array{T,length(dims)}, dims); close(io); return A
end
"gather_chunk!(G, s, A, tt, m, st, nl, NB): G[s, i] = Float64 value of level data A at the cell of particle i (threaded)"
function gather_chunk!(G::Matrix{Float64}, s::Int, A, tt::Matrix{Int}, m::Int, st, nl::Int, NB::Int)
    nch = max(1, min(8 * Threads.nthreads(), m ÷ 4096))
    Threads.@threads for ch in 1:nch
        i0 = div((ch - 1) * m, nch) + 1; i1 = div(ch * m, nch)
        @inbounds for e in i0:i1
            i = mod(tt[1, e] - st[1], nl); j = mod(tt[2, e] - st[2], nl); k = mod(tt[3, e] - st[3], nl)
            G[s, e] = Float64(lvget(A, i, j, k; NB))
        end
    end
    return nothing
end
"""
    stream_gather(f, meta, lay, bases, ns; levels, cmode, NB, chunk, on_level)

Level-by-level (descending) gather of `ns` series of per-level dumps (`bases(s, l)` = path base of series s at level l, dense .f32 or .tiles) at the particle cells of the layout, in particle chunks:
`f(l, rr, G, m)` with G[s, i] = Float64 value (UNSCALED) of series s at particle rr[i].  cmode "fine": covered cells = 8-mean of the finer level (fine_average, as the in-core code).
`on_level(l, As, st, pn, nl)` (optional) is called once per level with the (averaged) level data of all series, e.g. to cut crops.
"""
function stream_gather(f, meta, lay::StreamLayout, bases, ns::Int; levels=sort(lay.levs; rev=true), cmode="fine", NB=4, chunk::Int=1 << 22, on_level=nothing, tprof=nothing, lmax=maximum(lay.levs))
    prev = Vector{Any}(fill(nothing, ns)); cap = chunk; tt = Matrix{Int}(undef, 3, cap); qrel = Matrix{Float64}(undef, 3, cap); G = Matrix{Float64}(undef, ns, cap)
    for l in levels
        st = true_start(meta, l); pn = meta.lev[l].pn; nl = 2^l; As = Vector{Any}(undef, ns)
        for s in 1:ns
            t_ = time(); A = open_level(bases(s, l), pn; NB)
            if cmode == "fine" && prev[s] !== nothing && l <= lmax - 2
                pv, pst, ppn, pl = prev[s]; A = fine_average(A, pv, st, pn, nl, pst, ppn, pl; NB)
            end
            tprof === nothing || (tprof["levels"] = get(tprof, "levels", 0.0) + time() - t_)
            As[s] = A; prev[s] = (A, st, pn, l)
        end
        on_level === nothing || on_level(l, As, st, pn, nl)
        haskey(lay.ranges, l) || continue
        r = lay.ranges[l]
        for c0 in first(r):cap:last(r)
            rr = c0:min(c0 + cap - 1, last(r)); m = length(rr); t_ = time()
            layout_chunk!(tt, qrel, lay, rr)
            for s in 1:ns; gather_chunk!(G, s, As[s], tt, m, st, nl, NB); end
            tprof === nothing || (tprof["gather"] = get(tprof, "gather", 0.0) + time() - t_)
            f(l, rr, G, m)
        end
    end
    return nothing
end
