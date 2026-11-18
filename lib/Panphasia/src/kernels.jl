# kernels.jl — the octree evaluation on KernelAbstractions backends, breadth first: the coefficient array of every needed level (the ancestors
# of a block of fine cells) from the one above, then the leaf level straight into the nine cell-property fields.  One work item evaluates a
# run of S consecutive cells along z (one jump-ahead of the stream, then the cells' 64-draw blocks follow each other in the stream).
#
# Arrays (Julia order): coefficients C[j, z, y, x] (j = 1..8) of the cells of a level region; fields F[f][z, y, x] (f = 1..9 = cell_prop(1..9)) of
# the fine block.  Regions are given by their low corner `lo` (absolute PANPHASIA coordinates, MUSIC axis order x, y, z) and size `m`.

@inline _levst(ls::AbstractMatrix{UInt32}, l) = @inbounds (ls[1, l+1], ls[2, l+1], ls[3, l+1], ls[4, l+1], ls[5, l+1])

@kernel function _level_k!(Cn, @Const(C), lev::Int, lo::NTuple{3,Int64}, m::NTuple{3,Int}, lon::NTuple{3,Int64}, mn::NTuple{3,Int}, S::Int,
                           @Const(levst), @Const(jump), sj::Poly, tr)
    s, iy, ix = @index(Global, NTuple)
    z0 = (s - 1) * S
    if z0 < m[3]
        g = MVector{64,Float64}(undef); zk = MVector{64,UInt32}(undef)
        leg = MMatrix{8,8,Float64}(undef); pos = MMatrix{8,8,Float64}(undef); c = MVector{8,Float64}(undef)
        X = lo[1] + (ix - 1); Y = lo[2] + (iy - 1)
        w = boost(_levst(levst, lev), cell_poly(jump, lev, X, Y, lo[3] + z0))
        for iz in z0:min(z0 + S, m[3])-1
            Z = lo[3] + iz
            w = gaussians!(g, zk, 64, w, sj, tr)
            @inbounds for j in 1:8; c[j] = C[j, iz+1, iy, ix]; end
            evaluate!(leg, pos, c, g)
            @inbounds for lx in 0:1, ly in 0:1, lz in 0:1
                cx = 2X + lx - lon[1]; cy = 2Y + ly - lon[2]; cz = 2Z + lz - lon[3]
                if 0 <= cx < mn[1] && 0 <= cy < mn[2] && 0 <= cz < mn[3]
                    l = 4lx + 2ly + lz
                    for j in 1:8; Cn[j, cz+1, cy+1, cx+1] = leg[j, l+1]; end
                end
            end
        end
    end
end

@kernel function _leaf_k!(F, @Const(C), lev::Int, lo::NTuple{3,Int64}, m::NTuple{3,Int}, flo::NTuple{3,Int64}, fm::NTuple{3,Int}, S::Int,
                          @Const(levst), @Const(jump), sj::Poly, tr)
    s, iy, ix = @index(Global, NTuple)
    z0 = (s - 1) * S
    if z0 < m[3]
        g = MVector{64,Float64}(undef); zk = MVector{64,UInt32}(undef)
        leg = MMatrix{8,8,Float64}(undef); pos = MMatrix{8,8,Float64}(undef); c = MVector{8,Float64}(undef)
        X = lo[1] + (ix - 1); Y = lo[2] + (iy - 1)
        w = boost(_levst(levst, lev), cell_poly(jump, lev, X, Y, lo[3] + z0))
        for iz in z0:min(z0 + S, m[3])-1
            Z = lo[3] + iz
            w = gaussians!(g, zk, 64, w, sj, tr)
            @inbounds for j in 1:8; c[j] = C[j, iz+1, iy, ix]; end
            evaluate!(leg, pos, c, g)
            @inbounds for lx in 0:1, ly in 0:1, lz in 0:1
                cx = 2X + lx - flo[1]; cy = 2Y + ly - flo[2]; cz = 2Z + lz - flo[3]
                if 0 <= cx < fm[1] && 0 <= cy < fm[2] && 0 <= cz < fm[3]
                    l = 4lx + 2ly + lz
                    F[1][cz+1, cy+1, cx+1] = leg[1, l+1]; F[2][cz+1, cy+1, cx+1] = leg[2, l+1]
                    F[3][cz+1, cy+1, cx+1] = leg[3, l+1]; F[4][cz+1, cy+1, cx+1] = leg[4, l+1]
                    F[5][cz+1, cy+1, cx+1] = leg[5, l+1]; F[6][cz+1, cy+1, cx+1] = leg[6, l+1]
                    F[7][cz+1, cy+1, cx+1] = leg[7, l+1]; F[8][cz+1, cy+1, cx+1] = leg[8, l+1]
                    F[9][cz+1+oo[3], cy+1+oo[2], cx+1+oo[1]] = g[56+l+1]
                end
            end
        end
    end
end

"""
    Engine(backend; tr = nothing, S = 32)

Device-side constant tables (RNG level starts, jump powers, superjump, root coefficients) and the transcendental context (`LibmTr()` on the CPU
backend = glibc; `DDTr` exception hash on the device).
"""
struct Engine{B,M,T}
    backend::B
    levst::M
    jump::M
    sj::Poly
    root::NTuple{8,Float64}
    tr::T
    S::Int
end
function Engine(backend; tr=nothing, S::Int=32)
    tab = RNGTables()
    ls = zeros(UInt32, 5, length(tab.levstart)); for l in eachindex(tab.levstart); ls[:, l] .= tab.levstart[l]; end
    jp = zeros(UInt32, 5, length(tab.jump)); for b in eachindex(tab.jump); jp[:, b] .= tab.jump[b]; end
    g = MVector{64,Float64}(undef); zk = MVector{64,UInt32}(undef)
    gaussians!(g, zk, 8, tab.base, tab.superjump, LibmTr())             # level -1 (root): glibc on the host
    root = ntuple(k -> g[k], 8)
    if tr === nothing
        tr = backend isa KA.CPU ? LibmTr() : _to_dev(backend, ZivTr(dd_tables()))
    end
    return Engine(backend, _to_dev(backend, ls), _to_dev(backend, jp), tab.superjump, root, tr, S)
end
_to_dev(backend, a::Array) = (d = KA.allocate(backend, eltype(a), size(a)...); copyto!(d, a); d)
_to_dev(backend, t::DDTr) = DDTr(_to_dev(backend, t.keys), _to_dev(backend, t.vals), t.mask)
_to_dev(backend, t::ZivTr) = ZivTr(_to_dev(backend, t.keys), _to_dev(backend, t.vals), t.mask)

"""
    cell_fields!(F, e::Engine, level_p, flo, fm)

The nine cell-property fields F[1..9] (backend arrays of size (fm[3], fm[2], fm[1])) of the fine block with absolute low corner `flo` and size `fm`
(MUSIC x, y, z) at PANPHASIA level `level_p`, by the breadth-first octree sweep from the root.
"""
function cell_fields!(F, e::Engine, level_p::Int, flo::NTuple{3,Int64}, fm::NTuple{3,Int}; oo::NTuple{3,Int}=(0, 0, 0))
    be = e.backend
    P = level_p - 1
    reg(i) = _region(flo, fm, level_p, i)
    C = KA.allocate(be, Float64, 8, 1, 1, 1); copyto!(C, collect(e.root))
    for i in 0:P-1
        lo, m = reg(i); lon, mn = reg(i + 1)
        Cn = KA.allocate(be, Float64, 8, mn[3], mn[2], mn[1])
        ns = cld(m[3], e.S)
        _level2_k!(be)(Cn, C, i, lo, m, lon, mn, e.S, e.levst, e.jump, e.sj, e.tr; ndrange=(ns, m[2], m[1]))
        _free(C); C = Cn
    end
    lo, m = reg(P)
    _leaf2_k!(be)(Tuple(F), C, P, lo, m, flo, fm, e.S, e.levst, e.jump, e.sj, e.tr, oo; ndrange=(cld(m[3], e.S), m[2], m[1]))
    KA.synchronize(be)
    _free(C)
    return F
end
_free(a) = (KA.unsafe_free!(a); nothing)
"region (low corner, size) at level i of the ancestors of the fine block (flo, fm) at level_p"
function _region(flo, fm, level_p, i)
    l0 = ntuple(k -> flo[k] >> (level_p - i), 3)
    h0 = ntuple(k -> (flo[k] + fm[k] - 1) >> (level_p - i), 3)
    return l0, ntuple(k -> Int(h0[k] - l0[k] + 1), 3)
end

# ---- register-resident variants (row by row: no 8 x 8 scratch matrices in local memory)
@kernel function _level2_k!(Cn, @Const(C), lev::Int, lo::NTuple{3,Int64}, m::NTuple{3,Int}, lon::NTuple{3,Int64}, mn::NTuple{3,Int}, S::Int,
                            @Const(levst), @Const(jump), sj::Poly, tr)
    s, iy, ix = @index(Global, NTuple)
    z0 = (s - 1) * S
    if z0 < m[3]
        g = MVector{64,Float64}(undef); zk = MVector{64,UInt32}(undef)
        X = lo[1] + (ix - 1); Y = lo[2] + (iy - 1)
        w = boost(_levst(levst, lev), cell_poly(jump, lev, X, Y, lo[3] + z0))
        for iz in z0:min(z0 + S, m[3])-1
            Z = lo[3] + iz
            w = gaussians!(g, zk, 64, w, sj, tr)
            c = @inbounds (C[1, iz+1, iy, ix], C[2, iz+1, iy, ix], C[3, iz+1, iy, ix], C[4, iz+1, iy, ix],
                           C[5, iz+1, iy, ix], C[6, iz+1, iy, ix], C[7, iz+1, iy, ix], C[8, iz+1, iy, ix])
            Base.Cartesian.@nexprs 8 jj -> begin
                ch = _reflect(Val(jj - 1), _posrow(Val(jj - 1), c, g))
                @inbounds for l in 0:7
                    cx = 2X + (l >> 2) - lon[1]; cy = 2Y + ((l >> 1) & 1) - lon[2]; cz = 2Z + (l & 1) - lon[3]
                    if 0 <= cx < mn[1] && 0 <= cy < mn[2] && 0 <= cz < mn[3]
                        Cn[jj, cz+1, cy+1, cx+1] = ch[l+1]
                    end
                end
            end
        end
    end
end
@kernel function _leaf2_k!(F, @Const(C), lev::Int, lo::NTuple{3,Int64}, m::NTuple{3,Int}, flo::NTuple{3,Int64}, fm::NTuple{3,Int}, S::Int,
                           @Const(levst), @Const(jump), sj::Poly, tr, oo::NTuple{3,Int})
    s, iy, ix = @index(Global, NTuple)
    z0 = (s - 1) * S
    if z0 < m[3]
        g = MVector{64,Float64}(undef); zk = MVector{64,UInt32}(undef)
        X = lo[1] + (ix - 1); Y = lo[2] + (iy - 1)
        w = boost(_levst(levst, lev), cell_poly(jump, lev, X, Y, lo[3] + z0))
        for iz in z0:min(z0 + S, m[3])-1
            Z = lo[3] + iz
            w = gaussians!(g, zk, 64, w, sj, tr)
            c = @inbounds (C[1, iz+1, iy, ix], C[2, iz+1, iy, ix], C[3, iz+1, iy, ix], C[4, iz+1, iy, ix],
                           C[5, iz+1, iy, ix], C[6, iz+1, iy, ix], C[7, iz+1, iy, ix], C[8, iz+1, iy, ix])
            Base.Cartesian.@nexprs 8 jj -> begin
                ch = _reflect(Val(jj - 1), _posrow(Val(jj - 1), c, g))
                @inbounds for l in 0:7
                    cx = 2X + (l >> 2) - flo[1]; cy = 2Y + ((l >> 1) & 1) - flo[2]; cz = 2Z + (l & 1) - flo[3]
                    if 0 <= cx < fm[1] && 0 <= cy < fm[2] && 0 <= cz < fm[3]
                        F[jj][cz+1+oo[3], cy+1+oo[2], cx+1+oo[1]] = ch[l+1]
                    end
                end
            end
            @inbounds for l in 0:7
                cx = 2X + (l >> 2) - flo[1]; cy = 2Y + ((l >> 1) & 1) - flo[2]; cz = 2Z + (l & 1) - flo[3]
                if 0 <= cx < fm[1] && 0 <= cy < fm[2] && 0 <= cz < fm[3]
                    F[9][cz+1+oo[3], cy+1+oo[2], cx+1+oo[1]] = g[56+l+1]
                end
            end
        end
    end
end

"""
    cell_fields!(F, e, g::LevelGeom, x0, sx)

The nine fields of the x-slab [x0, x0+sx) of the level's noise patch (F[f] of size (n, n, sx), Julia (z, y, x)), as MUSIC's fill_grid stores them
(the patch split into runs of consecutive PANPHASIA coordinates, `xruns`).
"""
function cell_fields!(F, e::Engine, g::LevelGeom, x0::Int, sx::Int)
    rx = xruns(g, 1, x0, x0 + sx); ry = xruns(g, 2, 0, g.n[2]); rz = xruns(g, 3, 0, g.n[3])
    for (ix, nx, X) in rx, (iy, ny, Y) in ry, (iz, nz, Z) in rz
        cell_fields!(F, e, g.level_p, (X, Y, Z), (nx, ny, nz); oo=(ix - x0, iy, iz))
    end
    return F
end
