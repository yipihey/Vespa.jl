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
    Engine(backend; tr = nothing, S = 128)

Device-side constant tables (RNG level starts, jump powers, superjump, root coefficients) and the transcendental context (`LibmTr()` on the CPU
backend = glibc; `DDTr` exception hash on the device).
"""
# use the split (draw / Box-Muller / evaluate) kernels (default) or the fused ones
const SPLIT = Ref(true)

struct Engine{B,M,T}
    backend::B
    levst::M
    jump::M
    sj::Poly
    root::NTuple{8,Float64}
    tr::T
    S::Int
    bm32::Bool          # Float32 Box-Muller (see BM32): Gaussians rounded to ~1e-7, integer stream exact
end
function Engine(backend; tr=nothing, S::Int=128, bm32::Bool=false)
    tab = RNGTables()
    ls = zeros(UInt32, 5, length(tab.levstart)); for l in eachindex(tab.levstart); ls[:, l] .= tab.levstart[l]; end
    jp = zeros(UInt32, 5, length(tab.jump)); for b in eachindex(tab.jump); jp[:, b] .= tab.jump[b]; end
    g = MVector{64,Float64}(undef); zk = MVector{64,UInt32}(undef)
    gaussians!(g, zk, 8, tab.base, tab.superjump, LibmTr())             # level -1 (root): glibc on the host
    root = ntuple(k -> g[k], 8)
    if tr === nothing
        tr = backend isa KA.CPU ? LibmTr() : _to_dev(backend, ZivTr(dd_tables()))
    end
    return Engine(backend, _to_dev(backend, ls), _to_dev(backend, jp), tab.superjump, root, tr, S, bm32)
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
        if SPLIT[]
            _split_level!(e, i, C, lo, m, Cn; leaf=false, lon, mn)
        else
            _level2_k!(be)(Cn, C, i, lo, m, lon, mn, e.S, e.levst, e.jump, e.sj, e.tr; ndrange=(cld(m[3], e.S), m[2], m[1]))
        end
        _free(C); C = Cn
    end
    lo, m = reg(P)
    if SPLIT[]
        _split_level!(e, P, C, lo, m, Tuple(F); leaf=true, flo, fm, oo)
    else
        _leaf2_k!(be)(Tuple(F), C, P, lo, m, flo, fm, e.S, e.levst, e.jump, e.sj, e.tr, oo; ndrange=(cld(m[3], e.S), m[2], m[1]))
    end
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

# ---- split variant (default): (A) the uniforms of each cell's 64 draws (integer RNG, one work item per z-run), (B) Box-Muller over a flat pair index
# (the double-double transcendentals in a small kernel: no register pressure from the octree code), (C) the octree evaluation per cell from the
# Gaussians in global memory.  Same operations, same bits as gaussians! + evaluate!.
struct _Col{A}
    a::A
    o::Int
end
@inline Base.getindex(c::_Col, k::Int) = @inbounds c.a[c.o+k]

@kernel function _draw_k!(U, Zk, lev::Int, lo::NTuple{3,Int64}, m::NTuple{3,Int}, x0::Int, mx::Int, S::Int, @Const(levst), @Const(jump), sj::Poly)
    s, iy, ixl = @index(Global, NTuple)
    z0 = (s - 1) * S
    if z0 < m[3]
        X = lo[1] + (x0 + ixl - 1); Y = lo[2] + (iy - 1)
        w = boost(_levst(levst, lev), cell_poly(jump, lev, X, Y, lo[3] + z0))
        for iz in z0:min(z0 + S, m[3])-1
            o = 64 * ((iz + m[3] * ((iy - 1) + m[2] * (ixl - 1))))
            @inbounds for i in 1:64
                w, u, zz = rand_real_z(w)
                if u < BRANCH
                    zz = UInt32(0)
                    u = BRANCH
                    sst = boost(w, sj)
                    it = 0
                    while true
                        sst, t = rand_real(sst)
                        it += 1
                        if t < BRANCH
                            u = _m(u, BRANCH); sst = boost(sst, sj)
                            it > 100 && break
                        else
                            u = _m(u, t); break
                        end
                    end
                end
                U[o+i] = u; Zk[o+i] = zz
            end
        end
    end
end
@kernel function _bm_k!(U, @Const(Zk), tr)
    p = @index(Global, Linear)
    @inbounds begin
        i1 = 2p - 1; i2 = 2p
        mag = sqrt(_m(-2.0, trlog(tr, U[i1], Zk[i1])))
        ang = _m(TWOPI_F, U[i2])
        sn, cs = trsincos(tr, ang, Zk[i2])
        U[i1] = _m(mag, cs); U[i2] = _m(mag, sn)
    end
end
@kernel function _evlev_k!(Cn, @Const(C), @Const(U), lo::NTuple{3,Int64}, m::NTuple{3,Int}, x0::Int, lon::NTuple{3,Int64}, mn::NTuple{3,Int})
    iz, iy, ixl = @index(Global, NTuple)
    @inbounds begin
        ix = x0 + ixl
        X = lo[1] + (ix - 1); Y = lo[2] + (iy - 1); Z = lo[3] + (iz - 1)
        g = _Col(U, 64 * ((iz - 1) + m[3] * ((iy - 1) + m[2] * (ixl - 1))))
        c = (C[1, iz, iy, ix], C[2, iz, iy, ix], C[3, iz, iy, ix], C[4, iz, iy, ix], C[5, iz, iy, ix], C[6, iz, iy, ix], C[7, iz, iy, ix], C[8, iz, iy, ix])
        Base.Cartesian.@nexprs 8 jj -> begin
            ch = _reflect(Val(jj - 1), _posrow(Val(jj - 1), c, g))
            for l in 0:7
                cx = 2X + (l >> 2) - lon[1]; cy = 2Y + ((l >> 1) & 1) - lon[2]; cz = 2Z + (l & 1) - lon[3]
                if 0 <= cx < mn[1] && 0 <= cy < mn[2] && 0 <= cz < mn[3]
                    Cn[jj, cz+1, cy+1, cx+1] = ch[l+1]
                end
            end
        end
    end
end
@kernel function _evleaf_k!(F, @Const(C), @Const(U), lo::NTuple{3,Int64}, m::NTuple{3,Int}, x0::Int, flo::NTuple{3,Int64}, fm::NTuple{3,Int}, oo::NTuple{3,Int})
    iz, iy, ixl = @index(Global, NTuple)
    @inbounds begin
        ix = x0 + ixl
        X = lo[1] + (ix - 1); Y = lo[2] + (iy - 1); Z = lo[3] + (iz - 1)
        g = _Col(U, 64 * ((iz - 1) + m[3] * ((iy - 1) + m[2] * (ixl - 1))))
        c = (C[1, iz, iy, ix], C[2, iz, iy, ix], C[3, iz, iy, ix], C[4, iz, iy, ix], C[5, iz, iy, ix], C[6, iz, iy, ix], C[7, iz, iy, ix], C[8, iz, iy, ix])
        Base.Cartesian.@nexprs 8 jj -> begin
            ch = _reflect(Val(jj - 1), _posrow(Val(jj - 1), c, g))
            for l in 0:7
                cx = 2X + (l >> 2) - flo[1]; cy = 2Y + ((l >> 1) & 1) - flo[2]; cz = 2Z + (l & 1) - flo[3]
                if 0 <= cx < fm[1] && 0 <= cy < fm[2] && 0 <= cz < fm[3]
                    F[jj][cz+1+oo[3], cy+1+oo[2], cx+1+oo[1]] = ch[l+1]
                end
            end
        end
        for l in 0:7
            cx = 2X + (l >> 2) - flo[1]; cy = 2Y + ((l >> 1) & 1) - flo[2]; cz = 2Z + (l & 1) - flo[3]
            if 0 <= cx < fm[1] && 0 <= cy < fm[2] && 0 <= cz < fm[3]
                F[9][cz+1+oo[3], cy+1+oo[2], cx+1+oo[1]] = g[56+l+1]
            end
        end
    end
end
const SPLIT_CELLS = Ref(1 << 21)     # cells per Gaussian chunk (64 x 12 bytes each)

"one level step (or the leaf) of the split variant, in chunks of x-planes of the level region"
function _split_level!(e::Engine, lev, C, lo, m, out; leaf::Bool, lon=nothing, mn=nothing, flo=nothing, fm=nothing, oo=(0, 0, 0))
    be = e.backend
    plane = m[2] * m[3]; cx = max(1, min(m[1], SPLIT_CELLS[] ÷ max(plane, 1)))
    U = KA.allocate(be, Float64, 64 * plane * cx); Zk = KA.allocate(be, UInt32, 64 * plane * cx)
    ws = (redo=KA.allocate(be, UInt32, 32 * plane * cx), cnt=KA.zeros(be, UInt32, 1), nredo=BM_STATS.nredo, npairs=BM_STATS.npairs)
    for x0 in 0:cx:m[1]-1
        mx = min(cx, m[1] - x0)
        _draw_k!(be)(U, Zk, lev, lo, m, x0, mx, e.S, e.levst, e.jump, e.sj; ndrange=(cld(m[3], e.S), m[2], mx))
        _bm!(be, U, Zk, e.tr, 32 * plane * mx, ws; f32=e.bm32)
        if leaf
            _evleaf_k!(be)(out, C, U, lo, m, x0, flo, fm, oo; ndrange=(m[3], m[2], mx))
        else
            _evlev_k!(be)(out, C, U, lo, m, x0, lon, mn; ndrange=(m[3], m[2], mx))
        end
    end
    KA.synchronize(be)
    _free(U); _free(Zk); _free(ws.redo); _free(ws.cnt)
end
"counters of the Ziv redo pass (pairs redone in double-double / pairs)"
const BM_STATS = (nredo=Ref(0), npairs=Ref(0))

# ZivTr on the device: fast kernel + compaction of the (rare) undecided pairs + dense double-double redo
@kernel function _bm_fast_k!(U, @Const(Zk), tr, redo, cnt)
    p = @index(Global, Linear)
    @inbounds begin
        i1 = 2p - 1; i2 = 2p
        u1 = U[i1]; u2 = U[i2]; z1 = Zk[i1]; z2 = Zk[i2]
        s1 = _slot(tr, z1); s2 = _slot(tr, z2)
        lg, ok1 = s1 != 0 ? (tr.vals[1, s1], true) : ziv_log_fast(u1)
        ang = _m(TWOPI_F, u2)
        sc, ok2 = s2 != 0 ? ((tr.vals[2, s2], tr.vals[3, s2]), true) : ziv_sincos_fast(ang)
        if ok1 & ok2
            mag = sqrt(_m(-2.0, lg))
            U[i1] = _m(mag, sc[2]); U[i2] = _m(mag, sc[1])
        else
            slot = Atomix.@atomic cnt[1] += UInt32(1)          # (returns the new count = this pair's 1-based slot)
            redo[slot] = UInt32(p)
        end
    end
end
@kernel function _bm_redo_k!(U, @Const(Zk), tr, @Const(redo))
    q = @index(Global, Linear)
    @inbounds begin
        p = Int(redo[q])
        i1 = 2p - 1; i2 = 2p
        mag = sqrt(_m(-2.0, trlog(DDTr(tr.keys, tr.vals, tr.mask), U[i1], Zk[i1])))
        ang = _m(TWOPI_F, U[i2])
        sn, cs = trsincos(DDTr(tr.keys, tr.vals, tr.mask), ang, Zk[i2])
        U[i1] = _m(mag, cs); U[i2] = _m(mag, sn)
    end
end
"Float32 Box-Muller (PANPHASIA_BM32=1; the integer stream and the uniforms stay exact, the Gaussians are rounded to ~1e-7 relative: values differ from the glibc-exact path at 1e-7)"
const BM32 = Ref(get(ENV, "PANPHASIA_BM32", "0") == "1")
@kernel function _bm32_k!(U)
    p = @index(Global, Linear)
    @inbounds begin
        i1 = 2p - 1; i2 = 2p
        u1 = Float32(U[i1]); u2 = Float32(U[i2])
        mag = sqrt(-2.0f0 * log(u1)); sn, cs = sincospi(2.0f0 * u2)
        U[i1] = Float64(mag * cs); U[i2] = Float64(mag * sn)
    end
end
"Box-Muller of `np` pairs in U (Ziv fast pass + dense redo for ZivTr; one pass otherwise)"
function _bm!(be, U, Zk, tr, np, ws; f32::Bool=false)
    if f32 || BM32[]
        _bm32_k!(be)(U; ndrange=np)
    elseif tr isa ZivTr
        fill!(ws.cnt, UInt32(0))
        _bm_fast_k!(be)(U, Zk, tr, ws.redo, ws.cnt; ndrange=np)
        nr = Int(Array(ws.cnt)[1])
        nr > 0 && _bm_redo_k!(be)(U, Zk, tr, ws.redo; ndrange=nr)
        ws.nredo[] += nr; ws.npairs[] += np
    else
        _bm_k!(be)(U, Zk, tr; ndrange=np)
    end
end
