# MUSIC2 GPU port, step 4b: block-sparse fine levels.
#
# A sparse level stores its cells in B^3 tiles (B = 16) addressed through a tile table; the kernels of the dense MG (m2g_mg.jl) are reused through
# the same `ld`/`st!` accessors (a `TA` is an AbstractArray whose getindex/setindex! resolve the tile).  The cell set D of a level is
#   D = (union of the interior tiles) intersected with the level box [0,n);
# every other cell of an allocated tile (ghost tiles = the 26-neighbourhood of the interior tiles, and the part of a partial tile beyond n) is a ghost cell.
# Ghost cells within NB=4 (Chebyshev) of D are filled from the parent exactly as the dense `interp_cf!` does for a box:
# tricubic for the whole shell, then the flux-corrected O7 override of the three face layers of every exposed face block (MUSIC interp_O7_fluxcorr).
# Only operators change, not their discretisation: the dense solver is the special case D = box.
#
# Reading a cell outside every allocated tile returns NaN (so a geometry that is too small contaminates the solution visibly instead of silently).
module M2GSP

using KernelAbstractions, Printf
import CUDA
const Adapt = CUDA.Adapt
const M2GIC = parentmodule(@__MODULE__).M2GIC
const MG = M2GIC.M2GMG
const ro = MG.M2GStore.ro        # read-only acquire (no write-back when the cache evicts it)
import .MG: Geo, NB, ld, st!, ld3, st3!, lap_apply, dims
const PROF = Ref(false)
const PROFT = Dict{String,Tuple{Float64,Int}}()
function launch(k, backend, nd, args...)
    if PROF[]
        KernelAbstractions.synchronize(backend); t0 = time()
        k(backend, 64)(args...; ndrange=nd); KernelAbstractions.synchronize(backend)
        nm = string(nameof(k)); a = get(PROFT, nm, (0.0, 0)); PROFT[nm] = (a[1] + time() - t0, a[2] + 1)
    else
        k(backend, 64)(args...; ndrange=nd)
    end
end
export TA, SLev, make_slev, full_tiles, alloc_ta, isdom, MGS, make_mgs, solve_sp!, solve_mixed_sp!, host_tiles!

# ------------------------------------------------------------------------------------------------------------------------------ tile array
struct TA{T,D<:AbstractArray{T,4},Tb<:AbstractArray{Int32,3}} <: AbstractArray{T,3}
    d::D
    tab::Tb
    tx0::Int32; ty0::Int32; tz0::Int32
    ntx::Int32; nty::Int32; ntz::Int32
    sh::Int32; ni::Int32
    nx::Int32; ny::Int32; nz::Int32
end
Adapt.adapt_structure(to, a::TA) = TA(Adapt.adapt(to, a.d), Adapt.adapt(to, a.tab), a.tx0, a.ty0, a.tz0, a.ntx, a.nty, a.ntz, a.sh, a.ni, a.nx, a.ny, a.nz)
Base.size(a::TA) = (Int(a.nz) + 2NB, Int(a.ny) + 2NB, Int(a.nx) + 2NB)
Base.IndexStyle(::Type{<:TA}) = IndexCartesian()

@inline function tslot(a::TA, tx, ty, tz)
    x = tx - Int(a.tx0) + 1; y = ty - Int(a.ty0) + 1; z = tz - Int(a.tz0) + 1
    (x < 1 || x > a.ntx || y < 1 || y > a.nty || z < 1 || z > a.ntz) && return 0
    @inbounds Int(a.tab[z, y, x])
end
@inline cslot(a::TA, i, j, k) = tslot(a, i >> a.sh, j >> a.sh, k >> a.sh)
@inline function Base.getindex(a::TA{T}, kp::Integer, jp::Integer, ip::Integer) where {T}
    i = ip - NB - 1; j = jp - NB - 1; k = kp - NB - 1
    s = cslot(a, i, j, k)
    s == 0 && return T(NaN)
    m = (1 << a.sh) - 1
    @inbounds a.d[(k&m)+1, (j&m)+1, (i&m)+1, s]
end
@inline function Base.setindex!(a::TA{T}, v, kp::Integer, jp::Integer, ip::Integer) where {T}
    i = ip - NB - 1; j = jp - NB - 1; k = kp - NB - 1
    s = cslot(a, i, j, k)
    s == 0 && return v
    m = (1 << a.sh) - 1
    @inbounds a.d[(k&m)+1, (j&m)+1, (i&m)+1, s] = v
    return v
end
isdom(::AbstractArray, i, j, k) = true
@inline function isdom(a::TA, i, j, k)
    (i >= 0 && j >= 0 && k >= 0 && i < a.nx && j < a.ny && k < a.nz) || return false
    s = cslot(a, i, j, k)
    return s > 0 && s <= a.ni
end
# a D cell within Chebyshev distance NB of (i,j,k)?
@inline function near_dom(a::TA, i, j, k)
    sh = a.sh; B = 1 << sh
    ilo = i - NB; ihi = i + NB; jlo = j - NB; jhi = j + NB; klo = k - NB; khi = k + NB
    for tx in (ilo>>sh):(ihi>>sh), ty in (jlo>>sh):(jhi>>sh), tz in (klo>>sh):(khi>>sh)
        s = tslot(a, tx, ty, tz)
        (s > 0 && s <= a.ni) || continue
        xl = max(ilo, tx << sh, 0); xh = min(ihi, (tx << sh) + B - 1, Int(a.nx) - 1)
        yl = max(jlo, ty << sh, 0); yh = min(jhi, (ty << sh) + B - 1, Int(a.ny) - 1)
        zl = max(klo, tz << sh, 0); zh = min(khi, (tz << sh) + B - 1, Int(a.nz) - 1)
        (xl <= xh && yl <= yh && zl <= zh) && return true
    end
    return false
end
dat(a::TA) = a.d
dat(a::AbstractArray) = a

# ------------------------------------------------------------------------------------------------------------------------------ host geometry
mutable struct SLev
    B::Int
    n::NTuple{3,Int}
    it::Vector{NTuple{3,Int}}          # interior tiles (tx,ty,tz) -> slots 1..ni
    gt::Vector{NTuple{3,Int}}          # ghost tiles
    lo::NTuple{3,Int}; nt::NTuple{3,Int}
    tab::Array{Int32,3}                # (tz,ty,tx)
    tabd::Any                          # device copy (set by alloc_ta)
    cl::Any                            # tile colour lists (device), built on demand
    ex::Dict{Symbol,Any}               # cached device lists (GS warp lists, ghost/face lists, ...)
    pr::UnitRange{Int}                 # processed interior slots (chunk levels of m2g_chunk.jl: halo tiles are interior but not processed); default all
end
full_tiles(n, B) = [(x, y, z) for z in 0:cld(n[3], B)-1, y in 0:cld(n[2], B)-1, x in 0:cld(n[1], B)-1] |> vec
function make_slev(n::NTuple{3,Int}, B::Int, tiles)
    all(iseven, n) || error("level box must be even")
    it = sort!(collect(tiles); by=t -> (t[3], t[2], t[1]))
    iset = Set(it); gset = Set{NTuple{3,Int}}()
    for t in it, dz in -1:1, dy in -1:1, dx in -1:1
        q = (t[1] + dx, t[2] + dy, t[3] + dz)
        q in iset || push!(gset, q)
    end
    gt = sort!(collect(gset); by=t -> (t[3], t[2], t[1]))
    all_ = vcat(it, gt)
    lo = ntuple(a -> minimum(t[a] for t in all_), 3); hi = ntuple(a -> maximum(t[a] for t in all_), 3)
    nt = ntuple(a -> hi[a] - lo[a] + 1, 3)
    tab = zeros(Int32, nt[3], nt[2], nt[1])
    for (s, t) in enumerate(all_); tab[t[3]-lo[3]+1, t[2]-lo[2]+1, t[1]-lo[1]+1] = s; end
    return SLev(B, n, it, gt, lo, nt, tab, nothing, nothing, Dict{Symbol,Any}(), 1:length(it))
end
ntiles(s::SLev) = length(s.it) + length(s.gt)
const REG = Dict{UInt,SLev}(); const REGLOCK = ReentrantLock()      # (the JIT warm-up task and the pipeline register tile tables concurrently)
reg_get(x) = lock(() -> REG[objectid(x)], REGLOCK)
const GSMODE = Ref(Symbol(get(ENV, "M2G_GS", "wave")))      # :wave = exact serial order restricted to D (bounding-box launches), :tile = in-tile serial order, tiles of one colour in parallel
function tile_lists!(be, s::SLev)
    s.cl !== nothing && return s.cl
    ls = ntuple(c -> [t for t in view(s.it, s.pr) if (t[1] + t[2] + t[3]) & 1 == c - 1], 2)
    mk(v) = (h = isempty(v) ? zeros(Int32, 3, 1) : Int32[t[q] for q in 1:3, t in v]; a = KernelAbstractions.allocate(be, Int32, size(h)...); copyto!(a, h); a)
    s.cl = (mk(ls[1]), mk(ls[2]), length(ls[1]), length(ls[2]))
    return s.cl
end
function alloc_ta(be, ::Type{T}, s::SLev) where {T}
    s.tabd === nothing && (s.tabd = KernelAbstractions.allocate(be, Int32, size(s.tab)...); copyto!(s.tabd, s.tab); lock(() -> (REG[objectid(s.tabd)] = s), REGLOCK))
    d = KernelAbstractions.zeros(be, T, s.B, s.B, s.B, ntiles(s))
    sh = trailing_zeros(s.B)
    return TA(d, s.tabd, Int32(s.lo[1]), Int32(s.lo[2]), Int32(s.lo[3]), Int32(s.nt[1]), Int32(s.nt[2]), Int32(s.nt[3]), Int32(sh), Int32(length(s.it)), Int32(s.n[1]), Int32(s.n[2]), Int32(s.n[3]))
end
similar_ta(a::TA, ::Type{T}) where {T} = TA(KernelAbstractions.zeros(KernelAbstractions.get_backend(a.d), T, size(a.d)...), a.tab, a.tx0, a.ty0, a.tz0, a.ntx, a.nty, a.ntz, a.sh, a.ni, a.nx, a.ny, a.nz)
similar_ta(a::TA) = similar_ta(a, eltype(a))
sim(a::TA) = similar_ta(a)
sim(a::AbstractArray) = similar(a)
cpy!(dst::TA, src::TA) = (copyto!(dst.d, src.d); dst)
cpy!(dst::AbstractArray, src::AbstractArray) = copyto!(dst, src)
zer!(a) = (fill!(dat(a), 0); a)

# ------------------------------------------------------------------------------------------------------------------------------ warp-per-tile Gauss-Seidel (step 4c)
# One warp owns one B=16 tile and runs the exact in-tile wave order of k_gs_tile! (colour 0/1 outer, wave t = (il>>1)+(jl>>1), whole k column of the colour serial)
# with the lanes compacted onto the active columns of the wave; tiles of one parity colour run in parallel (a tile's face neighbours have the other colour).
# Neighbour-tile slots are resolved once per tile; arithmetic is that of lap_apply (same expression order), so results are identical to k_gs_tile!.
struct SpR{D,N}
    d::D; s::Int32; nb::N          # nb = (xm,xp,ym,yp,zm,zp) slots of the face-neighbour tiles
end
struct DnR{D}
    d::D; i0::Int32; j0::Int32; z0::Int32
end
@inline function rd(r::SpR{D}, il, jl, kl) where {D}
    sl = il < 0 ? r.nb[1] : (il > 15 ? r.nb[2] : (jl < 0 ? r.nb[3] : (jl > 15 ? r.nb[4] : (kl < 0 ? r.nb[5] : (kl > 15 ? r.nb[6] : r.s)))))
    sl == 0 && return eltype(r.d)(NaN)
    @inbounds r.d[(kl&15)+1, (jl&15)+1, (il&15)+1, sl]
end
@inline function wr!(r::SpR, il, jl, kl, v)
    @inbounds r.d[kl+1, jl+1, il+1, r.s] = v
end
@inline rd(r::DnR, il, jl, kl) = @inbounds r.d[Int(r.z0) + kl + NB + 1, Int(r.j0) + jl + NB + 1, Int(r.i0) + il + NB + 1]
@inline wr!(r::DnR, il, jl, kl, v) = @inbounds r.d[Int(r.z0) + kl + NB + 1, Int(r.j0) + jl + NB + 1, Int(r.i0) + il + NB + 1] = v
@inline function lap_t(S, r, il, jl, kl)
    c = S(rd(r, il, jl, kl))
    s3 = (S(rd(r, il - 3, jl, kl)) - c) + (S(rd(r, il + 3, jl, kl)) - c) + (S(rd(r, il, jl - 3, kl)) - c) + (S(rd(r, il, jl + 3, kl)) - c) + (S(rd(r, il, jl, kl - 3)) - c) + (S(rd(r, il, jl, kl + 3)) - c)
    s2 = (S(rd(r, il - 2, jl, kl)) - c) + (S(rd(r, il + 2, jl, kl)) - c) + (S(rd(r, il, jl - 2, kl)) - c) + (S(rd(r, il, jl + 2, kl)) - c) + (S(rd(r, il, jl, kl - 2)) - c) + (S(rd(r, il, jl, kl + 2)) - c)
    s1 = (S(rd(r, il - 1, jl, kl)) - c) + (S(rd(r, il + 1, jl, kl)) - c) + (S(rd(r, il, jl - 1, kl)) - c) + (S(rd(r, il, jl + 1, kl)) - c) + (S(rd(r, il, jl, kl - 1)) - c) + (S(rd(r, il, jl, kl + 1)) - c)
    return (S(2) * s3 - S(27) * s2 + S(270) * s1) / S(180)
end
function k_gs_warp!(ud, fd, lst, nl, h2, c0, nx, ny, nz, dense::Val{DN}) where {DN}
    wt = ((CUDA.blockIdx().x - 1) << 2) + ((CUDA.threadIdx().x - 1) >> 5) + 1
    lane = (CUDA.threadIdx().x - 1) & 31
    if wt <= nl
        T = eltype(ud)
        tx = Int(lst[1, wt]); ty = Int(lst[2, wt]); tz = Int(lst[3, wt])
        if DN
            ru = DnR(ud, Int32(tx * 16), Int32(ty * 16), Int32(tz * 16)); rf = DnR(fd, Int32(tx * 16), Int32(ty * 16), Int32(tz * 16))
        else
            s = lst[4, wt]; nb = (lst[5, wt], lst[6, wt], lst[7, wt], lst[8, wt], lst[9, wt], lst[10, wt])
            ru = SpR(ud, s, nb); rf = SpR(fd, s, nb)
        end
        # anti-diagonal wavefront w = a + b + kk of the lattice (a = il>>1, b = jl>>1, kk = k pair index): every dependency of the serial order
        # (same colour, axis distance 2 -> one of a, b, kk differs by exactly 1) points to a lower w, so any linear extension gives the same result.
        for color in 0:1, w in 0:21
            for r in 0:7
                idx = lane + 32 * r
                ab = idx >> 2; sub = idx & 3
                a = ab >> 3; b = ab & 7; kk = w - a - b
                if kk >= 0 && kk <= 7
                    il = 2a + (sub & 1); jl = 2b + (sub >> 1)
                    kl = ((color + il + jl) & 1) + 2kk
                    i0 = tx * 16 + il; j0 = ty * 16 + jl; k = tz * 16 + kl
                    if i0 < nx && j0 < ny && k < nz
                        wr!(ru, il, jl, kl, rd(ru, il, jl, kl) + c0 * (lap_t(T, ru, il, jl, kl) + h2 * rd(rf, il, jl, kl)))
                    end
                end
            end
            CUDA.sync_warp()
        end
    end
    return nothing
end

# ---- shared-memory variant: one block (256 threads) per tile; tile + 3-cell face halo staged in shared memory (the stencil is axis-aligned: no edge/corner halo),
# the same anti-diagonal order; the L1/L2 traffic of 19 scattered loads per cell (the limit of the warp kernel) becomes one coalesced load/store per cell and sweep.
struct ShR{A}
    sh::A
end
@inline rd(r::ShR, il, jl, kl) = @inbounds r.sh[kl + 4, jl + 4, il + 4]
@inline wr!(r::ShR, il, jl, kl, v) = @inbounds r.sh[kl + 4, jl + 4, il + 4] = v
const SM_LD = 23
function tri_tables()
    tri = UInt16[]; offs = Int32[0]
    for w in 0:21
        for a in 0:7, b in 0:7, kk in 0:7
            a + b + kk == w && push!(tri, UInt16(a << 6 | b << 3 | kk))
        end
        push!(offs, Int32(length(tri)))
    end
    return tri, offs
end
@inline function load_tile!(sh, ru, tid)
    idx = tid
    while idx < 22 * 22 * 22
        kk = idx % 22; r = idx ÷ 22; jj = r % 22; ii = r ÷ 22
        il = ii - 3; jl = jj - 3; kl = kk - 3
        nout = ((il < 0) | (il > 15)) + ((jl < 0) | (jl > 15)) + ((kl < 0) | (kl > 15))
        nout <= 1 && (@inbounds sh[kk+1, jj+1, ii+1] = rd(ru, il, jl, kl))
        idx += 256
    end
end
function k_gs_smem!(ud, fd, lst, nl, h2, c0, nx, ny, nz, tri, offs, dense::Val{DN}) where {DN}
    wt = CUDA.blockIdx().x
    tid = CUDA.threadIdx().x - 1
    T = eltype(ud)
    sh = CUDA.CuDynamicSharedArray(T, (SM_LD, 22, 22))
    tx = Int(lst[1, wt]); ty = Int(lst[2, wt]); tz = Int(lst[3, wt])
    if DN
        ru = DnR(ud, Int32(tx * 16), Int32(ty * 16), Int32(tz * 16)); rf = DnR(fd, Int32(tx * 16), Int32(ty * 16), Int32(tz * 16))
    else
        s = lst[4, wt]; nb = (lst[5, wt], lst[6, wt], lst[7, wt], lst[8, wt], lst[9, wt], lst[10, wt])
        ru = SpR(ud, s, nb); rf = SpR(fd, s, nb)
    end
    rs = ShR(sh)
    load_tile!(sh, ru, tid)
    CUDA.sync_threads()
    for color in 0:1, w in 0:21
        lo = Int(offs[w+1]); n = 4 * (Int(offs[w+2]) - lo)
        idx = tid
        while idx < n
            q = Int(tri[lo + (idx >> 2) + 1]); sub = idx & 3
            a = q >> 6; b = (q >> 3) & 7; kk = q & 7
            il = 2a + (sub & 1); jl = 2b + (sub >> 1)
            kl = ((color + il + jl) & 1) + 2kk
            i0 = tx * 16 + il; j0 = ty * 16 + jl; k = tz * 16 + kl
            if i0 < nx && j0 < ny && k < nz
                wr!(rs, il, jl, kl, rd(rs, il, jl, kl) + c0 * (lap_t(T, rs, il, jl, kl) + h2 * rd(rf, il, jl, kl)))
            end
            idx += 256
        end
        CUDA.sync_threads()
    end
    idx = tid
    while idx < 4096
        kl = idx & 15; jl = (idx >> 4) & 15; il = idx >> 8
        wr!(ru, il, jl, kl, rd(rs, il, jl, kl))
        idx += 256
    end
    return nothing
end

# fused restrict-f / tLu / f_c update with the fine u tile staged in shared memory (8 laps per coarse cell read smem, not scattered global loads)
function k_fcfuse_smem!(fc, ffd, ufd, uc, lst, nl, ox, oy, oz, h2, nx, ny, nz)
    wt = CUDA.blockIdx().x; tid = CUDA.threadIdx().x - 1
    T = eltype(ufd)
    sh = CUDA.CuDynamicSharedArray(T, (SM_LD, 22, 22))
    tx = Int(lst[1, wt]); ty = Int(lst[2, wt]); tz = Int(lst[3, wt])
    s = lst[4, wt]; nb = (lst[5, wt], lst[6, wt], lst[7, wt], lst[8, wt], lst[9, wt], lst[10, wt])
    ru = SpR(ufd, s, nb); rff = SpR(ffd, s, nb); rs = ShR(sh)
    load_tile!(sh, ru, tid)
    CUDA.sync_threads()
    q = tid
    while q < 512
        ic = q >> 6; jc = (q >> 3) & 7; kc = q & 7
        il = 2ic; jl = 2jc; kl = 2kc
        ii = tx * 16 + il; jj = ty * 16 + jl; kk = tz * 16 + kl
        if ii < nx && jj < ny && kk < nz
            rf = T(0.125) * (rd(rff, il + 1, jl, kl) + rd(rff, il, jl + 1, kl) + rd(rff, il, jl, kl + 1) + rd(rff, il + 1, jl + 1, kl) +
                             rd(rff, il + 1, jl, kl + 1) + rd(rff, il + 1, jl + 1, kl + 1) + rd(rff, il, jl + 1, kl + 1) + rd(rff, il, jl, kl))
            sm = lap_t(T, rs, il, jl, kl) + lap_t(T, rs, il, jl, kl + 1) + lap_t(T, rs, il, jl + 1, kl) + lap_t(T, rs, il, jl + 1, kl + 1) +
                 lap_t(T, rs, il + 1, jl, kl) + lap_t(T, rs, il + 1, jl, kl + 1) + lap_t(T, rs, il + 1, jl + 1, kl) + lap_t(T, rs, il + 1, jl + 1, kl + 1)
            tl = T(0.125) * sm / h2
            ix = tx * 8 + ic + ox; iy = ty * 8 + jc + oy; iz = tz * 8 + kc + oz
            st!(fc, ix, iy, iz, rf + (tl - lap_apply(T, uc, ix, iy, iz) / (T(4) * h2)))
        end
        q += 256
    end
    return nothing
end
function launch_fcfuse_smem!(be, fc, ff::TA, uf::TA, uc, ox, oy, oz, h2)
    s = reg_get(uf.tab); a, ni = full_list!(be, s)
    T = eltype(uf.d); bytes = SM_LD * 22 * 22 * sizeof(T)
    kk = CUDA.@cuda launch = false k_fcfuse_smem!(fc, ff.d, uf.d, uc, a, ni, ox, oy, oz, h2, Int(uf.nx), Int(uf.ny), Int(uf.nz))
    CUDA.attributes(kk.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = bytes
    kk(fc, ff.d, uf.d, uc, a, ni, ox, oy, oz, h2, Int(uf.nx), Int(uf.ny), Int(uf.nz); threads=256, blocks=ni, shmem=bytes)
end
function full_list!(be, s::SLev)
    haskey(s.ex, :fl10) && return s.ex[:fl10]
    wl = warp_lists!(be, s)
    h = hcat(Array(wl[1][1])[:, 1:wl[1][2]], Array(wl[2][1])[:, 1:wl[2][2]])
    a = KernelAbstractions.allocate(be, Int32, size(h)...); copyto!(a, h)
    s.ex[:fl10] = (a, size(h, 2)); return s.ex[:fl10]
end
const FCSMEM = Ref(get(ENV, "M2G_FCSMEM", "1") == "1")
const GSSMEM = Ref(get(ENV, "M2G_GSSMEM", "1") == "1")
const TRIDEV = Dict{Any,Any}()
function launch_smem!(be, ud, fd, a, nl, h2, c0, nx, ny, nz, dn::Val)
    T = eltype(ud)
    tri, offs = get!(TRIDEV, be) do
        t, o = tri_tables(); ta = KernelAbstractions.allocate(be, UInt16, length(t)); copyto!(ta, t); oa = KernelAbstractions.allocate(be, Int32, length(o)); copyto!(oa, o); (ta, oa)
    end
    bytes = SM_LD * 22 * 22 * sizeof(T)
    kk = CUDA.@cuda launch = false k_gs_smem!(ud, fd, a, nl, h2, c0, nx, ny, nz, tri, offs, dn)
    CUDA.attributes(kk.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = bytes
    kk(ud, fd, a, nl, h2, c0, nx, ny, nz, tri, offs, dn; threads=256, blocks=nl, shmem=bytes)
end
# tile list for the warp GS: rows tx,ty,tz,slot,xm,xp,ym,yp,zm,zp ; tile parity colour tc
function warp_lists!(be, s::SLev)
    haskey(s.ex, :wl) && return s.ex[:wl]
    out = ntuple(tc -> begin
        v = [(sl, s.it[sl]) for sl in s.pr if (s.it[sl][1] + s.it[sl][2] + s.it[sl][3]) & 1 == tc - 1]
        h = zeros(Int32, 10, max(length(v), 1))
        sl_of(q) = (x = q[1] - s.lo[1] + 1; y = q[2] - s.lo[2] + 1; z = q[3] - s.lo[3] + 1; (x < 1 || x > s.nt[1] || y < 1 || y > s.nt[2] || z < 1 || z > s.nt[3]) ? 0 : Int(s.tab[z, y, x]))
        for (e, (sl, t)) in enumerate(v)
            h[1:4, e] .= (t[1], t[2], t[3], sl)
            h[5, e] = sl_of((t[1] - 1, t[2], t[3])); h[6, e] = sl_of((t[1] + 1, t[2], t[3]))
            h[7, e] = sl_of((t[1], t[2] - 1, t[3])); h[8, e] = sl_of((t[1], t[2] + 1, t[3]))
            h[9, e] = sl_of((t[1], t[2], t[3] - 1)); h[10, e] = sl_of((t[1], t[2], t[3] + 1))
        end
        a = KernelAbstractions.allocate(be, Int32, size(h)...); copyto!(a, h); (a, length(v))
    end, 2)
    s.ex[:wl] = out
    return out
end
const DENSE_WL = Dict{Tuple{Int,Int,Int},Any}()
function warp_lists_dense!(be, n::NTuple{3,Int})
    haskey(DENSE_WL, n) && return DENSE_WL[n]
    out = ntuple(tc -> begin
        v = [(x, y, z) for z in 0:n[3]÷16-1, y in 0:n[2]÷16-1, x in 0:n[1]÷16-1 if (x + y + z) & 1 == tc - 1]
        h = zeros(Int32, 10, max(length(v), 1)); for (e, t) in enumerate(v); h[1:3, e] .= t; end
        a = KernelAbstractions.allocate(be, Int32, size(h)...); copyto!(a, h); (a, length(v))
    end, 2)
    DENSE_WL[n] = out
    return out
end
const KINFO = Ref(get(ENV, "M2G_KINFO", "0") == "1"); const KINFO_DONE = Ref(false)
const GSWARP = Ref(get(ENV, "M2G_GSWARP", "1") == "1")
function gs_warp!(mg, L, u::TA, f, h2, c0)
    s = reg_get(u.tab); wl = warp_lists!(mg.backend, s)
    for tc in 1:2
        a, nl = wl[tc]; nl == 0 && continue
        if KINFO[] && !KINFO_DONE[]
            kk = CUDA.@cuda launch = false k_gs_warp!(u.d, f.d, a, nl, h2, c0, Int(u.nx), Int(u.ny), Int(u.nz), Val(false))
            @printf("[kinfo] k_gs_warp %s: regs %d local %d B shared %d B maxthreads %d\n", string(eltype(u)), CUDA.registers(kk), CUDA.memory(kk).local, CUDA.memory(kk).shared, CUDA.maxthreads(kk)); KINFO_DONE[] = true
        end
        GSSMEM[] ? launch_smem!(mg.backend, u.d, f.d, a, nl, h2, c0, Int(u.nx), Int(u.ny), Int(u.nz), Val(false)) :
        CUDA.@cuda threads = 128 blocks = cld(nl, 4) k_gs_warp!(u.d, f.d, a, nl, h2, c0, Int(u.nx), Int(u.ny), Int(u.nz), Val(false))
    end
end
function gs_warp!(mg, L, u::AbstractArray, f, h2, c0)
    g = mg.geo[L+1]; nx, ny, nz = g.n
    wl = warp_lists_dense!(mg.backend, g.n)
    for tc in 1:2
        a, nl = wl[tc]; nl == 0 && continue
        GSSMEM[] ? launch_smem!(mg.backend, u, f, a, nl, h2, c0, nx, ny, nz, Val(true)) :
        CUDA.@cuda threads = 128 blocks = cld(nl, 4) k_gs_warp!(u, f, a, nl, h2, c0, nx, ny, nz, Val(true))
    end
end
warp_ok(mg, u::TA) = GSWARP[] && mg.backend isa CUDA.CUDABackend && u.sh == 4
warp_ok(mg, u::AbstractArray) = GSWARP[] && GSMODE[] === :tile && mg.backend isa CUDA.CUDABackend && get(ENV, "M2G_GSDENSE", "1") == "1" && all(n -> n % 32 == 0, size(u) .- 2NB)

# ------------------------------------------------------------------------------------------------------------------------------ kernels (guarded copies of the dense kernels of m2g_mg.jl)
@kernel function k_gs_blk!(u, f, h2, c0, color, t, m, nq, nz)
    j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1
    Q = t - (i0 >> 1) - (j0 >> 1)
    if Q >= 0 && Q * m < nq
        T = eltype(u)
        par = mod(color - i0 - j0, 2)
        for q in Q*m:min(Q * m + m, nq)-1
            k = 2q + par
            if k < nz && isdom(u, i0, j0, k)
                st!(u, i0, j0, k, ld(u, i0, j0, k) + c0 * (lap_apply(T, u, i0, j0, k) + h2 * ld(f, i0, j0, k)))
            end
        end
    end
end
@kernel function k_gs_tile!(u, f, h2, c0, color, t, tl, B)
    g = @index(Global) - 1
    it = g ÷ (B * B) + 1; r = g % (B * B); jl = r ÷ B; il = r % B
    if t == (il >> 1) + (jl >> 1)
        T = eltype(u)
        tx = Int(tl[1, it]); ty = Int(tl[2, it]); tz = Int(tl[3, it])
        i0 = tx * B + il; j0 = ty * B + jl; z0 = tz * B
        kl = mod(color - i0 - j0 - z0, 2)
        while kl < B
            k = z0 + kl
            if isdom(u, i0, j0, k)
                st!(u, i0, j0, k, ld(u, i0, j0, k) + c0 * (lap_apply(T, u, i0, j0, k) + h2 * ld(f, i0, j0, k)))
            end
            kl += 2
        end
    end
end
@kernel function k_restrict!(V, v, ox, oy, oz)
    k, j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1; k0 = k - 1
    i2 = 2 * i0; j2 = 2 * j0; k2 = 2 * k0
    if isdom(v, i2, j2, k2)
        T = eltype(V)
        st!(V, i0 + ox, j0 + oy, k0 + oz, T(0.125) * (ld(v, i2 + 1, j2, k2) + ld(v, i2, j2 + 1, k2) + ld(v, i2, j2, k2 + 1) + ld(v, i2 + 1, j2 + 1, k2) +
                                                      ld(v, i2 + 1, j2, k2 + 1) + ld(v, i2 + 1, j2 + 1, k2 + 1) + ld(v, i2, j2 + 1, k2 + 1) + ld(v, i2, j2, k2)))
    end
end
@kernel function k_tlu!(tLu, uf, ox, oy, oz, h2)
    k, j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1; k0 = k - 1
    ii = 2 * i0; jj = 2 * j0; kk = 2 * k0
    if isdom(uf, ii, jj, kk)
        T = eltype(tLu)
        s = lap_apply(T, uf, ii, jj, kk) + lap_apply(T, uf, ii, jj, kk + 1) + lap_apply(T, uf, ii, jj + 1, kk) + lap_apply(T, uf, ii, jj + 1, kk + 1) +
            lap_apply(T, uf, ii + 1, jj, kk) + lap_apply(T, uf, ii + 1, jj, kk + 1) + lap_apply(T, uf, ii + 1, jj + 1, kk) + lap_apply(T, uf, ii + 1, jj + 1, kk + 1)
        st!(tLu, i0 + ox, j0 + oy, k0 + oz, T(0.125) * s / h2)
    end
end
@kernel function k_fcupd!(fc, tLu, uc, uf, ox, oy, oz, h2)
    k, j, i = @index(Global, NTuple)       # fine box / 2 : coarse covered cell (i-1+ox, ...)
    i0 = i - 1; j0 = j - 1; k0 = k - 1
    if isdom(uf, 2 * i0, 2 * j0, 2 * k0)
        ix = i0 + ox; iy = j0 + oy; iz = k0 + oz
        T = eltype(fc)
        st!(fc, ix, iy, iz, ld(fc, ix, iy, iz) + (ld(tLu, ix, iy, iz) - lap_apply(T, uc, ix, iy, iz) / (T(4) * h2)))
    end
end
@kernel function k_prolong_add!(uf, uc, ucsave, ox, oy, oz, nx2, ny2, nz2)
    k, j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1; k0 = k - 1
    if i0 < nx2 && j0 < ny2 && k0 < nz2 && isdom(uf, i0, j0, k0)
        p = (i0 >> 1) + ox; q = (j0 >> 1) + oy; r = (k0 >> 1) + oz
        st!(uf, i0, j0, k0, ld(uf, i0, j0, k0) + (ld(uc, p, q, r) - ld(ucsave, p, q, r)))
    end
end
@kernel function k_set0!(u)
    t = @index(Global)
    t == 1 && st!(u, 0, 0, 0, zero(eltype(u)))
end

# ------------------------------------------------------------------------------------------------------------------------------ tile-list launches (step 4c): no work on empty tiles
# Interior-tile list (rows tx,ty,tz,slot) of a level; all list kernels assume B = 16.
function itl!(be, s::SLev)
    haskey(s.ex, :itl) && return s.ex[:itl]
    s.B == 16 || error("tile-list kernels need B = 16")
    h = zeros(Int32, 4, max(length(s.pr), 1))
    for (e, sl) in enumerate(s.pr); t = s.it[sl]; h[:, e] .= (t[1], t[2], t[3], sl); end
    a = KernelAbstractions.allocate(be, Int32, size(h)...); copyto!(a, h)
    s.ex[:itl] = (a, length(s.pr))
    return s.ex[:itl]
end
itl_of(be, u::TA) = itl!(be, reg_get(u.tab))
# thread -> fine cell (global i0,j0,k0) of interior tile list `il` (4096 cells per tile), and -> coarse cell (512 per tile)
@inline function fcell(g, il)
    t = ((g - 1) >> 12) + 1; r = (g - 1) & 4095
    return Int(il[1, t]) * 16 + (r >> 8), Int(il[2, t]) * 16 + ((r >> 4) & 15), Int(il[3, t]) * 16 + (r & 15)
end
@inline function ccell(g, il)
    t = ((g - 1) >> 9) + 1; r = (g - 1) & 511
    return Int(il[1, t]) * 8 + (r >> 6), Int(il[2, t]) * 8 + ((r >> 3) & 7), Int(il[3, t]) * 8 + (r & 7)
end
nth(n, k) = n * k
@kernel function k_restrict_t!(V, us, v, il, ox, oy, oz)
    g = @index(Global)
    i0, j0, k0 = ccell(g, il)
    i2 = 2 * i0; j2 = 2 * j0; k2 = 2 * k0
    if isdom(v, i2, j2, k2)
        T = eltype(V)
        x = T(0.125) * (ld(v, i2 + 1, j2, k2) + ld(v, i2, j2 + 1, k2) + ld(v, i2, j2, k2 + 1) + ld(v, i2 + 1, j2 + 1, k2) +
                        ld(v, i2 + 1, j2, k2 + 1) + ld(v, i2 + 1, j2 + 1, k2 + 1) + ld(v, i2, j2 + 1, k2 + 1) + ld(v, i2, j2, k2))
        st!(V, i0 + ox, j0 + oy, k0 + oz, x)
        st!(us, i0 + ox, j0 + oy, k0 + oz, x)
    end
end
# fused: restrict f, tLu, f_c update   fc = R(ff) + (tLu - apply(uc)/(4 h2))   (k_restrict! + k_tlu! + k_fcupd!, same expressions)
@kernel function k_fcfuse_t!(fc, ff, uf, uc, il, ox, oy, oz, h2)
    g = @index(Global)
    i0, j0, k0 = ccell(g, il)
    ii = 2 * i0; jj = 2 * j0; kk = 2 * k0
    if isdom(uf, ii, jj, kk)
        T = eltype(fc)
        rf = T(0.125) * (ld(ff, ii + 1, jj, kk) + ld(ff, ii, jj + 1, kk) + ld(ff, ii, jj, kk + 1) + ld(ff, ii + 1, jj + 1, kk) +
                         ld(ff, ii + 1, jj, kk + 1) + ld(ff, ii + 1, jj + 1, kk + 1) + ld(ff, ii, jj + 1, kk + 1) + ld(ff, ii, jj, kk))
        s = lap_apply(T, uf, ii, jj, kk) + lap_apply(T, uf, ii, jj, kk + 1) + lap_apply(T, uf, ii, jj + 1, kk) + lap_apply(T, uf, ii, jj + 1, kk + 1) +
            lap_apply(T, uf, ii + 1, jj, kk) + lap_apply(T, uf, ii + 1, jj, kk + 1) + lap_apply(T, uf, ii + 1, jj + 1, kk) + lap_apply(T, uf, ii + 1, jj + 1, kk + 1)
        tl = T(0.125) * s / h2
        ix = i0 + ox; iy = j0 + oy; iz = k0 + oz
        st!(fc, ix, iy, iz, rf + (tl - lap_apply(T, uc, ix, iy, iz) / (T(4) * h2)))
    end
end
@kernel function k_prolong_t!(uf, uc, ucsave, il, ox, oy, oz, nx2, ny2, nz2)
    g = @index(Global)
    i0, j0, k0 = fcell(g, il)
    if i0 < nx2 && j0 < ny2 && k0 < nz2 && isdom(uf, i0, j0, k0)
        p = (i0 >> 1) + ox; q = (j0 >> 1) + oy; r = (k0 >> 1) + oz
        st!(uf, i0, j0, k0, ld(uf, i0, j0, k0) + (ld(uc, p, q, r) - ld(ucsave, p, q, r)))
    end
end
@kernel function k_resfield_t!(r, u, f, il, h2)
    g = @index(Global)
    i0, j0, k0 = fcell(g, il)
    if isdom(u, i0, j0, k0)
        st!(r, i0, j0, k0, eltype(r)(Float64(ld(f, i0, j0, k0)) + lap_apply(Float64, u, i0, j0, k0) / h2))
    end
end
@kernel function k_addcorr_t!(u, e, il)
    g = @index(Global)
    i0, j0, k0 = fcell(g, il)
    if isdom(u, i0, j0, k0)
        st!(u, i0, j0, k0, Float64(ld(u, i0, j0, k0)) + Float64(ld(e, i0, j0, k0)))
    end
end
# psi statistics: one thread per (tile, column); partial sums in per-thread slots
@kernel function k_psi_t!(sd, su, sr, sf, u, up, f, uf, il, h2, ox, oy, oz, nxf, nyf, nzf, hasf)
    g = @index(Global)
    t = ((g - 1) >> 8) + 1; r = (g - 1) & 255
    i0 = Int(il[1, t]) * 16 + (r >> 4); j0 = Int(il[2, t]) * 16 + (r & 15); z0 = Int(il[3, t]) * 16
    d = 0.0; q = 0.0; rs = 0.0; w = 0.0
    for kl in 0:15
        k0 = z0 + kl
        isdom(u, i0, j0, k0) || continue
        if hasf
            ci = 2 * (i0 - ox); cj = 2 * (j0 - oy); ck = 2 * (k0 - oz)
            (ci >= 0 && cj >= 0 && ck >= 0 && ci < nxf && cj < nyf && ck < nzf && isdom(uf, ci, cj, ck)) && continue
        end
        for (di, dj, dk) in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
            gn = g6d(u, i0, j0, k0, di, dj, dk); go = g6d(up, i0, j0, k0, di, dj, dk)
            d += (gn - go)^2; q += gn^2
        end
        fv = Float64(ld(f, i0, j0, k0))
        res = (lap_apply(Float64, u, i0, j0, k0) + h2 * fv) / h2
        rs += res * res; w += fv * fv
    end
    sd[g] = d; su[g] = q; sr[g] = rs; sf[g] = w
end

# ghost lists: ghost tiles (and partial interior tiles) with a 26-neighbourhood bit mask of interior neighbours; `exact` slots use the generic near_dom test
function ghost_list!(be, s::SLev)
    haskey(s.ex, :gl) && return s.ex[:gl]
    nx, ny, nz = s.n; B = s.B
    isint(q) = (x = q[1] - s.lo[1] + 1; y = q[2] - s.lo[2] + 1; z = q[3] - s.lo[3] + 1; !(x < 1 || x > s.nt[1] || y < 1 || y > s.nt[2] || z < 1 || z > s.nt[3]) && 0 < s.tab[z, y, x] <= length(s.it))
    partial(t) = (t[1] + 1) * B > nx || (t[2] + 1) * B > ny || (t[3] + 1) * B > nz
    ent = Tuple{NTuple{3,Int},Int,Int}[]       # (tile, slot, flags: bits 0..26 neighbour mask, bit 27 exact)
    nit = length(s.it)
    for (e, t) in enumerate(vcat(s.it, s.gt))
        isi = e <= nit
        isi && !partial(t) && continue
        m = 0; ex = isi
        for dz in -1:1, dy in -1:1, dx in -1:1
            (dx == 0 && dy == 0 && dz == 0) && continue
            q = (t[1] + dx, t[2] + dy, t[3] + dz)
            if isint(q); m |= 1 << ((dx + 1) + 3 * (dy + 1) + 9 * (dz + 1)); partial(q) && (ex = true); end
        end
        (m == 0 && !isi) && continue
        push!(ent, (t, e, m | (ex ? 1 << 27 : 0)))
    end
    h = zeros(Int32, 5, max(length(ent), 1))
    for (e, (t, sl, m)) in enumerate(ent); h[:, e] .= (t[1], t[2], t[3], sl, m); end
    a = KernelAbstractions.allocate(be, Int32, size(h)...); copyto!(a, h)
    s.ex[:gl] = (a, length(ent))
    return s.ex[:gl]
end
@kernel function k_cubic_l!(u, V, gl, ox, oy, oz)
    g = @index(Global)
    e = ((g - 1) >> 12) + 1; r = (g - 1) & 4095
    il_ = r >> 8; jl_ = (r >> 4) & 15; kl_ = r & 15
    i0 = Int(gl[1, e]) * 16 + il_; j0 = Int(gl[2, e]) * 16 + jl_; k0 = Int(gl[3, e]) * 16 + kl_
    if i0 >= -NB && j0 >= -NB && k0 >= -NB && i0 < Int(u.nx) + NB && j0 < Int(u.ny) + NB && k0 < Int(u.nz) + NB
        m = Int(gl[5, e])
        ok = false
        if (m >> 27) & 1 == 1
            ok = !isdom(u, i0, j0, k0) && near_dom(u, i0, j0, k0)
        else
            for dz in -1:1, dy in -1:1, dx in -1:1
                (m >> ((dx + 1) + 3 * (dy + 1) + 9 * (dz + 1))) & 1 == 1 || continue
                (dx == -1 ? il_ < NB : (dx == 1 ? il_ >= 16 - NB : true)) && (dy == -1 ? jl_ < NB : (dy == 1 ? jl_ >= 16 - NB : true)) && (dz == -1 ? kl_ < NB : (dz == 1 ? kl_ >= 16 - NB : true)) && (ok = true)
            end
        end
        ok && st!(u, i0, j0, k0, MG.interp_cubic(V, (i0 >> 1) + ox, (j0 >> 1) + oy, (k0 >> 1) + oz, i0 & 1, j0 & 1, k0 & 1))
    end
end
# exposed face blocks per (d, side): rows (a0, b0, p)
function face_lists!(be, s::SLev)
    haskey(s.ex, :fl) && return s.ex[:fl]
    B = s.B; n = s.n; nit = length(s.it)
    function hdom(i, j, k)
        (i >= 0 && j >= 0 && k >= 0 && i < n[1] && j < n[2] && k < n[3]) || return false
        x = (i >> 4) - s.lo[1] + 1; y = (j >> 4) - s.lo[2] + 1; z = (k >> 4) - s.lo[3] + 1
        (x < 1 || x > s.nt[1] || y < 1 || y > s.nt[2] || z < 1 || z > s.nt[3]) && return false
        sl = s.tab[z, y, x]; return sl > 0 && sl <= nit
    end
    P(d, p, a, b) = d == 1 ? (p, a, b) : (d == 2 ? (a, p, b) : (a, b, p))
    out = Dict{Tuple{Int,Int},Any}()
    for d in 1:3, side in (-1, 1)
        A = d == 1 ? 2 : 1; Bq = d == 3 ? 2 : 3
        rows = NTuple{3,Int32}[]
        for t in s.it
            p = side < 0 ? t[d] * B : min((t[d] + 1) * B, n[d])
            for a0 in t[A]*B:2:t[A]*B+B-1, b0 in t[Bq]*B:2:t[Bq]*B+B-1
                ok = side < 0 ? (p < n[d] && hdom(P(d, p, a0, b0)...) && !hdom(P(d, p - 1, a0, b0)...)) : (p > 0 && hdom(P(d, p - 1, a0, b0)...) && !hdom(P(d, p, a0, b0)...))
                ok && push!(rows, (Int32(a0), Int32(b0), Int32(p)))
            end
        end
        h = zeros(Int32, 3, max(length(rows), 1)); for (e, r) in enumerate(rows); h[:, e] .= r; end
        a = KernelAbstractions.allocate(be, Int32, size(h)...); copyto!(a, h)
        out[(d, side)] = (a, length(rows))
    end
    s.ex[:fl] = out
    return out
end
@kernel function k_flux_l!(u, utop, fl, d, side, offN, offA, offB, ffac)
    e = @index(Global)
    T = eltype(u)
    a0 = Int(fl[1, e]); b0 = Int(fl[2, e]); p = Int(fl[3, e])
    at = (a0 >> 1) + offA; bt = (b0 >> 1) + offB
    ntop = side < 0 ? (p >> 1) + offN - 1 : (p >> 1) + offN
    for j in 0:1, k in 0:1
        Wj = j == 0 ? MG.W6M : MG.W6P
        Wk = k == 0 ? MG.W6M : MG.W6P
        h0 = MG.uhat_pl(utop, d, side < 0 ? ntop - 2 : ntop, at, bt, Wj, Wk)
        h1 = MG.uhat_pl(utop, d, side < 0 ? ntop - 1 : ntop + 1, at, bt, Wj, Wk)
        h2 = MG.uhat_pl(utop, d, side < 0 ? ntop : ntop + 2, at, bt, Wj, Wk)
        a = a0 + j; b = b0 + k
        if side < 0
            f3 = ld3(u, d, p, a, b); f4 = ld3(u, d, p + 1, a, b); f5 = ld3(u, d, p + 2, a, b); f6 = ld3(u, d, p + 3, a, b)
            st3!(u, d, p - 1, a, b, MG.dot7(MG.WL1, h0, h1, h2, f3, f4, f5, f6) |> T)
            st3!(u, d, p - 2, a, b, MG.dot7(MG.WL2, h0, h1, h2, f3, f4, f5, f6) |> T)
            st3!(u, d, p - 3, a, b, MG.dot7(MG.WL3, h0, h1, h2, f3, f4, f5, f6) |> T)
        else
            g0 = ld3(u, d, p - 4, a, b); g1 = ld3(u, d, p - 3, a, b); g2 = ld3(u, d, p - 2, a, b); g3 = ld3(u, d, p - 1, a, b)
            st3!(u, d, p, a, b, MG.dot7(MG.WL1, h2, h1, h0, g3, g2, g1, g0) |> T)
            st3!(u, d, p + 1, a, b, MG.dot7(MG.WL2, h2, h1, h0, g3, g2, g1, g0) |> T)
            st3!(u, d, p + 2, a, b, MG.dot7(MG.WL3, h2, h1, h0, g3, g2, g1, g0) |> T)
        end
    end
    fine = zero(T)
    for j in 0:1, k in 0:1
        fine += side < 0 ? MG.lflux(d, -1, u, p, a0 + j, b0 + k) : MG.lflux(d, +1, u, p, a0 + j, b0 + k)
    end
    fine /= T(4)
    coarse = side < 0 ? MG.lflux(d, -1, utop, ntop + 1, at, bt) / T(2) : MG.lflux(d, +1, utop, ntop, at, bt) / T(2)
    dflux = coarse - fine
    for j in 0:1, k in 0:1
        a = a0 + j; b = b0 + k
        if side < 0
            for l in 1:3
                st3!(u, d, p - l, a, b, ld3(u, d, p - l, a, b) + ffac * dflux)
            end
        else
            for l in 0:2
                st3!(u, d, p + l, a, b, ld3(u, d, p + l, a, b) + ffac * dflux)
            end
        end
    end
end

# ---- ghost fill: tricubic over the whole NB shell
@kernel function k_cubic_sp!(u, V, ox, oy, oz)
    k, j, i = @index(Global, NTuple)       # padded box (nz+2NB, ny+2NB, nx+2NB) from -NB
    i0 = i - 1 - NB; j0 = j - 1 - NB; k0 = k - 1 - NB
    if cslot(u, i0, j0, k0) > 0 && !isdom(u, i0, j0, k0) && near_dom(u, i0, j0, k0)
        st!(u, i0, j0, k0, MG.interp_cubic(V, (i0 >> 1) + ox, (j0 >> 1) + oy, (k0 >> 1) + oz, i0 & 1, j0 & 1, k0 & 1))
    end
end
# ---- flux-corrected O7 override of one exposed face block (body of MG.k_flux!, generalised from the box faces to any tile boundary p)
# thread = (ib, ia, pl): transverse 2x2 block (a0,b0) and candidate interface plane p (multiple of B, or n_d).  side < 0: p = first interior plane (cell p-1 outside);
# side > 0: p = first outside plane (cell p-1 interior).
@kernel function k_flux_sp!(u, utop, d, side, offN, offA, offB, ffac, B, nplane)
    ib, ia, pl = @index(Global, NTuple)
    T = eltype(u)
    a0 = 2 * (ia - 1); b0 = 2 * (ib - 1)
    nN = d == 1 ? Int(u.nx) : (d == 2 ? Int(u.ny) : Int(u.nz))
    p = min((pl - 1) * B, nN)
    # exposed face?  (4 cells of the block on the interior side, neighbour plane outside)
    ok = false
    if side < 0
        ok = p < nN && isdom(u, d == 1 ? p : a0, d == 2 ? p : (d == 1 ? a0 : b0), d == 3 ? p : b0) && !isdom(u, d == 1 ? p - 1 : a0, d == 2 ? p - 1 : (d == 1 ? a0 : b0), d == 3 ? p - 1 : b0)
    else
        ok = p > 0 && isdom(u, d == 1 ? p - 1 : a0, d == 2 ? p - 1 : (d == 1 ? a0 : b0), d == 3 ? p - 1 : b0) && !isdom(u, d == 1 ? p : a0, d == 2 ? p : (d == 1 ? a0 : b0), d == 3 ? p : b0)
    end
    if ok
        at = (a0 >> 1) + offA; bt = (b0 >> 1) + offB
        ntop = side < 0 ? (p >> 1) + offN - 1 : (p >> 1) + offN
        for j in 0:1, k in 0:1
            Wj = j == 0 ? MG.W6M : MG.W6P
            Wk = k == 0 ? MG.W6M : MG.W6P
            h0 = MG.uhat_pl(utop, d, side < 0 ? ntop - 2 : ntop, at, bt, Wj, Wk)
            h1 = MG.uhat_pl(utop, d, side < 0 ? ntop - 1 : ntop + 1, at, bt, Wj, Wk)
            h2 = MG.uhat_pl(utop, d, side < 0 ? ntop : ntop + 2, at, bt, Wj, Wk)
            a = a0 + j; b = b0 + k
            if side < 0
                f3 = ld3(u, d, p, a, b); f4 = ld3(u, d, p + 1, a, b); f5 = ld3(u, d, p + 2, a, b); f6 = ld3(u, d, p + 3, a, b)
                st3!(u, d, p - 1, a, b, MG.dot7(MG.WL1, h0, h1, h2, f3, f4, f5, f6) |> T)
                st3!(u, d, p - 2, a, b, MG.dot7(MG.WL2, h0, h1, h2, f3, f4, f5, f6) |> T)
                st3!(u, d, p - 3, a, b, MG.dot7(MG.WL3, h0, h1, h2, f3, f4, f5, f6) |> T)
            else
                g0 = ld3(u, d, p - 4, a, b); g1 = ld3(u, d, p - 3, a, b); g2 = ld3(u, d, p - 2, a, b); g3 = ld3(u, d, p - 1, a, b)
                st3!(u, d, p, a, b, MG.dot7(MG.WL1, h2, h1, h0, g3, g2, g1, g0) |> T)
                st3!(u, d, p + 1, a, b, MG.dot7(MG.WL2, h2, h1, h0, g3, g2, g1, g0) |> T)
                st3!(u, d, p + 2, a, b, MG.dot7(MG.WL3, h2, h1, h0, g3, g2, g1, g0) |> T)
            end
        end
        fine = zero(T)
        for j in 0:1, k in 0:1
            fine += side < 0 ? MG.lflux(d, -1, u, p, a0 + j, b0 + k) : MG.lflux(d, +1, u, p, a0 + j, b0 + k)
        end
        fine /= T(4)
        coarse = side < 0 ? MG.lflux(d, -1, utop, ntop + 1, at, bt) / T(2) : MG.lflux(d, +1, utop, ntop, at, bt) / T(2)
        dflux = coarse - fine
        for j in 0:1, k in 0:1
            a = a0 + j; b = b0 + k
            if side < 0
                for l in 1:3
                    st3!(u, d, p - l, a, b, ld3(u, d, p - l, a, b) + ffac * dflux)
                end
            else
                for l in 0:2
                    st3!(u, d, p + l, a, b, ld3(u, d, p + l, a, b) + ffac * dflux)
                end
            end
        end
    end
end
const LISTS = Ref(get(ENV, "M2G_LISTS", "1") == "1")
interp_cf_sp!(mg, L::Int; cubic::Bool=true) = interp_cf_ta!(mg, L, mg.u[L+1], ro(mg.u, L); cubic)
function interp_cf_ta!(mg, L::Int, uf, uc; cubic::Bool=true)
    gf = mg.geo[L+1]
    be = mg.backend; nx, ny, nz = gf.n; ox, oy, oz = gf.off
    if LISTS[] && uf.sh == 4
        s = reg_get(uf.tab)
        if cubic
            gl, ng = ghost_list!(be, s)
            ng > 0 && launch(k_cubic_l!, be, ng * 4096, uf, uc, gl, ox, oy, oz)
        end
        (ox == 0 && oy == 0 && oz == 0) && return
        fl = face_lists!(be, s)
        for d in 1:3, side in (-1, +1)
            A, Bq = d == 1 ? (2, 3) : (d == 2 ? (1, 3) : (1, 2))
            lst, m = fl[(d, side)]
            m > 0 && launch(k_flux_l!, be, m, uf, uc, lst, d, side, gf.off[d], gf.off[A], gf.off[Bq], mg.ffac)
        end
        return
    end
    launch(k_cubic_sp!, be, size(uf), uf, uc, ox, oy, oz)
    (ox == 0 && oy == 0 && oz == 0) && return
    B = 1 << Int(uf.sh)
    for d in 1:3, side in (-1, +1)
        A, Bq = d == 1 ? (2, 3) : (d == 2 ? (1, 3) : (1, 2))
        nA = gf.n[A]; nBq = gf.n[Bq]; nd = gf.n[d]
        npl = cld(nd, B) + 1
        launch(k_flux_sp!, be, (nBq ÷ 2, nA ÷ 2, npl), uf, uc, d, side, gf.off[d], gf.off[A], gf.off[Bq], mg.ffac, B, npl)
    end
end
interp_cf!(mg, L; cubic::Bool=true) = mg.u[L+1] isa TA ? interp_cf_sp!(mg, L; cubic) : MG.interp_cf!(mg, L)

# ------------------------------------------------------------------------------------------------------------------------------ multigrid (sparse-aware copy of MG.twogrid!/solve!)
mutable struct MGS{B}
    mg::MG.MG{Vector{Any},B}      # u, f, usave, tLu, uprev: per level (index L+1), dense arrays or TA
end

function make_mgs(backend, ::Type{T}, lmin, lmax, geos::Dict{Int,Geo}, slev::Dict{Int,SLev}; npre=3, npost=3, role::Symbol=:full) where {T}
    geo = Geo[]
    for L in 0:lmax
        push!(geo, L < lmin ? Geo((1 << L, 1 << L, 1 << L), (0, 0, 0)) : geos[L])
    end
    function mk(L)
        g = geo[L+1]
        haskey(slev, L) && return alloc_ta(backend, T, slev[L])
        return KernelAbstractions.zeros(backend, T, dims(g)...)
    end
    fields() = Any[mk(L) for L in 0:lmax]
    dummy() = Any[KernelAbstractions.zeros(backend, T, 1, 1, 1) for L in 0:lmax]
    # role :f64 = the Float64 iterate of the mixed-precision scheme (u, f, uprev only), :f32 = its Float32 correction hierarchy (u, f, usave, tLu), :full = a plain MG
    u = fields(); f = fields()
    # tLu is only used by the dense twogrid path; the sparse path fuses it into k_fcfuse (no array)
    tlf() = Any[(haskey(slev, L) && LISTS[]) ? KernelAbstractions.zeros(backend, T, 1, 1, 1) : mk(L) for L in 0:lmax]
    us = role == :f64 ? dummy() : Any[L == lmax ? KernelAbstractions.zeros(backend, T, 1, 1, 1) : mk(L) for L in 0:lmax]; tl = role == :f64 ? dummy() : tlf(); up = role == :f32 ? dummy() : fields()
    mg = MG.MG{Vector{Any},typeof(backend)}(backend, lmin, lmax, geo, u, f, us, tl, up, npre, npost, (nothing, nothing, nothing), Float32(180 / 222))
    return mg
end

function gauss_seidel!(mg, L::Int)
    g = mg.geo[L+1]; u = mg.u[L+1]; f = ro(mg.f, L+1)
    T = eltype(u)
    h2 = T(exp2(-2.0 * L)); c0 = T(180 / 1470)
    nx, ny, nz = g.n
    if GSMODE[] === :tile && warp_ok(mg, u)
        PROF[] && KernelAbstractions.synchronize(mg.backend)
        t0 = time(); gs_warp!(mg, L, u, f, h2, c0)
        if PROF[]; KernelAbstractions.synchronize(mg.backend); a = get(PROFT, "gs_warp", (0.0, 0)); PROFT["gs_warp"] = (a[1] + time() - t0, a[2] + 1); end
        return
    end
    if GSMODE[] === :tile && u isa TA
        s = reg_get(u.tab); B = s.B; cl = tile_lists!(mg.backend, s)
        for tc in 0:1, color in 0:1
            nl = cl[3+tc]; nl == 0 && continue
            for t in 0:B-2
                launch(k_gs_tile!, mg.backend, nl * B * B, u, f, h2, c0, color, t, cl[tc+1], B)
            end
        end
        return
    end
    m = MG.GS_M[]; nq = (nz + 1) >> 1; nQ = cld(nq, m)
    for color in 0:1, t in 0:((nx - 1) >> 1)+((ny - 1) >> 1)+nQ-1
        launch(k_gs_blk!, mg.backend, (ny, nx), u, f, h2, c0, color, t, m, nq, nz)
    end
end
const CACHE_CUBIC = Ref(get(ENV, "M2G_CACHECUBIC", "1") == "1")

# ------------------------------------------------------------------------------------------------------------------------------ defect-form smoothing (step 4c, precision)
# The nu sweeps of one smoothing visit are GS on u + delta with the defect d = h2 f + apply(u0) frozen:  delta <- delta + c0 (apply(delta) + d).  In exact arithmetic this is
# the same sweep as the plain GS on u (apply is linear; the ghost cells of delta = the flux-corrected face layers of delta with a zero parent, the cubic part is constant).
# d is evaluated once per visit in Float64, the sweeps run in Float32 on delta (|delta| ~ the update size, so ulp(delta) is far below the update: the absolute-ulp floor of a
# Float32 u / correction hierarchy, ulp(e) > c0 h2 f at fine levels, cannot occur); u += delta in Float64.
function k_defect_smem!(dd, ufd, ffd, lst, nl, h2, nx, ny, nz)
    wt = CUDA.blockIdx().x; tid = CUDA.threadIdx().x - 1
    T = eltype(ufd)
    sh = CUDA.CuDynamicSharedArray(T, (SM_LD, 22, 22))
    tx = Int(lst[1, wt]); ty = Int(lst[2, wt]); tz = Int(lst[3, wt])
    s = lst[4, wt]; nb = (lst[5, wt], lst[6, wt], lst[7, wt], lst[8, wt], lst[9, wt], lst[10, wt])
    ru = SpR(ufd, s, nb); rff = SpR(ffd, s, nb); rs = ShR(sh); rd_ = SpR(dd, s, nb)
    load_tile!(sh, ru, tid)
    CUDA.sync_threads()
    idx = tid
    while idx < 4096
        kl = idx & 15; jl = (idx >> 4) & 15; il = idx >> 8
        i0 = tx * 16 + il; j0 = ty * 16 + jl; k = tz * 16 + kl
        v = (i0 < nx && j0 < ny && k < nz) ? lap_t(T, rs, il, jl, kl) + h2 * rd(rff, il, jl, kl) : zero(T)
        wr!(rd_, il, jl, kl, eltype(dd)(v))
        idx += 256
    end
    return nothing
end
const DEFWS = Dict{Tuple{UInt,Int},Any}()
const DEFECT = Ref(get(ENV, "M2G_DEFECT", "0") == "1")
# The workspaces d, dl (Float32, level size) and zp (the all-zero parent of the flux pass) are SHARED by all levels of an mg (a smoothing visit uses one level at a time; dl is zeroed per visit,
# d is overwritten on the interior tiles and zeroed here, zp is never written): sized by the largest level instead of the sum over levels (L28: 7.5 GB -> 3.4 GB).
const DEFSH = Dict{Tuple{UInt,Symbol},Any}()
function ta_shared(u::TA, buf)
    d = reshape(view(buf, 1:length(u.d)), size(u.d))
    return TA(d, u.tab, u.tx0, u.ty0, u.tz0, u.ntx, u.nty, u.ntz, u.sh, u.ni, u.nx, u.ny, u.nz)
end
function def_ws!(mg, L)
    key = (objectid(mg), L)
    haskey(DEFWS, key) && return DEFWS[key]
    be = mg.backend
    if !haskey(DEFSH, (objectid(mg), :d))
        nd = 0; nz = 0; nzd = 0
        for l in mg.lmin+1:mg.lmax
            u = mg.u[l+1]; u isa TA || continue; nd = max(nd, length(u.d))
            uc = mg.u[l]; uc isa TA ? (nz = max(nz, length(uc.d))) : (nzd = max(nzd, length(uc)))
        end
        DEFSH[(objectid(mg), :d)] = KernelAbstractions.zeros(be, Float32, nd)
        DEFSH[(objectid(mg), :dl)] = KernelAbstractions.zeros(be, Float32, nd)
        DEFSH[(objectid(mg), :zp)] = KernelAbstractions.zeros(be, Float32, nz)
        DEFSH[(objectid(mg), :zpd)] = KernelAbstractions.zeros(be, Float32, nzd)
    end
    u = mg.u[L+1]; uc = mg.u[L]
    zp = uc isa TA ? ta_shared(uc, DEFSH[(objectid(mg), :zp)]) : reshape(view(DEFSH[(objectid(mg), :zpd)], 1:length(uc)), size(uc))
    DEFWS[key] = (ta_shared(u, DEFSH[(objectid(mg), :d)]), ta_shared(u, DEFSH[(objectid(mg), :dl)]), zp)
    return DEFWS[key]
end
function flux_pass!(mg, L, uf, uc)
    be = mg.backend; gf = mg.geo[L+1]; ox, oy, oz = gf.off
    (ox == 0 && oy == 0 && oz == 0) && return
    s = reg_get(uf.tab); fl = face_lists!(be, s)
    for d in 1:3, side in (-1, +1)
        A, Bq = d == 1 ? (2, 3) : (d == 2 ? (1, 3) : (1, 2))
        lst, m = fl[(d, side)]
        m > 0 && launch(k_flux_l!, be, m, uf, uc, lst, d, side, gf.off[d], gf.off[A], gf.off[Bq], mg.ffac)
    end
end
function smooth_defect!(mg, L::Int, nsweep::Int)
    be = mg.backend; u = mg.u[L+1]; f = ro(mg.f, L+1); g = mg.geo[L+1]
    d, dl, zp = def_ws!(mg, L)
    zer!(d)
    interp_cf!(mg, L)
    s = reg_get(u.tab); a, ni = full_list!(be, s)
    h2 = exp2(-2.0 * L); T32 = Float32
    bytes = SM_LD * 22 * 22 * sizeof(Float64)
    kk = CUDA.@cuda launch = false k_defect_smem!(d.d, u.d, f.d, a, ni, h2, Int(u.nx), Int(u.ny), Int(u.nz))
    CUDA.attributes(kk.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = bytes
    kk(d.d, u.d, f.d, a, ni, h2, Int(u.nx), Int(u.ny), Int(u.nz); threads=256, blocks=ni, shmem=bytes)
    zer!(dl)
    c0 = T32(180 / 1470)
    for sw in 1:nsweep
        sw > 1 && flux_pass!(mg, L, dl, zp)
        gs_warp_args!(mg, dl, d, T32(1), c0)
    end
    il, nI = itl_of(be, u)
    launch(k_addcorr_t!, be, nI * 4096, u, dl, il)
    flux_pass!(mg, L, u, ro(mg.u, L))        # ghosts consistent with the new u (the plain path leaves them one sweep stale)
end
function gs_warp_args!(mg, u::TA, f::TA, h2, c0)
    s = reg_get(u.tab); wl = warp_lists!(mg.backend, s)
    for tc in 1:2
        a, nl = wl[tc]; nl == 0 && continue
        launch_smem!(mg.backend, u.d, f.d, a, nl, h2, c0, Int(u.nx), Int(u.ny), Int(u.nz), Val(false))
    end
end
function smooth!(mg, L::Int, nsweep::Int)
    g = mg.geo[L+1]
    if DEFECT[] && L > mg.lmin && mg.u[L+1] isa TA && eltype(mg.u[L+1]) === Float64 && LISTS[] && mg.backend isa CUDA.CUDABackend
        return smooth_defect!(mg, L, nsweep)
    end
    for sw in 1:nsweep
        L > mg.lmin && interp_cf!(mg, L; cubic=(sw == 1 || !CACHE_CUBIC[]))
        gauss_seidel!(mg, L)
        L <= mg.lmin && MG.make_periodic!(mg, mg.u[L+1], g)
    end
end
function restrict!(mg, v, V, gv::Geo)
    nx, ny, nz = gv.n; ox, oy, oz = gv.off
    launch(k_restrict!, mg.backend, (nz ÷ 2, ny ÷ 2, nx ÷ 2), V, v, ox, oy, oz)
end
const LEVT = Ref(get(ENV, "M2G_LEVT", "0") == "1")
const LEVTAB = Dict{Int,Float64}(); const LEVT0 = Dict{Int,Float64}()
function lt_resume(mg, L); LEVT[] || return; KernelAbstractions.synchronize(mg.backend); LEVT0[L] = time(); end
function lt_pause(mg, L); LEVT[] || return; KernelAbstractions.synchronize(mg.backend); LEVTAB[L] = get(LEVTAB, L, 0.0) + time() - LEVT0[L]; end
function twogrid!(mg, L::Int)
    lt_resume(mg, L)
    gf = mg.geo[L+1]
    T = eltype(mg.u[L+1])
    h2 = T(exp2(-2.0 * L))
    nx, ny, nz = gf.n; ox, oy, oz = gf.off
    per = L <= mg.lmin
    uf = mg.u[L+1]; ff = mg.f[L+1]; uc = mg.u[L]; fc = mg.f[L]
    per && MG.make_periodic!(mg, uf, gf)
    smooth!(mg, L, mg.npre)
    if uf isa TA && LISTS[] && uf.sh == 4
        be = mg.backend; il, ni = itl_of(be, uf); usave = mg.usave[L]
        launch(k_restrict_t!, be, ni * 512, uc, usave, uf, il, ox, oy, oz)
        interp_cf!(mg, L)
        FCSMEM[] && be isa CUDA.CUDABackend ? launch_fcfuse_smem!(be, fc, ff, uf, uc, ox, oy, oz, h2) : launch(k_fcfuse_t!, be, ni * 512, fc, ff, uf, uc, il, ox, oy, oz, h2)
        L == 1 && launch(k_set0!, be, 1, uc)
        lt_pause(mg, L); L == 1 || twogrid!(mg, L - 1); lt_resume(mg, L)
        launch(k_prolong_t!, be, ni * 4096, uf, uc, usave, il, ox, oy, oz, 2 * (nx ÷ 2), 2 * (ny ÷ 2), 2 * (nz ÷ 2))
        smooth!(mg, L, mg.npost)
        lt_pause(mg, L)
        return nothing
    end
    restrict!(mg, uf, uc, gf)
    if per
        MG.make_periodic!(mg, uc, mg.geo[L])
    else
        interp_cf!(mg, L)
    end
    tLu = mg.tLu[L]
    launch(k_tlu!, mg.backend, (nz ÷ 2, ny ÷ 2, nx ÷ 2), tLu, uf, ox, oy, oz, h2)
    restrict!(mg, ff, fc, gf)
    launch(k_fcupd!, mg.backend, (nz ÷ 2, ny ÷ 2, nx ÷ 2), fc, tLu, uc, uf, ox, oy, oz, h2)
    usave = mg.usave[L]
    cpy!(usave, uc)
    L == 1 && launch(k_set0!, mg.backend, 1, uc)
    lt_pause(mg, L); L == 1 || twogrid!(mg, L - 1); lt_resume(mg, L)
    launch(k_prolong_add!, mg.backend, (nz, ny, nx), uf, uc, usave, ox, oy, oz, 2 * (nx ÷ 2), 2 * (ny ÷ 2), 2 * (nz ÷ 2))
    per && MG.make_periodic!(mg, uf, gf)
    smooth!(mg, L, mg.npost)
    lt_pause(mg, L)
    return nothing
end

# psi stopping rule (see MG.psi_stats): leaf cells = D cells not covered by the next finer level's D
@inline function g6d(u, i, j, k, di, dj, dk)
    return (-Float64(ld(u, i - 3di, j - 3dj, k - 3dk)) + 9.0 * Float64(ld(u, i - 2di, j - 2dj, k - 2dk)) - 45.0 * Float64(ld(u, i - di, j - dj, k - dk)) +
            45.0 * Float64(ld(u, i + di, j + dj, k + dk)) - 9.0 * Float64(ld(u, i + 2di, j + 2dj, k + 2dk)) + Float64(ld(u, i + 3di, j + 3dj, k + 3dk))) / 60.0
end
@kernel function k_psi!(sd, su, sr, sf, u, up, f, uf, h2, nx, ox, oy, oz, nxf, nyf, nzf, hasf)
    k, j = @index(Global, NTuple)
    j0 = j - 1; k0 = k - 1
    d = 0.0; q = 0.0; r = 0.0; w = 0.0
    for i0 in 0:nx-1
        isdom(u, i0, j0, k0) || continue
        if hasf
            ci = 2 * (i0 - ox); cj = 2 * (j0 - oy); ck = 2 * (k0 - oz)
            (ci >= 0 && cj >= 0 && ck >= 0 && ci < nxf && cj < nyf && ck < nzf && isdom(uf, ci, cj, ck)) && continue
        end
        for (di, dj, dk) in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
            gn = g6d(u, i0, j0, k0, di, dj, dk); go = g6d(up, i0, j0, k0, di, dj, dk)
            d += (gn - go)^2; q += gn^2
        end
        fv = Float64(ld(f, i0, j0, k0))
        res = (lap_apply(Float64, u, i0, j0, k0) + h2 * fv) / h2
        r += res * res; w += fv * fv
    end
    sd[k, j] = d; su[k, j] = q; sr[k, j] = r; sf[k, j] = w
end
fsum_(A) = (s = 0.0; for x in Array(A); s += x; end; s)
function psi_stats(mg)
    out = Tuple{Float64,Float64,Float64}[]
    be = mg.backend
    for L in mg.lmin:mg.lmax
        g = mg.geo[L+1]; nx, ny, nz = g.n; h2 = exp2(-2.0 * L)
        hasf = L < mg.lmax
        gf = hasf ? mg.geo[L+2] : g
        uf = hasf ? mg.u[L+2] : mg.u[L+1]
        if mg.u[L+1] isa TA && LISTS[] && mg.u[L+1].sh == 4
            il, ni = itl_of(be, mg.u[L+1])
            sd = KernelAbstractions.zeros(be, Float64, ni * 256); su = similar(sd); sr = similar(sd); sf = similar(sd)
            launch(k_psi_t!, be, ni * 256, sd, su, sr, sf, mg.u[L+1], mg.uprev[L+1], mg.f[L+1], uf, il, h2, gf.off[1], gf.off[2], gf.off[3], gf.n[1], gf.n[2], gf.n[3], hasf)
            Sd = Float64(sum(sd)); Su = Float64(sum(su))
            push!(out, (Su > 0 ? sqrt(Sd / Su) : 0.0, Float64(sum(sr)), Float64(sum(sf))))
            continue
        end
        sd = KernelAbstractions.zeros(be, Float64, nz, ny); su = similar(sd); sr = similar(sd); sf = similar(sd)
        launch(k_psi!, be, (nz, ny), sd, su, sr, sf, mg.u[L+1], mg.uprev[L+1], mg.f[L+1], uf, h2, nx, gf.off[1], gf.off[2], gf.off[3], gf.n[1], gf.n[2], gf.n[3], hasf)
        Sd = fsum_(sd); Su = fsum_(su)
        push!(out, (Su > 0 ? sqrt(Sd / Su) : 0.0, fsum_(sr), fsum_(sf)))
    end
    return out
end
sync_spin(be) = KernelAbstractions.synchronize(be)

function solve_sp!(mg; hist=nothing, syncf=sync_spin, cycle=nothing, tag="")
    MG.FORCE_CALLS[] += 1
    fl = get(ENV, "M2G_FORCE", ""); force = isempty(fl) ? 0 : (v = parse.(Int, split(fl, ",")); MG.FORCE_CALLS[] <= length(v) ? v[MG.FORCE_CALLS[]] : 0)
    for a in mg.u; zer!(a); end
    ptol = parse(Float64, get(ENV, "M2G_PSI_TOL", "1e-6"))
    for a in mg.uprev; zer!(a); end
    niter = 0; err = 0.0; res_prev = Inf; maxd_prev = 0.0; nbad = 0
    while true
        tc = time()
        cycle === nothing ? twogrid!(mg, mg.lmax) : cycle()
        syncf(mg.backend)
        tc = time() - tc
        niter += 1
        ps = psi_stats(mg)
        dps = [p[1] for p in ps]; maxd = maximum(dps)
        res = sqrt(sum(p -> p[2], ps) / sum(p -> p[3], ps))
        rho = niter > 1 && maxd_prev > 0 ? maxd / maxd_prev : 0.0
        @printf("[psi] %s solve %d cycle %2d max dpsi %.4e (L%d) res %.4e rho %.3f  cycle wall %.2f s\n", tag, MG.FORCE_CALLS[], niter, maxd, argmax(dps) + mg.lmin - 1, res, rho, tc)
        get(ENV, "M2G_PSIL", "0") == "1" && @printf("[psiL] %s cycle %2d %s\n", tag, niter, join([@sprintf("L%d d %.2e r %.2e", L, p[1], sqrt(p[2] / max(p[3], eps()))) for (L, p) in zip(mg.lmin:mg.lmax, ps)], " | "))
        err = maxd
        if niter > 1
            nbad = res >= res_prev ? nbad + 1 : 0
            nbad >= 2 && error("Poisson stagnation (psi rule): composite residual did not decrease for two cycles (res=$res)")
        end
        res_prev = res; maxd_prev = maxd
        stopnow = false
        if force > 0 ? niter >= force : (niter >= 2 && maxd < ptol)
            stopnow = true
        elseif force == 0 && niter >= 15
            error("Poisson solver did not converge in 15 cycles (max dpsi $maxd)")
        end
        stopnow || for L in mg.lmin:mg.lmax; cpy!(mg.uprev[L+1], mg.u[L+1]); end
        hist === nothing || push!(hist, [(sqrt(p[2] / max(p[3], eps())), p[1]) for p in ps])
        stopnow && break
    end
    for L in mg.lmax:-1:1
        restrict!(mg, mg.f[L+1], mg.f[L], mg.geo[L+1])
    end
    return niter, err
end

# mixed precision: Float64 iterate in mg, Float32 correction V-cycle in m32 (MG.mixed_cycle!)
@kernel function k_resfield!(r, u, f, h2)
    k, j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1; k0 = k - 1
    if isdom(u, i0, j0, k0)
        st!(r, i0, j0, k0, eltype(r)(Float64(ld(f, i0, j0, k0)) + lap_apply(Float64, u, i0, j0, k0) / h2))
    end
end
@kernel function k_addcorr!(u, e)
    k, j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1; k0 = k - 1
    if isdom(u, i0, j0, k0)
        st!(u, i0, j0, k0, Float64(ld(u, i0, j0, k0)) + Float64(ld(e, i0, j0, k0)))
    end
end
function mixed_cycle!(mg, m32)
    be = mg.backend; lmin = mg.lmin; lmax = mg.lmax
    for L in lmax:-1:lmin+1
        restrict!(mg, mg.u[L+1], mg.u[L], mg.geo[L+1])
    end
    for a in m32.u; zer!(a); end
    for L in lmin:lmax
        g = mg.geo[L+1]; nx, ny, nz = g.n; h2 = exp2(-2.0 * L)
        u = mg.u[L+1]
        L > lmin ? interp_cf!(mg, L) : MG.make_periodic!(mg, u, g)
        r = m32.f[L+1]; zer!(r)
        if u isa TA && LISTS[] && u.sh == 4
            il, ni = itl_of(be, u); launch(k_resfield_t!, be, ni * 4096, r, u, mg.f[L+1], il, h2)
        else
            launch(k_resfield!, be, (nz, ny, nx), r, u, mg.f[L+1], h2)
        end
    end
    twogrid!(m32, lmax)
    if get(ENV, "M2G_DBGE", "0") == "1"
        for L in lmin:lmax
            e = Array(dat(m32.u[L+1])); r = Array(dat(m32.f[L+1])); u = Array(dat(mg.u[L+1])); ee = filter(isfinite, vec(e)); rr = filter(isfinite, vec(r)); uu = filter(isfinite, vec(u))
            let g = mg.geo[L+1], ee_ = m32.u[L+1], ff_ = m32.f[L+1]
                rr_ = ee_ isa TA ? similar_ta(ee_, Float64) : KernelAbstractions.zeros(be, Float64, size(ee_)...)
                launch(k_resfield!, be, (g.n[3], g.n[2], g.n[1]), rr_, ee_, ff_, exp2(-2.0 * L))
                R = filter(isfinite, vec(Array(dat(rr_)))); Fv = filter(isfinite, vec(Float64.(Array(dat(ff_)))))
                @printf("[dbge] L%d F32-problem residual rms %.3e  rms f %.3e  ratio %.3e\n", L, sqrt(sum(abs2, R) / length(R)), sqrt(sum(abs2, Fv) / length(Fv)), sqrt(sum(abs2, R) / max(sum(abs2, Fv), eps())))
            end
            @printf("[dbge] L%d rms e %.3e max e %.3e  rms h2 r %.3e   rms u %.3e\n", L, sqrt(sum(abs2, Float64.(ee)) / length(ee)), maximum(abs, ee), exp2(-2.0 * L) * sqrt(sum(abs2, Float64.(rr)) / length(rr)), sqrt(sum(abs2, uu) / length(uu)))
        end
    end
    for L in lmin:lmax
        g = mg.geo[L+1]; nx, ny, nz = g.n
        if mg.u[L+1] isa TA && LISTS[] && mg.u[L+1].sh == 4
            il, ni = itl_of(be, mg.u[L+1]); launch(k_addcorr_t!, be, ni * 4096, mg.u[L+1], m32.u[L+1], il)
        else
            launch(k_addcorr!, be, (nz, ny, nx), mg.u[L+1], m32.u[L+1])
        end
    end
    for L in lmin:lmax
        L > lmin ? interp_cf!(mg, L) : MG.make_periodic!(mg, mg.u[L+1], mg.geo[L+1])
    end
    return nothing
end
solve_mixed_sp!(mg, m32; kw...) = solve_sp!(mg; cycle=() -> mixed_cycle!(mg, m32), kw...)


# ------------------------------------------------------------------------------------------------------------------------------ host <-> tile transfers (interior cells of D only)
"set the interior cells of `ta` from the host array A (nz,ny,nx) (cells outside D are not stored)"
function set_ta!(ta::TA, s::SLev, A::AbstractArray)
    B = s.B; nx, ny, nz = s.n
    size(A) == (nz, ny, nx) || error("set_ta!: size")
    H = Array(ta.d)
    for (sl, t) in enumerate(s.it)
        x0 = t[1] * B; y0 = t[2] * B; z0 = t[3] * B
        nxx = min(B, nx - x0); nyy = min(B, ny - y0); nzz = min(B, nz - z0)
        view(H, 1:nzz, 1:nyy, 1:nxx, sl) .= eltype(H).(view(A, z0+1:z0+nzz, y0+1:y0+nyy, x0+1:x0+nxx))
    end
    copyto!(ta.d, H)
    return ta
end
"read the interior cells of `ta` into a host array (nz,ny,nx); cells outside D are `fill`"
function get_ta(ta::TA, s::SLev; fill=NaN)
    B = s.B; nx, ny, nz = s.n
    H = Array(ta.d); A = Base.fill(Float64(fill), nz, ny, nx)
    for (sl, t) in enumerate(s.it)
        x0 = t[1] * B; y0 = t[2] * B; z0 = t[3] * B
        nxx = min(B, nx - x0); nyy = min(B, ny - y0); nzz = min(B, nz - z0)
        view(A, z0+1:z0+nzz, y0+1:y0+nyy, x0+1:x0+nxx) .= view(H, 1:nzz, 1:nyy, 1:nxx, sl)
    end
    return A
end
export set_ta!, get_ta

# ------------------------------------------------------------------------------------------------------------------------------ gradient / hybrid / 2LPT helpers on mixed dense + tile levels
using LinearAlgebra
@kernel function k_subc!(a, c)
    k, j, i = @index(Global, NTuple)
    if isdom(a, i - 1, j - 1, k - 1)
        st!(a, i - 1, j - 1, k - 1, ld(a, i - 1, j - 1, k - 1) - eltype(a)(c))
    end
end
sub_const!(be, a, g::Geo, c) = launch(k_subc!, be, (g.n[3], g.n[2], g.n[1]), a, c)
level_mean(a, g::Geo) = M2GIC.level_mean(a, g)          # dense levels only (levelmin)
@kernel function k_fd6!(out, u, dir, hh, scale)
    k, j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1; k0 = k - 1
    if isdom(u, i0, j0, k0)
        di = dir == 0 ? 1 : 0; dj = dir == 1 ? 1 : 0; dk = dir == 2 ? 1 : 0
        s = (-M2GIC.g6(u, i0, j0, k0, di, dj, dk, -3) + 9.0 * M2GIC.g6(u, i0, j0, k0, di, dj, dk, -2) - 45.0 * M2GIC.g6(u, i0, j0, k0, di, dj, dk, -1) +
             45.0 * M2GIC.g6(u, i0, j0, k0, di, dj, dk, 1) - 9.0 * M2GIC.g6(u, i0, j0, k0, di, dj, dk, 2) + M2GIC.g6(u, i0, j0, k0, di, dj, dk, 3)) * hh
        st!(out, i0, j0, k0, eltype(out)((Float64(ld(out, i0, j0, k0)) + s) * scale))
    end
end
fd6_sp!(be, out, u, g::Geo, L::Int, dir::Int; scale::Float64=1.0) = launch(k_fd6!, be, (g.n[3], g.n[2], g.n[1]), out, u, dir, 2.0^L / 60.0, scale)
@kernel function k_scale!(a, s)
    t = @index(Global)
    a[t] = eltype(a)(Float64(a[t]) * s)
end
scale_all!(be, a, s) = launch(k_scale!, be, length(dat(a)), vec(dat(a)), s)

@kernel function k_embed!(cube, f, lx, ly, lz, bnd)
    k, j, i = @index(Global, NTuple)
    cube[k+bnd, j+bnd, i+bnd] = isdom(f, i - 1 + lx, j - 1 + ly, k - 1 + lz) ? eltype(cube)(ld(f, i - 1 + lx, j - 1 + ly, k - 1 + lz)) : zero(eltype(cube))
end
@kernel function k_extract!(out, cube, lx, ly, lz, bnd)
    k, j, i = @index(Global, NTuple)
    isdom(out, i - 1 + lx, j - 1 + ly, k - 1 + lz) && st!(out, i - 1 + lx, j - 1 + ly, k - 1 + lz, eltype(out)(cube[k+bnd, j+bnd, i+bnd]))
end
"""
    hybrid_sp!(hy, out, f, lo, n, dir)

poisson_hybrid on the bounding box (lo, n) of the finest level's D (cells outside D count as zero source): out(D) = FFT-spectral gradient minus FD gradient of the zero-padded source.
"""
function hybrid_sp!(hy, out, f, lo::NTuple{3,Int}, n::NTuple{3,Int}, dir::Int)
    @assert maximum(n) + 2 * M2GIC.HYB_BOUNDARY == hy.N
    be = hy.backend; bnd = M2GIC.HYB_BOUNDARY
    fill!(hy.cube, 0)
    launch(k_embed!, be, (n[3], n[2], n[1]), hy.cube, f, lo[1], lo[2], lo[3], bnd)
    mul!(hy.Fc, hy.pf, hy.cube)
    N = hy.N
    launch(M2GIC.k_hybmul!, be, size(hy.Fc), hy.Fc, hy.kv..., hy.Lv..., hy.gv[dir+1], dir, N, 1.0 / (Float64(N) * Float64(N) * Float64(N)))
    mul!(hy.cube, hy.pb, hy.Fc)
    launch(k_extract!, be, (n[3], n[2], n[1]), out, hy.cube, lo[1], lo[2], lo[3], bnd)
end
export fd6_sp!, hybrid_sp!, sub_const!, scale_all!, sim, cpy!, zer!, dat, restrict!, interp_cf!, level_mean


"""
    hybrid_blk!(hy, out, f, s::SLev, dir; S=96, Hh=16)

Block-wise poisson_hybrid on the finest sparse level (no bounding box): the interior tiles are grouped into cores of S^3 cells (tile aligned); for each core the source f of the
cube core + Hh halo (cells outside D count as zero source, as in `hybrid_sp!`) is embedded in `hy` (nmax = S + 2 Hh, zero padding HYB_BOUNDARY), transformed with the same kernel,
and only the core cells of D are written.  The spectral-minus-FD6 kernel decays like r^-8, so a halo of ~16 cells is converged (gate: vs `hybrid_sp!`).
"""
function hybrid_blk!(hy, out, f, s::SLev, dir::Int; S::Int=96, Hh::Int=16)
    n = S + 2Hh; bnd = M2GIC.HYB_BOUNDARY; be = hy.backend
    @assert n + 2bnd == hy.N "hybrid cube: N = $(hy.N) != S + 2Hh + 64"
    kt = S ÷ s.B; cores = Set{NTuple{3,Int}}()
    for t in view(s.it, s.pr); push!(cores, (fld(t[1], kt), fld(t[2], kt), fld(t[3], kt))); end
    for c in sort!(collect(cores))
        c0 = (c[1] * S, c[2] * S, c[3] * S)
        fill!(hy.cube, 0)
        launch(k_embed!, be, (n, n, n), hy.cube, f, c0[1] - Hh, c0[2] - Hh, c0[3] - Hh, bnd)
        mul!(hy.Fc, hy.pf, hy.cube)
        N = hy.N
        launch(M2GIC.k_hybmul!, be, size(hy.Fc), hy.Fc, hy.kv..., hy.Lv..., hy.gv[dir+1], dir, N, 1.0 / (Float64(N) * Float64(N) * Float64(N)))
        mul!(hy.cube, hy.pb, hy.Fc)
        launch(k_extract!, be, (S, S, S), out, hy.cube, c0[1], c0[2], c0[3], bnd + Hh)
    end
end
export hybrid_blk!

end # module
