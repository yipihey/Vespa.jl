# MUSIC2 GPU port, step 4e part 2: z-slab CHUNKING of the finest tile level (included into module M2GST).
#
# The finest level of an L29+ run does not fit the device alone (L29: 1.9e9 stored cells; u alone 15 GB).  Its arrays live on the host (pinned, tile storage
# in the slot order of the full level: interior tiles sorted by (tz, ty, tx), then ghost tiles) and the V-cycle operations run chunk by chunk.
# A chunk = the interior tiles of a slab of z-layers (PROCESSED tiles, SLev.pr) + 2 tile layers of halo on each side (interior tiles of the level that are only read)
# + the ghost tiles with tz in [z0-1, z1+1].  This is exactly the set of tiles whose data enters the processed tiles' stencils AND the ghost-fill / flux-correction of the
# ghost tiles adjacent to them (a ghost tile sees D tiles within one tile of itself), so every operation on the processed tiles is the same arithmetic on the same
# values as on the whole level.  Slots of a chunk keep the full-level order (halo-lo, proc, halo-hi, ghost), so uploads/downloads are contiguous copies.
# Gauss-Seidel in tile mode is red-black over tiles: each colour pass over all chunks reads only tiles of the other colour (face neighbours), so the chunked pass is
# bit-identical to the whole-level pass.  Smoothing visit (defect form), per chunk and phase: (1) ghost fill + defect d, (2) sweeps (flux pass of dl, two colour passes),
# (3) u += dl on processed tiles, (4) flux pass on the final u (ghosts consistent).  Equivalent to M2GSP.smooth_defect!.

struct Chunk
    s::SLev
    ia::UnitRange{Int}     # full interior slots held (halo + proc)
    ga::UnitRange{Int}     # indices into the full ghost list held
    pr::UnitRange{Int}     # processed slots in chunk numbering
    pg::UnitRange{Int}     # processed slots in full numbering
    nit::Int; ng::Int
end
ntile(ch::Chunk) = ch.nit + ch.ng

mutable struct ChunkLevel
    be::Any
    L::Int
    s::SLev                 # full finest level
    chunks::Vector{Chunk}
    nit::Int; ntot::Int
    nmax::Int               # max tiles of a chunk
    u::Array{Float64,4}; uprev::Array{Float64,4}
    f::Array{Float64,4}; d::Array{Float32,4}; dl::Array{Float32,4}
    ub::Any; fb::Any; wb::Any          # device chunk buffers (F64, F64, F32 x 2 nmax*4096)
    t_up::Float64; t_down::Float64; bytes_up::Int; bytes_down::Int
    tb::Any                 # temporal-blocking plan (m2g_chunktb.jl) or nothing
    # step 4h: multi-level chunking.  `par` = the ChunkLevel of level L-1 when that level is chunked too (its u / f live on the host: the parent values a chunk needs are paged in as a
    # z-slab of tiles, `par_chunk`); `usave` = host copy of the saved restricted u of the parent (parent tile storage); `off` = Poisson offset of this level inside the parent.
    par::Any; usave::Any; off::NTuple{3,Int}
    itz::Vector{Int}; gtz::Vector{Int}
    pu::Any; pus::Any; pf::Any; pnmax::Int; pcache::Dict{UInt,Any}
    ft::DataType            # element type of f (host h.f and device fb): Float32 for the finest level (step 4h, M2G_F32F), else Float64
    bsz::NTuple{5,Int}      # element counts of the device buffers (ub, fb, wb, pu)
    lazy::Bool              # device buffers allocated per use (alloc_bufs! / free_bufs!), the cache evicted around them
end
const F32F = Ref(get(ENV, "M2G_F32F", "1") == "1")
const LAZYBUF = Ref(get(ENV, "M2G_LAZYBUF", "1") == "1")

"slab plan: z-cores of kt layers (hybrid cores) grouped until `target` tiles"
function make_chunks(be, s::SLev, target::Int; kt::Int=6, halo::Int=2)
    itz = Int[t[3] for t in s.it]; gtz = Int[t[3] for t in s.gt]
    zmin = minimum(itz); zmax = maximum(itz)
    zc0 = fld(zmin, kt); zc1 = fld(zmax, kt)
    cnt = zeros(Int, zc1 - zc0 + 1); for z in itz; cnt[fld(z, kt)-zc0+1] += 1; end
    chunks = Chunk[]; a = zc0; acc = 0
    function emit(zlo, zhi)
        pz0 = zlo * kt; pz1 = zhi * kt + kt - 1
        p1 = searchsortedfirst(itz, pz0); p2 = searchsortedlast(itz, pz1)
        p1 > p2 && return
        i1 = searchsortedfirst(itz, pz0 - halo); i2 = searchsortedlast(itz, pz1 + halo)
        g1 = searchsortedfirst(gtz, pz0 - 1); g2 = searchsortedlast(gtz, pz1 + 1)
        ia = i1:i2; ga = g1:g2
        it_c = s.it[ia]; gt_c = s.gt[ga]; all_ = vcat(it_c, gt_c)
        lo = ntuple(q -> minimum(t[q] for t in all_), 3); hi = ntuple(q -> maximum(t[q] for t in all_), 3)
        nt = ntuple(q -> hi[q] - lo[q] + 1, 3)
        tab = zeros(Int32, nt[3], nt[2], nt[1])
        for (sl, t) in enumerate(all_); tab[t[3]-lo[3]+1, t[2]-lo[2]+1, t[1]-lo[1]+1] = sl; end
        pr = (p1-i1+1):(p2-i1+1)
        sc_ = SLev(s.B, s.n, it_c, gt_c, lo, nt, tab, nothing, nothing, Dict{Symbol,Any}(), pr)
        push!(chunks, Chunk(sc_, ia, ga, pr, p1:p2, length(it_c), length(gt_c)))
    end
    for zc in zc0:zc1
        acc += cnt[zc-zc0+1]
        if acc >= target
            emit(a, zc); a = zc + 1; acc = 0
        end
    end
    a <= zc1 && emit(a, zc1)
    return chunks
end

function tfill!(A, v)
    n = length(A); nt = Threads.nthreads(); B = cld(n, 64 * nt)
    Threads.@threads for b in 1:cld(n, B)
        lo = (b - 1) * B + 1; hi = min(n, b * B); fill!(view(vec(A), lo:hi), v)
    end
end
function tcopy!(D, S)
    n = length(S); nt = Threads.nthreads(); B = cld(n, 64 * nt)
    Threads.@threads for b in 1:cld(n, B)
        lo = (b - 1) * B + 1; hi = min(n, b * B); copyto!(view(vec(D), lo:hi), view(vec(S), lo:hi))
    end
end
function pinned(::Type{T}, dims...) where {T}
    A = Array{T}(undef, dims...); CUDA.pin(A); A
end

function make_chunklevel(be, L::Int, s::SLev, target::Int; kt::Int=6, tb_target::Int=0, tb_halo::Int=11, par=nothing, off::NTuple{3,Int}=(0, 0, 0), f32::Bool=false)
    chunks = make_chunks(be, s, target; kt)
    nit = length(s.it); ntot = nit + length(s.gt); B = s.B
    tb = tb_target > 0 ? make_tbplan(be, s, tb_target, tb_halo) : nothing
    nmax = maximum(ntile(c) for c in chunks)                       # the halo-2 chunks (all but the smoothing visits)
    nmtb = tb === nothing ? 0 : maximum(ntile(t.ch) for t in tb.chunks)
    nall = max(nmax, nmtb)
    A(T) = pinned(T, B, B, B, ntot)
    # step 5 host memory: uprev (psi-rule copy, touched once per cycle) and the TB double buffer u2 are memory-mapped scratch files (page cache, not anonymous) when M2G_SPILL is on and M2G_SPILL_UPREV=1 (default)
    Asp(T, nm) = (!isempty(SPILL[]) && get(ENV, "M2G_SPILL_UPREV", "1") == "1") ? hostbuf(T, B, B, B, ntot; name="$(nm)_L$L") : A(T)
    ft = f32 ? Float32 : Float64; lazy = LAZYBUF[] && tb !== nothing
    # ub: F64 per cell of the largest chunk; fb: f (ft), later dl (F32) of a temporal-blocking visit (f is consumed by the defect); wb: d and dl (F32) of the halo-2 chunks, or d alone for a TB chunk
    nub = B^3 * nall; nfb = B^3 * nall; nwb = max(2 * nmax, nmtb) * B^3; nwbn = max(nmtb, 1) * B^3      # wb: wide (2 x halo-2 chunk: psi, hybrid output) or narrow (d of a TB visit)
    ub = lazy ? nothing : KernelAbstractions.zeros(be, Float64, nub); fb = lazy ? nothing : KernelAbstractions.zeros(be, ft, nfb); wb = lazy ? nothing : KernelAbstractions.zeros(be, Float32, nwb)
    tb === nothing || (tb.u2 = A(Float64); if OVERLAP[] && !lazy; tb.ub2 = KernelAbstractions.zeros(be, Float64, nub); tb.fb2 = KernelAbstractions.zeros(be, ft, nfb); end)
    h = ChunkLevel(be, L, s, chunks, nit, ntot, nmax, A(Float64), Asp(Float64, "uprev"), A(ft), tb === nothing ? A(Float32) : pinned(Float32, B, B, B, 1), tb === nothing ? A(Float32) : pinned(Float32, B, B, B, 1), ub, fb, wb, 0.0, 0.0, 0, 0, tb,
                   par, nothing, off, Int[t[3] for t in s.it], Int[t[3] for t in s.gt], nothing, nothing, nothing, 0, Dict{UInt,Any}(), ft, (nub, nfb, nwb, 0, nwbn), lazy)
    if par !== nothing
        tb === nothing && error("multi-level chunking needs the temporal-blocking path (M2G_TB_TILES > 0)")
        pn = 0
        for ch in chunks; pn = max(pn, ntile(par_chunk(h, ch.s ))); end
        for t in tb.chunks; pn = max(pn, ntile(par_chunk(h, t.ch.s))); end
        h.pnmax = pn; h.bsz = (nub, nfb, nwb, B^3 * pn, nwbn)
        if !lazy
            h.pu = KernelAbstractions.zeros(be, Float64, B^3 * pn); h.pus = KernelAbstractions.zeros(be, Float64, B^3 * pn); h.pf = h.pus        # pf aliases pus: never live together
        end
        h.usave = A_par(par, B)
    end
    return h
end
A_par(par, B) = pinned(Float64, B, B, B, par.ntot)
parent_bytes(h::ChunkLevel) = h.par === nothing ? 0 : 2 * 8 * B3 * h.pnmax
function chunk_bytes(h::ChunkLevel)
    nub, nfb, nwb, npu, nwbn = h.bsz
    return 8 * nub + sizeof(h.ft) * nfb + 4 * nwbn + 8 * npu * 2 + (h.tb !== nothing && OVERLAP[] ? 8 * nub + sizeof(h.ft) * nfb : 0)
end
"allocate the device buffers of a lazy ChunkLevel (the device cache is emptied first); returns true if they were allocated here (the caller then frees them)"
function alloc_bufs!(h::ChunkLevel; wide::Bool=false, slabs::Bool=true)
    (h.lazy && h.ub === nothing) || return false
    c = SC[]; c === nothing || MS.evict_unpinned!(c)
    be = h.be; nub, nfb, nwb, npu, nwbn = h.bsz
    h.ub = KernelAbstractions.zeros(be, Float64, nub); h.fb = KernelAbstractions.zeros(be, h.ft, nfb); h.wb = KernelAbstractions.zeros(be, Float32, wide ? nwb : nwbn)
    if h.tb !== nothing && OVERLAP[]; h.tb.ub2 = KernelAbstractions.zeros(be, Float64, nub); h.tb.fb2 = KernelAbstractions.zeros(be, h.ft, nfb); end
    if h.par !== nothing && slabs; h.pu = KernelAbstractions.zeros(be, Float64, npu); h.pus = KernelAbstractions.zeros(be, Float64, npu); h.pf = h.pus; end
    return true
end
function free_bufs!(h::ChunkLevel)
    h.lazy || return
    KernelAbstractions.synchronize(h.be)
    for a in (h.ub, h.fb, h.wb, h.tb === nothing ? nothing : h.tb.ub2, h.tb === nothing ? nothing : h.tb.fb2, h.pu, h.pus); a === nothing || CUDA.unsafe_free!(a); end
    h.ub = nothing; h.fb = nothing; h.wb = nothing; h.pu = nothing; h.pus = nothing; h.pf = nothing
    h.tb === nothing || (h.tb.ub2 = nothing; h.tb.fb2 = nothing)
    CUDA.reclaim()
    return
end
function withbufs(f, h::ChunkLevel; wide::Bool=false, slabs::Bool=true)
    ab = alloc_bufs!(h; wide, slabs)
    try; return f(); finally; ab && free_bufs!(h); end
end

# ------------------------------------------------------------------------------------------------------------------------------ step 4h: parent slabs
# A chunk of level L reads / writes the level-(L-1) cells around its tiles (ghost fill, restriction, fcfuse, prolongation).  When level L-1 is chunked too (its u, f, usave on the host), the
# values a chunk needs are those of the parent TILES of its z-range (+ stencil reach), which are paged as one z-slab: all interior tiles and all ghost tiles of the parent with tz in
# [ca, cb] (contiguous slot ranges of the parent's host arrays), exposed as a TA with its own tile table.  Parent cell of a fine cell i: (i >> 1) + off.
function par_chunk(h::ChunkLevel, s::SLev)
    k = objectid(s); haskey(h.pcache, k) && return h.pcache[k]
    P = h.par; sP = P.s; oz = h.off[3]
    zlo = s.lo[3]; zhi = s.lo[3] + s.nt[3] - 1
    c0 = ((16 * zlo - NB) >> 1) + oz - NB; c1 = ((16 * (zhi + 1) + NB - 1) >> 1) + oz + NB
    ca = fld(c0, 16); cb = fld(c1, 16)
    ia = searchsortedfirst(P.itz, ca):searchsortedlast(P.itz, cb); ga = searchsortedfirst(P.gtz, ca):searchsortedlast(P.gtz, cb)
    it_c = sP.it[ia]; gt_c = sP.gt[ga]; all_ = vcat(it_c, gt_c)
    lo = ntuple(q -> isempty(all_) ? 0 : minimum(t[q] for t in all_), 3); hi = ntuple(q -> isempty(all_) ? 0 : maximum(t[q] for t in all_), 3)
    nt = ntuple(q -> hi[q] - lo[q] + 1, 3)
    tab = zeros(Int32, nt[3], nt[2], nt[1])
    for (sl, t) in enumerate(all_); tab[t[3]-lo[3]+1, t[2]-lo[2]+1, t[1]-lo[1]+1] = sl; end
    sc_ = SLev(sP.B, sP.n, it_c, gt_c, lo, nt, tab, nothing, nothing, Dict{Symbol,Any}(), 1:length(it_c))
    pc = Chunk(sc_, ia, ga, 1:length(it_c), ia, length(it_c), length(gt_c))
    h.pcache[k] = pc
    return pc
end
pta(h::ChunkLevel, pc::Chunk, buf) = ta_of(h.be, pc.s, reshape(view(buf, 1:ntile(pc)*B3), 16, 16, 16, ntile(pc)))
"parent host array A (tile storage of the parent level) -> device buffer: interior range + ghost range of the slab"
function pup!(h::ChunkLevel, buf, A, pc::Chunk; ghost::Bool=true)
    t0 = time(); P = h.par
    n = length(pc.ia) * B3; n > 0 && copyto!(buf, 1, A, (first(pc.ia) - 1) * B3 + 1, n)
    ghost && pc.ng > 0 && copyto!(buf, pc.nit * B3 + 1, A, (P.nit + first(pc.ga) - 1) * B3 + 1, pc.ng * B3)
    h.bytes_up += (n + (ghost ? pc.ng * B3 : 0)) * 8; h.t_up += time() - t0
end
"device buffer -> parent host array: the interior tiles of the slab (restriction / fcfuse / apply write interior cells only)"
function pdown!(h::ChunkLevel, A, buf, pc::Chunk)
    t0 = time(); n = length(pc.ia) * B3
    n > 0 && copyto!(A, (first(pc.ia) - 1) * B3 + 1, buf, 1, n); h.bytes_down += n * 8; h.t_down += time() - t0
end

# --- device views of a chunk
const B3 = 4096
function cta(h::ChunkLevel, ch::Chunk, buf, off::Int=0)
    n = ntile(ch) * B3
    return ta_of(h.be, ch.s, reshape(view(buf, off+1:off+n), 16, 16, 16, ntile(ch)))
end
ub_ta(h, ch) = cta(h, ch, h.ub)
fb_ta(h, ch) = cta(h, ch, h.fb)
d_ta(h, ch) = cta(h, ch, h.wb, 0)
dl_ta(h, ch) = cta(h, ch, h.wb, h.nmax * B3)
uprev_ta(h, ch) = (n = ntile(ch) * B3; ta_of(h.be, ch.s, reshape(view(reinterpret(Float64, view(h.wb, 1:2*h.nmax*B3)), 1:n), 16, 16, 16, ntile(ch))))

# --- transfers (contiguous slot ranges).  `buf` is the flat device buffer of the chunk's numbering.
function up!(h, buf, A, ch::Chunk; interior=true, ghost=true, off::Int=0)
    t0 = time()
    if interior
        n = length(ch.ia) * B3; copyto!(buf, off + 1, A, (first(ch.ia) - 1) * B3 + 1, n); h.bytes_up += n * sizeof(eltype(A))
    end
    if ghost && ch.ng > 0
        n = ch.ng * B3; copyto!(buf, off + ch.nit * B3 + 1, A, (h.nit + first(ch.ga) - 1) * B3 + 1, n); h.bytes_up += n * sizeof(eltype(A))
    end
    h.t_up += time() - t0
end
function up_proc!(h, buf, A, ch::Chunk; off::Int=0)
    t0 = time(); n = length(ch.pr) * B3
    copyto!(buf, off + (first(ch.pr) - 1) * B3 + 1, A, (first(ch.pg) - 1) * B3 + 1, n); h.bytes_up += n * sizeof(eltype(A)); h.t_up += time() - t0
end
function down_proc!(h, A, buf, ch::Chunk; off::Int=0)
    t0 = time(); n = length(ch.pr) * B3
    copyto!(A, (first(ch.pg) - 1) * B3 + 1, buf, off + (first(ch.pr) - 1) * B3 + 1, n); h.bytes_down += n * sizeof(eltype(A)); h.t_down += time() - t0
end
function down_ghost!(h, A, buf, ch::Chunk; off::Int=0)
    ch.ng == 0 && return
    t0 = time(); n = ch.ng * B3
    copyto!(A, (h.nit + first(ch.ga) - 1) * B3 + 1, buf, off + ch.nit * B3 + 1, n); h.bytes_down += n * sizeof(eltype(A)); h.t_down += time() - t0
end
"f of the processed tiles -> Float64 chunk buffer (the finest f is Float64 on the host: the 2LPT source and the level shift are not Float32-rounded in the resident run either)"
up_f!(h, ch::Chunk) = up_proc!(h, h.fb, h.f, ch)
zero_range!(buf, n::Int; off::Int=0) = fill!(view(buf, off+1:off+n), 0)

# ------------------------------------------------------------------------------------------------------------------------------ smoothing visit (defect form)
function smooth_chunk!(mg, h::ChunkLevel, L::Int, nsweep::Int)
    be = h.be; gf = mg.geo[L+1]; h2 = exp2(-2.0 * L)
    c0 = Float32(180 / 1470); T32 = Float32
    sc() do
        uc = MS.ro(mg.u, L)
        zp = uc isa TA ? M2GSP.ta_shared(uc, M2GSP.DEFSH[(objectid(mg), :zp)]) : reshape(view(M2GSP.DEFSH[(objectid(mg), :zpd)], 1:length(uc)), size(uc))
        # (1) ghost fill + defect
        for ch in h.chunks
            n = ntile(ch) * B3
            zero_range!(h.ub, n); uf = ub_ta(h, ch)
            up!(h, h.ub, h.u, ch; ghost=false)
            M2GSP.interp_cf_ta!(mg, L, uf, uc)
            up_f!(h, ch); ff = fb_ta(h, ch)
            d = d_ta(h, ch); zero_range!(h.wb, n)
            s = ch.s; a, ni = M2GSP.full_list!(be, s)
            bytes = M2GSP.SM_LD * 22 * 22 * sizeof(Float64)
            kk = CUDA.@cuda launch = false M2GSP.k_defect_smem!(d.d, uf.d, ff.d, a, ni, h2, Int(uf.nx), Int(uf.ny), Int(uf.nz))
            CUDA.attributes(kk.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = bytes
            kk(d.d, uf.d, ff.d, a, ni, h2, Int(uf.nx), Int(uf.ny), Int(uf.nz); threads=256, blocks=ni, shmem=bytes)
            down_proc!(h, h.d, h.wb, ch)
            down_ghost!(h, h.u, h.ub, ch)
        end
        # (2) sweeps on dl
        for sw in 1:nsweep
            if sw > 1
                for ch in h.chunks
                    n = ntile(ch) * B3
                    zero_range!(h.wb, n; off=h.nmax * B3); dl = dl_ta(h, ch)
                    up!(h, h.wb, h.dl, ch; ghost=false, off=h.nmax * B3)
                    M2GSP.flux_pass!(mg, L, dl, zp)
                    down_ghost!(h, h.dl, h.wb, ch; off=h.nmax * B3)
                end
            end
            for tc in 1:2
                for ch in h.chunks
                    n = ntile(ch) * B3; dl = dl_ta(h, ch); d = d_ta(h, ch)
                    first_ = sw == 1 && tc == 1
                    if first_; zero_range!(h.wb, n; off=h.nmax * B3)
                    else up!(h, h.wb, h.dl, ch; off=h.nmax * B3); end
                    up_proc!(h, h.wb, h.d, ch)
                    wl = M2GSP.warp_lists!(be, ch.s); a, nl = wl[tc]
                    nl > 0 && M2GSP.launch_smem!(be, dl.d, d.d, a, nl, T32(1), c0, Int(dl.nx), Int(dl.ny), Int(dl.nz), Val(false))
                    down_proc!(h, h.dl, h.wb, ch; off=h.nmax * B3)
                    first_ && down_ghost!(h, h.dl, h.wb, ch; off=h.nmax * B3)
                end
            end
        end
        # (3) u += dl on processed tiles
        for ch in h.chunks
            uf = ub_ta(h, ch); dl = dl_ta(h, ch)
            up_proc!(h, h.ub, h.u, ch); up_proc!(h, h.wb, h.dl, ch; off=h.nmax * B3)
            il, ni = M2GSP.itl_of(be, uf)
            M2GSP.launch(M2GSP.k_addcorr_t!, be, ni * 4096, uf, dl, il)
            down_proc!(h, h.u, h.ub, ch)
        end
        # (4) ghosts consistent with the new u
        for ch in h.chunks
            n = ntile(ch) * B3; zero_range!(h.ub, n); uf = ub_ta(h, ch)
            up!(h, h.ub, h.u, ch)
            M2GSP.flux_pass!(mg, L, uf, uc)
            down_ghost!(h, h.u, h.ub, ch)
        end
    end
end

function twogrid_chunk!(mg, h::ChunkLevel, L::Int)
    be = h.be; gf = mg.geo[L+1]; h2 = exp2(-2.0 * L); ox, oy, oz = gf.off; nx, ny, nz = gf.n
    t00 = time()
    smooth_chunk!(mg, h, L, mg.npre)
    sc() do
        uc = mg.u[L]; fc = mg.f[L]; usave = mg.usave[L]
        for ch in h.chunks          # restrict u (+ usave)
            uf = ub_ta(h, ch); up_proc!(h, h.ub, h.u, ch)
            il, ni = M2GSP.itl_of(be, uf)
            M2GSP.launch(M2GSP.k_restrict_t!, be, ni * 512, uc, usave, uf, il, ox, oy, oz)
        end
        for ch in h.chunks          # ghost fill from the restricted parent, f_c
            n = ntile(ch) * B3; zero_range!(h.ub, n); uf = ub_ta(h, ch)
            up!(h, h.ub, h.u, ch; ghost=false)
            M2GSP.interp_cf_ta!(mg, L, uf, uc)
            up_f!(h, ch); ff = fb_ta(h, ch)
            M2GSP.launch_fcfuse_smem!(be, fc, ff, uf, uc, ox, oy, oz, h2)
        end
    end
    tA = time() - t00
    t0 = time()
    M2GSP.lt_pause(mg, L); L == 1 || L - 1 < LSTOP[] || twogrid_st!(mg, L - 1, CHHOOK[]); M2GSP.lt_resume(mg, L)
    TBT["old_coarse"] = get(TBT, "old_coarse", 0.0) + time() - t0; TBT["old_A"] = get(TBT, "old_A", 0.0) + tA
    t0 = time()
    sc() do
        uc = mg.u[L]; usave = mg.usave[L]
        for ch in h.chunks
            uf = ub_ta(h, ch); up_proc!(h, h.ub, h.u, ch)
            il, ni = M2GSP.itl_of(be, uf)
            M2GSP.launch(M2GSP.k_prolong_t!, be, ni * 4096, uf, uc, usave, il, ox, oy, oz, 2 * (nx ÷ 2), 2 * (ny ÷ 2), 2 * (nz ÷ 2))
            down_proc!(h, h.u, h.ub, ch)
        end
    end
    smooth_chunk!(mg, h, L, mg.npost)
    KernelAbstractions.synchronize(be); TBT["old_B"] = get(TBT, "old_B", 0.0) + time() - t0
end

function _psi_chunk(mg, h::ChunkLevel, L::Int, stubs=nothing)
    be = h.be; g = mg.geo[L+1]; h2 = exp2(-2.0 * L); hasf = L < mg.lmax
    gf = hasf ? mg.geo[L+2] : g
    Sd = 0.0; Su = 0.0; Sr = 0.0; Sf = 0.0
    for ch in h.chunks
        n = ntile(ch) * B3; zero_range!(h.ub, n)
        uf = ub_ta(h, ch); upv = uprev_ta(h, ch)
        up!(h, h.ub, h.u, ch)
        up_f!(h, ch); ff = fb_ta(h, ch); zero_range!(h.wb, 2 * n)
        t0 = time(); copyto!(reinterpret(Float64, view(h.wb, 1:2*h.nmax*B3)), 1, h.uprev, (first(ch.ia) - 1) * B3 + 1, length(ch.ia) * B3)
        ch.ng > 0 && copyto!(reinterpret(Float64, view(h.wb, 1:2*h.nmax*B3)), ch.nit * B3 + 1, h.uprev, (h.nit + first(ch.ga) - 1) * B3 + 1, ch.ng * B3)
        h.t_up += time() - t0; h.bytes_up += (length(ch.ia) + ch.ng) * B3 * 8
        il, ni = M2GSP.itl_of(be, uf)
        sd = KernelAbstractions.zeros(be, Float64, ni * 256); su = similar(sd); sr = similar(sd); sf = similar(sd)
        M2GSP.launch(M2GSP.k_psi_t!, be, ni * 256, sd, su, sr, sf, uf, upv, ff, hasf ? stubs[L+2] : uf, il, h2, gf.off[1], gf.off[2], gf.off[3], gf.n[1], gf.n[2], gf.n[3], hasf)
        Sd += Float64(sum(sd)); Su += Float64(sum(su)); Sr += Float64(sum(sr)); Sf += Float64(sum(sf))
        CUDA.unsafe_free!(sd); CUDA.unsafe_free!(su); CUDA.unsafe_free!(sr); CUDA.unsafe_free!(sf)
    end
    return (Su > 0 ? sqrt(Sd / Su) : 0.0, Sr, Sf)
end

"restrict the f of chunked level L onto level L-1 (end of a solve); the parent is the device level `mg.f[L]` or, if chunked, its host f paged as slabs"
function _restrict_f_chunk!(mg, h::ChunkLevel, L::Int)
    be = h.be; gf = mg.geo[L+1]; ox, oy, oz = gf.off
    if h.par !== nothing
        for ch in h.chunks
            pc = par_chunk(h, ch.s); pup!(h, h.pf, h.par.f, pc); V = pta(h, pc, h.pf)
            up_f!(h, ch); ff = fb_ta(h, ch)
            il, ni = M2GSP.itl_of(be, ff)
            M2GSP.launch(k_restrict_tl!, be, ni * 512, V, ff, il, ox, oy, oz)
            KernelAbstractions.synchronize(be); pdown!(h, h.par.f, h.pf, pc)
        end
        return
    end
    sc() do
        V = mg.f[L]
        for ch in h.chunks
            up_f!(h, ch); ff = fb_ta(h, ch)
            il, ni = M2GSP.itl_of(be, ff)
            M2GSP.launch(k_restrict_tl!, be, ni * 512, V, ff, il, ox, oy, oz)
        end
    end
end
@kernel function k_restrict_tl!(V, v, il, ox, oy, oz)
    g = @index(Global)
    i0, j0, k0 = M2GSP.ccell(g, il)
    i2 = 2 * i0; j2 = 2 * j0; k2 = 2 * k0
    if M2GSP.isdom(v, i2, j2, k2)
        T = eltype(V)
        M2GSP.st!(V, i0 + ox, j0 + oy, k0 + oz, T(0.125) * (M2GSP.ld(v, i2 + 1, j2, k2) + M2GSP.ld(v, i2, j2 + 1, k2) + M2GSP.ld(v, i2, j2, k2 + 1) + M2GSP.ld(v, i2 + 1, j2 + 1, k2) +
                                                              M2GSP.ld(v, i2 + 1, j2, k2 + 1) + M2GSP.ld(v, i2 + 1, j2 + 1, k2 + 1) + M2GSP.ld(v, i2, j2 + 1, k2 + 1) + M2GSP.ld(v, i2, j2, k2)))
    end
end

"FMG initial guess of a chunked level: u = injection of the parent solution on the processed tiles"
function _fmg_chunk!(mg, h::ChunkLevel, L::Int)
    be = h.be; gf = mg.geo[L+1]; ox, oy, oz = gf.off; nx, ny, nz = gf.n
    function one(ch, uc, usave)
        n = ntile(ch) * B3; zero_range!(h.ub, n); uf = ub_ta(h, ch)
        il, ni = M2GSP.itl_of(be, uf)
        M2GSP.launch(M2GSP.k_prolong_t!, be, ni * 4096, uf, uc, usave, il, ox, oy, oz, 2 * (nx ÷ 2), 2 * (ny ÷ 2), 2 * (nz ÷ 2))
        down_proc!(h, h.u, h.ub, ch)
    end
    if h.par !== nothing
        for ch in h.chunks
            pc = par_chunk(h, ch.s); pup!(h, h.pu, h.par.u, pc); pup!(h, h.pus, h.usave, pc)
            one(ch, pta(h, pc, h.pu), pta(h, pc, h.pus)); KernelAbstractions.synchronize(be)
        end
        return
    end
    sc() do
        uc = mg.u[L]; usave = mg.usave[L]
        for ch in h.chunks; one(ch, uc, usave); end
    end
end
const CHHOOK = Ref{Any}(nothing)
"the hook object consumed by solve_st! / twogrid_st! / psi_level: one ChunkLevel per chunked level"
chunk_hook(h::ChunkLevel) = chunk_hook([h])
function chunk_hook(hs::Vector{ChunkLevel})
    by = Dict(h.L => h for h in hs)
    hk = (active=(L -> haskey(by, L)), twogrid! = ((mg, L) -> (h = by[L]; h.tb === nothing ? twogrid_chunk!(mg, h, L) : twogrid_tb!(mg, h, L))), psi=((mg, L, stubs) -> psi_chunk(mg, by[L], L, stubs)),
          zero! = (() -> for h in hs; tfill!(h.u, 0.0); tfill!(h.uprev, 0.0); end), zero_usave! = (() -> for h in hs; h.usave === nothing || tfill!(h.usave, 0.0); end),
          cpy_prev! = (L -> tcopy!(by[L].uprev, by[L].u)), restrict_f! = ((mg, L) -> restrict_f_chunk!(mg, by[L], L)), fmg! = ((mg, L) -> fmg_chunk!(mg, by[L], L)), levels=sort!(collect(keys(by))), by=by)
    CHHOOK[] = hk
    return hk
end

# ------------------------------------------------------------------------------------------------------------------------------ list-based kernels of the chunked finest level
const a8 = M2GIC.a8
const st! = M2GSP.st!
const ld = M2GSP.ld
@kernel function k_src2_t!(f, @Const(u), il, h2_144)
    g = @index(Global)
    ix, iy, iz = M2GSP.fcell(g, il)
    if M2GSP.isdom(f, ix, iy, iz)
        c = a8(u, ix, iy, iz)
        D00 = ((a8(u, ix - 4, iy, iz) + a8(u, ix + 4, iy, iz)) - 16.0 * (a8(u, ix - 3, iy, iz) + a8(u, ix + 3, iy, iz)) + 64.0 * (a8(u, ix - 2, iy, iz) + a8(u, ix + 2, iy, iz)) + 16.0 * (a8(u, ix - 1, iy, iz) + a8(u, ix + 1, iy, iz)) - 130.0 * c) * h2_144
        D11 = ((a8(u, ix, iy - 4, iz) + a8(u, ix, iy + 4, iz)) - 16.0 * (a8(u, ix, iy - 3, iz) + a8(u, ix, iy + 3, iz)) + 64.0 * (a8(u, ix, iy - 2, iz) + a8(u, ix, iy + 2, iz)) + 16.0 * (a8(u, ix, iy - 1, iz) + a8(u, ix, iy + 1, iz)) - 130.0 * c) * h2_144
        D22 = ((a8(u, ix, iy, iz - 4) + a8(u, ix, iy, iz + 4)) - 16.0 * (a8(u, ix, iy, iz - 3) + a8(u, ix, iy, iz + 3)) + 64.0 * (a8(u, ix, iy, iz - 2) + a8(u, ix, iy, iz + 2)) + 16.0 * (a8(u, ix, iy, iz - 1) + a8(u, ix, iy, iz + 1)) - 130.0 * c) * h2_144
        D01 = (64.0 * (a8(u, ix - 1, iy - 1, iz) - a8(u, ix - 1, iy + 1, iz) - a8(u, ix + 1, iy - 1, iz) + a8(u, ix + 1, iy + 1, iz)) -
               8.0 * (a8(u, ix - 2, iy - 1, iz) - a8(u, ix + 2, iy - 1, iz) - a8(u, ix - 2, iy + 1, iz) + a8(u, ix + 2, iy + 1, iz) + a8(u, ix - 1, iy - 2, iz) - a8(u, ix - 1, iy + 2, iz) - a8(u, ix + 1, iy - 2, iz) + a8(u, ix + 1, iy + 2, iz)) +
               1.0 * (a8(u, ix - 2, iy - 2, iz) - a8(u, ix - 2, iy + 2, iz) - a8(u, ix + 2, iy - 2, iz) + a8(u, ix + 2, iy + 2, iz))) * h2_144
        D02 = (64.0 * (a8(u, ix - 1, iy, iz - 1) - a8(u, ix - 1, iy, iz + 1) - a8(u, ix + 1, iy, iz - 1) + a8(u, ix + 1, iy, iz + 1)) -
               8.0 * (a8(u, ix - 2, iy, iz - 1) - a8(u, ix + 2, iy, iz - 1) - a8(u, ix - 2, iy, iz + 1) + a8(u, ix + 2, iy, iz + 1) + a8(u, ix - 1, iy, iz - 2) - a8(u, ix - 1, iy, iz + 2) - a8(u, ix + 1, iy, iz - 2) + a8(u, ix + 1, iy, iz + 2)) +
               1.0 * (a8(u, ix - 2, iy, iz - 2) - a8(u, ix - 2, iy, iz + 2) - a8(u, ix + 2, iy, iz - 2) + a8(u, ix + 2, iy, iz + 2))) * h2_144
        D12 = (64.0 * (a8(u, ix, iy - 1, iz - 1) - a8(u, ix, iy - 1, iz + 1) - a8(u, ix, iy + 1, iz - 1) + a8(u, ix, iy + 1, iz + 1)) -
               8.0 * (a8(u, ix, iy - 2, iz - 1) - a8(u, ix, iy + 2, iz - 1) - a8(u, ix, iy - 2, iz + 1) + a8(u, ix, iy + 2, iz + 1) + a8(u, ix, iy - 1, iz - 2) - a8(u, ix, iy - 1, iz + 2) - a8(u, ix, iy + 1, iz - 2) + a8(u, ix, iy + 1, iz + 2)) +
               1.0 * (a8(u, ix, iy - 2, iz - 2) - a8(u, ix, iy - 2, iz + 2) - a8(u, ix, iy + 2, iz - 2) + a8(u, ix, iy + 2, iz + 2))) * h2_144
        st!(f, ix, iy, iz, eltype(f)(D00 * D11 - D01 * D01 + D00 * D22 - D02 * D02 + D11 * D22 - D12 * D12))
    end
end
@kernel function k_subc_t!(f, il, c)
    g = @index(Global)
    i0, j0, k0 = M2GSP.fcell(g, il)
    if M2GSP.isdom(f, i0, j0, k0)
        M2GSP.st!(f, i0, j0, k0, M2GSP.ld(f, i0, j0, k0) - eltype(f)(c))
    end
end
@kernel function k_fd6_t!(out, u, il, dir, hh, scale)
    g = @index(Global)
    i0, j0, k0 = M2GSP.fcell(g, il)
    if M2GSP.isdom(u, i0, j0, k0)
        di = dir == 0 ? 1 : 0; dj = dir == 1 ? 1 : 0; dk = dir == 2 ? 1 : 0
        s = (-M2GIC.g6(u, i0, j0, k0, di, dj, dk, -3) + 9.0 * M2GIC.g6(u, i0, j0, k0, di, dj, dk, -2) - 45.0 * M2GIC.g6(u, i0, j0, k0, di, dj, dk, -1) +
             45.0 * M2GIC.g6(u, i0, j0, k0, di, dj, dk, 1) - 9.0 * M2GIC.g6(u, i0, j0, k0, di, dj, dk, 2) + M2GIC.g6(u, i0, j0, k0, di, dj, dk, 3)) * hh
        M2GSP.st!(out, i0, j0, k0, eltype(out)((Float64(M2GSP.ld(out, i0, j0, k0)) + s) * scale))
    end
end

# ------------------------------------------------------------------------------------------------------------------------------ pipeline helpers of the chunked finest level
function tconv!(D, S)       # D .= S (threaded, element-type conversion)
    n = length(S); B = cld(n, 64 * Threads.nthreads())
    Threads.@threads for b in 1:cld(n, B)
        lo = (b - 1) * B + 1; hi = min(n, b * B); @inbounds for i in lo:hi; D[i] = eltype(D)(S[i]); end
    end
    return D
end
"""
host buffers of the big per-level keeps (u1 finest, f1, fvfin, f2fin, block-conv outputs).  With `SPILL[]` set (a directory on the scratch disk) they are memory-mapped files
(page cache, reclaimable: they do not count as anonymous RSS and are written back instead of swapped); otherwise plain (pinned) host arrays.
"""
const SPILL = Ref("")
const SPILLN = Ref(0)
# step 4i: `det` = deterministic file name <name>.bin in `dir` (checkpoint files: the file outlives the process, a restart finds it again); `dir` overrides SPILL[]
function hostbuf(::Type{T}, dims...; name::String="buf", det::Bool=false, dir::String="") where {T}
    base = isempty(dir) ? SPILL[] : dir
    isempty(base) && return pinned(T, dims...)
    mkpath(base); det || (SPILLN[] += 1)
    path = det ? joinpath(base, @sprintf("%s.bin", name)) : joinpath(base, @sprintf("%s_%d.bin", name, SPILLN[]))
    A = open(io -> Mmap.mmap(io, Array{T,length(dims)}, dims; grow=true, shared=true), path, "w+")
    return A
end
"read-only memory map of an existing checkpoint file (size checked); the element count must match the file"
function hostmap(::Type{T}, dims...; name::String, dir::String) where {T}
    path = joinpath(dir, name * ".bin")
    filesize(path) == prod(dims) * sizeof(T) || error("hostmap: $path has size $(filesize(path)), expected $(prod(dims) * sizeof(T))")
    return open(io -> Mmap.mmap(io, Array{T,length(dims)}, dims; shared=true), path, "r")
end
function spill_free!(A)
    isempty(SPILL[]) && return
    try; finalize(A); catch; end
end
tf32(S; name::String="f32", det::Bool=false, dir::String="") = tconv!(hostbuf(Float32, size(S)...; name, det, dir), S)

"MUSIC cut_patch mean enforcement of the finest level: f += c, c = mean over the D cells of (parent value - f); returns c"
function _shift_chunk!(mg, h::ChunkLevel, par, goff, n)
    be = h.be; sd_ = 0.0; sn_ = 0
    function one(ch, parta)
        up_f!(h, ch); ff = fb_ta(h, ch); il, ni = M2GSP.itl_of(be, ff)
        sd = KernelAbstractions.zeros(be, Float64, ni); sn = KernelAbstractions.zeros(be, Int, ni)
        Main_.M2GConv.DD._launch!(Main_.M2GConv.k_shift_sums!, be, ni, sd, sn, ff.d, parta, il, n[1], n[2], n[3], goff[1], goff[2], goff[3])
        KernelAbstractions.synchronize(be)
        a = Array(sd); b = Array(sn); for q in eachindex(a); sd_ += a[q]; sn_ += b[q]; end
    end
    if h.par !== nothing
        for ch in h.chunks
            pc = par_chunk(h, ch.s); pup!(h, h.pf, h.par.f, pc); one(ch, pta(h, pc, h.pf))
        end
    else
        sc() do
            for ch in h.chunks; one(ch, par); end
        end
    end
    c = sd_ / sn_
    n_ = length(h.f); B = cld(n_, 64 * Threads.nthreads())
    Threads.@threads for b in 1:cld(n_, B)
        lo = (b - 1) * B + 1; hi = min(n_, b * B); @inbounds for i in lo:hi; h.f[i] += c; end
    end
    return c
end

"2LPT source of the first-order potential u1 (host F64 tile storage of the full level) -> h.f on D (zero elsewhere)"
function _src2_chunk!(h::ChunkLevel, u1h, L::Int)
    be = h.be; tfill!(h.f, 0.0)
    for ch in h.chunks
        n = ntile(ch) * B3; zero_range!(h.ub, n); zero_range!(h.fb, n)
        uf = ub_ta(h, ch); ff = fb_ta(h, ch)
        up!(h, h.ub, u1h, ch)
        il, ni = M2GSP.itl_of(be, uf)
        M2GSP.launch(k_src2_t!, be, ni * 4096, ff, uf, il, (2.0^L)^2 / 144.0)
        down_proc!(h, h.f, h.fb, ch)
    end
end
function _subc_chunk!(h::ChunkLevel, c::Float64)
    be = h.be
    for ch in h.chunks
        n = ntile(ch) * B3; zero_range!(h.fb, n); ff = fb_ta(h, ch); up_f!(h, ch)
        il, ni = M2GSP.itl_of(be, ff)
        M2GSP.launch(k_subc_t!, be, ni * 4096, ff, il, c)
        down_proc!(h, h.f, h.fb, ch)
    end
end

"""
    out_finest!(h, hy, c, u1h, ffin_h, outcoarse, L, off, scale, S, Hh, io)

Finest-level output of component c: hybrid FFT (blocks of the processed cores) -> x 2^-L -> + fd6 of u1 -> restrict onto the covered cells of `outcoarse` (device TA, level L-1) and
the tile data of the processed tiles written to `io` (in slot order).  The device buffers of the MG (u / d / dl halves of wb) are reused: the MG state is gone by then.
"""
function _out_finest!(h::ChunkLevel, hy, c::Int, u1h, ffin_h, outcoarse, L::Int, off, scale::Float64, S::Int, Hh::Int, io)
    be = h.be; ox, oy, oz = off
    for ch in h.chunks
        n = ntile(ch) * B3
        zero_range!(h.ub, n); zero_range!(h.wb, 2 * h.nmax * B3)
        uf = ub_ta(h, ch); o = d_ta(h, ch); ffin = dl_ta(h, ch)
        up!(h, h.ub, u1h, ch)
        up!(h, h.wb, ffin_h, ch; ghost=false, off=h.nmax * B3)
        M2GSP.hybrid_blk!(hy, o, ffin, ch.s, c; S=S, Hh=Hh)
        M2GSP.scale_all!(be, o, 1.0 / 2.0^L)
        il, ni = M2GSP.itl_of(be, o)
        M2GSP.launch(k_fd6_t!, be, ni * 4096, o, uf, il, c, 2.0^L / 60.0, scale)
        M2GSP.launch(k_restrict_tl!, be, ni * 512, outcoarse, o, il, ox, oy, oz)
        KernelAbstractions.synchronize(be)
        write(io, Array(view(o.d, :, :, :, ch.pr)))
    end
end

"host F64/F32 (nz, ny, nx) array of the level box -> tile storage of the interior tiles (cells outside the box stay 0)"
function set_dense!(Dt, s::SLev, A)
    B = s.B; nx, ny, nz = s.n
    size(A) == (nz, ny, nx) || error("set_dense!: size")
    Threads.@threads for sl in 1:length(s.it)
        t = s.it[sl]; x0 = t[1] * B; y0 = t[2] * B; z0 = t[3] * B
        nxx = min(B, nx - x0); nyy = min(B, ny - y0); nzz = min(B, nz - z0)
        view(Dt, 1:nzz, 1:nyy, 1:nxx, sl) .= eltype(Dt).(view(A, z0+1:z0+nzz, y0+1:y0+nyy, x0+1:x0+nxx))
    end
    return Dt
end


# ---- step 4h: lazily allocated device buffers: every public chunk operation runs under withbufs (buffers + cache eviction; no-ops for eager levels)
psi_chunk(mg, h::ChunkLevel, L::Int, stubs=nothing) = withbufs(() -> _psi_chunk(mg, h, L, stubs), h; wide=true, slabs=false)
restrict_f_chunk!(mg, h::ChunkLevel, L::Int) = withbufs(() -> _restrict_f_chunk!(mg, h, L), h)
fmg_chunk!(mg, h::ChunkLevel, L::Int) = withbufs(() -> _fmg_chunk!(mg, h, L), h)
shift_chunk!(mg, h::ChunkLevel, par, goff, n) = withbufs(() -> _shift_chunk!(mg, h, par, goff, n), h)
src2_chunk!(h::ChunkLevel, u1h, L::Int) = withbufs(() -> _src2_chunk!(h, u1h, L), h; slabs=false)
subc_chunk!(h::ChunkLevel, c::Float64) = withbufs(() -> _subc_chunk!(h, c), h; slabs=false)
out_finest!(h::ChunkLevel, args...) = withbufs(() -> _out_finest!(h, args...), h; wide=true, slabs=false)

# ------------------------------------------------------------------------------------------------------------------------------ step 4i: output stage sized to the device
# The L30 output stage died allocating the MG chunk buffers (ub F64 + fb + wb 2 x F32 for the halo-2 chunks of the MG, 25.9 GiB) on top of the output hierarchy (outbuf).  The output
# needs only u (F64), the output block `o` and the source `ffin` (F32 each) = 16 B per tile cell, and only 1 halo tile layer (hybrid Hh = 16 = 1 tile, fd6 reach 3 cells), and the
# hybrid cores (S cells = kt tile layers) are aligned globally, so any z-slab partition gives the same bytes.  The chunks are re-planned (halo 1) for the free pool memory.
"hard pool limit of this process in bytes (JULIA_CUDA_HARD_MEMORY_LIMIT: bytes, <n>GiB / <n>MiB, or <n>%), else the device total"
function pool_limit_bytes()
    v = get(ENV, "JULIA_CUDA_HARD_MEMORY_LIMIT", "")
    tot = Int(CUDA.total_memory())
    isempty(v) && return tot
    m = match(r"^\s*([0-9.]+)\s*(GiB|MiB|GB|MB|%)?\s*$", v)
    m === nothing && return tot
    x = parse(Float64, m.captures[1]); u = m.captures[2]
    return u === nothing ? round(Int, x) : u == "GiB" ? round(Int, x * 2^30) : u == "MiB" ? round(Int, x * 2^20) : u == "GB" ? round(Int, x * 1e9) : u == "MB" ? round(Int, x * 1e6) : round(Int, x / 100 * tot)
end
function out_plan(be, s::SLev, kt::Int, avail::Int; target0::Int=200_000)
    target = target0
    while true
        chunks = make_chunks(be, s, target; kt, halo=1)
        nm = maximum(ntile(c) for c in chunks)
        nm * B3 * 16 <= avail && return chunks, nm
        target <= 1 && error("out_plan: one slab ($nm tiles, $(round(nm * B3 * 16 / 2^30; digits=2)) GiB) does not fit the free pool ($(round(avail / 2^30; digits=2)) GiB)")
        target = max(1, target * 7 ÷ 10)
    end
end
"free the device list caches of a chunk level (GS warp lists, ghost/face lists, TB lists, parent slabs): the MG is gone, the output re-creates what it needs"
function release_chunk_caches!(h::ChunkLevel)
    for ch in h.chunks; empty!(ch.s.ex); ch.s.cl = nothing; end
    if h.tb !== nothing
        for t in h.tb.chunks; empty!(t.lists); empty!(t.ch.s.ex); t.ch.s.cl = nothing; end
    end
    empty!(h.pcache); empty!(h.s.ex); h.s.cl = nothing
    return nothing
end
"""
    out_finest_sized!(be, s, hy, c, u1h, ffin_h, outcoarse, L, off, scale, S, Hh, io; avail)

Same arithmetic as `out_finest!` on a standalone slab plan (needs only the finest SLev, no ChunkLevel): u1h (F64) / ffin_h (F32) host tile storage of the full level (interior then ghost tiles).
`avail` = pool bytes the chunk buffers may use.  Returns the number of chunks.
"""
function out_finest_sized!(be, s::SLev, hy, c::Int, u1h, ffin_h, outcoarse, L::Int, off, scale::Float64, S::Int, Hh::Int, io; avail::Int, chunks=nothing)
    ox, oy, oz = off; nit = length(s.it)
    kt = S ÷ s.B
    chunks === nothing && ((chunks, _) = out_plan(be, s, kt, avail))
    nm = maximum(ntile(ch) for ch in chunks)
    ub = KernelAbstractions.zeros(be, Float64, nm * B3); wb = KernelAbstractions.zeros(be, Float32, 2 * nm * B3)
    try
        for ch in chunks
            n = ntile(ch) * B3
            fill!(view(ub, 1:n), 0); fill!(wb, 0)
            uf = ta_of(be, ch.s, reshape(view(ub, 1:n), 16, 16, 16, ntile(ch)))
            o = ta_of(be, ch.s, reshape(view(wb, 1:n), 16, 16, 16, ntile(ch)))
            ffin = ta_of(be, ch.s, reshape(view(wb, nm * B3 + 1:nm * B3 + n), 16, 16, 16, ntile(ch)))
            copyto!(ub, 1, u1h, (first(ch.ia) - 1) * B3 + 1, length(ch.ia) * B3)
            ch.ng > 0 && copyto!(ub, ch.nit * B3 + 1, u1h, (nit + first(ch.ga) - 1) * B3 + 1, ch.ng * B3)
            copyto!(wb, nm * B3 + 1, ffin_h, (first(ch.ia) - 1) * B3 + 1, length(ch.ia) * B3)
            M2GSP.hybrid_blk!(hy, o, ffin, ch.s, c; S=S, Hh=Hh)
            M2GSP.scale_all!(be, o, 1.0 / 2.0^L)
            il, ni = M2GSP.itl_of(be, o)
            M2GSP.launch(k_fd6_t!, be, ni * 4096, o, uf, il, c, 2.0^L / 60.0, scale)
            M2GSP.launch(k_restrict_tl!, be, ni * 512, outcoarse, o, il, ox, oy, oz)
            KernelAbstractions.synchronize(be)
            write(io, Array(view(o.d, :, :, :, ch.pr)))
            empty!(ch.s.ex); ch.s.cl = nothing
        end
    finally
        CUDA.unsafe_free!(ub); CUDA.unsafe_free!(wb); CUDA.reclaim()
    end
    return length(chunks)
end

include(joinpath(@__DIR__, "m2g_chunktb.jl"))
