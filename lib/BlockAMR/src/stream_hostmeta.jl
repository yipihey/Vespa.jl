# stream_hostmeta.jl — W7 (L29 NJ-stream): per-streamed-block METADATA lives in pinned host memory.
#
# Before W7 every streamed block carried ~10-20 KB of device metadata for the life of the level: the cross-chunk face buffers
# (nx cells x all exchanged classes), the per-chunk job tables (sibling / prolongation / restriction / cross-chunk rectangles),
# the chunk Level's scales, block geometry and block lookup, the block-sparse MG face table of the chunk.  That is the binding
# device limit of an NJ >= 240 run (1e6+ streamed blocks).  Now (BAM_STREAM_HOSTMETA / BAM_STREAM_HOSTFB, both default on):
#   * HOST META.  A non-resident chunk keeps those arrays in pinned host blobs (`StChunk.hm`, one blob per element type).  The
#     K slot sets own capacity-sized `mt_*` device arrays (shared with the slot pool when the pool is shared); `_st_pass!`
#     uploads the chunk's blobs into the set of its pass inside the H2D bracket of the set (same event protocol as the data
#     classes) and binds the chunk Level / chunk fields to those arrays.  The arithmetic is unchanged: the kernels see the same
#     table entries (njobs / total are per chunk; capacity padding is never read).
#   * HOST FACE BUFFERS.  `ss.fb[k][i]` are `HostFB`s: pinned host arrays in a PAIR-MAJOR layout (source chunk, destination
#     chunk, job order).  A chunk's exports are ONE contiguous host range, its imports one range per peer chunk.  Export / import
#     kernels run against per-slot-set device STAGING arrays (`fbs_<tag>_e` / `_i`), sized for one chunk; the export stage is
#     copied to the host after the chunk's compute (the pass's D2H bracket), the import stage is filled by ordered H2D copies from
#     the host buffers when the chunk asks for them.  The job tables of the exporting / importing chunks carry the stage offsets in
#     record field 12; the order of jobs inside every table is unchanged, so the discrete solution is bit-identical.
# Resident chunks (nresident > 0) keep their device metadata; the flags BAM_STREAM_HOSTMETA=0 / BAM_STREAM_HOSTFB=0 restore the
# pre-W7 behaviour exactly.

_st_hostmeta_on() = get(ENV, "BAM_STREAM_HOSTMETA", "1") == "1"
_st_hostfb_on() = get(ENV, "BAM_STREAM_HOSTFB", "1") == "1"

# M17: device array key of metadata table `k` of element type T.  The slot sets (and a shared slot pool) are common to all streamed
# levels, so a level whose particle-lookup key is Int128 (lattice > 2^21 blocks/dim, from level 17 at nbase 128, B=8) must not share
# `mt_pkey` with the Int64 levels: the wide variants get their own `mt_<k>_w` array.
_st_mtkey(k::Symbol, ::Type{T}) where {T} = T === Int128 ? Symbol(:mt_, k, :_w) : Symbol(:mt_, k)

# ── pair-major layout of the cross-chunk face-buffer cells ────────────────────────────────────────────────────────────
function _st_fb_layout(gsib, chunk_of, nch::Int)
    nj = gsib.njobs; J = gsib.jobs
    cdv = zeros(Int32, nj); csv = zeros(Int32, nj); ncell = zeros(Int, nj)
    xs = Int[]
    for j in 1:nj
        b = (j - 1) * _JOB
        cd = chunk_of(J[b+1]); cs = chunk_of(J[b+2])
        cdv[j] = cd; csv[j] = cs
        if cd != cs
            push!(xs, j); ncell[j] = Int(J[b+9]) * Int(J[b+10]) * Int(J[b+11])
        end
    end
    ord = sort(xs; by = j -> (csv[j], cdv[j], j))
    G = zeros(Int, nj)
    cur = 0
    expstart = fill(typemax(Int), nch); expend = zeros(Int, nch)
    pairs = Dict{Tuple{Int,Int},Tuple{Int,Int}}()
    for j in ord
        G[j] = cur; cs = Int(csv[j]); cd = Int(cdv[j])
        k = (cs, cd)
        if haskey(pairs, k)
            b0, l0 = pairs[k]; pairs[k] = (b0, l0 + ncell[j])
        else
            pairs[k] = (cur, ncell[j])
        end
        expstart[cs] = min(expstart[cs], cur); cur += ncell[j]; expend[cs] = cur
    end
    imp = [Tuple{Int,Int,Int}[] for _ in 1:nch]
    istart = Dict{Tuple{Int,Int},Int}()
    run = zeros(Int, nch)
    for (cs, cd) in sort!(collect(keys(pairs)); by = k -> (k[2], k[1]))
        b0, len = pairs[(cs, cd)]
        istart[(cs, cd)] = run[cd]
        push!(imp[cd], (b0 + 1, run[cd] + 1, len))
        run[cd] += len
    end
    eoff = zeros(Int, nj); ioff = zeros(Int, nj)
    for j in xs
        cs = Int(csv[j]); cd = Int(cdv[j])
        eoff[j] = G[j] - expstart[cs]
        ioff[j] = istart[(cs, cd)] + (G[j] - pairs[(cs, cd)][1])
    end
    expr = UnitRange{Int}[expstart[c] == typemax(Int) ? (1:0) : (expstart[c] + 1:expend[c]) for c in 1:nch]
    return (; nx = cur, eoff, ioff, expr, imp, cap_exp = maximum(length, expr; init = 0), cap_imp = maximum(run; init = 0))
end

mutable struct FBX
    be       :: Any
    eng      :: Any
    expr     :: Vector{UnitRange{Int}}                    # per chunk: host range of its exports (1-based)
    imp      :: Vector{Vector{Tuple{Int,Int,Int}}}        # per chunk: (host offset, stage offset, length) per peer, 1-based
    cap_exp  :: Int
    cap_imp  :: Int
    cur_ch   :: Any
    cur_set  :: Any
    pend     :: Vector{Tuple{Any,Int,Any,Int,Int}}        # pending D2H of the current chunk: (host, hoff, stage, soff, n)
    rstage   :: Dict{Symbol,Any}                          # staging of resident chunks
    tags     :: Dict{Symbol,DataType}
end
FBX(be, eng, expr, imp, cap_exp, cap_imp) =
    FBX(be, eng, expr, imp, cap_exp, cap_imp, nothing, nothing, Tuple{Any,Int,Any,Int,Int}[], Dict{Symbol,Any}(), Dict{Symbol,DataType}())

"A face-buffer array in pinned host memory (see the file header); `tag` names its staging arrays."
struct HostFB{T}
    host :: Vector{T}
    tag  :: Symbol
    fbx  :: FBX
end
Base.eltype(::Type{HostFB{T}}) where {T} = T
Base.length(h::HostFB) = length(h.host)
Base.similar(h::HostFB{T}) where {T} = HostFB{T}(_st_host_alloc(h.fbx.be, T, length(h.host)), h.tag, h.fbx)

_fbs_key(tag::Symbol, kind::Symbol) = Symbol("fbs_", tag, kind === :imp ? "_i" : "_e")
_st_fbx_tag!(x::FBX, tag::Symbol, T::DataType) = (x.tags[tag] = T; nothing)

# grow (or create) the device array `key` of every set dict to ≥ len elements of eltype T (a shared pool's arrays are replaced
# only with no pass in flight: engine + device synchronized first)
function _st_extra!(be, eng, sets, key::Symbol, ::Type{T}, len::Int) where {T}
    len = max(len, 1); synced = false
    for d in sets
        a = get(d, key, nothing)
        (a !== nothing && length(a) >= len && eltype(a) === T) && continue
        if a !== nothing && !synced
            eng === nothing || _st_sync!(eng)
            KA.synchronize(be); synced = true
        end
        a === nothing || finalize(a)
        d[key] = device_zeros(be, T, (len,))
    end
    return nothing
end

function _st_fbx_alloc!(x::FBX, sets)
    for (tag, T) in x.tags
        for (kind, cap) in ((:exp, x.cap_exp), (:imp, x.cap_imp))
            key = _fbs_key(tag, kind)
            _st_extra!(x.be, x.eng, sets, key, T, cap)
            a = get(x.rstage, key, nothing)
            (a !== nothing && length(a) >= max(cap, 1) && eltype(a) === T) || (x.rstage[key] = device_zeros(x.be, T, (max(cap, 1),)))
        end
    end
    return nothing
end

"A transient host face buffer `n` cells (default: the level's) with its staging arrays registered on `ss` (flags of the regrid criterion)."
function _st_hfb_new!(ss, ::Type{T}, tag::Symbol) where {T}
    x = ss.fbx
    _st_fbx_tag!(x, tag, T)
    _st_fbx_alloc!(x, ss.sets)
    return HostFB{T}(_st_host_alloc(x.be, T, max(ss.nx, 1)), tag, x)
end

# M17: the array behind a face-buffer entry (a HostFB, a plain device array when BAM_STREAM_HOSTFB=0, or a vector of them) for the memory reports
_fb_hostarr(h) = h isa HostFB ? h.host : (h isa AbstractVector && !isempty(h) && first(h) isa Union{HostFB,AbstractArray}) ? Any[_fb_hostarr(x) for x in h] : h

# the staging arrays a kernel works on, optionally filled from the host (import) — plain device arrays pass through
_fbstage(fb, kind::Symbol) = fb
_fbin(fb, kind::Symbol) = fb
_fbout(fb, kind::Symbol) = fb
_fb_ranges(x::FBX, kind::Symbol) =
    kind === :exp ? ((first(x.expr[x.cur_ch.c]), 1, length(x.expr[x.cur_ch.c])),) : x.imp[x.cur_ch.c]
_fbstage(fb::HostFB, kind::Symbol) = fb.fbx.cur_set[_fbs_key(fb.tag, kind)]
function _fbin(fb::HostFB, kind::Symbol)
    x = fb.fbx; stage = _fbstage(fb, kind)
    rs = _fb_ranges(x, kind); _tz = time_ns()
    XCAT_CUR[] = 5
    if get(ENV, "BAM_ST_ORDBATCH", "1") == "1"            # M14: one ordering event pair around all ranges
        any(r -> r[3] > 0, rs) && (_st_ord_begin!(x.eng); for (ho, so, n) in rs; n > 0 && _st_h2d!(x.eng, stage, so, fb.host, ho, n); end; _st_ord_end!(x.eng))
    else
        for (ho, so, n) in rs; n > 0 && _st_h2d_ordered!(x.eng, stage, so, fb.host, ho, n); end
    end
    XCAT_CUR[] = 6; XPH[7] += (time_ns() - _tz) * 1e-9
    return stage
end
function _fbout(fb::HostFB, kind::Symbol)
    x = fb.fbx; stage = _fbstage(fb, kind)
    any(p -> p[3] === stage, x.pend) && error("host face buffer: two exports into the staging array $(fb.tag) of one chunk")
    for (ho, so, n) in _fb_ranges(x, kind)
        n > 0 && push!(x.pend, (fb.host, ho, stage, so, n))
    end
    return stage
end
# resident chunk: plain synchronous copies after its compute
function _st_fbx_flush_sync!(x::FBX)
    isempty(x.pend) && return nothing
    KA.synchronize(x.be)
    for (h, ho, d, so, n) in x.pend; copyto!(h, ho, d, so, n); end
    empty!(x.pend)
    return nothing
end

# ── host metadata of a chunk ─────────────────────────────────────────────────────────────────────────────────────────
function _st_hm_tab!(ents, scal, name::Symbol, t::RectJobTable)
    push!(ents, Symbol(name, :_j) => (isempty(t.jobs) ? Int32[0] : Vector{Int32}(t.jobs)), Symbol(name, :_c) => Vector{Int32}(t.cellstart))
    scal[Symbol(name, :_n)] = t.njobs; scal[Symbol(name, :_t)] = t.total
    return nothing
end
function _st_hm_pack(be, ents::Vector{Pair{Symbol,Vector}}, scal::Dict{Symbol,Int})
    byT = Dict{DataType,Vector{Pair{Symbol,Vector}}}()
    for e in ents; push!(get!(() -> Pair{Symbol,Vector}[], byT, eltype(e.second)), e); end
    blobs = Dict{DataType,Vector}(); idx = Dict{Symbol,Tuple{DataType,Int,Int}}()
    for (T, lst) in byT
        blob = _st_host_alloc(be, T, max(sum(length(e.second) for e in lst), 1))
        o = 1
        for (k, v) in lst
            copyto!(blob, o, v, 1, length(v)); idx[k] = (T, o, length(v)); o += length(v)
        end
        blobs[T] = blob
    end
    return (; blobs, idx, scal)
end
function _st_hm_bind!(cl, ch, hm, set, be)
    arr(k::Symbol) = (T = hm.idx[k][1]; a = get(set, _st_mtkey(k, T), nothing); a === nothing ? device_zeros(be, T, (0,)) : a)
    tab(nm::Symbol) = RectJobTable(hm.scal[Symbol(nm, :_n)], hm.scal[Symbol(nm, :_t)], arr(Symbol(nm, :_j)), arr(Symbol(nm, :_c)))
    sib = tab(:sib); cl.tabs[:sib] = sib; cl.tabs[:sibf] = sib
    cl.tabs[:pro] = tab(:pro); cl.tabs[:proint] = tab(:proint); cl.tabs[:res] = tab(:res)
    cl.tabs[:cf] = arr(:cf)
    cl.tabs[:gi0] = arr(:gi0); cl.tabs[:gfr] = arr(:gfr); cl.tabs[:gfl] = arr(:gfl); cl.tabs[:pkey] = arr(:pkey); cl.tabs[:pslot] = arr(:pslot)
    cl.Dsc = arr(:Dsc); cl.Ssc = arr(:Ssc); cl.Esc = arr(:Esc); cl.Gsc = arr(:Gsc)
    if ch !== nothing
        ch.nbr = arr(:nbr); ch.ximp = tab(:X); ch.xexp = tab(:E); ch.xseed = tab(:S); ch.cfidx = arr(:cfidx)
    end
    return nothing
end
# the H2D of a chunk's metadata into the arrays of its slot set (inside the set's H2D bracket); returns the bytes
function _st_hm_upload!(eng, hm, set)
    nb = 0
    for (k, (T, o, len)) in hm.idx
        len > 0 || continue
        _st_h2d!(eng, set[_st_mtkey(k, T)], 1, hm.blobs[T], o, len)
        nb += len * sizeof(T)
    end
    return nb
end
function _st_meta_alloc!(be, eng, sets, caps::Dict{Symbol,Tuple{DataType,Int}})
    for (k, (T, len)) in caps
        _st_extra!(be, eng, sets, _st_mtkey(k, T), T, len)
    end
    return nothing
end

# ── accounting ───────────────────────────────────────────────────────────────────────────────────────────────────────
"Device bytes of the W7 machinery of a streamed level, per category (staging / meta slot arrays are chunk-sized; persistent per-block bytes are everything else)."
function stream_w7_inventory(lev::Level)
    ss = _stream(lev); seen = Base.IdSet{Any}()
    isx(k) = startswith(String(k), "fbs_"); ism(k) = startswith(String(k), "mt_")
    meta_slots = sum((_st_devbytes(d[k], seen) for d in ss.sets for k in keys(d) if ism(k)); init = 0)
    fb_stage = sum((_st_devbytes(d[k], seen) for d in ss.sets for k in keys(d) if isx(k)); init = 0)
    fb_stage += ss.fbx === nothing ? 0 : _st_devbytes(ss.fbx.rstage, seen)
    hostm = sum((ch.hm === nothing ? 0 : sum(length(b) * sizeof(eltype(b)) for b in values(ch.hm.blobs)) for ch in ss.chunks); init = 0)
    hostfb = 0
    for v in values(ss.fb), x in (v isa Vector ? v : [v])
        x isa HostFB && (hostfb += length(x.host) * sizeof(eltype(x.host)))
    end
    return (; meta_slots, fb_stage, host_meta = hostm, host_fb = hostfb)
end

"""
    stream_block_bytes(lev) -> NamedTuple

Persistent device bytes of a streamed level that scale with its number of blocks (`per_block` = bytes / blocks): the level's own
tables + block-sparse MG hierarchy, per-chunk device metadata (zero for host-meta chunks but their `vb`), device face buffers.
Excluded: the K slot sets, the chunk-sized `mt_*` / `fbs_*` arrays, and the chunk-sized shared scratch (`ss.shared`).
"""
function stream_block_bytes(lev::Level)
    ss = _stream(lev); seen = Base.IdSet{Any}()
    for v in values(ss.shared); v isa StreamLevel && continue; (v isa Level || v isa AMRHierarchy) || _st_devbytes(v, seen); end
    for set in ss.sets; _st_devbytes(set, seen); end
    ss.fbx === nothing || _st_devbytes(ss.fbx.rstage, seen)
    tabs = sum((_st_devbytes(v, seen) for (k, v) in lev.tabs if k !== :stream); init = 0)
    chunks = 0
    for ch in ss.chunks
        chunks += _st_devbytes((ch.nbr, ch.ximp, ch.xexp, ch.xseed, ch.cfidx), seen)
        chunks += _st_devbytes(ch.cl.tabs, seen) + _st_devbytes((ch.cl.Dsc, ch.cl.Ssc, ch.cl.Esc, ch.cl.Gsc, ch.cl.live_d), seen)
        ch.resident && (chunks += _st_devbytes(ch.set, seen))
    end
    fb = _st_devbytes(ss.fb, seen)
    tot = tabs + chunks + fb
    return (; tabs, chunks, fb, total = tot, per_block = tot / max(ss.nb, 1))
end
