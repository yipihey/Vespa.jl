# stream.jl — ADR-0009 S3/S4: the pinned staging executor (memory mode `:stream`) and the residency policy.
#
# A STREAMED level keeps its block pools in pinned host memory; the device holds K rotating chunk slot sets (plus the
# chunks the residency plan keeps resident).  A chunk is a contiguous range of the level's slots after the Morton
# compaction (`compact_level!`: live = 1:n in Morton order), so its own blocks are ONE contiguous DMA per field.
# Each chunk carries a `Level` of its own (`cl`, the chunk Level): chunk-local slots 1:n, chunk-local scales, and every
# job table remapped to chunk-local slots (built once per topology by `stream_level!`).  The existing level kernels
# run unchanged on a proxy hierarchy whose level l is the chunk Level — the arithmetic is the reference arithmetic.
#
# Pipeline (CUDA): three streams, H2D(i+1) | compute(i) | D2H(i−1), ordered by events, no host synchronization inside
# a level pass.  A pass loads only the classes its phase reads and writes back only the classes it modified.
#
# Cross-chunk data never needs a halo of whole blocks: every sibling ghost rectangle whose source block lies in another
# chunk goes through a DEVICE-RESIDENT face buffer (export from the source chunk while it is resident, import into the
# destination chunk's ghost), ping-ponged so a pass reads the state of the previous phase while it writes the next:
#   * gas R + species: exported after the K1 kick (stage B) and at the end of the hydro stage (C), imported by C;
#   * φ: exported at the end of every solve (stage B), imported by the next solve's entry (A) and exit (B);
#   * dm: the ghost-ring deposits of the cross rectangles, folded into their owner's active cells in a second pass.
# The block-sparse MG reads face neighbours through the face table; across a chunk boundary the chunk table points at
# the block's OWN ghost, which holds exactly the neighbour's value (sibling copy is exact).
#
# Stages of one W-cycle substep of a streamed level (leaf, parent resident):
#   A  gravity entry : rhs, Dirichlet ring, [seed], entry defect → compact r (resident MG work vectors)
#      (MG iterations on the resident compact vectors and the coarse MG levels; guard on the device)
#   B  gravity exit  : ring, [seed], φ += e, φ ghosts, K1 kick; φ + momenta/energy written back
#   C  hydro         : ghost fill, CTU, fine C/F capture, swap, K2, chem, max signal; gas written back
#   D  restriction   : (in the parent's substep) the chunk's R restricted into the resident parent
# Particles: deposit (2 passes: deposit + intra-chunk fold, cross-chunk fold), gather (1 pass).
#
# Restrictions of this stage (documented in ADR-0009 S3): a streamed level must be l ≥ 1, a LEAF (no live children)
# with a RESIDENT parent, CTU scheme, block-sparse MG (B-aligned), static topology while streamed (regrid errors;
# `stream_unconfigure!` → regrid → `stream_level!`).  Everything else keeps the resident path, bit-identical.

const _ST_GAS  = (:D, :S1, :S2, :S3, :Tau, :Ge)
const _ST_GASO = (:Do, :S1o, :S2o, :S3o, :Tauo, :Geo)
const _ST_KICK = (:S1, :S2, :S3, :Tau)
const _ST_DEBUG = Ref(false)
const _ST_DBGDUMP = Ref{Any}(nothing)        # debugging hook: f(ch, cl, r) after the stage-A defect of each chunk
"Residency-debug mode (tests): streamed levels' own pools become NaN-poisoned full-size arrays (any kernel that reads
them instead of a chunk slot poisons the result), unloaded classes of every chunk slot set are poisoned before each
compute, and the poison pools are verified untouched after every pass."
stream_debug!(on::Bool = true) = (_ST_DEBUG[] = on || get(ENV, "BAM_STREAM_DEBUG", "0") == "1")

# ── backend hooks (CPU defaults: synchronous copies, no streams; the CUDA extension overrides) ──────────────────────
_st_host_alloc(be, ::Type{T}, n::Integer) where {T} = zeros(T, n)
"""
    _st_host_free!(be, a)

M12: release a host pool made by `_st_host_alloc` NOW (CUDA: unpin + free the malloc block; the array must never be touched again).
CPU: empties the vector, so a stale use of a freed pool fails loudly in the tests.  Idempotent.  Used by the regrid re-stream to free the
old level's pools key by key while the new ones are built (peak = max(old, new) + one key, not old + new).
"""
_st_host_free!(be, a::AbstractVector) = (a isa Vector && resize!(a, 0); nothing)
_st_host_free!(be, a) = nothing
"Free every host array of a (nested) container of pools / `HostFB`s (face buffers, host-meta blobs, stash dicts)."
function _st_host_free_tree!(be, x)
    if x isa AbstractVector && isbitstype(eltype(x))
        _st_host_free!(be, x)
    elseif x isa AbstractDict
        for v in values(x); _st_host_free_tree!(be, v); end
    elseif x isa Union{Tuple,AbstractVector}
        for v in x; _st_host_free_tree!(be, v); end
    elseif x isa HostFB
        _st_host_free!(be, x.host)
    end
    return nothing
end
_st_engine(be, K::Int) = nothing
_st_h2d!(eng, d, doff::Int, h, hoff::Int, n::Int) = (n > 0 && copyto!(d, doff, h, hoff, n); nothing)
_st_d2h!(eng, h, hoff::Int, d, doff::Int, n::Int) = (n > 0 && copyto!(h, hoff, d, doff, n); nothing)
_st_pass_begin!(eng) = nothing
"ADR-0009 S8: the begin of a nested pass: wait for the previous pass's last D2H only if `wait_last`, for the earlier
compute only if `wait_comp` (new buffers were zero-filled on the compute stream)."
_st_pass_begin!(eng, wait_last::Bool, wait_comp::Bool) = nothing
_st_pass_end!(eng) = nothing
_st_h2d_begin!(eng, s::Int) = nothing
_st_h2d_end!(eng, s::Int) = nothing
_st_comp_begin!(eng, s::Int, loaded::Bool) = nothing
_st_comp_end!(eng, s::Int, stores::Bool) = nothing
_st_d2h_begin!(eng, s::Int) = nothing
_st_d2h_end!(eng, s::Int) = nothing
_st_sync!(eng) = nothing
"The copy (H2D) stream of `eng` waits for the last D2H of another engine `o` (host pools written by `o` coherent)."
_st_wait_other!(eng, o) = nothing
"The compute stream waits for every D2H issued so far (before overwriting a buffer a pass is still copying out)."
_st_compute_wait_d2h!(eng) = nothing
"Ordered H2D on the copy stream: after all earlier compute, and later compute waits for it (CPU: plain copy)."
_st_h2d_ordered!(eng, d, doff::Int, h, hoff::Int, n::Int) = (n > 0 && copyto!(d, doff, h, hoff, n); nothing)
"M14: one ordering event pair around a BATCH of `_st_h2d!` copies (the compute issued so far happens-before them, they happen-before the compute issued next) = the same order as `_st_h2d_ordered!` per copy, 2 events instead of 2 per copy"
_st_ord_begin!(eng) = nothing
_st_ord_end!(eng) = nothing
# M14: staged window copies (CUDA extension): a pinned gather buffer per (slot, class, kind), a device staging array and a scatter kernel on the H2D stream
_st_stage_ok(eng) = false
function _st_stage_vec! end
function _st_stage_dev! end
function _st_scatter_frames! end
# M18: staged ghost-frame copies of a packed parent (one copy + one scatter / gather kernel per class instead of one copy per run of F blocks)
function _st_gather_frames! end        # (eng, dst, src, pos, nrows, stride): dst[(j-1)*stride + c] = src[pos[j]*stride + c], on the COMPUTE stream
function _st_gstage_dev! end           # (eng, slot, key, T, n): a per-(set, class) device staging array of >= n elements for the gathered frames
_st_stage_wait!(eng, slot::Int) = nothing

"S7: pack the streamed classes (B³ actives only) unless the level is (or can become) a parent: children read their
parent's ghost frames.  S8: gravity-only levels too pack only when they can never have children (l = Lcap): a level
streamed before its children exist (born, deep zooms) must serve their windows without a re-stream."
_st_pack_rule(hier::AMRHierarchy, l::Int, go::Bool, haskids::Bool) =
    _ST_PACK[] && get(ENV, "BAM_STREAM_PACK", "1") == "1" && (_st_packparent_on() || (!haskids && l >= hier.Lcap))     # M11: with PACKPARENT every streamed level packs (a leaf that gains children is re-streamed, `flip`)

"""
M11 (BAM_STREAM_PACKPARENT=1, needs BAM_FRESH_PGHOST=1): a streamed PARENT level stores its classes PACKED (B³ actives per block, both twins) plus a
GHOST-FRAME POOL for the blocks whose ghost cells a child reads (`_st_fset`): the full frames of those blocks (ghosts exact) live in `ss.shared[:hostg]`
(rank-indexed by `ss.shared[:fidx]`), every other block's ghost cells are never read (the parent's own passes rebuild them by the ghost fill; the children
read only the F blocks' frames).  Loads put the F frames first, then the packed actives over them; stores write both back.
"""
function _st_packparent_on()
    on = get(ENV, "BAM_STREAM_PACKPARENT", "0") == "1"
    (on && !fresh_pghost()) && error("BAM_STREAM_PACKPARENT=1 requires BAM_FRESH_PGHOST=1 (the exchanges refresh the ghost cells the packed parents do not store)")
    return on
end
# M18: per-chunk descriptor of the F frames of a packed parent: (first row in the ghost pool, nF, device positions of the rows' blocks within the chunk) when the
# chunk's F rows are consecutive in the pool (they are: ranks follow the slot order), else nothing (per-run copies).  Cached per chunk in `ss.shared[:gdesc]`.
function _st_gdesc(ss, ch, cruns)
    cache = get!(() -> Dict{Int,Any}(), ss.shared, :gdesc)::Dict{Int,Any}
    haskey(cache, ch.c) && return cache[ch.c]
    d = nothing
    if !isempty(cruns)
        ok = true
        for i in 2:length(cruns); (cruns[i][2] == cruns[i-1][2] + cruns[i-1][3]) || (ok = false; break); end
        if ok
            pos = Int32[]; for (b0, _, len) in cruns, t in 0:len-1; push!(pos, Int32(b0 + t)); end
            posd = to_device(ch.cl.be, pos, Int32); KA.synchronize(ch.cl.be)      # (complete before a copy-stream kernel reads it)
            d = (; r0 = cruns[1][2], nF = length(pos), pos = posd)
        end
    end
    cache[ch.c] = d
    return d
end
const _ST_FRADIUS = 2           # prolongation stencil reach (cells) beyond the footprint of a job's source rectangle
"True for a host class that has ghost frames to keep for the F blocks of a packed parent (gas R/O, species R/O u16; not φ (full frame), dm, residuals)."
_st_isgk(k::Symbol) = k in _ST_GAS || k in _ST_GASO || (startswith(String(k), "sp") && !startswith(String(k), "spr") && k !== :phi)

"""
    _st_fset(hier, l) -> (fidx::Vector{Int32}, nF)

The F set of the streamed parent level `l`: blocks whose GHOST cells a child may read — the source blocks of the child level's prolongation jobs (ghost shell
and interior) whose source rectangle (+ the stencil reach) reaches the block's ghost frame.  `fidx[s]` = rank of block `s` in the ghost pool (0 = not in F).
"""
function _st_fset(hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]; nb = _nslot(lev)                # (slot space: holes of a seg level have no F row)
    fidx = zeros(Int32, nb)
    if l + 2 <= length(hier.levels) && !isempty(hier.levels[l + 2].live)
        kid = hier.levels[l + 2]; ng = lev.ng; B = lev.B; R = parse(Int, get(ENV, "BAM_STREAM_FRADIUS", string(_ST_FRADIUS)))
        mark = falses(nb)
        for interior in (false, true)
            J = build_prolong_jobs(kid, lev; interior)
            jobs = J.jobs
            for j in 1:J.njobs
                b = (j - 1) * _JOB
                src = Int(jobs[b + 2])
                mark[src] && continue
                for d in 0:2
                    so = Int(jobs[b + 6 + d]); ext = Int(jobs[b + 9 + d]); par = Int(jobs[b + 12 + d])
                    lo = so + (par >> 1); hi = so + ((ext - 1 + par) >> 1)
                    if lo - R < ng || hi + R > ng + B - 1
                        mark[src] = true; break
                    end
                end
            end
        end
        get(ENV, "BAM_STREAM_FALL", "0") == "1" && fill!(mark, true)          # diagnostic: every block keeps its ghost frame
        r = Int32(0)
        for s in 1:nb
            mark[s] && (r += Int32(1); fidx[s] = r)
        end
    end
    return fidx, Int(maximum(fidx; init = Int32(0)))
end
"Maximal runs of consecutive F blocks inside the slot range s0:s0+n-1: (first block index within the range − 1, first rank, length)."
# (rank0, slot0, len) runs of consecutive ranks that sit at consecutive host slots
function _st_rank_runs(rank2slot::AbstractVector{Int32})
    runs = Tuple{Int,Int,Int}[]; n = length(rank2slot); r = 1
    while r <= n
        j = r
        while j < n && rank2slot[j + 1] == rank2slot[j] + Int32(1); j += 1; end
        push!(runs, (r, Int(rank2slot[r]), j - r + 1)); r = j + 1
    end
    return runs
end
# F-frame runs in RANK space: (rank0 [0-based], first F row, len) of consecutive ranks whose F rows are consecutive
function _st_frank_runs(fidx::Vector{Int32}, rank2slot::AbstractVector{Int32})
    runs = Tuple{Int,Int,Int}[]; n = length(rank2slot); r = 1
    while r <= n
        row = fidx[rank2slot[r]]
        if row == 0; r += 1; continue; end
        j = r
        while j < n && fidx[rank2slot[j + 1]] == fidx[rank2slot[j]] + 1; j += 1; end
        push!(runs, (r - 1, Int(row), j - r + 1)); r = j + 1
    end
    return runs
end
function _st_fruns(fidx::Vector{Int32}, s0::Int, n::Int)
    runs = Tuple{Int,Int,Int}[]
    i = 0
    while i < n
        r = fidx[s0 + i]
        if r == 0
            i += 1
        else
            j = i
            while j + 1 < n && fidx[s0 + j + 1] == fidx[s0 + j] + 1; j += 1; end
            push!(runs, (i, Int(r), j - i + 1)); i = j + 1
        end
    end
    return runs
end

# ── data structures ──────────────────────────────────────────────────────────────────────────────────────────────
mutable struct StChunk
    c      :: Int
    s0     :: Int                 # own slots s0:s1 of the level (contiguous after compaction)
    s1     :: Int
    n      :: Int
    cl     :: Any                 # the chunk Level (chunk-local slots 1:n)
    rng    :: UnitRange{Int}      # compact (MG) cell range of the chunk
    nbr    :: Any                 # block-sparse MG face table, chunk-local (cross-chunk faces → 0 = read own ghost)
    ximp   :: Any                 # cross-chunk sibling rectangles INTO this chunk's ghosts (RectJobTable, device)
    xexp   :: Any                 # cross-chunk sibling rectangles OUT of this chunk's actives
    xseed  :: Any                 # the :parent interior seed evaluated at ximp's ghost cells
    cfidx  :: Any                 # global C/F register entry of each chunk-local entry (device Int32)
    ncf    :: Int
    resident :: Bool              # S4: kept on the device (dedicated slot set, never transferred)
    set    :: Any                 # dedicated slot set when resident
    hm     :: Any                 # W7: host-resident metadata of a non-resident chunk (pinned blobs; uploaded into the slot set's `mt_*` arrays per pass), else nothing
    # layout (a) S1: a chunk is the host slot range s0:s1 (`n` slots incl. holes); its `nl` live blocks sit at the chunk-local slots `cl.live`, the
    # rank offset `roff` places them in the compact (MG) vectors, `sfirst`/`slast` are the global slots of its first/last block in rank order.
    # Compacted level (default): nl = n, roff = s0 - 1, sfirst = s0, slast = s1.
    nl     :: Int
    roff   :: Int
    sfirst :: Int
    slast  :: Int
end
StChunk(c, s0, s1, n, cl, rng, nbr, ximp, xexp, xseed, cfidx, ncf, resident, set, hm) =
    StChunk(c, s0, s1, n, cl, rng, nbr, ximp, xexp, xseed, cfidx, ncf, resident, set, hm, n, s0 - 1, s0, s1)

# gaszoom-stream: ONE pool of K slot sets (+ one transfer engine) per backend, shared by every streamed level (BAM_STREAM_SHARE=1).  The sets of the
# level machinery cost K x chunk x stride x ~80 B per LEVEL (0.6 GiB at chunk 1024, K = 3); passes of different levels never overlap on the device
# (they are serialised on the compute stream and the engine's events guard every set), so the sets can be re-bound level by level.  The pool holds the
# UNION of the arrays any streamed level needs, each at the largest size requested so far.
const _ST_SHARE = Ref(get(ENV, "BAM_STREAM_SHARE", "0") == "1")
mutable struct SlotPool
    sets :: Vector{Dict{Symbol,Any}}
    eng  :: Any
    oshared :: Dict{Symbol,Any}
end
const _SLOTPOOLS = Dict{Any,SlotPool}()
_slotpool_key(be, pack::Bool, rk2::Bool, go::Bool) = (be, rk2 ? :rk2 : pack, go)
function _slotpool_sets!(be, nset::Int, setkeys, eltp, n::Int, nB3::Int, pk, isO, pack::Bool, rk2::Bool, go::Bool)
    pool = get!(() -> SlotPool(Dict{Symbol,Any}[], _st_engine(be, 16), Dict{Symbol,Any}()), _SLOTPOOLS, _slotpool_key(be, pack, rk2, go))
    nset <= 16 || error("BAM_STREAM_SHARE: at most 16 slot sets")
    while length(pool.sets) < nset; push!(pool.sets, Dict{Symbol,Any}()); end
    synced = false
    function ensure!(d, key, T, len)
        a = get(d, key, nothing)
        (a !== nothing && length(a) >= len && eltype(a) === T) && return a
        if !synced; _st_sync!(pool.eng); KA.synchronize(be); synced = true; end      # no pass in flight while an array is replaced
        a === nothing || finalize(a)
        return d[key] = device_zeros(be, T, (len,))
    end
    for s in 1:nset
        d = pool.sets[s]
        for k in setkeys
            if isO(k) && pack && !rk2                 # compute-only O twins: ONE array for all sets (CTU, packed level)
                ensure!(pool.oshared, k, eltp(k), n); d[k] = pool.oshared[k]
            else
                ensure!(d, k, eltp(k), n)
                (pk(k) && (rk2 || !isO(k))) && ensure!(d, _pkk(k), eltp(k), nB3)
            end
        end
    end
    return pool.sets[1:nset]
end

# the parent-WINDOW buffers (K + 1 sets of nwmax parent blocks x all window classes, 0.4-0.8 GiB per streamed child level at C5) are shared like the slot sets:
# set s of any level is guarded by the same engine events as slot set s; the last set serves resident chunks
mutable struct WinPool
    sets :: Vector{Dict{Symbol,Any}}
    res  :: Dict{Symbol,Any}
end
const _WINPOOLS = Dict{Any,WinPool}()
function _winpool_sets!(be, pss, nwmax::Int, plev, nset::Int)
    pool = get!(() -> WinPool(Dict{Symbol,Any}[], Dict{Symbol,Any}()), _WINPOOLS, be)
    while length(pool.sets) < nset; push!(pool.sets, Dict{Symbol,Any}()); end
    T = eltype(plev.D); synced = false
    pack = pss.shared[:pack]::Bool
    for d in vcat(pool.sets[1:nset], [pool.res]), k in _st_wkeys(pss)
        ET = (k in _ST_GAS || k in _ST_GASO) ? T : startswith(String(k), "sp") ? UInt16 : Float32
        for (kk, len) in ((k, max(nwmax, 1) * plev.stride), (_pkk(k), (pack && _st_packed(k)) ? max(nwmax, 1) * plev.B^3 : 0))
            len == 0 && continue
            a = get(d, kk, nothing)
            (a !== nothing && length(a) >= len && eltype(a) === ET) && continue
            if !synced; for lev_ in values(_SLOTPOOLS); _st_sync!(lev_.eng); end; KA.synchronize(be); synced = true; end
            a === nothing || finalize(a)
            d[kk] = device_zeros(be, ET, (len,))
        end
    end
    return vcat(pool.sets[1:nset], [pool.res])
end

# TEST-ONLY (layout-a S0): see stream_level!
const _TEST_CUTS = Ref{Any}(nothing)
const _TEST_GSTAGE = Dict{Any,Any}()       # M18: CPU emulation of the per-(set, class) gather stage arrays (test_winstage.jl)

mutable struct StreamLevel
    l        :: Int
    nb       :: Int               # live blocks
    cb       :: Int               # blocks per chunk (the last may be shorter)
    stride   :: Int
    nsp      :: Int
    gravity_only :: Bool
    host     :: Dict{Symbol,Any}  # pinned host pools (full slots): gas R, species R + residuals, φ, dm
    hostkeys :: Vector{Symbol}
    setkeys  :: Vector{Symbol}
    chunks   :: Vector{StChunk}
    sets     :: Vector{Dict{Symbol,Any}}
    shared   :: Dict{Symbol,Any}
    fb       :: Dict{Symbol,Any}  # face buffers: key => [old, new] (dm: one buffer)
    nx       :: Int               # cells in the cross-chunk sibling rectangles
    eng      :: Any
    proxy    :: Any
    smax     :: Any               # device Float32[nchunks]: per-chunk max signal of the last hydro stage
    smax_ok  :: Bool
    stats    :: Dict{Symbol,Float64}
    plan     :: Any
    poison   :: Bool
    fbx      :: Any               # W7: host face-buffer exchange (FBX) when the face buffers live in pinned host memory, else nothing
end

@inline _isstreamed(lev) = haskey(lev.tabs, :stream)
@inline _stream(lev) = lev.tabs[:stream]::StreamLevel
"True when level `l` of `hier` is streamed (memory mode `:stream`, `stream_level!`)."
is_streamed(hier::AMRHierarchy, l::Int) = l + 1 <= length(hier.levels) && _isstreamed(hier.levels[l + 1])
_any_streamed(hier::AMRHierarchy) = any(_isstreamed, hier.levels)
_st_unsupported(what) = error("$what is not supported on a streamed level (memory mode :stream, ADR-0009 S3); " *
                              "call stream_unconfigure! first")

# key → the chunk Level's current array (after any in-compute swap)
@inline function _st_arr(cl, k::Symbol)
    k === :phi && return cl.phi
    k === :dm && return cl.dm
    k === :rhs && return cl.rhs
    s = String(k)
    startswith(s, "spr") && return cl.spr[parse(Int, s[4:end])]
    startswith(s, "spo") && return cl.spo[parse(Int, s[4:end])]
    startswith(s, "sp") && return cl.sp[parse(Int, s[3:end])]
    return getfield(cl, k)
end
_spk(q) = Symbol("sp", q); _spok(q) = Symbol("spo", q); _sprk(q) = Symbol("spr", q)
# PACKED classes cross PCIe (and live on the host) as their B³ active cells only: their ghost frames are scratch that
# every stage rewrites before reading (gas R/species: the ghost fill; dm: the deposit pass).  φ keeps its ghosts (the
# K2 kick and the gather read the exit's φ ghosts).  At B = 16, ng = 2: 4096 of 8000 cells (1.95× less traffic).
_st_packed(k::Symbol) = k !== :phi
_pkk(k::Symbol) = Symbol(k, "_pk")
const _ST_PACK = Ref(true)
@kernel function _st_pack_k!(P, A, B::Int32, ng::Int32, nd::Int32, stride::Int32, unpack::Bool)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    B3 = B * B * B
    b = t0 ÷ B3; c = t0 % B3
    @inbounds begin
        idx = b * stride + _lidx(c % B + ng, (c ÷ B) % B + ng, c ÷ (B * B) + ng, nd)
        if unpack
            A[idx] = P[t]
        else
            P[t] = A[idx]
        end
    end
end
# M11 diagnostic (BAM_STREAM_WINPOISON=1): the non-active cells of the window blocks that are NOT in the F set read as NaN (0xffff for u16) — a read of
# a ghost cell that the packed parent did not store turns into a NaN in the child's data
@kernel function _st_ghostpoison_k!(A, @Const(F), B::Int32, ng::Int32, nd::Int32, stride::Int32, pv)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    b = t0 ÷ stride; c = t0 % stride
    @inbounds if F[b + 1] == 0x00
        i = c % nd; j = (c ÷ nd) % nd; k = c ÷ (nd * nd)
        (i >= ng && i < ng + B && j >= ng && j < ng + B && k >= ng && k < ng + B) || (A[t] = pv)
    end
end
_st_winpoison_on() = get(ENV, "BAM_STREAM_WINPOISON", "0") == "1"
_st_pack!(be, P, A, nblk::Int, B, ng, nd, stride; unpack::Bool) =
    (nblk > 0 && _st_pack_k!(be)(P, A, Int32(B), Int32(ng), Int32(nd), Int32(stride), unpack; ndrange = nblk * B^3); nothing)

function _st_bind!(cl, set::Dict{Symbol,Any}, ss::StreamLevel)
    if ss.gravity_only
        cl.D = set[:D]
    else
        cl.D = set[:D]; cl.S1 = set[:S1]; cl.S2 = set[:S2]; cl.S3 = set[:S3]; cl.Tau = set[:Tau]; cl.Ge = set[:Ge]
        cl.Do = set[:Do]; cl.S1o = set[:S1o]; cl.S2o = set[:S2o]; cl.S3o = set[:S3o]; cl.Tauo = set[:Tauo]; cl.Geo = set[:Geo]
    end
    for q in 1:ss.nsp
        cl.sp[q] = set[_spk(q)]; cl.spo[q] = set[_spok(q)]; cl.spr[q] = set[_sprk(q)]
    end
    cl.phi = set[:phi]; cl.dm = set[:dm]; cl.rhs = ss.shared[:rhs]
    return cl
end

_poisonval(::Type{T}) where {T<:AbstractFloat} = T(NaN)
_poisonval(::Type{UInt16}) = 0xffff
_poisonval(::Type{T}) where {T} = typemax(T)
_st_poison!(a) = (length(a) > 0 && fill!(a, _poisonval(eltype(a))); a)
_st_ispoison(a) = length(a) == 0 || all(x -> x === _poisonval(eltype(a)) || (x isa AbstractFloat && isnan(x)), Array(a))

# ── kernels: cross-chunk face buffer, C/F register remap, MG exit defect ─────────────────────────────────────────────
# job record: [1] dst (chunk-local)  [2] src (chunk-local, in ITS chunk)  [3..5] doff  [6..8] soff  [9..11] ext
#             [12] face-buffer offset  [13] dst global slot  [14] src global slot
@inline function _sx_r0(cellstart, njobs::Int32, t0::Int32)
    j = _job_of(cellstart, njobs, t0)
    @inbounds return j, t0 - cellstart[j]
end
# export: fb ← src actives (fromdst = false) | the dst ghost cells (fromdst = true: the dm fold's ghost deposits)
@kernel function _sx_export_k!(fb, @Const(A), @Const(jobs), @Const(cellstart), njobs::Int32, nd::Int32, stride::Int32,
                               fromdst::Bool)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    b, ri, rj, rk = _job_decode(jobs, cellstart, njobs, t0)
    _, r0 = _sx_r0(cellstart, njobs, t0)
    @inbounds begin
        if fromdst
            i = jobs[b+3] + ri; j = jobs[b+4] + rj; k = jobs[b+5] + rk; s = jobs[b+1]
        else
            i = jobs[b+6] + ri; j = jobs[b+7] + rj; k = jobs[b+8] + rk; s = jobs[b+2]
        end
        fb[jobs[b+12] + r0 + Int32(1)] = A[(s - Int32(1)) * stride + (k * nd + j) * nd + i + Int32(1)]
    end
end
# import into the dst ghosts: raw copy (φ, species) …
@kernel function _sx_import_k!(A, @Const(fb), @Const(jobs), @Const(cellstart), njobs::Int32, nd::Int32, stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    b, ri, rj, rk = _job_decode(jobs, cellstart, njobs, t0)
    _, r0 = _sx_r0(cellstart, njobs, t0)
    @inbounds begin
        di = jobs[b+3] + ri; dj = jobs[b+4] + rj; dk = jobs[b+5] + rk
        A[(jobs[b+1] - Int32(1)) * stride + (dk * nd + dj) * nd + di + Int32(1)] = fb[jobs[b+12] + r0 + Int32(1)]
    end
end
# … or per-block-scaled (gas): the arithmetic of _rect_copy_sc_k! with the level's GLOBAL scale vector
@kernel function _sx_import_sc_k!(A, @Const(fb), @Const(scg), @Const(jobs), @Const(cellstart), njobs::Int32, nd::Int32,
                                  stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    b, ri, rj, rk = _job_decode(jobs, cellstart, njobs, t0)
    _, r0 = _sx_r0(cellstart, njobs, t0)
    @inbounds begin
        di = jobs[b+3] + ri; dj = jobs[b+4] + rj; dk = jobs[b+5] + rk
        ratio = scg[jobs[b+14]] / scg[jobs[b+13]]
        A[(jobs[b+1] - Int32(1)) * stride + (dk * nd + dj) * nd + di + Int32(1)] =
            _narrow(eltype(A), Float32(fb[jobs[b+12] + r0 + Int32(1)]) * ratio)
    end
end
# φ at the MG exit: the neighbour's φ_new = base + e (the reference's `phi += e`, gated by the guard flag), base = the
# face buffer (φ_old, init = :warm) or the ghost value already seeded from the parent (init = :parent)
@kernel function _sx_import_phi_k!(A, @Const(fb), @Const(x), @Const(S), iflag::Int32, usefb::Bool, apply::Bool,
                                   @Const(jobs), @Const(cellstart), njobs::Int32, B::Int32, ng::Int32, nd::Int32,
                                   stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    b, ri, rj, rk = _job_decode(jobs, cellstart, njobs, t0)
    _, r0 = _sx_r0(cellstart, njobs, t0)
    @inbounds begin
        di = jobs[b+3] + ri; dj = jobs[b+4] + rj; dk = jobs[b+5] + rk
        idx = (jobs[b+1] - Int32(1)) * stride + (dk * nd + dj) * nd + di + Int32(1)
        v = usefb ? fb[jobs[b+12] + r0 + Int32(1)] : A[idx]
        if apply && S[iflag] != 0.0f0
            si = jobs[b+6] + ri - ng; sj = jobs[b+7] + rj - ng; sk = jobs[b+8] + rk - ng
            v += x[(jobs[b+15] - Int32(1)) * B * B * B + (sk * B + sj) * B + si + Int32(1)]
        end
        A[idx] = v
    end
end
# the dm fold's cross half: owner active cell += the other chunk's ghost deposit (same op as _rect_accum_rev_k!)
@kernel function _sx_foldadd_k!(A, @Const(fb), @Const(jobs), @Const(cellstart), njobs::Int32, nd::Int32, stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    b, ri, rj, rk = _job_decode(jobs, cellstart, njobs, t0)
    _, r0 = _sx_r0(cellstart, njobs, t0)
    @inbounds begin
        si = jobs[b+6] + ri; sj = jobs[b+7] + rj; sk = jobs[b+8] + rk
        v = fb[jobs[b+12] + r0 + Int32(1)]
        v != 0.0f0 && (KA.@atomic A[(jobs[b+2] - Int32(1)) * stride + (sk * nd + sj) * nd + si + Int32(1)] += v)
    end
end
# BAM_DEPINT cross-chunk fold in Int64 (order independent): scratch[owner] = round(S·A[owner]); scratch[owner] += imports; A[owner] = scratch/S.
# The three launches write identical values from jobs that share an owner cell, so the duplicate stores are benign.
@kernel function _sx_foldi_init_k!(Is, @Const(own), @Const(jobs), @Const(cellstart), njobs::Int32, nd::Int32, stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    b, ri, rj, rk = _job_decode(jobs, cellstart, njobs, t0)
    _, r0 = _sx_r0(cellstart, njobs, t0)
    @inbounds begin
        si = jobs[b+6] + ri; sj = jobs[b+7] + rj; sk = jobs[b+8] + rk
        aidx = (jobs[b+2] - Int32(1)) * stride + (sk * nd + sj) * nd + si + Int32(1)
        Is[aidx] = own[jobs[b+12] + r0 + Int32(1)]          # the owner's EXACT Int64 partial stashed by pass 1 (no Float32 round trip)
    end
end
# pass 1 end: stash the chunk's own Int64 partial at every cell that will receive imports (layout of its export table)
@kernel function _sx_foldi_stash_k!(own, @Const(Is), @Const(jobs), @Const(cellstart), njobs::Int32, nd::Int32, stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    b, ri, rj, rk = _job_decode(jobs, cellstart, njobs, t0)
    _, r0 = _sx_r0(cellstart, njobs, t0)
    @inbounds begin
        si = jobs[b+6] + ri; sj = jobs[b+7] + rj; sk = jobs[b+8] + rk
        own[jobs[b+12] + r0 + Int32(1)] = Is[(jobs[b+2] - Int32(1)) * stride + (sk * nd + sj) * nd + si + Int32(1)]
    end
end
@kernel function _sx_foldi_add_k!(Is, @Const(fb), @Const(jobs), @Const(cellstart), njobs::Int32, nd::Int32, stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    b, ri, rj, rk = _job_decode(jobs, cellstart, njobs, t0)
    _, r0 = _sx_r0(cellstart, njobs, t0)
    @inbounds begin
        si = jobs[b+6] + ri; sj = jobs[b+7] + rj; sk = jobs[b+8] + rk
        v = fb[jobs[b+12] + r0 + Int32(1)]
        v != Int64(0) && (KA.@atomic Is[(jobs[b+2] - Int32(1)) * stride + (sk * nd + sj) * nd + si + Int32(1)] += v)
    end
end
@kernel function _sx_foldi_out_k!(A, @Const(Is), @Const(jobs), @Const(cellstart), njobs::Int32, nd::Int32, stride::Int32, invS::Float32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    b, ri, rj, rk = _job_decode(jobs, cellstart, njobs, t0)
    @inbounds begin
        si = jobs[b+6] + ri; sj = jobs[b+7] + rj; sk = jobs[b+8] + rk
        aidx = (jobs[b+2] - Int32(1)) * stride + (sk * nd + sj) * nd + si + Int32(1)
        A[aidx] = Float32(Is[aidx]) * invS
    end
end
"""the cross-chunk dm fold of one chunk (`X` = its export table): Int64 and order independent when the exchange buffer `fb` is Int64
(the owner's exact Int64 partial comes from `own`, stashed by `_sx_dmstash!` in pass 1, so streamed ≡ resident bitwise), else the legacy Float32 atomics"""
function _sx_dmfold!(be, l::Int, cl, fb, X, own = nothing)
    X.total > 0 || return nothing
    fbT = eltype(fb)
    fb = _fbin(fb, :exp)
    if fbT === Int64
        own === nothing && error("_sx_dmfold!: the Int64 fold needs the pass-1 owner stash")
        own = _fbin(own, :exp)
        Is = _dmi_get(be, l, cl.cap * cl.stride); S = _depint_S()
        args = (X.jobs, X.cellstart, Int32(X.njobs), Int32(cl.nd), Int32(cl.stride))
        _sx_foldi_init_k!(be)(Is, own, args...; ndrange = X.total)
        _sx_foldi_add_k!(be)(Is, fb, args...; ndrange = X.total)
        _sx_foldi_out_k!(be)(cl.dm, Is, args..., 1.0f0 / S; ndrange = X.total)
    else
        _sx_foldadd_k!(be)(cl.dm, fb, X.jobs, X.cellstart, Int32(X.njobs), Int32(cl.nd), Int32(cl.stride); ndrange = X.total)
    end
    return nothing
end
"""pass-1 end of the Int64 dm exchange: stash the chunk's exact owner partials (see `_sx_dmfold!`); no-op for the legacy Float32 buffer"""
function _sx_dmstash!(be, l::Int, cl, own, X)
    (own === nothing || X.total == 0) && return nothing
    st = _fbout(own, :exp)
    _sx_foldi_stash_k!(be)(st, _dmi_get(be, l, cl.cap * cl.stride), X.jobs, X.cellstart, Int32(X.njobs), Int32(cl.nd), Int32(cl.stride); ndrange = X.total)
    return nothing
end
@kernel function _sx_regcopy_k!(dst, @Const(src), @Const(idx), w::Int32, gather::Bool)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    i = t0 ÷ w; k = t0 % w
    @inbounds begin
        g = (idx[i + Int32(1)] - Int32(1)) * w + k + Int32(1)
        if gather
            dst[t0 + Int32(1)] = src[g]
        else
            dst[g] = src[t0 + Int32(1)]
        end
    end
end
# the guard's explicit defect from the saved entry defect: q = r0 − L x (= _bs_defect_x_k!'s value: its first term is
# the same f32 expression the entry defect stored)
@kernel function _bs_defect_xc_k!(q, @Const(x), @Const(nbr), B::Int32)      # in place: q holds r0 on entry
    t = @index(Global)
    b, i, j, k = _bs_cell(t, B)
    @inbounds q[t] = q[t] - (_bs_sum6(x, nbr, b, i, j, k, B) - 6.0f0 * x[t])
end

function _sx_run!(k, be, A, fb, tab::RectJobTable, args...)
    tab.total == 0 && return nothing
    k(be)(A, fb, args..., tab.jobs, tab.cellstart, Int32(tab.njobs); ndrange = tab.total)
    return nothing
end
# W7: `fb` may be a HostFB — the kernels then run against the chunk's staging arrays (`_fbout` registers the D2H of the export
# stage, `_fbin` uploads the import ranges); the table of an export is the chunk's `xexp` (stage layout :exp), of an import its
# `ximp` (:imp); the dm fold runs the reverse way (export from `ximp`'s ghosts, import through `xexp`).
_sx_export!(be, fb, A, tab::RectJobTable, nd, stride; fromdst = false) =
    (tab.total == 0 || _sx_export_k!(be)(_fbout(fb, fromdst ? :imp : :exp), A, tab.jobs, tab.cellstart, Int32(tab.njobs), Int32(nd), Int32(stride),
                                         fromdst; ndrange = tab.total); nothing)
_sx_import!(be, A, fb, tab::RectJobTable, nd, stride) =
    (tab.total == 0 || _sx_import_k!(be)(A, _fbin(fb, :imp), tab.jobs, tab.cellstart, Int32(tab.njobs), Int32(nd), Int32(stride);
                                         ndrange = tab.total); nothing)
_sx_import_sc!(be, A, fb, scg, tab::RectJobTable, nd, stride) =
    (tab.total == 0 || _sx_import_sc_k!(be)(A, _fbin(fb, :imp), scg, tab.jobs, tab.cellstart, Int32(tab.njobs), Int32(nd),
                                            Int32(stride); ndrange = tab.total); nothing)

# ── configuration ────────────────────────────────────────────────────────────────────────────────────────────────
"Bytes of one chunk slot set per block (all classes a stage may touch, R + O twins, species, φ, dm)."
function _st_set_bytes_per_block(lev::Level)
    T = eltype(lev.D); go = get(lev.tabs, :deferred, isempty(lev.Do))::Bool
    b = go ? sizeof(T) : 6 * sizeof(T)                       # R (the O twins are shared by the streaming sets)
    b += lev.nsp * (sizeof(UInt16) + sizeof(Float32)) + 2 * sizeof(Float32)
    bp = (go ? 0 : 6 * sizeof(T)) + lev.nsp * (sizeof(UInt16) + sizeof(Float32)) + sizeof(Float32)   # packed staging
    return b * lev.stride + bp * lev.B^3
end
"Device bytes of a level if it were resident (projected for pool-less deferred and for streamed levels)."
function _st_device_bytes(lev::Level)
    (haskey(lev.tabs, :deferred) || _isstreamed(lev)) || return Float64(level_bytes(lev).total)
    T = eltype(lev.D); go = get(lev.tabs, :deferred, false) === true || (_isstreamed(lev) && _stream(lev).gravity_only)
    b = (go ? 1 : 12) * sizeof(T) + lev.nsp * (2 * sizeof(UInt16) + sizeof(Float32)) + 3 * sizeof(Float32)
    return Float64(b * lev.stride * length(lev.live))
end
"Pinned host bytes of a streamed level (gas R, species R + residuals, φ, dm)."
function _st_host_bytes(lev::Level)
    T = eltype(lev.D); go = get(lev.tabs, :deferred, isempty(lev.Do))::Bool
    b = go ? 0 : 6 * sizeof(T)
    b += lev.nsp * (sizeof(UInt16) + sizeof(Float32)) + sizeof(Float32)
    cells = _ST_PACK[] ? lev.B^3 : lev.stride
    return (b * cells + sizeof(Float32) * lev.stride) * length(lev.live)
end

"""
    stream_level!(hier, l; chunk_blocks, K = 3, nresident = 0) -> StreamLevel

Move level `l`'s pools to pinned host memory and execute it in chunks of `chunk_blocks` Morton-contiguous blocks
through `K` rotating device slot sets; the first `nresident` chunks stay on the device (S4 partial residency).
Requires memory mode `:stream`, l ≥ 1, a leaf level with a resident parent, B-aligned blocks (block-sparse MG).
The level is Morton-compacted first (`compact_level!`, pure data movement).  Bind the run to the GPU's NUMA node
(`numactl --cpunodebind=6 --preferred=6`, as for StreamFFT): the pinned pools are first-touched by the run's threads.
"""
function stream_level!(hier::AMRHierarchy, l::Int; chunk_blocks::Int, K::Int = 3, nresident::Int = 0, plan = nothing,
                       host_in = nothing, gin = nothing, prev = nothing)
    memory_mode() === :stream || error("stream_level!: set_memory_mode!(:stream) first")
    1 <= l <= length(hier.levels) - 1 || error("stream_level!: level $l must be ≥ 1 and exist")
    lev = hier.levels[l + 1]; plev = hier.levels[l]
    _isstreamed(lev) && return _stream(lev)
    haskids = l + 2 <= length(hier.levels) && !isempty(hier.levels[l + 2].live)
    (haskids && _isstreamed(hier.levels[l + 2]) && host_in === nothing) &&
        error("stream_level!: level $(l+1) is already streamed — configure parents before children (S7)")
    pstr = _isstreamed(plev)                                   # ADR-0009 S7: a streamed parent → per-chunk parent windows
    pss = pstr ? _stream(plev) : nothing
    (pstr && pss.shared[:pack]::Bool && !(get(pss.shared, :gmode, false)::Bool)) && error("stream_level!: the streamed parent level $(l-1) stores packed pools (it was configured as a leaf)")
    hier.scheme in (:ctu, :rk2) || error("stream_level!: the CTU or RK2 scheme is required")
    rk2 = hier.scheme === :rk2                                  # gaszoom-stream G1: two chunk passes per hydro substep (stage 1 R→O, stage 2 O→R)
    isempty(lev.live) && error("stream_level!: level $l is empty")
    _ensure_all_tables!(hier)
    be = lev.be
    go_ = get(lev.tabs, :deferred, isempty(lev.Do))::Bool
    _tp0 = time(); _stp = get(ENV, "BAM_STPROF", "0") == "1"
    _tpr(tag) = _stp && (println("  stream_level! L$l ", rpad(tag, 14), round(time() - _tp0; digits = 2), " s"); flush(stdout))
    seg = nothing                                              # layout (a) S1 (BAM_STREAM_SEG=1): segmented, hole-carrying, slot-stable host layout
    seg_new = false
    chg = compact_level!(hier, l)                              # (a no-op on a level that already has its segment layout)
    (chg && host_in !== nothing) && error("stream_level!: level $l was renumbered after its host pools were built (compact it before the re-stream)")
    if _seg_on() || haskey(lev.tabs, :seg)
        seg, seg_new = seg_apply!(hier, l; cap = haskey(ENV, "BAM_SEG_CAP") ? _seg_cap_default() : max(chunk_blocks, 1)); chg |= seg_new      # (segment capacity = the planned chunk size: the device slot sets stay as sized)
    end
    if chg
        build_level_tables!(hier, l); go_ || build_cf_register!(hier, l)
        (l + 2 <= length(hier.levels) && !isempty(hier.levels[l + 2].live)) &&         # S7: the children's parent slots moved
            (build_level_tables!(hier, l + 1); go_ || build_cf_register!(hier, l + 1))
    end
    (haskey(lev.tabs, :cf) || go_) || build_cf_register!(hier, l)
    nb = length(lev.live); B = lev.B; ng = lev.ng; nd = lev.nd; stride = lev.stride; nsp = lev.nsp
    go = get(lev.tabs, :deferred, isempty(lev.Do))::Bool       # a deferred (pool-less) level knows its own kind
    T = eltype(lev.D)
    if go && length(lev.D) >= nb * stride
        mx = mapreduce(x -> abs(Float32(x)), max, view(lev.D, 1:nb*stride); init = 0.0f0)
        mx == 0.0f0 || error("stream_level!: gravity_only level with nonzero D")
    end
    cb = clamp(chunk_blocks, 1, nb)
    (seg !== nothing && _TEST_CUTS[] !== nothing) && error("stream_level!: _TEST_CUTS is not combined with the segment layout")
    # TEST-ONLY HOOK (layout-a stage S0, nj-layout): `_TEST_CUTS[] = nb -> Vector{Int}` of chunk start ranks (first = 1, strictly
    # increasing, ≤ nb) replaces the uniform partition by an arbitrary one of variable chunk sizes.  `nothing` (default) = unchanged.
    cuts_ = _TEST_CUTS[] === nothing ? nothing : Int[Int(x) for x in _TEST_CUTS[](nb)]
    cuts_ === nothing || ((cuts_[1] == 1 && issorted(cuts_; lt = <=) && cuts_[end] <= nb) || error("_TEST_CUTS: invalid cuts $cuts_"))
    nch = cuts_ === nothing ? cld(nb, cb) : length(cuts_)
    nslot = seg === nothing ? nb : seg_nslot(seg)                  # host slots (= live blocks on a compacted level)
    # per-chunk host slot range, chunk-local live slots (nothing = identity) and rank offset; `chunk_of` maps a host slot to its chunk
    if seg === nothing
        sc_s0 = Int[cuts_ === nothing ? (c - 1) * cb + 1 : cuts_[c] for c in 1:nch]
        sc_s1 = Int[cuts_ === nothing ? min(c * cb, nb) : (c < nch ? cuts_[c + 1] - 1 : nb) for c in 1:nch]
        sc_lv = Vector{Union{Nothing,Vector{Int32}}}(nothing, nch)
        sc_ro = sc_s0 .- 1
        sc_of = Int32[]; slot2rank = Int32[]                       # (compacted level: arithmetic, rank = slot)
    else                                                           # seg: chunks = the non-empty segments in key order (= rank order)
        ne = [i for (i, c) in enumerate(seg.chunks) if !isempty(c.live)]
        sck = seg.chunks[ne]; nch = length(sck)
        sc_s0 = Int[_seg_base(seg, c) + 1 for c in sck]
        sc_s1 = Int[_seg_base(seg, c) + Int(maximum(c.live)) for c in sck]   # trailing holes are not transferred
        sc_ro = seg_roff(seg)[ne]
        sc_lv = Union{Nothing,Vector{Int32}}[copy(c.live) for c in sck]
        sc_of = zeros(Int32, nslot)
        for (i, c) in enumerate(sck), ls in c.live; sc_of[_seg_base(seg, c) + ls] = Int32(i); end
        slot2rank = zeros(Int32, nslot)                            # host slot -> global rank (the compact MG vector index)
        for (i, c) in enumerate(sck), (j, ls) in enumerate(c.live); slot2rank[_seg_base(seg, c) + ls] = Int32(sc_ro[i] + j); end
    end
    rank_of(s) = seg === nothing ? s : Int(slot2rank[s])
    chunk_of(s) = seg !== nothing ? Int(sc_of[s]) : cuts_ === nothing ? (Int(s) - 1) ÷ cb + 1 : searchsortedlast(cuts_, Int(s))
    s0c(c) = sc_s0[c]; s1c(c) = sc_s1[c]; liv(c) = sc_lv[c]; roffc(c) = sc_ro[c]
    cmax = maximum(c -> sc_s1[c] - sc_s0[c] + 1, 1:nch)
    # ── host pools (pinned, first-touched by the run's threads) ──
    hostkeys = Symbol[]
    go || append!(hostkeys, _ST_GAS)
    ((haskids || rk2) && !go) && append!(hostkeys, _ST_GASO)  # S7: a parent keeps both twins (children read its ghost frames); RK2: O carries stage 1 → stage 2
    for q in 1:nsp; push!(hostkeys, _spk(q), _sprk(q)); (haskids || rk2) && push!(hostkeys, _spok(q)); end
    push!(hostkeys, :phi, :dm)
    pack = _st_pack_rule(hier, l, go, haskids)
    pk(k) = pack && _st_packed(k)
    gmode = pack && haskids                                   # M11: packed parent + ghost-frame pool of the F blocks
    okeep = rk2 || gmode                                      # O twins cross passes (stored): own slot arrays
    fidx, nF = gmode ? (gin === nothing ? _st_fset(hier, l) : (gin.fidx, gin.nF)) : (Int32[], 0)
    if seg_new && gin !== nothing && gmode                    # host_in / gin were built for the rank-dense (compacted) slots: F rows follow their blocks to the seg slots
        f2 = zeros(Int32, nslot); r2s = seg_ranks(seg); for r in eachindex(r2s); f2[r2s[r]] = fidx[r]; end
        fidx = f2
    end
    n_el = nslot * stride; n_pk = nslot * B^3                 # host pool lengths (slot space)
    n_elr = nb * stride                                       # a dense (rank-indexed) source: the level's own pools of a compacted level
    hlen(k) = pk(k) ? n_pk : n_el
    host = Dict{Symbol,Any}(); hostg = Dict{Symbol,Any}()
    rank2slot = seg === nothing ? Int32.(1:nb) : seg_ranks(seg)         # dense rank -> host slot of the level's own (compacted) pools
    rank_runs = _st_rank_runs(rank2slot)
    eltp(k) = k in _ST_GAS || k in _ST_GASO ? T : (startswith(String(k), "spr") ? Float32 :
              startswith(String(k), "sp") ? UInt16 : Float32)
    hb = sum(sizeof(eltp(k)) * hlen(k) for k in hostkeys) + (gmode ? sum(sizeof(eltp(k)) * nF * stride for k in hostkeys if _st_isgk(k); init = 0) : 0)
    hb = hb * nb / max(nslot, 1)                              # (the safety limit counts live blocks: a seg layout's segment headroom (~14 %) is not charged)
    lim = parse(Float64, get(ENV, "BAM_STREAM_PINNED_GB", "400")) * 1e9
    hb <= lim || error("stream_level!: $(round(hb / 1e9; digits = 1)) GB of pinned host pools exceeds BAM_STREAM_PINNED_GB")
    if host_in !== nothing                                   # S7 restream: the migrated host pools
        if seg_new                                           # ... built rank-dense (stream-born level): scatter them to the seg slots
            for k in hostkeys
                bs = pk(k) ? B^3 : stride
                h = _st_host_alloc(be, eltp(k), nslot * bs); fill!(h, zero(eltp(k)))
                for (r0, s0r, len) in rank_runs; copyto!(h, (s0r - 1) * bs + 1, host_in[k], (r0 - 1) * bs + 1, len * bs); end
                _st_host_free!(be, host_in[k]); host[k] = h
            end
        else
            for k in hostkeys; host[k] = host_in[k]; end
        end
    end
    if gmode
        if gin !== nothing
            for k in hostkeys; _st_isgk(k) && (hostg[k] = gin.hostg[k]); end
        else
            for k in hostkeys
                _st_isgk(k) || continue
                hg = _st_host_alloc(be, eltp(k), nF * stride)
                src = host_in === nothing ? _st_arr(lev, k) : nothing
                slimO = _slim_is(lev) && (k in _ST_GASO || startswith(String(k), "spo"))
                if src !== nothing && length(src) >= n_elr && !slimO
                    for (b0, r0, len) in _st_frank_runs(fidx, rank2slot)
                        copyto!(hg, (r0 - 1) * stride + 1, src, b0 * stride + 1, len * stride)
                    end
                end
                hostg[k] = hg
            end
        end
    end
    for k in (host_in === nothing ? hostkeys : Symbol[])
        src = _st_arr(lev, k)
        h = _st_host_alloc(be, eltp(k), hlen(k))
        slimO = _slim_is(lev) && (k in _ST_GASO || startswith(String(k), "spo"))      # BAM_SLIM: the O twins are the shared scratch (dead data): the host store starts zero
        seg === nothing || fill!(h, zero(eltp(k)))                                     # seg: holes start at zero (a test poisons them)
        if length(src) >= n_elr && !slimO
            if pk(k)
                tmp = device_zeros(be, eltp(k), (nb * B^3,))
                _st_pack!(be, tmp, src, nb, B, ng, nd, stride; unpack = false)
                for (r0, s0r, len) in rank_runs; copyto!(h, (s0r - 1) * B^3 + 1, tmp, (r0 - 1) * B^3 + 1, len * B^3); end
                finalize(tmp)
            else
                for (r0, s0r, len) in rank_runs; copyto!(h, (s0r - 1) * stride + 1, src, (r0 - 1) * stride + 1, len * stride); end
            end
        end
        host[k] = h
    end
    _tpr("compact+host")
    # ── slot sets ──
    setkeys = Symbol[]
    if go
        push!(setkeys, :D)
    else
        append!(setkeys, _ST_GAS); append!(setkeys, _ST_GASO)
    end
    for q in 1:nsp; push!(setkeys, _spk(q), _spok(q), _sprk(q)); end
    push!(setkeys, :phi, :dm)
    isO(k) = k in _ST_GASO || startswith(String(k), "spo")
    mkset() = Dict{Symbol,Any}(k => device_zeros(be, eltp(k), (cmax * stride,)) for k in setkeys)
    oshared = Dict{Symbol,Any}()
    function mkstream()
        d = Dict{Symbol,Any}()
        for k in setkeys
            if isO(k) && pack && !okeep           # O twins: compute-only once the new R is packed → shared (RK2 / packed parent: O crosses passes)
                haskey(oshared, k) || (oshared[k] = device_zeros(be, eltp(k), (cmax * stride,)))
                d[k] = oshared[k]
            else
                d[k] = device_zeros(be, eltp(k), (cmax * stride,))
                (pk(k) && (okeep || !isO(k))) && (d[_pkk(k)] = device_zeros(be, eltp(k), (cmax * B^3,)))
            end
        end
        return d
    end
    # S7: windows read the host stores, so a level that serves windows (a parent) or reads its own children back
    # (stage D') keeps no resident chunks, nor does a level under a streamed parent (its parent's D' reads its host store)
    nres = (haskids || pstr) ? 0 : clamp(nresident, 0, nch)
    nstream = nch - nres
    nset = nstream > 0 ? max(1, min(K, nstream)) : 0
    share = _ST_SHARE[] && nset > 0
    sets = share ? _slotpool_sets!(be, nset, setkeys, eltp, cmax * stride, cmax * B^3, pk, isO, pack, okeep, go) : [mkstream() for _ in 1:nset]
    shared = Dict{Symbol,Any}(:pack => pack, :rhs => device_zeros(be, Float32, (cmax * stride,)),
                              :mx => device_zeros(be, Float32, (cmax * B^3,)),
                              :covmask => device_zeros(be, UInt8, (cmax * stride,)),
                              :childref => Ref{Any}(nothing))          # the REAL child level (the executor's proxy hierarchy ends at this level): the chunks' chem coverage masks paint from it
    if nsp >= 2
        nbc = cmax * B^3
        shared[:chembuf] = (device_zeros(be, Float32, (nbc,)), device_zeros(be, Float32, (nbc,)),
                            device_zeros(be, UInt16, (nbc,)), device_zeros(be, UInt16, (nbc,)))
        shared[:chembuf32] = (device_zeros(be, Float32, (nbc,)), device_zeros(be, Float32, (nbc,)))
    end
    _tpr("slot sets")
    # ── global host tables → per-chunk partitions ──
    incr = prev !== nothing && seg !== nothing && _st_hostmeta_on() && _st_hostfb_on() && nres == 0
    incr_check = incr && _st_incr_check_on()
    hostfb = _st_hostfb_on()
    function old_partition()
        accI = [_JobAcc(0) for _ in 1:nch]; accX = [_JobAcc(0) for _ in 1:nch]; accE = [_JobAcc(0) for _ in 1:nch]
        nx = 0
        gsib = build_sibling_jobs(lev)
        _tpr("sibling jobs")
        lay = hostfb ? _st_fb_layout(gsib, chunk_of, nch) : nothing      # W7: pair-major host face-buffer layout
        for j in 1:gsib.njobs
            b = (j - 1) * _JOB; J = gsib.jobs
            dst = J[b+1]; src = J[b+2]
            doff = (J[b+3], J[b+4], J[b+5]); soff = (J[b+6], J[b+7], J[b+8]); ext = (J[b+9], J[b+10], J[b+11])
            cd = chunk_of(dst); cs = chunk_of(src)
            if cd == cs
                _push_job!(accI[cd], dst - s0c(cd) + 1, src - s0c(cd) + 1, doff, soff, ext)
            else
                recX = hostfb ? (Int32(lay.ioff[j]), dst, src) : (Int32(nx), dst, src)
                recE = hostfb ? (Int32(lay.eoff[j]), dst, src) : recX
                _push_job!(accX[cd], dst - s0c(cd) + 1, src - s0c(cs) + 1, doff, soff, ext, recX)
                accX[cd].jobs[(accX[cd].n - 1) * _JOB + 15] = Int32(rank_of(src))      # field 15: the SOURCE block's rank = its index in the compact MG vector (φ import)
                _push_job!(accE[cs], dst - s0c(cd) + 1, src - s0c(cs) + 1, doff, soff, ext, recE)
                nx += prod(Int.(ext))
            end
        end
        hostfb && (nx = lay.nx)
        _tpr("job partition")
        ncf, ent = go ? (0, Int32[]) : build_cf_faces(lev, plev)
        _tpr("cf faces")     # S7: gravity-only levels have no C/F register
        cfloc = [Int32[] for _ in 1:nch]; cfent = [Int32[] for _ in 1:nch]
        for i in 1:ncf
            e = ent[16(i-1)+1:16i]; fs = e[7]; c = chunk_of(fs)
            e = copy(e); e[7] = Int32(fs - s0c(c) + 1)
            append!(cfent[c], e); push!(cfloc[c], Int32(i))
        end
        return (; accI, accX, accE, nx, lay, ncf, cfloc, cfent)
    end
    W = 6 + nsp
    isreuse = fill(false, nch); segid = Int32[]; reuse_ = nothing
    ref = nothing; plen_idx = nothing
    if incr
        reuse_ = prev.reuse
        segid = Int32[c.seg for c in sck]
        isreuse = Bool[haskey(reuse_, segid[c]) for c in 1:nch]
        _tp0i = time()
        inc = _incr_partition(lev, plev, nch, segid, isreuse, reuse_, sc_s0, sc_lv, sc_of, slot2rank, go)
        _tpr("incr partition")
        accI, accX, accE, nx, lay, ncf, cfloc, cfent = inc.accI, inc.accX, inc.accE, inc.nx, inc.lay, inc.ncf, inc.cfloc, inc.cfent
        plen_idx = inc.plen
        if incr_check
            ref = old_partition()
            _incr_check_partition!(ref, inc, reuse_, segid, isreuse, nch, go)
        end
    else
        pt = old_partition()
        accI, accX, accE, nx, lay, ncf, cfloc, cfent = pt.accI, pt.accX, pt.accE, pt.nx, pt.lay, pt.ncf, pt.cfloc, pt.cfent
        (seg !== nothing && _st_incr_on() && _st_hostmeta_on() && _st_hostfb_on() && nres == 0) && (plen_idx = [_incr_plen_acc(accX[c], sc_of) for c in 1:nch])
    end
    shared[:cfreg] = device_zeros(be, Float32, (max(maximum(length, cfloc) * W, 1),))
    # block-sparse MG hierarchy of the whole level (resident) + its host face table
    _tpr("partition")
    (hier.phi_periodic || !_spans_faces(lev)) || error("stream_level!: level $l reaches opposite box faces under an isolated root (its chunk tables copy the potential periodically): not supported")
    hc = _bsmg_host(lev, hier.phi_periodic)
    hc === nothing && error("stream_level!: level $l is not B-aligned (block-sparse MG required under :stream)")
    lev.tabs[:bsmg] = _bsmg_device(lev, hc; shared = _bsmg_shared_on())
    # the shared fine MG work vectors, sized for this (largest) level NOW: growing them later from a smaller level's size
    # leaves the freed pieces fragmenting a nearly full device
    # S8: per vector index the largest level that uses it (streamed levels may run a leaner MG variant, BAM_STREAM_MG)
    _BSMG_BE[] = be
    let prr = _bsmg_params(2, 2), prs = _bsmg_params_stream(2, 2)
        local nbres = maximum((length(lv.live) for (il, lv) in enumerate(hier.levels) if !(_isstreamed(lv) || il == l + 1)); init = 0)
        local nbstr = maximum((length(lv.live) for (il, lv) in enumerate(hier.levels) if _isstreamed(lv) || il == l + 1); init = 0)
        for (nn, nv_) in sort([(nbres, _bsmg_nvec(prr)), (nbstr, _bsmg_nvec(prs, nbstr * B^3, true))]; rev = true)   # largest first: no regrowth
            nn > 0 && _bs_scratch(be, nn * B^3, nv_; exact = true)
        end
    end
    if lev.tabs[:bsmg].shared          # M13: pre-size the shared coarse MG scratch for the largest streamed level (no regrowth fragmentation)
        local nbstr = maximum((length(lv.live) for (il, lv) in enumerate(hier.levels) if _isstreamed(lv) || il == l + 1); init = 0)
        local sc_ = max(1.0, nbstr / max(length(lev.live), 1)); local Hs = lev.tabs[:bsmg]
        _bs_coarse_scratch(be, [ceil(Int, L.n * Hs.C^3 * sc_) for L in Hs.levs], Hs.C == 4 && !(be isa KA.CPU))
    end
    # proxy hierarchy: levels 0..l−1 are the real (resident) levels, level l is the chunk Level of the moment
    LT = typeof(lev)
    _tpr("bsmg")
    proxy = AMRHierarchy{LT}(vcat(hier.levels[1:l], [lev]), hier.B, hier.ng, hier.nbase, hier.box, hier.Lcap, hier.be,
                             hier.besym, hier.gamma, hier.cfl, hier.λ, copy(hier.nstep[1:l+1]), hier.scheme, hier.phi_periodic)
    zT = similar(lev.D, 0); zF = similar(lev.phi, 0)
    chunks = StChunk[]
    hsc = (Array(lev.Dsc), Array(lev.Ssc), Array(lev.Esc), Array(lev.Gsc))
    wins = pstr ? Any[] : nothing
    # S8: the per-chunk HOST work (metadata, registries, prolongation / restriction / seed / MG face tables) runs on CPU
    # threads, chunk by chunk (the tables are the serial ones entry for entry); the device uploads and the chunk Levels
    # follow on the calling task (workers never touch the device).  Streamed parents (windows) keep the serial loop.
    zI = similar(lev.live_d, 0)
    function chunk_host(c, win, aI = accI, aX = accX, aE = accE)
        s0 = s0c(c); s1 = s1c(c); n = s1 - s0 + 1
        lvv = liv(c) === nothing ? Int32.(1:n) : liv(c)                  # chunk-local live slots (rank order); holes are everything else
        nl = length(lvv); roff = roffc(c)
        meta = [BlockMeta(m.origin, m.parent, m.offset, m.flags) for m in lev.meta[s0:s1]]
        win === nothing || (for ls in lvv; m = meta[ls]; meta[ls] = BlockMeta(m.origin, win.wmap[m.parent], m.offset, m.flags); end)
        PL = win === nothing ? plev : win.wl
        hl = LT(l, B, ng, nd, stride, lev.P, lev.th, n, nsp, be, meta, copy(lvv), Int32[],
                Dict{Origin,Vector{Int32}}(), Dict{Origin,Int32}(),
                zT, zT, zT, zT, zT, zT, zT, zT, zT, zT, zT, zT,
                [similar(lev.phi, UInt16, 0) for _ in 1:nsp], [similar(lev.phi, UInt16, 0) for _ in 1:nsp],
                [similar(lev.phi, Float32, 0) for _ in 1:nsp], zF, zF, zF, zF, zF, zF, zF, zI, Dict{Symbol,Any}())
        for s in lvv; _register!(hl, s); end
        _phi_share!(hl, lev)
        pro = build_prolong_jobs(hl, PL); proint = build_prolong_jobs(hl, PL; interior = true)
        res = win === nothing ? build_restrict_jobs(hl, plev) : RectJobTable()
        nb6 = zeros(Int32, 6nl)                                          # compact (rank) neighbour table: positions within the chunk's live list
        for bl in 1:nl, f in 1:6
            g = hc.nbr0[6(roff + bl - 1) + f]
            nb6[6(bl-1)+f] = (g != 0 && roff < g <= roff + nl) ? Int32(g - roff) : Int32(0)
        end
        X = _finish(aX[c])
        # :parent seed at the cross ghost cells (the neighbour's seeded interior value: same parent cell, same kernel)
        accS = _JobAcc(X.njobs); ovb = Int32[]
        for j in 1:X.njobs
            b = (j - 1) * _JOB; d = X.jobs[b+1]; m = meta[d]
            dlo = ntuple(a -> Int128(m.origin[a]) - ng, 3)
            rlo = ntuple(a -> dlo[a] + X.jobs[b+2+a], 3)
            _emit_prolong!(accS, d, rlo, (Int(X.jobs[b+9]), Int(X.jobs[b+10]), Int(X.jobs[b+11])), dlo, PL, ovb)
        end
        return (; s0, s1, n, nl, roff, lvv, meta, hl, pro, proint, res, nb6, X, S = _finish(accS), I = _finish(aI[c]), E = _finish(aE[c]))
    end
    hosts = Vector{Any}(undef, nch)
    if pstr
        # M19: the windows' host work and the chunk host tables run on CPU threads (the device parts -- sublevel scale uploads, window Levels -- stay on the calling task);
        # BAM_ST_WINTHR=0 restores the serial loop.  Results are stored by chunk index: identical tables.
        wins_ = Vector{Any}(nothing, nch); subs = Vector{Any}(nothing, nch); whs = Vector{Any}(nothing, nch)
        lvg_(c) = (s0 = s0c(c); liv(c) === nothing ? collect(Int32, s0:s1c(c)) : Int32[Int32(s0 - 1) + ls for ls in liv(c)])
        if get(ENV, "BAM_ST_WINTHR", "1") == "1"
            for c in 1:nch; isreuse[c] || (subs[c] = _st_sublevel(lev, lvg_(c))); end
            Threads.@threads :dynamic for c in 1:nch
                isreuse[c] || (whs[c] = _st_window_host(subs[c], plev))
            end
            for c in 1:nch; isreuse[c] || (wins_[c] = _st_window_finish(whs[c], plev)); end
            Threads.@threads :dynamic for c in 1:nch
                isreuse[c] || (hosts[c] = chunk_host(c, wins_[c]))
            end
            for c in 1:nch
                if isreuse[c]; wins_[c] = reuse_[segid[c]].win; hosts[c] = nothing; end
                push!(wins, wins_[c])
            end
        else
            for c in 1:nch                                     # S7: the parent window of this chunk (window-local parents)
                lvg = lvg_(c)
                if isreuse[c]
                    push!(wins, reuse_[segid[c]].win); hosts[c] = nothing; continue
                end
                win = _st_window(_st_sublevel(lev, lvg), plev)
                push!(wins, win)
                hosts[c] = chunk_host(c, win)
            end
        end
    else
        Threads.@threads :dynamic for c in 1:nch
            isreuse[c] ? (hosts[c] = nothing) : (hosts[c] = chunk_host(c, nothing))
        end
    end
    _tpr("chunk host")
    hostmeta = _st_hostmeta_on() && nres < nch
    if hostmeta
        shared[:live_id] = to_device(be, Int32.(1:cmax), Int32)
        nullset = Dict{Symbol,Any}()
    end
    function mk_ents(h, cl, c, cfe, cfl)
        s0 = h.s0; s1 = h.s1
        proxy.levels[l + 1] = cl
        hi0, hfr, hfl = _block_geometry_host(cl)
        pk_, ps_ = _block_lookup_host(proxy, l)
        ents = Pair{Symbol,Vector}[]; scal = Dict{Symbol,Int}()
        for (nm, t) in ((:sib, h.I), (:pro, h.pro), (:proint, h.proint), (:res, h.res), (:X, h.X), (:E, h.E), (:S, h.S))
            _st_hm_tab!(ents, scal, nm, t)
        end
        push!(ents, :nbr => h.nb6, :cf => (isempty(cfe) ? zeros(Int32, 16) : cfe),
              :cfidx => (isempty(cfl) ? Int32[1] : cfl),
              :Dsc => Float32.(hsc[1][s0:s1]), :Ssc => Float32.(hsc[2][s0:s1]), :Esc => Float32.(hsc[3][s0:s1]), :Gsc => Float32.(hsc[4][s0:s1]),
              :gi0 => hi0, :gfr => hfr, :gfl => hfl, :pkey => pk_, :pslot => ps_)
        return ents, scal
    end
    cfbase = zeros(Int, nch)                                          # global register index base of each chunk
    let r = 0; for c in 1:nch; cfbase[c] = r; r += length(cfloc[c]); end; end
    caps = Dict{Symbol,Tuple{DataType,Int}}()
    for c in 1:nch
        if isreuse[c]                                                    # S2: the chunk keeps its machinery (tables of an unchanged neighbourhood)
            sn = reuse_[segid[c]]; oc = sn.ch; cl = oc.cl; hm = oc.hm
            s0 = s0c(c); s1 = s1c(c); lvv = liv(c); nl = length(lvv); roff = roffc(c)
            oc.c = c; oc.roff = roff; oc.nl = nl; oc.sfirst = s0 + Int(lvv[1]) - 1; oc.slast = s0 + Int(lvv[end]) - 1
            oc.rng = (roff * B^3 + 1):((roff + nl) * B^3)
            _st_incr_patch!(sn, lev, hsc, slot2rank, cfbase[c])
            for (k, (T_, o_, len_)) in hm.idx; caps[k] = (T_, max(len_, get(caps, k, (T_, 0))[2])); end
            _phi_share!(cl, lev)
            lvv == Int32.(1:oc.n) && (cl.live_d = shared[:live_id])
            cl.tabs[:cfreg] = shared[:cfreg]; cl.tabs[:covmask] = shared[:covmask]; cl.tabs[:chunk_child] = shared[:childref]
            haskey(shared, :chembuf) && (cl.tabs[:chembuf] = shared[:chembuf]; cl.tabs[:chembuf32] = shared[:chembuf32])
            push!(chunks, oc)
            continue
        end
        h = hosts[c]; hosts[c] = nothing
        s0 = h.s0; s1 = h.s1; n = h.n; meta = h.meta; nl = h.nl; roff = h.roff; lvv = h.lvv
        hm_c = hostmeta && c > nres
        ident = lvv == Int32.(1:n)                                       # dense chunk: the shared identity live list serves
        sc(i) = to_device(be, hsc[i][s0:s1], Float32)
        cl = LT(l, B, ng, nd, stride, lev.P, lev.th, n, nsp, be, meta, copy(lvv), Int32[],
                h.hl.tilemap, h.hl.byorigin,
                zT, zT, zT, zT, zT, zT, zT, zT, zT, zT, zT, zT,
                [similar(lev.phi, UInt16, 0) for _ in 1:nsp], [similar(lev.phi, UInt16, 0) for _ in 1:nsp], [similar(lev.phi, Float32, 0) for _ in 1:nsp],
                hm_c ? zF : sc(1), hm_c ? zF : sc(2), hm_c ? zF : sc(3), hm_c ? zF : sc(4), zF, zF, zF, (hm_c && ident) ? shared[:live_id] : to_device(be, lvv, Int32), Dict{Symbol,Any}())
        _phi_share!(cl, lev)
        hm = nothing
        if hm_c
            ents, scal = mk_ents(h, cl, c, cfent[c], cfloc[c])
            hm = _st_hm_pack(be, ents, scal)
            for (k, (T_, o_, len_)) in hm.idx
                caps[k] = (T_, max(len_, get(caps, k, (T_, 0))[2]))
            end
            _st_hm_bind!(cl, nothing, hm, nullset, be)           # placeholders (zero-length): a use outside a pass fails loudly
            cl.tabs[:cfn] = length(cfloc[c])
            cl.tabs[:vb] = device_zeros(be, Float32, (3 * n,))
            cl.tabs[:cfreg] = shared[:cfreg]
            cl.tabs[:covmask] = shared[:covmask]
            cl.tabs[:chunk_s0] = s0
            cl.tabs[:chunk_child] = shared[:childref]
            haskey(shared, :chembuf) && (cl.tabs[:chembuf] = shared[:chembuf]; cl.tabs[:chembuf32] = shared[:chembuf32])
            push!(chunks, StChunk(c, s0, s1, n, cl, (roff * B^3 + 1):((roff + nl) * B^3), nothing, nothing, nothing, nothing, nothing,
                                  length(cfloc[c]), false, nothing, hm, nl, roff, s0 + Int(lvv[1]) - 1, s0 + Int(lvv[end]) - 1))
            continue
        end
        sib = to_device_table(be, h.I)
        cl.tabs[:sib] = sib; cl.tabs[:sibf] = sib
        cl.tabs[:pro] = to_device_table(be, h.pro)
        cl.tabs[:proint] = to_device_table(be, h.proint)
        cl.tabs[:res] = to_device_table(be, h.res)
        sync_block_geometry!(cl)
        proxy.levels[l + 1] = cl
        build_block_lookup!(proxy, l)
        cl.tabs[:cfn] = length(cfloc[c])
        cl.tabs[:cf] = to_device(be, isempty(cfent[c]) ? zeros(Int32, 16) : cfent[c], Int32)
        cl.tabs[:cfreg] = shared[:cfreg]
        cl.tabs[:vb] = device_zeros(be, Float32, (3 * n,))
        cl.tabs[:covmask] = shared[:covmask]
        cl.tabs[:chunk_s0] = s0
        cl.tabs[:chunk_child] = shared[:childref]
        haskey(shared, :chembuf) && (cl.tabs[:chembuf] = shared[:chembuf]; cl.tabs[:chembuf32] = shared[:chembuf32])
        push!(chunks, StChunk(c, s0, s1, n, cl, (roff * B^3 + 1):((roff + nl) * B^3), to_device(be, h.nb6, Int32),
                              to_device_table(be, h.X), to_device_table(be, h.E),
                              to_device_table(be, h.S),
                              to_device(be, isempty(cfloc[c]) ? Int32[1] : cfloc[c], Int32), length(cfloc[c]),
                              c <= nres, c <= nres ? mkset() : nothing, nothing, nl, roff, s0 + Int(lvv[1]) - 1, s0 + Int(lvv[end]) - 1))
    end
    if hostmeta
        _st_meta_alloc!(be, share ? _SLOTPOOLS[_slotpool_key(be, pack, okeep, go)].eng : nothing, sets, caps)
        for (k, (T_, _)) in caps; nullset[_st_mtkey(k, T_)] = device_zeros(be, T_, (0,)); end
        shared[:hm_null] = nullset
        for ch in chunks; ch.hm === nothing || _st_hm_bind!(ch.cl, nothing, ch.hm, nullset, be); end
    end
    _tpr("chunk levels")
    if incr_check
        for c in 1:nch
            lvg = Int32[Int32(s0c(c) - 1) + ls for ls in liv(c)]
            win = pstr ? _st_window(_st_sublevel(lev, lvg), plev) : nothing
            h = chunk_host(c, win, ref.accI, ref.accX, ref.accE)
            ch = chunks[c]
            ch.c == c && ch.s0 == h.s0 && ch.n == h.n && ch.nl == h.nl && ch.roff == h.roff || error("incr check: chunk $c header")
            ch.cl.live == h.lvv || error("incr check: chunk $c live")
            all(ls -> ch.cl.meta[ls].origin == h.meta[ls].origin && ch.cl.meta[ls].parent == h.meta[ls].parent && ch.cl.meta[ls].offset == h.meta[ls].offset && ch.cl.meta[ls].flags == h.meta[ls].flags, h.lvv) || error("incr check: chunk $c meta")
            pstr && (win.slots == wins[c].slots && win.runs == wins[c].runs && win.nw == wins[c].nw || error("incr check: chunk $c window"))
            ents, scal = mk_ents(h, ch.cl, c, ref.cfent[c], ref.cfloc[c])
            hm = ch.hm
            for (k, v) in ents
                (T_, o_, len_) = hm.idx[k]
                (len_ == length(v) && hm.blobs[T_][o_:o_+len_-1] == v) || error("incr check: chunk $c table $k differs from the from-scratch build (reused=$(isreuse[c]))")
            end
            hm.scal == scal || error("incr check: chunk $c scalars")
        end
        _stlog() && println("INCR check L$l: $nch chunks equal to from-scratch ($(count(isreuse)) reused)")
    end
    if seg !== nothing && plen_idx !== nothing
        snaps = Dict{Int32,IncrSnap}()
        for c in 1:nch
            g = Int32(sck[c].seg)
            if incr && isreuse[c]
                snaps[g] = reuse_[g]
            else
                pl_ = Dict{Int32,Int}(Int32(sck[cs].seg) => len for (cs, len) in plen_idx[c])
                snaps[g] = _st_incr_snap(lev, g, s0c(c), s1c(c), liv(c), chunks[c], pstr ? wins[c] : nothing, pl_, length(cfloc[c]))
            end
        end
        shared[:incr] = snaps
        shared[:ph_clean] = (_INCR_EPOCH[], Bool[incr && isreuse[c] for c in 1:nch])      # M19: kept (clean) chunks of THIS regrid: their φ ghost refresh is a dead store (test_layout_s0 C1)
        INCR_STATS[:reused] += count(isreuse); INCR_STATS[:built] += nch - count(isreuse); INCR_STATS[:levels] += 1
        _stlog() && println("INCR L$l: chunks ", nch, " reused ", count(isreuse))
    end
    proxy.levels[l + 1] = lev
    shared[:rk2] = rk2; shared[:slotpool] = share; shared[:nslot] = nslot
    shared[:slotchunk] = seg === nothing ? nothing : sc_of
    shared[:gmode] = gmode; shared[:hostg] = hostg; shared[:fidx] = fidx; shared[:nF] = nF
    shared[:version] = 0; shared[:pss] = pss; shared[:pwin] = wins; shared[:haskids] = haskids
    if pstr                                                    # window buffers: one set per slot set + one for resident chunks
        nwmax = maximum(w -> w.nw, wins)
        shared[:wsets] = share ? _winpool_sets!(be, pss, nwmax, plev, length(sets)) : [_st_win_buffers(pss, nwmax, plev) for _ in 1:(length(sets) + 1)]
        _ST_DEBUG[] && for d in shared[:wsets], a in values(d); _st_poison!(a); end
    end
    fb = Dict{Symbol,Any}()
    nxa = max(nx, 1)
    fbx = nothing
    engx = share ? _SLOTPOOLS[_slotpool_key(be, pack, okeep, go)].eng : _st_engine(be, length(sets))
    if hostfb
        fbx = FBX(be, engx, lay.expr, lay.imp, lay.cap_exp, lay.cap_imp)
        mkfb(TT, tag, nn = nxa) = HostFB{TT}(_st_host_alloc(be, TT, nn), tag, fbx)
        if !go
            for k in _ST_GAS; fb[k] = [mkfb(T, k)]; end
        end
        for q in 1:nsp; fb[_spk(q)] = [mkfb(UInt16, _spk(q))]; end
        if (rk2 || (haskids && fresh_pghost())) && !go
            for k in _ST_GASO; fb[k] = [mkfb(T, k)]; end
            for q in 1:nsp; fb[_spok(q)] = [mkfb(UInt16, _spok(q))]; end
        end
        fb[:phi] = [mkfb(Float32, :phi), mkfb(Float32, :phi)]
        fb[:dm] = mkfb(_depint_on() ? Int64 : Float32, :dm)
        _depint_on() && (fb[:dmown] = mkfb(Int64, :dmown))
        for (k, v) in fb; _st_fbx_tag!(fbx, k, v isa Vector ? eltype(v[1]) : eltype(v)); end
        _st_fbx_alloc!(fbx, sets)
    else
        if !go
            for k in _ST_GAS; fb[k] = [device_zeros(be, T, (nxa,))]; end      # 2nd buffer only for gravity-free hydro
        end
        for q in 1:nsp; fb[_spk(q)] = [device_zeros(be, UInt16, (nxa,))]; end
        if (rk2 || (haskids && fresh_pghost())) && !go                                                       # stage-1 output (O) ghosts for the stage-2 pass
            for k in _ST_GASO; fb[k] = [device_zeros(be, T, (nxa,))]; end
            for q in 1:nsp; fb[_spok(q)] = [device_zeros(be, UInt16, (nxa,))]; end
        end
        fb[:phi] = [device_zeros(be, Float32, (nxa,)), device_zeros(be, Float32, (nxa,))]
        fb[:dm] = device_zeros(be, _depint_on() ? Int64 : Float32, (nxa,))      # BAM_DEPINT: ghost deposits are exchanged as Int64 fixed point
        _depint_on() && (fb[:dmown] = device_zeros(be, Int64, (nxa,)))           # + the owners' exact Int64 partials (dm fold)
    end
    ss = StreamLevel(l, nb, cb, stride, nsp, go, host, hostkeys, setkeys, chunks, sets, shared, fb, nx,
                     engx, proxy, device_zeros(be, Float32, (nch,)), false,
                     Dict{Symbol,Float64}(:h2d => 0, :d2h => 0, :passes => 0, :h2d_n => 0, :d2h_n => 0),
                     plan, _ST_DEBUG[], fbx)
    # resident chunks: their data moves once, now
    for ch in chunks
        ch.resident || continue
        _st_bind!(ch.cl, ch.set, ss)
        for k in hostkeys
            if pk(k)
                tmp = device_zeros(be, eltp(k), (ch.n * B^3,))
                copyto!(tmp, 1, host[k], (ch.s0 - 1) * B^3 + 1, ch.n * B^3)
                _st_pack!(be, tmp, _st_arr(ch.cl, k), ch.n, B, ng, nd, stride; unpack = true); finalize(tmp)
            else
                copyto!(_st_arr(ch.cl, k), 1, host[k], (ch.s0 - 1) * stride + 1, ch.n * stride)
            end
        end
    end
    # the level's own pools: freed (zero-length), or NaN-poisoned full-size arrays in residency-debug mode
    # (slim pools: the O twins are shared by every level — leave the shared set, never finalize it)
    slim = _slim_is(lev)
    if slim
        so = get(_SHARED_O, be, nothing)
        so === nothing || filter!(w -> w.value !== lev, so.levs)
        delete!(lev.tabs, :slimO)
    end
    for k in vcat(collect(_ST_GAS), collect(_ST_GASO), [:phi, :rhs, :dm])
        a = k === :dm ? lev.dm : getfield(lev, k)
        length(a) == 0 && continue
        na = ss.poison ? _st_poison!(similar(a, seg === nothing ? length(a) : lev.cap * lev.stride)) : similar(a, 0)      # (seg: the poisoned stand-ins follow lev.cap)
        k === :dm ? (lev.dm = na) : setfield!(lev, k, na)
        (ss.poison || (slim && k in _ST_GASO)) || finalize(a)
    end
    for q in 1:nsp
        for (vec, key) in ((lev.sp, :sp), (lev.spo, :spo), (lev.spr, :spr))
            a = vec[q]; vec[q] = ss.poison ? _st_poison!(similar(a, seg === nothing ? length(a) : lev.cap * lev.stride)) : similar(a, 0); (ss.poison || (slim && key === :spo)) || finalize(a)
        end
    end
    for k in (:sib, :sibf, :pro, :proint, :pkey, :pslot, :mgd, :mgd_host, :mgbk, :dminj, :bsmg_host, :res, :gi0, :gfr, :gfl)    # W7: the chunk Levels own these
        delete!(lev.tabs, k)
    end
    lev.tabs[:stream] = ss
    shared[:lev] = lev
    # face buffers from the host state (the "previous phase" of the first pass)
    if incr && prev.oldfb !== nothing
        # S2: a kept chunk's exports are the old ones (same cells, same table): moved to its new host range; only the rebuilt chunks are exported
        keys_ = vcat(_st_gaskeys(ss), _st_spkeys(ss), [:phi])
        for c in 1:nch
            isreuse[c] || continue
            rn = fbx.expr[c]; ro = prev.oexpr[segid[c]]
            length(rn) == length(ro) || error("incr fb: export range of kept chunk $c changed ($(length(ro)) -> $(length(rn)))")
            isempty(rn) && continue
            for k in keys_
                (haskey(fb, k) && haskey(prev.oldfb, k)) || continue
                copyto!(fb[k][1].host, first(rn), prev.oldfb[k][1].host, first(ro), length(rn))
            end
        end
        for v in values(prev.oldfb), x in (v isa Vector ? v : [v]); x isa HostFB && _st_host_free!(be, x.host); end
        _st_export_all!(ss, hier; chunks = StChunk[chunks[c] for c in 1:nch if !isreuse[c]])
        if incr_check
            _st_sync!(ss.eng); KA.synchronize(be)
            snap_ = Dict{Symbol,Vector}(k => copy(fb[k][1].host) for k in keys_ if haskey(fb, k))
            _st_export_all!(ss, hier)
            _st_sync!(ss.eng); KA.synchronize(be)
            for k in keys(snap_)
                if snap_[k] != fb[k][1].host
                    d = findall(snap_[k] .!= fb[k][1].host)
                    inr = count(i -> any(c -> isreuse[c] && i in fbx.expr[c], 1:nch), d)
                    error("incr check: face buffer $k after the incremental export differs from the full export: $(length(d)) of $(length(d) == 0 ? 0 : length(snap_[k])) cells ($inr in kept ranges), first $(d[1:min(3,end)]) inc=$(snap_[k][d[1:min(3,end)]]) full=$(fb[k][1].host[d[1:min(3,end)]])")
                end
            end
        end
    else
        _st_export_all!(ss, hier)
    end
    _st_sync!(ss.eng); KA.synchronize(be)
    _st_ftrace(ss, "after stream_level!")
    _tpr("done")
    return ss
end

# slot -> chunk index of a streamed level (a compacted level: the searchsortedlast over the chunk starts; seg: the slot map, 0 = hole)
function _st_chunk_of(ss::StreamLevel)
    sc = get(ss.shared, :slotchunk, nothing)
    sc === nothing || return s -> Int(sc[s])
    s0s_ = [ch.s0 for ch in ss.chunks]
    return s -> searchsortedlast(s0s_, Int(s))
end

function _st_proxy!(ss::StreamLevel, hier::AMRHierarchy)
    p = ss.proxy
    haskey(ss.shared, :childref) && (ss.shared[:childref][] = ss.l + 2 <= length(hier.levels) ? hier.levels[ss.l + 2] : nothing)
    p.λ = hier.λ; p.gamma = hier.gamma
    return p
end

# ── the pass executor ────────────────────────────────────────────────────────────────────────────────────────────
"""
    _st_pass!(f, ss, loads, stores; tag)

One pipelined pass over the chunks of a streamed level: H2D the `loads` classes of chunk i into a free slot set, run
`f(ch, cl)` (kernel launches only — no host synchronization) on the compute stream, D2H the `stores` classes back.
Resident chunks are computed in place without transfers.
"""
function _st_pass!(f, ss::StreamLevel, loads, stores; tag::Symbol = :pass, xd2h = nothing, pwin::Bool = false, chunks = nothing, winkeys = nothing)
    eng = ss.eng; K = length(ss.sets); st = ss.stride; pack = ss.shared[:pack]::Bool; fbx = ss.fbx
    gmode_ = get(ss.shared, :gmode, false)::Bool; hostg_ = get(ss.shared, :hostg, nothing); fidx_ = get(ss.shared, :fidx, Int32[])
    lev_be = ss.chunks[1].cl.be
    _t = _tic(lev_be)
    wins = pwin ? get(ss.shared, :pwin, nothing) : nothing      # S7: per-chunk parent windows (the parent is streamed)
    pss = wins === nothing ? nothing : ss.shared[:pss]
    pss === nothing || _st_wait_other!(eng, pss.eng)
    plev0 = ss.proxy.levels[ss.l]
    h0_ = ss.stats[:h2d]; d0_ = ss.stats[:d2h]; w0_ = XPH[14]
    _st_pass_begin!(eng)
    k = 0
    chlist = chunks === nothing ? ss.chunks : chunks          # M6: `chunks` = a subset (batched particle sweeps)
    pref_on = wins !== nothing && _st_stage_ok(eng) && !ss.poison && get(ENV, "BAM_ST_WINPREF", "1") == "1" && get(ENV, "BAM_ST_WINSTAGE", "1") == "1"
    pre = Dict{Int,Any}()                                    # M18/M19: chunk number -> prefetched window gather
    # M19: per-chunk setup and the H2D issue are closures so that the loads of chunk k+1 can be issued BEFORE chunk k's kernels are launched
    # (CUPTI at M19_D: 9 % of the transfer time hidden behind kernels -- the main thread launched all of chunk k's kernels first, so the GPU idled between
    # chunk k's compute and chunk k+1's copies).  BAM_ST_LOOKAHEAD=0 restores the old order.
    function setup_chunk(ch, k)
        s = mod1(k, K); set = ss.sets[s]
        cl = ch.cl; B = cl.B; B3 = B^3
        ispk(key) = pack && _st_packed(key)
        gm = gmode_ && !isempty(hostg_)
        cruns = gm ? _st_fruns(fidx_, ch.s0, ch.n) : nothing
        hasg(key) = gm && haskey(hostg_, key)
        gdesc = (gm && !ss.poison && _st_stage_ok(eng) && get(ENV, "BAM_ST_GSTAGE", "1") == "1") ? _st_gdesc(ss, ch, cruns) : nothing
        # M11: the F blocks' ghost frames of a packed parent (loaded before the packed actives are unpacked over them)
        gload!(key, h2d!) = for (b0, r0, len) in cruns
            h2d!(set[key], b0 * st + 1, hostg_[key], (r0 - 1) * st + 1, len * st)
            ss.stats[:h2d] += len * st * sizeof(eltype(hostg_[key])); ss.stats[:h2d_n] += 1
        end
        offk(key) = ispk(key) ? (ch.s0 - 1) * B3 + 1 : (ch.s0 - 1) * st + 1
        nk(key) = ispk(key) ? ch.n * B3 : ch.n * st
        hmeta = ch.hm !== nothing
        return (; s, set, cl, B, B3, ispk, gm, cruns, hasg, gdesc, gload!, offk, nk, hmeta)
    end
    function issue_loads!(P, ch)
        (; s, set, cl, B, B3, ispk, gm, cruns, hasg, gdesc, gload!, offk, nk, hmeta) = P
        _tq0 = time_ns()
        if !isempty(loads)
            _st_h2d_begin!(eng, s)
            XCAT_CUR[] = 3; _tz = time_ns()
            hmeta && (ss.stats[:meta_h2d] = get(ss.stats, :meta_h2d, 0.0) + _st_hm_upload!(eng, ch.hm, set))
            XPH[4] += (time_ns() - _tz) * 1e-9
            for key in loads
                h = ss.host[key]; n = nk(key)
                XCAT_CUR[] = 2; _tz = time_ns()
                if hasg(key) && !ss.poison
                    if gdesc !== nothing
                        hg = hostg_[key]; nn = gdesc.nF * st; stg = _st_stage_dev!(eng, eltype(hg), nn)
                        _st_h2d!(eng, stg, 1, hg, (gdesc.r0 - 1) * st + 1, nn)
                        _st_scatter_frames!(eng, set[key], stg, gdesc.pos, gdesc.nF, st)
                        ss.stats[:h2d] += nn * sizeof(eltype(hg)); ss.stats[:h2d_n] += 1
                    else
                        gload!(key, (d, doff, hh, hoff, nn) -> _st_h2d!(eng, d, doff, hh, hoff, nn))
                    end
                end
                XPH[6] += (time_ns() - _tz) * 1e-9; _tz = time_ns()
                XCAT_CUR[] = 1
                _st_h2d!(eng, ispk(key) ? set[_pkk(key)] : set[key], 1, h, offk(key), n)
                XPH[5] += (time_ns() - _tz) * 1e-9
                ss.stats[:h2d] += n * sizeof(eltype(h)); ss.stats[:h2d_n] += 1
                _h2d!(set[key], n * sizeof(eltype(h)))
            end
            if wins !== nothing
                XCAT_CUR[] = 4
                pp = pop!(pre, ch.c, nothing)
                ss.stats[:h2d] += _st_win_copy!((d, doff, h, hoff, n) -> _st_h2d!(eng, d, doff, h, hoff, n), pss, wins[ch.c],
                                                ss.shared[:wsets][s], st, B; keys = winkeys, stg = (eng, s), prep = pp)
            end
            XCAT_CUR[] = 6
            _st_h2d_end!(eng, s)
        elseif wins !== nothing || hmeta
            _st_h2d_begin!(eng, s)
            XCAT_CUR[] = 3
            hmeta && (ss.stats[:meta_h2d] = get(ss.stats, :meta_h2d, 0.0) + _st_hm_upload!(eng, ch.hm, set))
            XCAT_CUR[] = 4
            wins === nothing || (ss.stats[:h2d] += _st_win_copy!((d, doff, h, hoff, n) -> _st_h2d!(eng, d, doff, h, hoff, n), pss,
                                                                 wins[ch.c], ss.shared[:wsets][s], st, B; keys = winkeys, stg = (eng, s), prep = pop!(pre, ch.c, nothing)))
            _st_h2d_end!(eng, s)
        end
        XCAT_CUR[] = 6
        ss.stats[:host_h2d] = get(ss.stats, :host_h2d, 0.0) + (time_ns() - _tq0) * 1e-9
        return nothing
    end
    ldone = Dict{Int,Any}()                                   # chunk index -> its setup, loads already issued by the look-ahead
    look_on = get(ENV, "BAM_ST_LOOKAHEAD", "1") == "1" && K >= 2 && !ss.poison && (wins === nothing || (pref_on && K >= 3)) &&
              (!isempty(loads) || wins !== nothing || any(c -> c.hm !== nothing, chlist))
    function ensure_pre!(idx, kk)                              # start the (asynchronous) host gather of chunk `idx`'s window into staging slot mod1(kk, K)
        (pref_on && idx <= length(chlist)) || return nothing
        nx = chlist[idx]; nx.resident && return nothing
        haskey(pre, nx.c) || (pre[nx.c] = _st_win_prefetch!(eng, mod1(kk, K), pss, wins[nx.c], st, nx.cl.B; keys = winkeys))
        return nothing
    end
    for (ci, ch) in enumerate(chlist)
        if ch.resident
            if wins !== nothing
                wb = ss.shared[:wsets][end]
                _st_ord_begin!(eng)
                _st_win_copy!((d, doff, h, hoff, n) -> _st_h2d!(eng, d, doff, h, hoff, n), pss, wins[ch.c], wb, st, ch.cl.B; keys = winkeys)
                _st_ord_end!(eng)
                _st_win_unpack!(pss, wins[ch.c], wb; keys = winkeys)
                ss.proxy.levels[ss.l] = _st_bind_win!(wins[ch.c].wl, wb, pss)
            end
            fbx === nothing || (fbx.cur_ch = ch; fbx.cur_set = fbx.rstage)
            f(ch, ch.cl)
            ss.proxy.levels[ss.l] = plev0
            fbx === nothing || _st_fbx_flush_sync!(fbx)
            if xd2h !== nothing                    # (rare: compact-vector parking of a resident chunk — plain copies)
                for (h, hoff, d, doff, nx_) in xd2h(ch); KA.synchronize(ch.cl.be); copyto!(h, hoff, d, doff, nx_); end
            end
            continue
        end
        k += 1
        P = get(ldone, ci, nothing)
        if P === nothing
            ci + 1 <= length(chlist) && !chlist[ci + 1].resident && ensure_pre!(ci + 1, k + 1)
            P = setup_chunk(ch, k); issue_loads!(P, ch)
        else
            delete!(ldone, ci)
        end
        (; s, set, cl, B, B3, ispk, gm, cruns, hasg, gdesc, gload!, offk, nk, hmeta) = P
        if look_on && ci + 1 <= length(chlist) && !chlist[ci + 1].resident        # look-ahead: issue the next chunk's copies before this chunk's kernels
            nx = chlist[ci + 1]
            ldone[ci + 1] = (P2 = setup_chunk(nx, k + 1); issue_loads!(P2, nx); P2)
            ci + 2 <= length(chlist) && !chlist[ci + 2].resident && ensure_pre!(ci + 2, k + 2)
        elseif pref_on && !look_on
            ci + 1 <= length(chlist) && ensure_pre!(ci + 1, k + 1)
        end
        _tq1 = time_ns()
        _st_comp_begin!(eng, s, !isempty(loads) || wins !== nothing || hmeta)
        wins === nothing || (ss.proxy.levels[ss.l] = _st_bind_win!(wins[ch.c].wl, ss.shared[:wsets][s], pss); _st_win_unpack!(pss, wins[ch.c], ss.shared[:wsets][s]; keys = winkeys))
        _st_bind!(cl, set, ss)
        hmeta && _st_hm_bind!(cl, ch, ch.hm, set, cl.be)
        XPH[8] += (time_ns() - _tq1) * 1e-9
        fbx === nothing || (fbx.cur_ch = ch; fbx.cur_set = set)
        if ss.poison
            for key in ss.setkeys
                (ss.gravity_only && key === :D) && continue
                (key in loads && !ispk(key)) && continue      # packed loads: their ghost frames must not be read either
                _st_poison!(set[key])
            end
            for key in loads                                    # the F frames must survive the poison: ordered copy after it
                hasg(key) && gload!(key, (d, doff, hh, hoff, nn) -> _st_h2d_ordered!(eng, d, doff, hh, hoff, nn))
            end
        end
        for key in loads
            ispk(key) && _st_pack!(cl.be, set[_pkk(key)], set[key], ch.n, B, cl.ng, cl.nd, st; unpack = true)
        end
        f(ch, cl)
        _tq2 = time_ns(); ss.stats[:host_f] = get(ss.stats, :host_f, 0.0) + (_tq2 - _tq1) * 1e-9
        ss.proxy.levels[ss.l] = plev0
        hmeta && _st_hm_bind!(cl, ch, ch.hm, ss.shared[:hm_null], cl.be)      # unbind: the slot arrays belong to the next chunk
        if ss.poison && wins !== nothing                        # S7: whatever a window load does not cover reads as NaN
            for a in values(ss.shared[:wsets][s]); _st_poison!(a); end
        end
        for key in stores
            ispk(key) && _st_pack!(cl.be, set[_pkk(key)], _st_arr(cl, key), ch.n, B, cl.ng, cl.nd, st; unpack = false)
            (gdesc !== nothing && hasg(key)) && _st_gather_frames!(eng, _st_gstage_dev!(eng, s, key, eltype(hostg_[key]), gdesc.nF * st), _st_arr(cl, key), gdesc.pos, gdesc.nF, st)
        end
        xs = xd2h === nothing ? () : xd2h(ch)
        if fbx !== nothing && !isempty(fbx.pend)
            xs = vcat(collect(xs), fbx.pend); empty!(fbx.pend)
        end
        _st_comp_end!(eng, s, !isempty(stores) || !isempty(xs))
        if !isempty(stores) || !isempty(xs)
            _st_d2h_begin!(eng, s)
            XCAT_CUR[] = 5
            for (h, hoff, d, doff, nx_) in xs
                _st_d2h!(eng, h, hoff, d, doff, nx_)
                ss.stats[:d2h] += nx_ * sizeof(eltype(h)); ss.stats[:d2h_n] += 1
            end
            for key in stores
                h = ss.host[key]; n = nk(key)
                XCAT_CUR[] = 1
                _st_d2h!(eng, h, offk(key), ispk(key) ? set[_pkk(key)] : _st_arr(cl, key), 1, n)
                ss.stats[:d2h] += n * sizeof(eltype(h)); ss.stats[:d2h_n] += 1
                if hasg(key) && gdesc !== nothing
                    hg = hostg_[key]; nn = gdesc.nF * st
                    XCAT_CUR[] = 2
                    _st_d2h!(eng, hg, (gdesc.r0 - 1) * st + 1, _st_gstage_dev!(eng, s, key, eltype(hg), nn), 1, nn)
                    ss.stats[:d2h] += nn * sizeof(eltype(hg)); ss.stats[:d2h_n] += 1
                elseif hasg(key)
                    hg = hostg_[key]; fa = _st_arr(cl, key)
                    XCAT_CUR[] = 2
                    for (b0, r0, len) in cruns
                        _st_d2h!(eng, hg, (r0 - 1) * st + 1, fa, b0 * st + 1, len * st)
                        ss.stats[:d2h] += len * st * sizeof(eltype(hg)); ss.stats[:d2h_n] += 1
                    end
                end
                if _INSTR[]
                    lock(_ILOCK) do
                        _XFER[:d2h] = get(_XFER, :d2h, 0) + n * sizeof(eltype(h)); _XFER[:d2h_n] = get(_XFER, :d2h_n, 0) + 1
                    end
                end
            end
            _st_d2h_end!(eng, s)
        end
        XCAT_CUR[] = 6
        ss.stats[:host_d2h] = get(ss.stats, :host_d2h, 0.0) + (time_ns() - _tq2) * 1e-9
    end
    _st_pass_end!(eng)
    ss.stats[:passes] += 1
    # S8: bytes per pass tag (the cost model's per-pass inventory is checked against these)
    th = Symbol(tag, :_h2d); td = Symbol(tag, :_d2h)
    ss.stats[th] = get(ss.stats, th, 0.0) + ss.stats[:h2d] - h0_; ss.stats[td] = get(ss.stats, td, 0.0) + ss.stats[:d2h] - d0_
    ss.stats[Symbol(tag, :_n)] = get(ss.stats, Symbol(tag, :_n), 0.0) + 1
    ss.stats[Symbol(tag, :_win)] = get(ss.stats, Symbol(tag, :_win), 0.0) + (XPH[14] - w0_)
    (isempty(stores) && xd2h === nothing) || (ss.shared[:version] = ss.shared[:version]::Int + 1)
    _toc(lev_be, tag, ss.l, _t)
    ss.poison && _st_check_poison(ss)
    return nothing
end

function _st_check_poison(ss::StreamLevel)
    _st_sync!(ss.eng)
    lev = ss.shared[:lev]
    for a in (lev.D, lev.S1, lev.S2, lev.S3, lev.Tau, lev.Ge, lev.Do, lev.S1o, lev.S2o, lev.S3o, lev.Tauo, lev.Geo,
              lev.phi, lev.rhs, lev.dm, lev.sp..., lev.spo..., lev.spr...)
        _st_ispoison(a) || error("stream residency debug: a kernel wrote a streamed level's own (non-resident) pool")
    end
    return nothing
end

# swap the ping-pong face buffers of `keys` (the pass that wrote [2] is complete in stream order)
_st_fbswap!(ss::StreamLevel, keys) = (for k in keys; haskey(ss.fb, k) && reverse!(ss.fb[k]); end; nothing)
_st_gaskeys(ss::StreamLevel) = ss.gravity_only ? Symbol[] : collect(_ST_GAS)
_st_spkeys(ss::StreamLevel) = [_spk(q) for q in 1:ss.nsp]

# export the gas R (+ species) cross rectangles of a bound chunk into the face buffers [slot]
function _st_export_gas!(ss::StreamLevel, ch::StChunk, cl, keys, slot::Int)
    be = cl.be
    for k in keys
        _sx_export!(be, ss.fb[k][slot], _st_arr(cl, k), ch.xexp, cl.nd, cl.stride)
    end
    return nothing
end
function _st_import_gas!(ss::StreamLevel, ch::StChunk, cl, lev)
    be = cl.be
    sc = classes(lev)                                      # the level's GLOBAL scales (D,S,S,S,E,G)
    for (fi, k) in enumerate(_st_gaskeys(ss))
        _sx_import_sc!(be, _st_arr(cl, k), ss.fb[k][1], sc[fi], ch.ximp, cl.nd, cl.stride)
    end
    for k in _st_spkeys(ss)
        _sx_import!(be, _st_arr(cl, k), ss.fb[k][1], ch.ximp, cl.nd, cl.stride)
    end
    return nothing
end

# RK2 (gaszoom-stream G1): the stage-1 output O of a chunk, its cross rectangles through the O face buffers
function _st_export_O!(ss::StreamLevel, ch::StChunk, cl)
    be = cl.be
    for k in _ST_GASO; _sx_export!(be, ss.fb[k][1], _st_arr(cl, k), ch.xexp, cl.nd, cl.stride); end
    for q in 1:ss.nsp; _sx_export!(be, ss.fb[_spok(q)][1], cl.spo[q], ch.xexp, cl.nd, cl.stride); end
    return nothing
end
function _st_import_O!(ss::StreamLevel, ch::StChunk, cl, lev)
    be = cl.be
    sc = classes(lev)
    for (fi, k) in enumerate(_ST_GASO)
        _sx_import_sc!(be, _st_arr(cl, k), ss.fb[k][1], sc[fi], ch.ximp, cl.nd, cl.stride)
    end
    for q in 1:ss.nsp; _sx_import!(be, cl.spo[q], ss.fb[_spok(q)][1], ch.ximp, cl.nd, cl.stride); end
    return nothing
end

_st_level(ss::StreamLevel, hier::AMRHierarchy) = hier.levels[ss.l + 1]

function _st_export_all!(ss::StreamLevel, hier::AMRHierarchy; chunks = nothing)
    gk = vcat(_st_gaskeys(ss), _st_spkeys(ss))
    _st_pass!(ss, vcat(gk, [:phi]), Symbol[]; tag = :st_export, chunks) do ch, cl
        _st_export_gas!(ss, ch, cl, gk, 1)
        _sx_export!(cl.be, ss.fb[:phi][1], cl.phi, ch.xexp, cl.nd, cl.stride)
    end
    ss.smax_ok = false
    return nothing
end

"""
    _st_fresh_exchange!(ss, hier, l, θ, buf)

M10 (BAM_FRESH_PGHOST=1): the streamed twin of `fill_ghosts!(hier, l; θ, buf)` on a parent level that stores unpacked frames: pass 1
exports the cross-chunk rectangles of `buf`'s interiors into the face buffers, pass 2 runs the reference ghost fill per chunk (C/F
prolongation through the grandparent window, sibling copy) + the cross-chunk import and stores the refreshed frames, so the children's
windows (and a resident child) read the same ghost cells the resident path reads.
"""
function _st_fresh_exchange!(ss::StreamLevel, hier::AMRHierarchy, l::Int, θ::Real, buf::Symbol)
    ss.gravity_only && return nothing
    lev = hier.levels[l + 1]
    proxy = _st_proxy!(ss, hier)
    keys_ = buf === :R ? vcat(collect(_ST_GAS), _st_spkeys(ss)) : vcat(collect(_ST_GASO), [_spok(q) for q in 1:ss.nsp])
    fxchk = get(ENV, "BAM_ST_FXCHECK", "0") == "1" && get(ss.shared, :gmode, false)::Bool && !isempty(get(ss.shared, :hostg, Dict()))      # M18 diagnostic: do the exchange's F frames differ from the stored ones?
    if fxchk
        _st_sync!(ss.eng); hg_ = ss.shared[:hostg]
        snap_ = Dict{Symbol,Vector}(k => copy(hg_[k]) for k in keys_ if haskey(hg_, k))
    end
    _st_pass!(ss, keys_, Symbol[]; tag = :st_fx_exp) do ch, cl
        buf === :R ? _st_export_gas!(ss, ch, cl, keys_, 1) : _st_export_O!(ss, ch, cl)
    end
    _st_pass!(ss, keys_, keys_; tag = :st_fx, pwin = true, winkeys = _st_winkeys_th(ss, θ, buf, l)) do ch, cl
        proxy.levels[l + 1] = cl
        fill_ghosts!(proxy, l; θ = Float32(θ), buf)
        buf === :R ? _st_import_gas!(ss, ch, cl, lev) : _st_import_O!(ss, ch, cl, lev)
    end
    proxy.levels[l + 1] = lev
    if fxchk
        _st_sync!(ss.eng); hg_ = ss.shared[:hostg]
        nd_ = Dict(k => count(i -> !isequal(snap_[k][i], hg_[k][i]), eachindex(snap_[k])) for k in keys(snap_))
        println("FXCHECK L$l θ=$θ $buf: F-frame cells changed by the exchange: ", join(("$k=$(nd_[k])/$(length(snap_[k]))" for k in keys(snap_)), " ")); flush(stdout)
    end
    _st_ftrace(ss, "after exchange θ=$θ $buf")
    return nothing
end

# M11 diagnostic (BAM_STREAM_FTRACE=1): how many F blocks of a packed parent hold an all-zero ghost frame (never refreshed) in the :D ghost pool
function _st_ftrace(ss::StreamLevel, tag::AbstractString)
    get(ENV, "BAM_STREAM_FTRACE", "0") == "1" || return nothing
    get(ss.shared, :gmode, false)::Bool || return nothing
    _st_sync!(ss.eng)
    hg = get(ss.shared[:hostg], :D, nothing); hg === nothing && return nothing
    lev = ss.shared[:lev]; B = lev.B; ng = lev.ng; nd = lev.nd; st = ss.stride
    nF = ss.shared[:nF]::Int
    nzero = 0
    for r in 1:nF
        o = (r - 1) * st; z = true
        for k in 0:nd-1, j in 0:nd-1, i in 0:nd-1
            (ng <= i < ng + B && ng <= j < ng + B && ng <= k < ng + B) && continue
            hg[o + (k * nd + j) * nd + i + 1] != 0 && (z = false; break)
            z || break
        end
        z && (nzero += 1)
    end
    println("FTRACE L$(ss.l) $tag: nF=$nF  F blocks with all-zero ghost frame (:D) = $nzero"); flush(stdout)
    return nothing
end

"Wait for every transfer of every streamed level (host pools coherent afterwards)."
function stream_sync!(hier::AMRHierarchy)
    for lev in hier.levels
        _isstreamed(lev) && _st_sync!(_stream(lev).eng)
    end
    KA.synchronize(hier.be)
    return nothing
end

# ── stage A/B: the block-sparse MG solve of a streamed level (+ the fused K1 kick) ─────────────────────────────────
function _stream_solve_mg!(hier::AMRHierarchy, l::Int; source_coef::Real, rho_mean::Real = 0, use_dm::Bool = false,
                           rho_ext = nothing, init::Symbol = :warm, ncycle::Int = 6, nu1::Int = 3, nu2::Int = 3,
                           nub::Int = 80, ω::Real = 0.65, bc_phi = nothing, mgeps::Real = 0, kick = nothing)
    lev = hier.levels[l + 1]; ss = _stream(lev); be = lev.be
    phi_off_ensure!(hier, l)                             # the shared φ-offset record is set before any chunk reads it
    bc_phi = _st_bc(bc_phi)                              # parent-first: a streamed parent's φ ring is evaluated into its host φ first
    mgsolver() === :sparse || error("streamed level $l: the block-sparse MG solver is required (set_mgsolver!(:sparse))")
    init in (:warm, :parent) || error("streamed MG: init = :warm | :parent")
    H = _bsmg_bind(be, lev.tabs[:bsmg])
    _BSMG_BE[] = be
    pr = _bsmg_params_stream(nu1, nu2)          # S8: BAM_STREAM_MG (default: the resident CG)
    eps2 = Float32(parse(Float64, get(ENV, "BAM_MGEPS2", "0")))
    εrel = Float32(parse(Float64, get(ENV, "BAM_MGEPSREL", "0")))
    tolmode = mgeps > 0 || eps2 > 0.0f0 || εrel > 0.0f0
    maxit = tolmode ? parse(Int, get(ENV, "BAM_MGMAXCYC", "60")) : ncycle
    B = Int32(H.B); n = H.n0; ng = lev.ng; nd = lev.nd; st = lev.stride
    xparked = _bs_xpark(pr, n)
    nv = _bsmg_nvec(pr, n, true)
    sc = _bs_scratch(be, n, nv; exact = true)
    (; x, r, zz, p, q, ze) = _bsmg_vecs(sc, pr, xparked)
    xh = xs = nothing
    if xparked          # M13: x parked in pinned host memory (chunked cg_x through a staging buffer); uploaded into p at the exit
        xh = get(ss.shared, :xh, nothing)
        if xh === nothing || length(xh) < n
            xh === nothing || _st_host_free!(be, xh)
            xh = _st_host_alloc(be, Float32, n); ss.shared[:xh] = xh
        end
        xs = get(ss.shared, :xs, nothing)
        if xs === nothing
            xs = device_zeros(be, Float32, (min(n, parse(Int, get(ENV, "BAM_STREAM_MG_XCHUNK", string(2^25)))),)); ss.shared[:xs] = xs
        end
    end
    restore_x!() = xparked ? (_bs_h2d_s!(be, p, 1, xh, 1, n); p) : x
    # the entry defect r0 (the guard's reference) is PARKED in pinned host memory: written back chunk by chunk by
    # stage A's D2H stream, brought back into q at the exit — one compact vector less on the device
    r0h = get(ss.shared, :r0h, nothing)
    if r0h === nothing || length(r0h) < n
        r0h === nothing || _st_host_free!(be, r0h)
        r0h = _st_host_alloc(be, Float32, n); ss.shared[:r0h] = r0h
    end
    Sd = H.S.dev
    _BSMG_STATS[:solves] += 1
    proxy = _st_proxy!(ss, hier)
    # stage A: rhs, ring, [seed], cross ghosts, entry defect + rhs copy into the resident compact vectors
    loadsA = Symbol[]
    ss.gravity_only || push!(loadsA, :D)
    use_dm && push!(loadsA, :dm)
    init === :warm && push!(loadsA, :phi)
    xpark = ch -> ((r0h, first(ch.rng), r, first(ch.rng), length(ch.rng)),)
    _st_pass!(ss, loadsA, Symbol[]; tag = :st_gravA, xd2h = xpark, pwin = true) do ch, cl
        proxy.levels[l + 1] = cl
        bcφ = bc_phi === nothing ? proxy.levels[l].phi : bc_phi
        solve_gravity_level!(proxy, l; source_coef, rho_mean, use_dm, rho_ext, nsweep = 0, init, residual = false,
                             bc_phi)
        if init === :parent
            _phi_seed!(be, ch.xseed, cl.phi, bcφ, nd, st, _phi_delta(cl, proxy.levels[l]))
        else
            _sx_import!(be, cl.phi, ss.fb[:phi][1], ch.ximp, nd, st)
        end
        nn = ch.nl * Int(B)^3                              # compact (rank) cells of the chunk's live blocks
        _bs_defect_k!(be)(view(r, ch.rng), cl.phi, cl.rhs, cl.live_d, ch.nbr, B, Int32(ng), Int32(nd), Int32(st);
                          ndrange = nn)
        _bs_rhscopy_k!(be)(view(q, ch.rng), cl.rhs, cl.live_d, B, Int32(ng), Int32(nd), Int32(st); ndrange = nn)
        _ST_DBGDUMP[] === nothing || _ST_DBGDUMP[](ch, cl, r)
    end
    proxy.levels[l + 1] = lev
    _st_compute_wait_d2h!(ss.eng)                       # r is overwritten by the iterations: its parking must be done
    Ed = H.E.dev
    _devreduce!(view(Ed, 1:1), _absfin_inf, max, r; init = 0.0f0)
    _devreduce!(view(Ed, 2:2), abs, max, q)
    if eps2 > 0.0f0
        _devreduce!(view(Ed, 3:3), abs2, +, r)
        _devreduce!(view(Ed, 4:4), abs2, +, q)
    end
    issue!(H.E)
    xparked || fill!(x, 0.0f0)
    hist = _BSMG_HIST[]
    function iter!(it)
        if pr.kry
            if it == 1
                z1 = _bsmg_v0!(be, H, zz, r, pr, ze); copyto!(p, z1)
                _devreduce!(view(Sd, 1:1), _bs_dot, +, r, z1)
            end
            _bs_lap0_k!(be)(q, p, H.nbr0, B; ndrange = n)
            _devreduce!(view(Sd, 2:2), _bs_dot, +, p, q)
            xparked ? _bs_cgx_parked!(be, xh, xs, r, p, q, Sd, n, it == 1) : _bs_cg_x_k!(be)(x, r, p, q, Sd; ndrange = n)
            z1 = _bsmg_v0!(be, H, zz, r, pr, ze)
            _devreduce!(view(Sd, 3:3), _bs_dot, +, r, z1)
            _bs_cg_p_k!(be)(p, z1, Sd; ndrange = n)
            _bs_scal_k!(be, 1)(Sd, Int32(1), Int32(3); ndrange = 1)
        else
            z1 = _bsmg_v0!(be, H, zz, r, pr, ze)
            _bs_stat_k!(be)(x, r, z1, H.nbr0, B; ndrange = n)
        end
        return nothing
    end
    function issue_conv!(it)
        R = H.R[1 + (it & 1)]
        _devreduce!(view(R.dev, 1:1), _absfin_inf, max, r; init = 0.0f0)
        eps2 > 0.0f0 && _devreduce!(view(R.dev, 2:2), abs2, +, r)
        issue!(R, it)
        return R
    end
    iter!(1)
    local Rn
    tolmode && (Rn = issue_conv!(1))
    e, _ = fetch!(H.E; site = :mg_bs_entry)
    r0∞ = e[1]; rhs∞ = e[2]; rhs2 = e[4]; r0_2 = e[3]
    tol = mgeps > 0 ? Float32(mgeps) * rhs∞ : 0.0f0
    tol2 = eps2 * eps2 * rhs2
    Sv = H.S.dev
    if tolmode && ((mgeps > 0 && r0∞ <= tol) || (eps2 > 0.0f0 && r0_2 <= tol2))
        _BSMG_STATS[:entry] += 1
        _mgrec!(l, rhs∞ > 0 ? Float64(r0∞ / rhs∞) : 0.0, 0, false)
        hist === nothing || push!(hist, (l, 0, r0∞, rhs∞))
        _st_mg_exit!(ss, hier, l, restore_x!(), Sv, false; init, bc_phi, kick)
        return r0∞
    end
    conv(ri, r2i) = (mgeps > 0 && ri <= tol) || (eps2 > 0.0f0 && r2i <= tol2) || (εrel > 0.0f0 && ri <= εrel * r0∞)
    hist === nothing || push!(hist, (l, 0, r0∞, rhs∞))
    it = 1; rlast = r0∞; capped_ = false
    if tolmode
        while true
            local Rnext
            if it < maxit
                iter!(it + 1)
                Rnext = issue_conv!(it + 1)
            end
            v, _ = fetch!(Rn; site = :mg_bs_cycle)
            rlast = v[1]
            hist === nothing || push!(hist, (l, it, rlast, rhs∞))
            done = conv(rlast, eps2 > 0.0f0 ? v[2] : Inf32) || !isfinite(rlast)
            it < maxit || (done || (_BSMG_STATS[:capped] += 1; capped_ = true); break)
            it += 1; Rn = Rnext
            done && break
        end
    else
        for i in 2:maxit; iter!(i); end
        it = maxit
    end
    _BSMG_STATS[:iters] += it
    tolmode && _mgrec!(l, rhs∞ > 0 ? Float64(rlast / rhs∞) : 0.0, it, capped_)      # as the resident solve (D7)
    x = restore_x!()
    _st_h2d_ordered!(ss.eng, q, 1, r0h, 1, n)
    _bs_defect_xc_k!(be)(q, x, H.nbr0, B; ndrange = n)
    _devreduce!(view(Sv, 5:5), _absfin_inf, max, q; init = 0.0f0)
    _devreduce!(view(Sv, 6:6), _absfin_inf, max, x; init = 0.0f0)
    fill!(view(Sv, 8:8), tol)
    _bs_guard_k!(be, 1)(Sv, H.E.dev, Int32(1), Int32(5), Int32(6), Int32(8), Int32(9); ndrange = 1)
    _st_mg_exit!(ss, hier, l, x, Sv, true; init, bc_phi, kick)
    if get(ENV, "BAM_BSMG_DIAG", "0") == "1" || hist !== nothing
        issue!(H.S); s, _ = fetch!(H.S; site = :mg_bs_diag)
        s[9] == 0.0f0 && (_BSMG_STATS[:revert] += 1)
        hist === nothing || push!(hist, (l, -1, s[5], rhs∞))
        return s[9] == 0.0f0 ? r0∞ : s[5]
    end
    return rlast
end

# stage B: ring, [seed], φ += e (guarded), φ ghosts (intra copy + cross base+e), [K1 kick + gas export], φ export
function _st_mg_exit!(ss::StreamLevel, hier::AMRHierarchy, l::Int, x, Sv, apply::Bool; init, bc_phi, kick)
    lev = hier.levels[l + 1]; be = lev.be
    phi_off_ensure!(hier, l)
    B = Int32(lev.B); ng = lev.ng; nd = lev.nd; st = lev.stride
    proxy = _st_proxy!(ss, hier)
    dokick = kick !== nothing && !ss.gravity_only
    loads = init === :warm ? Symbol[:phi] : Symbol[]
    dokick && append!(loads, vcat(collect(_ST_GAS), _st_spkeys(ss)))      # all of R: B re-exports the gas faces
    stores = Symbol[:phi]
    dokick && append!(stores, _ST_KICK)
    _st_pass!(ss, loads, stores; tag = :st_gravB, pwin = true) do ch, cl
        proxy.levels[l + 1] = cl
        bcφ = bc_phi === nothing ? proxy.levels[l].phi : bc_phi
        pro = _tabt(cl, :pro)
        Δφ = _phi_delta(cl, proxy.levels[l])
        _phi_ring!(be, cl.phi, bcφ, pro, nd, st, Δφ)
        init === :parent && _phi_seed!(be, _tabt(cl, :proint), cl.phi, bcφ, nd, st, Δφ)
        apply && _bs_apply_k!(be)(cl.phi, view(x, ch.rng), cl.live_d, Sv, Int32(9), B, Int32(ng), Int32(nd), Int32(st);
                                  ndrange = ch.nl * Int(B)^3)
        _run_copy!(be, _tabt(cl, :sib), cl.phi, cl.phi, nd, st)
        init === :parent && _phi_seed!(be, ch.xseed, cl.phi, bcφ, nd, st, Δφ)
        X = ch.ximp
        X.total > 0 && _sx_import_phi_k!(be)(cl.phi, init === :warm ? _fbin(ss.fb[:phi][1], :imp) : _fbstage(ss.fb[:phi][1], :imp), x, Sv, Int32(9), init === :warm, apply, X.jobs,
                                             X.cellstart, Int32(X.njobs), B, Int32(ng), Int32(nd), Int32(st);
                                             ndrange = X.total)
        if dokick
            grav_kick_level_pool!(proxy, l, kick)
            _st_export_gas!(ss, ch, cl, vcat(collect(_ST_GAS), _st_spkeys(ss)), 1)   # read by the hydro stage C
        end
        _sx_export!(be, ss.fb[:phi][2], cl.phi, ch.xexp, nd, st)
    end
    proxy.levels[l + 1] = lev
    _st_fbswap!(ss, (:phi,))
    dokick && (ss.smax_ok = false)
    return nothing
end

# ── stage C: hydro substep (+K2, chem, max signal) ───────────────────────────────────────────────────────────────
function _st_hydro!(ss::StreamLevel, hier::AMRHierarchy, l::Int, λ::Float32; k2 = nothing, chem = nothing, cdt = 0.0, nsub::Int = 2,
                    th::NTuple{2,Float32} = (0.0f0, 0.0f0), cw = nothing)
    ss.shared[:rk2]::Bool && return _st_hydro_rk2!(ss, hier, l, λ; k2, chem, cdt, nsub, th, cw)
    lev = hier.levels[l + 1]; be = lev.be
    ss.gravity_only && error("streamed level $l is gravity_only: no hydro")
    proxy = _st_proxy!(ss, hier)
    gk = vcat(collect(_ST_GAS), _st_spkeys(ss))
    if k2 === nothing                                    # gravity-free hydro imports [1] and exports [2] in one pass
        for k in gk
            length(ss.fb[k]) == 1 && push!(ss.fb[k], similar(ss.fb[k][1]))
        end
    end
    hk = ss.shared[:haskids]::Bool
    ok_ = hk ? vcat(collect(_ST_GASO), [_spok(q) for q in 1:ss.nsp]) : Symbol[]   # S7: a parent stores both twins
    loads = vcat(gk, ok_, [_sprk(q) for q in 1:ss.nsp])
    k2 === nothing || push!(loads, :phi)
    stores = vcat(gk, ok_, [_sprk(q) for q in 1:ss.nsp])
    W = Int32(6 + ss.nsp)
    reg = _tabf(lev, :cfreg)
    γ = Float32(hier.gamma)
    chemargs = chem === nothing ? nothing : Base.structdiff(chem, NamedTuple{(:chemk,)})
    _st_pass!(ss, loads, stores; tag = :st_hydro, pwin = true, winkeys = _ghost_kick(l) === nothing ? _st_winkeys_hydro(ss) : nothing) do ch, cl
        proxy.levels[l + 1] = cl
        fill_ghosts!(proxy, l; θ = 0.5f0 * (th[1] + th[2]), buf = :R)
        _st_import_gas!(ss, ch, cl, lev)
        ctu_level!(proxy, l, λ)
        if ch.ncf > 0
            _sx_regcopy_k!(be)(cl.tabs[:cfreg], reg, ch.cfidx, W, true; ndrange = ch.ncf * Int(W))
            capture_fine!(proxy, l, :R, _wfine(nsub, cw, 1.0f0); λ)
            _sx_regcopy_k!(be)(reg, cl.tabs[:cfreg], ch.cfidx, W, false; ndrange = ch.ncf * Int(W))
        end
        hk && _st_capture_coarse!(ss, hier, ch, cl, λ, γ)      # S7: the coarse fluxes into the children's register
        swap_buffers!(cl)
        k2 === nothing || grav_kick_level_pool!(proxy, l, k2)
        chem === nothing || chem_level!(proxy, l, cdt; chemargs...)
        _st_maxsig!(ss, ch, cl, γ)
        (k2 === nothing && !hk) && _st_export_gas!(ss, ch, cl, gk, 2)   # gravity on: the next stage B re-exports after K1
    end
    proxy.levels[l + 1] = lev
    (k2 === nothing && !hk) && _st_fbswap!(ss, gk)
    ss.shared[:gfree_export] = k2 === nothing && hk            # S7: a parent exports after its stage D' (restriction, reflux)
    ss.smax_ok = true
    return nothing
end

# RK2 hydro of a streamed level: TWO passes over the chunks per substep.  Pass 1 (stage 1, R → O, w = 0) reads R with its
# ghosts (sibling copy / C/F prolongation per chunk, cross-chunk rectangles from the R face buffers), writes O and exports
# O's cross rectangles; pass 2 (stage 2, O → R, w = ½) needs the ghosts of O, which only exist once every chunk has run
# stage 1 — so O is stored to the host between the passes.  Each chunk runs the reference kernels (stage_level!,
# capture_*!) on its own Level: the arithmetic is the resident RK2 arithmetic.
function _st_hydro_rk2!(ss::StreamLevel, hier::AMRHierarchy, l::Int, λ::Float32; k2 = nothing, chem = nothing, cdt = 0.0, nsub::Int = 2,
                        th::NTuple{2,Float32} = (0.0f0, 0.0f0), cw = nothing)
    lev = hier.levels[l + 1]; be = lev.be
    ss.gravity_only && error("streamed level $l is gravity_only: no hydro")
    gamma_eff_active() && _st_unsupported("per-cell gamma_eff")
    proxy = _st_proxy!(ss, hier)
    gk = vcat(collect(_ST_GAS), _st_spkeys(ss))
    ok = vcat(collect(_ST_GASO), [_spok(q) for q in 1:ss.nsp])
    rk = [_sprk(q) for q in 1:ss.nsp]
    if k2 === nothing
        for k in gk
            length(ss.fb[k]) == 1 && push!(ss.fb[k], similar(ss.fb[k][1]))
        end
    end
    hk = ss.shared[:haskids]::Bool
    W = Int32(6 + ss.nsp)
    reg = _tabf(lev, :cfreg)
    γ = Float32(hier.gamma)
    wf = _wfine(nsub, cw, 0.5f0)
    chemargs = chem === nothing ? nothing : Base.structdiff(chem, NamedTuple{(:chemk,)})
    capf!(cl, ch, buf) = if ch.ncf > 0
        _sx_regcopy_k!(be)(cl.tabs[:cfreg], reg, ch.cfidx, W, true; ndrange = ch.ncf * Int(W))
        capture_fine!(proxy, l, buf, wf; λ)
        _sx_regcopy_k!(be)(reg, cl.tabs[:cfreg], ch.cfidx, W, false; ndrange = ch.ncf * Int(W))
    end
    # stage 1
    # a parent also stores R after stage 1: its filled ghost frames persist (the children's C/F prolongation reads them in
    # the next substep, as in the resident path where the stage-1 ghost fill is in place)
    _st_pass!(ss, vcat(gk, rk), vcat(ok, rk, hk ? gk : Symbol[]); tag = :st_rk1, pwin = true, winkeys = _st_winkeys_th(ss, th[1], :R, l)) do ch, cl
        proxy.levels[l + 1] = cl
        fill_ghosts!(proxy, l; θ = th[1], buf = :R)
        _st_import_gas!(ss, ch, cl, lev)
        stage_level!(proxy, l, λ; w = 0.0f0, IN = :R, OUT = :O)
        capf!(cl, ch, :R)
        hk && _st_capture_coarse_rk2!(ss, hier, ch, cl, :R, 0.5f0, γ)
        _st_export_O!(ss, ch, cl)
    end
    # stage 2
    loads = vcat(gk, ok, rk); k2 === nothing || push!(loads, :phi)
    _st_pass!(ss, loads, vcat(gk, rk, hk ? ok : Symbol[]); tag = :st_rk2, pwin = true, winkeys = _st_winkeys_th(ss, th[2], :O, l)) do ch, cl
        proxy.levels[l + 1] = cl
        fill_ghosts!(proxy, l; θ = th[2], buf = :O)
        _st_import_O!(ss, ch, cl, lev)
        stage_level!(proxy, l, λ; w = 0.5f0, IN = :O, OUT = :R)
        capf!(cl, ch, :O)
        hk && _st_capture_coarse_rk2!(ss, hier, ch, cl, :O, 0.5f0, γ)
        k2 === nothing || grav_kick_level_pool!(proxy, l, k2)
        chem === nothing || chem_level!(proxy, l, cdt; chemargs...)
        _st_maxsig!(ss, ch, cl, γ)
        (k2 === nothing && !hk) && _st_export_gas!(ss, ch, cl, gk, 2)
    end
    proxy.levels[l + 1] = lev
    (k2 === nothing && !hk) && _st_fbswap!(ss, gk)
    ss.shared[:gfree_export] = k2 === nothing && hk
    ss.smax_ok = true
    return nothing
end

function _st_maxsig!(ss::StreamLevel, ch::StChunk, cl, γ::Float32)
    nn = ch.nl * cl.B^3
    out = view(ss.shared[:mx], 1:nn)
    _max_signal_k!(cl.be)(out, cl.D, cl.S1, cl.S2, cl.S3, cl.Ge, cl.live_d, cl.Dsc, cl.Ssc, cl.Gsc, γ, Int32(cl.B),
                          Int32(cl.ng), Int32(cl.nd), Int32(cl.stride), _gm_dummy(cl.be), Val(false); ndrange = nn)
    _devreduce!(view(ss.smax, ch.c:ch.c), identity, max, out)
    return nothing
end

"Max |v|+c_s over a streamed level: the value cached by the last hydro stage, else one pass over the chunks."
function _stream_max_signal(lev::Level, γ::Real)
    ss = _stream(lev)
    if !ss.smax_ok
        _st_pass!(ss, Symbol[:D, :S1, :S2, :S3, :Ge], Symbol[]; tag = :st_maxsig) do ch, cl
            _st_maxsig!(ss, ch, cl, Float32(γ))
        end
        ss.smax_ok = true
    end
    _hwa!(:max_signal, ss.smax, 4)
    return maximum(ss.smax)
end

# ── stage D: restriction into the resident parent ───────────────────────────────────────────────────────────────
function _stream_restrict!(hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]; ss = _stream(lev)
    _isstreamed(hier.levels[l]) && error("restriction into a streamed parent runs in the parent's own pass (_stream_restrict_reflux!)")
    proxy = _st_proxy!(ss, hier)
    _st_pass!(ss, vcat(collect(_ST_GAS), _st_spkeys(ss)), Symbol[]; tag = :st_restrict) do ch, cl
        proxy.levels[l + 1] = cl
        restrict_level!(proxy, l)
    end
    proxy.levels[l + 1] = lev
    return nothing
end

# test switch of the negative controls of the streamed zoom step (test_evolve_zoom_stream.jl): :none | :kplain (kick factor 0.1 % too large) | :noframe (no frame kick) | :liveparent (DM gather from the end-of-step parent potential)
const _EZS_CTL = Ref(:none)

# standalone pool kick (the W-cycle fuses K1 into stage B and K2 into stage C)
function _stream_kick!(hier::AMRHierarchy, l::Int, halfdt::Real; ukick = nothing)
    lev = hier.levels[l + 1]; ss = _stream(lev)
    ss.gravity_only && return nothing
    proxy = _st_proxy!(ss, hier)
    g = ukick === nothing || (ukick[1] == 0 && ukick[2] == 0 && ukick[3] == 0) ? nothing : ukick      # M21 S3b-2c: the uniform frame kick of the zoom, after the pool kick (two roundings, as the resident path)
    _st_pass!(ss, Symbol[:phi, :D, :S1, :S2, :S3, :Tau], collect(_ST_KICK); tag = :st_kick) do ch, cl
        proxy.levels[l + 1] = cl
        grav_kick_level_pool!(proxy, l, halfdt)
        g === nothing || _uniform_kick_k!(cl.be)(cl.S1, cl.S2, cl.S3, cl.Tau, cl.D, cl.live_d, cl.Dsc, cl.Ssc, cl.Esc,
                                                 Float32(g[1]), Float32(g[2]), Float32(g[3]), Int32(cl.B), Int32(cl.ng), Int32(cl.nd), Int32(cl.stride); ndrange = ch.nl * cl.B^3)
        _st_export_gas!(ss, ch, cl, _ST_KICK, 1)          # no gas import in this pass: write the current buffer
    end
    proxy.levels[l + 1] = lev
    ss.smax_ok = false
    return nothing
end

# ── particles: deposit (2 passes) and gather (1 pass) ───────────────────────────────────────────────────────────
function _stream_deposit!(hier::AMRHierarchy, l::Int, parts; mass_code)
    lev = hier.levels[l + 1]; ss = _stream(lev); be = lev.be
    proxy = _st_proxy!(ss, hier)
    fbd = ss.fb[:dm]
    _DMI_KEEP[] += 1
    _st_pass!(ss, Symbol[], Symbol[:dm]; tag = :st_deposit) do ch, cl
        proxy.levels[l + 1] = cl
        # ADR-0009 S2: with the particles sorted by owner block, the chunk's particles are ONE range of the SoA (O(N_part) over all chunks)
        rng = psort_slot_range(hier, l, ch.s0, ch.s1, parts)
        if rng === nothing
            deposit_particles_level!(proxy, l, parts; mass_code)
        else
            _PSORT_STATS[1] += 1; _PSORT_STATS[2] += length(rng)
            deposit_particles_level!(proxy, l, map(a -> view(a, rng), parts); mass_code = mass_code isa AbstractVector ? view(mass_code, rng) : mass_code)
        end
        _sx_export!(be, fbd, eltype(fbd) === Int64 ? _dmi_get(be, l, cl.cap * cl.stride) : cl.dm, ch.ximp, cl.nd, cl.stride; fromdst = true)
        eltype(fbd) === Int64 && _sx_dmstash!(be, l, cl, get(ss.fb, :dmown, nothing), ch.xexp)
    end
    _DMI_KEEP[] -= 1
    _st_pass!(ss, Symbol[:dm], Symbol[:dm]; tag = :st_fold) do ch, cl
        _sx_dmfold!(be, l, cl, fbd, ch.xexp, get(ss.fb, :dmown, nothing))
    end
    _dmi_release!(be, l)
    proxy.levels[l + 1] = lev
    return nothing
end

function _stream_gather!(hier::AMRHierarchy, l::Int, parts, ax, ay, az, done; order::Int = 2)
    lev = hier.levels[l + 1]; ss = _stream(lev)
    N = Float32(hier.nbase[1] * exp2(l))
    h = level_dx(hier, l)
    fac = order == 4 ? Float32(1.0 / (12.0 * h)) : Float32(1.0 / (2.0 * h))
    np = length(parts.px)
    _st_pass!(ss, Symbol[:phi], Symbol[]; tag = :st_gather) do ch, cl
        rng = psort_slot_range(hier, l, ch.s0, ch.s1, parts)          # ADR-0009 S2: sorted particles -> this chunk's range only
        rng === nothing || (_PSORT_STATS[3] += 1; _PSORT_STATS[4] += length(rng))
        for r in (rng === nothing ? ptile_ranges(np) : _sub_ranges(rng))
            isempty(r) && continue
            (order == 4 ? _pgather4_k! : _pgather_k!)(cl.be)(view(ax, r), view(ay, r), view(az, r), view(done, r),
                view(parts.px, r), view(parts.py, r), view(parts.pz, r), cl.phi, cl.tabs[:pkey], cl.tabs[:pslot],
                Int32(ch.nl), N, fac, Int32(hier.B), Int32(cl.ng), Int32(cl.nd), Int32(cl.stride); ndrange = length(r))
        end
    end
    return nothing
end

# ── the W-cycle substep of a streamed (leaf) level ───────────────────────────────────────────────────────────────
# ── parent-first stepping (gaszoom-stream): the start state / φ ring of a streamed PARENT live in pinned host stores ──────
# Reference (`advance_level_w!`, `lsp.pf`): after the K1 kick the level stashes its start state; after its own step (and an end-of-step
# gravity solve) the children run with R := start, O := end (their ghost fills interpolate (1-θ)R + θO, windows read both), the φ the
# children see is the ring (1-θ)φ_start + θφ_end.  Streamed parent: the stash is a host copy, "arrange" swaps the host store entries
# (R ↔ stash, end → O), the ring is a separate host array that stands in for host φ while the children run.
struct _StRing
    hier::Any
    l::Int
    θ::Float32
    ss::Any
end

function _st_pf_stash!(ss::StreamLevel)
    _st_sync!(ss.eng)
    st = get!(ss.shared, :pfstash) do
        Dict{Symbol,Any}()
    end
    # M12: the F ghost frames of a packed parent are NOT stashed: the parent-first exchanges (`_st_fresh_exchange!` at θ0 on R, θ1 on O, after the arrange)
    # rebuild every frame the children read from the actives (the frames' old content is dead; fill_ghosts! writes them), so the stash of the start-state
    # frames (~half of the F pool again, 35-50 KB per parent block) was dead weight.
    for k in vcat(collect(_ST_GAS), _st_spkeys(ss))
        h = ss.host[k]
        a = get(st, k, nothing)
        (a === nothing || length(a) != length(h)) && (a === nothing || _st_host_free!(ss.chunks[1].cl.be, a); a = _st_host_alloc(ss.chunks[1].cl.be, eltype(h), length(h)); st[k] = a)
        Threads.@threads :static for c in 1:Threads.nthreads()
            r = _st_thr_range(length(h), c, Threads.nthreads()); copyto!(a, first(r), h, first(r), length(r))
        end
    end
    return st
end
_st_thr_range(n, c, nt) = (((c - 1) * n) ÷ nt + 1):((c * n) ÷ nt)

"Swap the host entries: R := start (stash), O := end (the current R); the old O becomes the stash buffer.  `reverse` undoes it."
function _st_pf_arrange!(ss::StreamLevel; reverse::Bool = false)
    st = ss.shared[:pfstash]
    pairs = vcat(collect(zip(_ST_GAS, _ST_GASO)), [(_spk(q), _spok(q)) for q in 1:ss.nsp])
    for (k, ko) in pairs
        if !reverse
            e = ss.host[k]; j = ss.host[ko]; ss.host[ko] = e; ss.host[k] = st[k]; st[k] = j
        else
            e = ss.host[ko]; sv = ss.host[k]; j = st[k]; ss.host[k] = e; ss.host[ko] = j; st[k] = sv
        end
    end
    ss.shared[:version] = ss.shared[:version]::Int + 1
    return nothing
end

function _st_ring_begin!(ss::StreamLevel, p0)
    p1 = ss.host[:phi]
    buf = get(ss.shared, :pfring, nothing)
    (buf === nothing || length(buf) != length(p1)) && (buf === nothing || _st_host_free!(ss.chunks[1].cl.be, buf); buf = _st_host_alloc(ss.chunks[1].cl.be, eltype(p1), length(p1)); ss.shared[:pfring] = buf)
    ss.shared[:pfring_src] = (p0, p1)
    ss.host[:phi] = buf; ss.shared[:pfring_th] = NaN32
    ss.shared[:version] = ss.shared[:version]::Int + 1
    return nothing
end
function _st_ring_end!(ss::StreamLevel)
    ss.host[:phi] = ss.shared[:pfring_src][2]
    delete!(ss.shared, :pfring_src)
    ss.shared[:version] = ss.shared[:version]::Int + 1
    return nothing
end
# Host counterpart of the device broadcast `s * a + t * b` (time interpolation of a pool that is resident in one layout and host-side in the other).  The GPU compiler contracts that expression to
# `fma(s, a, t * b)`, the CPU compiler does not: 15-19 % of the values differ in the last bit, so a streamed run was not bitwise equal to the resident one.  `fused` = use the device's rounding.
# (Older streamed paths without EvolveLevel keep the plain form: their results do not change.  test_evolve_zoom_stream.jl "G0" compares the two on the backend.)
_st_dev_fma(be) = !(be isa KernelAbstractions.CPU)
function _st_host_lerp!(dst, a, b, s::Float32, t::Float32, fused::Bool)
    nt = Threads.nthreads()
    Threads.@threads :static for c in 1:nt
        r = _st_thr_range(length(dst), c, nt)
        if fused
            @inbounds @simd for i in r; dst[i] = fma(s, a[i], t * b[i]); end
        else
            @inbounds @simd for i in r; dst[i] = s * a[i] + t * b[i]; end
        end
    end
    return dst
end
"Evaluate the ring at θ into the host φ stand-in of the streamed parent (and into the window of a resident child, if one is bound)."
function _st_ring_apply!(r::_StRing)
    hier = r.hier; l = r.l; pss = r.ss
    _st_sync!(pss.eng)
    p0, p1 = pss.shared[:pfring_src]; buf = pss.host[:phi]; θ = r.θ
    _st_host_lerp!(buf, p0, p1, 1.0f0 - θ, θ, EVOLVE[] !== nothing && _st_dev_fma(pss.chunks[1].cl.be))
    v0 = pss.shared[:version]::Int
    pss.shared[:version] = v0 + 1; pss.shared[:pfring_th] = θ
    if l + 2 <= length(hier.levels)                       # a resident child's window: refresh its φ in place
        w = get(hier.levels[l + 2].tabs, :st_pwin, nothing)
        if w !== nothing && w.ptopo === pss
            st = pss.stride
            for (s0, w0, n) in w.win.runs
                _st_h2d_ordered!(pss.eng, w.wb[:phi], (w0 - 1) * st + 1, buf, (s0 - 1) * st + 1, n * st)
            end
            w.ver[] == v0 && (w.ver[] = pss.shared[:version]::Int)      # (a window that was already stale stays stale: its gas must be reloaded, not marked current by the φ refresh)
        end
    end
    return nothing
end
"Make the ring buffer hold θ of `bc` (a streamed parent whose solve was skipped may still hold another θ); identity for a resident parent."
_st_ring_at!(bc) = (bc isa _StRing && !isequal(bc.ss.shared[:pfring_th]::Float32, bc.θ) && _st_ring_apply!(bc); nothing)
@inline _st_bc(bc) = bc isa _StRing ? (_st_ring_apply!(bc); nothing) : bc

_ezs_kfac() = _EZS_CTL[] === :kplain ? 1.001 : 1.0        # (x * 1.0 is exact: the normal path is unchanged)
function _stream_advance_w!(hier::AMRHierarchy, l::Int, λ::Float32; φ = nothing, chem = nothing, selfgrav = nothing,
                            nsub::Int = 2, th::NTuple{2,Float32} = (0.0f0, 0.0f0), bcφ = nothing, cw = nothing)
    lev = hier.levels[l + 1]; ss = _stream(lev)
    (g_ = GROWREGRID[]) === nothing || l < get(g_, :lmin, 0) || _st_unsupported("per-substep growth (GROWREGRID) at a streamed level >= lmin")      # M20: streamed levels sit below the first subcycling level
    ZOOMMOVIE[] === nothing || _st_unsupported("the zoom-movie tap")
    haskids = l + 2 <= length(hier.levels) && !isempty(hier.levels[l + 2].live)
    (haskids && !(ss.shared[:haskids]::Bool)) && _st_unsupported("children born after the level was streamed (re-stream it)")
    φ === nothing || _st_unsupported("the topgrid-φ kick (grav_kick_level!)")
    lsp = LEVELSTEP[]
    pf = haskids && lsp !== nothing && lsp.pf                # ADR-0009 S10 parent-first order
    evo = EVOLVE[] !== nothing && pf                         # M21 S1: variable child steps
    ev0 = EVOLVE[]; egrav = ev0 !== nothing && ev0.grav !== nothing        # M21 S3a: phi^n before dt, phi^{n+1} before K2 (evolve_grav.jl)
    egdm = egrav && ev0.grav.dm !== nothing && l >= ev0.grav.dm.lmin       # M21 S3b-2c: DM particles on the streamed level steps (evolve_dm.jl), as advance_level_w!
    egrav && (selfgrav === nothing || φ !== nothing) && error("EvolveLevel grav (streamed level $l): the level options come from set_evolve!(; grav = ...)")
    nc = (haskids && !evo) ? _child_nsub(hier, l, λ) : 2
    λc = nc == 2 ? λ : (2.0f0 * λ) / Float32(nc)
    if haskids && !pf                                         # S7: fine first (the frozen parent is read through windows)
        fresh_pghost() && _st_fresh_exchange!(ss, hier, l, th[1], :R)      # M10: children read this parent's FRESH ghosts
        # gaszoom-stream G2: ADR-0009 S10 per-level steps (fine-first): n child substeps of dt_l/n (n = 2 without `set_levelstep!`)
        for _ in 1:nc
            advance_level_w!(hier, l + 1, λc; φ, chem, selfgrav, nsub = nc)
        end
    end
    dt_l = Float64(λ) * level_dx(hier, l)
    k2 = nothing
    gsolve(bc, kick) = _stream_solve_mg!(hier, l; source_coef = selfgrav.coef, rho_ext = get(selfgrav, :rho_ext, nothing),
                          rho_mean = get(selfgrav, :rho_mean, 0), use_dm = get(selfgrav, :use_dm, false),
                          ncycle = get(selfgrav, :ncycle, 4), nu1 = get(selfgrav, :nu1, 3), nu2 = get(selfgrav, :nu2, 3),
                          nub = get(selfgrav, :nub, 80), mgeps = get(selfgrav, :mgeps, 0), bc_phi = bc, kick)
    if selfgrav !== nothing
        gravk = get(selfgrav, :gravk, 0)
        (gravk > 1 && EVOLVE[] !== nothing) && error("EvolveLevel: the gravity-solve cadence gravk counts level steps (hier.nstep) and assumes equal substeps; it is undefined with variable steps")
        (gravk > 1 && get(selfgrav, :gravk_lmin, 6) <= l <= get(selfgrav, :gravk_lmax, 999)) &&
            _st_unsupported("the gravity-solve cadence (gravk)")
        (l >= max(1, get(selfgrav, :mg2_lmin, 3)) && get(selfgrav, :mg2, false)) && _st_unsupported("MG2")
        get(selfgrav, :mg, false) || _st_unsupported("the red-black level solve (selfgrav.mg = false)")
        _t = _tic(lev.be)
        if egrav
            _eg_take_pres!(ev0, l) || _eg_phi_solve!(hier, l, ev0, selfgrav, bcφ === nothing ? nothing : bcφ.a)     # (a) phi^n (zoom: the zoom level solve; DM: the D2 deposit first)
            tl0 = ev0.tl[l + 1]
            kf1 = _ezs_kfac() * _eg_kick(ev0, tl0, tl0 + 0.5 * dt_l, 0.5 * dt_l)
            _stream_kick!(hier, l, kf1; ukick = (ev0.grav.zoom === nothing || _EZS_CTL[] === :noframe) ? nothing : ev0.grav.zoom.dv(tl0, tl0 + 0.5 * dt_l))     # K1 with phi^n (+ the frame kick of the half step, after the pool kick)
            if egdm                                                                         # D3: K1 of the own particles (gather at x^n), drift over the whole step
                _dm_kick!(hier, ev0, l, bcφ === nothing ? nothing : bcφ.a, kf1; t0 = tl0, t1 = tl0 + 0.5 * dt_l)
                _dm_drift!(hier, ev0, l, tl0, tl0 + dt_l, dt_l)
            end
        else
            gsolve(bcφ === nothing ? nothing : bcφ.a, 0.5 * dt_l)
            k2 = 0.5 * dt_l
        end
        _toc(lev.be, :grav_solve, l, _t)
    end
    pgas = pf && !ss.gravity_only
    ringed = pf && selfgrav !== nothing && l >= 1
    if pgas; _st_pf_stash!(ss); end                           # start state (after K1)
    p0 = nothing
    if ringed
        _st_sync!(ss.eng)
        p0 = get(ss.shared, :pfphi0, nothing)
        (p0 === nothing || length(p0) != length(ss.host[:phi])) && (p0 === nothing || _st_host_free!(lev.be, p0); p0 = _st_host_alloc(lev.be, eltype(ss.host[:phi]), length(ss.host[:phi])); ss.shared[:pfphi0] = p0)
        copyto!(p0, ss.host[:phi])
    end
    if egrav                                                  # Amendment 6 (as in advance_level_w!)
        ev0.th[l + 1] = ev0.tl[l + 1] + 0.5 * dt_l
        _eg_ghost_kick!(ev0, l, ev0.th[l + 1], bcφ === nothing ? nothing : bcφ.a)
    end
    cdt = 0.0; chemk = nothing
    if chem !== nothing
        ck = get(chem, :chemk, 1)
        (ck > 1 && EVOLVE[] !== nothing) && error("EvolveLevel: the chemistry cadence chemk > 1 is undefined with variable steps")
        if ck <= 1 || hier.nstep[l + 1] % ck == ck - 1
            cdt = dt_l * max(ck, 1); chemk = chem
            CHEM_DT_TRACE[] === nothing || push!(CHEM_DT_TRACE[], (l, cdt))
        end
    end
    _t = _tic(lev.be)
    _st_hydro!(ss, hier, l, λ; k2, chem = chemk, cdt, nsub, th, cw)
    _toc(lev.be, :hydro, l, _t)
    if egrav
        # (d) phi^{n+1} from the advanced density, every streamed level (leaf included), ring at theta1; K2 follows the children
        _t = _tic(lev.be)
        ev0.grav.frozen || _eg_phi_solve!(hier, l, ev0, _eg_sg(ev0, ev0.tl[l + 1] + dt_l), bcφ === nothing ? nothing : bcφ.b)
        _toc(lev.be, :grav_solve, l, _t)
        egdm && _dm_kick!(hier, ev0, l, bcφ === nothing ? nothing : bcφ.b, _ezs_kfac() * _eg_kick(ev0, ev0.tl[l + 1] + 0.5 * dt_l, ev0.tl[l + 1] + dt_l, 0.5 * dt_l); t0 = ev0.tl[l + 1] + 0.5 * dt_l, t1 = ev0.tl[l + 1] + dt_l)       # K2 of the own particles at x^{n+1}
    end
    if pf
        (ringed && !egrav) && gsolve(bcφ === nothing ? nothing : bcφ.b, nothing)      # φ at the END of the step: the ring's second node
        pgas && _st_pf_arrange!(ss)
        egrav && _eg_ghost_kick!(ev0, l, ev0.th[l + 1], bcφ === nothing ? nothing : bcφ.b)
        if fresh_pghost() && pgas                              # M10: old state in R at θ0, new state in O at θ1, both with exchanged ghosts
            _st_fresh_exchange!(ss, hier, l, th[1], :R)
            _st_fresh_exchange!(ss, hier, l, th[2], :O)
        end
        ringed && _st_ring_begin!(ss, p0)
        egdm && _ws_enter!(hier, ev0, l, ev0.tl[l + 1], ev0.tl[l + 1] + dt_l)      # S3b-2b: the nested working set of the children (no-op without a working set)
        try
            if evo
                presolve = egrav ? (θ0 -> _eg_presolve!(hier, l + 1, ev0, ringed ? (a = _StRing(hier, l, θ0, ss),) : nothing)) : nothing
                _evolve_children!(hier, l, λ; presolve) do λc_, θ0, θ1, nsc, cwc
                    bc = ringed ? (a = _StRing(hier, l, θ0, ss), b = _StRing(hier, l, θ1, ss)) : nothing
                    advance_level_w!(hier, l + 1, λc_; φ, chem, selfgrav = egrav ? nothing : selfgrav, nsub = nsc, th = (θ0, θ1), bcφ = bc, cw = cwc)
                end
            else
                for k in 1:nc
                    θ0 = Float32((k - 1) / nc); θ1 = Float32(k / nc)
                    bc = ringed ? (a = _StRing(hier, l, θ0, ss), b = _StRing(hier, l, θ1, ss)) : nothing
                    advance_level_w!(hier, l + 1, λc; φ, chem, selfgrav, nsub = nc, th = (θ0, θ1), bcφ = bc)
                end
            end
        finally
            ringed && _st_ring_end!(ss)
            pgas && _st_pf_arrange!(ss; reverse = true)
        end
        egdm && _ws_leave!(hier, ev0, l)
    end
    if egrav                                                  # (e) K2 with phi^{n+1}, after the children and before restriction / reflux
        tl0 = ev0.tl[l + 1]
        _t = _tic(lev.be)
        _stream_kick!(hier, l, _ezs_kfac() * _eg_kick(ev0, tl0 + 0.5 * dt_l, tl0 + dt_l, 0.5 * dt_l); ukick = (ev0.grav.zoom === nothing || _EZS_CTL[] === :noframe) ? nothing : ev0.grav.zoom.dv(tl0 + 0.5 * dt_l, tl0 + dt_l))
        _toc(lev.be, :grav_solve, l, _t)
        ev0.gk[l + 1] = nothing
    end
    if haskids                                                # S7: stage D' — restriction + reflux of the children
        _t = _tic(lev.be); _stream_restrict_reflux!(hier, l, λ); _toc(lev.be, :restrict_reflux, l, _t)
    end
    egdm && _dm_reown!(hier, ev0, l, ev0.tl[l + 1] + dt_l)           # D1: end of the step: every level >= l has reached t_l + dt
    egrav && (ev0.tl[l + 1] += dt_l)
    hier.nstep[l + 1] += 1
    return nothing
end

# ── unconfigure: everything back on the device ──────────────────────────────────────────────────────────────────
"""
    stream_unconfigure!(hier, l)

Bring a streamed level back to device-resident pools (exact copy of the host state and the resident chunks), rebuild
its tables, and drop the chunk machinery.
"""
function stream_unconfigure!(hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]
    _isstreamed(lev) || return nothing
    (l + 2 <= length(hier.levels) && _isstreamed(hier.levels[l + 2])) &&
        error("stream_unconfigure!: unconfigure the streamed child level $(l+1) first")
    ss = _stream(lev); be = lev.be
    stream_sync!(hier)
    st = ss.stride; n_el = lev.cap * st
    pack = ss.shared[:pack]::Bool; B = lev.B
    nsl = ss.shared[:nslot]::Int                                  # host slots (seg: includes holes)
    function fromhost!(a, k)
        h = ss.host[k]
        if pack && _st_packed(k)
            hg = get(get(ss.shared, :hostg, Dict{Symbol,Any}()), k, nothing)
            hg === nothing || for (b0, r0, len) in _st_fruns(ss.shared[:fidx]::Vector{Int32}, 1, nsl)     # M11: the F frames first, the actives over them
                copyto!(a, b0 * st + 1, hg, (r0 - 1) * st + 1, len * st)
            end
            tmp = device_zeros(be, eltype(a), (nsl * B^3,)); copyto!(tmp, 1, h, 1, nsl * B^3)
            _st_pack!(be, tmp, a, nsl, B, lev.ng, lev.nd, st; unpack = true); finalize(tmp)
        else
            copyto!(a, 1, h, 1, nsl * st)
        end
        return a
    end
    for (k, ko) in zip(_ST_GAS, _ST_GASO)
        if ss.gravity_only
            k === :D && setfield!(lev, :D, device_zeros(be, eltype(lev.D), (n_el,)))
            continue
        end
        ET = eltype(lev.D)
        a = fromhost!(device_zeros(be, ET, (n_el,)), k)
        setfield!(lev, k, a)
        setfield!(lev, ko, haskey(ss.host, ko) ? fromhost!(device_zeros(be, ET, (n_el,)), ko) : device_zeros(be, ET, (n_el,)))
    end
    for q in 1:ss.nsp
        lev.sp[q] = fromhost!(device_zeros(be, UInt16, (n_el,)), _spk(q))
        lev.spo[q] = haskey(ss.host, _spok(q)) ? fromhost!(device_zeros(be, UInt16, (n_el,)), _spok(q)) : device_zeros(be, UInt16, (n_el,))
        lev.spr[q] = fromhost!(device_zeros(be, Float32, (n_el,)), _sprk(q))
    end
    lev.phi = fromhost!(device_zeros(be, Float32, (n_el,)), :phi)
    lev.rhs = device_zeros(be, Float32, (n_el,))
    lev.dm = fromhost!(device_zeros(be, Float32, (n_el,)), :dm)
    for ch in ss.chunks                                   # resident chunks: the device copy is the state
        ch.resident || continue
        off = (ch.s0 - 1) * st + 1; nn = ch.n * st
        for k in ss.hostkeys
            dst = k === :dm ? lev.dm : _st_arr(lev, k)
            copyto!(dst, off, _st_arr(ch.cl, k), 1, nn)
        end
    end
    KA.synchronize(be)
    delete!(lev.tabs, :stream); delete!(lev.tabs, :bsmg); delete!(lev.tabs, :deferred)
    if haskey(lev.tabs, :seg)                              # layout (a): the level is resident again with holes: they become the free list
        delete!(lev.tabs, :seg)
        lv = Set(lev.live); lev.freelist = Int32[s for s in Int32(lev.cap):-1:Int32(1) if !(s in lv)]
    end
    build_level_tables!(hier, l)
    return nothing
end

"""
    stream_map!(f, hier, l, loads, stores)

Run `f(cl, s0)` on every chunk of the streamed level `l` (`cl` = the chunk Level with the `loads` classes on the device,
`s0` = the chunk's first global slot) and write the `stores` classes back — e.g. to initialise a level that was born
pool-less (`defer_pools`).  Refreshes the face buffers and invalidates the cached max signal.
"""
function stream_map!(f, hier::AMRHierarchy, l::Int, loads, stores)
    lev = hier.levels[l + 1]; ss = _stream(lev)
    _st_pass!(ss, collect(Symbol, loads), collect(Symbol, stores); tag = :st_map) do ch, cl
        f(cl, ch.s0)
    end
    _st_export_all!(ss, hier)
    return nothing
end

"Copy of the host state of field `k` of a streamed level (tests/diagnostics): packed classes as B³ actives per block."
function stream_field(hier::AMRHierarchy, l::Int, k::Symbol)
    lev = hier.levels[l + 1]; ss = _stream(lev); stream_sync!(hier)
    h = copy(ss.host[k])
    for ch in ss.chunks
        ch.resident || continue
        a = _st_arr(ch.cl, k); B = lev.B
        if ss.shared[:pack]::Bool && _st_packed(k)
            tmp = device_zeros(lev.be, eltype(a), (ch.n * B^3,))
            _st_pack!(lev.be, tmp, a, ch.n, B, lev.ng, lev.nd, ss.stride; unpack = false)
            copyto!(h, (ch.s0 - 1) * B^3 + 1, Array(tmp), 1, ch.n * B^3)
        else
            copyto!(h, (ch.s0 - 1) * ss.stride + 1, Array(a), 1, ch.n * ss.stride)
        end
    end
    return h
end

"""
    hostpool(hier, lev, k) -> Array

Host copy of pool `k` (:D :S1 :S2 :S3 :Tau :Ge :phi :dm, :sp1.., frame layout, ghosts zero) of a level: `Array(pool)` for a resident
level, the pinned host store (unpacked, residency-aware) for a streamed one.  The accessor for diagnostics and checkpoints
(gaszoom-stream G4); a full-level copy, so call it per diagnostic, not per step.
"""
function hostpool(hier::AMRHierarchy, lev::Level, k::Symbol)
    _isstreamed(lev) || return Array(_st_arr(lev, k))
    ss = _stream(lev); h = stream_field(hier, lev.l, k)
    (ss.shared[:pack]::Bool && _st_packed(k)) || return h
    nb = ss.shared[:nslot]::Int; B = lev.B; out = zeros(eltype(h), nb * ss.stride)       # (slot space: a seg level carries holes)
    Threads.@threads :static for i in 1:nb
        _st_pk2frame!(out, i, h, i, B, lev.ng, lev.nd, ss.stride)
    end
    return out
end

"The pool `k` of a level for the diagnostics: the device array, or the SYMBOL `k` for a streamed level (the caller reads `hostpool`)."
poolref(hier::AMRHierarchy, lev::Level, k::Symbol) = _isstreamed(lev) ? k : _st_arr(lev, k)
"True for an array living on the device backend (not a plain host `Array`)."
is_device_array(a) = !(a isa Array)
"Device array of pool `k` of a level: the pool itself, or (streamed level) an uploaded copy of its host store (transient full-level allocation: diagnostics only)."
devpool(hier::AMRHierarchy, lev::Level, k::Symbol) = _isstreamed(lev) ? to_device(lev.be, hostpool(hier, lev, k), eltype(_st_arr(_stream(lev).chunks[1].cl, k))) : _st_arr(lev, k)

# ── S4: residency policy ────────────────────────────────────────────────────────────────────────────────────────
"""
    stream_plan(hier; budget, chunk_bytes = 1 GiB, K = 3, touches = :wcycle, mgvec = 4) -> NamedTuple

Choose the device-resident set by touches per byte (level l is touched 2^l times per root step under the strict 2:1
W-cycle, once under a global KDK: `touches = :global`) within `budget` device bytes.  S3 streams only LEAF levels
with a resident parent, so the plan streams the finest level iff the hierarchy does not fit, and keeps as many of its
chunks resident as the remaining budget allows (fractional residency at chunk granularity).  `mgvec` = compact MG
work vectors of the streamed level (stationary V-cycle + the saved entry defect = 4).  The ranking of ALL levels is
reported (`rank`) so S6's cost model can see what an unconstrained plan would do.
"""
function stream_plan(hier::AMRHierarchy; budget::Real, chunk_bytes::Real = 2.0^30, K::Int = 3, touches::Symbol = :wcycle,
                     mgvec::Int = 4, reserve::Real = 1.5 * 2.0^30, warn::Bool = true)
    L = length(hier.levels) - 1
    lv = [(l = l, bytes = _st_device_bytes(hier.levels[l + 1]), blocks = length(hier.levels[l + 1].live),
           touches = touches === :wcycle ? 2.0^l : 1.0) for l in 0:L if !isempty(hier.levels[l + 1].live)]
    rank = sort(lv; by = x -> -x.touches / max(x.bytes, 1.0))
    total = sum(x.bytes for x in lv) + reserve
    # MG work vectors: shared by all levels, sized by the largest level (compact B³ per block, f32)
    B3 = hier.B^3
    mgv(nb) = 4.0 * nb * B3 * mgvec * (1 + 0.2)          # + the coarse MG levels (≲ 1/8 per level, 6 vectors)
    nbmax = maximum(x.blocks for x in lv)
    if total + mgv(nbmax) <= budget
        return (; streamed = nothing, rank, budget, total, fits = true)
    end
    lf = lv[end]; lev = hier.levels[lf.l + 1]
    lf.l >= 1 || error("stream_plan: the hierarchy does not fit and level 0 cannot stream")
    perblk = _st_set_bytes_per_block(lev)
    cb = max(1, floor(Int, chunk_bytes / perblk))
    nch = cld(lf.blocks, cb)
    rest = sum(x.bytes for x in lv[1:end-1]; init = 0.0)
    nbo = maximum((x.blocks for x in lv[1:end-1]); init = 0)
    fixed = rest + reserve + mgv(max(nbo, lf.blocks)) + K * cb * perblk + 0.05 * lf.bytes   # + tables/face buffers
    nres = clamp(floor(Int, (budget - fixed) / (cb * perblk)), 0, nch)
    (warn && fixed > budget) && @warn "stream_plan: the resident set alone ($(round(fixed / 2^30; digits = 1)) GiB) exceeds the budget"
    host = _st_host_bytes(lev)
    return (; streamed = lf.l, chunk_blocks = cb, nchunks = nch, nresident = nres, K, rank, budget, total, fits = false,
            device_fixed = fixed, set_bytes = cb * perblk, host_bytes = host,
            pcie_per_root = nothing)
end

"""
    stream_apply!(hier, plan) -> StreamLevel or nothing

Configure the level `plan.streamed` (from `stream_plan`); `nothing` when everything fits (the executor is bypassed:
zero overhead).
"""
function stream_apply!(hier::AMRHierarchy, plan)
    plan.streamed === nothing && return nothing
    return stream_level!(hier, plan.streamed; chunk_blocks = plan.chunk_blocks, K = plan.K, nresident = plan.nresident,
                         plan)
end

# device bytes held by the streaming machinery of a level, by category (gaszoom-stream memory work)
function _st_devbytes(x, seen = Base.IdSet{Any}())
    x in seen && return 0
    if x isa Array && !isbitstype(eltype(x))                       # a host container of device things (Vector{Any}, Vector{Dict}, ...): recurse
        return sum((_st_devbytes(y, seen) for y in x); init = 0)
    elseif x isa AbstractArray && !(x isa Array{<:Any,0}) && !(eltype(x) <: AbstractArray) && !(eltype(x) <: Tuple)
        push!(seen, x); return length(x) * sizeof(eltype(x))
    elseif x isa RectJobTable
        return _st_devbytes(x.jobs, seen) + _st_devbytes(x.cellstart, seen)
    elseif x isa Tuple || x isa NamedTuple
        return sum((_st_devbytes(y, seen) for y in x); init = 0)
    elseif x isa AbstractDict
        return sum((_st_devbytes(y, seen) for y in values(x)); init = 0)
    elseif x isa AbstractVector
        return sum((_st_devbytes(y, seen) for y in x); init = 0)
    end
    return 0
end
"Explicitly free (finalize) the device arrays of an array / table / tuple / dict / vector tree (never the host `Array`s, never levels or streams)."
function _st_free_dev!(x, seen = Base.IdSet{Any}())
    x in seen && return nothing
    if x isa AbstractArray && !(x isa Array)
        push!(seen, x); (!(x isa SubArray)) && finalize(x)
    elseif x isa RectJobTable
        _st_free_dev!(x.jobs, seen); _st_free_dev!(x.cellstart, seen)
    elseif x isa Tuple || x isa NamedTuple
        for y in x; _st_free_dev!(y, seen); end
    elseif x isa AbstractDict
        for y in values(x); _st_free_dev!(y, seen); end
    elseif x isa Vector && !(eltype(x) <: Number)
        push!(seen, x); for y in x; _st_free_dev!(y, seen); end
    end
    return nothing
end
"""
    device_bytes_tree(x, seen = IdSet()) -> Int

Device bytes reachable from `x` through fields, containers and closure captures (each array counted once per `seen`): the audit that finds what the per-level inventory does not see.
"""
function device_bytes_tree(x, seen = Base.IdSet{Any}(), depth::Int = 0)
    depth > 40 && return 0
    (x isa Number || x isa Symbol || x isa AbstractString || x isa Type || x isa Module || x isa Function && sizeof(x) == 0 || x === nothing || x isa Ptr) && return 0
    if x isa AbstractArray
        x in seen && return 0
        push!(seen, x)
        if x isa Array
            isbitstype(eltype(x)) && return 0
            return sum((device_bytes_tree(y, seen, depth + 1) for y in x); init = 0)
        end
        return parent(x) === x ? length(x) * sizeof(eltype(x)) : device_bytes_tree(parent(x), seen, depth + 1)
    end
    ismutable(x) && (x in seen ? (return 0) : push!(seen, x))
    x isa AbstractDict && return sum((device_bytes_tree(y, seen, depth + 1) for y in values(x)); init = 0)
    (x isa Tuple || x isa NamedTuple) && return sum((device_bytes_tree(y, seen, depth + 1) for y in x); init = 0)
    isstructtype(typeof(x)) || return 0
    t = 0
    for f in fieldnames(typeof(x))
        isdefined(x, f) || continue
        t += device_bytes_tree(getfield(x, f), seen, depth + 1)
    end
    return t
end
"Device bytes per key of `lev.tabs` and per field of the StreamLevel (the finer audit of one streamed level), largest first."
function stream_level_audit(lev::Level)
    rows = Tuple{String,Int}[]
    for (k, v) in lev.tabs
        k === :stream && continue
        push!(rows, ("tabs[:$k]", device_bytes_tree(v)))
    end
    if _isstreamed(lev)
        ss = _stream(lev)
        push!(rows, ("ss.fb", device_bytes_tree(ss.fb)))
        for (k, v) in ss.shared; k in (:pss, :lev) || push!(rows, ("ss.shared[:$k]", device_bytes_tree(v))); end
        push!(rows, ("chunks (tables, chunk Levels)", device_bytes_tree(ss.chunks)))
    end
    return sort(rows; by = r -> -r[2])
end
"Named audit lines `(name, bytes)` of the device state of a GasZoom run: each hierarchy level, the HybridZoom, tier refinement, streamed machinery, global scratch."
function stream_mem_audit(hier::AMRHierarchy, extra = ())
    seen = Base.IdSet{Any}(); rows = Tuple{String,Int}[]
    for (l, lev) in enumerate(hier.levels)
        push!(rows, ("level $(l - 1) pools+tabs", device_bytes_tree(lev, seen)))
    end
    for (name, x) in extra; push!(rows, (name, device_bytes_tree(x, seen))); end
    push!(rows, ("global: MG scratch", device_bytes_tree((get(_BSMG_SCRATCH, hier.be, Any[]), get(_BSMG_COARSE, hier.be, Any[])), seen)))
    push!(rows, ("global: shared scratch", device_bytes_tree(collect(values(_SHARED_SCRATCH)), seen)))
    push!(rows, ("global: shared slim O", device_bytes_tree(get(_SHARED_O, hier.be, nothing), seen)))
    push!(rows, ("global: slot pools", device_bytes_tree(collect(values(_SLOTPOOLS)), seen)))
    push!(rows, ("global: max-signal / misc buffers", device_bytes_tree(collect(values(_MXBUF)), seen)))
    return rows
end

"""
    stream_global_inventory(be) -> NamedTuple

Device bytes held OUTSIDE the per-level machinery: block-sparse MG work vectors, shared scratch (chem, Γ), the shared slim O set, the shared slot-set pool.
"""
function stream_global_inventory(be)
    seen = Base.IdSet{Any}()
    mg = _st_devbytes(get(_BSMG_SCRATCH, be, Any[]), seen) + _st_devbytes(get(_BSMG_COARSE, be, Any[]), seen)      # fine work vectors + (M13) shared coarse MG vectors
    sc = _st_devbytes(collect(values(_SHARED_SCRATCH)), seen)
    so = (o = get(_SHARED_O, be, nothing); o === nothing ? 0 : _st_devbytes((o.gas, o.sp), seen))
    pool = sum((_st_devbytes((p.sets, p.oshared), seen) for (k, p) in _SLOTPOOLS if k[1] === be); init = 0)
    return (; mg_scratch = mg, shared_scratch = sc, shared_O = so, slot_pool = pool)
end

"Device bytes of a streamed level's machinery: (slot sets, face buffers, chunk tables, chunk Level tabs, shared scratch)."
function stream_device_inventory(lev::Level)
    ss = _stream(lev); seen = Base.IdSet{Any}()
    w7(k) = (n = String(k); startswith(n, "mt_") || startswith(n, "fbs_"))
    sets = sum((_st_devbytes(Dict(k => v for (k, v) in set if !w7(k)), seen) for set in ss.sets); init = 0)
    w7b = stream_w7_inventory(lev)
    fb = _st_devbytes(ss.fb, seen)
    ctab = sum((_st_devbytes((ch.nbr, ch.ximp, ch.xexp, ch.xseed, ch.cfidx), seen) for ch in ss.chunks); init = 0)
    ltab = sum((_st_devbytes(ch.cl.tabs, seen) + _st_devbytes((ch.cl.Dsc, ch.cl.Ssc, ch.cl.Esc, ch.cl.Gsc, ch.cl.live_d), seen) for ch in ss.chunks); init = 0)
    shared = _st_devbytes(ss.shared, seen) + _st_devbytes(lev.tabs, seen)
    return (; sets, fb, chunk_tables = ctab, chunk_level = ltab, shared_and_level = shared, meta_slots = w7b.meta_slots, fb_stage = w7b.fb_stage)
end

function _stream_report(io, hier::AMRHierarchy)
    GB = 1 / 2^30
    for lev in hier.levels
        _isstreamed(lev) || continue
        ss = _stream(lev)
        nres = count(c -> c.resident, ss.chunks)
        hb = sum(length(h) * sizeof(eltype(h)) for h in values(ss.host))
        sb = isempty(ss.sets) ? 0 : sum(length(a) * sizeof(eltype(a)) for a in values(ss.sets[1]))
        @printf(io, "  stream L%d: %d blocks in %d chunks of ≤ %d (%d resident), K = %d slot sets × %.2f GiB, host pinned %.2f GiB, face buffers %d cells\n",
                ss.l, ss.nb, length(ss.chunks), ss.cb, nres, length(ss.sets), sb * GB, hb * GB, ss.nx)
        inv = stream_device_inventory(lev)
        @printf(io, "  stream L%d: device GiB  slot sets %.2f  face buffers %.2f  chunk job tables %.2f  chunk Level tabs %.2f  shared+level tabs %.2f\n", ss.l,
                inv.sets * GB, inv.fb * GB, inv.chunk_tables * GB, inv.chunk_level * GB, inv.shared_and_level * GB)
        if ss.l == minimum(l.l for l in hier.levels if _isstreamed(l))
            gi = stream_global_inventory(lev.be)
            @printf(io, "  stream (global): device GiB  MG work vectors %.2f  shared scratch %.2f  shared slim O %.2f  shared slot pool %.2f\n",
                    gi.mg_scratch * GB, gi.shared_scratch * GB, gi.shared_O * GB, gi.slot_pool * GB)
        end
        @printf(io, "  stream L%d: transferred H2D %.2f GB (%d copies), D2H %.2f GB (%d copies), %d passes\n", ss.l,
                ss.stats[:h2d] / 1e9, Int(ss.stats[:h2d_n]), ss.stats[:d2h] / 1e9, Int(ss.stats[:d2h_n]), Int(ss.stats[:passes]))
        if ss.plan !== nothing && hasproperty(ss.plan, :rank)
            print(io, "  plan (touches/GiB): ")
            for x in ss.plan.rank
                @printf(io, "L%d %.3g  ", x.l, x.touches / max(x.bytes * GB, 1e-9))
            end
            @printf(io, "| budget %.1f GiB, resident fixed %.1f GiB\n", ss.plan.budget * GB, ss.plan.device_fixed * GB)
        end
        _model_report(io, hier; measured = get(ss.stats, :measured, nothing))
    end
    return nothing
end

"""
    stream_profile_report(hier; io = stdout, bw_h2d = 22e9, bw_d2h = 22e9)

M17: cost profile of the streamed levels since the last `stream_reset_stats!` + `reset_timers!` (use with `GAS_TIMERS=1`, which makes the phase timers sync-accurate): per
streamed level and pass tag the number of passes, the sync-accurate wall time, the bytes moved H2D / D2H, the number of copies of the level and the transfer time the bytes
alone would need at `bw_*` (pinned PCIe): `t_xfer` ≤ `t` always; `t - t_xfer` is the compute + host + wait residue of the pass (a pass whose `t` ≈ `t_xfer` is transfer-bound).
"""
function stream_profile_report(hier::AMRHierarchy; io::IO = stdout, bw_h2d::Real = 22e9, bw_d2h::Real = 22e9)
    @printf(io, "STREAMPROF  L  blocks tag               passes   t[s]  t_xfer[s]  H2D[GB]  D2H[GB]  win[GB]\n")
    th = 0.0; td = 0.0; tt = 0.0; tx = 0.0
    for lev in hier.levels
        _isstreamed(lev) || continue
        ss = _stream(lev); l = ss.l
        tags = sort!(unique(Symbol[Symbol(chop(String(k); tail = 2)) for k in keys(ss.stats) if endswith(String(k), "_n") && k !== :h2d_n && k !== :d2h_n]))
        for tg in tags
            n = get(ss.stats, Symbol(tg, :_n), 0.0); n > 0 || continue
            h = get(ss.stats, Symbol(tg, :_h2d), 0.0); d = get(ss.stats, Symbol(tg, :_d2h), 0.0)
            t = get(_TIMERS, (tg, l), 0.0); txf = h / bw_h2d + d / bw_d2h
            @printf(io, "STREAMPROF %2d %7d %-18s %6d %7.2f %9.2f %8.2f %8.2f %8.2f\n", l, ss.nb, tg, n, t, txf, h / 1e9, d / 1e9, get(ss.stats, Symbol(tg, :_win), 0.0) / 1e9)
            th += h; td += d; tt += t; tx += txf
        end
        @printf(io, "STREAMPROF %2d %7d TOTAL(stats)        %6d  copies H2D %d D2H %d, H2D %.2f GB D2H %.2f GB | K %d chunks %d | main-thread issue: h2d %.1f s, kernels %.1f s, d2h+pack %.1f s\n", l, ss.nb, Int(ss.stats[:passes]), Int(ss.stats[:h2d_n]), Int(ss.stats[:d2h_n]),
                ss.stats[:h2d] / 1e9, ss.stats[:d2h] / 1e9, length(ss.sets), length(ss.chunks), get(ss.stats, :host_h2d, 0.0), get(ss.stats, :host_f, 0.0), get(ss.stats, :host_d2h, 0.0))
    end
    @printf(io, "STREAMPROF main-thread sections [s]: win stage-wait %.1f, win gather %.1f, win issue %.1f, hm upload %.1f, own loads %.1f, gframe loads %.1f, fb imports %.1f, comp_begin+bind %.1f | gather: sync %.1f s (%d windows), prefetch-wait %.1f s (%d windows, worker time %.1f s), window bytes %.0f GB\n", XPH[1:8]..., XPH[9], Int(XPH[12]), XPH[10], Int(XPH[11]), XPH[13], XPH[14] / 1e9)
    fill!(XPH, 0.0)
    for (nm, X) in (("H2D", XCAT_H), ("D2H", XCAT_D))
        @printf(io, "STREAMPROF xfer-by-category %s:", nm)
        for (i, c) in enumerate(XCAT_NAMES); @printf(io, "  %s %.2fM calls %.0f GB %.1f s", c, X[i, 1] / 1e6, X[i, 2] / 1e9, X[i, 3]); end
        println(io); fill!(X, 0.0)
    end
    @printf(io, "STREAMPROF all tagged passes: t %.1f s, transfer-bound minimum %.1f s, H2D %.1f GB, D2H %.1f GB\n", tt, tx, th / 1e9, td / 1e9)
    return nothing
end

"Reset the transfer counters of every streamed level."
stream_reset_stats!(hier::AMRHierarchy) =
    (for lev in hier.levels; _isstreamed(lev) && (s = _stream(lev).stats; for k in keys(s); s[k] = 0; end); end; nothing)
"Transfer counters summed over the streamed levels: (h2d, d2h) bytes, copies, passes."
function stream_stats(hier::AMRHierarchy)
    h = 0.0; d = 0.0; p = 0.0
    for lev in hier.levels
        _isstreamed(lev) || continue
        s = _stream(lev).stats; h += s[:h2d]; d += s[:d2h]; p += s[:passes]
    end
    return (; h2d = h, d2h = d, passes = p)
end
