# particle_stream_grid.jl — ADR-0009 S8: streamed particles TOGETHER with streamed grid levels.
#
# With streamed particles (`enable_particle_stream!` / `HybridZoom(...; pstream)`) the particle SoA lives in pinned host
# memory and is processed in tiles; a streamed grid level lives in pinned host memory and is processed in chunks.  A
# deposit into (or a gather from) a streamed level needs, for every grid chunk, the particles inside that chunk while the
# chunk is on the device.  This file makes a chunk's particles ONE contiguous range of the host store:
#
#   * KEYS.  Every particle gets the Morton code of its block-lattice coordinate at the deepest streamed level Lk
#     (kb = trunc(x·N_Lk) ÷ B, the deposit kernel's own arithmetic, so a particle's key and the kernel's owner block agree
#     bit for bit at every level l ≤ Lk: fl(x·N_l) = fl(x·N_Lk)/2^(Lk−l) exactly).  A level-l block is an aligned cube of
#     the Lk block lattice, i.e. ONE interval of key space, and a chunk (a Morton-contiguous slot range after
#     `compact_level!`, `_morton` = the same interleave) is one interval [klo, khi).
#   * BUCKETS.  The union of all chunk bounds of all streamed levels, sorted, cuts key space into buckets; the store is
#     COUNTING-sorted by bucket on the host (threads, static partitions: each thread histograms / scatters its own
#     contiguous slice, so first-touched pages stay with their thread), every class permuted in place (the pinned arrays
#     stay the same objects).  `cum` gives each chunk its slot range.  `ids` keeps slot → original index; every host
#     reader returns the original order; setup calls that take original-order inputs un-sort first.
#   * MIGRATION.  Particles move.  Pass A (after the drift) compares every particle's bucket with its slot's home bucket
#     and appends the MISPLACED ones (slot, position, mass) to a device-resident OVERFLOW list; every chunk of every
#     streamed level processes its range AND the overflow list (the lookup of the chunk's own blocks rejects everything
#     else; an overflow particle whose home slot lies in the chunk's own range — possible on a coarser level, whose chunks span
#     several buckets — deposits zero mass through the list, so no particle is counted twice).  When the
#     overflow exceeds its capacity, or the chunk layout changes (regrid, re-stream), the store is re-sorted.
#   * GATHER.  Streamed levels gather fine → coarse (each first gathers, inside its tiles, the resident levels finer than itself)
#     into the host store's accelerations with a per-particle UInt32 STAMP (= the evaluation counter) marking the
#     particles a streamed level claimed; the overflow's results are scattered into their tiles in pass B; pass B gathers
#     the resident levels for the unclaimed particles only (the reference's `done` mask, pre-marked).
#
# Deposits are atomic CIC sums in another order than the device-resident reference: equal within the atomic run-to-run
# spread.  The softened tier sub-points gather from the resident levels only (they must not lie in a streamed level:
# checked at every sort).

const _PSGRID = IdDict{Any,Any}()          # PStream -> PSGrid
const _PSGHOST = IdDict{Any,Any}()         # PStream -> the softened tier groups' members (ORIGINAL indices)

mutable struct PSGSort
    bounds :: Vector{UInt64}               # the layout the store is sorted for (empty: unsorted)
    cum    :: Vector{Int}                  # cum[j + 1] = particles with bucket < j, j = 0 … m + 1
    Lk     :: Int                          # M7: the key level of that layout (an incremental re-sort needs the same key space)
end

mutable struct PSGrid
    Lk     :: Int
    B      :: Int
    N      :: Float32                      # nbase · 2^Lk
    bounds :: Vector{UInt64}
    bounds_d :: Any
    lay    :: Dict{Tuple{Int,Int},Tuple{Int,Int}}    # (l, chunk) -> bucket bound indices (ilo, ihi): buckets ilo … ihi − 1
    cid_d  :: Any                          # device Int32 (m + 1) × nlev: the chunk of every bucket on every streamed level (0 = none)
    nlev   :: Int
    sorts  :: IdDict{Any,PSGSort}
    cum_d  :: Any                          # device copy of the main store's cum (Int64)
    ids    :: Union{Nothing,Vector{<:Integer}} # main store: slot -> original index
    inv    :: Union{Nothing,Vector{<:Integer}} # original -> slot
    ovf    :: Dict{Symbol,Any}
    cap    :: Int
    novf   :: Int
    ovf_ok :: Bool
    ovfm   :: Dict{Symbol,Any}             # overflow mass classes other than :mass (host-gathered on demand)
    stamp  :: UInt32
    dbuf   :: Any                          # tile-size UInt8 scratch (the gather's done mask)
    soft_in :: Bool                        # softened-tier particles inside a streamed level (sub-point gather through grid passes)
    stats  :: Dict{Symbol,Float64}
    okeys  :: Vector{UInt64}               # M7: the overflow list is KEY-SORTED (block-lattice Morton key at Lk); the sorted keys (host), so a chunk reads only its sub-range
end

_psg(ps) = get(_PSGRID, ps, nothing)

# ── keys ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
@inline function _psg_key(px::Float32, py::Float32, pz::Float32, N::Float32, B::Int32)
    cx = unsafe_trunc(Int32, px * N) ÷ B; cy = unsafe_trunc(Int32, py * N) ÷ B; cz = unsafe_trunc(Int32, pz * N) ÷ B
    return _morton3(UInt64(cx), UInt64(cy), UInt64(cz))
end
# number of v[1 … n] ≤ x (v ascending): searchsortedlast
@inline function _psg_ssl(v, n::Int32, x)
    lo = Int32(0); hi = n
    @inbounds while lo < hi
        mid = (lo + hi + Int32(1)) >> 0x01
        if v[mid] <= x
            lo = mid
        else
            hi = mid - Int32(1)
        end
    end
    return lo
end

# the streamed levels a particle pass couples to (≤ particle_lmax), and the block-lattice key level
function _psg_streamed_levels(hier::AMRHierarchy)
    lmaxp = min(length(hier.levels) - 1, _plmax_f32(hier))
    return [l for l in 1:lmaxp if _isstreamed(hier.levels[l + 1]) && !isempty(hier.levels[l + 1].live)]
end

"Recompute the chunk layout of the streamed levels; returns true when it changed."
function _psg_layout!(g::PSGrid, hier::AMRHierarchy)
    sl = _psg_streamed_levels(hier)
    isempty(sl) && return false
    Lk = maximum(sl); B = hier.B
    ent = Tuple{Int,Int,UInt64,UInt64}[]
    for l in sl
        lev = hier.levels[l + 1]; ss = _stream(lev); sh = Lk - l
        bk(o) = _morton3(UInt64(o[1] ÷ UInt128(B)) << sh, UInt64(o[2] ÷ UInt128(B)) << sh, UInt64(o[3] ÷ UInt128(B)) << sh)
        for ch in ss.chunks
            klo = bk(lev.meta[ch.sfirst].origin); khi = bk(lev.meta[ch.slast].origin) + (UInt64(1) << (3 * sh))
            push!(ent, (l, ch.c, klo, khi))
        end
    end
    bnd = sort!(unique!(vcat([e[3] for e in ent], [e[4] for e in ent])))
    (Lk == g.Lk && bnd == g.bounds) && return false
    g.Lk = Lk; g.B = B; g.N = Float32(hier.nbase[1] * exp2(Lk))
    g.bounds = bnd; g.bounds_d = to_device(hier.be, bnd, UInt64)
    empty!(g.lay)
    m = length(bnd); cid = zeros(Int32, m + 1, length(sl))
    for (l, c, klo, khi) in ent
        ilo, ihi = searchsortedfirst(bnd, klo), searchsortedfirst(bnd, khi)
        g.lay[(l, c)] = (ilo, ihi)
        cid[(ilo:ihi-1) .+ 1, findfirst(==(l), sl)] .= Int32(c)          # bucket b ↦ row b + 1
    end
    g.cid_d = to_device(hier.be, vec(cid), Int32); g.nlev = length(sl)
    return true
end

"The slot range of chunk `c` of streamed level `l` in store `st` (sorted for the current layout)."
function _psg_range(g::PSGrid, st::PStore, l::Int, c::Int)
    srt = g.sorts[st]
    ilo, ihi = g.lay[(l, c)]
    return (srt.cum[ilo + 1] + 1):srt.cum[ihi + 1]
end

# ── the S8 state of a particle stream ────────────────────────────────────────────────────────────────────────────────
function _psg_get!(ps::PStream, hier::AMRHierarchy)
    g = _psg(ps)
    g === nothing || return g
    any(k -> startswith(String(k), "selm_"), keys(get(_PSVIRT, ps, Dict{Symbol,Any}()))) &&
        error("S8 streamed grid levels need the legacy particle store (BAM_PLEAN=0): lean static selections use the main store's frozen positions")
    be = ps.be; n = ps.main.n
    cap = parse(Int, get(ENV, "BAM_PSG_OVF", string(clamp(n ÷ 40, 1 << 12, 1 << 25))))
    ovf = Dict{Symbol,Any}(:cnt => device_zeros(be, Int32, (1,)), :idx => device_zeros(be, Int32, (cap,)),
                           :done => device_zeros(be, UInt8, (cap,)), :gst => device_zeros(be, UInt32, (cap,)))
    for k in (:px, :py, :pz, :mass, :mtmp, :ax, :ay, :az); ovf[k] = device_zeros(be, Float32, (cap,)); end
    ovf[:key] = device_zeros(be, UInt64, (cap,))
    haskey(ps.main.host, :gst) || (ps.main.host[:gst] = _st_host_alloc(be, UInt32, n))
    g = PSGrid(-1, hier.B, 0.0f0, UInt64[], nothing, Dict{Tuple{Int,Int},Tuple{Int,Int}}(), nothing, 0, IdDict{Any,PSGSort}(), nothing,
               nothing, nothing, ovf, cap, 0, false, Dict{Symbol,Any}(), UInt32(0), device_zeros(be, UInt8, (ps.tile,)), false,
               Dict{Symbol,Float64}(:sorts => 0, :sort_s => 0, :sorted => 0, :ovf_max => 0, :refresh => 0), UInt64[])
    _PSGRID[ps] = g
    return g
end

_psg_sorted(g::PSGrid, st::PStore) = (s = get(g.sorts, st, nothing); s !== nothing && s.bounds == g.bounds)

# ── the host counting sort ───────────────────────────────────────────────────────────────────────────────────────────
function _psg_tcopy!(dst, src; nt::Int = Threads.nthreads())
    n = length(dst); ch = cld(max(n, 1), nt)
    Threads.@threads :static for t in 1:nt
        lo = (t - 1) * ch + 1; hi = min(n, t * ch)
        lo <= hi && copyto!(dst, lo, src, lo, hi - lo + 1)
    end
    return dst
end
function _psg_scatter!(tmp::Vector{T}, h::Vector{T}, dest::Vector{<:Integer}, n::Int; nt::Int = Threads.nthreads()) where {T}
    ch = cld(max(n, 1), nt)
    Threads.@threads :static for t in 1:nt
        lo = (t - 1) * ch + 1; hi = min(n, t * ch)
        @inbounds for i in lo:hi; tmp[dest[i]] = h[i]; end
    end
    return tmp
end
# buckets of every particle (threaded, static slices) + per-thread histograms
function _psg_buckets!(bk::Vector{Int32}, hist::Matrix{Int}, px::Vector{Float32}, py::Vector{Float32}, pz::Vector{Float32},
                       bnd::Vector{UInt64}, N::Float32, B::Int32, n::Int, nt::Int)
    ch = cld(max(n, 1), nt)
    Threads.@threads :static for t in 1:nt
        lo = (t - 1) * ch + 1; hi = min(n, t * ch)
        @inbounds for i in lo:hi
            b = searchsortedlast(bnd, _psg_key(px[i], py[i], pz[i], N, B))
            bk[i] = Int32(b); hist[b + 1, t] += 1
        end
    end
    return nothing
end
function _psg_dest!(dest::Vector{I}, bk::Vector{Int32}, start::Matrix{Int}, n::Int, nt::Int) where {I<:Integer}
    ch = cld(max(n, 1), nt)
    Threads.@threads :static for t in 1:nt
        lo = (t - 1) * ch + 1; hi = min(n, t * ch)
        pos = start[:, t]
        @inbounds for i in lo:hi
            b = bk[i] + 1; pos[b] += 1; dest[i] = I(pos[b])
        end
    end
    return nothing
end

# M7: the bucket of every particle computed on the DEVICE (the host `_psg_buckets!` over 1.36e9 particles with 8 threads was ~8 s of every
# sort): positions stream through the particle pass, the Int32 buckets come back into a temporary pinned class.  Same arithmetic as the host
# (`_psg_key` + the number of bounds ≤ key), so the same buckets bit for bit.
const _PSG_GPUBK_REF = Ref{Union{Nothing,Bool}}(nothing)
_psg_gpubk_on() = (v = _PSG_GPUBK_REF[]; v === nothing ? get(ENV, "BAM_PSG_GPUBK", "1") == "1" : v)
@kernel function _psg_bucket_k!(bk, @Const(px), @Const(py), @Const(pz), @Const(bnd), nbd::Int32, N::Float32, B::Int32)
    p = @index(Global)
    @inbounds bk[p] = _psg_ssl(bnd, nbd, _psg_key(px[p], py[p], pz[p], N, B))
end
const _PSG_BK = Ref{Any}(nothing)            # the pinned Int32 bucket buffer, kept between sorts (5.4 GB at L29)
function _psg_buckets_gpu!(ps::PStream, st::PStore, g::PSGrid, n::Int)
    (_PSG_BK[] === nothing || length(_PSG_BK[]) < n) && (_PSG_BK[] = nothing; GC.gc(false); _PSG_BK[] = _st_host_alloc(ps.be, Int32, n))
    bk = _PSG_BK[]
    st.host[:bk] = bk
    try
        _ps_pass!(ps, st, [:px, :py, :pz], [:bk]; tag = :psg_bucket) do t, r, k
            _psg_bucket_k!(ps.be)(t[:bk], t[:px], t[:py], t[:pz], g.bounds_d, Int32(length(g.bounds)), g.N, Int32(g.B); ndrange = length(r))
        end
        _ps_sync!(ps)
    finally
        delete!(st.host, :bk)
    end
    return bk
end
function _psg_hist!(hist::Matrix{Int}, bk::Vector{Int32}, n::Int, nt::Int)
    ch = cld(max(n, 1), nt)
    Threads.@threads :static for t in 1:nt
        lo = (t - 1) * ch + 1; hi = min(n, t * ch)
        @inbounds for i in lo:hi; hist[Int(bk[i]) + 1, t] += 1; end
    end
    return nothing
end
# indices i with dest[i] ≠ i (threaded, ascending); `nothing` when more than `maxn`
function _psg_moved(dest::Vector{<:Integer}, n::Int, nt::Int, maxn::Int)
    ch = cld(max(n, 1), nt); cnt = zeros(Int, nt)
    Threads.@threads :static for t in 1:nt
        lo = (t - 1) * ch + 1; hi = min(n, t * ch); c = 0
        @inbounds for i in lo:hi; c += (dest[i] != i); end
        cnt[t] = c
    end
    tot = sum(cnt); tot > maxn && return nothing, tot
    off = cumsum(cnt) .- cnt; mv = Vector{Int}(undef, tot)
    Threads.@threads :static for t in 1:nt
        lo = (t - 1) * ch + 1; hi = min(n, t * ch); a = off[t]
        @inbounds for i in lo:hi; dest[i] != i && (a += 1; mv[a] = i); end
    end
    return mv, tot
end
# sparse permute: only the moved slots `mv` (a permutation of the set), through a small temporary
function _psg_permute_sparse!(st::PStore, dest::Vector{<:Integer}, mv::Vector{Int})
    n = st.n; m = length(mv)
    for k in collect(keys(st.host))
        h = st.host[k]
        (h isa VirtVec || length(h) < n) && continue
        tmp = Vector{eltype(h)}(undef, m)
        Threads.@threads :static for a in 1:m; @inbounds tmp[a] = h[mv[a]]; end
        Threads.@threads :static for a in 1:m; @inbounds h[dest[mv[a]]] = tmp[a]; end
    end
    return nothing
end

"""
Permute every class of store `st` by `dest` (slot i → slot dest[i]).  With a pinned SPARE per class (`BAM_PSG_DBUF=1`,
opt-in, memory x2: one extra pinned copy of the store) the scatter writes the spare and the two swap
(one pass over memory); otherwise through a temporary and a copy back into the same pinned array.
"""
const _PSG_SPARE = IdDict{Any,Dict{Symbol,Any}}()
function _psg_permute!(st::PStore, dest::Vector{<:Integer}; be = nothing)
    n = st.n; tmps = Dict{DataType,Any}()
    dbuf = be !== nothing && get(ENV, "BAM_PSG_DBUF", "0") == "1"
    sp = dbuf ? get!(() -> Dict{Symbol,Any}(), _PSG_SPARE, st) : nothing
    for k in collect(keys(st.host))
        h = st.host[k]
        h isa VirtVec && continue
        length(h) >= n || continue
        T = eltype(h)
        if dbuf
            o = get(sp, k, nothing)
            (o === nothing || length(o) != length(h)) && (o = _st_host_alloc(be, T, length(h)))
            _psg_scatter!(o, h, dest, n)
            st.host[k] = o; sp[k] = h                     # swap: the old array is the next spare
        else
            tmp = get!(() -> Vector{T}(undef, n), tmps, T)
            _psg_scatter!(tmp, h, dest, n)
            _psg_tcopy!(view(h, 1:n), tmp)
        end
    end
    return nothing
end

const _PSG_INCR_MAX = Ref(parse(Float64, get(ENV, "BAM_PSG_INCR_MAX", "0.06")))    # share of the store the incremental re-sort may re-bin (test: 1.0)
const _PSG_INCR = Ref{Union{Nothing,Bool}}(nothing)         # nothing: follow BAM_PSG_INCR (read at RUN time: a const Ref initialised from ENV is baked into the precompile image)
_psg_incr_on() = (v = _PSG_INCR[]; v === nothing ? get(ENV, "BAM_PSG_INCR", "1") == "1" : v)
"""
    _psg_resort_incr!(ps, st, g, old) -> nrebinned (or -1: not applicable, caller does the full counting sort)

M7: the INCREMENTAL re-sort for a layout change.  The store is sorted by the OLD buckets (intervals of Morton-key space between the old
bounds); the new bounds cut some old buckets into pieces (an old bucket with no new bound strictly inside lies wholly in one new bucket and
needs no work: the bucket order is a refinement/merge of the old one).  Only the particles of those SPLIT old buckets are re-binned, by
their current key, inside their own slot range (stable counting sort of the range, every class + the id maps).  A particle that drifted out
of its old bucket (the store is only sorted as of the last full sort; the overflow list carries those) is clamped into the sub-buckets of
the range it sits in: it stays misplaced for the new layout and the overflow list (recomputed afterwards) carries it, exactly as between
two sorts.  The main store's overflow list is invalidated (`ovf_ok = false`: refreshed by the next consumer).
"""
function _psg_resort_incr!(ps::PStream, st::PStore, g::PSGrid, old::PSGSort)
    ob = old.bounds; ocum = old.cum; nb = g.bounds; n = st.n
    mo = length(ob); mn = length(nb)
    nbk_o = mo + 1
    # per old bucket b = 0 … mo: the new buckets [jlo, jhi] its key interval touches
    jlo = Vector{Int}(undef, nbk_o); jhi = Vector{Int}(undef, nbk_o)
    for b in 0:mo
        lo = b == 0 ? UInt64(0) : ob[b]
        jlo[b + 1] = searchsortedlast(nb, lo)
        jhi[b + 1] = b == mo ? mn : searchsortedlast(nb, ob[b + 1] - UInt64(1))
    end
    split = [b for b in 0:mo if jhi[b + 1] > jlo[b + 1] && ocum[b + 2] > ocum[b + 1]]
    nre = sum((ocum[b + 2] - ocum[b + 1] for b in split); init = 0)
    get(ENV, "BAM_PSGLOG", "0") == "1" && @info "PSG incr: $(length(split)) split old buckets hold $nre of $n particles ($(round(100nre / n, digits = 1)) %)"
    nre > Int(floor(n * _PSG_INCR_MAX[])) && return -1    # a large share of the store moves (L29: 9 split buckets of ~1e8 particles = 59 %: 464 s on 8 threads vs 34 s): the full counting sort is the faster pass
    st === ps.main && _ps_flush!(ps; positions = true)
    H = st.host
    bkg = _psg_gpubk_on() ? _psg_buckets_gpu!(ps, st, g, n) : nothing       # the new bucket of every particle from the device pass (1 s at L29)
    I = g.ids === nothing ? (n < typemax(Int32) ? Int32 : Int64) : eltype(g.ids)
    hostkeys = [k for k in collect(keys(H)) if !(H[k] isa VirtVec) && length(H[k]) >= n]
    subcnt = Dict{Int,Vector{Int}}()
    lk = ReentrantLock()
    px = H[:px]; py = H[:py]; pz = H[:pz]; N = g.N; B = Int32(g.B)
    order = sort(split; by = b -> -(ocum[b + 2] - ocum[b + 1]))       # biggest first (greedy scheduling)
    Threads.@threads :greedy for b in order
        r0 = ocum[b + 1]; L = ocum[b + 2] - r0
        lo_ = jlo[b + 1]; hi_ = jhi[b + 1]; ns = hi_ - lo_ + 1
        sid = Vector{Int32}(undef, L); cnt = zeros(Int, ns)
        @inbounds for i in 1:L
            q = r0 + i
            j = bkg === nothing ? searchsortedlast(nb, _psg_key(px[q], py[q], pz[q], N, B)) : Int(bkg[q])
            j = clamp(j, lo_, hi_) - lo_ + 1
            sid[i] = Int32(j); cnt[j] += 1
        end
        pos = zeros(Int, ns); acc = 0
        for j in 1:ns; pos[j] = acc; acc += cnt[j]; end
        dst = Vector{Int32}(undef, L)
        @inbounds for i in 1:L; j = sid[i]; pos[j] += 1; dst[i] = Int32(pos[j]); end
        sid = nothing
        for k in hostkeys
            h = H[k]; tmp = Vector{eltype(h)}(undef, L)
            @inbounds for i in 1:L; tmp[dst[i]] = h[r0 + i]; end
            copyto!(h, r0 + 1, tmp, 1, L)
        end
        if st === ps.main
            ids = g.ids; tmp = Vector{eltype(ids)}(undef, L)
            @inbounds for i in 1:L; tmp[dst[i]] = ids[r0 + i]; end
            copyto!(ids, r0 + 1, tmp, 1, L)
            inv = g.inv
            @inbounds for i in 1:L; inv[ids[r0 + i]] = I(r0 + i); end
        end
        lock(lk) do; subcnt[b] = cnt; end
    end
    # the new cumulative counts: cum[j + 1] = particles with new bucket < j
    cum = zeros(Int, mn + 2)
    for j in 1:mn
        b = searchsortedlast(ob, nb[j])                  # old bucket holding the new bound
        if b >= 1 && ob[b] == nb[j]
            cum[j + 1] = ocum[b + 1]
        else                                             # strictly inside old bucket b (split): the pieces below it
            c = get(subcnt, b, nothing); lo_ = jlo[b + 1]            # (an EMPTY old bucket was not re-binned: nothing below the bound)
            cum[j + 1] = ocum[b + 1] + (c === nothing ? 0 : sum(c[1:(j - lo_)]; init = 0))
        end
    end
    cum[mn + 2] = n
    if st === ps.main
        g.cum_d = to_device(ps.be, Int64.(cum), Int64)
        g.novf = 0; g.ovf_ok = false; empty!(g.ovfm)
        nre > 0 && _psg_regroup!(ps, g)
    end
    g.sorts[st] = PSGSort(copy(nb), cum, g.Lk)
    g.stats[:sorts] += 1; g.stats[:incr] = get(g.stats, :incr, 0.0) + 1; g.stats[:sorted] += nre
    return nre
end

"""
    _psg_sort!(ps, st, g)

Counting-sort the host store `st` by the bucket of the current layout (stable: within a bucket the previous order).
The main store keeps `ids`/`inv` and its device bucket table, rebuilds the per-tile tier groups and empties the
overflow list.
"""
function _psg_sort!(ps::PStream, st::PStore, g::PSGrid)
    _ps_sync!(ps)
    t0 = time()
    if _psg_incr_on()
        old = get(g.sorts, st, nothing)
        if old !== nothing && old.Lk == g.Lk && !isempty(old.bounds) && old.bounds != g.bounds && (st !== ps.main || g.ids !== nothing)     # (same bounds: an overflow re-sort — it must repair the stale order, the full counting sort)
            nsplit = _psg_resort_incr!(ps, st, g, old)
            if nsplit >= 0
                get(ENV, "BAM_PSGLOG", "0") == "1" && @info "PSGSORT #$(Int(g.stats[:sorts])) INCR n=$(st.n) $(round(time() - t0, digits = 1)) s (re-binned $nsplit particles of split buckets, cap $(g.cap), ovf_max $(Int(g.stats[:ovf_max])))"
                return nothing
            end
        end
    end
    n = st.n; H = st.host; nt = Threads.nthreads()
    m = length(g.bounds); nbk = m + 1
    hist = zeros(Int, nbk, nt); tb = time()
    if _psg_gpubk_on()
        bk = _psg_buckets_gpu!(ps, st, g, n)
        _psg_hist!(hist, bk, n, nt)
    else
        bk = Vector{Int32}(undef, n)
        _psg_buckets!(bk, hist, H[:px], H[:py], H[:pz], g.bounds, g.N, Int32(g.B), n, nt)
    end
    tb = time() - tb
    start = similar(hist); acc = 0
    cum = zeros(Int, m + 2)
    for b in 1:nbk
        cum[b] = acc
        for t in 1:nt; start[b, t] = acc; acc += hist[b, t]; end
    end
    cum[m + 2] = acc
    I = n < typemax(Int32) ? Int32 : Int64           # l29-run: > 2^31 particles need 64-bit slot indices
    dest = Vector{I}(undef, n)
    _psg_dest!(dest, bk, start, n, nt)
    bk = nothing
    # M7: a static store re-sorted for a layout change moves only the slots around the changed bucket bounds (the bucket order is a
    # refinement / merge of the old one): permute just those (≤ n/8 of them), through a small temporary
    mv, nmv = _psg_moved(dest, n, nt, (st === ps.main && g.ids === nothing) ? 0 : n ÷ 8)
    ident = nmv == 0
    tp = time()
    ident || (mv === nothing ? _psg_permute!(st, dest; be = ps.be) : _psg_permute_sparse!(st, dest, mv))
    tp = time() - tp
    if st === ps.main
        if !ident
            if mv !== nothing && g.ids !== nothing
                old = g.ids; m = length(mv); idv = Vector{I}(undef, m)
                Threads.@threads :static for a in 1:m; @inbounds idv[a] = old[mv[a]]; end
                Threads.@threads :static for a in 1:m; @inbounds old[dest[mv[a]]] = idv[a]; end
                inv = g.inv
                Threads.@threads :static for a in 1:m; s = dest[mv[a]]; @inbounds inv[old[s]] = I(s); end
            else
                old = g.ids === nothing ? I.(1:n) : g.ids
                ids = Vector{I}(undef, n); _psg_scatter!(ids, old, dest, n)
                inv = Vector{I}(undef, n)
                Threads.@threads :static for s in 1:n; @inbounds inv[ids[s]] = I(s); end
                g.ids = ids; g.inv = inv
            end
        end
        g.cum_d = to_device(ps.be, Int64.(cum), Int64)
        g.novf = 0; g.ovf_ok = true; empty!(g.ovfm)
        ident || _psg_regroup!(ps, g)
    end
    g.sorts[st] = PSGSort(copy(g.bounds), cum, g.Lk)
    g.stats[:sorts] += 1; g.stats[:sorted] += n; g.stats[:sort_s] += time() - t0
    get(ENV, "BAM_PSGLOG", "0") == "1" && @info "PSGSORT #$(Int(g.stats[:sorts])) n=$n $(round(time() - t0, digits = 1)) s (buckets $(round(tb, digits = 1)) s, permute $(round(tp, digits = 1)) s, moved $nmv, cap $(g.cap), ovf_max $(Int(g.stats[:ovf_max])))"
    return nothing
end

"Restore the original order of the main store (setup calls that take original-order inputs)."
function _psg_unsort!(ps::PStream)
    g = _psg(ps)
    (g === nothing || g.ids === nothing) && return nothing
    _ps_flush!(ps); _ps_sync!(ps)
    _psg_permute!(ps.main, g.ids; be = ps.be)
    g.ids = nothing; g.inv = nothing
    delete!(g.sorts, ps.main); g.novf = 0; g.ovf_ok = false; empty!(g.ovfm)
    _psg_regroup!(ps, g)
    return nothing
end

# the per-tile tier groups from the original-index members (after every sort of the main store)
function _psg_regroup!(ps::PStream, g)
    gh = get(_PSGHOST, ps, nothing)
    (gh === nothing || isempty(gh.ghost)) && return nothing
    q = ps.qdep
    _ps_groups!(ps, gh.tiers, gh.ghost)
    ps.qdep = q                                    # the lattice-hole deposit does not depend on the order
    return nothing
end
_psg_slots(ps::PStream, idx) = (g = _psg(ps); (g === nothing || g.inv === nothing) ? idx : Int.(g.inv[idx]))
"`_psg_slots`, threaded (same slots)."
function _psg_slots_t(ps::PStream, idx)
    g = _psg(ps); (g === nothing || g.inv === nothing) && return idx
    inv = g.inv; out = Vector{Int}(undef, length(idx)); Threads.@threads :static for a in eachindex(idx); @inbounds out[a] = Int(inv[idx[a]]); end
    return out
end

"Host copy of class `k` of the main store in the ORIGINAL particle order."
function _ps_host_orig(ps::PStream, k::Symbol)
    h = ps.main.host[k]; g = _psg(ps)
    (g === nothing || g.ids === nothing) && return copy(h)
    out = similar(h, ps.main.n); ids = g.ids
    Threads.@threads :static for s in 1:ps.main.n; @inbounds out[ids[s]] = h[s]; end
    return out
end

# softened tier members inside a streamed level: their sub-points (device arrays per tile) then gather through
# `_stream_gather!` (one grid pass per tile and group — correct, but meant for tests; production layouts keep the
# softened tiers far outside the streamed levels)
function _psg_check_soft!(ps::PStream, g::PSGrid, hier::AMRHierarchy)
    gh = get(_PSGHOST, ps, nothing)
    (gh === nothing || isempty(gh.ghost)) && return nothing
    H = ps.main.host; g.soft_in = false
    for l in _psg_streamed_levels(hier)
        lev = hier.levels[l + 1]; B = hier.B; Nl = Float32(hier.nbase[1] * exp2(l))
        keys_ = Set{NTuple{3,Int64}}(ntuple(d -> Int64(lev.meta[s].origin[d] ÷ UInt128(B)), 3) for s in lev.live)
        for (idx, _, _) in gh.ghost, i in _psg_slots(ps, idx)
            k = (Int64(unsafe_trunc(Int32, H[:px][i] * Nl) ÷ Int32(B)), Int64(unsafe_trunc(Int32, H[:py][i] * Nl) ÷ Int32(B)),
                 Int64(unsafe_trunc(Int32, H[:pz][i] * Nl) ÷ Int32(B)))
            if k in keys_
                g.soft_in || @warn "streamed particles + streamed level $l: softened-tier particles lie in a streamed level; their cube-averaged sub-points gather through full grid passes per tile (correct, slow; ADR-0009 S8)" maxlog = 1
                g.soft_in = true; return nothing
            end
        end
    end
    return nothing
end

"Make store `st` sorted for the current layout of `hier`'s streamed levels (re-sort if it changed)."
function _psg_ensure!(ps::PStream, st::PStore, hier::AMRHierarchy)
    g = _psg_get!(ps, hier)
    _psg_layout!(g, hier)
    if !_psg_sorted(g, st)
        st === ps.main && _ps_flush!(ps; positions = true)
        _psg_sort!(ps, st, g)
        st === ps.main && _psg_check_soft!(ps, g, hier)
    end
    return g
end

# ── overflow: the misplaced particles (device) ───────────────────────────────────────────────────────────────────────
# a particle is MISPLACED when, on some streamed level, its key lies in a chunk other than the chunk whose range holds
# its slot (moves inside a chunk, or into the gaps between a level's chunks — no block there — are harmless)
@kernel function _psg_misplace_k!(cnt, oidx, opx, opy, opz, om, @Const(px), @Const(py), @Const(pz), @Const(m), @Const(bnd),
                                  nbd::Int32, @Const(cum), ncum::Int32, @Const(cid), nlev::Int32, s0::Int64, N::Float32,
                                  B::Int32, cap::Int32)
    p = @index(Global)
    @inbounds begin
        b = _psg_ssl(bnd, nbd, _psg_key(px[p], py[p], pz[p], N, B))
        s = s0 + Int64(p) - Int64(2)                      # 0-based global slot (s0 = the tile's first 1-based slot)
        h = _psg_ssl(cum, ncum, s) - Int32(1)             # the slot's home bucket
        bad = false
        if b != h
            nr = nbd + Int32(1)
            for lv in Int32(0):nlev-Int32(1)
                cb = cid[lv * nr + b + Int32(1)]; chm = cid[lv * nr + h + Int32(1)]
                (cb != Int32(0) && cb != chm) && (bad = true)
            end
        end
        if bad
            i = KA.@atomic cnt[1] += Int32(1)
            if i <= cap
                oidx[i] = Int32(s + 1); opx[i] = px[p]; opy[i] = py[p]; opz[i] = pz[p]; om[i] = m[p]
            end
        end
    end
end
"(inside a main-store pass) append the misplaced particles of tile `t` (global range `r`) to the overflow list."
function _psg_misplace!(ps::PStream, g::PSGrid, t, r)
    o = g.ovf
    _psg_misplace_k!(ps.be)(o[:cnt], o[:idx], o[:px], o[:py], o[:pz], o[:mass], t[:px], t[:py], t[:pz], t[:mass], g.bounds_d,
                            Int32(length(g.bounds)), g.cum_d, Int32(length(g.cum_d)), g.cid_d, Int32(g.nlev), Int64(first(r)), g.N, Int32(g.B),
                            Int32(g.cap); ndrange = length(r))
    return nothing
end
# after the pass: the count (one host read); a full re-sort when it overflowed
function _psg_misplace_done!(ps::PStream, g::PSGrid, hier::AMRHierarchy)
    _hwa!(:psg_ovf, g.ovf[:cnt], 4)
    c = Int(Array(g.ovf[:cnt])[1])
    g.stats[:ovf_max] = max(g.stats[:ovf_max], c)
    get(ENV, "BAM_PSGLOG", "0") == "1" && @info "PSGOVF count $c of cap $(g.cap)"
    empty!(g.ovfm)
    if c > g.cap
        _ps_sync!(ps); _psg_sort!(ps, ps.main, g); _psg_check_soft!(ps, g, hier)
    else
        g.novf = c; g.ovf_ok = true
        _psg_ovf_sort!(ps, g)
    end
    return nothing
end
@kernel function _psg_ovf_key_k!(key, @Const(px), @Const(py), @Const(pz), N::Float32, B::Int32)
    i = @index(Global)
    @inbounds key[i] = _psg_key(px[i], py[i], pz[i], N, B)
end
@kernel function _psg_ovf_perm_k!(dst, @Const(src), @Const(perm))
    i = @index(Global)
    @inbounds dst[i] = src[perm[i]]
end
"""
M7: key-sort the overflow list (device `sortperm` of the block-lattice Morton keys, then the idx / position / mass arrays permuted), so that a chunk's
sub-range of the list is found by two binary searches (`_psg_ovf_range`) instead of every chunk scanning the whole list (novf × chunks).
"""
function _psg_ovf_sort!(ps::PStream, g::PSGrid)
    n = g.novf; o = g.ovf; be = ps.be
    if n <= 1
        g.okeys = n == 1 ? UInt64[_psg_key(Array(view(o[:px], 1:1))[1], Array(view(o[:py], 1:1))[1], Array(view(o[:pz], 1:1))[1], g.N, Int32(g.B))] : UInt64[]
        return nothing
    end
    key = view(o[:key], 1:n)
    _psg_ovf_key_k!(be)(key, view(o[:px], 1:n), view(o[:py], 1:n), view(o[:pz], 1:n), g.N, Int32(g.B); ndrange = n)
    kc = copy(key)
    perm = sortperm(kc)                                   # stable; device radix sort on CUDA
    tmp = o[:mtmp]
    for k in (:px, :py, :pz, :mass)
        _psg_ovf_perm_k!(be)(view(tmp, 1:n), view(o[k], 1:n), perm; ndrange = n); copyto!(view(o[k], 1:n), 1, tmp, 1, n)
    end
    ti = similar(o[:idx], n)
    _psg_ovf_perm_k!(be)(ti, view(o[:idx], 1:n), perm; ndrange = n); copyto!(view(o[:idx], 1:n), 1, ti, 1, n)
    _psg_ovf_perm_k!(be)(key, kc, perm; ndrange = n)
    g.okeys = Array(key)
    finalize(kc); finalize(perm); finalize(ti)
    return nothing
end
"The sub-range of the (key-sorted) overflow list that can fall in chunk `c` of streamed level `l`."
function _psg_ovf_range(g::PSGrid, l::Int, c::Int)
    g.novf == 0 && return 1:0
    ilo, ihi = g.lay[(l, c)]
    return searchsortedfirst(g.okeys, g.bounds[ilo]):(searchsortedfirst(g.okeys, g.bounds[ihi]) - 1)
end
"Recompute the overflow list from the host positions (after a flush that moved the particles outside pass A)."
function _psg_refresh_ovf!(ps::PStream, g::PSGrid, hier::AMRHierarchy)
    fill!(g.ovf[:cnt], Int32(0))
    _ps_pass!(ps, ps.main, [:px, :py, :pz, :mass], Symbol[]; tag = :psg_ovf) do t, r, k
        _psg_misplace!(ps, g, t, r)
    end
    g.stats[:refresh] += 1
    _psg_misplace_done!(ps, g, hier)
    return nothing
end
# the overflow's mass class `key` (:mass captured by the misplace kernel; others host-gathered once per list)
function _psg_ovf_mass(ps::PStream, g::PSGrid, key::Symbol)
    n = g.novf
    key === :mass && return view(g.ovf[:mass], 1:n)
    haskey(g.ovfm, key) && return g.ovfm[key]
    _ps_sync!(ps)
    idx = Array(view(g.ovf[:idx], 1:n)); h = ps.main.host[key]
    g.ovfm[key] = to_device(ps.be, Float32[h[i] for i in idx], Float32)
    return g.ovfm[key]
end

@kernel function _psg_mask_k!(mc, @Const(m), @Const(idx), lo::Int32, hi::Int32)
    i = @index(Global)
    @inbounds mc[i] = (lo <= idx[i] <= hi) ? 0.0f0 : m[i]
end

# ── deposit into a streamed level ────────────────────────────────────────────────────────────────────────────────────
"""
    _stream_deposit_ps!(hier, l, sel)

CIC deposit of a streamed particle selection into streamed level `l`: one grid pass over the chunks (dm stored), each
chunk deposits its own particle range of the sorted store (a nested particle pass) plus the overflow list, folds its
intra-chunk ghosts and exports the cross-chunk ones; then the cross-chunk fold pass (as `_stream_deposit!`).
"""
function _stream_deposit_ps!(hier::AMRHierarchy, l::Int, sel::PSel)
    ps = sel.ps; st = sel.st; lev = hier.levels[l + 1]; ss = _stream(lev); be = lev.be
    main = st === ps.main
    main && _ps_flush!(ps; positions = true)
    g = _psg_ensure!(ps, st, hier)
    main && !g.ovf_ok && _psg_refresh_ovf!(ps, g, hier)
    p1, p2, p3 = sel.pos
    ovm = (main && g.novf > 0) ? _psg_ovf_mass(ps, g, sel.mass) : nothing
    no = g.novf; o = g.ovf
    proxy = _st_proxy!(ss, hier)
    fbd = ss.fb[:dm]
    first_ = Ref(true)
    _DMI_KEEP[] += 1
    _st_pass!(ss, Symbol[], Symbol[:dm]; tag = :st_deposit_ps) do ch, cl
        proxy.levels[l + 1] = cl
        _dm_prepare!(proxy, l)
        rng = _psg_range(g, st, l, ch.c)
        if !isempty(rng)
            _ps_pass!(ps, st, [p1, p2, p3, sel.mass], Symbol[]; tag = :ps_dep_chunk, rng, nested = true, wait_last = first_[]) do t, r, k
                _dm_deposit_views!(proxy, l, t[p1], t[p2], t[p3], t[sel.mass])
            end
            first_[] = false
        end
        if ovm !== nothing
            # an overflow particle whose home slot lies in THIS chunk's range was deposited by the range already (the buckets of
            # several streamed levels are finer than a coarse level's chunks): its overflow copy deposits zero mass here
            orng = _psg_ovf_range(g, l, ch.c)                     # M7: only the key sub-range of the list that can fall in this chunk
            if !isempty(orng)
                mc = view(o[:mtmp], orng)
                _psg_mask_k!(be)(mc, view(ovm, orng), view(o[:idx], orng), Int32(first(rng)), Int32(last(rng)); ndrange = length(orng))
                _dm_deposit_views!(proxy, l, view(o[:px], orng), view(o[:py], orng), view(o[:pz], orng), mc)
            end
        end
        _dm_fold!(proxy, l)
        _sx_export!(be, fbd, eltype(fbd) === Int64 ? _dmi_get(be, l, cl.cap * cl.stride) : cl.dm, ch.ximp, cl.nd, cl.stride; fromdst = true)
        eltype(fbd) === Int64 && _sx_dmstash!(be, l, cl, get(ss.fb, :dmown, nothing), ch.xexp)
    end
    _DMI_KEEP[] -= 1
    _st_pass!(ss, Symbol[:dm], Symbol[:dm]; tag = :st_fold) do ch, cl
        _sx_dmfold!(be, l, cl, fbd, ch.xexp, get(ss.fb, :dmown, nothing))
    end
    _dmi_release!(be, l)
    proxy.levels[l + 1] = lev
    ps.poison && _ps_check_poison(ps)
    return nothing
end

# ── gather from a streamed level ─────────────────────────────────────────────────────────────────────────────────────
@kernel function _psg_stamp_k!(gst, @Const(done), cur::UInt32, keep::Bool)
    p = @index(Global)
    @inbounds gst[p] = done[p] != UInt8(0) ? cur : (keep ? gst[p] : UInt32(0))
end
@kernel function _psg_done_k!(done, @Const(gst), cur::UInt32)
    p = @index(Global)
    @inbounds done[p] = gst[p] == cur ? UInt8(1) : UInt8(0)
end
@kernel function _psg_ovf_scatter_k!(ax, ay, az, gst, @Const(oidx), @Const(oax), @Const(oay), @Const(oaz), @Const(ogst),
                                     r0::Int64, n::Int64, cur::UInt32)
    i = @index(Global)
    @inbounds begin
        s = Int64(oidx[i]) - r0 + Int64(1)
        if Int64(1) <= s <= n && ogst[i] == cur
            ax[s] = oax[i]; ay[s] = oay[i]; az[s] = oaz[i]; gst[s] = cur
        end
    end
end

"""
    _stream_gather_ps!(hier, l, ps, g; first, order)

Gather −∇φ of streamed level `l` into the host store's accelerations: one grid pass (φ loaded), each chunk gathers its
particle range (loads positions [+ the previous claims], stores accelerations + stamps) and the overflow list.  `first`:
the finest streamed level (nothing claimed yet: the accelerations need not be loaded).
"""
function _stream_gather_ps!(hier::AMRHierarchy, l::Int, ps::PStream, g::PSGrid; first::Bool, order::Int = 2, lmax_dm::Int = l)
    lev = hier.levels[l + 1]; ss = _stream(lev); be = lev.be
    st = ps.main; cur = g.stamp
    N = Float32(hier.nbase[1] * exp2(l)); h = level_dx(hier, l)
    fac = order == 4 ? Float32(1.0 / (12.0 * h)) : Float32(1.0 / (2.0 * h))
    gk = order == 4 ? _pgather4_k! : _pgather_k!
    loads = first ? Symbol[:px, :py, :pz] : Symbol[:px, :py, :pz, :ax, :ay, :az, :gst]
    stores = Symbol[:ax, :ay, :az, :gst]
    o = g.ovf; no = g.novf
    first && no > 0 && fill!(view(o[:gst], 1:no), UInt32(0))
    first_ = Ref(true)
    # resident levels finer than l (gathered first inside this level's tiles: the finest covering level wins)
    fres = any(l2 -> l2 <= min(lmax_dm, _plmax_f32(hier)) && !isempty(hier.levels[l2 + 1].live) && !_isstreamed(hier.levels[l2 + 1]),
               l+1:length(hier.levels)-1)
    _st_pass!(ss, Symbol[:phi], Symbol[]; tag = :st_gather_ps) do ch, cl
        rng = _psg_range(g, st, l, ch.c)
        args(ax, ay, az, dn, px, py, pz) = (ax, ay, az, dn, px, py, pz, cl.phi, cl.tabs[:pkey], cl.tabs[:pslot], Int32(ch.nl), N, fac,
                                            Int32(hier.B), Int32(cl.ng), Int32(cl.nd), Int32(cl.stride))
        if !isempty(rng)
            _ps_pass!(ps, st, loads, stores; tag = :ps_gather_chunk, rng, nested = true, wait_last = first_[]) do t, r, k
                n = length(r); dn = view(g.dbuf, 1:n)
                first ? fill!(dn, UInt8(0)) : _psg_done_k!(be)(dn, t[:gst], cur; ndrange = n)
                fres && gather_accel_particles!(hier, (px = t[:px], py = t[:py], pz = t[:pz]), t[:ax], t[:ay], t[:az]; lmax_dm,
                                                order, done = dn, skip_streamed = true, lmin = l + 1)
                gk(be)(args(t[:ax], t[:ay], t[:az], dn, t[:px], t[:py], t[:pz])...; ndrange = n)
                _psg_stamp_k!(be)(t[:gst], dn, cur, !first; ndrange = n)
            end
            first_[] = false
        end
        orng = no > 0 ? _psg_ovf_range(g, l, ch.c) : (1:0)            # M7: only the key sub-range of the list that can fall in this chunk
        if !isempty(orng)
            nr = length(orng)
            dn = view(o[:done], orng)
            _psg_done_k!(be)(dn, view(o[:gst], orng), cur; ndrange = nr)
            fres && gather_accel_particles!(hier, (px = view(o[:px], orng), py = view(o[:py], orng), pz = view(o[:pz], orng)),
                                            view(o[:ax], orng), view(o[:ay], orng), view(o[:az], orng); lmax_dm, order, done = dn,
                                            skip_streamed = true, lmin = l + 1)
            gk(be)(args(view(o[:ax], orng), view(o[:ay], orng), view(o[:az], orng), dn, view(o[:px], orng), view(o[:py], orng),
                        view(o[:pz], orng))...; ndrange = nr)
            _psg_stamp_k!(be)(view(o[:gst], orng), dn, cur, true; ndrange = nr)
        end
    end
    ps.poison && _ps_check_poison(ps)
    return nothing
end

"(pass B, per tile) the overflow's claims into the tile, then the pre-marked done mask of the tile."
function _psg_tile_done!(ps::PStream, g::PSGrid, t, r)
    be = ps.be; n = length(r); o = g.ovf
    g.novf > 0 && _psg_ovf_scatter_k!(be)(t[:ax], t[:ay], t[:az], t[:gst], o[:idx], o[:ax], o[:ay], o[:az], o[:gst],
                                          Int64(first(r)), Int64(n), g.stamp; ndrange = g.novf)
    dn = view(g.dbuf, 1:n)
    _psg_done_k!(be)(dn, t[:gst], g.stamp; ndrange = n)
    return dn
end

"Counters of the S8 sort / overflow machinery of `hz` (nothing when unused)."
function particle_grid_stats(hz)
    ps = get(_PSTREAM, hz, nothing); ps === nothing && return nothing
    g = _psg(ps); g === nothing && return nothing
    return (; Lk = g.Lk, buckets = length(g.bounds) + 1, cap = g.cap, novf = g.novf, sorted = g.ids !== nothing, g.stats...)
end

# ── M6: level-batched, loop-inverted sweeps ──────────────────────────────────────────────────────────────────────────
# The per-level passes above stream the particle tiles of every chunk range of every level again: with ~12 nested streamed
# levels all containing the particle-rich region that is ~30 full sweeps of the store per step (~1.9 TB of PCIe H2D).  Here the
# chunks of SEVERAL levels form a GROUP (device budget `BAM_PSG_GROUPGB`, default 12 GiB): a setup grid pass copies each chunk's
# lookup tables (+ the φ window for a gather, + a private zeroed Int64 dm scratch for a deposit) into lightweight chunk contexts,
# the particle tiles of the union of the chunk ranges stream ONCE through the group (each tile deposits into / gathers from the
# chunks whose range it overlaps: sub-views of the tile), and a finishing grid pass runs the unchanged fold / export / stash
# (exactness kept: the Int64 deposits are order independent; a gather is per particle, fine → coarse inside every tile).
const _PSG_BATCH = Ref(get(ENV, "BAM_PSG_BATCH", "1") == "1")
"Device headroom (bytes) under the memory limit right now; Inf where the backend has no limit (CPU).  The CUDA extension answers from the pool."
_dev_headroom(be) = Inf
"Release a device array now (no-op on the CPU; the CUDA extension frees it into the pool)."
_dev_free!(a) = nothing
"""
M13: the group budget.  `BAM_PSG_GROUPGB` set -> that fixed budget; unset -> adaptive: min(12 GiB, headroom - `BAM_PSG_MARGINGB` (default 3 GiB) of what the pool can
still hand out), at least 0.5 GiB (a group always holds one chunk at least).  The groups are built at each batched sweep, so the budget follows the state of the device.
"""
function _psg_budget(be)
    haskey(ENV, "BAM_PSG_GROUPGB") && return parse(Float64, ENV["BAM_PSG_GROUPGB"]) * 2.0^30
    h = _dev_headroom(be); mrg = parse(Float64, get(ENV, "BAM_PSG_MARGINGB", "3")) * 2.0^30
    return clamp(h - mrg, 0.5 * 2.0^30, 12.0 * 2.0^30)
end

mutable struct PSGCtx
    l   :: Int
    ch  :: StChunk
    rng :: UnitRange{Int}
    dm    :: Any            # private Int64 scratch (deposit)
    phi   :: Any            # φ window of the chunk (gather)
    pkey  :: Any
    pslot :: Any
    nkey  :: Int32
end

# the sorted, merged intervals of non-empty ranges
function _psg_merge(rngs)
    r = sort!(UnitRange{Int}[x for x in rngs if !isempty(x)]; by = first)
    out = UnitRange{Int}[]
    for x in r
        if !isempty(out) && first(x) <= last(out[end]) + 1
            out[end] = first(out[end]):max(last(out[end]), last(x))
        else
            push!(out, x)
        end
    end
    return out
end

# greedy groups of consecutive items under a byte budget (every group holds at least one item)
function _psg_groups(items, bytes::Function, budget::Float64)
    groups = Vector{Any}[]; cur = Any[]; acc = 0.0
    for it in items
        b = bytes(it)
        if !isempty(cur) && acc + b > budget
            push!(groups, cur); cur = Any[]; acc = 0.0
        end
        push!(cur, it); acc += b
    end
    isempty(cur) || push!(groups, cur)
    return groups
end

# a chunk's lookup tables as private device arrays (inside a grid pass: the chunk is bound)
function _psg_ctx_tables!(c::PSGCtx, cl, be)
    n = c.ch.nl                                           # pkey/pslot hold the live blocks (rank-sorted keys)
    pk = cl.tabs[:pkey]; ps_ = cl.tabs[:pslot]
    c.pkey = device_zeros(be, eltype(pk), (n,)); copyto!(c.pkey, 1, pk, 1, n)
    c.pslot = device_zeros(be, eltype(ps_), (n,)); copyto!(c.pslot, 1, ps_, 1, n)
    c.nkey = Int32(n)
    return c
end
function _psg_ctx_free!(ctxs)
    for c in ctxs
        for a in (c.dm, c.phi, c.pkey, c.pslot); a === nothing || finalize(a); end
    end
    return nothing
end

"True when the batched sweeps apply to the streamed levels `ls` of `hier` (Int64 deposit, no fine levels; spread clouds only with the run-constant ρ̄_dm set)."
_psg_batch_ok(hier::AMRHierarchy, ls) = _PSG_BATCH[] && _depint_on() && length(ls) > 0 && (get(ENV, "BAM_PSPREAD", "0") != "1" || _RHODM[] != 0.0) &&
                                         !any(l -> _isfine(hier, l), ls)

"""
    _stream_deposit_ps_levels!(hier, ls, sel)

`_stream_deposit_ps!` for every streamed level in `ls` at once (see above): bitwise the same dm of every level.
"""
function _stream_deposit_ps_levels!(hier::AMRHierarchy, ls::Vector{Int}, sel::PSel)
    ps = sel.ps; st = sel.st
    main = st === ps.main
    main && _ps_flush!(ps; positions = true)
    g = _psg_ensure!(ps, st, hier)
    main && !g.ovf_ok && _psg_refresh_ovf!(ps, g, hier)
    p1, p2, p3 = sel.pos
    ovm = (main && g.novf > 0) ? _psg_ovf_mass(ps, g, sel.mass) : nothing
    no = g.novf; o = g.ovf
    be = hier.levels[ls[1] + 1].be
    info = Dict{Int,Any}(l => (hier.levels[l + 1], _stream(hier.levels[l + 1]), _st_proxy!(_stream(hier.levels[l + 1]), hier)) for l in ls)
    items = [(l, ch) for l in ls for ch in info[l][2].chunks]
    bytes(it) = (cl = it[2].cl; Float64(cl.cap * cl.stride * 8 + it[2].n * 12))
    ctxof = IdDict{Any,PSGCtx}()
    _DMI_KEEP[] += 1
    for grp in _psg_groups(items, bytes, _psg_budget(be))
        ctxs = PSGCtx[]
        gls = unique([it[1] for it in grp])
        for l in gls
            sub = [it[2] for it in grp if it[1] == l]
            lev, ss, _ = info[l]
            _st_pass!(ss, Symbol[], Symbol[]; tag = :st_dep_setup, chunks = sub) do ch, cl
                c = PSGCtx(l, ch, _psg_range(g, st, l, ch.c), device_zeros(be, Int64, (cl.cap * cl.stride,)), nothing, nothing, nothing, Int32(0))
                _psg_ctx_tables!(c, cl, be)
                ctxof[ch] = c; push!(ctxs, c)
            end
        end
        for iv in _psg_merge([c.rng for c in ctxs])
            _ps_pass!(ps, st, [p1, p2, p3, sel.mass], Symbol[]; tag = :ps_dep_batch, rng = iv) do t, r, k
                for c in ctxs
                    a = max(first(r), first(c.rng)); b = min(last(r), last(c.rng)); a > b && continue
                    va = (a - first(r) + 1):(b - first(r) + 1)
                    _dm_deposit_views!(hier, c.l, view(t[p1], va), view(t[p2], va), view(t[p3], va), view(t[sel.mass], va); ctx = c)
                end
            end
        end
        if ovm !== nothing
            for c in ctxs
                orng = _psg_ovf_range(g, c.l, c.ch.c)
                isempty(orng) && continue
                mc = view(o[:mtmp], orng)
                _psg_mask_k!(be)(mc, view(ovm, orng), view(o[:idx], orng), Int32(first(c.rng)), Int32(last(c.rng)); ndrange = length(orng))
                _dm_deposit_views!(hier, c.l, view(o[:px], orng), view(o[:py], orng), view(o[:pz], orng), mc; ctx = c)
            end
        end
        for l in gls
            sub = [it[2] for it in grp if it[1] == l]
            lev, ss, proxy = info[l]; fbd = ss.fb[:dm]
            _dmi_release!(be, l)
            _st_pass!(ss, Symbol[], Symbol[:dm]; tag = :st_deposit_ps, chunks = sub) do ch, cl
                c = ctxof[ch]
                proxy.levels[l + 1] = cl
                _DMI_ACTIVE[(be, l)] = c.dm                 # the chunk's own scratch plays the level scratch for the unchanged fold / export / stash
                _dm_fold!(proxy, l)
                _sx_export!(be, fbd, c.dm, ch.ximp, cl.nd, cl.stride; fromdst = true)
                eltype(fbd) === Int64 && _sx_dmstash!(be, l, cl, get(ss.fb, :dmown, nothing), ch.xexp)
                delete!(_DMI_ACTIVE, (be, l))
            end
        end
        KA.synchronize(be)
        _psg_ctx_free!(ctxs); empty!(ctxof)
    end
    _DMI_KEEP[] -= 1
    for l in ls
        lev, ss, proxy = info[l]; fbd = ss.fb[:dm]
        _st_pass!(ss, Symbol[:dm], Symbol[:dm]; tag = :st_fold) do ch, cl
            _sx_dmfold!(be, l, cl, fbd, ch.xexp, get(ss.fb, :dmown, nothing))
        end
        _dmi_release!(be, l)
        proxy.levels[l + 1] = lev
    end
    ps.poison && _ps_check_poison(ps)
    return nothing
end

"""
    _stream_gather_ps_levels!(hier, lgs, ps, g; order, lmax_dm)

`_stream_gather_ps!` for the streamed levels `lgs` (fine → coarse, the finest first) at once: the same per-particle sequence
(resident levels finer than l, then level l's claim) inside every tile, so bitwise the same accelerations.
"""
function _stream_gather_ps_levels!(hier::AMRHierarchy, lgs::Vector{Int}, ps::PStream, g::PSGrid; order::Int = 2, lmax_dm::Int = 0)
    st = ps.main; cur = g.stamp; be = hier.levels[lgs[1] + 1].be
    o = g.ovf; no = g.novf
    no > 0 && fill!(view(o[:gst], 1:no), UInt32(0))                         # the finest level: nothing claimed yet
    gk = order == 4 ? _pgather4_k! : _pgather_k!
    loads = Symbol[:px, :py, :pz, :ax, :ay, :az, :gst]; stores = Symbol[:ax, :ay, :az, :gst]
    info = Dict{Int,Any}()
    for l in lgs
        lev = hier.levels[l + 1]; h = level_dx(hier, l)
        fres = any(l2 -> l2 <= min(lmax_dm, _plmax_f32(hier)) && !isempty(hier.levels[l2 + 1].live) && !_isstreamed(hier.levels[l2 + 1]),
                   l+1:length(hier.levels)-1)
        info[l] = (lev, _stream(lev), Float32(hier.nbase[1] * exp2(l)), order == 4 ? Float32(1.0 / (12.0 * h)) : Float32(1.0 / (2.0 * h)), fres)
    end
    items = [(l, ch) for l in lgs for ch in info[l][2].chunks]
    bytes(it) = (cl = it[2].cl; Float64(it[2].n * cl.stride * 4 + it[2].n * 12))
    ctxof = IdDict{Any,PSGCtx}()
    for grp in _psg_groups(items, bytes, _psg_budget(be))
        ctxs = PSGCtx[]
        gls = unique([it[1] for it in grp])
        for l in gls
            sub = [it[2] for it in grp if it[1] == l]
            lev, ss, _ = info[l]
            _st_pass!(ss, Symbol[:phi], Symbol[]; tag = :st_gather_setup, chunks = sub) do ch, cl
                c = PSGCtx(l, ch, _psg_range(g, st, l, ch.c), nothing, device_zeros(be, Float32, (ch.n * cl.stride,)), nothing, nothing, Int32(0))
                copyto!(c.phi, 1, cl.phi, 1, ch.n * cl.stride)
                _psg_ctx_tables!(c, cl, be)
                ctxof[ch] = c; push!(ctxs, c)
            end
        end
        for iv in _psg_merge([c.rng for c in ctxs])
            _ps_pass!(ps, st, loads, stores; tag = :ps_gather_batch, rng = iv) do t, r, k
                for c in ctxs
                    a = max(first(r), first(c.rng)); b = min(last(r), last(c.rng)); a > b && continue
                    va = (a - first(r) + 1):(b - first(r) + 1)
                    n = length(va); l = c.l; _, _, N, fac, fres = info[l]
                    firstl = l == lgs[1]
                    dn = view(g.dbuf, va)
                    gstv = view(t[:gst], va)
                    axv = view(t[:ax], va); ayv = view(t[:ay], va); azv = view(t[:az], va)
                    pxv = view(t[:px], va); pyv = view(t[:py], va); pzv = view(t[:pz], va)
                    firstl ? fill!(dn, UInt8(0)) : _psg_done_k!(be)(dn, gstv, cur; ndrange = n)
                    fres && gather_accel_particles!(hier, (px = pxv, py = pyv, pz = pzv), axv, ayv, azv; lmax_dm,
                                                    order, done = dn, skip_streamed = true, lmin = l + 1)
                    gk(be)(axv, ayv, azv, dn, pxv, pyv, pzv, c.phi, c.pkey, c.pslot, c.nkey, N, fac,
                           Int32(hier.B), Int32(info[l][1].ng), Int32(info[l][1].nd), Int32(info[l][1].stride); ndrange = n)
                    _psg_stamp_k!(be)(gstv, dn, cur, !firstl; ndrange = n)
                end
            end
        end
        if no > 0
            for c in ctxs
                l = c.l; lev, _, N, fac, fres = info[l]
                orng = _psg_ovf_range(g, l, c.ch.c); isempty(orng) && continue     # M7: the chunk's key sub-range of the list
                nr = length(orng)
                dn = view(o[:done], orng)
                _psg_done_k!(be)(dn, view(o[:gst], orng), cur; ndrange = nr)
                fres && gather_accel_particles!(hier, (px = view(o[:px], orng), py = view(o[:py], orng), pz = view(o[:pz], orng)),
                                                view(o[:ax], orng), view(o[:ay], orng), view(o[:az], orng); lmax_dm, order, done = dn,
                                                skip_streamed = true, lmin = l + 1)
                gk(be)(view(o[:ax], orng), view(o[:ay], orng), view(o[:az], orng), dn, view(o[:px], orng), view(o[:py], orng),
                       view(o[:pz], orng), c.phi, c.pkey, c.pslot, c.nkey, N, fac, Int32(hier.B), Int32(lev.ng), Int32(lev.nd), Int32(lev.stride); ndrange = nr)
                _psg_stamp_k!(be)(view(o[:gst], orng), dn, cur, true; ndrange = nr)
            end
        end
        KA.synchronize(be)
        _psg_ctx_free!(ctxs); empty!(ctxof)
    end
    ps.poison && _ps_check_poison(ps)
    return nothing
end
