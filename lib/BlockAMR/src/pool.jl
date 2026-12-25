# pool.jl — the per-level block pool and the hierarchy.
#
# Each Level owns one flat device array PER VARIABLE, slot-strided: block `s`'s
# field occupies elements (s−1)·stride+1 : s·stride, reshaped (nd,nd,nd) with
# ghosts inline (nd = B+2ng).  R→O double buffering (`D` … `Ge` vs `Do` … `Geo`):
# the hydro reads R and writes O; the intact R state is what makes recompute-reflux
# exact and coarse-ghost time interpolation free.  Slots are recycled through a
# free-list; growth reallocates (all device job tables are rebuilt after any
# regrid, never held across growth).
#
# Per-block f32 scale tables (Dsc/Ssc/Esc) live here from day one but stay 1.0
# until the f16 phase — the f32 validation phases run through the same code path.

"Aligned slot stride (elements): (B+2ng)³ rounded up to a multiple of 64."
_slot_stride(nd::Int) = ((nd^3 + 63) ÷ 64) * 64

# ── slim pools (opt-in: BAM_SLIM=1 / `slim_pools!(true)`) ───────────────────────────────────────────────────────────────
# Memory-neutral physics: (1) the O ping-pong twins (6 gas + nsp species pools) become ONE set shared by every level
# (they are dead outside a level's own two-stage RK2 hydro step, and the parent-first scheme keeps the NEW state in the
# R-sized arrays during the children's steps), (2) the chemistry scratch is shared, (3) a level's pools are trimmed to its
# live count after a regrid compaction.  Requires the RK2 scheme with parent-first level steps (checked at the step).
const SLIM_POOLS = Ref(get(ENV, "BAM_SLIM", "0") == "1")
slim_pools!(on::Bool = true) = (SLIM_POOLS[] = on)
"Bit mask of the slim features (debugging switch `BAM_SLIM_PARTS`): 1 shared O twins, 2 pool trimming after regrid, 4 shared tier-shift scratch, 8 shared chemistry scratch, 16 regrid memory gentleness (pre-sized level creation, parent-first stash freed at regrid, level-by-level cascade)."
const SLIM_PARTS = Ref(31)
_slim_on(bit::Int) = SLIM_POOLS[] && (SLIM_PARTS[] & bit) != 0
mutable struct SharedO; gas::Vector{Any}; sp::Vector{Any}; levs::Vector{WeakRef}; end
const _SHARED_O = Dict{Any,SharedO}()
"number of times the shared O set was replaced while at least one level was in the middle of its own step"
const SLIM_REGROWN = Ref(0)
const _SHARED_SCRATCH = Dict{Any,Any}()
"Finalize unreachable device arrays and return the allocator's cached blocks (CUDA: GC + reclaim; CPU: no-op)."
device_reclaim!(be) = nothing
device_reclaim!(be, site::AbstractString) = device_reclaim!(be)
# M21 S2b: explicit collections by call site: site => [calls, seconds]; full collections and young collections are separate sites ("<site>/full", "<site>/young")
const GCSITES = Dict{String,Vector{Float64}}()
function gc_site!(site::AbstractString, full::Bool)
    t0 = time(); GC.gc(full); v = get!(() -> zeros(2), GCSITES, string(site, full ? "/full" : "/young")); v[1] += 1; v[2] += time() - t0
    return nothing
end
reset_gc_sites!() = empty!(GCSITES)
"A device scratch array of ≥ n elements shared by every level of backend `be` (contents are transient)."
function shared_scratch(be, tag::Symbol, ::Type{T}, n::Integer) where {T}
    k = (be, tag, T)
    a = get(_SHARED_SCRATCH, k, nothing)
    if a === nothing || length(a) < n
        a === nothing || finalize(a)
        delete!(_SHARED_SCRATCH, k)
        a = device_zeros(be, T, (Int(n),)); _SHARED_SCRATCH[k] = a
    end
    return a
end

mutable struct Level{V<:AbstractVector,U<:AbstractVector{UInt16},
                     F<:AbstractVector{Float32},I<:AbstractVector{Int32}}
    l        :: Int
    B        :: Int
    ng       :: Int
    nd       :: Int                      # B + 2ng
    stride   :: Int                      # aligned nd³
    P        :: Origin                   # level period (cells/axis)
    th       :: Int                      # tilemap tile size = B ÷ 2 (level cells)
    cap      :: Int
    nsp      :: Int
    be       :: Any
    # ── host topology ──
    meta     :: Vector{BlockMeta}
    live     :: Vector{Int32}            # dense launch-order slot list
    freelist :: Vector{Int32}
    tilemap  :: Dict{Origin,Vector{Int32}}   # tile coord → slots whose grown bbox overlaps
    byorigin :: Dict{Origin,Int32}
    # ── device state: R buffers + O ping-pong twins ──
    D::V;  S1::V;  S2::V;  S3::V;  Tau::V;  Ge::V
    Do::V; S1o::V; S2o::V; S3o::V; Tauo::V; Geo::V
    sp       :: Vector{U}
    spo      :: Vector{U}
    # per-cell f32 sigma-delta residuals for the u16 species stores (X units):
    # every encode carries the sub-quantum remainder forward, so slow advective /
    # chemical X changes are never FROZEN by the codec quantum.  (The freeze was
    # the fH2/xe pump: a sub-quantum update re-encodes to the unchanged code, so
    # the stored species mass becomes X_old·ρ_new — under compression at an
    # X-peak that rectifies into systematic species-mass creation ∝ λ·F·∇X.)
    # ONE accumulator per cell per species, shared by all writers; NOT ping-
    # ponged in swap_buffers! — it follows the cell, not the R/O buffer.
    spr      :: Vector{F}
    # ── per-block power-of-two f32 scales (identity until the f16 phase) ──
    # Dsc=D, Ssc=S1..S3, Esc=Tau (TOTAL energy), Gsc=Ge (internal energy).  Ge has
    # its OWN scale (not shared with Tau): in a cold kinetic-dominated core Tau≫Ge,
    # so a shared scale windows to Tau and crushes Ge into the f16 sub-normal floor
    # (garbage temperature).  A separate Gsc keeps Ge on its own [1,2) window.
    Dsc::F; Ssc::F; Esc::F; Gsc::F
    # ── gravity: level potential + rhs + particle-deposit pools (f32, ghosts inline) ──
    phi::F; rhs::F; dm::F
    live_d   :: I                        # device copy of `live`
    tabs     :: Dict{Symbol,Any}         # device RectJobTables; rebuilt at regrid only
end

# typed table accessors: `tabs` is Dict{Symbol,Any}, so bare lookups make every
# downstream kernel launch a dynamic dispatch (~1 ms/launch measured on the
# gravity solve path).  The Level type parameters pin the concrete types.
@inline _tabt(lev::Level{V,U,F,I}, k::Symbol) where {V,U,F,I} =
    lev.tabs[k]::RectJobTable{I}
@inline _tabi(lev::Level{V,U,F,I}, k::Symbol) where {V,U,F,I} = lev.tabs[k]::I
@inline _tabf(lev::Level{V,U,F,I}, k::Symbol) where {V,U,F,I} = lev.tabs[k]::F

gasfields(lev::Level)   = (lev.D, lev.S1, lev.S2, lev.S3, lev.Tau, lev.Ge)
gasfields_o(lev::Level) = (lev.Do, lev.S1o, lev.S2o, lev.S3o, lev.Tauo, lev.Geo)
"Per-field scale-class vectors, field order (D,S1,S2,S3,Tau,Ge)."
classes(lev::Level)     = (lev.Dsc, lev.Ssc, lev.Ssc, lev.Ssc, lev.Esc, lev.Gsc)

"Swap the R and O gas/species buffers (after a level substep)."
function swap_buffers!(lev::Level)
    _isstreamed(lev) && _st_unsupported("swap_buffers!")
    _slim_is(lev) && error("swap_buffers!: the O twins of a slim-pool level are the shared scratch (slim pools support only the RK2 scheme)")
    isempty(lev.Do) && return nothing        # gravity_only: no O-twins → nothing to swap
    lev.D, lev.Do = lev.Do, lev.D;   lev.S1, lev.S1o = lev.S1o, lev.S1
    lev.S2, lev.S2o = lev.S2o, lev.S2; lev.S3, lev.S3o = lev.S3o, lev.S3
    lev.Tau, lev.Tauo = lev.Tauo, lev.Tau; lev.Ge, lev.Geo = lev.Geo, lev.Ge
    lev.sp, lev.spo = lev.spo, lev.sp
    return nothing
end

function Level(; l::Int, B::Int, ng::Int = 2, nbase::NTuple{3,Int}, be,
                 T::Type = Float32, nsp::Int = 0, cap0::Int = 8,
                 gravity_only::Bool = false)
    @assert B % 2 == 0 && B >= 2ng "B must be even and ≥ 2ng"
    @assert all(nbase .% B .== 0) "nbase must be divisible by B"
    nd = B + 2ng; stride = _slot_stride(nd)
    P  = level_period(nbase, l); th = B ÷ 2
    # ADR-0009 S3: under `defer_pools` (memory mode :stream) a NEW level is born with zero-length pools (they stay
    # zero-length through growth): its topology and tables are built on the host, its data is born in pinned host memory
    # by `stream_level!` — a level larger than the device can be created.
    dfr = _DEFER_POOLS[]
    cp0 = dfr ? 0 : cap0
    zed() = device_zeros(be, T, (cp0 * stride,))
    # gravity_only (DM/gravity runs): the 5 momentum/energy R fields + all 6 O-twins
    # are NEVER touched (no hydro advance) — allocate them ZERO-SIZE so they never
    # cost device RAM.  D is kept (the Poisson rhs reads it, =0 with no gas).  The
    # regrid/compact/prolong paths skip zero-length gas fields (isempty guards).
    gz() = gravity_only ? device_zeros(be, T, (0,)) : zed()
    zu()  = (gravity_only ? device_zeros(be, UInt16, (0,)) : device_zeros(be, UInt16, (cp0 * stride,)))
    zf()  = (gravity_only ? device_zeros(be, Float32, (0,)) : device_zeros(be, Float32, (cp0 * stride,)))
    ones32(n) = to_device(be, ones(Float32, n), Float32)
    lev = Level{typeof(zed()),typeof(zu()),typeof(ones32(1)),typeof(to_device(be, Int32[], Int32))}(
        l, B, ng, nd, stride, P, th, cap0, nsp, be,
        [BlockMeta() for _ in 1:cap0], Int32[], Int32[],
        Dict{Origin,Vector{Int32}}(), Dict{Origin,Int32}(),
        zed(), gz(), gz(), gz(), gz(), gz(),
        gz(), gz(), gz(), gz(), gz(), gz(),
        [zu() for _ in 1:nsp], [zu() for _ in 1:nsp],
        [zf() for _ in 1:nsp],
        ones32(cap0), ones32(cap0), ones32(cap0), ones32(cap0),
        device_zeros(be, Float32, (cp0 * stride,)),
        device_zeros(be, Float32, (cp0 * stride,)),
        device_zeros(be, Float32, (0,)),     # dm: lazy — only levels that deposit pay for it
        to_device(be, Int32[], Int32), Dict{Symbol,Any}())
    dfr && (lev.tabs[:deferred] = gravity_only)
    # out-of-core: pools are born host-preferred so allocation + checkpoint
    # restore land in host RAM (not device) — prefetch_level! pulls the working
    # set to the GPU per advance.  No-op unless memory_mode() === :managed.
    advise_level_host!(lev)
    _slim_adopt!(lev)
    return lev
end

const _DEFER_POOLS = Ref(false)
"""
    defer_pools(f)

Run `f()` with new levels born pool-less (memory mode `:stream` only): `ensure_level!`/`add_block!` inside `f` build
topology and host tables without allocating device pools; `stream_level!` then creates the level's data in pinned
host memory (zero-initialised; fill it with `stream_map!`).
"""
function defer_pools(f)
    memory_mode() === :stream || error("defer_pools: memory mode :stream required")
    _DEFER_POOLS[] = true
    try
        return f()
    finally
        _DEFER_POOLS[] = false
    end
end

_slim_is(lev::Level) = get(lev.tabs, :slimO, false) === true

"Make `lev` use the backend-wide shared O twins (no-op unless `SLIM_POOLS[]`, and for gravity-only / pool-less levels)."
function _slim_adopt!(lev::Level)
    (_slim_on(1) && !_slim_is(lev) && !isempty(lev.Do) && !haskey(lev.tabs, :deferred)) || return false
    be = lev.be; T = eltype(lev.Do)
    so = get!(() -> SharedO(Any[], Any[], WeakRef[]), _SHARED_O, be)
    n = lev.cap * lev.stride
    if isempty(so.gas)
        so.gas = Any[device_zeros(be, T, (n,)) for _ in 1:6]
        so.sp  = Any[device_zeros(be, UInt16, (n,)) for _ in 1:lev.nsp]
    end
    push!(so.levs, WeakRef(lev)); lev.tabs[:slimO] = true
    _slim_ensure!(so, lev, n)
    _slim_point!(lev, so)
    return true
end
function _slim_point!(lev::Level, so::SharedO)
    lev.Do, lev.S1o, lev.S2o, lev.S3o, lev.Tauo, lev.Geo = so.gas
    lev.spo = typeof(lev.spo)(so.sp)
    return nothing
end
"Grow the shared O set to ≥ n elements and re-point every level that uses it (finalizing the old arrays)."
function _slim_ensure!(so::SharedO, lev::Level, n::Int)
    length(so.gas[1]) >= n && return nothing
    be = lev.be; T = eltype(so.gas[1]); nn = max(n, cld(21 * length(so.gas[1]), 20))
    # the O twins are dead scratch (zero-filled on growth, never copied): replace them ONE ARRAY AT A TIME and
    # free each old array before allocating the next, so the grow costs one extra array (≈ 0.4 GiB at 46 k blocks)
    # instead of a full second set of 9 (3.5 GiB), the transient that tipped the cap-19 regrid into OOM.  The levels
    # are re-pointed afterwards; nothing reads the set in between.
    for i in eachindex(so.gas)
        old = so.gas[i]; so.gas[i] = nothing; finalize(old)
        so.gas[i] = device_zeros(be, T, (nn,))
    end
    for i in eachindex(so.sp)
        old = so.sp[i]; so.sp[i] = nothing; finalize(old)
        so.sp[i] = device_zeros(be, UInt16, (nn,))
    end
    filter!(w -> w.value !== nothing, so.levs)
    # a level in the middle of its own step (`_pf_arrange!`) holds its NEW state in the O fields until its children are done: never re-point it (its new state would be lost and the
    # restore would make the shared scratch its R pool); `_pf_restore!` points it at the current shared set
    any(w -> haskey(w.value.tabs, :pf_arranged), so.levs) && (SLIM_REGROWN[] += 1)
    for w in so.levs; haskey(w.value.tabs, :pf_arranged) || _slim_point!(w.value, so); end
    return nothing
end
"""
    _pools_check(hier, site)

Invariants of the resident levels' pools (array lengths and identities only, no device work): every R-side pool holds exactly `cap` slots, no array serves two purposes, and no R pool is one
of the shared slim O twins.  An error names the level and the field.
"""
function _pools_check(hier, site::AbstractString)
    so = get(_SHARED_O, hier.be, nothing)
    seen = IdDict{Any,String}()
    so === nothing || for (i, a) in enumerate(Iterators.flatten((so.gas, so.sp))); seen[a] = "shared O twin $i"; end
    for lev in hier.levels
        if !isempty(lev.live) && _isstreamed(lev)            # tables and masks sized by `cap` must cover every host slot
            ns = _stream(lev).shared[:nslot]::Int
            ns <= lev.cap || error("$site: streamed level $(lev.l) (live $(length(lev.live)), cap $(lev.cap), segments $(haskey(lev.tabs, :seg))) has $ns host slots")
        end
        (isempty(lev.live) || isempty(lev.D) || _isstreamed(lev) || haskey(lev.tabs, :deferred)) && continue
        n = lev.cap * lev.stride
        chk(nm, a) = begin
            isempty(a) && return
            st = "$site: level $(lev.l) (live $(length(lev.live)), cap $(lev.cap), slim $(_slim_is(lev))) pool $nm"
            length(a) == n || error("$st has $(length(a) / lev.stride) slots")
            haskey(seen, a) && error("$st is also $(seen[a])")
            seen[a] = "level $(lev.l) $nm"
        end
        for k in (:D, :S1, :S2, :S3, :Tau, :Ge, :phi, :rhs, :dm); chk(k, getfield(lev, k)); end
        for (i, a) in enumerate(lev.sp); chk("sp$i", a); end
        for (i, a) in enumerate(lev.spr); chk("spr$i", a); end
        for k in (:Dsc, :Ssc, :Esc, :Gsc)
            length(getfield(lev, k)) == lev.cap || error("$site: level $(lev.l) scale $k has $(length(getfield(lev, k))) entries, cap $(lev.cap)")
        end
    end
    return nothing
end
"Current element count of the shared O set of backend `be` (0 if none)."
slim_shared_elems(be) = (so = get(_SHARED_O, be, nothing); so === nothing || isempty(so.gas) ? 0 : length(so.gas[1]))

# ── slot management ───────────────────────────────────────────────────────────
"Grow every device array of `lev` to `newcap` slots, preserving existing data."
function _grow!(lev::Level, newcap::Int)
    T = eltype(lev.D); n_old = lev.cap * lev.stride; n_new = newcap * lev.stride
    # finalize the old array NOW: at production scale (20+ GB of pools) waiting
    # for GC to reclaim each superseded field is what turns a 1 GB grow into an
    # OOM (stream-ordered, so the pending copy completes first).
    # managed: advise the new pool host-resident BEFORE the copy so a grow while
    # oversubscribed never piles the fresh array onto the device (no-op in :device)
    # gravity_only zero-size pools stay zero-size through grows (never allocated)
    grow(a) = length(a) == 0 ? a :
              (b = device_zeros(lev.be, eltype(a), (n_new,)); advise_host!(b);
               copyto!(view(b, 1:n_old), view(a, 1:n_old)); finalize(a); b)
    sh = _slim_is(lev)
    lev.D  = grow(lev.D);  lev.S1 = grow(lev.S1); lev.S2 = grow(lev.S2)
    lev.S3 = grow(lev.S3); lev.Tau = grow(lev.Tau); lev.Ge = grow(lev.Ge)
    if sh            # slim: the O twins are the shared set (grown below), never this level's private arrays
        _slim_ensure!(_SHARED_O[lev.be], lev, n_new)
    else
        lev.Do = grow(lev.Do); lev.S1o = grow(lev.S1o); lev.S2o = grow(lev.S2o)
        lev.S3o = grow(lev.S3o); lev.Tauo = grow(lev.Tauo); lev.Geo = grow(lev.Geo)
    end
    lev.sp  = [grow(a) for a in lev.sp]
    sh || (lev.spo = [grow(a) for a in lev.spo])
    lev.spr = [grow(a) for a in lev.spr]
    growsc(a) = (b = to_device(lev.be, ones(Float32, newcap), Float32);
                 copyto!(view(b, 1:lev.cap), view(a, 1:lev.cap)); b)
    lev.Dsc = growsc(lev.Dsc); lev.Ssc = growsc(lev.Ssc); lev.Esc = growsc(lev.Esc); lev.Gsc = growsc(lev.Gsc)
    lev.phi = grow(lev.phi); lev.rhs = grow(lev.rhs)
    length(lev.dm) > 0 && (lev.dm = grow(lev.dm))      # dm is lazy (deposit levels only)
    append!(lev.meta, [BlockMeta() for _ in 1:(newcap - lev.cap)])
    lev.cap = newcap
    advise_level_host!(lev)          # out-of-core: grown pools stay host-preferred
    return nothing
end

"""
    reserve!(lev, cap)

Pre-grow a level's pools to `cap` slots in ONE allocation. Restoring a large
checkpoint otherwise triggers ~log₁.₂₅(N) incremental `_grow!`s, each copying
the growing pool — and under managed oversubscription those unified→unified
copies thrash the pager to a standstill. Pre-sizing to the known final count
makes the restore a single clean allocation per level.
"""
reserve!(lev::Level, cap::Int) = (cap > lev.cap && _grow!(lev, cap); lev)

"""
    shrink_pools!(lev; slack = 1.10) -> Bool

Trim a level's pools to `ceil(slack · nlive)` slots after a compaction (live = 1:n, empty freelist), returning the
slot slack that regrid churn left behind (each regrid creates the new blocks before the old are freed, and `cap` only
ever grew).  Pure storage: slot contents/order are untouched; device tables hold slot ids < n.  A no-op unless
slim pools are on and the level is dense.
"""
function shrink_pools!(lev::Level; slack::Real = 1.10)
    _slim_on(2) || return false
    n = length(lev.live); newcap = max(Int(cld(round(Int, slack * 1000 * n), 1000)), n + 8, 8)
    (newcap < lev.cap && isempty(lev.freelist) && (n == 0 || Int(maximum(lev.live)) == n)) || return false
    (haskey(lev.tabs, :deferred) || _isstreamed(lev)) && return false
    n_new = newcap * lev.stride
    shr(a) = length(a) == 0 ? a : (b = device_zeros(lev.be, eltype(a), (n_new,)); copyto!(b, 1, a, 1, n_new); finalize(a); b)
    lev.D = shr(lev.D); lev.S1 = shr(lev.S1); lev.S2 = shr(lev.S2); lev.S3 = shr(lev.S3); lev.Tau = shr(lev.Tau); lev.Ge = shr(lev.Ge)
    if !_slim_is(lev)
        lev.Do = shr(lev.Do); lev.S1o = shr(lev.S1o); lev.S2o = shr(lev.S2o); lev.S3o = shr(lev.S3o); lev.Tauo = shr(lev.Tauo); lev.Geo = shr(lev.Geo)
        lev.spo = [shr(a) for a in lev.spo]
    end
    lev.sp = [shr(a) for a in lev.sp]; lev.spr = [shr(a) for a in lev.spr]
    lev.phi = shr(lev.phi); lev.rhs = shr(lev.rhs)
    length(lev.dm) > 0 && (lev.dm = shr(lev.dm))
    shrsc(a) = (b = to_device(lev.be, ones(Float32, newcap), Float32); copyto!(b, 1, a, 1, newcap); finalize(a); b)
    lev.Dsc = shrsc(lev.Dsc); lev.Ssc = shrsc(lev.Ssc); lev.Esc = shrsc(lev.Esc); lev.Gsc = shrsc(lev.Gsc)
    resize!(lev.meta, newcap)
    for k in (:chembuf, :chembufhd, :chembuf32); haskey(lev.tabs, k) && delete!(lev.tabs, k); end
    for k in (:stash, :phi0, 1, 2); st = pop!(PFCACHE, (objectid(lev), k), nothing); st === nothing || _pf_free!(st); end
    lev.cap = newcap
    return true
end
_pf_free!(a::AbstractArray) = (finalize(a); nothing)
_pf_free!(st::NamedTuple) = (foreach(_pf_free!, st.f); foreach(_pf_free!, st.sp); nothing)
_pf_free!(x) = nothing

function alloc_slot!(lev::Level)::Int32
    isempty(lev.freelist) || return pop!(lev.freelist)
    s = Int32(length(lev.live) + length(lev.freelist) + 1)
    # 1.25× growth: 2× doubling at production caps (~65k slots × ~8k stride)
    # overshoots by tens of GB and tipped the 256³ lmax=6 run into OOM.
    s > lev.cap && _grow!(lev, max(cld(5 * lev.cap, 4), Int(s)))
    return s
end

"Refresh the device copy of the live-slot list (after any live-list change)."
sync_live!(lev::Level) = (lev.live_d = to_device(lev.be, lev.live, Int32); nothing)

# ── tilemap registration ─────────────────────────────────────────────────────
"Tiles (wrapped) covered by the ghost-grown bbox [origin−ng, origin+B+ng)."
function _covered_tiles(f, lev::Level, origin::Origin)
    nt = ntuple(d -> Int(lev.P[d] ÷ lev.th), 3)          # tiles per axis (P divisible by th)
    rng = ntuple(3) do d
        lo = Int128(origin[d]) - lev.ng
        hi = Int128(origin[d]) + lev.B + lev.ng - 1
        fld(lo, lev.th):fld(hi, lev.th)
    end
    for tk in rng[3], tj in rng[2], ti in rng[1]
        f((wrapc(Int128(ti), UInt128(nt[1])), wrapc(Int128(tj), UInt128(nt[2])),
           wrapc(Int128(tk), UInt128(nt[3]))))
    end
end

function _register!(lev::Level, s::Int32)
    m = lev.meta[s]
    _covered_tiles(lev, m.origin) do key
        push!(get!(Vector{Int32}, lev.tilemap, key), s)
    end
    lev.byorigin[m.origin] = s
    return nothing
end

function _unregister!(lev::Level, s::Int32)
    m = lev.meta[s]
    _covered_tiles(lev, m.origin) do key
        v = get(lev.tilemap, key, nothing)
        v === nothing && return
        deleteat!(v, findall(==(s), v))
        isempty(v) && delete!(lev.tilemap, key)
    end
    delete!(lev.byorigin, m.origin)
    return nothing
end

"""
    lattice_neighbors(lev, origin, B) -> Vector{Int32}

Live slots of the ≤26 B-lattice neighbours of the block at `origin` (all block
origins are lattice-aligned — the clusterer guarantee — so neighbour lookup is
26 O(1) `byorigin` hits instead of a tilemap walk).  Includes the block itself
in the periodic self-wrap sense the sibling builder expects (caller filters).
"""
lattice_neighbors(lev::Level, origin::Origin, B::Int) =
    lattice_neighbors!(Int32[], lev, origin, B)

"""In-place `lattice_neighbors`: fills a caller-owned `out` (reused across the
sibling builders' per-block loop to avoid a Vector alloc per block)."""
function lattice_neighbors!(out::Vector{Int32}, lev::Level, origin::Origin, B::Int)
    empty!(out)
    for dk in -1:1, dj in -1:1, di in -1:1
        o = (wrapc(Int128(origin[1]) + di * B, lev.P[1]),
             wrapc(Int128(origin[2]) + dj * B, lev.P[2]),
             wrapc(Int128(origin[3]) + dk * B, lev.P[3]))
        s = get(lev.byorigin, o, Int32(0))
        s != 0 && !(s in out) && push!(out, s)
    end
    return out
end

"O(1) owner of the block-lattice cell containing level cell `q` (0 if none)."
lattice_owner(lev::Level, q::NTuple{3,UInt128}, B::Int) =
    get(lev.byorigin, ntuple(d -> (q[d] ÷ UInt128(B)) * UInt128(B), 3), Int32(0))

"""
    overlapping_blocks(lev, lo, len) -> Vector{Int32}

Live slots whose ACTIVE region [origin, origin+B) overlaps the (wrapped) query
box `[lo, lo+len)` given in level-`lev.l` cells (`lo` signed Int128, may be
negative or beyond the period).  Exact; periodic.
"""
overlapping_blocks(lev::Level, lo::NTuple{3,Int128}, len::NTuple{3,Int}) =
    overlapping_blocks!(Int32[], lev, lo, len)

# In-place twin: fills a caller-owned `out` (dedup is a linear `s in out` scan —
# overlap result sets are tiny, so a reusable Vector beats a per-call `Set`).
# Lets the table builders reuse one buffer across their (hundreds of thousands
# of) queries instead of allocating a Vector+Set each time.
function overlapping_blocks!(out::Vector{Int32}, lev::Level,
                             lo::NTuple{3,Int128}, len::NTuple{3,Int})
    empty!(out)
    nt  = ntuple(d -> Int(lev.P[d] ÷ lev.th), 3)
    rng = ntuple(d -> fld(lo[d], lev.th):fld(lo[d] + len[d] - 1, lev.th), 3)
    low = ntuple(d -> wrapc(lo[d], lev.P[d]), 3)
    for tk in rng[3], tj in rng[2], ti in rng[1]
        key = (wrapc(Int128(ti), UInt128(nt[1])), wrapc(Int128(tj), UInt128(nt[2])),
               wrapc(Int128(tk), UInt128(nt[3])))
        for s in get(lev.tilemap, key, Int32[])
            s in out && continue
            m = lev.meta[s]
            ok = true
            for d in 1:3
                overlap1(low[d], len[d], m.origin[d], lev.B, lev.P[d]) || (ok = false; break)
            end
            ok && push!(out, s)
        end
    end
    return out
end

# ── the hierarchy ─────────────────────────────────────────────────────────────
mutable struct AMRHierarchy{L<:Level}
    levels :: Vector{L}                  # levels[l+1] = AMR level l
    B      :: Int
    ng     :: Int
    nbase  :: NTuple{3,Int}
    box    :: Float64
    Lcap   :: Int
    be     :: Any
    besym  :: Symbol
    gamma  :: Float64
    cfl    :: Float64
    λ      :: Float32
    nstep  :: Vector{Int64}              # per-level substep counters (exact time)
    scheme :: Symbol                     # hydro integrator: :rk2 (oracle) | :ctu (perf)
    phi_periodic :: Bool                 # the gravitational potential is periodic with the box (false: isolated root); set by `set_phi_periodic!`
end
AMRHierarchy{L}(levels, B, ng, nbase, box, Lcap, be, besym, gamma, cfl, λ, nstep, scheme) where {L<:Level} =
    AMRHierarchy{L}(levels, B, ng, nbase, box, Lcap, be, besym, gamma, cfl, λ, nstep, scheme, true)

"""
    set_phi_periodic!(hier, flag) -> hier

Whether the potential is periodic with the box (default) or that of an isolated root.  It decides whether a level that occupies a whole
axis couples its two ends in the multigrid: with an isolated root they are separate boundaries (Dirichlet values from the parent), and a
level covering the box would otherwise pose a periodic problem that has no solution for a source with a non-zero mean.  The level's own
potential is then not copied through the box faces either: its ghosts beyond a face keep the ring prolonged from the parent.
Limitation: that ring, like the root's own ghosts, still samples the root potential at the periodic image, so a level that reaches the box
face of an isolated root has wall values off by the difference of the root potential between the two faces.
"""
function set_phi_periodic!(hier::AMRHierarchy, flag::Bool)
    hier.phi_periodic == flag && return hier
    any(lev -> haskey(lev.tabs, :stream), hier.levels) && error("set_phi_periodic!: set it before a level is streamed (its multigrid tables exist already)")
    hier.phi_periodic = flag
    for (i, lev) in enumerate(hier.levels)
        _ensure_tables!(hier, i - 1)                     # an asynchronous build of the old tables must not be installed later
        delete!(lev.tabs, :bsmg); delete!(lev.tabs, :bsmg_host); delete!(lev.tabs, :sibphi)
    end
    return hier
end

level_dx(hier::AMRHierarchy, l::Int) = hier.box / (hier.nbase[1] * exp2(l))
lmax(hier::AMRHierarchy) = findlast(lv -> !isempty(lv.live), hier.levels) - 1

# The step is cfl·dx/(max(|vx|,|vy|,|vz|)+c_s): for gas at rest the Courant numbers of the three axes add to 3·cfl, and the unsplit
# RK2 + piecewise-linear scheme is unstable above 1 (test_cfl_limit.jl).  An error, never a silent clamp.
_check_cfl(scheme::Symbol, cfl) = (scheme === :rk2 && cfl > 1/3) ?
    error("cfl = $cfl is unstable for the unsplit RK2 scheme in 3D (limit 1/3)") : nothing

function AMRHierarchy(; nbase::NTuple{3,Int}, box::Real = 1.0, B::Int = 16,
                        ng::Int = 2, backend::Symbol = :cpu, T::Type = Float32,
                        nsp::Int = 0, Lcap::Int = 60, gamma::Real = 5/3,
                        cfl::Real = 0.3, cap0::Int = 8, scheme::Symbol = :rk2,
                        gravity_only::Bool = false)
    @assert scheme in (:rk2, :ctu) "scheme must be :rk2 or :ctu"
    _check_cfl(scheme, cfl)
    be = BlockAMR.backend(backend)
    lev0 = Level(; l = 0, B, ng, nbase, be, T, nsp, cap0, gravity_only)
    AMRHierarchy{typeof(lev0)}([lev0], B, ng, nbase, Float64(box), Lcap, be, backend,
                               Float64(gamma), Float64(cfl), 1.0f0, Int64[0], scheme)
end

"Extend `hier.levels` (and `nstep`) so AMR level `l` exists."
function ensure_level!(hier::AMRHierarchy, l::Int)
    @assert l <= hier.Lcap "level $l exceeds Lcap=$(hier.Lcap)"
    while length(hier.levels) < l + 1
        ln = length(hier.levels)             # next AMR level index
        push!(hier.levels, Level(; l = ln, B = hier.B, ng = hier.ng,
                                   nbase = hier.nbase, be = hier.be,
                                   T = eltype(hier.levels[1].D),
                                   nsp = hier.levels[1].nsp, cap0 = 8,
                                   gravity_only = isempty(hier.levels[1].Do)))  # inherit from base
        push!(hier.nstep, 0)
    end
    return hier.levels[l + 1]
end

"Tile all of level 0 with (nbase÷B)³ base blocks (standalone runs; topgrid shadow later)."
function init_base_level!(hier::AMRHierarchy)
    lev = hier.levels[1]
    nb  = hier.nbase .÷ hier.B
    for k in 0:nb[3]-1, j in 0:nb[2]-1, i in 0:nb[1]-1
        org = (UInt128(i * hier.B), UInt128(j * hier.B), UInt128(k * hier.B))
        s = alloc_slot!(lev)
        lev.meta[s] = BlockMeta(org, Int32(0), (Int16(0), Int16(0), Int16(0)), FLAG_ALIVE)
        push!(lev.live, s); _register!(lev, s)
    end
    sync_live!(lev)
    return lev
end

"""
    add_block!(hier, l, parent_slot, offset) -> slot

Create a level-`l` (≥1) block placed at integer `offset` (whole parent active
cells, each component in `0:B−B÷2`) inside parent block `parent_slot` of level
`l−1`.  The child covers B÷2 parent cells and B³ own cells.
"""
function add_block!(hier::AMRHierarchy, l::Int, parent_slot::Integer,
                    offset::NTuple{3,<:Integer}; sync::Bool = true)
    @assert l >= 1 "level-0 blocks come from init_base_level!/the topgrid shadow"
    lev  = ensure_level!(hier, l)
    plev = hier.levels[l]
    Bh   = hier.B - hier.B ÷ 2
    all(0 .<= offset .<= Bh) || error("offset $offset outside 0:$Bh")
    pm  = plev.meta[Int32(parent_slot)]
    @assert isalive(pm) "parent slot $parent_slot is not alive"
    off = ntuple(d -> Int16(offset[d]), 3)
    org = child_origin(pm.origin, off, lev.P)
    haskey(lev.byorigin, org) && error("block at origin $org already exists on level $l")
    s = haskey(lev.tabs, :seg) ? seg_alloc_slot!(lev, org) : alloc_slot!(lev)      # layout (a) S1: a segmented level allocates inside its Morton chunk
    lev.meta[s] = BlockMeta(org, Int32(parent_slot), off, FLAG_ALIVE | FLAG_NEW)
    push!(lev.live, s); _register!(lev, s); sync && sync_live!(lev)
    return s
end

# `sync=false` defers the (O(nlive)) device upload of `live` — the caller batches
# many add/remove and calls sync_live! ONCE.  `defer_live=true` additionally skips
# the O(nlive) `findall`+`deleteat!` scan (caller rebuilds `live` in one filter!),
# turning a bulk regrid from O(blocks²) to O(blocks).
function remove_block!(hier::AMRHierarchy, l::Int, slot::Integer;
                       sync::Bool = true, defer_live::Bool = false)
    lev = hier.levels[l + 1]
    s = Int32(slot)
    @assert isalive(lev.meta[s])
    _unregister!(lev, s)
    haskey(lev.tabs, :seg) && seg_free_slot!(lev, s)          # layout (a) S1: the hole goes back to its chunk (never to `freelist`)
    lev.meta[s].flags = 0x00
    defer_live || deleteat!(lev.live, findall(==(s), lev.live))
    haskey(lev.tabs, :seg) || push!(lev.freelist, s)
    sync && sync_live!(lev)
    return nothing
end

# ── views + nesting validator ─────────────────────────────────────────────────
"3-D view of one block's field (`:D`, `:S1`, …, `:Ge`, `:Do`, …) — host or device."
function blockview(lev::Level, slot::Integer, f::Symbol)
    a = getfield(lev, f)
    r = (Int(slot) - 1) * lev.stride
    reshape(view(a, r+1:r+lev.nd^3), lev.nd, lev.nd, lev.nd)
end

"""
    check_nesting(hier) -> Bool

Validate the proper-nesting invariant: every level-l (≥1) block's active region,
grown by 1 parent cell per side, is covered by the union of level-(l−1) active
regions.  (⇒ fine ghosts always prolong from l−1 only; no interface level jumps.)
"""
function check_nesting(hier::AMRHierarchy; verbose::Bool = false)
    for l in 1:length(hier.levels)-1
        lev = hier.levels[l + 1]; plev = hier.levels[l]
        for s in lev.live
            m = lev.meta[s]
            lo = ntuple(d -> fld(Int128(m.origin[d]), 2) - 1, 3)
            hi = ntuple(d -> cld(Int128(m.origin[d]) + lev.B, 2) + 1, 3)
            boxes = IBox[(lo, hi)]
            plen  = ntuple(d -> Int(hi[d] - lo[d]), 3)
            for ps in overlapping_blocks(plev, lo, plen)
                pm = plev.meta[ps]
                # subtract every periodic image of the parent's active region
                imgs = ntuple(d -> axis_images(lo[d], plen[d], Int128(pm.origin[d]),
                                               plev.B, Int128(plev.P[d])), 3)
                for i1 in imgs[1], i2 in imgs[2], i3 in imgs[3]
                    blo = (i1[1], i2[1], i3[1])
                    bhi = (i1[1] + i1[2], i2[1] + i2[2], i3[1] + i3[2])
                    boxes = reduce(vcat, (subtract_box(bx, (blo, bhi)) for bx in boxes);
                                   init = IBox[])
                end
                isempty(boxes) && break
            end
            if !isempty(boxes)
                verbose && @warn "nesting violation" level=l slot=s origin=m.origin uncovered=boxes
                return false
            end
        end
    end
    return true
end

# ── recycled-slot hygiene ─────────────────────────────────────────────────────
@kernel function _zero_slots_k!(A, @Const(slots), stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    b = t0 ÷ stride; c = t0 % stride
    @inbounds A[(slots[b + Int32(1)] - Int32(1)) * stride + c + Int32(1)] =
        zero(eltype(A))
end

"""
    zero_slots!(lev, slots)

Zero the FULL slot storage (ghosts included) of `slots` in every pool of `lev`.
A recycled freelist slot carries a DEAD block's f16 data; between block creation
and the deferred table rebuild there are readers that see it raw — the news
prolongation stencil reads one cell into the PARENT's ghost ring (a new parent's
ring is recycled garbage when parent and child levels rebuild in the same
regrid), and the children's Dirichlet φ refill reads parent φ ghosts likewise.
"""
function zero_slots!(lev::Level, slots::Vector{Int32})
    isempty(slots) && return nothing
    sd = to_device(lev.be, slots, Int32)
    n = length(slots) * lev.stride
    for A in (lev.D, lev.S1, lev.S2, lev.S3, lev.Tau, lev.Ge,
              lev.Do, lev.S1o, lev.S2o, lev.S3o, lev.Tauo, lev.Geo,
              lev.phi, lev.rhs, lev.dm)
        length(A) == 0 && continue
        _zero_slots_k!(lev.be)(A, sd, Int32(lev.stride); ndrange = n)
    end
    for A in lev.sp
        _zero_slots_k!(lev.be)(A, sd, Int32(lev.stride); ndrange = n)
    end
    for A in lev.spo
        _zero_slots_k!(lev.be)(A, sd, Int32(lev.stride); ndrange = n)
    end
    for A in lev.spr
        length(A) == 0 && continue
        _zero_slots_k!(lev.be)(A, sd, Int32(lev.stride); ndrange = n)
    end
    return nothing
end

# ── memory accounting (out-of-core Phase 0 instrumentation) ───────────────────
"Resident bytes of one level's field pools, broken out by class."
function level_bytes(lev::Level)
    b(a) = length(a) * sizeof(eltype(a))
    sh   = _slim_is(lev)                                        # slim: the O twins are one backend-wide shared set (reported once)
    gas  = sum(b, gasfields(lev)) + (sh ? 0 : sum(b, gasfields_o(lev)))     # 12 f16 pools
    spb  = sum(b, lev.sp; init = 0) + (sh ? 0 : sum(b, lev.spo; init = 0)) +  # 2·nsp u16 pools
           sum(b, lev.spr; init = 0)                               # + nsp f32 σΔ residuals
    grav = b(lev.phi) + b(lev.rhs) + b(lev.dm)                   # f32 phi/rhs/dm
    sc   = b(lev.Dsc) + b(lev.Ssc) + b(lev.Esc) + b(lev.Gsc) + b(lev.live_d)  # per-block, tiny
    tabs = sum((t isa RectJobTable ? b(t.jobs) + b(t.cellstart) : 0
                for t in values(lev.tabs)); init = 0)
    return (gas = gas, species = spb, gravity = grav, scales = sc, tables = tabs,
            total = gas + spb + grav + sc + tabs)
end

"""
    memory_report(hier; io = stdout)

Print resident pool bytes per level (gas / species / gravity / tables) and the
grand total — the Phase-0 lens on where the GPU's memory goes at each redshift.
Returns the grand total in bytes.
"""
function memory_report(hier::AMRHierarchy; io = stdout)
    _ensure_all_tables!(hier)
    GB = 1 / 2^30
    tot = (gas = 0, species = 0, gravity = 0, scales = 0, tables = 0, total = 0)
    println(io, "── BlockAMR memory report (mode=$(memory_mode())) ──")
    @printf(io, "%3s %8s %8s | %8s %8s %8s %8s | %9s\n",
            "L", "blocks", "cap", "gas", "species", "gravity", "tables", "total GB")
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l + 1]
        isempty(lev.live) && lev.cap <= 8 && continue
        m = level_bytes(lev)
        tot = map(+, tot, m)
        @printf(io, "%3d %8d %8d | %7.2fG %7.2fG %7.2fG %7.2fG | %9.3f\n",
                l, length(lev.live), lev.cap, m.gas * GB, m.species * GB,
                m.gravity * GB, m.tables * GB, m.total * GB)
    end
    @printf(io, "%3s %8s %8s | %7.2fG %7.2fG %7.2fG %7.2fG | %9.3f\n",
            "Σ", "", "", tot.gas * GB, tot.species * GB, tot.gravity * GB,
            tot.tables * GB, tot.total * GB)
    so = get(_SHARED_O, hier.be, nothing)
    if so !== nothing && !isempty(so.gas)
        shb = sum(a -> length(a) * sizeof(eltype(a)), so.gas) + sum(a -> length(a) * sizeof(eltype(a)), so.sp; init = 0)
        @printf(io, "  slim pools: shared O twins %.3f GB (one set for all levels)\n", shb * GB)
        tot = merge(tot, (; total = tot.total + shb))
    end
    _stream_report(io, hier)
    flush(io)
    return tot.total
end

# ── managed-memory staging (out-of-core Phase 0.5) ────────────────────────────
# All field pools of a level, in one tuple (dm/sp/spo may be empty).
_field_pools(lev::Level) = (lev.D, lev.S1, lev.S2, lev.S3, lev.Tau, lev.Ge,
                            lev.Do, lev.S1o, lev.S2o, lev.S3o, lev.Tauo, lev.Geo,
                            lev.phi, lev.rhs, lev.dm, lev.sp..., lev.spo..., lev.spr...)

"Prefetch a level's field pools + device tables onto the GPU (managed mode only)."
function prefetch_level!(lev::Level)
    memory_mode() === :managed || return lev
    for a in _field_pools(lev); prefetch_device!(a); end
    for t in values(lev.tabs)
        t isa RectJobTable || continue
        prefetch_device!(t.jobs); prefetch_device!(t.cellstart)
    end
    prefetch_device!(lev.live_d)
    prefetch_device!(lev.Dsc); prefetch_device!(lev.Ssc); prefetch_device!(lev.Esc); prefetch_device!(lev.Gsc)
    return lev
end

"Mark a level's field pools as host-resident by default (managed mode only)."
function advise_level_host!(lev::Level)
    memory_mode() === :managed || return lev
    for a in _field_pools(lev); advise_host!(a); end
    return lev
end

"Advise every level's pools host-resident — the default home under oversubscription."
advise_all_host!(hier::AMRHierarchy) =
    (foreach(advise_level_host!, hier.levels); hier)

"""
    evict_level!(lev)

Explicitly MOVE a level's field pools + device tables OFF the GPU, back to host
RAM (managed mode only) — the out-of-core dual of [`prefetch_level!`].  Once a
level has finished its advance and been consumed by its parent's restrict/reflux,
evicting it frees device memory for the working level.  Making this movement
explicit (vs leaving it to the driver's pager) is what keeps the device bounded
so the 2 TB host holds the full hierarchy.
"""
function evict_level!(lev::Level)
    memory_mode() === :managed || return lev
    for a in _field_pools(lev); prefetch_host!(a); end
    for t in values(lev.tabs)
        t isa RectJobTable || continue
        prefetch_host!(t.jobs); prefetch_host!(t.cellstart)
    end
    prefetch_host!(lev.live_d)
    prefetch_host!(lev.Dsc); prefetch_host!(lev.Ssc); prefetch_host!(lev.Esc); prefetch_host!(lev.Gsc)
    return lev
end

"""
    evict_gas_pools!(hier)

Move every level's gas (hydro) field pools + O-twins + species OFF the GPU to host
RAM (managed mode only).  For DM-only / gravity-only runs these ~12 f16 pools per
block are allocated but NEVER touched — explicitly evicting them keeps ~2/3 of the
block-pool footprint off the device (only the gravity φ/rhs/dm working set + scales
stay resident).  Call after the hierarchy is built AND after every regrid (which
allocates fresh gas pools for the new blocks).
"""
function evict_gas_pools!(hier::AMRHierarchy)
    memory_mode() === :managed || return hier
    for lev in hier.levels
        for a in gasfields(lev);   prefetch_host!(a); end
        for a in gasfields_o(lev); prefetch_host!(a); end
        for a in lev.sp;  prefetch_host!(a); end
        for a in lev.spo; prefetch_host!(a); end
        for a in lev.spr; prefetch_host!(a); end
    end
    return hier
end

# ── streaming gravity: bring/evict ONE level's gravity working set ────────────
# The Poisson solve (`_grav_rhs_k!` + red-black), the DM deposit, and the accel
# gather read+write exactly {D, φ, rhs, dm, Dsc} + live_d + lookup tables — NEVER
# the hydro S1..Ge / O-twins.  Prefetching just these per level (and evicting after)
# keeps only ~2 levels of gravity resident, so the block count is bounded by HOST
# RAM (2 TB) rather than the device gravity working set (~290k blocks on 45 GB).

"Pull a level's GRAVITY working set (φ/rhs/dm/D/Dsc + tables + live_d) onto the GPU."
function prefetch_grav!(lev::Level)
    memory_mode() === :managed || return lev
    for a in (lev.phi, lev.rhs, lev.dm, lev.D, lev.Dsc); prefetch_device!(a); end
    prefetch_device!(lev.live_d)
    for t in values(lev.tabs)
        t isa RectJobTable && (prefetch_device!(t.jobs); prefetch_device!(t.cellstart))
    end
    return lev
end

"Push a level's gravity working set BACK to host RAM (after its solve/gather is done)."
function evict_grav!(lev::Level)
    memory_mode() === :managed || return lev
    for a in (lev.phi, lev.rhs, lev.dm, lev.D); prefetch_host!(a); end
    return lev
end

"""
    defer_level!(hier, l) -> Bool

ADR-0009 S8: make an EXISTING but still EMPTY level pool-less (memory mode `:stream`), as if it had been born under
`defer_pools`: its pools become zero-length (and stay so through growth), its blocks get metadata only until
`stream_level!` creates its data in pinned host memory.  Returns false (no-op) if the level has blocks or is streamed.
"""
function defer_level!(hier::AMRHierarchy, l::Int)
    memory_mode() === :stream || error("defer_level!: memory mode :stream required")
    l + 1 <= length(hier.levels) || return false
    lev = hier.levels[l + 1]
    (isempty(lev.live) && !haskey(lev.tabs, :stream)) || return false
    haskey(lev.tabs, :deferred) && isempty(lev.phi) && return true
    go = isempty(lev.Do)
    _drop_pools!(lev)
    lev.tabs[:deferred] = go
    return true
end

"""
    _drop_pools!(lev)

Free every device pool of `lev` (zero-length arrays stay: the level is pool-less, `defer_level!`).  Slim pools: the shared O
twins are left alone, the level just leaves the shared set.  The block metadata, registries and tables are untouched.
"""
function _drop_pools!(lev::Level)
    slim = _slim_is(lev)                       # BAM_SLIM: the O twins are the backend-wide shared set — leave it (never finalize), drop this level from it
    if slim
        so = get(_SHARED_O, lev.be, nothing)
        so === nothing || filter!(w -> w.value !== lev, so.levs)
        delete!(lev.tabs, :slimO)
    end
    z(a) = (b = similar(a, 0); finalize(a); b)
    zs(a) = similar(a, 0)
    for f in (:D, :S1, :S2, :S3, :Tau, :Ge, :Do, :S1o, :S2o, :S3o, :Tauo, :Geo, :phi, :rhs, :dm)
        setfield!(lev, f, (slim && f in (:Do, :S1o, :S2o, :S3o, :Tauo, :Geo) ? zs : z)(getfield(lev, f)))
    end
    lev.sp = [z(a) for a in lev.sp]; lev.spo = [(slim ? zs : z)(a) for a in lev.spo]; lev.spr = [z(a) for a in lev.spr]
    return nothing
end

