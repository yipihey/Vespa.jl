# MUSIC2 -> GPU faithful port, step P6b: LEVEL STREAMING.  A budgeted device cache over a hierarchy that lives in (pinned) host memory.
#
# The kernels of the port (m2g_mg.jl, m2g_ic.jl) are NOT changed by streaming: they index `mg.u[L+1]`, `u1[L]`, ... exactly as before.  Here those
# containers are `LevelVec`s whose `getindex` returns the DEVICE array of the level (uploading it, evicting least-recently-used unpinned levels to the
# host when the byte budget is exceeded).  Only where the data lives changes; the kernels, their order and their arithmetic are the resident ones.
#
# Contract of the user code:
#  * `v[i]`      device array of level slot i, content valid, assumed to be written (-> must be written back when evicted)
#  * `ro(v, i)`  same but read-only (no write-back)
#  * every acquired slot is PINNED until the enclosing `scoped` block ends (it cannot be evicted while a kernel sequence uses it)
#  * `discard!(v, i)`  the content is dead (scratch): the slot becomes logically zero, nothing is written back
#  * `prefetch!(v, i)` asynchronous upload on the copy stream (only if it fits without evicting a pinned slot)
# Plain `Vector`/`Dict` containers (the resident pipeline) get no-op versions of ro / scoped / discard! / prefetch!.
#
# Streams: compute (the task's current stream), one H2D and one D2H copy stream (events order them).  A dirty eviction issues an async D2H and keeps the
# device buffer in a `pending` list until the copy event completes (a re-acquire in the meantime simply revives the buffer).
module M2GStore

export untouched, drain!, make_room!, Hooks, CPUHooks, Cache, LevelVec, scoped, ro, discard!, prefetch!, zero_levels!, host_fill!, host_get!, flush_all!, stats, elt, reset_stats!, resident_bytes

abstract type Hooks end
# interface: dev_alloc(h,T,dims) dev_free!(h,a) host_alloc(h,T,dims) dev_zero!(h,a) mark(h)->ev h2d!(h,dev,host,after::Vector)->ev d2h!(h,host,dev,after::Vector)->ev
#            wait_compute!(h,ev) ev_done(h,ev) ev_sync!(h,ev) copy_time(h)  (all events may be `nothing`)
struct CPUHooks <: Hooks end
dev_alloc(::CPUHooks, T, dims) = Array{T}(undef, dims...)
dev_free!(::CPUHooks, a) = nothing
host_alloc(::CPUHooks, T, dims) = Array{T}(undef, dims...)
dev_zero!(::CPUHooks, a) = fill!(a, 0)
mark(::CPUHooks) = nothing
h2d!(::CPUHooks, dev, host, after) = (copyto!(dev, host); nothing)
d2h!(::CPUHooks, host, dev, after) = (copyto!(host, dev); nothing)
wait_compute!(::CPUHooks, ev) = nothing
ev_done(::CPUHooks, ev) = true
ev_sync!(::CPUHooks, ev) = nothing
copy_time(::CPUHooks) = 0.0

mutable struct Slot
    name::Symbol
    idx::Int
    T::DataType
    dims::NTuple{3,Int}
    bytes::Int
    host::Any
    dev::Any
    kind::Symbol          # :zero (logically 0, nothing materialised) | :host (authoritative copy on the host) | :dev (authoritative on the device)
    hostclean::Bool       # kind == :dev: the host copy equals the device copy
    ready::Any            # event of an in-flight H2D (compute must wait before use / free)
    host_ev::Any          # event of the D2H that made `host` valid
    tick::Int
    pins::Int
    pending::Bool         # evicted, device buffer retained until the D2H event completes
end

mutable struct Cache{H<:Hooks}
    hooks::H
    budget::Int
    used::Int
    peak::Int
    tick::Int
    slots::Vector{Slot}
    stack::Vector{Slot}
    pending::Vector{Slot}
    st::Dict{Symbol,Float64}
    notouch::Bool         # scan phases (psi statistics, uprev copy): acquires do not refresh the LRU recency (they would flush the V-cycle working set: every level is touched once, in the order the next V-cycle needs LAST)
end
Cache(hooks::Hooks, budget::Integer) = Cache(hooks, Int(budget), 0, 0, 0, Slot[], Slot[], Slot[], Dict{Symbol,Float64}(), false)
"run `f` with LRU recency updates off (see Cache.notouch)"
function untouched(f, c::Cache)
    old = c.notouch; c.notouch = true
    try
        return f()
    finally
        c.notouch = old
    end
end
const STAT_KEYS = (:h2d_bytes, :d2h_bytes, :h2d_n, :d2h_n, :evict_clean, :evict_dirty, :t_block, :t_sync_d2h, :prefetch_n, :prefetch_hit, :revive, :zero_alloc)
reset_stats!(c::Cache) = (for k in STAT_KEYS; c.st[k] = 0.0; end; c.peak = c.used; c)
stats(c::Cache) = (d = copy(c.st); d[:peak_cache_bytes] = c.peak; d[:copy_busy_s] = copy_time(c.hooks); d)
bump!(c, k, v=1.0) = (c.st[k] = get(c.st, k, 0.0) + v)

struct LevelVec{T}
    cache::Cache
    name::Symbol
    slots::Vector{Union{Nothing,Slot}}
    dims::Vector{NTuple{3,Int}}
end
function LevelVec(cache::Cache, name::Symbol, ::Type{T}, dims::Vector{NTuple{3,Int}}) where {T}
    LevelVec{T}(cache, name, Union{Nothing,Slot}[nothing for _ in dims], dims)
end
elt(::LevelVec{T}) where {T} = T
elt(v::AbstractVector{<:AbstractArray{T}}) where {T} = T
elt(d::AbstractDict) = eltype(first(values(d)))
Base.length(v::LevelVec) = length(v.slots)
function slot!(v::LevelVec{T}, i::Int) where {T}
    s = v.slots[i]
    if s === nothing
        d = v.dims[i]
        s = Slot(v.name, i, T, d, prod(d) * sizeof(T), nothing, nothing, :zero, false, nothing, nothing, 0, 0, false)
        v.slots[i] = s; push!(v.cache.slots, s)
    end
    return s
end

# ---------------------------------------------------------------------------------------------------------------------------------------------
function reap!(c::Cache)
    h = c.hooks
    while !isempty(c.pending)
        s = c.pending[1]
        ev_done(h, s.host_ev) || break
        popfirst!(c.pending)
        dev_free!(h, s.dev); s.dev = nothing; s.pending = false; c.used -= s.bytes
    end
end
function wait_oldest_pending!(c::Cache)
    s = c.pending[1]
    t0 = time(); ev_sync!(c.hooks, s.host_ev); bump!(c, :t_sync_d2h, time() - t0)
    reap!(c)
end

function ensure_host!(c::Cache, s::Slot)
    s.host === nothing && (s.host = host_alloc(c.hooks, s.T, s.dims))
    return s.host
end

function evict!(c::Cache, s::Slot)
    h = c.hooks
    if s.ready !== nothing
        wait_compute!(h, s.ready); s.ready = nothing           # the H2D must be over before the buffer is freed / re-used
    end
    if s.hostclean
        # a revived slot (read again while its eviction D2H was still in flight) is "clean" but that D2H may still be READING the device buffer: freeing it now lets the allocator
        # hand it to a kernel / H2D while the copy runs and tears the host copy (nondeterministic corruption of a persistent level).  Wait for the copy first.
        if s.host_ev !== nothing && !ev_done(h, s.host_ev)
            t0 = time(); ev_sync!(h, s.host_ev); bump!(c, :t_sync_d2h, time() - t0)
        end
        dev_free!(h, s.dev); s.dev = nothing; c.used -= s.bytes; s.kind = :host
        bump!(c, :evict_clean)
    else
        ensure_host!(c, s)
        ev = d2h!(h, s.host, s.dev, Any[mark(h)])
        s.host_ev = ev; s.kind = :host; s.pending = true; s.hostclean = true
        push!(c.pending, s)
        bump!(c, :d2h_bytes, s.bytes); bump!(c, :d2h_n); bump!(c, :evict_dirty)
    end
end

function make_room!(c::Cache, bytes::Int; block::Bool=true)
    reap!(c)
    while c.used + bytes > c.budget
        v = nothing
        for s in c.slots
            (s.dev !== nothing && !s.pending && s.pins == 0) || continue
            (v === nothing || s.tick < v.tick) && (v = s)
        end
        if v === nothing
            if !isempty(c.pending)
                block || return false
                wait_oldest_pending!(c)
            else
                block || return false
                error("M2GStore: the pinned working set ($(round(c.used / 2^30, digits=2)) GiB + $(round(bytes / 2^30, digits=2)) GiB requested) exceeds the device cache budget $(round(c.budget / 2^30, digits=2)) GiB")
            end
        else
            evict!(c, v)
            reap!(c)
        end
    end
    return true
end

function evict_unpinned!(c::Cache)      # step 4h: make room for the (lazily allocated) chunk buffers: every slot not pinned goes back to the host
    reap!(c)
    for s in c.slots
        (s.dev !== nothing && !s.pending && s.pins == 0) && evict!(c, s)
    end
    while !isempty(c.pending); wait_oldest_pending!(c); end
    return nothing
end
drain!(c::Cache) = (while !isempty(c.pending); wait_oldest_pending!(c); end; nothing)

function pin!(c::Cache, s::Slot)
    s.pins += 1; push!(c.stack, s)
end

function acquire!(c::Cache, s::Slot; write::Bool=true)
    t0 = time(); h = c.hooks
    if s.pending
        # revive the buffer that is still waiting for its D2H
        filter!(x -> x !== s, c.pending); s.pending = false; s.kind = :dev; s.hostclean = true; bump!(c, :revive)
    elseif s.dev === nothing
        make_room!(c, s.bytes)
        s.dev = dev_alloc(h, s.T, s.dims); c.used += s.bytes; c.peak = max(c.peak, c.used)
        if s.kind === :zero
            dev_zero!(h, s.dev); s.hostclean = false; bump!(c, :zero_alloc)
        else
            after = Any[mark(h)]; s.host_ev === nothing || push!(after, s.host_ev)
            s.ready = h2d!(h, s.dev, s.host, after); s.hostclean = true
            bump!(c, :h2d_bytes, s.bytes); bump!(c, :h2d_n)
        end
        s.kind = :dev
    else
        if s.ready !== nothing
            wait_compute!(h, s.ready); s.ready = nothing; bump!(c, :prefetch_hit)
        end
    end
    s.ready === nothing || (wait_compute!(h, s.ready); s.ready = nothing)
    write && (s.hostclean = false)
    c.notouch || (s.tick = (c.tick += 1))
    pin!(c, s)
    bump!(c, :t_block, time() - t0)
    return s.dev
end

Base.getindex(v::LevelVec, i::Integer) = acquire!(v.cache, slot!(v, Int(i)); write=true)
ro(v::LevelVec, i::Integer) = acquire!(v.cache, slot!(v, Int(i)); write=false)
ro(v::AbstractVector, i::Integer) = v[i]
ro(v::AbstractDict, i::Integer) = v[i]

function scoped(f, c::Cache)
    n0 = length(c.stack)
    try
        return f()
    finally
        while length(c.stack) > n0
            s = pop!(c.stack); s.pins -= 1
        end
    end
end
scoped(f, v::LevelVec) = scoped(f, v.cache)
scoped(f, ::Any) = f()

function discard!(v::LevelVec, i::Integer)
    c = v.cache; s = slot!(v, Int(i)); h = c.hooks
    if s.pending
        wait_oldest_pending_until!(c, s)
    end
    if s.dev !== nothing
        s.ready === nothing || (wait_compute!(h, s.ready); s.ready = nothing)
        dev_free!(h, s.dev); s.dev = nothing; c.used -= s.bytes
    end
    s.kind = :zero; s.hostclean = false; s.host_ev = nothing
    return nothing
end
function wait_oldest_pending_until!(c::Cache, s::Slot)
    while s.pending
        wait_oldest_pending!(c)
    end
end
discard!(::Any, ::Integer) = nothing
prefetch!(::Any, ::Integer) = nothing
function prefetch!(v::LevelVec, i::Integer)
    (1 <= i <= length(v.slots)) || return nothing
    c = v.cache; s = slot!(v, Int(i)); h = c.hooks
    (s.kind === :host && s.dev === nothing && !s.pending) || return nothing
    make_room!(c, s.bytes; block=false) || return nothing
    s.dev = dev_alloc(h, s.T, s.dims); c.used += s.bytes; c.peak = max(c.peak, c.used)
    after = Any[mark(h)]; s.host_ev === nothing || push!(after, s.host_ev)
    s.ready = h2d!(h, s.dev, s.host, after); s.hostclean = true; s.kind = :dev
    s.tick = (c.tick += 1)
    bump!(c, :h2d_bytes, s.bytes); bump!(c, :h2d_n); bump!(c, :prefetch_n)
    return nothing
end

"all slots of the container become logically zero (device buffers dropped, nothing written back)"
function zero_levels!(v::LevelVec)
    for i in eachindex(v.slots)
        s = v.slots[i]; s === nothing && continue
        s.pins == 0 || error("zero_levels!: slot $(s.name)[$i] is pinned")
        discard!(v, i)
    end
end
zero_levels!(v::AbstractVector) = foreach(a -> fill!(a, 0), v)

"fill the host copy of slot i with `f(hostarray)` (host-authoritative afterwards, device buffer dropped)"
function host_fill!(f, v::LevelVec, i::Integer)
    c = v.cache; s = slot!(v, Int(i))
    s.pins == 0 || error("host_fill!: slot pinned")
    discard!(v, i)
    ensure_host!(c, s)
    f(s.host)
    s.kind = :host; s.hostclean = false
    return s.host
end

"the host array of slot i, current (synchronous D2H if the device copy is newer)"
function host_get!(v::LevelVec, i::Integer)
    c = v.cache; s = slot!(v, Int(i)); h = c.hooks
    if s.kind === :zero
        ensure_host!(c, s); fill!(s.host, 0); s.kind = :host; s.host_ev = nothing
    elseif s.kind === :dev && !s.hostclean
        ensure_host!(c, s)
        t0 = time(); ev = d2h!(h, s.host, s.dev, Any[mark(h)]); ev_sync!(h, ev); bump!(c, :t_sync_d2h, time() - t0)
        s.hostclean = true; s.host_ev = ev
        bump!(c, :d2h_bytes, s.bytes); bump!(c, :d2h_n)
    elseif s.kind === :host || s.pending
        s.host_ev === nothing || ev_sync!(h, s.host_ev)
    elseif s.kind === :dev
        s.host_ev === nothing || ev_sync!(h, s.host_ev)
    end
    return s.host
end

"write every dirty device slot back to the host"
function flush_all!(c::Cache)
    for s in c.slots
        if s.kind === :dev && !s.hostclean
            ensure_host!(c, s)
            ev = d2h!(c.hooks, s.host, s.dev, Any[mark(c.hooks)]); ev_sync!(c.hooks, ev)
            s.hostclean = true; s.host_ev = ev
            bump!(c, :d2h_bytes, s.bytes); bump!(c, :d2h_n)
        end
    end
    while !isempty(c.pending); wait_oldest_pending!(c); end
end

resident_bytes(c::Cache) = c.used

end # module
