"""
    BlockAMRCUDAExt

Package extension lighting up the CUDA backend for `BlockAMR`: registers `:cuda`
and specialises `device_zeros` onto `CuArray`. Loaded automatically when `CUDA`
is present in the environment.
"""
module BlockAMRCUDAExt

using BlockAMR
using CUDA
const Adapt = CUDA.Adapt

function __init__()
    if CUDA.functional()
        BlockAMR.register_backend!(:cuda, CUDABackend())
        BlockAMR.enable_tiling!(:cuda)     # ~42 KB shared mem fits NVIDIA (48+ KB)
    end
end

"""
    BlockAMR.disable_kernel_prefetch!() [CUDA]

Overwrite CUDA.jl's `KernelAdaptor` conversion for dense `CuArray`s to SKIP the
per-launch `cuMemPrefetchAsync` of unified-memory arguments.  CUDA.jl prefetches
the WHOLE array on EVERY kernel launch (unconditional; upstream "TODO: make
this configurable?").  Benign while total UM fits the device; once the pools
exceed it, every launch's multi-GB prefetch triggers real eviction+migration —
a PCIe storm that stalled one root step for >24 h at 80+ GB of pools (Jul 2026
N_J=256 ladder; SIGUSR1 profile: main thread ~100% inside cuMemPrefetchAsync
via adapt_storage).  BlockAMR's managed mode does its OWN deterministic
residency (advise_host! + per-level prefetch_device!/prefetch_host! in the
W-cycle), so the per-launch prefetch is pure overhead.  Deliberate method
overwrite (type piracy) — call once before heavy kernel use; costs a one-time
recompile of launch wrappers.
"""
function BlockAMR.disable_kernel_prefetch!()
    @eval function Adapt.adapt_storage(::CUDA.KernelAdaptor,
                                       xs::CUDA.DenseCuArray{T,N}) where {T,N}
        Base.unsafe_convert(CUDA.CuDeviceArray{T,N,CUDA.AS.Global}, xs)
    end
    return nothing
end

BlockAMR.device_reclaim!(be::CUDABackend) = BlockAMR.device_reclaim!(be, "device_reclaim")
BlockAMR.device_reclaim!(::CUDABackend, site::AbstractString) = (BlockAMR.gc_site!(site, true); CUDA.reclaim(); nothing)

function BlockAMR.device_zeros(::CUDABackend, ::Type{T}, dims::Dims) where {T}
    if BlockAMR.memory_mode() === :managed
        a = CuArray{T,length(dims),CUDA.UnifiedMemory}(undef, dims)
        fill!(a, zero(T))
        return a
    end
    try
        return CUDA.zeros(T, dims)
    catch e
        # Fragmentation of the (hard-limited) pool: free cached blocks cannot satisfy a larger request while the limit counts
        # them.  Collect garbage, hand every cached block back to the driver, retry once.  No-op unless the first try failed.
        e isa CUDA.OutOfGPUMemoryError || rethrow()
        GC.gc(true); CUDA.reclaim()
        return CUDA.zeros(T, dims)
    end
end

# unwrap a unified CuArray to its UnifiedMemory buffer (nothing otherwise)
_unified(a::CuArray{<:Any,<:Any,CUDA.UnifiedMemory}) = a.data[].mem
_unified(::Any) = nothing

# preferred location = host, but device may access it (paged in on touch)
function BlockAMR.advise_host!(a::CuArray)
    um = _unified(a)
    if um !== nothing && length(a) > 0
        CUDA.advise(um, CUDA.CU_MEM_ADVISE_SET_PREFERRED_LOCATION;
                    device = CUDA.DEVICE_CPU)          # host-resident by default
        CUDA.advise(um, CUDA.CU_MEM_ADVISE_SET_ACCESSED_BY)  # device maps it (no fault)
    end
    return a
end

# pull the whole pool onto the GPU now (hot working set)
function BlockAMR.prefetch_device!(a::CuArray)
    um = _unified(a)
    um !== nothing && length(a) > 0 && CUDA.prefetch(um)
    return a
end

# push the whole pool BACK to host RAM now (explicit eviction) — frees device
# memory for the working level.  Deterministic movement, not a driver-paging hint.
function BlockAMR.prefetch_host!(a::CuArray)
    um = _unified(a)
    um !== nothing && length(a) > 0 && CUDA.prefetch(um; device = CUDA.DEVICE_CPU)
    return a
end

# ── ADR-0009 S1: pinned host buffers, async D2H + events, device-resident reductions ─────────────────────────
function BlockAMR._pinned_host(::CUDABackend, ::Type{T}, n::Integer) where {T}
    h = zeros(T, max(Int(n), 1))
    CUDA.pin(h)                     # page-locked: cuMemcpyDtoHAsync into it does not block the host
    return h
end
function BlockAMR._async_d2h!(h::Vector{T}, d::CuArray{T}) where {T}
    n = min(length(h), length(d))
    GC.@preserve h d unsafe_copyto!(pointer(h), pointer(d), n; async = true)
    ev = CuEvent(CUDA.EVENT_DISABLE_TIMING)
    CUDA.record(ev)
    return ev
end
BlockAMR._event_done(ev::CuEvent) = CUDA.isdone(ev)
BlockAMR._event_wait!(ev::CuEvent) = CUDA.synchronize(ev)

# GPUArrays' full `mapreduce` minus its final scalar read (same init, same mapreducedim! call → the same bits)
function BlockAMR._devreduce!(R::CuArray, f, op, As...; init = nothing)
    if init === nothing
        ET = Base.Broadcast.combine_eltypes(f, As)
        ET = Base.promote_op(op, ET, ET)
        init = CUDA.GPUArrays.neutral_element(op, ET)
    end
    eltype(R) === typeof(init) || error("_devreduce!: result buffer eltype $(eltype(R)) ≠ reduction type $(typeof(init))")
    if length(As) == 1
        A = only(As); g = f
    else
        A = Base.Broadcast.instantiate(Base.Broadcast.broadcasted(f, As...)); g = identity
    end
    Rv = reshape(view(R, 1:1), ntuple(_ -> 1, ndims(A)))
    if prod(size(A)) == 0
        fill!(Rv, init)
    else
        CUDA.GPUArrays.mapreducedim!(g, op, Rv, A; init)
    end
    return R
end


# ── ADR-0009 S3: the pinned staging executor's engine (two copy streams + per-slot-set events; compute = task stream) ──
# Host pools: allocated, FIRST-TOUCHED by the run's threads (so pages land on the NUMA node the run is bound to —
# `numactl --cpunodebind=6 --preferred=6`, the GPU's node), then page-locked (cuMemHostRegister via CUDA.pin).
# M12: the pools are malloc blocks (wrapped, not Julia-GC-owned) so a regrid can release the old level's pools EXACTLY when it has copied them
# (`_st_host_free!`: unpin + free, immediately) instead of waiting for a full collection of a 1-2 TB heap; a finalizer on the wrapper frees any
# pool that was dropped without an explicit free.  Pinning is `CUDA.__pin`/`__unpin` (the refcounted registry `CUDA.pin` uses) with our own finalizer,
# so unpin always precedes free.
const _HP_LOCK = ReentrantLock()
const _HP_LIVE = Dict{Ptr{Cvoid},Any}()
function _hp_free!(p::Ptr{Cvoid})
    ctx = Base.@lock _HP_LOCK pop!(_HP_LIVE, p, nothing)
    ctx === nothing && return nothing
    try; CUDA.__unpin(p, ctx); catch; end
    Libc.free(p)
    return nothing
end
function BlockAMR._st_host_alloc(::CUDABackend, ::Type{T}, n::Integer) where {T}
    nn = max(Int(n), 1); bytes = nn * sizeof(T)
    p = Libc.malloc(bytes)
    p == C_NULL && throw(OutOfMemoryError())
    a = unsafe_wrap(Array, Ptr{T}(p), nn; own = false)
    nt = Threads.nthreads(); ch = cld(length(a), nt)
    Threads.@threads :static for t in 1:nt
        lo = (t - 1) * ch + 1; hi = min(length(a), t * ch)
        lo <= hi && fill!(view(a, lo:hi), zero(T))
    end
    pc = Ptr{Cvoid}(p); ctx = CUDA.context()
    CUDA.__pin(pc, bytes)
    Base.@lock _HP_LOCK (_HP_LIVE[pc] = ctx)
    finalizer(_ -> _hp_free!(pc), a)
    return a
end
function BlockAMR._st_host_free!(::CUDABackend, a::Vector)
    isempty(a) && return nothing
    live = Base.@lock _HP_LOCK haskey(_HP_LIVE, Ptr{Cvoid}(pointer(a)))
    live && finalize(a)           # runs the one finalizer now (and disarms it: a later block at the same address is never freed by a stale finalizer)
    return nothing
end
function BlockAMR._dev_headroom(::CUDABackend)
    lim = CUDA.memory_limits().hard
    cap = lim > 0 ? Float64(lim) : Float64(CUDA.total_memory())
    return max(cap - Float64(CUDA.used_memory()), 0.0)
end
const _CuV{T} = Union{CuArray{T}, SubArray{T,1,<:CuArray{T}}}
BlockAMR._dev_free!(a::CuArray) = (CUDA.unsafe_free!(a); nothing)
function BlockAMR._bs_h2d_s!(::CUDABackend, d::_CuV{T}, doff::Int, h::Vector{T}, hoff::Int, n::Int) where {T}
    n > 0 || return nothing
    GC.@preserve d h unsafe_copyto!(pointer(d, doff), pointer(h, hoff), n; stream = CUDA.stream(), async = true)
    return nothing
end
function BlockAMR._bs_d2h_s!(::CUDABackend, h::Vector{T}, hoff::Int, d::_CuV{T}, doff::Int, n::Int) where {T}
    n > 0 || return nothing
    GC.@preserve d h unsafe_copyto!(pointer(h, hoff), pointer(d, doff), n; stream = CUDA.stream(), async = true)
    return nothing
end
mutable struct StEngine
    h2d  :: CuStream
    d2h  :: CuStream
    evh  :: Vector{CuEvent}       # H2D of the set's current chunk done
    evc  :: Vector{CuEvent}       # compute of the set's current chunk done
    evf  :: Vector{CuEvent}       # the set is free again (last D2H, or the compute when nothing is stored)
    used :: Vector{Bool}
    last :: CuEvent               # the last D2H of the previous pass (host pools coherent for the next H2D)
    haslast :: Bool
    stage :: Dict{Any,Any}        # M14: pinned gather vectors per (slot, class, kind) + device staging arrays per eltype (staged window copies)
end
_ev() = CuEvent(CUDA.EVENT_DISABLE_TIMING)
BlockAMR._st_engine(::CUDABackend, K::Int) =
    StEngine(CuStream(), CuStream(), [_ev() for _ in 1:K], [_ev() for _ in 1:K], [_ev() for _ in 1:K], fill(false, K),
             _ev(), false, Dict{Any,Any}())
function BlockAMR._st_pass_begin!(e::StEngine)
    e.haslast && CUDA.wait(e.last, e.h2d)
    ev = _ev(); CUDA.record(ev, CUDA.stream())      # copies see every earlier compute (e.g. the resident parent)
    CUDA.wait(ev, e.h2d); CUDA.wait(ev, e.d2h)
    return nothing
end
function BlockAMR._st_pass_begin!(e::StEngine, wait_last::Bool, wait_comp::Bool)
    (wait_last && e.haslast) && CUDA.wait(e.last, e.h2d)
    if wait_comp
        ev = _ev(); CUDA.record(ev, CUDA.stream())
        CUDA.wait(ev, e.h2d); CUDA.wait(ev, e.d2h)
    end
    return nothing
end
BlockAMR._st_pass_end!(e::StEngine) = (CUDA.record(e.last, e.d2h); e.haslast = true; nothing)
BlockAMR._st_h2d_begin!(e::StEngine, s::Int) = (e.used[s] && CUDA.wait(e.evf[s], e.h2d); nothing)
BlockAMR._st_h2d_end!(e::StEngine, s::Int) = (CUDA.record(e.evh[s], e.h2d); nothing)
function BlockAMR._st_comp_begin!(e::StEngine, s::Int, loaded::Bool)
    if loaded
        CUDA.wait(e.evh[s], CUDA.stream())
    elseif e.used[s]
        CUDA.wait(e.evf[s], CUDA.stream())
    end
    return nothing
end
function BlockAMR._st_comp_end!(e::StEngine, s::Int, stores::Bool)
    CUDA.record(e.evc[s], CUDA.stream())
    stores || CUDA.record(e.evf[s], CUDA.stream())
    e.used[s] = true
    return nothing
end
BlockAMR._st_d2h_begin!(e::StEngine, s::Int) = (CUDA.wait(e.evc[s], e.d2h); nothing)
BlockAMR._st_d2h_end!(e::StEngine, s::Int) = (CUDA.record(e.evf[s], e.d2h); nothing)
function BlockAMR._st_h2d!(e::StEngine, d::_CuV{T}, doff::Int, h::Vector{T}, hoff::Int, n::Int) where {T}
    n > 0 || return nothing
    _t = time()
    GC.@preserve d h unsafe_copyto!(pointer(d, doff), pointer(h, hoff), n; stream = e.h2d, async = true)
    BlockAMR.XFER_STATS[1] += time() - _t; BlockAMR.XFER_STATS[2] += n * sizeof(T); BlockAMR.XFER_STATS[5] += 1       # M14: host-side call time and bytes (the main thread's cost of the issue)
    _c = BlockAMR.XCAT_CUR[]; BlockAMR.XCAT_H[_c, 1] += 1; BlockAMR.XCAT_H[_c, 2] += n * sizeof(T); BlockAMR.XCAT_H[_c, 3] += time() - _t
    return nothing
end
function BlockAMR._st_d2h!(e::StEngine, h::Vector{T}, hoff::Int, d::_CuV{T}, doff::Int, n::Int) where {T}
    n > 0 || return nothing
    _t = time()
    GC.@preserve d h unsafe_copyto!(pointer(h, hoff), pointer(d, doff), n; stream = e.d2h, async = true)
    BlockAMR.XFER_STATS[3] += time() - _t; BlockAMR.XFER_STATS[4] += n * sizeof(T); BlockAMR.XFER_STATS[6] += 1
    _c = BlockAMR.XCAT_CUR[]; BlockAMR.XCAT_D[_c, 1] += 1; BlockAMR.XCAT_D[_c, 2] += n * sizeof(T); BlockAMR.XCAT_D[_c, 3] += time() - _t
    return nothing
end
function BlockAMR._st_h2d_ordered!(e::StEngine, d::_CuV{T}, doff::Int, h::Vector{T}, hoff::Int, n::Int) where {T}
    n > 0 || return nothing
    ev = _ev(); CUDA.record(ev, CUDA.stream()); CUDA.wait(ev, e.h2d)
    e.haslast && CUDA.wait(e.last, e.h2d)                 # the parked data was written by the D2H stream
    _t = time()
    GC.@preserve d h unsafe_copyto!(pointer(d, doff), pointer(h, hoff), n; stream = e.h2d, async = true)
    BlockAMR.XFER_STATS[1] += time() - _t; BlockAMR.XFER_STATS[2] += n * sizeof(T); BlockAMR.XFER_STATS[5] += 1
    ev2 = _ev(); CUDA.record(ev2, e.h2d); CUDA.wait(ev2, CUDA.stream())
    return nothing
end
function BlockAMR._st_ord_begin!(e::StEngine)
    ev = _ev(); CUDA.record(ev, CUDA.stream()); CUDA.wait(ev, e.h2d)
    e.haslast && CUDA.wait(e.last, e.h2d)
    return nothing
end
function BlockAMR._st_ord_end!(e::StEngine)
    ev2 = _ev(); CUDA.record(ev2, e.h2d); CUDA.wait(ev2, CUDA.stream())
    return nothing
end
# ── M14: staged window copies ──
BlockAMR._st_stage_ok(::StEngine) = true
BlockAMR._st_stage_wait!(e::StEngine, slot::Int) = (slot > 0 && slot <= length(e.evh) && CUDA.synchronize(e.evh[slot]); nothing)       # the previous H2D out of this slot's staging vectors is done
function BlockAMR._st_stage_vec!(e::StEngine, slot::Int, key, ::Type{T}, n::Int) where {T}
    k = (slot, key, T); v = get(e.stage, k, nothing)
    if v === nothing || length(v) < n
        v === nothing || BlockAMR._st_host_free!(CUDABackend(), v)
        v = BlockAMR._st_host_alloc(CUDABackend(), T, max(n, 1) + (n >> 2)); e.stage[k] = v
    end
    return v
end
function BlockAMR._st_stage_dev!(e::StEngine, ::Type{T}, n::Int) where {T}
    k = (:dev, T); a = get(e.stage, k, nothing)
    if a === nothing || length(a) < n
        CUDA.synchronize(e.h2d)                          # the old array may still be read by queued copies / scatters
        a = CUDA.zeros(T, max(n, 1) + (n >> 2)); CUDA.synchronize(); e.stage[k] = a
    end
    return a
end
function _st_scatter_cuda!(dst, src, pos, stride::Int32, n::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if i <= n
        j = (i - Int32(1)) ÷ stride + Int32(1)
        c = (i - Int32(1)) % stride + Int32(1)
        @inbounds dst[Int(pos[j]) * Int(stride) + Int(c)] = src[i]
    end
    return nothing
end
function BlockAMR._st_scatter_frames!(e::StEngine, dst, src, pos, nrows::Int, stride::Int)
    n = nrows * stride
    @cuda threads = 256 blocks = cld(n, 256) stream = e.h2d _st_scatter_cuda!(dst, src, pos, Int32(stride), Int32(n))
    return nothing
end
function _st_gather_cuda!(dst, src, pos, stride::Int32, n::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if i <= n
        j = (i - Int32(1)) ÷ stride + Int32(1)
        c = (i - Int32(1)) % stride + Int32(1)
        @inbounds dst[i] = src[Int(pos[j]) * Int(stride) + Int(c)]
    end
    return nothing
end
function BlockAMR._st_gather_frames!(e::StEngine, dst, src, pos, nrows::Int, stride::Int)
    n = nrows * stride
    n > 0 && @cuda threads = 256 blocks = cld(n, 256) _st_gather_cuda!(dst, src, pos, Int32(stride), Int32(n))
    return nothing
end
function BlockAMR._st_gstage_dev!(e::StEngine, slot::Int, key, ::Type{T}, n::Int) where {T}
    k = (:gdev, slot, key); a = get(e.stage, k, nothing)
    if a === nothing || length(a) < n
        CUDA.synchronize(e.d2h); CUDA.synchronize()          # (queued gathers / D2H of the old array)
        a === nothing || CUDA.unsafe_free!(a)
        a = CUDA.zeros(T, max(n, 1) + (n >> 2)); CUDA.synchronize(); e.stage[k] = a
    end
    return a
end
BlockAMR._st_compute_wait_d2h!(e::StEngine) = (e.haslast && CUDA.wait(e.last, CUDA.stream()); nothing)
BlockAMR._st_wait_other!(e::StEngine, o::StEngine) = (o === e || !o.haslast || CUDA.wait(o.last, e.h2d); nothing)
BlockAMR._st_sync!(e::StEngine) = (CUDA.synchronize(e.h2d); CUDA.synchronize(e.d2h); CUDA.synchronize(); nothing)

# ── ADR-0009 S0: device-timeline summary (CUPTI via CUDA.jl's integrated profiler) ──────────────
const _SYNC_API = ("cuStreamSynchronize", "cuCtxSynchronize", "cuEventSynchronize")

# union length of [start, stop) intervals
function _union_len(st::Vector{Float64}, sp::Vector{Float64})
    isempty(st) && return 0.0
    p = sortperm(st); tot = 0.0; cs = st[p[1]]; ce = sp[p[1]]
    for i in p[2:end]
        if st[i] > ce
            tot += ce - cs; cs = st[i]; ce = sp[i]
        else
            ce = max(ce, sp[i])
        end
    end
    return tot + (ce - cs)
end

# merged [start, stop) intervals, and the length of the intersection of two merged sets
function _merge(st::Vector{Float64}, sp::Vector{Float64})
    out = Tuple{Float64,Float64}[]
    isempty(st) && return out
    p = sortperm(st); cs = st[p[1]]; ce = sp[p[1]]
    for i in p[2:end]
        if st[i] > ce
            push!(out, (cs, ce)); cs = st[i]; ce = sp[i]
        else
            ce = max(ce, sp[i])
        end
    end
    push!(out, (cs, ce))
    return out
end
function _isect_len(a, b)
    i = 1; j = 1; tot = 0.0
    while i <= length(a) && j <= length(b)
        lo = max(a[i][1], b[j][1]); hi = min(a[i][2], b[j][2])
        hi > lo && (tot += hi - lo)
        a[i][2] < b[j][2] ? (i += 1) : (j += 1)
    end
    return tot
end

function BlockAMR.profile_device(f; top::Int = 25)
    res = CUDA.Profile.profile_internally(f)
    h = res.host; d = res.device
    # window: from the end of the profiler's warm-up cuCtxSynchronize to the end of its final one
    isyn = findall(==("cuCtxSynchronize"), h.name)
    t0 = isempty(isyn) ? minimum(h.start) : h.stop[isyn[1]]
    t1 = isempty(isyn) ? maximum(h.stop) : h.stop[isyn[end]]
    wall = t1 - t0
    inwin(t) = t0 <= t <= t1
    kst = Float64[]; ksp = Float64[]; byk = Dict{String,Tuple{Int,Float64}}()
    h2d = 0; d2h = 0; d2d = 0; mst = Float64[]; msp = Float64[]; nh2d = 0; nd2h = 0
    hst = Float64[]; hsp = Float64[]; dst_ = Float64[]; dsp = Float64[]
    for i in eachindex(d.name)
        inwin(d.start[i]) || continue
        nm = d.name[i]
        if startswith(nm, "[copy")
            sz = coalesce(d.size[i], 0)
            push!(mst, d.start[i]); push!(msp, d.stop[i])
            m = match(r"copy (\S+) to (\S+) memory", nm)        # e.g. "[copy PAGEABLE to DEVICE memory]" (kind names may carry a prefix)
            ondev(k) = (k = lowercase(k); endswith(k, "device") || endswith(k, "managed") || endswith(k, "array"))
            sdev = m !== nothing && ondev(m.captures[1])
            ddev = m !== nothing && ondev(m.captures[2])
            if !sdev && ddev
                h2d += sz; nh2d += 1; push!(hst, d.start[i]); push!(hsp, d.stop[i])
            elseif sdev && !ddev
                d2h += sz; nd2h += 1; push!(dst_, d.start[i]); push!(dsp, d.stop[i])
            else
                d2d += sz
            end
        elseif startswith(nm, "[set")
            push!(kst, d.start[i]); push!(ksp, d.stop[i])
        else
            push!(kst, d.start[i]); push!(ksp, d.stop[i])
            c, t = get(byk, nm, (0, 0.0)); byk[nm] = (c + 1, t + d.stop[i] - d.start[i])
        end
    end
    busy_s = _union_len(kst, ksp)
    # ADR-0009 S3: transfer hidden behind compute = |copies ∩ kernels| / |copies| (H2D+D2H union), per-direction active
    # time (achieved GB/s = bytes / active seconds) and the concurrency of the two directions
    km = _merge(kst, ksp); hm = _merge(hst, hsp); dm_ = _merge(dst_, dsp); xm = _merge(vcat(hst, dst_), vcat(hsp, dsp))
    h2d_s = sum((x[2] - x[1] for x in hm); init = 0.0); d2h_s = sum((x[2] - x[1] for x in dm_); init = 0.0)
    xfer_s = sum((x[2] - x[1] for x in xm); init = 0.0)
    overlap = xfer_s > 0 ? _isect_len(xm, km) / xfer_s : 0.0
    bidir_s = _isect_len(hm, dm_)
    nsync = 0; sync_s = 0.0; nlaunch = 0; bya = Dict{String,Tuple{Int,Float64}}()
    for i in eachindex(h.name)
        (inwin(h.start[i]) && h.stop[i] < t1) || continue          # exclude the profiler's final sync
        nm = h.name[i]
        c, t = get(bya, nm, (0, 0.0)); bya[nm] = (c + 1, t + h.stop[i] - h.start[i])
        if nm in _SYNC_API
            nsync += 1; sync_s += h.stop[i] - h.start[i]
        end
        startswith(nm, "cuLaunchKernel") && (nlaunch += 1)
    end
    sk = sort(collect(byk); by = x -> -x[2][2])
    sa = sort(collect(bya); by = x -> -x[2][2])
    return (; wall, busy = wall > 0 ? busy_s / wall : 0.0, kernel_s = busy_s, nkernels = length(kst), memcpy_s = _union_len(mst, msp),
            h2d, d2h, d2d, nh2d, nd2h, nsync, sync_s, nlaunch, h2d_s, d2h_s, xfer_s, overlap, bidir_s,
            by_kernel = [(name = k, n = v[1], s = v[2]) for (k, v) in sk[1:min(top, end)]],
            by_api = [(name = k, n = v[1], s = v[2]) for (k, v) in sa[1:min(top, end)]])
end

# PrecompileTools workload INSIDE the extension: loading this extension adds methods (device_zeros, _devreduce!, _st_*) that invalidate the
# callers of the generic fallbacks cached in BlockAMR's own pkgimage (~2500 MethodInstances: CPU fixture 0.3 s -> 21 s once CUDA is present).
# Compiling the same CPU fixture here caches those callers WITH the extension's methods in the world, so they stay valid at load.  CPU backend, no GPU, no ENV.
import PrecompileTools
PrecompileTools.@setup_workload begin
    PrecompileTools.@compile_workload begin
        try
            hz = BlockAMR._pcw_hz(:cpu)
            a = 0.02
            for _ in 1:3; a *= 1.02; BlockAMR.hybrid_step!(hz, a); end
            ck = tempname() * ".jls"
            BlockAMR.save_checkpoint(ck, hz.hier; extra = (mark = 1,))
            rm(ck; force = true)
        catch e
            @warn "BlockAMRCUDAExt precompile workload failed (precompilation continues)" exception = (e, catch_backtrace())
        end
    end
end

end # module
