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

function BlockAMR.device_zeros(::CUDABackend, ::Type{T}, dims::Dims) where {T}
    if BlockAMR.memory_mode() === :managed
        a = CuArray{T,length(dims),CUDA.UnifiedMemory}(undef, dims)
        fill!(a, zero(T))
        return a
    end
    return CUDA.zeros(T, dims)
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
                h2d += sz; nh2d += 1
            elseif sdev && !ddev
                d2h += sz; nd2h += 1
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
            h2d, d2h, d2d, nh2d, nd2h, nsync, sync_s, nlaunch,
            by_kernel = [(name = k, n = v[1], s = v[2]) for (k, v) in sk[1:min(top, end)]],
            by_api = [(name = k, n = v[1], s = v[2]) for (k, v) in sa[1:min(top, end)]])
end

end # module
