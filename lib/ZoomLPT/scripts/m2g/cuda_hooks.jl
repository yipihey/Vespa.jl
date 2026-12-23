# CUDA hooks of the level-streaming cache (src/m2g_store.jl): pinned host buffers, H2D / D2H copy streams ordered with events.
using CUDA
mutable struct CudaHooks{S1,S2} <: Main.M2GIC.M2GMG.M2GStore.Hooks
    h2d::S1
    d2h::S2
    pairs::Vector{Tuple{CUDA.CuEvent,CUDA.CuEvent}}
    pinned_bytes::Int
    copy_s::Float64
    t_pin::Float64
end
CudaHooks() = CudaHooks(CUDA.CuStream(flags=CUDA.STREAM_NON_BLOCKING), CUDA.CuStream(flags=CUDA.STREAM_NON_BLOCKING), Tuple{CUDA.CuEvent,CUDA.CuEvent}[], 0, 0.0, 0.0)
const MS = Main.M2GIC.M2GMG.M2GStore
MS.dev_alloc(::CudaHooks, T, dims) = CuArray{T}(undef, dims...)
MS.dev_free!(::CudaHooks, a) = CUDA.unsafe_free!(a)
function MS.host_alloc(h::CudaHooks, T, dims)
    t0 = time(); A = Array{T}(undef, dims...); CUDA.pin(A); h.pinned_bytes += sizeof(A); h.t_pin += time() - t0; A
end
MS.dev_zero!(::CudaHooks, a) = (fill!(a, 0); nothing)
MS.mark(::CudaHooks) = (e = CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING); CUDA.record(e, CUDA.stream()); e)
function _copy!(h, s, after, f, nbytes)
    for e in after; CUDA.wait(e, s); end
    t0 = CUDA.CuEvent(); t1 = CUDA.CuEvent()
    CUDA.record(t0, s); f(s); CUDA.record(t1, s)
    push!(h.pairs, (t0, t1))
    return t1
end
MS.h2d!(h::CudaHooks, dev, host, after) = _copy!(h, h.h2d, after, s -> unsafe_copyto!(pointer(dev), pointer(host), length(dev); stream=s, async=true), sizeof(dev))
MS.d2h!(h::CudaHooks, host, dev, after) = _copy!(h, h.d2h, after, s -> unsafe_copyto!(pointer(host), pointer(dev), length(dev); stream=s, async=true), sizeof(dev))
MS.wait_compute!(::CudaHooks, ev) = (ev === nothing || CUDA.wait(ev, CUDA.stream()); nothing)
MS.ev_done(::CudaHooks, ev) = ev === nothing || CUDA.isdone(ev)
MS.ev_sync!(::CudaHooks, ev) = (ev === nothing || CUDA.synchronize(ev); nothing)
function MS.copy_time(h::CudaHooks)
    t = 0.0
    for (a, b) in h.pairs
        CUDA.isdone(b) || CUDA.synchronize(b)
        t += CUDA.elapsed(a, b)
    end
    empty!(h.pairs); h.copy_s += t
    return h.copy_s
end
