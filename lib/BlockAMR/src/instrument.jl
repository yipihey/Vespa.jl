# instrument.jl — overlap instrumentation (ADR-0009 S0).  OPT-IN, zero cost when off.
#
# Three lenses on "is the GPU kept busy":
#
#   * HOST WAITS: every blocking device→host read or synchronization that BlockAMR itself initiates
#     inside a step (reductions read on the host, `to_host`, `Array(device)` readbacks).  Sites call
#     `_hw!(:site)`; the count per site says WHERE the pipeline drains.  Off ⇒ one `Ref` test.
#   * BYTES: H2D / D2H bytes that BlockAMR initiates (`to_device`, `to_host`, table uploads,
#     readbacks).  Driver paging under `:managed` is NOT visible here (measure it with the PCIe
#     counters, `bench/overlap/`).
#   * PHASES: the sync-accurate `_tic/_toc` timers of stepping.jl (enable_timers!) now also cover
#     HybridZoom (`:hz_*` phases).
#
# The GPU busy fraction (kernel time / wall) needs the device timeline: the CUDA extension provides
# `profile_device(f)` (CUPTI, the integrated CUDA.jl profiler), which also counts the synchronizing
# API calls of the driver — the ground truth the site counters are checked against.
#
# Thread safety: counters may be bumped from a regrid worker task (S1 concurrent regrid), so updates
# take a lock — only when instrumentation is on.

const _INSTR = Ref(false)
const _HWAIT = Dict{Symbol,Int}()      # host waits by site
const _XFER  = Dict{Symbol,Int}()      # :h2d / :d2h bytes, :h2d_n / :d2h_n transfer counts
const _ILOCK = ReentrantLock()

"Turn the host-wait / transfer counters on (`true`) or off.  Returns the new state."
enable_instrumentation!(on::Bool = true) = (_INSTR[] = on; on)
instrumenting() = _INSTR[]
"Zero the host-wait and transfer counters."
reset_instrumentation!() = lock(_ILOCK) do
    empty!(_HWAIT); empty!(_XFER); nothing
end

_isdevarr(a) = !(a isa Array) && !(a isa SubArray{<:Any,<:Any,<:Array})

"Count one host wait at `site` (and `nbytes` read back D2H).  No-op unless instrumentation is on."
@inline function _hw!(site::Symbol, nbytes::Integer = 0)
    _INSTR[] || return nothing
    _hw_slow!(site, Int(nbytes))
    return nothing
end
@noinline function _hw_slow!(site::Symbol, nbytes::Int)
    lock(_ILOCK) do
        _HWAIT[site] = get(_HWAIT, site, 0) + 1
        if nbytes > 0
            _XFER[:d2h] = get(_XFER, :d2h, 0) + nbytes
            _XFER[:d2h_n] = get(_XFER, :d2h_n, 0) + 1
        end
    end
    return nothing
end
"Host wait at `site` if `a` is a device array (CPU arrays never wait)."
@inline _hwa!(site::Symbol, a, nbytes::Integer = 0) = (_INSTR[] && _isdevarr(a) && _hw_slow!(site, Int(nbytes)); nothing)

"Count `nbytes` uploaded H2D (pageable source) to a device array `dest`."
@inline function _h2d!(dest, nbytes::Integer)
    (_INSTR[] && _isdevarr(dest)) || return nothing
    lock(_ILOCK) do
        _XFER[:h2d] = get(_XFER, :h2d, 0) + Int(nbytes)
        _XFER[:h2d_n] = get(_XFER, :h2d_n, 0) + 1
    end
    return nothing
end

"""
    instrumentation() -> NamedTuple

`(; host_waits, by_site, h2d, d2h, h2d_n, d2h_n)` accumulated since the last `reset_instrumentation!()`.
"""
function instrumentation()
    lock(_ILOCK) do
        (; host_waits = isempty(_HWAIT) ? 0 : sum(values(_HWAIT)), by_site = copy(_HWAIT),
           h2d = get(_XFER, :h2d, 0), d2h = get(_XFER, :d2h, 0), h2d_n = get(_XFER, :h2d_n, 0), d2h_n = get(_XFER, :d2h_n, 0))
    end
end

"Difference of two `instrumentation()` snapshots (`b − a`)."
function instrumentation_delta(a, b)
    by = Dict{Symbol,Int}()
    for (k, v) in b.by_site
        d = v - get(a.by_site, k, 0); d != 0 && (by[k] = d)
    end
    return (; host_waits = b.host_waits - a.host_waits, by_site = by, h2d = b.h2d - a.h2d, d2h = b.d2h - a.d2h,
            h2d_n = b.h2d_n - a.h2d_n, d2h_n = b.d2h_n - a.d2h_n)
end

"Print the host-wait / transfer counters (per `nsteps` if given)."
function instrumentation_report(s = instrumentation(); nsteps::Integer = 1, io = stdout)
    f = 1 / max(nsteps, 1)
    @printf(io, "── host waits ── %.1f per step (%d total over %d steps); H2D %.3f MB/step (%.1f uploads), D2H %.3f MB/step (%.1f reads)\n",
            s.host_waits * f, s.host_waits, nsteps, s.h2d * f / 1e6, s.h2d_n * f, s.d2h * f / 1e6, s.d2h_n * f)
    for (k, v) in sort(collect(s.by_site); by = x -> -x[2])
        @printf(io, "  %-26s %8.1f /step\n", k, v * f)
    end
    return nothing
end

"""
    profile_device(f) -> NamedTuple

Run `f()` under the device profiler and summarize the device timeline:
`(; wall, busy, kernel_s, nkernels, memcpy_s, h2d, d2h, d2d, nsync, sync_s, nlaunch, by_kernel, by_api)`.
`busy` = union of kernel intervals / wall.  `nsync` = synchronizing driver calls (stream/context/event
synchronize; the ground truth of host waits).  Provided by the CUDA extension (`using CUDA`).
"""
function profile_device end
