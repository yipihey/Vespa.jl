# overlap.jl — ADR-0009 S1: no host waits inside a step.
#
# Switches (all Bool; `set_overlap!(; kw...)`, or ENV `BAM_OVERLAP` at load time: `ref` = every switch off = the
# pre-ADR reference behaviour; `s1` = every switch on = the defaults below):
#
#   :nowait    (default ON, bit-identical)  HybridZoom: the Φ_ext evaluation radius (Rmax) stays on the device (the
#              kernel reads it from device memory); the edge counter `bad` is read ONE force evaluation late (async copy
#              into pinned memory + event; a violation still errors, with the scale factor of the evaluation that
#              produced it); the dynamic-frame force is reduced on the device and read back with ONE wait at the end
#              of the evaluation instead of four; the particle-mass sum is cached (`invalidate_mass_cache!`).
#   :cache     (default ON, bit-identical)  topology-keyed caches of per-solve host builds + uploads: the MG interior
#              seed prolongation table (`init = :parent`) and the dm_from_parent! injection tables.
#   :mgpipe    (default ON, bit-identical)  the masked-MG convergence test of cycle i is read while cycle i+1 already runs
#              on the device (speculative cycle; φ of cycle i is snapshotted and restored when the test says stop), and
#              the entry residual + rhs norm come back in one read.  The GPU never drains for a convergence test.
#   :asyncregrid (default ON, bit-identical)  HybridZoom regrid: the topology change stays where the reference has it
#              (start of step n+1, from the positions at the end of step n — no lag), but the per-level host builds
#              (job tables, geometry, particle lookup, MG cluster geometry) run on CPU threads while the device runs the
#              step; each level's tables are installed when the force evaluation first needs them (`regrid_async.jl`).

#   :mgfuse    (default ON, bit-identical, GPU backends)  the coarsest masked-MG level's 2·nub red-black passes run in ONE
#              single-workgroup launch instead of 2·nub launches (S0 found the MG launch-bound: ~250 launches per V-cycle,
#              160 of them on the ≤ 6-cell-thick coarsest grid).

#   :fastcompact (default ON, bit-identical; ADR-0009 S2)  `compact_level!` renumbers the block registries (tilemap / byorigin)
#              in place instead of clearing and re-registering every block: the host half of the Morton compaction was
#              1.0 s of the 1.15 s per four regrids on N1 (0.25 s per regrid, single-threaded Dict work).

const _OVL = Dict{Symbol,Bool}(:nowait => true, :cache => true, :mgpipe => true, :asyncregrid => true, :mgfuse => true, :fastcompact => true)

"""
    set_overlap!(; nowait, cache, mgpipe, asyncregrid, mgfuse, fastcompact) -> Dict

Toggle the ADR-0009 S1 overlap switches (see `overlap.jl`).  `set_overlap!(:ref)` turns everything off (the reference
path); `set_overlap!(:s1)` restores the defaults.
"""
function set_overlap!(; kw...)
    for (k, v) in kw
        haskey(_OVL, k) || error("set_overlap!: unknown switch $k (known: $(collect(keys(_OVL))))")
        _OVL[k] = Bool(v)
    end
    return copy(_OVL)
end
function set_overlap!(mode::Symbol)
    if mode === :ref
        for k in keys(_OVL); _OVL[k] = false; end
    elseif mode === :s1
        for k in keys(_OVL); _OVL[k] = true; end
    else
        error("set_overlap!: mode must be :ref or :s1")
    end
    return copy(_OVL)
end
# Under `:managed` memory the device-side extras of :mgpipe (a φ-sized snapshot buffer + one speculative V-cycle per
# solve) and :mgfuse (one workgroup walking a possibly host-resident coarse grid) are OFF unless forced: at 1.9× device
# oversubscription the S1 W-cycle measured 2× slower than the reference (more page traffic per root step, ADR-0009 S1),
# at 0.8× no faster.  Managed memory is the legacy out-of-core path that S3's pinned staging replaces.
const _MANAGED_FORCE = Ref(false)
"Allow :mgpipe/:mgfuse under `:managed` memory (default false: they are off there, see overlap.jl)."
set_overlap_managed!(on::Bool) = (_MANAGED_FORCE[] = on)
@inline function overlap(k::Symbol)
    v = _OVL[k]
    (v && (k === :mgpipe || k === :mgfuse) && memory_mode() === :managed && !_MANAGED_FORCE[]) && return false
    return v
end
overlap_mode() = copy(_OVL)
function _overlap_from_env!()
    m = get(ENV, "BAM_OVERLAP", "")
    m == "" && return nothing
    if m in ("ref", "s1")
        set_overlap!(Symbol(m))
    else                                         # comma list of switches to turn OFF, e.g. "-mgpipe,-asyncregrid"
        for t in split(m, ",")
            t = strip(t); startswith(t, "-") || error("BAM_OVERLAP: ref | s1 | -switch[,-switch...]")
            set_overlap!(; Symbol(t[2:end]) => false)
        end
    end
    return nothing
end

# ── backend hooks: pinned host buffers, async D2H, events, device-resident reductions ────────────────────────────────
# CPU defaults (synchronous, trivially "ready"); the CUDA extension overrides them.
_pinned_host(::Any, ::Type{T}, n::Integer) where {T} = zeros(T, n)
"Start copying device `d` into host `h`; returns an event (CPU: `nothing`, the copy is done)."
_async_d2h!(h::AbstractVector, d::AbstractVector) = (copyto!(h, d); nothing)
_event_done(::Nothing) = true
_event_wait!(::Nothing) = nothing

"""
    _devreduce!(R, f, op, As...; init = nothing) -> R

`R[1] = mapreduce(f, op, As...)` WITHOUT reading the result on the host: the same reduction (same kernel, same tree,
same `init` → the same bits) as the device `mapreduce`, left in the 1-element device array `R` (eltype = the
reduction's element type).  CPU arrays: a plain mapreduce.
"""
function _devreduce!(R::AbstractVector, f, op, As...; init = nothing)
    R[1] = init === nothing ? mapreduce(f, op, As...) : mapreduce(f, op, As...; init)
    return R
end

"""
    LaggedRead(be, T, n)

A device buffer `dev` (n × T) with a pinned host twin.  `issue!(lr, tag)` starts the async copy and records an event;
`fetch!(lr)` waits for it (a host wait only if the copy has not finished yet) and returns `(host, tag)`.
"""
mutable struct LaggedRead{T,D}
    dev::D
    host::Vector{T}
    ev::Any
    tag::Any
    pending::Bool
end
LaggedRead(be, ::Type{T}, n::Integer) where {T} = LaggedRead{T,Any}(device_zeros(be, T, (n,)), _pinned_host(be, T, n), nothing, nothing, false)
function issue!(lr::LaggedRead, tag = nothing)
    lr.ev = _async_d2h!(lr.host, lr.dev); lr.tag = tag; lr.pending = true
    return lr
end
ready(lr::LaggedRead) = !lr.pending || _event_done(lr.ev)
function fetch!(lr::LaggedRead; site::Symbol = :lagged_read)
    lr.pending || return (lr.host, lr.tag)
    _event_done(lr.ev) || (_hw!(site); _event_wait!(lr.ev))
    lr.pending = false; lr.ev = nothing
    return (lr.host, lr.tag)
end
