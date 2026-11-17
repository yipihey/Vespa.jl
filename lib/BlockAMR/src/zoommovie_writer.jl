# zoommovie_writer.jl — on-disk zoom-movie stream (format v1) for the browser
# player (tools/zoommovie/player.html).
#
# A movie is a directory:
#   manifest.json   geometry, channel names, codec constants, timeline
#   index.bin       48-byte little-endian records, append-only:
#                     f64 t | u64 ku | u64 kv | u32 chunk | u32 offset | u32 nbytes |
#                     u32 root | u8 level | u8 axis | u8 kind | u8 flags | u32 0
#                   kind: 0 gas, 1 dm; +128 = tombstone (footprint gone, no payload)
#                   flags: 1 = keyframe (decodable without earlier records)
#   chunks.bin      20-byte records: u32 segment | u64 offset | u32 clen | u32 ulen
#   seg_NNNNN.bin   zlib-deflated chunks, each a concatenation of record payloads
#
# Values are integer codes round(log2(x)·1024) — ABSOLUTE, the same number on
# every level and at every time (1/1024 octave = 0.07 %).  A footprint has
# 2·nch planes, plane = 2·(channel−1) + {0: E, 1: S}, pixel u + B·v.  For the gas
# the three W channels are stored as T = W/D (log₂ Kelvin codes): smoother and
# far narrower in range; the player multiplies back to composite.
#
# Record payload:  u16 present | u16 key | u16 seq | u16 0, then per present
# plane (ascending):  i32 base, 256 low bytes, 256 high bytes of i16 residuals.
#   key plane    value = (previous non-empty value in raster order, initially
#                base) + residual;  residual −32768 = empty pixel
#   delta plane  value = previous value of this pixel + residual
#   seq bit c    channel c's S plane equals its E plane (no finer material);
#                it is not stored and follows E
# Planes absent from a record keep their value.
#
# Emission is closed-loop and error-budgeted.  The writer holds, per footprint
# KEY, the codes the player holds.  A plane is rewritten when some pixel is off
# by more than its tolerance, and within a written plane pixels inside their
# tolerance get residual 0.  The tolerance of a pixel is set by what it
# contributes to anything a viewer can see:
#   S planes       eps/2 of the value
#   E planes       eps/2 of m, the SMALLEST column (levels ≥ this one) of any
#                  finer pixel inside it — an exclusive layer buried under finer
#                  material may be off by a large factor without showing
# so the composite at any zoom stays within about `eps` (gas 1 %, dm 5 %).
# A footprint is written at most once per `mstep` substeps of its own level
# unless a pixel is more than `burst` tolerances off or its structure changed
# (the player interpolates in log between records); every ZM_KEYINT-th record of
# a footprint is a keyframe.
#
# INTERIM: gating and encoding run on the host (one image readback per tap).

# zlib by name: resolves to the libz bundled with Julia (no package dependency —
# Zlib_jll would have to enter every downstream manifest)
const libz = "libz"

const ZM_STEP   = 1024                 # codes per octave
const ZM_EMPTY  = typemin(Int32)
const ZM_KEYINT = 32                   # records between keyframes of one footprint
const ZM_CHUNK  = 1 << 19              # uncompressed bytes per deflate chunk
const ZM_TOLMAX = Int32(24 * ZM_STEP)
const _ZM_REC   = 48

mutable struct _ZMFoot
    R      :: Matrix{Int32}            # (plane, pixel) codes the player holds
    seq    :: UInt16
    have   :: Bool
    nsince :: Int                      # records since the last keyframe
    lastk  :: Int64                    # level substep count at the last write
end

mutable struct ZoomMovieWriter
    dir     :: String
    mv      :: ZoomMovie
    eps_gas :: Float64
    eps_dm  :: Float64
    mstep   :: Int
    burst   :: Int
    shift   :: Float64
    t_root  :: Float64
    feet    :: Dict{NTuple{3,UInt8},Dict{NTuple{2,UInt64},_ZMFoot}}
    mcache  :: Dict{NTuple{3,UInt8},Tuple{Dict{NTuple{2,UInt64},Int},Array{Float64,3}}}
    idx     :: IOStream
    chk     :: IOStream
    seg     :: IOStream
    segid   :: Int
    segmax  :: Int
    buf     :: IOBuffer
    nchunk  :: Int
    nrec    :: Int
    nwritten :: Vector{Int}            # payload records per level
    nskipped :: Vector{Int}            # footprints examined and left alone, per level
    nplanes  :: Vector{Int}            # planes written per level
    nbytes   :: Vector{Int}            # uncompressed payload bytes per level
    cbytes  :: Int                     # compressed bytes written
    kbytes  :: Vector{Int}             # uncompressed payload bytes: gas, dm
    timeline :: Vector{NTuple{3,Float64}}
    meta    :: Dict{String,Any}
    axes    :: Vector{Int}             # line-of-sight axes that are streamed (default 1:3)
end

"""
    ZoomMovieWriter(dir, mv, hier; eps_gas = 0.01, eps_dm = 0.05, mstep = 4, burst = 3, shift = 0.0, t0 = 0.0)

Stream `mv`'s layers into the movie directory `dir` (created; an existing movie
there is overwritten).  Installs itself as `mv.ontap`, so with
`BlockAMR.ZOOMMOVIE[] = mv` every level substep is examined and what moved
outside the error budget is written, stamped with its own level's time.
`eps_*` is the target relative error of the composited column at any zoom;
`mstep` the minimum number of level substeps between writes of one footprint
— a courtesy only: anything more than `burst` tolerances off, and every
structural change, is written at once, so the error never exceeds about
`burst·eps` and is back inside `eps` within `mstep` substeps.  `shift` (pixels,
EXPERIMENTAL, off by default) lets a pixel differ by that fraction of the spread
of its 3×3 neighbourhood, i.e. not count a sub-pixel displacement as an error;
on the demo it saved 17 % of the bytes for 5–10 % errors — not worth it as is.
Call `zoommovie_dm!(w, hier, parts; mass_code)` for the dark matter,
`zoommovie_mark!(w; a)` once per root step, `zoommovie_sync!(w, hier)` to bring
everything up to date, and `close(w)` / `flush(w)` to finalize the manifest.
The browser player is copied into `dir` as `index.html`.
"""
function ZoomMovieWriter(dir::AbstractString, mv::ZoomMovie, hier::AMRHierarchy;
                         eps_gas::Real = 0.01, eps_dm::Real = 0.05, mstep::Integer = 4,
                         burst::Integer = 3, shift::Real = 0.0, t0::Real = 0.0, segment_bytes::Integer = 256 << 20,
                         axes = 1:3, box_length::Real = 1.0, length_unit::AbstractString = "box")
    mkpath(dir)
    for f in readdir(dir)
        (startswith(f, "seg_") || f in ("index.bin", "chunks.bin", "manifest.json")) &&
            rm(joinpath(dir, f))
    end
    w = ZoomMovieWriter(String(dir), mv, Float64(eps_gas), Float64(eps_dm), Int(mstep), Int(burst), Float64(shift),
                        Float64(t0),
                        Dict{NTuple{3,UInt8},Dict{NTuple{2,UInt64},_ZMFoot}}(),
                        Dict{NTuple{3,UInt8},Tuple{Dict{NTuple{2,UInt64},Int},Array{Float64,3}}}(),
                        open(joinpath(dir, "index.bin"), "w"),
                        open(joinpath(dir, "chunks.bin"), "w"),
                        open(joinpath(dir, "seg_00000.bin"), "w"), 0, Int(segment_bytes),
                        IOBuffer(), 0, 0, Int[], Int[], Int[], Int[], 0, [0, 0], NTuple{3,Float64}[],
                        Dict{String,Any}("B" => hier.B, "nbase" => collect(hier.nbase),
                                         "box" => hier.box, "box_length" => Float64(box_length),
                                         "length_unit" => String(length_unit)), collect(Int, axes))
    mv.ontap = (m, h, l) -> _zm_ontap(w, h, l)
    mv.onregrid = (m, h, l) -> _zm_onregrid(w, h, l)
    player = joinpath(@__DIR__, "..", "tools", "zoommovie", "player.html")
    isfile(player) && cp(player, joinpath(dir, "index.html"); force = true)
    flush(w)
    return w
end

# level-l time at its current substep count: root start + (substeps into the
# root step)/2^l of the root dt.  Level 0's tap closes the root step.
function _zm_time(w::ZoomMovieWriter, hier::AMRHierarchy, l::Int)
    n = Int64(1) << l
    k = hier.nstep[l + 1] % n
    k == 0 && (k = n)
    return w.t_root + Float64(hier.λ) * level_dx(hier, 0) * (k / n)
end

function _zm_ontap(w::ZoomMovieWriter, hier::AMRHierarchy, l::Int)
    t = _zm_time(w, hier, l)
    _zm_write_level!(w, hier, l, t, false, true)
    if l == 0
        w.t_root = t
        push!(w.timeline, (Float64(w.mv.root), t, get(w.meta, "a_now", NaN)::Float64))
    end
    return nothing
end

# Blocks were added on level l+1 at the START of a level-l substep (grow_level!):
# level l's leaf set and level l+1's footprints changed together, so both are
# re-projected and their structural changes written with the same time stamp.
function _zm_onregrid(w::ZoomMovieWriter, hier::AMRHierarchy, l::Int)
    n = Int64(1) << l
    t = w.t_root + Float64(hier.λ) * level_dx(hier, 0) * ((hier.nstep[l + 1] % n) / n)
    mv = w.mv
    ot = mv.ontap; mv.ontap = nothing
    try
        l + 2 <= length(hier.levels) && zoommovie_tap!(mv, hier, l + 1)
        zoommovie_tap!(mv, hier, l)
    finally
        mv.ontap = ot
    end
    l + 2 <= length(hier.levels) && _zm_write_level!(w, hier, l + 1, t, false, true)
    _zm_write_level!(w, hier, l, t, false, true)
    return nothing
end

"""
    zoommovie_regrid!(w, hier)

Call right after a root-cadence `regrid!`: re-projects every level on the new
topology and writes what changed (new footprints, tombstones, leaf-set changes)
with one common time stamp.
"""
zoommovie_regrid!(w::ZoomMovieWriter, hier::AMRHierarchy) = zoommovie_keyframe!(w, hier)

@inline _zm_code(v::Float64) =
    (isfinite(v) && v > 0) ? round(Int32, log2(v) * ZM_STEP) : ZM_EMPTY
# tolerance (codes) for an allowed relative error x of the value
@inline _zm_tol(x::Float64) =
    (isfinite(x) && x > 0) ? Int32(min(floor(log2(1 + x) * ZM_STEP), Float64(ZM_TOLMAX))) : Int32(0)

# m = E + (children ? min over the 2×2 child pixels of the child's m : 0)
function _zm_min_subtree(w::ZoomMovieWriter, kind::UInt8, l::Int, a::Int, keys_, E, B::Int)
    nch, B2, nfp = size(E)
    m = copy(E)
    cc = get(w.mcache, (kind, UInt8(l + 1), UInt8(a)), nothing)
    if cc !== nothing
        cidx, cm = cc
        Bh = B >> 1
        @inbounds for (f, key) in enumerate(keys_), qv in 0:1, qu in 0:1
            ci = get(cidx, (UInt64(2key[1]) + UInt64(qu), UInt64(2key[2]) + UInt64(qv)), 0)
            ci == 0 && continue
            for v in 0:Bh-1, u in 0:Bh-1, c in 1:nch
                q00 = 2v * B + 2u + 1
                mn = min(cm[c, q00, ci], cm[c, q00 + 1, ci], cm[c, q00 + B, ci], cm[c, q00 + B + 1, ci])
                m[c, (v + qv * Bh) * B + u + qu * Bh + 1, f] += mn
            end
        end
    end
    w.mcache[(kind, UInt8(l), UInt8(a))] =
        (Dict((UInt64(k[1]), UInt64(k[2])) => f for (f, k) in enumerate(keys_)), m)
    return m
end

# target codes A and tolerances τ of one footprint; returns the seq mask
function _zm_targets!(A::Matrix{Int32}, τ::Matrix{Int32}, E, S, m, f::Int, dm::Bool, ε::Float64)
    nd = 3; B2 = size(E, 2); seq = UInt16(0)
    τs = _zm_tol(ε)
    @inbounds for c in 1:nd
        pe = 2c - 1; ps = 2c
        cw = c + 3; pte = 2cw - 1; pts = 2cw
        sd = true; sw = true
        for q in 1:B2
            e = E[c, q, f]; s = S[c, q, f]
            sd &= (e == s)
            A[pe, q] = _zm_code(e); A[ps, q] = _zm_code(s)
            td = _zm_tol(ε * m[c, q, f] / e)
            if dm
                τ[pe, q] = td; τ[ps, q] = τs
            else
                we = E[cw, q, f]; ws = S[cw, q, f]
                sw &= (we == ws)
                A[pte, q] = (e > 0 && we > 0 && isfinite(we)) ? round(Int32, log2(we / e) * ZM_STEP) : ZM_EMPTY
                A[pts, q] = (s > 0 && ws > 0 && isfinite(ws)) ? round(Int32, log2(ws / s) * ZM_STEP) : ZM_EMPTY
                tw = _zm_tol(ε * m[cw, q, f] / we) >> 1        # W = D·T: the budget is shared
                τ[pe, q] = min(td, tw); τ[pte, q] = tw
                τ[ps, q] = τs >> 1;     τ[pts, q] = τs >> 1
            end
        end
        sd && (seq |= UInt16(1) << (c - 1))
        (!dm && sd && sw) && (seq |= UInt16(1) << (cw - 1))
    end
    return seq
end

# Slack for sub-pixel motion: how far (codes) pixel q may sit above / below the
# value the player holds, given the spread of that value over the 3×3
# neighbourhood.  A front that has moved by less than `shift` of a pixel is not
# an amplitude error worth bytes — the player shows it `shift` pixels late.
@inline function _zm_slack(R::Matrix{Int32}, p::Int, q::Int, B::Int, shift::Float64)
    u = (q - 1) % B; v = (q - 1) ÷ B
    y = R[p, q]; lo = y; hi = y
    @inbounds for dv in -1:1, du in -1:1
        uu = u + du; vv = v + dv
        (0 <= uu < B && 0 <= vv < B) || continue
        z = R[p, vv * B + uu + 1]
        z == ZM_EMPTY && continue
        lo = min(lo, z); hi = max(hi, z)
    end
    return (Int32(floor(shift * (hi - y))), Int32(floor(shift * (y - lo))))
end

# does plane p need rewriting?  0 no · 1 a delta suffices · 2 emptiness changed ⇒ key;
# +4 when some pixel is off by more than `burst` tolerances (must not wait)
@inline function _zm_plane_state(A::Matrix{Int32}, R::Matrix{Int32}, τ::Matrix{Int32}, p::Int,
                                 burst::Int, shift::Float64, B::Int)
    st = 0
    @inbounds for q in axes(A, 2)
        x = A[p, q]; y = R[p, q]
        if (x == ZM_EMPTY) != (y == ZM_EMPTY)
            return 2
        elseif x != ZM_EMPTY
            d = x - y; t = τ[p, q]
            abs(d) <= t && continue
            if shift > 0
                up, dn = _zm_slack(R, p, q, B, shift)
                t += d > 0 ? up : dn
                abs(d) <= t && continue
            end
            st |= 1
            abs(d) > burst * max(t, 1) && (st |= 4)
        end
    end
    return st
end

# residual actually sent for a true difference d under tolerance t: nothing inside
# the tolerance, otherwise d rounded to a multiple of t (error ≤ t/2) — few
# distinct symbols for the entropy coder, and the decoder needs no side information
@inline function _zm_resid(d::Int32, t::Int32)
    abs(d) <= t && return Int32(0)
    t <= 1 && return clamp(d, Int32(-32767), Int32(32767))
    return clamp(Int32(round(Int64, d / t) * t), Int32(-32767), Int32(32767))
end

function _zm_encode_plane!(io::IO, A::Matrix{Int32}, R::Matrix{Int32}, τ::Matrix{Int32},
                           p::Int, key::Bool, res::Vector{Int16})
    B2 = size(A, 2); base = Int32(0)
    @inbounds if key
        for q in 1:B2
            A[p, q] != ZM_EMPTY && (base = A[p, q]; break)
        end
        pred = base
        for q in 1:B2
            x = A[p, q]
            if x == ZM_EMPTY
                res[q] = typemin(Int16); R[p, q] = ZM_EMPTY
            else
                d = x - pred
                r = _zm_resid(d, τ[p, q])
                res[q] = r % Int16; pred += r; R[p, q] = pred
            end
        end
    else
        for q in 1:B2
            if R[p, q] == ZM_EMPTY
                res[q] = Int16(0)
            else
                d = A[p, q] - R[p, q]
                r = _zm_resid(d, τ[p, q])
                res[q] = r % Int16; R[p, q] += r
            end
        end
    end
    write(io, base)
    @inbounds for q in 1:B2; write(io, (res[q] % UInt16) % UInt8); end
    @inbounds for q in 1:B2; write(io, ((res[q] % UInt16) >> 8) % UInt8); end
    return nothing
end

function _zm_flush_chunk!(w::ZoomMovieWriter)
    data = take!(w.buf)
    isempty(data) && return nothing
    bound = ccall((:compressBound, libz), Culong, (Culong,), length(data))
    out = Vector{UInt8}(undef, bound)
    n = Ref{Culong}(bound)
    rc = ccall((:compress2, libz), Cint, (Ptr{UInt8}, Ref{Culong}, Ptr{UInt8}, Culong, Cint),
               out, n, data, length(data), 6)
    rc == 0 || error("zlib compress2 failed ($rc)")
    if position(w.seg) + n[] > w.segmax && position(w.seg) > 0
        close(w.seg); w.segid += 1
        w.seg = open(joinpath(w.dir, "seg_" * lpad(w.segid, 5, '0') * ".bin"), "w")
    end
    write(w.chk, UInt32(w.segid), UInt64(position(w.seg)), UInt32(n[]), UInt32(length(data)))
    write(w.seg, view(out, 1:Int(n[])))
    w.cbytes += Int(n[]); w.nchunk += 1
    return nothing
end

function _zm_index!(w::ZoomMovieWriter, t::Float64, key::NTuple{2,UInt64}, off::Integer,
                    nbytes::Integer, l::Int, a::Int, kind::Integer, flags::Integer; root = UInt32(w.mv.root))
    write(w.idx, t, key[1], key[2], UInt32(w.nchunk), UInt32(off), UInt32(nbytes),
          UInt32(root), UInt8(l), UInt8(a), UInt8(kind), UInt8(flags), UInt32(0))
    w.nrec += 1
    return nothing
end

# ── ADR-0009 S2: asynchronous tap (pinned readbacks with events + a host compression worker) ───────────────────────────────
# `zoommovie_async!(w)` makes `zoommovie_dm!` (the HybridZoom tap) enqueue the E/S readbacks as pinned-memory copies on the
# compute stream (ordered after the projection kernels, before the next step's kernels reuse the buffers) and return; the
# snapshots whose events are done are handed, in order, to ONE worker task that runs the (unchanged) encoder, so the stream
# bytes are identical to the synchronous path.  Workers never touch the device: the events are polled by the main task
# (`_zm_pump!`, at every tap and at every flush / sync / synchronous write, which first drain the queue).
mutable struct _ZMAsync
    on::Bool
    queue::Vector{Any}                       # snapshots awaiting their copy events (main task only)
    ch::Channel{Any}
    task::Task
    nbusy::Threads.Atomic{Int}               # snapshots handed to the worker and not finished
    err::Base.RefValue{Any}
    pool::Dict{Tuple{DataType,Int},Vector{Any}}
    lock::ReentrantLock
end
const _ZMASYNC = IdDict{Any,_ZMAsync}()
_zm_async_state(w) = _ZMASYNC[w]
function _zm_pool_get(st::_ZMAsync, be, ::Type{T}, n::Integer) where {T}
    lock(st.lock) do
        v = get(st.pool, (T, Int(n)), nothing)
        (v !== nothing && !isempty(v)) ? pop!(v) : _pinned_host(be, T, n)
    end
end
function _zm_pool_put!(st::_ZMAsync, h)
    lock(st.lock) do
        v = get!(Vector{Any}, st.pool, (eltype(h), length(h)))
        length(v) < 12 && push!(v, h)
    end
    return nothing
end
_zm_arr(x::AbstractArray) = x
_zm_arr(x::Tuple) = reshape(view(x[1], 1:x[2] * x[3] * x[4]), x[2], x[3], x[4])

"""
    zoommovie_async!(w, on = true) -> w

Make the HybridZoom DM tap (`zoommovie_dm!`) asynchronous: pinned-buffer readbacks with events, host encoding and
compression on a worker task (needs `julia -t 2` or more to run in parallel with the step; correct with one thread).
`flush(w)` / `close(w)` / `zoommovie_sync!` drain the queue.  The written stream is byte-identical to the synchronous one.
"""
function zoommovie_async!(w::ZoomMovieWriter, on::Bool = true)
    st = get(_ZMASYNC, w, nothing)
    if !on
        st === nothing || (_zm_drain!(w); st.on = false)
        return w
    end
    if st === nothing
        ch = Channel{Any}(typemax(Int))
        st = _ZMAsync(true, Any[], ch, Task(() -> nothing), Threads.Atomic{Int}(0), Ref{Any}(nothing), Dict{Tuple{DataType,Int},Vector{Any}}(), ReentrantLock())
        _ZMASYNC[w] = st
        st.task = Threads.@spawn begin
            for sn in ch
                try
                    _zm_write_snap!(w, sn)
                catch e
                    st.err[] = e
                end
                foreach(b -> _zm_pool_put!(st, b), sn.bufs)
                Threads.atomic_sub!(st.nbusy, 1)
            end
        end
    end
    st.on = true
    return w
end

function _zm_pump!(w::ZoomMovieWriter; block::Bool = false)
    st = get(_ZMASYNC, w, nothing); st === nothing && return nothing
    while !isempty(st.queue)
        sn = st.queue[1]
        if !all(_event_done, sn.ev)
            block || break
            foreach(_event_wait!, sn.ev)
        end
        popfirst!(st.queue)
        Threads.atomic_add!(st.nbusy, 1)
        put!(st.ch, sn)
    end
    return nothing
end

"Wait until every queued asynchronous snapshot is encoded and written; rethrows a worker error."
function _zm_drain!(w::ZoomMovieWriter)
    st = get(_ZMASYNC, w, nothing); st === nothing && return nothing
    _zm_pump!(w; block = true)
    while st.nbusy[] > 0
        sleep(0.0005)
    end
    if st.err[] !== nothing
        e = st.err[]; st.err[] = nothing; throw(e)
    end
    return nothing
end

# ADR-0009 S2: a level's write is a SNAPSHOT of everything the encoder reads from the device state (E/S of every
# streamed axis, the footprint keys and index, the substep count and the root counter), then the ENCODING of the snapshot
# (host only: tolerances, delta coding, zlib).  Synchronously the two run back to back (the reference path); asynchronously
# (`zoommovie_async!`) the snapshot's device reads are pinned-memory copies with events and the encoding runs on a worker.
struct _ZMSnap
    l::Int; B::Int; t::Float64; dm::Bool; capped::Bool; kstep::Int; root::UInt32
    axes::Vector{Int}; keys::Vector{Any}; index::Vector{Any}; E::Vector{Any}; S::Vector{Any}   # per streamed axis
    ev::Vector{Any}                  # copy-completion events (async), pinned buffers to release afterwards
    bufs::Vector{Any}
end

function _zm_snapshot(w::ZoomMovieWriter, hier::AMRHierarchy, l::Int, t::Float64, dm::Bool, capped::Bool; async::Bool = false)
    zl = w.mv.levels[l + 1]
    zl === nothing && return nothing
    B = hier.B; B2 = B^2; nch = dm ? ZM_NDM : ZM_NGAS
    st = async ? _zm_async_state(w) : nothing
    snap = _ZMSnap(l, B, t, dm, capped, Int(hier.nstep[l + 1]), UInt32(w.mv.root), copy(w.axes), Any[], Any[], Any[], Any[], Any[], Any[])
    for a in w.axes
        vw = zl.views[a]
        nfp = length(vw.keys)
        push!(snap.keys, copy(vw.keys)); push!(snap.index, copy(vw.index))
        src = (dm ? vw.Ed : vw.E, dm ? vw.Sd : vw.S)
        if async
            hs = map(src) do d
                h = _zm_pool_get(st, hier.be, eltype(d), length(d))
                push!(snap.bufs, h)
                push!(snap.ev, _async_d2h!(h, d))
                h
            end
            push!(snap.E, (hs[1], nch, B2, nfp)); push!(snap.S, (hs[2], nch, B2, nfp))
        else
            push!(snap.E, reshape(to_host(src[1]), nch, B2, nfp)); push!(snap.S, reshape(to_host(src[2]), nch, B2, nfp))
        end
    end
    return snap
end

function _zm_write_level!(w::ZoomMovieWriter, hier::AMRHierarchy, l::Int, t::Float64,
                          dm::Bool, capped::Bool)
    _zm_drain!(w)                                         # order: an asynchronous queue is written first
    snap = _zm_snapshot(w, hier, l, t, dm, capped)
    snap === nothing && return nothing
    return _zm_write_snap!(w, snap)
end

function _zm_write_snap!(w::ZoomMovieWriter, snap::_ZMSnap)
    l = snap.l; B = snap.B; t = snap.t; dm = snap.dm; capped = snap.capped; kstep = snap.kstep
    while length(w.nwritten) < l + 1
        push!(w.nwritten, 0); push!(w.nskipped, 0); push!(w.nplanes, 0); push!(w.nbytes, 0)
    end
    B2 = B^2
    nch = dm ? ZM_NDM : ZM_NGAS
    npl = 2nch
    kind = UInt8(dm ? 1 : 0)
    ε = (dm ? w.eps_dm : w.eps_gas) / 2
    A = Matrix{Int32}(undef, npl, B2); τ = Matrix{Int32}(undef, npl, B2)
    res = Vector{Int16}(undef, B2); rec = IOBuffer()
    for (ia, a) in enumerate(snap.axes)
        keys_ = snap.keys[ia]
        nfp = length(keys_)
        E = _zm_arr(snap.E[ia]); S = _zm_arr(snap.S[ia])
        m = _zm_min_subtree(w, kind, l, a, keys_, E, B)
        feet = get!(Dict{NTuple{2,UInt64},_ZMFoot}, w.feet, (kind, UInt8(l), UInt8(a)))
        for (f, key) in enumerate(keys_)
            k = (UInt64(key[1]), UInt64(key[2]))
            ft = get!(() -> _ZMFoot(fill(ZM_EMPTY, npl, B2), 0x0000, false, 0, Int64(0)), feet, k)
            seq = _zm_targets!(A, τ, E, S, m, f, dm, ε)
            keyframe = !ft.have || ft.nsince >= ZM_KEYINT
            present = UInt16(0); keym = UInt16(0); urgent = false
            for p in 1:npl
                c = (p + 1) >> 1
                (iseven(p) && (seq >> (c - 1)) & 1 == 1) && continue      # S follows E
                # (an S plane leaving "follows E" holds E's codes — a valid delta base)
                st = keyframe ? 2 : _zm_plane_state(A, ft.R, τ, p, w.burst, w.shift, B)
                st == 0 && continue
                present |= UInt16(1) << (p - 1)
                st == 2 && (keym |= UInt16(1) << (p - 1))
                st & 4 != 0 && (urgent = true)
            end
            # rate cap — but never delay a STRUCTURAL change (material appearing or
            # vanishing in a plane, children appearing or vanishing): the levels'
            # layers must change together or the composite shows a hole
            # Likewise a pixel more than `burst` tolerances off is written at once,
            # so the error between capped writes stays bounded by burst·eps.
            structural = keym != 0 || seq != ft.seq
            if (present == 0 && seq == ft.seq) ||
               (capped && !structural && !urgent && kstep - ft.lastk < w.mstep)
                w.nskipped[l + 1] += 1
                continue
            end
            truncate(rec, 0)
            write(rec, present, keym, seq, UInt16(0))
            for p in 1:npl
                (present >> (p - 1)) & 1 == 1 || continue
                _zm_encode_plane!(rec, A, ft.R, τ, p, (keym >> (p - 1)) & 1 == 1, res)
                w.nplanes[l + 1] += 1
            end
            for c in 1:nch                       # S planes that follow E
                (seq >> (c - 1)) & 1 == 1 && (@views ft.R[2c, :] .= ft.R[2c - 1, :])
            end
            data = take!(rec)
            _zm_index!(w, t, k, position(w.buf), length(data), l, a, kind, keyframe ? 1 : 0; root = snap.root)
            write(w.buf, data)
            position(w.buf) >= ZM_CHUNK && _zm_flush_chunk!(w)
            ft.seq = seq; ft.have = true; ft.lastk = kstep
            ft.nsince = keyframe ? 1 : ft.nsince + 1
            w.nwritten[l + 1] += 1; w.nbytes[l + 1] += length(data); w.kbytes[kind + 1] += length(data)
        end
        # tombstones: footprints this stream still shows that no longer exist
        if length(feet) != nfp
            for k in collect(keys(feet))
                haskey(snap.index[ia], (UInt128(k[1]), UInt128(k[2]))) && continue
                _zm_index!(w, t, k, 0, 0, l, a, kind | 0x80, 0; root = snap.root)
                delete!(feet, k)
            end
        end
    end
    return nothing
end

"""
    zoommovie_dm!(w::ZoomMovieWriter, hier, parts; mass_code)

Recompute the dark-matter layers and stream what changed, stamped with the
current root time (call after the particles moved, once per root step).
"""
function zoommovie_dm!(w::ZoomMovieWriter, hier::AMRHierarchy, parts; mass_code)
    st = get(_ZMASYNC, w, nothing)
    if st !== nothing && st.on
        _zm_pump!(w)
        zoommovie_dm!(w.mv, hier, parts; mass_code)
        for l in (length(hier.levels) - 1):-1:0
            isempty(hier.levels[l + 1].live) && continue
            sn = _zm_snapshot(w, hier, l, w.t_root, true, false; async = true)
            sn === nothing || push!(st.queue, sn)
        end
        _zm_pump!(w)
        return w
    end
    zoommovie_dm!(w.mv, hier, parts; mass_code)
    for l in (length(hier.levels) - 1):-1:0
        isempty(hier.levels[l + 1].live) && continue
        _zm_write_level!(w, hier, l, w.t_root, true, false)
    end
    return w
end

"Record the expansion factor for the timeline rows of the following root steps."
zoommovie_mark!(w::ZoomMovieWriter; a::Real) = (w.meta["a_now"] = Float64(a); w)

"""
    zoommovie_sync!(w, hier)

Bring every gas footprint within its error budget now, ignoring the per-level
rate cap (end of run, before a checkpoint, before measuring the stream error).
"""
function zoommovie_sync!(w::ZoomMovieWriter, hier::AMRHierarchy)
    for l in (length(hier.levels) - 1):-1:0
        isempty(hier.levels[l + 1].live) && continue
        _zm_write_level!(w, hier, l, w.t_root, false, false)
    end
    return w
end

"Recompute and write the gas layers of every level now (initial frame, at `w.t_root`)."
function zoommovie_keyframe!(w::ZoomMovieWriter, hier::AMRHierarchy)
    zoommovie_refresh!(w.mv, hier)
    zoommovie_sync!(w, hier)
    isempty(w.timeline) &&
        push!(w.timeline, (Float64(w.mv.root), w.t_root, get(w.meta, "a_now", NaN)::Float64))
    return w
end

# ── HybridZoom (global KDK, no subcycling) ───────────────────────────────────
# HybridZoom steps every level together on one clock and never calls advance_level_w!, so the
# stepping.jl hooks do not fire there.  `hybrid_step!` calls `_hybrid_movie_hook!` at its end
# instead (installed by `zoommovie_hybrid_attach!`; one Ref test per step when off).  DM only:
# the gas layers are skipped (gravity_only hierarchies have no gas), and the NGP deposit weights
# every particle by its own tier mass (`hz.mass`), so coarse tiers carry their true surface density.
# Time stamp of a record: t = ln(a/a0) (uniform in ln a, monotone); the timeline carries a.

mutable struct HybridMovieTap
    w       :: ZoomMovieWriter
    a0      :: Float64
    every   :: Int                 # tap every `every`-th step ...
    dlna    :: Float64             # ... and at least this far (in ln a) from the previous tap
    nstep   :: Int
    last    :: Float64             # ln a at the last tap
    ntap    :: Int
    secs    :: Float64             # wall time spent in taps
end

"The attached HybridZoom movie tap (or `nothing`): called by `hybrid_step!` after every global step."
const HYBRIDMOVIE = Ref{Any}(nothing)

"""
    zoommovie_hybrid_tap!(w, hz; a0 = ...)

One DM tap of a HybridZoom-like state `hz` (needs `hz.hier`, `hz.parts`, `hz.mass`, `hz.a`): stamps the writer with
t = ln(a/a0), re-projects every level's NGP mass-weighted DM layers and streams what moved outside the error budget.
"""
function zoommovie_hybrid_tap!(w::ZoomMovieWriter, hz; a0::Real = get(w.meta, "a0", hz.a))
    w.t_root = log(hz.a / Float64(a0))
    w.mv.root += 1
    zoommovie_mark!(w; a = hz.a)
    src, msrc = _hz_dm_src(hz)
    zoommovie_dm!(w, hz.hier, src; mass_code = msrc)
    push!(w.timeline, (Float64(w.mv.root), w.t_root, hz.a))
    return w
end

"""
    zoommovie_hybrid_attach!(w, a0; every = 1, dlna = 0.0)

Install `w` as the movie of every following `hybrid_step!`.  `every`/`dlna` thin the cadence (a tap happens when
`every` steps AND `dlna` in ln a have passed).  Returns the tap record (timing in `.secs`); `zoommovie_hybrid_detach!()` removes it.
"""
function zoommovie_hybrid_attach!(w::ZoomMovieWriter, a0::Real; every::Integer = 1, dlna::Real = 0.0)
    w.meta["a0"] = Float64(a0)
    HYBRIDMOVIE[] = HybridMovieTap(w, Float64(a0), Int(every), Float64(dlna), 0, -Inf, 0, 0.0)
    return HYBRIDMOVIE[]
end
zoommovie_hybrid_detach!() = (HYBRIDMOVIE[] = nothing; nothing)

function _hybrid_movie_hook!(hz)
    tp = HYBRIDMOVIE[]::HybridMovieTap
    tp.nstep += 1
    la = log(hz.a)
    (tp.nstep % tp.every == 0 && la - tp.last >= tp.dlna) || return nothing
    t0 = time()
    zoommovie_hybrid_tap!(tp.w, hz; a0 = tp.a0)
    tp.last = la; tp.ntap += 1; tp.secs += time() - t0
    return nothing
end

_zm_json(x::AbstractString) = "\"" * escape_string(x) * "\""
_zm_json(x::Real) = isfinite(x) ? string(x) : "null"
_zm_json(x::Union{AbstractVector,Tuple}) = "[" * join((_zm_json(y) for y in x), ",") * "]"

function Base.flush(w::ZoomMovieWriter)
    _zm_drain!(w)
    _zm_flush_chunk!(w)
    flush(w.seg); flush(w.chk); flush(w.idx)
    tmp = joinpath(w.dir, "manifest.json.tmp")
    open(tmp, "w") do io
        println(io, "{")
        println(io, "  \"format\": \"zoommovie\", \"version\": 1,")
        println(io, "  \"B\": ", w.meta["B"], ", \"nbase\": ", _zm_json(w.meta["nbase"]),
                ", \"box\": ", _zm_json(w.meta["box"]), ",")
        println(io, "  \"step\": ", ZM_STEP, ", \"record_bytes\": ", _ZM_REC, ", \"chunk_record_bytes\": 20,")
        println(io, "  \"gas_channels\": ", _zm_json(["D1", "D2", "D3", "T1", "T2", "T3"]), ",")
        println(io, "  \"dm_channels\": ", _zm_json(String.(collect(ZM_DM_CHANNELS))), ",")
        println(io, "  \"axes\": ", _zm_json(w.axes), ", \"box_length\": ", w.meta["box_length"], ", \"length_unit\": ", _zm_json(w.meta["length_unit"]), ",")
        println(io, "  \"eps_gas\": ", w.eps_gas, ", \"eps_dm\": ", w.eps_dm, ", \"mstep\": ", w.mstep, ", \"burst\": ", w.burst, ", \"shift\": ", w.shift, ",")
        println(io, "  \"nrec\": ", w.nrec, ", \"nchunks\": ", w.nchunk, ", \"nsegments\": ", w.segid + 1, ",")
        println(io, "  \"timeline\": ", _zm_json(w.timeline))
        println(io, "}")
    end
    mv(tmp, joinpath(w.dir, "manifest.json"); force = true)
    return w
end

function Base.close(w::ZoomMovieWriter)
    flush(w); close(w.idx); close(w.chk); close(w.seg)
    st = pop!(_ZMASYNC, w, nothing); st === nothing || close(st.ch)
    w.mv.ontap = nothing; w.mv.onregrid = nothing
    return nothing
end

# ── reader (tests, offline tools) ─────────────────────────────────────────────
"""
    zoommovie_read_index(dir) -> Vector of (t, key, chunk, offset, nbytes, root, level, axis, kind, tomb, keyframe)
"""
function zoommovie_read_index(dir::AbstractString)
    out = NamedTuple[]
    open(joinpath(dir, "index.bin")) do io
        while !eof(io)
            t = read(io, Float64); ku = read(io, UInt64); kv = read(io, UInt64)
            ch = read(io, UInt32); off = read(io, UInt32); nb = read(io, UInt32)
            root = read(io, UInt32)
            l = read(io, UInt8); a = read(io, UInt8); kind = read(io, UInt8); fl = read(io, UInt8)
            read(io, UInt32)
            push!(out, (t = t, key = (UInt128(ku), UInt128(kv)), chunk = Int(ch), offset = Int(off),
                        nbytes = Int(nb), root = Int(root), level = Int(l), axis = Int(a),
                        kind = Int(kind & 0x7f), tomb = kind & 0x80 != 0, keyframe = fl & 0x01 != 0))
        end
    end
    return out
end

function _zm_read_chunks(dir::AbstractString)
    raw = read(joinpath(dir, "chunks.bin")); io = IOBuffer(raw); out = NamedTuple[]
    while !eof(io)
        push!(out, (seg = Int(read(io, UInt32)), off = Int(read(io, UInt64)),
                    clen = Int(read(io, UInt32)), ulen = Int(read(io, UInt32))))
    end
    return out
end

function _zm_inflate(dir::AbstractString, c)
    comp = open(joinpath(dir, "seg_" * lpad(c.seg, 5, '0') * ".bin")) do io
        seek(io, c.off); read(io, c.clen)
    end
    out = Vector{UInt8}(undef, c.ulen); n = Ref{Culong}(c.ulen)
    rc = ccall((:uncompress, libz), Cint, (Ptr{UInt8}, Ref{Culong}, Ptr{UInt8}, Culong),
               out, n, comp, length(comp))
    (rc == 0 && n[] == c.ulen) || error("zlib uncompress failed ($rc)")
    return out
end

# apply one record payload to a footprint's codes (the decoder; player.html mirrors it)
function _zm_apply!(R::Matrix{Int32}, data::AbstractVector{UInt8})
    npl, B2 = size(R)
    u16(i) = UInt16(data[i]) | (UInt16(data[i + 1]) << 8)
    present = u16(1); keym = u16(3); seq = u16(5)
    o = 8
    for p in 1:npl
        (present >> (p - 1)) & 1 == 1 || continue
        base = (UInt32(data[o+1]) | (UInt32(data[o+2]) << 8) | (UInt32(data[o+3]) << 16) |
                (UInt32(data[o+4]) << 24)) % Int32
        o += 4
        key = (keym >> (p - 1)) & 1 == 1
        pred = base
        @inbounds for q in 1:B2
            r = Int32((UInt16(data[o + q]) | (UInt16(data[o + B2 + q]) << 8)) % Int16)
            if key
                if r == -32768
                    R[p, q] = ZM_EMPTY
                else
                    pred += r; R[p, q] = pred
                end
            elseif R[p, q] != ZM_EMPTY
                R[p, q] += r
            end
        end
        o += 2B2
    end
    for c in 1:(npl >> 1)
        (seq >> (c - 1)) & 1 == 1 && (@views R[2c, :] .= R[2c - 1, :])
    end
    return R
end

"""
    zoommovie_replay(dir; t = Inf, codes = false) -> Dict((kind, level, axis, key) => planes)

Decode the stream up to time `t`: what the player holds for every live
footprint, as `(plane, u, v)` Float64 arrays of LINEAR values (gas W planes
rebuilt as D·T; 0 where empty), or the raw `(plane, pixel)` Int32 codes with
`codes = true`.
"""
function zoommovie_replay(dir::AbstractString; t::Real = Inf, codes::Bool = false)
    man = read(joinpath(dir, "manifest.json"), String)
    B = parse(Int, match(r"\"B\": (\d+)", man).captures[1])
    idx = zoommovie_read_index(dir); chunks = _zm_read_chunks(dir)
    cache = Dict{Int,Vector{UInt8}}()
    st = Dict{Tuple{Int,Int,Int,NTuple{2,UInt128}},Matrix{Int32}}()
    for r in idx
        r.t <= t || continue
        r.chunk < length(chunks) || break                 # written but not yet flushed
        k = (r.kind, r.level, r.axis, r.key)
        if r.tomb
            delete!(st, k); continue
        end
        npl = r.kind == 0 ? 2ZM_NGAS : 2ZM_NDM
        R = r.keyframe ? (st[k] = fill(ZM_EMPTY, npl, B * B)) : st[k]
        length(cache) > 8 && !haskey(cache, r.chunk) && empty!(cache)
        data = get!(() -> _zm_inflate(dir, chunks[r.chunk + 1]), cache, r.chunk)
        _zm_apply!(R, view(data, r.offset+1:r.offset+r.nbytes))
    end
    codes && return st
    out = Dict{Tuple{Int,Int,Int,NTuple{2,UInt128}},Array{Float64,3}}()
    for (k, R) in st
        npl = size(R, 1); img = zeros(npl, B, B)
        for p in 1:npl, q in 1:B*B
            x = R[p, q]
            x == ZM_EMPTY && continue
            v = exp2(x / ZM_STEP)
            if k[1] == 0 && p > 6                          # T plane → W = D·T
                d = R[p - 6, q]
                v = d == ZM_EMPTY ? 0.0 : v * exp2(d / ZM_STEP)
            end
            img[p, (q - 1) % B + 1, (q - 1) ÷ B + 1] = v
        end
        out[k] = img
    end
    return out
end

"""
    zoommovie_stream_error(dir, mv; dm = false, t = Inf) -> (D, W, T, Dshift, Tshift, nfoot)

Worst relative error of what the stream reproduces against the live layers in
`mv`, over every level, axis and footprint, of the COMPOSITED column (S_l plus
the coarser exclusive layers) — the quantity a viewer sees: `D` for ∫ρⁿdl, `W`
for ∫ρⁿT dl, `T` for the ρⁿ-weighted temperature.  `Dshift`/`Tshift` are the
errors that remain after allowing a one-pixel displacement (the stream value
against the range of the true value over the 3×3 neighbourhood).
"""
function zoommovie_stream_error(dir::AbstractString, mv::ZoomMovie; dm::Bool = false, t::Real = Inf)
    rep = zoommovie_replay(dir; t)
    kind = dm ? 1 : 0; nch = dm ? ZM_NDM : ZM_NGAS
    L = length(mv.levels) - 1
    live = Dict{Tuple{Int,Int},Any}(); strm = Dict{Tuple{Int,Int},Any}()
    for l in 0:L, a in 1:3
        mv.levels[l + 1] === nothing && continue
        lay = zoommovie_layers(mv, l, a; dm)
        live[(l, a)] = lay
        B = size(lay.E, 2); nfp = length(lay.keys)
        E = zeros(nch, B, B, nfp); S = zeros(nch, B, B, nfp)
        for (f, key) in enumerate(lay.keys)
            img = get(rep, (kind, l, a, key), nothing)
            img === nothing && continue
            for c in 1:nch
                E[c, :, :, f] .= img[2c - 1, :, :]; S[c, :, :, f] .= img[2c, :, :]
            end
        end
        strm[(l, a)] = (keys = lay.keys, E = E, S = S)
    end
    eD = 0.0; eW = 0.0; eT = 0.0; sD = 0.0; sT = 0.0; nf = 0
    # error left after allowing a one-pixel displacement: y against the range of x over 3×3
    function shifterr(x, y)
        B = size(x, 1); e = 0.0
        for v in 1:B, u in 1:B
            (x[u, v] > 0 && y[u, v] > 0) || continue
            lo = Inf; hi = 0.0
            for dv in -1:1, du in -1:1
                (1 <= u + du <= B && 1 <= v + dv <= B) || continue
                z = x[u + du, v + dv]
                z > 0 || continue
                lo = min(lo, z); hi = max(hi, z)
            end
            e = max(e, y[u, v] / hi - 1, lo / y[u, v] - 1)
        end
        return e
    end
    for ((l, a), lay) in live, key in lay.keys
        x = _zm_composite_from(live, l, a, key, 0)
        y = _zm_composite_from(strm, l, a, key, 0)
        nf += 1
        for c in 1:3
            m = x[c, :, :] .> 0
            any(m) && (eD = max(eD, maximum(abs.(y[c, :, :][m] ./ x[c, :, :][m] .- 1))))
            sD = max(sD, shifterr(x[c, :, :], y[c, :, :]))
            dm && continue
            sT = max(sT, shifterr(x[c + 3, :, :] ./ max.(x[c, :, :], 1e-300), y[c + 3, :, :] ./ max.(y[c, :, :], 1e-300)))
            mw = m .& (x[c + 3, :, :] .> 0)
            any(mw) || continue
            eW = max(eW, maximum(abs.(y[c + 3, :, :][mw] ./ x[c + 3, :, :][mw] .- 1)))
            tx = x[c + 3, :, :][mw] ./ x[c, :, :][mw]; ty = y[c + 3, :, :][mw] ./ y[c, :, :][mw]
            eT = max(eT, maximum(abs.(ty ./ tx .- 1)))
        end
    end
    return (D = eD, W = eW, T = eT, Dshift = sD, Tshift = sT, nfoot = nf)
end
