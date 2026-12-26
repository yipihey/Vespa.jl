# stream_parent.jl — ADR-0009 S7: STREAMED PARENT levels (any level ≥ 1 may stream, leaf or not).
#
# A level whose parent is streamed reads that parent through a PARENT WINDOW: a small Level holding exactly the parent
# blocks the child unit needs (the sources of its ghost/interior prolongation, the Dirichlet ring, the :parent seed, its
# blocks' parents for the dm injection), loaded from the parent's pinned host store.  The child unit's job tables are
# built against the window (window-local slots), so every existing kernel runs unchanged with the window standing in
# for the parent level.  A child unit is one chunk of a streamed child (the window is loaded per chunk inside the
# child's pass, on its copy stream) or a whole resident child (one window, loaded on the parent's engine before the
# child's work and kept while the parent's host state is unchanged).
#
# A streamed level WITH children stores its gas and species R and O pools UNPACKED (full frames, ghosts included):
# the children's prolongation reads parent ghost cells, and the reference's values there are the ghost fills of the
# parent's earlier substeps carried through the R/O swap — so both twins are kept, loaded and stored as they are on
# the device.  The parent's own substep then adds, per parent chunk: the coarse C/F flux capture into the children's
# register (stage C), and stage D' = the children's restriction + the reflux into the chunk (the children's register
# entries partitioned by target chunk, groups contiguous because the register is sorted by target block).

# a Level over `slots` of `tmpl` (window-local slots 1:n; arrays unbound — `_st_bind_win!`)
function _st_sublevel(tmpl::Level, slots::AbstractVector; parents = nothing)
    be = tmpl.be; n = length(slots); LT = typeof(tmpl)
    meta = [BlockMeta(tmpl.meta[s].origin, parents === nothing ? tmpl.meta[s].parent : Int32(parents[i]),
                      tmpl.meta[s].offset, tmpl.meta[s].flags) for (i, s) in enumerate(slots)]
    zT = similar(tmpl.D, 0); zF = similar(tmpl.phi, 0)
    c = get(tmpl.tabs, :st_hsc, nothing)                   # host scales, keyed by the topology epoch (static while streamed)
    if c === nothing || c[1] != _topo_epoch(tmpl) || length(c[2][1]) != length(tmpl.Dsc)
        c = (_topo_epoch(tmpl), (Array(tmpl.Dsc), Array(tmpl.Ssc), Array(tmpl.Esc), Array(tmpl.Gsc)))
        tmpl.tabs[:st_hsc] = c
    end
    hsc = c[2]
    sc(i) = to_device(be, Float32[hsc[i][s] for s in slots], Float32)
    nsp = tmpl.nsp
    wl = LT(tmpl.l, tmpl.B, tmpl.ng, tmpl.nd, tmpl.stride, tmpl.P, tmpl.th, n, nsp, be, meta, Int32.(1:n), Int32[],
            Dict{Origin,Vector{Int32}}(), Dict{Origin,Int32}(),
            zT, zT, zT, zT, zT, zT, zT, zT, zT, zT, zT, zT,
            [similar(tmpl.phi, UInt16, 0) for _ in 1:nsp], [similar(tmpl.phi, UInt16, 0) for _ in 1:nsp],
            [similar(tmpl.phi, Float32, 0) for _ in 1:nsp],
            sc(1), sc(2), sc(3), sc(4), zF, zF, zF, to_device(be, Int32.(1:n), Int32), Dict{Symbol,Any}())
    if haskey(tmpl.tabs, :seg)            # layout (a): the tile registry of a window lists its blocks in RANK order, as the compacted parent does (slot order there)
        s2r = _seg_slot2rank(tmpl)
        for i in sortperm(Int32[s2r[Int(s)] for s in slots]); _register!(wl, Int32(i)); end
    else
        for s in Int32(1):Int32(n); _register!(wl, s); end
    end
    _phi_share!(wl, tmpl)
    return wl
end

# M14: [windows built, total window blocks, total runs]
const WIN_STATS = zeros(Float64, 3)
"Parent window of a child unit `cl` (its meta's `parent` = global parent slots) against the parent level `plev`."
function _st_window_host(cl::Level, plev::Level)              # M19: the host part (threadable: no device arrays)
    S = Set{Int32}()
    for J in (build_prolong_jobs(cl, plev), build_prolong_jobs(cl, plev; interior = true)), j in 1:J.njobs
        push!(S, J.jobs[(j - 1) * _JOB + 2])
    end
    for s in cl.live; push!(S, cl.meta[s].parent); end
    slots = sort!(collect(S))
    wmap = Dict{Int32,Int32}(slots[i] => Int32(i) for i in eachindex(slots))
    runs = Tuple{Int,Int,Int}[]                     # (parent s0, window w0, length)
    i = 1
    while i <= length(slots)
        j = i
        while j < length(slots) && slots[j + 1] == slots[j] + 1; j += 1; end
        push!(runs, (Int(slots[i]), i, j - i + 1)); i = j + 1
    end
    return (; slots, wmap, runs, nw = length(slots))
end
function _st_window_finish(h, plev::Level)                    # the window Level (device scales): main thread
    WIN_STATS[1] += 1; WIN_STATS[2] += length(h.slots); WIN_STATS[3] += length(h.runs)
    return (; h.slots, h.wmap, h.runs, wl = _st_sublevel(plev, h.slots), h.nw)
end
_st_window(cl::Level, plev::Level) = _st_window_finish(_st_window_host(cl, plev), plev)

# the window classes a child reads from its parent: gas R and O (the CTU ghost fill runs at θ = 0, but θ·O must see
# the reference's O — exact zeros keep their sign), species R and O, φ, dm
_st_wkeys(pss::StreamLevel) = vcat(pss.gravity_only ? Symbol[] : vcat(collect(_ST_GAS), collect(_ST_GASO)), _st_spkeys(pss),
                                   [_spok(q) for q in 1:pss.nsp], [:phi, :dm])

# M18: the hydro passes (ghost fill + stage) read the parent's gas / species R and O only — not its φ or dm (41 % of the window bytes).  BAM_ST_WINHYDRO=0: all classes.
_st_winkeys_hydro(pss::StreamLevel) = get(ENV, "BAM_ST_WINHYDRO", "1") == "1" ? Symbol[k for k in _st_wkeys(pss) if k !== :phi && k !== :dm] : nothing

# M19: the ghost fill reads the parent at S = (1-θ)·R + θ·O: at θ = 0 (buf :R) the O twins and at θ = 1 (buf :O) the R twins carry zero weight, so a window need not load them
# (a quarter of the window bytes of a 2-substep cycle: the passes at θ0 = 0 and θ1 = 1).  The unloaded buffers keep stale FINITE data (0·x = ±0), the same value up to the sign of an exact zero.
# BAM_ST_WINTH=0 loads both twins always.
# M21 S3b Amendment 6: a ghost fill with a gravity kick also reads the parent's φ
function _st_winkeys_th(pss::StreamLevel, θ::Real, buf::Symbol, l::Int)
    ks = _st_winkeys_th(pss, θ, buf)
    return (ks === nothing || _ghost_kick(l) === nothing) ? ks : vcat(ks, :phi)
end
function _st_winkeys_th(pss::StreamLevel, θ::Real, buf::Symbol)
    ks = _st_winkeys_hydro(pss)
    (ks === nothing || pss.poison || get(ENV, "BAM_ST_WINTH", "1") != "1") && return ks
    if buf === :R && θ == 0
        return Symbol[k for k in ks if !(k in _ST_GASO) && !(k in (_spok(q) for q in 1:pss.nsp))]
    elseif buf === :O && θ == 1
        return Symbol[k for k in ks if !(k in _ST_GAS) && !(k in (_spk(q) for q in 1:pss.nsp))]
    end
    return ks
end

function _st_win_buffers(pss::StreamLevel, nw::Int, lev::Level)
    T = eltype(lev.D)
    d = Dict{Symbol,Any}()
    pack = pss.shared[:pack]::Bool
    for k in _st_wkeys(pss)
        ET = (k in _ST_GAS || k in _ST_GASO) ? T : startswith(String(k), "sp") ? UInt16 : Float32
        d[k] = device_zeros(lev.be, ET, (max(nw, 1) * lev.stride,))
        (pack && _st_packed(k)) && (d[_pkk(k)] = device_zeros(lev.be, ET, (max(nw, 1) * lev.B^3,)))     # M11: staging of the packed actives
    end
    return d
end

function _st_bind_win!(wl, wb::Dict{Symbol,Any}, pss::StreamLevel)
    if pss.gravity_only
        wl.D = similar(wb[:phi], eltype(wl.D), 0)
    else
        wl.D = wb[:D]; wl.S1 = wb[:S1]; wl.S2 = wb[:S2]; wl.S3 = wb[:S3]; wl.Tau = wb[:Tau]; wl.Ge = wb[:Ge]
        wl.Do = wb[:Do]; wl.S1o = wb[:S1o]; wl.S2o = wb[:S2o]; wl.S3o = wb[:S3o]; wl.Tauo = wb[:Tauo]; wl.Geo = wb[:Geo]
    end
    for q in 1:pss.nsp
        wl.sp[q] = wb[_spk(q)]; wl.spo[q] = wb[_spok(q)]
    end
    wl.phi = wb[:phi]; wl.dm = wb[:dm]
    return wl
end

# M14: the staged window copy.  The window is ~70-250 parent blocks in ~40-110 runs (1.8 blocks per run): the per-run x per-class copies were 18 M cuMemcpyHtoDAsync calls (94 s of the
# main thread) in one regrid round.  Here each class is GATHERED (threads, host memcpy) into a pinned staging vector in window order and moved by ONE copy; the F ghost frames of a packed
# parent (compact rows of `hostg`, scattered over the window) go through a device staging array + a scatter kernel on the H2D stream.  Same bytes land at the same window positions
# (a pure copy), so the window is bit-identical; BAM_ST_WINSTAGE=0 restores the per-run copies.
function _st_win_prep!(eng, slot::Int, pss, win, stride::Int, B::Int, ks, fr, pack::Bool; async::Bool = false)
    B3 = B^3; nw = win.nw
    hostg = pss.shared[:hostg]
    _tw0 = time_ns()
    _st_stage_wait!(eng, slot)                             # the previous H2D out of this slot's staging vectors is done (before any of them is regrown)
    XPH[1] += (time_ns() - _tw0) * 1e-9
    # F blocks of the window: (stage row ranges, host rows) -- the same for every class
    pieces = Tuple{Int,Int,Int}[]; fpos = Int32[]; nF = 0                      # (first stage row, hostg row, count)
    if pack
        for (ir, (s0, w0, n)) in enumerate(win.runs), (b0, r0, len) in fr[ir]
            push!(pieces, (nF + 1, r0, len)); for t in 0:len-1; push!(fpos, Int32(w0 - 1 + b0 + t)); end
            nF += len
        end
    end
    jobs = Tuple{Symbol,Symbol,Any,Vector}[]                                  # (class, kind, host source, stage vector)
    for k in ks
        h = pss.host[k]
        if pack && _st_packed(k)
            hg = get(hostg, k, nothing)
            (hg !== nothing && nF > 0) && push!(jobs, (k, :frm, hg, _st_stage_vec!(eng, slot, (k, :frm), eltype(hg), nF * stride)))
            push!(jobs, (k, :act, h, _st_stage_vec!(eng, slot, (k, :act), eltype(h), nw * B3)))
        else
            push!(jobs, (k, :pln, h, _st_stage_vec!(eng, slot, (k, :pln), eltype(h), nw * stride)))
        end
    end
    posv = nF > 0 ? _st_stage_vec!(eng, slot, (:pos, :pos), Int32, nF) : Int32[]
    nF > 0 && copyto!(posv, 1, fpos, 1, nF)
    gather1(ji) = begin
        k, kind, src, v = jobs[ji]
        if kind === :frm
            for (j0, r0, len) in pieces; copyto!(v, (j0 - 1) * stride + 1, src, (r0 - 1) * stride + 1, len * stride); end
        elseif kind === :act
            for (s0, w0, n) in win.runs; copyto!(v, (w0 - 1) * B3 + 1, src, (s0 - 1) * B3 + 1, n * B3); end
        else
            for (s0, w0, n) in win.runs; copyto!(v, (w0 - 1) * stride + 1, src, (s0 - 1) * stride + 1, n * stride); end
        end
        return nothing
    end
    task = nothing
    if async
        # M18: the host gather of the NEXT chunk runs on worker threads while the main thread launches the current chunk's kernels
        XPH[11] += 1
        task = Threads.@spawn begin
            _tg0 = time_ns()
            @sync for ji in eachindex(jobs); Threads.@spawn gather1(ji); end
            XPH[13] += (time_ns() - _tg0) * 1e-9
            nothing
        end
    else
        _tw0 = time_ns()
        Threads.@threads :static for ji in eachindex(jobs); gather1(ji); end
        XPH[2] += (time_ns() - _tw0) * 1e-9; XPH[9] += (time_ns() - _tw0) * 1e-9; XPH[12] += 1
    end
    return (; jobs, posv, nF, nw, B3, task)
end
function _st_win_issue!(eng, prep, wb, stride::Int)
    nbytes = 0; _tw0 = time_ns()
    if prep.task !== nothing
        wait(prep.task)                                    # rethrows a failed gather
        XPH[2] += (time_ns() - _tw0) * 1e-9; XPH[10] += (time_ns() - _tw0) * 1e-9; _tw0 = time_ns()
    end
    (; jobs, posv, nF, nw, B3) = prep
    posd = nothing
    for (k, kind, src, v) in jobs
        if kind === :frm
            posd === nothing && (posd = _st_stage_dev!(eng, Int32, nF); _st_h2d!(eng, posd, 1, posv, 1, nF))
            dev = _st_stage_dev!(eng, eltype(v), nF * stride)
            _st_h2d!(eng, dev, 1, v, 1, nF * stride)
            _st_scatter_frames!(eng, wb[k], dev, posd, nF, stride)
            nbytes += nF * stride * sizeof(eltype(v))
        elseif kind === :act
            _st_h2d!(eng, wb[_pkk(k)], 1, v, 1, nw * B3); nbytes += nw * B3 * sizeof(eltype(v))
        else
            _st_h2d!(eng, wb[k], 1, v, 1, nw * stride); nbytes += nw * stride * sizeof(eltype(v))
        end
    end
    XPH[3] += (time_ns() - _tw0) * 1e-9; XPH[14] += nbytes
    return nbytes
end
_st_win_copy_staged!(eng, slot::Int, pss::StreamLevel, win, wb, stride::Int, B::Int, ks, fr, pack::Bool) =
    _st_win_issue!(eng, _st_win_prep!(eng, slot, pss, win, stride, B, ks, fr, pack), wb, stride)

"M18: start the (asynchronous) host gather of window `win` into the staging vectors of slot `slot`; the result goes to `_st_win_copy!(...; prep)`."
function _st_win_prefetch!(eng, slot::Int, pss::StreamLevel, win, stride::Int, B::Int; keys = nothing)
    pack = pss.shared[:pack]::Bool
    fidx = pss.shared[:fidx]::Vector{Int32}
    fr = pack ? [_st_fruns(fidx, s0, n) for (s0, _, n) in win.runs] : nothing
    ks = keys === nothing ? _st_wkeys(pss) : keys
    return _st_win_prep!(eng, slot, pss, win, stride, B, ks, fr, pack; async = true)
end

# H2D of the window runs from the parent's host store (`h2d!` = the engine copy to use); packed classes go through a
# staging buffer and the unpack kernel (compute stream, after the copy)
# M14: `keys` restricts the classes copied / unpacked (a pass that reads only the parent's φ must not move the other ~20 classes: the φ refresh moved 66 GB in 5.4 M calls per round-1 regrid)
function _st_win_copy!(h2d!, pss::StreamLevel, win, wb::Dict{Symbol,Any}, stride::Int, B::Int; keys = nothing, stg = nothing, prep = nothing)
    prep === nothing || return _st_win_issue!(stg[1], prep, wb, stride)
    pack = pss.shared[:pack]::Bool
    nbytes = 0
    gmode = get(pss.shared, :gmode, false)::Bool
    (pack && !gmode) && error("streamed parent level $(pss.l): packed pools cannot serve a window (configure parents before children)")
    fidx = pss.shared[:fidx]::Vector{Int32}; hostg = pss.shared[:hostg]
    B3 = B^3
    fr = pack ? [_st_fruns(fidx, s0, n) for (s0, _, n) in win.runs] : nothing       # the F sub-runs of each window run (same for every class)
    ks = keys === nothing ? _st_wkeys(pss) : keys
    (stg !== nothing && _st_stage_ok(stg[1]) && get(ENV, "BAM_ST_WINSTAGE", "1") == "1") &&
        return _st_win_copy_staged!(stg[1], stg[2], pss, win, wb, stride, B, ks, fr, pack)
    for k in ks
        h = pss.host[k]
        if pack && _st_packed(k)
            # M11: F frames (ghost cells exact) into the window frame, the packed actives into the staging buffer (`_st_win_unpack!` overlays them)
            hg = get(hostg, k, nothing)
            for (ir, (s0, w0, n)) in enumerate(win.runs)
                if hg !== nothing
                    for (b0, r0, len) in fr[ir]
                        h2d!(wb[k], (w0 - 1 + b0) * stride + 1, hg, (r0 - 1) * stride + 1, len * stride)
                        nbytes += len * stride * sizeof(eltype(hg))
                    end
                end
                h2d!(wb[_pkk(k)], (w0 - 1) * B3 + 1, h, (s0 - 1) * B3 + 1, n * B3)
                nbytes += n * B3 * sizeof(eltype(h))
            end
            continue
        end
        for (s0, w0, n) in win.runs
            h2d!(wb[k], (w0 - 1) * stride + 1, h, (s0 - 1) * stride + 1, n * stride)
            nbytes += n * stride * sizeof(eltype(h))
        end
    end
    return nbytes
end

"M11: unpack the staged packed actives of a window over the F frames (compute stream, after the copies)."
function _st_win_unpack!(pss::StreamLevel, win, wb::Dict{Symbol,Any}; keys = nothing)
    pss.shared[:pack]::Bool || return nothing
    wl = win.wl
    for k in (keys === nothing ? _st_wkeys(pss) : keys)
        _st_packed(k) || continue
        _st_pack!(wl.be, wb[_pkk(k)], wb[k], win.nw, wl.B, wl.ng, wl.nd, wl.stride; unpack = true)
    end
    if _st_winpoison_on()
        fidx = pss.shared[:fidx]::Vector{Int32}
        Fd = to_device(wl.be, UInt8[fidx[s] != 0 ? 0x01 : 0x00 for s in win.slots], UInt8)
        for k in _st_wkeys(pss)
            _st_isgk(k) || continue
            a = wb[k]; pv = eltype(a) <: AbstractFloat ? eltype(a)(NaN) : typemax(eltype(a))
            _st_ghostpoison_k!(wl.be)(a, Fd, Int32(wl.B), Int32(wl.ng), Int32(wl.nd), Int32(wl.stride), pv; ndrange = win.nw * wl.stride)
        end
    end
    return nothing
end

# ── a RESIDENT child of a streamed parent: one window, loaded on the parent's engine, swapped in for the child's work ──
function _st_resident_window!(hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]; plev = hier.levels[l]; pss = _stream(plev)
    w = get(lev.tabs, :st_pwin, nothing)
    if w === nothing || w.topo != (_topo_epoch(lev), length(lev.live)) || w.ptopo !== pss
        win = _st_window(lev, plev)
        tabs = Dict{Symbol,Any}()
        tabs[:pro] = to_device_table(lev.be, build_prolong_jobs(lev, win.wl))
        tabs[:proint] = to_device_table(lev.be, build_prolong_jobs(lev, win.wl; interior = true))
        par, off = _dminj_host(lev)
        tabs[:dminj] = (to_device(lev.be, Int32[win.wmap[p] for p in par], Int32), to_device(lev.be, off, Int32))
        w = (; win, tabs, wb = _st_win_buffers(pss, win.nw, plev), topo = (_topo_epoch(lev), length(lev.live)), ptopo = pss, ver = Ref(-1))
        lev.tabs[:st_pwin] = w
    end
    ver = pss.shared[:version]::Int
    if w.ver[] != ver
        pss.poison && for a in values(w.wb); _st_poison!(a); end
        _st_win_copy!((d, doff, h, hoff, n) -> _st_h2d_ordered!(pss.eng, d, doff, h, hoff, n), pss, w.win, w.wb, plev.stride, plev.B)
        _st_win_unpack!(pss, w.win, w.wb)
        w.ver[] = ver
    end
    _st_bind_win!(w.win.wl, w.wb, pss)
    return w
end

# the windows that stand in for a streamed parent right now (innermost last)
const _ST_SWAPPED = Any[]

"The level in `lo:hi` whose streamed parent is replaced by its window right now (0: none)."
function _st_swapped_level(hier::AMRHierarchy, lo::Int, hi::Int)
    ls = Int[s.l for s in _ST_SWAPPED if s.hier === hier && lo <= s.l <= hi]
    isempty(ls) && return 0
    length(ls) == 1 || error("levels $ls all see a streamed parent through a window: only one streamed-to-resident boundary is supported")
    return ls[1]
end

"""
    _st_unswapped_dm!(f, hier, l)

Run `f()`, which rewrites the DM density of the levels < `l`, on the real levels when level `l`'s parent is currently replaced by its window
(`_st_with_parent!`), then load the parent's new DM density into that window; plain `f()` otherwise.
"""
function _st_unswapped_dm!(f, hier::AMRHierarchy, l::Int)
    i = findlast(s -> s.hier === hier && s.l == l, _ST_SWAPPED)
    i === nothing && return f()
    s = _ST_SWAPPED[i]; pss = _stream(s.plev); w = s.w
    v0 = pss.shared[:version]::Int
    hier.levels[l] = s.plev
    try
        f()
    finally
        hier.levels[l] = w.win.wl
    end
    _st_sync!(pss.eng)
    _st_win_copy!((d, doff, h, hoff, n) -> _st_h2d_ordered!(pss.eng, d, doff, h, hoff, n), pss, w.win, w.wb, s.plev.stride, s.plev.B; keys = (:dm,))
    _st_win_unpack!(pss, w.win, w.wb; keys = (:dm,))             # (packed parent: the copy above only fills the staging buffer of the active cells)
    w.ver[] == v0 && (w.ver[] = pss.shared[:version]::Int)      # (only the DM density changed; a window that was already stale stays stale)
    return nothing
end

"""
    _st_with_parent!(f, hier, l)

Run `f()` with level `l`'s parent replaced by its window when the parent is streamed and `l` is resident (no-op
wrapper otherwise): `hier.levels[l]` is the window Level and `l`'s prolongation / interior-seed / injection tables are
the window-local ones for the duration.
"""
function _st_with_parent!(f, hier::AMRHierarchy, l::Int)
    (l >= 1 && _isstreamed(hier.levels[l]) && !_isstreamed(hier.levels[l + 1]) && !isempty(hier.levels[l + 1].live)) ||
        return f()
    overlap(:cache) || error("a resident level under a streamed parent needs the :cache overlap switch")
    lev = hier.levels[l + 1]; plev = hier.levels[l]
    w = _st_resident_window!(hier, l)
    saved = Dict{Symbol,Any}(k => get(lev.tabs, k, nothing) for k in keys(w.tabs))
    for (k, v) in w.tabs; lev.tabs[k] = v; end
    hier.levels[l] = w.win.wl
    push!(_ST_SWAPPED, (; hier, l, plev, w))
    try
        return f()
    finally
        pop!(_ST_SWAPPED)
        hier.levels[l] = plev
        for (k, v) in saved
            v === nothing ? delete!(lev.tabs, k) : (lev.tabs[k] = v)
        end
    end
end

# ── M13: device-light parent-side tables ────────────────────────────────────────────────────────────────────────────────
# The per-parent-chunk C/F tables (capture / reflux entries, ~144 B per register entry, ~4 GiB over the 3 M-block state) live in PINNED HOST
# memory and are uploaded (stream-ordered on the compute stream, ~MB per chunk) into ONE shared staging array per table kind just before the
# chunk's kernels; the children-mean buffer (rbuf) and the register staging (reg) are one global scratch each (sequential use), sized by the
# largest level.  Same values, same kernels: bitwise.
const _ST_GBUF = Dict{Any,Any}()
"A global device scratch array (`key`) of at least `n` elements of type `T` (grown with the old one freed first)."
function _st_gbuf!(be, key::Symbol, ::Type{T}, n::Int) where {T}
    k = (be, key, T); a = get(_ST_GBUF, k, nothing)
    (a !== nothing && length(a) >= n) && return a
    if a !== nothing; delete!(_ST_GBUF, k); _dev_free!(a); end
    a = device_zeros(be, T, (max(n, 1),)); _ST_GBUF[k] = a
    return a
end
release_st_gbufs!() = (for a in values(_ST_GBUF); _dev_free!(a); end; empty!(_ST_GBUF); nothing)
"Pinned-host copy of `v` (plain array on the CPU)."
_st_pinned(be, v::AbstractVector{T}) where {T} = (h = _st_host_alloc(be, T, length(v)); copyto!(h, 1, v, 1, length(v)); h)
"Upload the host table `h` into the shared staging array `key` (ordered with the compute stream); returns the staging array."
function _st_up!(be, key::Symbol, h::AbstractVector{T}) where {T}
    d = _st_gbuf!(be, key, T, length(h)); _bs_h2d_s!(be, d, 1, h, 1, length(h)); return d
end
_st_cap_dev(be, p) = (n = p.n, ent = _st_up!(be, :cap_ent, p.ent), idx = _st_up!(be, :cap_idx, p.idx))
_st_rf_dev(be, r) = r === nothing ? nothing :
    (ne = r.ne, ng = r.ng, g0 = r.g0, ent = _st_up!(be, :rf_ent, r.ent), idx = _st_up!(be, :rf_idx, r.idx),
     perm = _st_up!(be, :rf_perm, r.perm), gs = _st_up!(be, :rf_gs, r.gs))
"The cached child C/F tables with the shared register staging attached."
_st_cf_bind(be, c) = merge(c, (; reg = _st_gbuf!(be, :cfreg, Float32, c.nmax * c.W)))
function _st_cf_free!(be, c)
    KA.synchronize(be)                       # in-flight uploads read these tables
    for p in c.cap; _st_host_free!(be, p.ent); _st_host_free!(be, p.idx); end
    for r in c.rf; r === nothing && continue; for k in (:ent, :idx, :perm, :gs); _st_host_free!(be, getfield(r, k)); end; end
    return nothing
end
"Replace the level-wide device registry arrays :cf/:cfperm/:cfgs of `clev` by host arrays (frees the device copies); loud failure if a kernel ever reads them."
function _st_cf_park!(clev, ent, perm, gs)
    get(ENV, "BAM_STREAM_CFPARK", "1") == "1" || return nothing
    for (k, v) in ((:cf, ent), (:cfperm, perm), (:cfgs, gs))
        old = get(clev.tabs, k, nothing)
        (old === nothing || old isa Array) && continue
        clev.tabs[k] = v; _dev_free!(old)
    end
    return nothing
end

# ── the parent side: coarse capture, restriction and reflux per parent chunk ─────────────────────────────────────────
# the children's C/F register entries partitioned by target (parent) chunk; built once per (child, parent) topology
function _st_child_cf!(ss::StreamLevel, hier::AMRHierarchy)
    l = ss.l; clev = hier.levels[l + 2]; lev = hier.levels[l + 1]
    key = (_topo_epoch(clev), length(clev.live), get(clev.tabs, :cfn, 0))
    c = get(ss.shared, :childcf, nothing)
    (c !== nothing && c.key == key) && return _st_cf_bind(lev.be, c)
    old = c
    haskey(clev.tabs, :cf) || build_cf_register!(hier, l + 1)
    n = get(clev.tabs, :cfn, 0)::Int
    ent = n == 0 ? Int32[] : Array(clev.tabs[:cf])
    perm = n == 0 ? Int32[] : Array(clev.tabs[:cfperm]); gs = n == 0 ? Int32[1] : Array(clev.tabs[:cfgs])
    nch = length(ss.chunks); be = lev.be; cb = ss.cb
    chunk_of = _st_chunk_of(ss)
    # capture: every entry, by its c_slot's chunk (entry order kept)
    capE = [Int32[] for _ in 1:nch]; capT = [Int32[] for _ in 1:nch]
    for i in 1:n
        e = ent[16(i-1)+1:16i]; cs = Int(e[1]); k = chunk_of(cs)
        e2 = copy(e); e2[1] = Int32(cs - ss.chunks[k].s0 + 1)
        append!(capT[k], e2); push!(capE[k], Int32(i))
    end
    # reflux: the groups (sorted by target block) of each chunk are contiguous
    ng_ = length(gs) - 1
    gch = [chunk_of(ent[16(Int(perm[gs[g]]) - 1) + 1]) for g in 1:ng_]
    rf = Any[]
    for k in 1:nch
        gidx = findall(==(k), gch)
        if isempty(gidx)
            push!(rf, nothing); continue
        end
        g0, g1 = first(gidx), last(gidx)
        @assert gidx == collect(g0:g1)
        es = Int32[perm[ii] for ii in gs[g0]:gs[g1 + 1] - 1]          # global entries in group order
        et = Int32[]
        for e in es
            v = ent[16(Int(e) - 1) + 1:16Int(e)]; v = copy(v); v[1] = Int32(Int(v[1]) - ss.chunks[k].s0 + 1); append!(et, v)
        end
        lgs = Int32[gs[g] - gs[g0] + 1 for g in g0:g1 + 1]
        push!(rf, (ne = length(es), ng = g1 - g0 + 1, g0 = g0, ent = _st_pinned(be, et), idx = _st_pinned(be, es),
                   perm = _st_pinned(be, Int32.(1:length(es))), gs = _st_pinned(be, lgs)))
    end
    W = 6 + clev.nsp
    nmax = max(maximum(length, capE; init = 0), maximum(r -> r === nothing ? 0 : r.ne, rf; init = 0), 1)
    c = (key, W, nmax, cap = [(n = length(capE[k]), ent = _st_pinned(be, isempty(capT[k]) ? zeros(Int32, 16) : capT[k]),
                               idx = _st_pinned(be, isempty(capE[k]) ? Int32[1] : capE[k])) for k in 1:nch], rf)
    old === nothing || _st_cf_free!(be, old)
    ss.shared[:childcf] = c
    # M13: the level-wide device copies of the registry (the per-chunk tables above are built from these host copies) are dead for a streamed parent
    _isstreamed(clev) && _st_cf_park!(clev, ent, perm, gs)      # a RESIDENT child keeps them: its own capture/reflux kernels read them
    return _st_cf_bind(be, c)
end

# stage C addition: the coarse fluxes of the parent chunk into the children's register (capture_coarse!, w = 1)
function _st_capture_coarse!(ss::StreamLevel, hier::AMRHierarchy, ch::StChunk, cl, λ::Float32, γ::Float32)
    c = _st_child_cf!(ss, hier); p = c.cap[ch.c]
    p.n == 0 && return nothing
    clev = hier.levels[ss.l + 2]; be = cl.be; W = Int32(c.W); p = _st_cap_dev(be, p)
    greg = _tabf(clev, :cfreg)
    _sx_regcopy_k!(be)(c.reg, greg, p.idx, W, true; ndrange = p.n * Int(W))
    _capture_coarse_ctu_k!(be)(c.reg, p.ent, gasfields(cl)..., cl.Dsc, cl.Ssc, cl.Esc, cl.Gsc, _vbtab(cl), 1.0f0, λ, γ,
                               Int32(cl.nd), Int32(cl.stride), Int32(clev.nsp); ndrange = p.n)
    _sx_regcopy_k!(be)(greg, c.reg, p.idx, W, false; ndrange = p.n * Int(W))
    return nothing
end

# RK2 variant (gaszoom-stream G1): the stage-input buffer `buf` (:R | :O) of the parent chunk, weight `w`
function _st_capture_coarse_rk2!(ss::StreamLevel, hier::AMRHierarchy, ch::StChunk, cl, buf::Symbol, w::Float32, γ::Float32)
    c = _st_child_cf!(ss, hier); p = c.cap[ch.c]
    p.n == 0 && return nothing
    clev = hier.levels[ss.l + 2]; be = cl.be; W = Int32(c.W); NS = clev.nsp; p = _st_cap_dev(be, p)
    greg = _tabf(clev, :cfreg)
    fc = buf === :R ? gasfields(cl) : gasfields_o(cl)
    sc = buf === :R ? ntuple(q -> cl.sp[q], NS) : ntuple(q -> cl.spo[q], NS)
    _sx_regcopy_k!(be)(c.reg, greg, p.idx, W, true; ndrange = p.n * Int(W))
    _capture_coarse_k!(be)(c.reg, p.ent, fc..., sc, cl.Dsc, cl.Ssc, cl.Esc, cl.Gsc, w, γ, Int32(cl.nd), Int32(cl.stride),
                           _gm_dummy(be), Val(false), Val(NS); ndrange = p.n)
    _sx_regcopy_k!(be)(greg, c.reg, p.idx, W, false; ndrange = p.n * Int(W))
    return nothing
end

# ── stage D': the children's restriction + reflux into a streamed parent ─────────────────────────────────────────────
# The restriction goes through a RESIDENT buffer of 1/8 of the children's actives (per child block (B/2)³ coarse cells
# × (6 + nsp) fields, f32): (a) the children (resident, or streamed: one pass over their chunks) write the 2³ means
# exactly as the reference kernels compute them before the final store (gas: acc·⅛·scs, species: the mass-weighted
# fraction); (b) the parent's pass stores them into its chunk with the reference's last operation (÷scd + narrow,
# encode).  Bit-identical to restrict_level!, and no child data is ever staged per parent chunk.
@kernel function _st_rbuf_k!(rbuf, @Const(D), @Const(S1), @Const(S2), @Const(S3), @Const(Tau), @Const(Ge), sp,
                             @Const(Dsc), @Const(Ssc), @Const(Esc), @Const(Gsc), @Const(live_d), soff::Int32, nf::Int32,
                             B::Int32, ng::Int32, nd::Int32, stride::Int32, gas::Bool, ::Val{NS}) where {NS}
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    Bh = B ÷ Int32(2); C3 = Bh * Bh * Bh
    bi = t0 ÷ C3; c = t0 % C3
    @inbounds begin
        slot = live_d[bi + Int32(1)]
        ri = c % Bh; rj = (c ÷ Bh) % Bh; rk = c ÷ (Bh * Bh)
        sbase = (slot - Int32(1)) * stride
        o = ((soff + bi) * C3 + c) * nf
        if gas
            for (f, A, scv) in ((1, D, Dsc), (2, S1, Ssc), (3, S2, Ssc), (4, S3, Ssc), (5, Tau, Esc), (6, Ge, Gsc))
                acc = 0.0f0
                for ck in Int32(0):Int32(1), cj in Int32(0):Int32(1), ci in Int32(0):Int32(1)
                    acc += Float32(A[sbase + ((ng + 2rk + ck) * nd + (ng + 2rj + cj)) * nd + (ng + 2ri + ci) + Int32(1)])
                end
                rbuf[o + f] = acc * 0.125f0 * scv[slot]
            end
        end
        for q in 1:NS
            num = 0.0f0; den = 0.0f0
            for ck in Int32(0):Int32(1), cj in Int32(0):Int32(1), ci in Int32(0):Int32(1)
                sidx = sbase + ((ng + 2rk + ck) * nd + (ng + 2rj + cj)) * nd + (ng + 2ri + ci) + Int32(1)
                ρ̂ = Float32(D[sidx])
                num += ρ̂ * ChemistryKernels.decode_log2sp(Float32, sp[q][sidx])
                den += ρ̂
            end
            rbuf[o + Int32(6) + Int32(q)] = num / max(den, 1.0f-30)
        end
    end
end
# (b) the parent chunk's covered cells from the buffer: per job = (child global index, parent local slot, offset)
@kernel function _st_rstore_k!(D, S1, S2, S3, Tau, Ge, sp, @Const(Dsc), @Const(Ssc), @Const(Esc), @Const(Gsc),
                               @Const(rbuf), @Const(kid), @Const(pslot), @Const(poff), nf::Int32, B::Int32, ng::Int32,
                               nd::Int32, stride::Int32, gas::Bool, ::Val{NS}) where {NS}
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    Bh = B ÷ Int32(2); C3 = Bh * Bh * Bh
    j = t0 ÷ C3 + Int32(1); c = t0 % C3
    @inbounds begin
        ri = c % Bh; rj = (c ÷ Bh) % Bh; rk = c ÷ (Bh * Bh)
        ps = pslot[j]
        di = ng + poff[3j - 2] + ri; dj = ng + poff[3j - 1] + rj; dk = ng + poff[3j] + rk
        idx = (ps - Int32(1)) * stride + (dk * nd + dj) * nd + di + Int32(1)
        o = ((kid[j] - Int32(1)) * C3 + c) * nf
        if gas
            D[idx] = _narrow(eltype(D), rbuf[o + 1] / Dsc[ps])
            S1[idx] = _narrow(eltype(S1), rbuf[o + 2] / Ssc[ps]); S2[idx] = _narrow(eltype(S2), rbuf[o + 3] / Ssc[ps])
            S3[idx] = _narrow(eltype(S3), rbuf[o + 4] / Ssc[ps])
            Tau[idx] = _narrow(eltype(Tau), rbuf[o + 5] / Esc[ps]); Ge[idx] = _narrow(eltype(Ge), rbuf[o + 6] / Gsc[ps])
        end
        for q in 1:NS
            sp[q][idx] = ChemistryKernels.encode_log2sp(rbuf[o + Int32(6) + Int32(q)])
        end
    end
end

# per parent chunk: (child global index, parent local slot, offset) of the children under it
function _st_child_res!(ss::StreamLevel, hier::AMRHierarchy)
    l = ss.l; clev = hier.levels[l + 2]
    c = get(ss.shared, :childres, nothing)
    nf_ = 6 + clev.nsp; nrb = max(length(clev.live), 1) * (clev.B ÷ 2)^3 * nf_
    (c !== nothing && c.key == (_topo_epoch(clev), length(clev.live))) && return merge(c, (; rbuf = _st_gbuf!(clev.be, :rbuf, Float32, nrb)))
    be = clev.be; cb = ss.cb
    chunk_of = _st_chunk_of(ss)
    kidx = Dict{Int32,Int32}(s => Int32(i) for (i, s) in enumerate(clev.live))      # child slot → buffer index
    byc = [Int32[] for _ in ss.chunks]
    for s in clev.live; push!(byc[chunk_of(clev.meta[s].parent)], s); end
    per = Any[]
    for (k, ch) in enumerate(ss.chunks)
        kids = byc[k]
        push!(per, (n = length(kids), kid = to_device(be, isempty(kids) ? Int32[1] : Int32[kidx[s] for s in kids], Int32),
                    pslot = to_device(be, isempty(kids) ? Int32[1] : Int32[clev.meta[s].parent - ch.s0 + 1 for s in kids], Int32),
                    poff = to_device(be, isempty(kids) ? Int32[0, 0, 0] : Int32[clev.meta[s].offset[d] for s in kids for d in 1:3], Int32)))
    end
    nf = 6 + clev.nsp
    c = (key = (_topo_epoch(clev), length(clev.live)), per, nf)
    ss.shared[:childres] = c
    return merge(c, (; rbuf = _st_gbuf!(be, :rbuf, Float32, nrb)))      # M13: the children-mean buffer is one global scratch (levels restrict one at a time)
end

# (a): the children's 2³ means into the buffer (child resident: one launch; streamed: one pass over its chunks)
function _st_fill_rbuf!(hier::AMRHierarchy, l::Int, cr)
    clev = hier.levels[l + 2]; NS = clev.nsp; B = clev.B
    gas = !isempty(clev.Do) || (_isstreamed(clev) && !_stream(clev).gravity_only)
    run(cl, soff, n) = n == 0 ? nothing :
        _st_rbuf_k!(cl.be)(cr.rbuf, cl.D, cl.S1, cl.S2, cl.S3, cl.Tau, cl.Ge, ntuple(q -> cl.sp[q], NS), cl.Dsc, cl.Ssc, cl.Esc,
                           cl.Gsc, cl.live_d, Int32(soff), Int32(cr.nf), Int32(B), Int32(cl.ng), Int32(cl.nd), Int32(cl.stride),
                           gas, Val(NS); ndrange = n * (B ÷ 2)^3)
    if _isstreamed(clev)
        css = _stream(clev)
        _st_pass!(css, vcat(_st_gaskeys(css), _st_spkeys(css)), Symbol[]; tag = :st_rbuf) do ch, cl
            run(cl, ch.roff, ch.nl)                        # buffer index = the block's rank (compacted level: its slot)
        end
    else
        # the buffer index of a resident child is its position in `live` (= the kernel's block index)
        run(clev, 0, length(clev.live))
    end
    return nothing
end

"""
    _stream_restrict_reflux!(hier, l, λc)

Stage D' of a streamed level `l` with children: the children's restriction (through the resident buffer, see above) and
the reflux of the l+1 register's entries that target each chunk, in one pass over the chunks.  The reference's
`restrict_level!(l+1)` + `reflux_apply!(l+1, λc)`.
"""
function _stream_restrict_reflux!(hier::AMRHierarchy, l::Int, λc::Float32)
    lev = hier.levels[l + 1]; ss = _stream(lev); clev = hier.levels[l + 2]; be = lev.be
    (get(ENV, "BAM_EVAR", "total") == "internal" || get(ENV, "BAM_TAU_RECON", "0") == "1") &&
        error("streamed parent: BAM_EVAR=internal / BAM_TAU_RECON are not supported")
    cr = _st_child_res!(ss, hier); cf = _st_child_cf!(ss, hier)
    _st_fill_rbuf!(hier, l, cr)
    _isstreamed(clev) && _st_wait_other!(ss.eng, _stream(clev).eng)
    NS = clev.nsp; B = lev.B
    gas = !ss.gravity_only
    scap = Float32(parse(Float64, get(ENV, "BAM_SMAXCAP", "0")))
    geref = get(ENV, "BAM_NO_GEREFLUX", "0") == "1" ? 0.0f0 : 1.0f0
    spref = get(ENV, "BAM_NO_SPREFLUX", "0") == "1" ? 0.0f0 : 1.0f0
    cfres = _tabf(clev, :cfres); greg = _tabf(clev, :cfreg); W = Int32(cf.W)
    gk = vcat(_st_gaskeys(ss), _st_spkeys(ss))
    gfx = get(ss.shared, :gfree_export, false)::Bool
    _st_pass!(ss, gk, gk; tag = :st_restrict_reflux) do ch, cl
        p = cr.per[ch.c]
        if p.n > 0
            _st_rstore_k!(be)(cl.D, cl.S1, cl.S2, cl.S3, cl.Tau, cl.Ge, ntuple(q -> cl.sp[q], NS), cl.Dsc, cl.Ssc, cl.Esc,
                              cl.Gsc, cr.rbuf, p.kid, p.pslot, p.poff, Int32(cr.nf), Int32(B), Int32(cl.ng), Int32(cl.nd),
                              Int32(cl.stride), gas, Val(NS); ndrange = p.n * (B ÷ 2)^3)
        end
        r = _st_rf_dev(be, cf.rf[ch.c])
        if r !== nothing
            _sx_regcopy_k!(be)(cf.reg, greg, r.idx, W, true; ndrange = r.ne * Int(W))
            resv = NS > 0 ? view(cfres, ((r.g0 - 1) * NS + 1):((r.g0 - 1 + r.ng) * NS)) : cfres
            _reflux_apply_k!(be)(gasfields(cl)..., ntuple(q -> cl.sp[q], NS), resv, cl.Dsc, cl.Ssc, cl.Esc, cl.Gsc,
                                 r.ent, cf.reg, r.perm, r.gs, λc, Float32(hier.gamma), scap, geref, spref, 0.0f0,
                                 Int32(cl.nd), Int32(cl.stride), _gm_dummy(cl.be), Val(false), Val(NS); ndrange = r.ng)
        end
        gfx && _st_export_gas!(ss, ch, cl, gk, 2)               # gravity-free hydro: the next stage C imports these
    end
    if gfx
        _st_fbswap!(ss, gk); ss.shared[:gfree_export] = false
    end
    get(clev.tabs, :cfn, 0)::Int > 0 && fill!(greg, 0.0f0)
    ss.smax_ok = false
    return nothing
end

# ── dm_from_parent! on a streamed level (HybridZoom: levels deeper than the raw-deposit cap) ────────────────────────
function _stream_dm_from_parent!(hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]; ss = _stream(lev); plev = hier.levels[l]
    pstr = _isstreamed(plev)
    pstr || @assert length(plev.dm) >= plev.cap * plev.stride "parent dm pool not deposited"
    proxy = _st_proxy!(ss, hier)
    _st_pass!(ss, Symbol[], Symbol[:dm]; tag = :st_dminj, pwin = pstr) do ch, cl
        p = proxy.levels[l]
        inj = get(cl.tabs, :dminj, nothing)
        if inj === nothing
            par, off = _dminj_host(cl)
            inj = (to_device(cl.be, par, Int32), to_device(cl.be, off, Int32)); cl.tabs[:dminj] = inj
        end
        _dm_inject_k!(cl.be)(cl.dm, p.dm, cl.live_d, inj[1], inj[2], Int32(cl.B), Int32(cl.ng), Int32(cl.nd),
                             Int32(cl.stride); ndrange = ch.nl * cl.B^3)
    end
    return nothing
end

