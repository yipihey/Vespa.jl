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
    for s in Int32(1):Int32(n); _register!(wl, s); end
    return wl
end

"Parent window of a child unit `cl` (its meta's `parent` = global parent slots) against the parent level `plev`."
function _st_window(cl::Level, plev::Level)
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
    return (; slots, wmap, runs, wl = _st_sublevel(plev, slots), nw = length(slots))
end

# the window classes a child reads from its parent: gas R and O (the CTU ghost fill runs at θ = 0, but θ·O must see
# the reference's O — exact zeros keep their sign), species R and O, φ, dm
_st_wkeys(pss::StreamLevel) = vcat(pss.gravity_only ? Symbol[] : vcat(collect(_ST_GAS), collect(_ST_GASO)), _st_spkeys(pss),
                                   [_spok(q) for q in 1:pss.nsp], [:phi, :dm])

function _st_win_buffers(pss::StreamLevel, nw::Int, lev::Level)
    T = eltype(lev.D)
    d = Dict{Symbol,Any}()
    for k in _st_wkeys(pss)
        ET = (k in _ST_GAS || k in _ST_GASO) ? T : startswith(String(k), "sp") ? UInt16 : Float32
        d[k] = device_zeros(lev.be, ET, (max(nw, 1) * lev.stride,))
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

# H2D of the window runs from the parent's host store (`h2d!` = the engine copy to use); packed classes go through a
# staging buffer and the unpack kernel (compute stream, after the copy)
function _st_win_copy!(h2d!, pss::StreamLevel, win, wb::Dict{Symbol,Any}, stride::Int, B::Int)
    pack = pss.shared[:pack]::Bool
    nbytes = 0
    for k in _st_wkeys(pss)
        (pack && _st_packed(k)) && error("streamed parent level $(pss.l): packed pools cannot serve a window (configure parents before children)")
        h = pss.host[k]
        for (s0, w0, n) in win.runs
            h2d!(wb[k], (w0 - 1) * stride + 1, h, (s0 - 1) * stride + 1, n * stride)
            nbytes += n * stride * sizeof(eltype(h))
        end
    end
    return nbytes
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
        w.ver[] = ver
    end
    _st_bind_win!(w.win.wl, w.wb, pss)
    return w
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
    try
        return f()
    finally
        hier.levels[l] = plev
        for (k, v) in saved
            v === nothing ? delete!(lev.tabs, k) : (lev.tabs[k] = v)
        end
    end
end

# ── the parent side: coarse capture, restriction and reflux per parent chunk ─────────────────────────────────────────
# the children's C/F register entries partitioned by target (parent) chunk; built once per (child, parent) topology
function _st_child_cf!(ss::StreamLevel, hier::AMRHierarchy)
    l = ss.l; clev = hier.levels[l + 2]; lev = hier.levels[l + 1]
    key = (_topo_epoch(clev), length(clev.live), get(clev.tabs, :cfn, 0))
    c = get(ss.shared, :childcf, nothing)
    (c !== nothing && c.key == key) && return c
    haskey(clev.tabs, :cf) || build_cf_register!(hier, l + 1)
    n = get(clev.tabs, :cfn, 0)::Int
    ent = n == 0 ? Int32[] : Array(clev.tabs[:cf])
    perm = n == 0 ? Int32[] : Array(clev.tabs[:cfperm]); gs = n == 0 ? Int32[1] : Array(clev.tabs[:cfgs])
    nch = length(ss.chunks); be = lev.be; cb = ss.cb
    chunk_of(s) = (Int(s) - 1) ÷ cb + 1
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
        push!(rf, (ne = length(es), ng = g1 - g0 + 1, g0 = g0, ent = to_device(be, et, Int32), idx = to_device(be, es, Int32),
                   perm = to_device(be, Int32.(1:length(es)), Int32), gs = to_device(be, lgs, Int32)))
    end
    W = 6 + clev.nsp
    nmax = max(maximum(length, capE; init = 0), maximum(r -> r === nothing ? 0 : r.ne, rf; init = 0), 1)
    c = (key, W, cap = [(n = length(capE[k]), ent = to_device(be, isempty(capT[k]) ? zeros(Int32, 16) : capT[k], Int32),
                         idx = to_device(be, isempty(capE[k]) ? Int32[1] : capE[k], Int32)) for k in 1:nch],
         rf, reg = device_zeros(be, Float32, (nmax * W,)))
    ss.shared[:childcf] = c
    return c
end

# stage C addition: the coarse fluxes of the parent chunk into the children's register (capture_coarse!, w = 1)
function _st_capture_coarse!(ss::StreamLevel, hier::AMRHierarchy, ch::StChunk, cl, λ::Float32, γ::Float32)
    c = _st_child_cf!(ss, hier); p = c.cap[ch.c]
    p.n == 0 && return nothing
    clev = hier.levels[ss.l + 2]; be = cl.be; W = Int32(c.W)
    greg = _tabf(clev, :cfreg)
    _sx_regcopy_k!(be)(c.reg, greg, p.idx, W, true; ndrange = p.n * Int(W))
    _capture_coarse_ctu_k!(be)(c.reg, p.ent, gasfields(cl)..., cl.Dsc, cl.Ssc, cl.Esc, cl.Gsc, _vbtab(cl), 1.0f0, λ, γ,
                               Int32(cl.nd), Int32(cl.stride), Int32(clev.nsp); ndrange = p.n)
    _sx_regcopy_k!(be)(greg, c.reg, p.idx, W, false; ndrange = p.n * Int(W))
    return nothing
end

# per parent chunk: the restriction jobs of its children (dst chunk-local; src = child global slot for a resident
# child, child-window-local for a streamed child) + the child window (streamed child)
function _st_child_res!(ss::StreamLevel, hier::AMRHierarchy)
    l = ss.l; clev = hier.levels[l + 2]
    c = get(ss.shared, :childres, nothing)
    (c !== nothing && c.key == (_topo_epoch(clev), length(clev.live))) && return c
    cstr = _isstreamed(clev); be = clev.be; cb = ss.cb; Bh = clev.B ÷ 2
    chunk_of(s) = (Int(s) - 1) ÷ cb + 1
    byc = [Int32[] for _ in ss.chunks]
    for s in clev.live
        push!(byc[chunk_of(clev.meta[s].parent)], s)
    end
    per = Any[]
    for (k, ch) in enumerate(ss.chunks)
        kids = sort!(byc[k])
        acc = _JobAcc(length(kids))
        runs = Tuple{Int,Int,Int}[]
        if cstr
            i = 1
            while i <= length(kids)
                j = i
                while j < length(kids) && kids[j + 1] == kids[j] + 1; j += 1; end
                push!(runs, (Int(kids[i]), i, j - i + 1)); i = j + 1
            end
        end
        for (w, s) in enumerate(kids)
            m = clev.meta[s]
            _push_job!(acc, Int(m.parent) - ch.s0 + 1, cstr ? w : Int(s), ntuple(d -> ss.chunks[1].cl.ng + Int(m.offset[d]), 3),
                       ntuple(_ -> clev.ng, 3), ntuple(_ -> Bh, 3))
        end
        wl = (cstr && !isempty(kids)) ? _st_sublevel(clev, kids) : nothing
        push!(per, (res = to_device_table(be, _finish(acc)), nk = length(kids), runs, wl))
    end
    wbs = nothing
    if cstr                                                    # child-window buffers: one set per slot set + resident
        css = _stream(clev); nkmax = max(maximum(p -> p.nk, per; init = 0), 1)
        T = eltype(clev.D); cpk = css.shared[:pack]::Bool
        ks = vcat(css.gravity_only ? Symbol[] : collect(_ST_GAS), _st_spkeys(css))
        function mk()
            d = Dict{Symbol,Any}(k => device_zeros(be, k in _ST_GAS ? T : UInt16, (nkmax * clev.stride,)) for k in ks)
            cpk && (d[:stage] = Dict{Symbol,Any}(k => device_zeros(be, k in _ST_GAS ? T : UInt16, (nkmax * clev.B^3,)) for k in ks))
            return d
        end
        wbs = [mk() for _ in 1:(length(ss.sets) + 1)]
    end
    c = (key = (_topo_epoch(clev), length(clev.live)), per, wbs, cstr)
    ss.shared[:childres] = c
    return c
end

"""
    _stream_restrict_reflux!(hier, l, λc)

Stage D' of a streamed level `l` with children: one pass over its chunks — the restriction of level l+1 (resident, or
streamed: its blocks under the chunk loaded as a child window) into the chunk, then the reflux of the l+1 register's
entries that target the chunk.  The reference's `restrict_level!(l+1)` + `reflux_apply!(l+1, λc)`.
"""
function _stream_restrict_reflux!(hier::AMRHierarchy, l::Int, λc::Float32)
    lev = hier.levels[l + 1]; ss = _stream(lev); clev = hier.levels[l + 2]; be = lev.be
    (get(ENV, "BAM_EVAR", "total") == "internal" || get(ENV, "BAM_TAU_RECON", "0") == "1") &&
        error("streamed parent: BAM_EVAR=internal / BAM_TAU_RECON are not supported")
    cr = _st_child_res!(ss, hier); cf = _st_child_cf!(ss, hier)
    cstr = cr.cstr; css = cstr ? _stream(clev) : nothing
    cstr && _st_wait_other!(ss.eng, css.eng)
    NS = clev.nsp
    scap = Float32(parse(Float64, get(ENV, "BAM_SMAXCAP", "0")))
    geref = get(ENV, "BAM_NO_GEREFLUX", "0") == "1" ? 0.0f0 : 1.0f0
    spref = get(ENV, "BAM_NO_SPREFLUX", "0") == "1" ? 0.0f0 : 1.0f0
    cfres = _tabf(clev, :cfres); greg = _tabf(clev, :cfreg); W = Int32(cf.W)
    gk = vcat(_st_gaskeys(ss), _st_spkeys(ss))
    _st_pass!(ss, gk, gk; tag = :st_restrict_reflux, cwin = cstr ? (cr, css) : nothing) do ch, cl
        p = cr.per[ch.c]
        if p.nk > 0
            src = cstr ? _st_bind_cwin!(p.wl, cr.wbs[_ST_CSET[]], css) : clev
            res = p.res
            for (fc, ff, scd, scs) in zip(gasfields(cl), gasfields(src), classes(cl), classes(src))
                _run_restrict!(be, res, fc, ff, cl.nd, cl.stride, scd, scs)
            end
            for (sc, sf) in zip(cl.sp, src.sp)
                res.total == 0 && continue
                _rect_restrict_sp_k!(be)(sc, sf, src.D, res.jobs, res.cellstart, Int32(res.njobs), Int32(src.nd),
                                         Int32(src.stride); ndrange = res.total)
            end
        end
        r = cf.rf[ch.c]
        gfx = get(ss.shared, :gfree_export, false)::Bool
        if r !== nothing
            _sx_regcopy_k!(be)(cf.reg, greg, r.idx, W, true; ndrange = r.ne * Int(W))
            resv = NS > 0 ? view(cfres, ((r.g0 - 1) * NS + 1):((r.g0 - 1 + r.ng) * NS)) : cfres
            _reflux_apply_k!(be)(gasfields(cl)..., ntuple(q -> cl.sp[q], NS), resv, cl.Dsc, cl.Ssc, cl.Esc, cl.Gsc,
                                 r.ent, cf.reg, r.perm, r.gs, λc, Float32(hier.gamma), scap, geref, spref, 0.0f0,
                                 Int32(cl.nd), Int32(cl.stride), Val(NS); ndrange = r.ng)
        end
        gfx && _st_export_gas!(ss, ch, cl, gk, 2)               # gravity-free hydro: the next stage C imports these
    end
    if get(ss.shared, :gfree_export, false)::Bool
        _st_fbswap!(ss, gk); ss.shared[:gfree_export] = false
    end
    get(clev.tabs, :cfn, 0)::Int > 0 && fill!(greg, 0.0f0)
    ss.smax_ok = false
    return nothing
end

function _st_bind_cwin!(wl, wb::Dict{Symbol,Any}, css::StreamLevel)
    if !css.gravity_only
        wl.D = wb[:D]; wl.S1 = wb[:S1]; wl.S2 = wb[:S2]; wl.S3 = wb[:S3]; wl.Tau = wb[:Tau]; wl.Ge = wb[:Ge]
    end
    for q in 1:css.nsp; wl.sp[q] = wb[_spk(q)]; end
    return wl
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
                             Int32(cl.stride); ndrange = ch.n * cl.B^3)
    end
    return nothing
end

# child-window loads of stage D' (the child's blocks under a parent chunk): H2D of the runs (packed → staging), then the
# unpack on the compute stream; `_ST_CSET` names the slot set whose buffers the chunk's compute uses
const _ST_CSET = Ref(1)
function _st_cwin_copy!(h2d!, cwin, ch, s::Int)
    cr, css = cwin; p = cr.per[ch.c]
    p.nk == 0 && return 0
    wb = cr.wbs[s]; cpk = css.shared[:pack]::Bool
    clev = css.shared[:lev]; B3 = clev.B^3; st = clev.stride
    nb = 0
    for k in keys(wb)
        k === :stage && continue
        h = css.host[k]
        for (s0, w0, n) in p.runs
            if cpk
                h2d!(wb[:stage][k], (w0 - 1) * B3 + 1, h, (s0 - 1) * B3 + 1, n * B3); nb += n * B3 * sizeof(eltype(h))
            else
                h2d!(wb[k], (w0 - 1) * st + 1, h, (s0 - 1) * st + 1, n * st); nb += n * st * sizeof(eltype(h))
            end
        end
    end
    return nb
end
function _st_cwin_unpack!(cwin, ch, s::Int)
    cr, css = cwin; p = cr.per[ch.c]
    _ST_CSET[] = s
    (p.nk == 0 || !(css.shared[:pack]::Bool)) && return nothing
    wb = cr.wbs[s]; clev = css.shared[:lev]
    for k in keys(wb)
        k === :stage && continue
        _st_pack!(clev.be, wb[:stage][k], wb[k], p.nk, clev.B, clev.ng, clev.nd, clev.stride; unpack = true)
    end
    return nothing
end
