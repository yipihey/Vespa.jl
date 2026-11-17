# particle_stream.jl — ADR-0009 S7: particles as a STREAMED class (pinned host SoA, O(tile) device residency).
#
# `enable_particle_stream!(hz)` moves every per-particle array of a HybridZoom (positions, compensated-drift low parts,
# velocities, accelerations, masses, the tiers' main mass, the refinement-driving mass, time bins) into PINNED host
# memory, in the original particle order.  The device holds K rotating tile slot sets of `tile` particles each; a
# PASS (`_ps_pass!`) streams the tiles through them on the copy streams of a StEngine (H2D(i+1) | compute(i) |
# D2H(i−1), no host synchronisation), loading only the classes the pass reads and writing back only the ones it
# modified.  Every per-particle kernel is the reference kernel launched on the tile's views, so the arithmetic is the
# reference's (bit-identical on one CPU thread wherever no device atomics are involved).
#
# Pass structure of one global KDK step (the reference's per-particle operation sequence, regrouped):
#   [regrid, every regrid_every steps]  one deposit pass per flagged level (positions + the driving mass)
#   pass A  the PENDING per-particle ops (previous K2 with its frame / zero-mean subtraction, K1, drift, recentring)
#           + Rmax + topgrid CIC deposit (+ cube-averaged tier sub-points) + every level deposit l ≤ ldm
#   (topgrid solve, Φ_hole/Φ_ext, level solves — grid only)
#   pass B  gather (level-outer within the tile, fine → coarse, as the reference), tier gather, frame forces,
#           the Σ m·a partial sums of the dynamic frame / zero-mean option
# The K2 kick (and the frame subtraction that must wait for the global Σ m·a) is DEFERRED into the next pass A: the
# readers (`hybrid_positions*`, `hybrid_momenta*`, the movie tap, diagnostics) flush it first, so the visible state is
# the reference's after every step.  Per step and particle: H2D ≈ 84 B, D2H ≈ 60 B (compensated drift, dynamic frame).
#
# The lattice hole's particle part (a deposit of the FIXED Lagrangian positions) is cached once.  The static tier
# refinement's frozen selections move to their own pinned stores, deposited by streaming at regrid.
#
# Not covered yet (errors): sorted particles (`enable_psort!`) together with streamed particles; BAM_PSPREAD=1.

const _PSTREAM = IdDict{Any,Any}()

mutable struct PStore
    n    :: Int
    host :: Dict{Symbol,Any}
end

mutable struct PStream
    be
    tile   :: Int
    K      :: Int
    eng    :: Any
    bufs   :: Vector{Dict{Any,Any}}
    main   :: PStore
    subs   :: Dict{Int,PStore}           # frozen static-refinement selections per level
    pend   :: Vector{Any}                # deferred per-particle ops (applied in order by the next pass)
    groups :: Vector{Vector{Any}}        # per tile: the softened tier groups' members (tile-local indices)
    rhog   :: Vector{Any}                # per group: topgrid accumulator (the reference's rhoext of that group)
    tmax   :: Any                        # per-tile max r² (device)
    gpart  :: Any                        # per-tile Σ m·a partial sums (device Float64, 3 per tile)
    wsum   :: Float64
    qdep   :: Any                        # lattice hole: cached deposit of the Lagrangian positions (or nothing)
    comp   :: Bool                       # compensated drift (cx, cy, cz)
    massk  :: Symbol                     # mass class of the topgrid main deposit (:mmain with softened tiers)
    fine   :: Bool                       # :mfine (refinement-driving mass) present
    poison :: Bool
    poisoned :: Vector{Any}
    stats  :: Dict{Symbol,Float64}
end

"A streamed particle selection: positions `pos` and mass class `mass` of the store `st` (deposit source)."
struct PSel
    ps   :: PStream
    st   :: PStore
    pos  :: NTuple{3,Symbol}
    mass :: Symbol
end

"True when the particles of `hz` are streamed (`enable_particle_stream!`)."
is_particle_streamed(hz) = haskey(_PSTREAM, hz)

_ps_ranges(n::Int, tile::Int) = [i:min(i + tile - 1, n) for i in 1:tile:max(n, 1) if n > 0]

# ── the pass executor ────────────────────────────────────────────────────────────────────────────────────────────────
"""
    _ps_pass!(f, ps, st, loads, stores; tag)

One pipelined pass over the particle tiles of store `st`: H2D the `loads` classes of tile k into a free slot set, run
`f(t, r, k)` (`t[key]` = the tile's device view of class `key`, `r` = the tile's particle range; kernel launches only),
D2H the `stores` classes back.  A class in `stores` but not in `loads` gets an (uninitialised) tile buffer that `f`
must fill completely (poisoned in the residency-debug mode).
"""
function _ps_pass!(f, ps::PStream, st::PStore, loads, stores; tag::Symbol = :ps_pass)
    eng = ps.eng; K = ps.K; be = ps.be
    _t = _tic(be)
    keys_ = unique(vcat(collect(Symbol, loads), collect(Symbol, stores)))
    _st_pass_begin!(eng)
    for (k, r) in enumerate(_ps_ranges(st.n, ps.tile))
        s = mod1(k, K); set = ps.bufs[s]; n = length(r)
        t = Dict{Symbol,Any}()
        for (i, key) in enumerate(keys_)
            h = st.host[key]
            b = get!(() -> device_zeros(be, eltype(h), (ps.tile,)), set, (eltype(h), i))
            t[key] = view(b, 1:n)
        end
        if !isempty(loads)
            _st_h2d_begin!(eng, s)
            for key in loads
                h = st.host[key]
                _st_h2d!(eng, t[key], 1, h, first(r), n)
                ps.stats[:h2d] += n * sizeof(eltype(h)); ps.stats[:h2d_n] += 1
                _h2d!(t[key], n * sizeof(eltype(h)))
            end
            _st_h2d_end!(eng, s)
        end
        _st_comp_begin!(eng, s, !isempty(loads))
        if ps.poison
            for key in keys_
                key in loads || _st_poison!(t[key])
            end
        end
        f(t, r, k)
        _st_comp_end!(eng, s, !isempty(stores))
        if !isempty(stores)
            _st_d2h_begin!(eng, s)
            for key in stores
                h = st.host[key]
                _st_d2h!(eng, h, first(r), t[key], 1, n)
                ps.stats[:d2h] += n * sizeof(eltype(h)); ps.stats[:d2h_n] += 1
            end
            _st_d2h_end!(eng, s)
        end
    end
    _st_pass_end!(eng)
    ps.stats[:passes] += 1
    _toc(be, tag, 0, _t)
    ps.poison && _ps_check_poison(ps)
    return nothing
end

function _ps_check_poison(ps::PStream)
    _st_sync!(ps.eng); KA.synchronize(ps.be)
    for a in ps.poisoned
        _st_ispoison(a) || error("particle stream residency debug: a kernel wrote a streamed particle array's own (non-resident) storage")
    end
    return nothing
end

"Wait for every particle transfer (host store coherent afterwards)."
_ps_sync!(ps::PStream) = (_st_sync!(ps.eng); KA.synchronize(ps.be); nothing)

# ── deferred per-particle ops ────────────────────────────────────────────────────────────────────────────────────────
const _PS_A = (:ax, :ay, :az); const _PS_V = (:vx, :vy, :vz); const _PS_X = (:px, :py, :pz); const _PS_C = (:cx, :cy, :cz)
function _ps_pend_classes(ps::PStream)
    L = Symbol[]; S = Symbol[]
    for op in ps.pend
        k = op[1]
        if k === :sub
            append!(L, _PS_A); append!(S, _PS_A)
        elseif k === :kick || k === :binkick
            append!(L, _PS_V); append!(L, _PS_A); append!(S, _PS_V)
            k === :binkick && push!(L, :bin)
        elseif k === :drift
            append!(L, _PS_X); append!(L, _PS_V); append!(S, _PS_X)
            ps.comp && (append!(L, _PS_C); append!(S, _PS_C))
        elseif k === :shift
            append!(L, _PS_X); append!(S, _PS_X)
        else
            error("particle stream: unknown pending op $k")
        end
    end
    return unique(L), unique(S)
end
_ps_moves(ps::PStream) = any(op -> op[1] === :drift || op[1] === :shift, ps.pend)

# the reference kernels, on the tile's views, in the reference's order
function _ps_apply_pending!(ps::PStream, t, n::Int)
    be = ps.be
    for op in ps.pend
        k = op[1]
        if k === :sub
            s = op[2]
            t[:ax] .-= s[1]; t[:ay] .-= s[2]; t[:az] .-= s[3]
        elseif k === :kick
            _pkick_k!(be)(t[:vx], t[:vy], t[:vz], t[:ax], t[:ay], t[:az], op[2]; ndrange = n)
        elseif k === :binkick
            _pkick_bin_k!(be)(t[:vx], t[:vy], t[:vz], t[:ax], t[:ay], t[:az], t[:bin], op[2]; ndrange = n)
        elseif k === :drift
            if ps.comp
                _pdrift_kc!(be)(t[:px], t[:py], t[:pz], t[:cx], t[:cy], t[:cz], t[:vx], t[:vy], t[:vz], op[2]; ndrange = n)
            else
                _pdrift_k!(be)(t[:px], t[:py], t[:pz], t[:vx], t[:vy], t[:vz], op[2]; ndrange = n)
            end
        elseif k === :shift
            s = op[2]
            _pshift_k!(be)(t[:px], t[:py], t[:pz], s[1], s[2], s[3]; ndrange = n)
        end
    end
    return nothing
end

"Apply the deferred ops now (one pass); `positions = true`: only if they move the particles."
function _ps_flush!(ps::PStream; positions::Bool = false)
    isempty(ps.pend) && return nothing
    (positions && !_ps_moves(ps)) && return nothing
    L, S = _ps_pend_classes(ps)
    _ps_pass!(ps, ps.main, L, S; tag = :ps_flush) do t, r, k
        _ps_apply_pending!(ps, t, length(r))
    end
    empty!(ps.pend)
    return nothing
end

# ── configuration ────────────────────────────────────────────────────────────────────────────────────────────────────
function _ps_hostcopy(be, a, n::Int)
    T = eltype(a)
    h = _st_host_alloc(be, T, n)
    n > 0 && copyto!(h, 1, a, 1, n)
    return h
end

"""
    enable_particle_stream!(hz; tile = 2^22, K = 3) -> PStream

Move the particles of `hz` (and every per-particle array of its tiers, lattice hole, static tier refinement and time
bins) to pinned host memory; the force evaluations and steps then stream them through `K` device tile slot sets of
`tile` particles (device residency O(K·tile), not O(N_part)).  Call AFTER the setup calls (`set_tiers!`,
`set_lattice_hole!`, `set_tier_refinement!` + `tier_regrid!`, `set_dynamic_frame!`, `set_time_bins!`); bind the run to
the GPU's NUMA node (`numactl --cpunodebind=6 --preferred=6`).  Residency debug (`stream_debug!(true)` before this
call): the particle arrays of `hz` become NaN-poisoned and are verified untouched after every pass.
"""
function enable_particle_stream!(hz::HybridZoom; tile::Int = 1 << 22, K::Int = 3)
    haskey(_PSTREAM, hz) && return _PSTREAM[hz]
    get(_PSORT, hz, nothing) === nothing ||
        error("enable_particle_stream!: sorted particles (enable_psort!) together with streamed particles are not supported (ADR-0009 S7)")
    be = hz.hier.be; KA.synchronize(be)
    n = length(hz.parts.px)
    tile = clamp(tile, 1, max(n, 1)); nt = cld(n, tile)
    host = Dict{Symbol,Any}()
    for k in keys(hz.parts); host[k] = _ps_hostcopy(be, getfield(hz.parts, k), n); end
    host[:mass] = _ps_hostcopy(be, hz.mass, n)
    host[:ax] = _ps_hostcopy(be, hz.ax, n); host[:ay] = _ps_hostcopy(be, hz.ay, n); host[:az] = _ps_hostcopy(be, hz.az, n)
    comp = haskey(host, :cx)
    wsum = _mass_sum(hz)                                    # the reference's value (device Float64 sum)
    tiers = get(_TIERS, hz, nothing); soft = tiers !== nothing && tiers.nsoft > 0
    groups = [Any[] for _ in 1:nt]; rhog = Any[]
    if soft
        host[:mmain] = _ps_hostcopy(be, tiers.mass_main, n)
        for (gi, g) in enumerate(tiers.groups)
            idx = Int.(Array(g.idx)); sc = Array(g.mass_sub[1]); ms = Array(g.mass_sub[2])
            tk = (idx .- 1) .÷ tile .+ 1
            for k in sort(unique(tk))
                sel = findall(==(k), tk)
                push!(groups[k], (gi = gi, idl = to_device(be, Int32.(idx[sel] .- (k - 1) * tile), Int32),
                                  sc = to_device(be, sc[sel], Float32), ms = to_device(be, ms[sel], Float32),
                                  offx = g.offx, offy = g.offy, offz = g.offz))
            end
            push!(rhog, device_zeros(be, Float32, (hz.N^3,)))
        end
    end
    fine = hz.fine_idx !== nothing
    if fine
        mf = _st_host_alloc(be, Float32, n)
        fi = Int.(Array(hz.fine_idx)); m = host[:mass]
        @inbounds for i in fi; mf[i] = m[i]; end
        host[:mfine] = mf
    end
    tb = get(_TIMEBINS, hz, nothing)
    if tb !== nothing
        host[:bin] = _ps_hostcopy(be, tb.bin, n)
        _TIMEBINS[hz] = merge(tb, (bin = similar(tb.bin, 0),))
    end
    # lattice hole: the particle part (fixed Lagrangian positions) is cached once
    qdep = nothing
    lat = get(_LATHOLE, hz, nothing)
    if lat !== nothing
        bad0 = device_zeros(be, Int32, (1,))
        if soft
            h2 = (parts = lat.qparts, N = hz.N, rho = lat.tmp, rhoext = lat.tmp2, bad = bad0)
            _tier_deposit!(h2, tiers)
        else
            deposit_topgrid!(lat.tmp, lat.qparts, hz.mass, hz.N, bad0)
        end
        Int(Array(bad0)[1]) > 0 && error("enable_particle_stream!: lattice-hole positions within 2 cells of the box edge")
        qdep = copy(lat.tmp)
        lat.qparts = map(a -> similar(a, 0), lat.qparts)
    end
    ps = PStream(be, tile, K, _st_engine(be, K), [Dict{Any,Any}() for _ in 1:K], PStore(n, host), Dict{Int,PStore}(),
                 Any[], groups, rhog, device_zeros(be, Float32, (max(nt, 1),)), device_zeros(be, Float64, (3 * max(nt, 1),)),
                 wsum, qdep, comp, soft ? :mmain : :mass, fine, _ST_DEBUG[], Any[],
                 Dict{Symbol,Float64}(:h2d => 0, :d2h => 0, :passes => 0, :h2d_n => 0, :d2h_n => 0))
    # static tier refinement: the frozen selections → pinned stores, deposited by streaming
    tref = get(_TIERREF, hz, nothing)
    if tref !== nothing
        lmr = hz.policy === nothing ? 0 : hz.policy.must_refine_lmax
        for l in 0:max(tref.lstatic, lmr) - 1
            s = tref.static_parts(l); m = tref.static_mass(l); ns = length(s.px)
            ps.subs[l] = PStore(ns, Dict{Symbol,Any}(:px => _ps_hostcopy(be, s.px, ns), :py => _ps_hostcopy(be, s.py, ns),
                                                       :pz => _ps_hostcopy(be, s.pz, ns), :mass => _ps_hostcopy(be, m, ns)))
        end
        tref.cache === nothing || empty!(tref.cache.cache)
        subs = ps.subs
        _TIERREF[hz] = TierRefinement(tref.lj, l -> (haskey(subs, l) ? PSel(ps, subs[l], _PS_X, :mass) : nothing),
                                      l -> 0.0, tref.lstatic, tref.rtier, nothing)
    end
    # the device arrays go: zero-length (or NaN-poisoned full size in the residency-debug mode)
    rep(a) = ps.poison ? (p = _st_poison!(similar(a)); push!(ps.poisoned, p); p) : similar(a, 0)
    hz.parts = map(rep, hz.parts)
    hz.mass = rep(hz.mass); hz.ax = rep(hz.ax); hz.ay = rep(hz.ay); hz.az = rep(hz.az)
    hz.fine_idx = nothing
    if soft
        tiers.mass_main = similar(tiers.mass_main, 0)
        tiers.groups = TierGroup[TierGroup(similar(g.idx, 0), g.ns, g.offx, g.offy, g.offz,
                                           (similar(g.mass_sub[1], 0), similar(g.mass_sub[2], 0))) for g in tiers.groups]
    end
    delete!(_MASSSUM, hz)
    _PSTREAM[hz] = ps
    KA.synchronize(be)
    GC.gc(false)
    return ps
end

"Transfer counters of the particle stream of `hz`: (h2d, d2h) bytes, copies, passes, tiles, device tile bytes."
function particle_stream_stats(hz)
    ps = _PSTREAM[hz]
    db = sum((length(b) * sizeof(eltype(b)) for set in ps.bufs for b in values(set)); init = 0)
    hb = sum((length(h) * sizeof(eltype(h)) for st in vcat([ps.main], collect(values(ps.subs))) for h in values(st.host)); init = 0)
    return (; h2d = ps.stats[:h2d], d2h = ps.stats[:d2h], passes = ps.stats[:passes], tiles = cld(ps.main.n, ps.tile),
            tile = ps.tile, K = ps.K, device_bytes = db, host_bytes = hb)
end
particle_stream_reset_stats!(hz) = (s = _PSTREAM[hz].stats; for k in keys(s); s[k] = 0; end; nothing)

# ── host readers ─────────────────────────────────────────────────────────────────────────────────────────────────────
function _ps_ready!(hz)
    ps = _PSTREAM[hz]
    _ps_flush!(ps); _ps_sync!(ps)
    return ps
end
function _ps_upos(hz)
    h = _ps_ready!(hz).main.host
    u = (Float64.(h[:px]), Float64.(h[:py]), Float64.(h[:pz]))
    haskey(h, :cx) && (u = (u[1] .+ Float64.(h[:cx]), u[2] .+ Float64.(h[:cy]), u[3] .+ Float64.(h[:cz])))
    return u
end
_ps_vel_host(hz) = (h = _ps_ready!(hz).main.host; (Float64.(h[:vx]), Float64.(h[:vy]), Float64.(h[:vz])))
"Host copy (original order) of per-particle class `k` (:px … :vz, :cx …, :ax …, :mass) — streamed or not."
function _hz_host(hz, k::Symbol)
    haskey(_PSTREAM, hz) && return copy(_ps_ready!(hz).main.host[k])
    a = k === :mass ? hz.mass : k in _PS_A ? getfield(hz, k) : getfield(hz.parts, k)
    return _orig_host(hz, a)
end
"Number of particles of `hz` (streamed or not)."
hz_nparticles(hz) = haskey(_PSTREAM, hz) ? _PSTREAM[hz].main.n : length(hz.parts.px)
"The DM deposit source of `hz` for the movie tap: (parts, mass_code)."
_hz_dm_src(hz) = haskey(_PSTREAM, hz) ? (ps = _PSTREAM[hz]; (PSel(ps, ps.main, _PS_X, :mass), nothing)) : (hz.parts, hz.mass)

# ── deposits of a streamed selection (regrid flags, static refinement) ───────────────────────────────────────────────
function _ps_deposit_level!(hier::AMRHierarchy, l::Int, sel::PSel)
    lev = hier.levels[l + 1]
    _isstreamed(lev) && return _stream_deposit_ps!(hier, l, sel)
    isempty(lev.live) && return nothing
    sel.st === sel.ps.main && _ps_flush!(sel.ps; positions = true)
    _dm_prepare!(hier, l)
    p1, p2, p3 = sel.pos
    _ps_pass!(sel.ps, sel.st, [p1, p2, p3, sel.mass], Symbol[]; tag = :ps_deposit) do t, r, k
        _dm_deposit_views!(hier, l, t[p1], t[p2], t[p3], t[sel.mass])
    end
    _dm_fold!(hier, l)
    return nothing
end

# ── the force evaluation with streamed particles (the reference: hybrid_compute_accel!, zoom_hybrid.jl) ─────────────
function _ps_group_points(t, g)
    ns3 = length(g.offx)
    P(k) = parent(t[k])                                  # tile buffers start at index 1: tile-local indices address them
    pos(p, off) = vec(reshape(off, :, 1) .* reshape(g.sc, 1, :) .+ reshape(p[g.idl], 1, :))
    return (px = pos(P(:px), g.offx), py = pos(P(:py), g.offy), pz = pos(P(:pz), g.offz)), vec(repeat(reshape(g.ms, 1, :), ns3, 1))
end

function _hz_accel_streamed!(hz::HybridZoom, a::Real, ps::PStream)
    sp = hz.spec; N = hz.N; L = hz.L; hier = hz.hier; be = hier.be
    _t = _tic(be)
    D, xcq, pf, gf, dq = _frame(sp, a)
    dyn = get(_DYNFRAME, hz, nothing)
    xwin = dyn === nothing ? xcq : Tuple(dyn.xd)
    pwin = dyn === nothing ? pf : Tuple(dyn.pd)
    Wn = _window(hz, xwin)
    if hz.mode === :cells && any(Wn .!= hz.Wq)
        sh = (hz.Wq .- Wn) ./ L
        push!(ps.pend, (:shift, (Float32(sh[1]), Float32(sh[2]), Float32(sh[3]))))
    end
    get(_PSORT, hz, nothing) === nothing || error("streamed particles: enable_psort! is not supported")
    hz.Wq .= Wn; hz.xcq .= xwin; hz.pf .= pwin; hz.D = D
    dyn === nothing || (dyn.xtab .= collect(Float64.(xcq)))
    hz.W .= hz.q_c .+ Wn; hz.xc .= hz.q_c .+ collect(Float64.(xwin))
    push!(hz.Wlog, (Float64(a), hz.W[1], hz.W[2], hz.W[3])); push!(hz.xclog, (Float64(a), hz.xc[1], hz.xc[2], hz.xc[3]))
    push!(hz.Wqlog, (Float64(a), Wn[1], Wn[2], Wn[3]))
    cb = ((xcq[1] - Wn[1]) / L, (xcq[2] - Wn[2]) / L, (xcq[3] - Wn[3]) / L)
    _toc(be, :hz_frame, 0, _t); _t = _tic(be)
    nw = overlap(:nowait)
    nb_ = _hz_bufs(hz)
    Rbterm = -Inf
    if hz.amr_levels > 0 && length(hier.levels) > 1 && !isempty(hier.levels[2].live)
        Rb = refined_union_radius(hier, cb)
        Rbterm = Rb + 4 / N
        Rb > sp.hole.rl && !get(_ALLOW_BAD_EXT, hz, false) && error("HybridZoom: the refined union reaches r = $(round(Rb * L, sigdigits = 4)) from the expansion centre but Φ_ext is valid only to $(round(sp.hole.rl * L, sigdigits = 4)) (hole.rl): refined-level forces are WRONG (ADR-0008 P9c)")
    end
    _toc(be, :hz_rmax, 0, _t); _t = _tic(be)
    nw && _hz_check_bad!(hz)
    fill!(hz.bad, Int32(0))
    tiers = get(_TIERS, hz, nothing)
    soft = tiers !== nothing && tiers.nsoft > 0
    amr = hz.amr_levels > 0 && length(hier.levels) > 1
    lmx = amr ? min(hz.amr_levels, length(hier.levels) - 1) : 0
    dlev = [l for l in 1:min(lmx, hz.ldm) if !isempty(hier.levels[l + 1].live)]
    for l in dlev
        _ensure_tables!(hier, l)
        _isstreamed(hier.levels[l + 1]) && error("streamed particles + a streamed grid level: use the streamed-grid HybridZoom path")
        _dm_prepare!(hier, l)
    end
    fill!(hz.rho, 0.0f0)
    for g in ps.rhog; fill!(g, 0.0f0); end
    # ── pass A: deferred ops (K2 of the previous step, K1, drift, shift) + Rmax + topgrid / tier / level deposits ──
    L_, S_ = _ps_pend_classes(ps)
    loads = unique(vcat(L_, collect(_PS_X), [ps.massk], isempty(dlev) ? Symbol[] : [:mass]))
    c1 = Float32(cb[1]); c2 = Float32(cb[2]); c3 = Float32(cb[3])
    useR = hz.use_ext || !nw
    ntile = cld(ps.main.n, ps.tile)
    _ps_pass!(ps, ps.main, loads, S_; tag = :ps_passA) do t, r, k
        n = length(r)
        _ps_apply_pending!(ps, t, n)
        if useR
            px_, py_, pz_ = t[:px], t[:py], t[:pz]
            _devreduce!(view(ps.tmax, k:k), identity, max, (px_ .- c1) .^ 2 .+ (py_ .- c2) .^ 2 .+ (pz_ .- c3) .^ 2)
        end
        _cic_top_k!(be)(hz.rho, t[:px], t[:py], t[:pz], t[ps.massk], Float32(N)^3, Int32(N), hz.bad; ndrange = n)
        for g in ps.groups[k]
            spt, msub = _ps_group_points(t, g)
            _cic_top_k!(be)(ps.rhog[g.gi], spt.px, spt.py, spt.pz, msub, Float32(N)^3, Int32(N), hz.bad; ndrange = length(msub))
        end
        for l in dlev
            _dm_deposit_views!(hier, l, t[:px], t[:py], t[:pz], t[:mass])
        end
    end
    empty!(ps.pend)
    Rev = NaN
    if useR
        _devreduce!(nb_.r2max, identity, max, view(ps.tmax, 1:ntile))
        if !nw
            _hwa!(:hz_rmax, nb_.r2max, 4)
            Rev = sqrt(Float64(Array(nb_.r2max)[1])) + 4 / N
        end
    end
    isfinite(Rbterm) && !nw && (Rev = max(Rev, Rbterm))
    for g in ps.rhog; hz.rho .+= g; end
    for l in dlev; _dm_fold!(hier, l); end
    _toc(be, :hz_deposit_top, 0, _t); _t = _tic(be)
    if sp.shell !== nothing && hz.use_shell
        off = (dq[1] + cb[1] * L, dq[2] + cb[2] * L, dq[3] + cb[3] * L)
        deposit_shell!(hz.rhos, sp.shell, D, off, L, N, hz.bad)
    else
        fill!(hz.rhos, 0.0f0)
    end
    if nw
        copyto!(nb_.bad.dev, hz.bad); issue!(nb_.bad, Float64(a))
    else
        _hwa!(:hz_bad, hz.bad, 4)
        nb = Int(Array(hz.bad)[1])
        nb > 0 && error("HybridZoom: $nb particle/shell element(s) within 2 cells of the box edge at a = $a (enlarge the box)")
    end
    _toc(be, :hz_shell_bad, 0, _t); _t = _tic(be)
    hz.rhoext .= hz.rho .+ hz.rhos
    lat = get(_LATHOLE, hz, nothing)
    if lat !== nothing
        fill!(lat.buf, 0.0f0)
        lat.buf .-= ps.qdep
        if lat.shell0 !== nothing
            deposit_shell!(lat.tmp, lat.shell0, D, (cb[1] * L, cb[2] * L, cb[3] * L), hz.L, hz.N, hz.bad)
            lat.buf .-= lat.tmp
        end
        hz.rhoext .+= lat.buf
    end
    gh = get(_GASHOOK, hz, nothing)
    gh === nothing || _gas_topgrid_source!(hz, gh)
    _toc(be, :hz_lathole, 0, _t); _t = _tic(be)
    isolated_solve!(hz.iso, hz.φ, hz.rhoext)
    hz.use_hole && add_hole_potential!(hz.φ, N, sp.hole, cb)
    if hz.use_ext
        set_external_coefficients!(sp.ext, sp.alm_at(D))
        if nw
            _rev2_k!(be)(nb_.rev2, nb_.r2max, Float64(4 / N), Float64(Rbterm), isfinite(Rbterm); ndrange = 1)
            add_external_potential!(hz.φ, N, sp.ext, cb, nb_.rev2)
        else
            add_external_potential!(hz.φ, N, sp.ext, cb, Rev)
        end
    end
    phi_from_global!(hier, hz.φ)
    _toc(be, :hz_topsolve, 0, _t)
    if amr
        hz.rhoext .= hz.rhos
        hz.use_hole && add_hole_density!(hz.rhoext, N, sp.hole, cb)
        lat === nothing || (hz.rhoext .+= lat.buf)
        gh === nothing || _gas_level_background!(hz, gh)
        for l in 1:lmx
            isempty(hier.levels[l+1].live) && continue
            _ensure_tables!(hier, l)
            _t = _tic(be)
            refresh_phi_ghosts!(hier, l)
            l <= hz.ldm || dm_from_parent!(hier, l)
            _toc(be, :hz_ldeposit, l, _t); _t = _tic(be)
            solve_gravity_level_mg!(hier, l; source_coef = 1.0, rho_mean = 0.0, use_dm = true, rho_ext = hz.rhoext,
                                    init = :parent, hz.mg...)
            _toc(be, :hz_lsolve, l, _t)
        end
    end
    _ensure_all_tables!(hier)
    _t = _tic(be)
    # ── pass B: gather, tier gather, frame forces, Σ m·a ──
    fd4 = hz.gradient === :fd4
    fd4 && _fd4_k!(be)(hz.g1, hz.g2, hz.g3, hz.φ, Int32(N), Float32(N / 12); ndrange = N^3)
    order = hz.gradient === :fd4amr ? 4 : 2
    lmax_dm = amr ? hz.amr_levels : 0
    gadd = (hz.mode === :frame && dyn === nothing) ? (Float32(gf[1] / L), Float32(gf[2] / L), Float32(gf[3] / L)) : nothing
    pd = get(_PERDIP, hz, nothing)
    gdp = nothing
    if pd !== nothing
        p = zeros(3)
        for c in 1:3
            p[c] = sum(D^n * pd.W[n][c] for n in eachindex(pd.W)) - Float64(xcq[c]) * pd.Wtot
        end
        gd = pd.coef .* p ./ pd.L_box^3
        gdp = (Float32(gd[1] / L), Float32(gd[2] / L), Float32(gd[3] / L))
    end
    zm = get(_MEANACC, hz, false)
    sums = dyn !== nothing && dyn.source !== :l1 ? :dyn : zm ? :zm : :none
    loadsB = sums === :none ? collect(_PS_X) : vcat(collect(_PS_X), [:mass])
    _ps_pass!(ps, ps.main, loadsB, collect(_PS_A); tag = :ps_passB) do t, r, k
        n = length(r)
        tp = (px = t[:px], py = t[:py], pz = t[:pz])
        if fd4
            _cic_gather_k!(be)(t[:ax], t[:ay], t[:az], hz.g1, hz.g2, hz.g3, t[:px], t[:py], t[:pz], Int32(N); ndrange = n)
        else
            gather_accel_particles!(hier, tp, t[:ax], t[:ay], t[:az]; lmax_dm, order)
        end
        for g in ps.groups[k]
            spt, _ = _ps_group_points(t, g)
            ns3 = length(g.offx); ng_ = length(g.idl)
            asx = similar(t[:ax], ns3 * ng_); asy = similar(t[:ax], ns3 * ng_); asz = similar(t[:ax], ns3 * ng_)
            if fd4
                gather_topgrid_fd4!(asx, asy, asz, spt, hz.φ, hz.N, hz.g1, hz.g2, hz.g3)
            else
                gather_accel_particles!(hier, spt, asx, asy, asz; lmax_dm = amr ? hz.amr_levels : 0)
            end
            avg(a_) = vec(sum(reshape(a_, ns3, ng_); dims = 1)) ./ Float32(ns3)
            parent(t[:ax])[g.idl] .= avg(asx); parent(t[:ay])[g.idl] .= avg(asy); parent(t[:az])[g.idl] .= avg(asz)
        end
        if gadd !== nothing
            t[:ax] .+= gadd[1]; t[:ay] .+= gadd[2]; t[:az] .+= gadd[3]
        end
        if gdp !== nothing
            t[:ax] .+= gdp[1]; t[:ay] .+= gdp[2]; t[:az] .+= gdp[3]
        end
        if sums === :dyn
            for (c, key) in enumerate(_PS_A)
                j = 3 * (k - 1) + c
                _devreduce!(view(ps.gpart, j:j), (u, v) -> Float64(u) * Float64(v), +, t[key], t[:mass])
            end
        elseif sums === :zm
            for (c, key) in enumerate(_PS_A)
                j = 3 * (k - 1) + c
                _devreduce!(view(ps.gpart, j:j), Float64, Base.add_sum, t[key] .* t[:mass])
            end
        end
    end
    _toc(be, :hz_gather, 0, _t); _t = _tic(be)
    if sums !== :none
        for c in 1:3
            _devreduce!(view(nb_.g3.dev, c:c), identity, +, view(ps.gpart, c:3:3 * ntile))
        end
        issue!(nb_.g3)
        G, _ = fetch!(nb_.g3; site = sums === :dyn ? :hz_dyn_g : :hz_zm)
        if sums === :dyn
            g = [hz.L * G[c] / ps.wsum for c in 1:3]
            dyn.g .= g
            push!(ps.pend, (:sub, (Float32(g[1] / L), Float32(g[2] / L), Float32(g[3] / L))))
        else
            push!(ps.pend, (:sub, (Float32(G[1] / ps.wsum), Float32(G[2] / ps.wsum), Float32(G[3] / ps.wsum))))
        end
    elseif dyn !== nothing                                # source = :l1: no particle sum
        g = _dyn_external_accel!(hz, dyn, D)
        dyn.g .= g
        push!(ps.pend, (:sub, (Float32(g[1] / L), Float32(g[2] / L), Float32(g[3] / L))))
    end
    _toc(be, :hz_frameforce, 0, _t)
    hz.acc_valid = true
    return nothing
end

function _hz_step_streamed!(hz::HybridZoom, a_next::Real, ps::PStream)
    a = hz.a; sp = hz.spec
    a_next > a || error("hybrid_step!: a_next must exceed a")
    hz.acc_valid || hybrid_compute_accel!(hz, a)
    be = hz.hier.be
    if hz.policy !== nothing && hz.nstep % hz.regrid_every == 0
        _t = _tic(be)
        _do_regrid!(hz, get(_TIERREF, hz, nothing))
        _toc(be, :hz_regrid, 0, _t)
    end
    hz.nstep += 1
    am = sqrt(a * a_next); k = 1.5 * sp.Ωm
    dyn = get(_DYNFRAME, hz, nothing)
    kf1 = k * sp.kick_factor(a, am); df = sp.drift_factor(a, a_next)
    tb = get(_TIMEBINS, hz, nothing)
    if tb === nothing
        push!(ps.pend, (:kick, Float32(kf1)))
    else
        hz.nstep -= 1; push!(ps.pend, (:binkick, _binned_factors!(hz, tb, :K1, a, a_next, am))); hz.nstep += 1
    end
    dyn === nothing || _dyn_kick_drift!(dyn, kf1, df)
    push!(ps.pend, (:drift, Float32(df / hz.hier.box)))
    hybrid_compute_accel!(hz, a_next)
    kf2 = k * sp.kick_factor(am, a_next)
    if tb === nothing
        push!(ps.pend, (:kick, Float32(kf2)))
    else
        hz.nstep -= 1; push!(ps.pend, (:binkick, _binned_factors!(hz, tb, :K2, a, a_next, am))); hz.nstep += 1
    end
    dyn === nothing || (dyn.pd .+= kf2 .* dyn.g)
    hz.a = a_next
    _t = _tic(be)
    HYBRIDMOVIE[] === nothing || _hybrid_movie_hook!(hz)
    _toc(be, :hz_movie, 0, _t)
    return hz
end

# ── movie tap: the NGP DM layers from a streamed selection (the reference: zoommovie_dm!, zoommovie.jl) ─────────────
function zoommovie_dm!(mv::ZoomMovie, hier::AMRHierarchy, p::PSel; mass_code = nothing)
    p.st === p.ps.main && _ps_flush!(p.ps; positions = true)
    L = length(hier.levels) - 1
    lpm = min(L, particle_lmax(hier))
    B = hier.B
    zls = Dict{Int,Any}()
    for l in L:-1:0
        lev = hier.levels[l + 1]
        isempty(lev.live) && continue
        _isstreamed(lev) && error("zoommovie_dm!: a streamed grid level with streamed particles is not supported")
        zl = _zm_level!(mv, hier, l)
        if l <= lpm
            n3 = lev.cap * B^3
            (zl.cnt === nothing || length(zl.cnt) != n3) && (zl.cnt = device_zeros(lev.be, Float32, (n3,)))
            fill!(zl.cnt, 0.0f0)
            haskey(lev.tabs, :pkey) || build_block_lookup!(hier, l)
        end
        zls[l] = zl
    end
    p1, p2, p3 = p.pos
    _ps_pass!(p.ps, p.st, [p1, p2, p3, p.mass], Symbol[]; tag = :ps_movie) do t, r, k
        n = length(r)
        tp = (px = t[p1], py = t[p2], pz = t[p3])
        plev = similar(t[p1], UInt8, n)
        particle_levels!(hier, tp, plev; lmax_dm = lpm)
        for l in L:-1:0
            (haskey(zls, l) && l <= lpm) || continue
            lev = hier.levels[l + 1]; Nl = hier.nbase[1] * 2^l
            _zm_ngp_k!(lev.be)(zls[l].cnt, t[p1], t[p2], t[p3], t[p.mass], plev, lev.tabs[:pkey], lev.tabs[:pslot],
                               Int32(length(lev.live)), true, 0.0f0, Float32(Nl), Int32(Nl - 1), Int32(B), UInt8(l);
                               ndrange = n)
        end
    end
    for l in L:-1:0
        haskey(zls, l) || continue
        zl = zls[l]; lev = hier.levels[l + 1]
        if l <= lpm
            dx = level_dx(hier, l)
            for a in 1:3
                vw = zl.views[a]
                _zm_project_dm_k!(lev.be)(vw.Ed, zl.cnt, vw.colstart, vw.colslot, Int32(a), Int32(B), 1.0 / dx^3, dx;
                                          ndrange = B^2 * length(vw.keys))
            end
        else
            for a in 1:3
                fill!(zl.views[a].Ed, 0.0)
            end
        end
        _zm_restrict!(mv, hier, l, true)
    end
    return mv
end

# streamed particles into a streamed grid level: needs the particles sorted by owner block (chunk ranges) — see
# `_stream_deposit!`; not covered by S7 yet
_stream_deposit_ps!(hier, l, sel) = error("streamed particles deposited into a streamed grid level (level $l) are not supported yet (ADR-0009 S7)")
