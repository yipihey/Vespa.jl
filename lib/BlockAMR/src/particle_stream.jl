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
const ASTORE_SKIP = Ref(get(ENV, "P20_ASTORE_SKIP", "1") != "0")       # P20: no dead write-back of the acceleration in pass A
const RGSKIP = Ref(get(ENV, "P20_REGRID_SKIP", "1") != "0")            # P20: skip regrids that are provably no-ops (all levels static, previous regrid a fixed point)
const RGSKIPPED = Ref(0)                                               # regrids skipped (count)
const _RGFIX = IdDict{Any,Int}()                                       # HybridZoom -> consecutive no-change regrids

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
    pb     :: Any                        # ADR-0009 S9: the particle-bin state (particle_bins.jl) or nothing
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
function _ps_pass!(f, ps::PStream, st::PStore, loads, stores; tag::Symbol = :ps_pass, plan = nothing, fresh::Bool = false,
                   rng::UnitRange{Int} = 1:st.n, nested::Bool = false, wait_last::Bool = true)
    eng = ps.eng; K = ps.K; be = ps.be
    st === ps.main && _ps_lean_prepare!(ps)
    virt = st === ps.main ? get(_PSVIRT, ps, nothing) : nothing
    (virt !== nothing && isempty(virt)) && (virt = nothing)
    vk_all = Symbol[]
    if virt !== nothing
        loads, vk_all = _virt_split(virt, loads)
        (plan === nothing || isempty(vk_all)) || error("lean particle store: per-tile plans with virtual classes (S9 particle bins) are not supported (BAM_PLEAN=0)")
    end
    _t = nested ? 0.0 : _tic(be)                 # (a nested pass is timed by its grid pass: no synchronisation inside)
    pbf = (fresh && st === ps.main && ps.pb !== nothing && ps.pb.active) ? ps.pb : nothing    # ADR-0009 S9: positions of inactive tiles are PREDICTED
    (nested && (plan !== nothing || pbf !== nothing)) && error("particle bins (S9) are unsupported with streamed grid levels (S8)")
    pbf === nothing || (loads = unique(vcat(collect(Symbol, loads), collect(_PS_V), ps.comp ? collect(_PS_C) : Symbol[])))
    keys_ = unique(vcat(collect(Symbol, loads), collect(Symbol, stores), vk_all))
    # tile buffers are created BEFORE the pass begins: their zero fill runs on the compute stream, which the copy
    # streams only wait for at `_st_pass_begin!` (a buffer born inside the pass raced its own first H2D)
    newbuf = false
    for set in ps.bufs, (i, key) in enumerate(keys_)
        T = eltype(st.host[key])
        haskey(set, (T, i)) || (set[(T, i)] = device_zeros(be, T, (ps.tile,)); newbuf = true)
    end
    # ADR-0009 S8: a NESTED pass (the particle range of one grid chunk, inside a grid pass) waits for the earlier compute
    # only when it created buffers, and for the previous pass's D2H only when asked (the first chunk): the ranges of
    # the chunks of one grid pass are disjoint, the slot sets are guarded by their own events
    nested ? _st_pass_begin!(eng, wait_last, newbuf) : _st_pass_begin!(eng)
    for (k, r) in enumerate(_ps_ranges_in(rng, ps.tile))
        ld = loads; sto = stores; pred = 0.0
        if plan !== nothing                                     # S9: per-tile loads / stores (nothing = the tile is skipped)
            pl = plan(k)
            pl === nothing && continue
            ld, sto = pl
        elseif pbf !== nothing && pbf.dfacc[k] != 0.0
            pred = pbf.dfacc[k]
        else
            ld = pbf === nothing ? loads : setdiff(loads, _PS_V, _PS_C)
        end
        s = mod1(k, K); set = ps.bufs[s]; n = length(r)
        t = Dict{Symbol,Any}()
        for (i, key) in enumerate(keys_)
            t[key] = view(set[(eltype(st.host[key]), i)], 1:n)
        end
        if !isempty(ld)
            _st_h2d_begin!(eng, s)
            for key in ld
                haskey(st.host, key) || error("missing host class $key in pass $tag"); h = st.host[key]
                _st_h2d!(eng, t[key], 1, h, first(r), n)
                ps.stats[:h2d] += n * sizeof(eltype(h)); ps.stats[:h2d_n] += 1
                _ps_tagstat!(ps, tag, :_h2d, n * sizeof(eltype(h)))
                _h2d!(t[key], n * sizeof(eltype(h)))
            end
            _st_h2d_end!(eng, s)
        end
        _st_comp_begin!(eng, s, !isempty(ld))
        if ps.poison
            for key in keys_
                key in ld || _st_poison!(t[key])
            end
        end
        pred != 0.0 && _pb_predict!(ps, t, n, pred)
        for key in vk_all; _virt_gen!(ps, virt[key], t[key], t, n); end
        f(t, r, k)
        _st_comp_end!(eng, s, !isempty(sto))
        if !isempty(sto)
            _st_d2h_begin!(eng, s)
            for key in sto
                h = st.host[key]
                _st_d2h!(eng, h, first(r), t[key], 1, n)
                ps.stats[:d2h] += n * sizeof(eltype(h)); ps.stats[:d2h_n] += 1
                _ps_tagstat!(ps, tag, :_d2h, n * sizeof(eltype(h)))
            end
            _st_d2h_end!(eng, s)
        end
    end
    _st_pass_end!(eng)
    ps.stats[:passes] += 1
    nested || _toc(be, tag, 0, _t)
    (ps.poison && !nested) && _ps_check_poison(ps)
    return nothing
end
@inline _ps_tagstat!(ps::PStream, tag::Symbol, kind::Symbol, nb) = (k = Symbol(tag, kind); ps.stats[k] = get(ps.stats, k, 0.0) + nb; nothing)   # per-pass PCIe bytes (P20 profile)
_ps_ranges_in(rng::UnitRange{Int}, tile::Int) = [i:min(i + tile - 1, last(rng)) for i in first(rng):tile:last(rng)]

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
        elseif k === :vshift
            append!(L, _PS_V); append!(S, _PS_V)
        else
            error("particle stream: unknown pending op $k")
        end
    end
    return unique(L), unique(S)
end
"Float64 copy of `v[ids]` (threaded, typed: the comprehension inside the static-selection closure ran dynamically dispatched, minutes at 1e8 ids)."
function _ps_f64at(v::AbstractVector, ids::AbstractVector{<:Integer})
    out = Vector{Float64}(undef, length(ids)); Threads.@threads :static for a in eachindex(ids); @inbounds out[a] = Float64(v[ids[a]]); end
    return out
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
        elseif k === :vshift
            s = op[2]
            _pshift_k!(be)(t[:vx], t[:vy], t[:vz], s[1], s[2], s[3]; ndrange = n)
        end
    end
    return nothing
end

"Apply the deferred ops now (one pass); `positions = true`: only if they move the particles."
function _ps_flush!(ps::PStream; positions::Bool = false)
    (ps.pb !== nothing && ps.pb.active) && return _pb_flush!(ps, ps.pb; positions)
    isempty(ps.pend) && return nothing
    (positions && !_ps_moves(ps)) && return nothing
    L, S = _ps_pend_classes(ps)
    mv = _ps_moves(ps)
    _ps_pass!(ps, ps.main, L, S; tag = :ps_flush) do t, r, k
        _ps_apply_pending!(ps, t, length(r))
    end
    empty!(ps.pend); mv && _ps_note_moves!(ps)
    g = _psg(ps); (mv && g !== nothing) && (g.ovf_ok = false)       # ADR-0009 S8: the overflow list is for the old positions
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
`tile` particles (device residency O(K·tile), not O(N_part)).  Either call it after the setup calls (`set_tiers!`,
`set_lattice_hole!`, `set_tier_refinement!` + `tier_regrid!`, `set_dynamic_frame!`, `set_time_bins!`), or build the
HybridZoom with `pstream = (tile = …, K = …)`: the particles are then born in host memory and every setup call works
on the host store (nothing O(N_part) ever exists on the device).  Bind the run to the GPU's NUMA node
(`numactl --cpunodebind=6 --preferred=6`).  Residency debug (`stream_debug!(true)` before this call): the particle
arrays of `hz` become NaN-poisoned and are verified untouched after every pass.
"""
function enable_particle_stream!(hz::HybridZoom; tile::Int = 1 << 22, K::Int = 3)
    haskey(_PSTREAM, hz) && return _PSTREAM[hz]
    get(_PSORT, hz, nothing) === nothing ||
        error("enable_particle_stream!: sorted particles (enable_psort!) together with streamed particles are not supported (ADR-0009 S7)")
    be = hz.hier.be; KA.synchronize(be)
    n = length(hz.parts.px)
    host = Dict{Symbol,Any}()
    for k in keys(hz.parts); host[k] = _ps_hostcopy(be, getfield(hz.parts, k), n); end
    host[:mass] = _ps_hostcopy(be, hz.mass, n)
    host[:ax] = _ps_hostcopy(be, hz.ax, n); host[:ay] = _ps_hostcopy(be, hz.ay, n); host[:az] = _ps_hostcopy(be, hz.az, n)
    wsum = _mass_sum(hz)                                    # the reference's value (device Float64 sum)
    tiers = get(_TIERS, hz, nothing); soft = tiers !== nothing && tiers.nsoft > 0
    soft && (host[:mmain] = _ps_hostcopy(be, tiers.mass_main, n))
    if hz.fine_idx !== nothing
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
    lat = get(_LATHOLE, hz, nothing)
    if lat !== nothing
        host[:qx] = _ps_hostcopy(be, lat.qparts.px, n); host[:qy] = _ps_hostcopy(be, lat.qparts.py, n); host[:qz] = _ps_hostcopy(be, lat.qparts.pz, n)
        lat.qparts = map(a -> similar(a, 0), lat.qparts)
    end
    # the frozen static selections (the reference's lazily cached device copies) → pinned stores
    subs = Dict{Int,PStore}()
    tref = get(_TIERREF, hz, nothing)
    if tref !== nothing
        lmr = hz.policy === nothing ? 0 : hz.policy.must_refine_lmax
        for l in 0:max(tref.lstatic, lmr) - 1
            sp_ = tref.static_parts(l); m = tref.static_mass(l); ns = length(sp_.px)
            subs[l] = PStore(ns, Dict{Symbol,Any}(:px => _ps_hostcopy(be, sp_.px, ns), :py => _ps_hostcopy(be, sp_.py, ns),
                                                  :pz => _ps_hostcopy(be, sp_.pz, ns), :mass => _ps_hostcopy(be, m, ns)))
        end
        tref.cache === nothing || empty!(tref.cache.cache)
    end
    ps = _ps_new!(hz, host, n; tile, K, wsum)
    soft && _ps_groups!(ps, tiers, [(Int.(Array(g.idx)), Array(g.mass_sub[1]), Array(g.mass_sub[2])) for g in tiers.groups])
    if tref !== nothing
        merge!(ps.subs, subs)
        _TIERREF[hz] = TierRefinement(tref.lj, l -> (haskey(ps.subs, l) ? PSel(ps, ps.subs[l], _PS_X, :mass) : nothing),
                                      l -> 0.0, tref.lstatic, tref.rtier, nothing)
    end
    # the device arrays go: zero-length (or NaN-poisoned full size in the residency-debug mode)
    rep(a) = ps.poison ? (p = _st_poison!(similar(a)); push!(ps.poisoned, p); p) : similar(a, 0)
    hz.parts = map(rep, hz.parts)
    hz.mass = rep(hz.mass); hz.ax = rep(hz.ax); hz.ay = rep(hz.ay); hz.az = rep(hz.az)
    hz.fine_idx = nothing
    soft && _ps_drop_device_tiers!(tiers)
    KA.synchronize(be)
    GC.gc(false)
    return ps
end

function _ps_new!(hz::HybridZoom, host::Dict{Symbol,Any}, n::Int; tile::Int = 1 << 22, K::Int = 3, wsum = nothing)
    be = hz.hier.be
    tile = clamp(tile, 1, max(n, 1)); nt = cld(n, tile)
    ws = wsum === nothing ? sum(Float64, host[:mass]) : Float64(wsum)
    ps = PStream(be, tile, K, _st_engine(be, K), [Dict{Any,Any}() for _ in 1:K], PStore(n, host), Dict{Int,PStore}(),
                 Any[], [Any[] for _ in 1:nt], Any[], device_zeros(be, Float32, (max(nt, 1),)),
                 device_zeros(be, Float64, (3 * max(nt, 1),)), ws, nothing, haskey(host, :cx), :mass, haskey(host, :mfine),
                 _ST_DEBUG[], Any[], Dict{Symbol,Float64}(:h2d => 0, :d2h => 0, :passes => 0, :h2d_n => 0, :d2h_n => 0), nothing)
    delete!(_MASSSUM, hz)
    _PSTREAM[hz] = ps
    return ps
end

# the softened tier groups split per tile (tile-local indices; the order inside each group is kept)
function _ps_groups!(ps::PStream, tiers, ghost)
    be = ps.be; tile = ps.tile
    _PSGHOST[ps] = (; tiers, ghost)                          # ADR-0009 S8: original indices, re-split after every sort
    for v in ps.groups; empty!(v); end
    empty!(ps.rhog)
    for (gi, (idx0, sc, ms)) in enumerate(ghost)
        idx = _psg_slots(ps, idx0)
        g = tiers.groups[gi]
        tk = (idx .- 1) .÷ tile .+ 1
        for k in sort(unique(tk))
            sel = findall(==(k), tk)
            push!(ps.groups[k], (gi = gi, idl = to_device(be, Int32.(idx[sel] .- (k - 1) * tile), Int32),
                                 sc = to_device(be, Float32.(sc[sel]), Float32), ms = to_device(be, Float32.(ms[sel]), Float32),
                                 offx = g.offx, offy = g.offy, offz = g.offz))
        end
        push!(ps.rhog, device_zeros(be, Float32, (0,)))          # sized N³ at the first evaluation
    end
    ps.massk = isempty(ghost) ? :mass : :mmain
    ps.qdep = nothing                                        # the lattice-hole cache depends on the tiers
    return ps
end
function _ps_drop_device_tiers!(tiers)
    tiers.mass_main = similar(tiers.mass_main, 0)
    tiers.groups = TierGroup[TierGroup(similar(g.idx, 0), g.ns, g.offx, g.offy, g.offz,
                                       (similar(g.mass_sub[1], 0), similar(g.mass_sub[2], 0))) for g in tiers.groups]
    return tiers
end

# ── setup calls on a streamed HybridZoom (the reference: zoom_tiers.jl / zoom_hybrid.jl) ──────────────────────────────
function _ps_set_tiers!(hz::HybridZoom, tier::AbstractVector{<:Integer}; block = nothing, drive = nothing, soften::Bool = true,
                        nsmax::Int = 4, ns_min_ratio::Real = 1.5)
    ps = _PSTREAM[hz]; be = hz.hier.be; L = hz.L; N = hz.N; n = length(tier)
    n == ps.main.n || error("set_tiers!: $n tiers for $(ps.main.n) particles")
    _ps_flush!(ps); _ps_sync!(ps); _psg_unsort!(ps)
    mass_o = Float64.(ps.main.host[:mass])
    Vh = mass_o .* L^3
    tr = collect(Int8.(tier))
    if block === nothing
        hf = any(==(0), tr) ? minimum(Vh[tr .== 0])^(1 / 3) : minimum(Vh)^(1 / 3)
        block = [hf * 2.0^t for t in tr]
    end
    blk = collect(Float64.(block))
    h_top = L / N
    fi = drive === nothing ? findall(==(0), tr) : drive isa AbstractVector{Bool} ? findall(drive) : collect(Int.(drive))
    if !isempty(fi)
        mf = _st_host_alloc(be, Float32, n); m = ps.main.host[:mass]
        @inbounds for i in fi; mf[i] = m[i]; end
        ps.main.host[:mfine] = mf; ps.fine = true
    end
    groups = TierGroup[]; ns_of_tier = Dict{Int,Int}(); ghost = Any[]
    nsoft = 0
    if soften
        nsp = [blk[i] >= ns_min_ratio * h_top ? clamp(round(Int, blk[i] / h_top), 2, nsmax) : 1 for i in 1:n]
        for ns in sort(unique(nsp)); ns >= 2 || continue
            ids = findall(==(ns), nsp); isempty(ids) && continue
            nsoft += length(ids)
            ns3 = ns^3; c = ((0:ns-1) .+ 0.5) ./ ns .- 0.5
            ox = Float32[]; oy = Float32[]; oz = Float32[]
            for k in c, j in c, i in c
                push!(ox, Float32(i)); push!(oy, Float32(j)); push!(oz, Float32(k))
            end
            ms = Float32.(mass_o[ids] ./ ns3)
            push!(groups, TierGroup(similar(hz.rho, Int32, 0), ns, to_device(be, ox, Float32), to_device(be, oy, Float32),
                                    to_device(be, oz, Float32), (similar(hz.rho, 0), similar(hz.rho, 0))))
            push!(ghost, (ids, Float32.(blk[ids] ./ L), ms))
            for i in ids; ns_of_tier[Int(tr[i])] = ns; end
        end
        if nsoft > 0
            mm = _st_host_alloc(be, Float32, n); copyto!(mm, ps.main.host[:mass])
            for (ids, _, _) in ghost, i in ids; mm[i] = 0.0f0; end
            ps.main.host[:mmain] = mm
        end
    end
    _TIERS[hz] = ParticleTiers(tr, blk, soften, groups, similar(hz.rho, 0), nsoft, ns_of_tier)
    _ps_groups!(ps, _TIERS[hz], nsoft > 0 ? ghost : Any[])
    return hz
end

function _ps_set_lattice_hole!(hz::HybridZoom, qrel::AbstractMatrix; keep_analytic::Bool = false)
    ps = _PSTREAM[hz]; be = hz.hier.be; L = hz.L; n = size(qrel, 2)
    n == ps.main.n || error("set_lattice_hole!: $n positions for $(ps.main.n) particles")
    _psg_unsort!(ps)
    hq(c) = (h = _st_host_alloc(be, Float32, n); @inbounds for j in 1:n; h[j] = Float32(qrel[c, j] / L + 0.5); end; h)
    ps.main.host[:qx] = hq(1); ps.main.host[:qy] = hq(2); ps.main.host[:qz] = hq(3)
    sh = hz.spec.shell
    sh0 = sh === nothing ? nothing : ShellData(sh.qrel, zero(sh.psi), sh.vw, sh.nS, sh.nord, nothing)
    z = () -> device_zeros(be, Float32, (hz.N^3,))
    e0 = similar(hz.rho, 0)
    _LATHOLE[hz] = LatticeHole((px = e0, py = e0, pz = e0), sh0, z(), z(), z(), keep_analytic)
    keep_analytic || (hz.use_hole = false)
    ps.qdep = nothing
    return hz
end

# softened-tier sub-point deposit: Float64-accumulated like the main deposit (chunk index from the parent-particle index: monotone across tiles)
function _ps_sub_add!(be, top64, accg, rho, gi, spt, msub, N, bad, ifirst, ns3)
    if top64
        _top64_add!(accg[gi], rho, spt.px, spt.py, spt.pz, msub, N, bad; i0 = (ifirst - 1) * ns3 + 1)
    else
        _cic_top_k!(be)(rho, spt.px, spt.py, spt.pz, msub, Float32(N)^3, Int32(N), bad, 1.0f0; ndrange = length(msub))
    end
end

# the lattice hole's particle part: the deposit of the fixed Lagrangian positions (main mass + softened sub-points),
# exactly `_lattice_hole!`'s `tmp` (its own bad counter: an error, as the reference's at the first evaluation)
const _PS_FK2 = IdDict{Any,Any}()          # PStream -> the Float32 K2 kick factor the next pass B should apply (set by gaszoom_step!)
const _PS_K2DONE = IdDict{Any,Any}()       # PStream -> true when the last pass B applied it
_fuse_k2() = get(ENV, "BAM_FUSE_K2", "1") == "1"      # read at run time (a const Ref would be baked at precompile)
const _PS_QBUF = IdDict{Any,Any}()        # PStream -> the persistent lattice-hole deposit buffers (qdep, per-group rg)
const _PS_QSHIFT = IdDict{Any,Any}()      # PStream -> the lattice shift (c_b - 1/2 in box units) the cached qdep was built for
function _ps_qdep!(hz::HybridZoom, ps::PStream, lat, s = (0.0, 0.0, 0.0))
    be = ps.be; N = hz.N
    bad0 = device_zeros(be, Int32, (1,))
    # P20: the deposit buffers persist (the frame shift makes this run every step; fresh arrays leaked their Float64/Float32 `_TOP64BUF`
    # accumulators into the IdDict at ~0.3 GB per step: OOM at step 70 of the level-28 run)
    qb = get(_PS_QBUF, ps, nothing)
    if qb === nothing || length(qb.qdep) != N^3 || length(qb.rg) != length(ps.rhog)
        qb = (qdep = device_zeros(be, Float32, (N^3,)), rg = [device_zeros(be, Float32, (N^3,)) for _ in ps.rhog])
        _PS_QBUF[ps] = qb
    end
    qdep = qb.qdep; rg = qb.rg
    fill!(qdep, 0.0f0); for g in rg; fill!(g, 0.0f0); end
    # the ψ = 0 image must be accumulated EXACTLY like the particles' own deposit (P18 TOPDEP64): a plain Float32-atomic sum of ~1e6-1e7 equal-mass
    # tier-0 particles per top cell drifts (diag28 §5: unmatched drift = a uniform source offset in the core, grows 8x per level)
    top64 = TOPDEP64[]; acc64 = top64 ? _top64_begin!(qdep) : nothing
    accg = top64 ? [_top64_begin!(g) for g in rg] : nothing
    sh = maximum(abs, s) < 1e-12 ? nothing : s
    shf(v, c) = sh === nothing ? v : Float32.(Float64.(v) .+ sh[c])      # = `_lattice_parts`: shifted in Float64, Float32-rounded
    _ps_pass!(ps, ps.main, [:qx, :qy, :qz, ps.massk], Symbol[]; tag = :ps_lathole) do t, r, k
        _ta = _tic(be)
        t = sh === nothing ? t : merge(t, Dict{Symbol,Any}(:qx => shf(t[:qx], 1), :qy => shf(t[:qy], 2), :qz => shf(t[:qz], 3)))
        _toc(be, :pl_shift, 0, _ta); _ta = _tic(be)
        if top64
            _top64_add!(acc64, qdep, t[:qx], t[:qy], t[:qz], t[ps.massk], N, bad0; i0 = first(r))
        else
            _cic_top_k!(be)(qdep, t[:qx], t[:qy], t[:qz], t[ps.massk], Float32(N)^3, Int32(N), bad0, 1.0f0; ndrange = length(r))
        end
        for g in ps.groups[k]
            tq = Dict{Symbol,Any}(:px => t[:qx], :py => t[:qy], :pz => t[:qz])
            spt, msub = _ps_group_points(tq, g)
            _ps_sub_add!(be, top64, accg, rg[g.gi], g.gi, spt, msub, N, bad0, first(r), length(g.offx))
        end
        _toc(be, :pl_dep, 0, _ta)
    end
    top64 && _top64_finish!(qdep, acc64)
    top64 && for i in eachindex(rg); _top64_finish!(rg[i], accg[i]); end
    for g in rg; qdep .+= g; end
    Int(Array(bad0)[1]) > 0 && error("HybridZoom: lattice-hole positions within 2 cells of the box edge")
    ps.qdep = qdep; _PS_QSHIFT[ps] = s
    return qdep
end

# P18: order-preserving threaded findall over 1:n (chunked by thread, concatenated in chunk order = the serial result)
function _ps_tfind(pred, n::Int; nt::Int = Threads.nthreads(), nmin::Int = 1 << 20)
    (nt == 1 || n < nmin) && return Int[i for i in 1:n if pred(i)]
    ch = cld(n, nt); cnt = zeros(Int, nt)
    Threads.@threads :static for t in 1:nt                       # pass 1: per-chunk counts (the predicate is cheap; no push!/vcat growth of 1e8-element vectors)
        lo = (t - 1) * ch + 1; hi = min(n, t * ch); c = 0
        @inbounds for i in lo:hi; c += pred(i) ? 1 : 0; end
        cnt[t] = c
    end
    off = cumsum(cnt) .- cnt; out = Vector{Int}(undef, sum(cnt))
    Threads.@threads :static for t in 1:nt                       # pass 2: fill own slice (chunk order = the serial result)
        lo = (t - 1) * ch + 1; hi = min(n, t * ch); k = off[t]
        @inbounds for i in lo:hi; pred(i) && (k += 1; out[k] = i); end
    end
    return out
end
# (function barriers: the host store is a Dict{Symbol,Any}; indexing an `Any` array per element boxed every value — ~40 min of setup at level 28)
function _ps_trim(ids::Vector{Int}, rt::AbstractVector, jm, px::AbstractVector, py::AbstractVector, pz::AbstractVector, L::Float64, rcut::Float64)
    drop(i) = @inbounds(rt[i] == jm && sqrt((Float64(px[i]) - 0.5)^2 + (Float64(py[i]) - 0.5)^2 + (Float64(pz[i]) - 0.5)^2) * L > rcut)
    return _ps_tfind(a -> !drop(@inbounds ids[a]), length(ids))
end
# threaded elementwise helpers of the streamed tier-0 envelope (same Float32 expressions as the broadcasts they replace)
function _ps_trel(x::AbstractVector{Float32}, c, ref::Float32)
    n = length(x); o = Vector{Float32}(undef, n)
    if c === nothing
        Threads.@threads :static for i in 1:n; @inbounds o[i] = x[i] - ref; end
    else
        Threads.@threads :static for i in 1:n; @inbounds o[i] = (x[i] - ref) + c[i]; end
    end
    return o
end
function _ps_tr2(a::AbstractVector{Float32}, b::AbstractVector{Float32}, c::AbstractVector{Float32}, ma::Float32, mb::Float32, mc::Float32)
    n = length(a); o = Vector{Float32}(undef, n)
    Threads.@threads :static for i in 1:n; @inbounds o[i] = (a[i] - ma)^2 + (b[i] - mb)^2 + (c[i] - mc)^2; end
    return o
end
_rks_key(x::Float32) = (u = reinterpret(UInt32, x); (u >> 31) == 0x00000001 ? ~u : (u | 0x80000000))
_rks_key(x::Float64) = (u = reinterpret(UInt64, x); (u >> 63) == 0x0000000000000001 ? ~u : (u | 0x8000000000000000))
_rks_inv(::Type{Float32}, k::UInt32) = reinterpret(Float32, (k >> 31) == 0x00000001 ? (k & 0x7fffffff) : ~k)
_rks_inv(::Type{Float64}, k::UInt64) = reinterpret(Float64, (k >> 63) == 0x0000000000000001 ? (k & 0x7fffffffffffffff) : ~k)
function _rks_hist!(hist, x::AbstractVector{T}, prefix::U, sh::Int, first::Bool, ch::Int) where {T,U}      # function barrier: no captured, reassigned variables in the threaded closure
    n = length(x); nt = length(hist); hs = first ? 0 : sh + 16; pf = first ? zero(U) : (prefix >> hs)
    Threads.@threads :static for t in 1:nt
        h = hist[t]; lo = (t - 1) * ch + 1; hi = min(n, t * ch)
        if first
            @inbounds for i in lo:hi; h[Int((_rks_key(x[i]) >> sh) & 0xffff) + 1] += 1; end
        else
            @inbounds for i in lo:hi
                key = _rks_key(x[i]); (key >> hs) == pf && (h[Int((key >> sh) & 0xffff) + 1] += 1)
            end
        end
    end
    return nothing
end
"k-th smallest (1-based) of the host vector `x` (no NaN): exact, threaded 16-bit radix select on the order-preserving integer key (2 passes for Float32, 4 for Float64); == `partialsort!(copy(x), k)[k]` == `sort(x)[k]`."
function kth_smallest_host(x::AbstractVector{T}, k::Integer) where {T<:Union{Float32,Float64}}
    U = typeof(_rks_key(zero(T))); nb = 8 * sizeof(U); n = length(x); nt = Threads.nthreads(); ch = cld(max(n, 1), nt)
    prefix = zero(U); kr = Int(k)
    for pass in 1:(nb ÷ 16)
        sh = nb - 16 * pass
        hist = [zeros(Int, 65536) for _ in 1:nt]
        _rks_hist!(hist, x, prefix, sh, pass == 1, ch)
        tot = zeros(Int, 65536); for h in hist; tot .+= h; end
        cum = 0; d = 0
        for dd in 0:65535
            c = tot[dd + 1]
            if cum + c >= kr; d = dd; break; end
            cum += c
        end
        kr -= cum; prefix |= U(d) << sh
    end
    return _rks_inv(T, prefix)
end
function _ps_tgather!(h, src, ids; nt::Int = Threads.nthreads())
    n = length(ids); ch = cld(max(n, 1), nt)
    Threads.@threads :static for t in 1:nt
        lo = (t - 1) * ch + 1; hi = min(n, t * ch)
        @inbounds for a in lo:hi; h[a] = src[ids[a]]; end
    end
    return h
end
# threaded, order-preserving `findall(a -> kp[a] || rt[ids[a]] != jm, eachindex(ids))` behind a function barrier (the closure in `sel` captured the re-assigned `ids` -> boxed, dynamically dispatched, serial:
# 21 s of the 42 s `_ps_trigger_deposits!` of the first step after a restore at L28, ~10x that at L29)
_ps_keep_idx(kp, rt, ids, jm) = _ps_tfind(a -> (@inbounds kp[a] || rt[ids[a]] != jm), length(ids))
function _ps_set_tier_refinement!(hz::HybridZoom, d_tier::AbstractVector; rtier = nothing, r_out = nothing, nbuf::Int = 2,
                                  marg_fac::Real = 3.0, rim = nothing, lcap::Int = typemax(Int), shell_slack::Real = 0.0)
    ps = _PSTREAM[hz]; tr = _TIERS[hz]
    rt = rtier === nothing ? tr.tier : collect(Int8.(rtier))
    be = hz.hier.be; htop = hz.L / hz.N
    lj = [min(lcap, max(0, ceil(Int, log2(htop / d) - 1e-9))) for d in d_tier]
    lst = maximum(lj)
    if r_out !== nothing
        hfin = htop / 2.0^lst; req = (2 * hz.hier.B + 1) * hfin
        ws = [r_out[j+1] - r_out[j] for j in 1:length(r_out)-1]; bad = [j for j in findall(<(req * (1 - max(1e-12, shell_slack))), ws) if j + 1 > length(lj) || lj[j+1] < lj[j]]      # ic-l29: a shell next to a tier of the SAME static level (lcap) has no tile-spill problem
        isempty(bad) || error("set_tier_refinement!: tier shell(s) $bad are $(round.(ws[bad] ./ hfin, digits = 1)) finest cells wide; the rule needs >= 2B+1 = $(2 * hz.hier.B + 1) (B = $(hz.hier.B)): refined tiles would reach into coarser tiers (ADR-0008 P10c)")
    end
    _ps_flush!(ps; positions = true); _ps_sync!(ps); _psg_unsort!(ps)
    H = ps.main.host
    _ps_lean_prepare!(ps)
    lean = LEAN[] && H[:mass] isa VirtVec && _psg(ps) === nothing
    lean && _ps_lean_freeze!(ps, rt; rtier = rim === nothing)
    pxh = lean ? nothing : copy(H[:px]); pyh = lean ? nothing : copy(H[:py]); pzh = lean ? nothing : copy(H[:pz])
    function sel(l)
        lean && return rim === nothing ? _ps_lean_sel!(ps, hz, l, lj, rt, r_out, nbuf, marg_fac) : _ps_lean_sel_rim!(ps, hz, l, lj, rt, rim, nbuf, marg_fac)
        haskey(ps.subs, l) && return PSel(ps, ps.subs[l], _PS_X, :mass)
        # P18: threaded and order-preserving (the same ids, in the same order, as the serial findall / mask of the reference; level 28's
        # 8.3e8 particles took minutes per static level single-threaded)
        ids = _ps_tfind(i -> lj[Int(rt[i])+1] >= l + 1, length(rt))
        isempty(ids) && (ids = _ps_tfind(i -> rt[i] == 0, length(rt)))
        if rim !== nothing
            jm = maximum(_ps_tgather!(similar(rt, length(ids)), rt, ids)); hl = htop / 2.0^l; marg = marg_fac * (hz.hier.B ÷ 2 - 1 + nbuf) * hl
            kp = rim(Int(jm), Float64(marg), _ps_f64at(pxh, ids), _ps_f64at(pyh, ids), _ps_f64at(pzh, ids))
            kept = _ps_keep_idx(kp, rt, ids, jm)
            isempty(kept) || (ids = _ps_tgather!(similar(ids, length(kept)), ids, kept))
        elseif r_out !== nothing
            jm = maximum(rt[ids]); hl = htop / 2.0^l; marg = marg_fac * (hz.hier.B ÷ 2 - 1 + nbuf) * hl
            kept = _ps_trim(ids, rt, jm, pxh, pyh, pzh, Float64(hz.L), r_out[Int(jm)+1] - marg)
            isempty(kept) || (ids = ids[kept])
        end
        _ps_flush!(ps; positions = true); _ps_sync!(ps)        # frozen at the first use: the CURRENT positions (as the reference)
        ns = length(ids)
        sl = _psg_slots(ps, ids)                                # ADR-0009 S8: the main store may be sorted by now
        g(k) = (h = _st_host_alloc(be, Float32, ns); src = H[k]; _ps_tgather!(h, src, sl); h)
        ps.subs[l] = PStore(ns, Dict{Symbol,Any}(:px => g(:px), :py => g(:py), :pz => g(:pz), :mass => g(:mass)))
        return PSel(ps, ps.subs[l], _PS_X, :mass)
    end
    _TIERREF[hz] = TierRefinement(lj, sel, l -> 0.0, lst, rt, nothing)
    return (; lj, lstatic = lst)
end

function _ps_set_time_bins!(hz::HybridZoom, bins::AbstractVector{<:Integer})
    ps = _PSTREAM[hz]
    length(bins) == ps.main.n || error("set_time_bins!: one bin per particle")
    _psg_unsort!(ps)
    all(b -> 0 <= b <= 7, bins) || error("set_time_bins!: bins are 0 … 7")
    bmax = maximum(bins; init = 0)
    h = _st_host_alloc(ps.be, UInt8, ps.main.n); h .= UInt8.(bins)
    ps.main.host[:bin] = h
    _TIMEBINS[hz] = (bin = device_zeros(ps.be, UInt8, (0,)), bmax = Int(bmax), n0 = hz.nstep,
                     amid = zeros(Float64, 8), astart = zeros(Float64, 8), counts = [count(==(b), bins) for b in 0:7])
    return _TIMEBINS[hz]
end

"Transfer counters of the particle stream of `hz`: (h2d, d2h) bytes, copies, passes, tiles, device tile bytes."
function particle_stream_stats(hz)
    ps = _PSTREAM[hz]
    db = sum((length(b) * sizeof(eltype(b)) for set in ps.bufs for b in values(set)); init = 0)
    hb = sum((length(h) * sizeof(eltype(h)) for st in vcat([ps.main], collect(values(ps.subs))) for h in values(st.host) if !(h isa VirtVec)); init = 0)
    return (; h2d = ps.stats[:h2d], d2h = ps.stats[:d2h], passes = ps.stats[:passes], tiles = cld(ps.main.n, ps.tile),
            tile = ps.tile, K = ps.K, device_bytes = db, host_bytes = hb)
end
particle_stream_tag_stats(hz) = (s = _PSTREAM[hz].stats; sort!([(k, Float64(v)) for (k, v) in s if endswith(string(k), "_h2d") || endswith(string(k), "_d2h")]; by = x -> string(x[1])))   # per-pass PCIe bytes
particle_stream_reset_stats!(hz) = (s = _PSTREAM[hz].stats; for k in keys(s); s[k] = 0; end; nothing)

# ── host readers ─────────────────────────────────────────────────────────────────────────────────────────────────────
function _ps_ready!(hz)
    ps = _PSTREAM[hz]
    _ps_flush!(ps); _ps_sync!(ps)
    return ps
end
function _ps_upos(hz)
    ps = _ps_ready!(hz); h = ps.main.host; o(k) = Float64.(_ps_host_orig(ps, k))
    u = (o(:px), o(:py), o(:pz))
    haskey(h, :cx) && (u = (u[1] .+ o(:cx), u[2] .+ o(:cy), u[3] .+ o(:cz)))
    return u
end
_ps_vel_host(hz) = (ps = _ps_ready!(hz); (Float64.(_ps_host_orig(ps, :vx)), Float64.(_ps_host_orig(ps, :vy)), Float64.(_ps_host_orig(ps, :vz))))
"Host copy (original order) of per-particle class `k` (:px … :vz, :cx …, :ax …, :mass) — streamed or not."
function _hz_host(hz, k::Symbol)
    haskey(_PSTREAM, hz) && return _ps_host_orig(_ps_ready!(hz), k)
    a = k === :mass ? hz.mass : k in _PS_A ? getfield(hz, k) : getfield(hz.parts, k)
    return _orig_host(hz, a)
end
"Class `k` of the particles `idx` (original indices) of `hz`: O(length(idx)) for streamed particles (the host store is read through the inverse sort permutation; no full-store copy)."
function hz_gather_host(hz, k::Symbol, idx::AbstractVector{<:Integer})
    ps = get(_PSTREAM, hz, nothing)
    ps === nothing && return Array(getproperty(hz.parts, k)[to_device(hz.hier.be, Int32.(idx), Int32)])
    _ps_flush!(ps; positions = true); _ps_sync!(ps)
    h = ps.main.host[k]; sl = _psg_slots_t(ps, idx)      # threaded slot lookup (same slots)
    out = similar(h, length(idx)); Threads.@threads :static for a in eachindex(sl); @inbounds out[a] = h[sl[a]]; end
    return out
end
"""
Classes `ks` (a tuple of Symbols) of the particles `idx` (original indices) with EVERY pending op applied (kicks included), without a full-store pass: the pending ops
run on the gathered subset with the same kernels as the streamed passes (`hz_gather_host` flushes only pending MOVES, so a velocity read after a lone kick missed that half-kick).
"""
function hz_gather_host_cur(hz, ks::Tuple, idx::AbstractVector{<:Integer}; chunk::Int = 1 << 24)
    ps = get(_PSTREAM, hz, nothing)
    ps === nothing && return map(k -> hz_gather_host(hz, k, idx), ks)
    if isempty(ps.pend) || (ps.pb !== nothing && ps.pb.active)
        isempty(ps.pend) || (_ps_flush!(ps); _ps_sync!(ps))
        return map(k -> hz_gather_host(hz, k, idx), ks)
    end
    _ps_sync!(ps)
    h = ps.main.host; n = length(idx); sl = _psg_slots_t(ps, idx); L, _ = _ps_pend_classes(ps)
    cls = unique(vcat(L, collect(ks)))
    outs = map(k -> similar(h[k], n), ks)
    for lo in 1:chunk:max(n, 1)
        hi = min(n, lo + chunk - 1); m = hi - lo + 1; m > 0 || break
        t = Dict{Symbol,Any}()
        for k in cls
            src = h[k]; tmp = similar(src, m)
            Threads.@threads :static for a in 1:m; @inbounds tmp[a] = src[sl[lo + a - 1]]; end
            t[k] = to_device(ps.be, tmp, eltype(tmp))
        end
        _ps_apply_pending!(ps, t, m); KernelAbstractions.synchronize(ps.be)
        for (q, k) in enumerate(ks); copyto!(outs[q], lo, Array(t[k]), 1, m); end
    end
    return outs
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
    binned = sel.ps.pb !== nothing && sel.ps.pb.active
    # P20: a selection over the FROZEN positions (lean static selections: fx, fy, fz) does not need the pending drift applied
    (sel.st === sel.ps.main && !binned && sel.pos[1] === :px) && _ps_flush!(sel.ps; positions = true)
    _dm_prepare!(hier, l)
    p1, p2, p3 = sel.pos
    fin = _isfine(hier, l) && sel.ps.comp && p1 === :px && haskey(sel.st.host, :cx)       # fine level: the double-float position (px + cx)
    _ps_pass!(sel.ps, sel.st, fin ? [p1, p2, p3, sel.mass, :cx, :cy, :cz] : [p1, p2, p3, sel.mass], Symbol[]; tag = :ps_deposit, fresh = binned) do t, r, k
        _dm_deposit_views!(hier, l, t[p1], t[p2], t[p3], t[sel.mass]; lo = fin ? (t[:cx], t[:cy], t[:cz]) : (nothing, nothing, nothing))
    end
    _dm_fold!(hier, l)
    return nothing
end

"""
    _ps_deposit_levels!(hier, ls, sels)

P20: the deposits of several lean static selections (frozen positions `fx, fy, fz`, virtual masses `selm_l`) in ONE pass over the main
store: the classes are loaded once (≈ 14 B/particle) instead of once per level.  The same kernels per level as `_ps_deposit_level!`, tile by tile.
"""
function _ps_deposit_levels!(hier::AMRHierarchy, ls::Vector{Int}, sels)
    ps = sels[1].ps
    for l in ls; _dm_prepare!(hier, l); end
    loads = unique(vcat([:fx, :fy, :fz], Symbol[s.mass for s in sels]))
    _ps_pass!(ps, ps.main, loads, Symbol[]; tag = :ps_deposit_fused) do t, r, k
        for (l, s) in zip(ls, sels)
            _dm_deposit_views!(hier, l, t[:fx], t[:fy], t[:fz], t[s.mass])
        end
    end
    for l in ls; _dm_fold!(hier, l); end
    return nothing
end

# ── the force evaluation with streamed particles (the reference: hybrid_compute_accel!, zoom_hybrid.jl) ─────────────
function _ps_group_points(t, g)
    ns3 = length(g.offx)
    P(k) = parent(t[k])                                  # tile buffers start at index 1: tile-local indices address them
    pos(p, off) = vec(reshape(off, :, 1) .* reshape(g.sc, 1, :) .+ reshape(p[g.idl], 1, :))
    return (px = pos(P(:px), g.offx), py = pos(P(:py), g.offy), pz = pos(P(:pz), g.offz)), vec(repeat(reshape(g.ms, 1, :), ns3, 1))
end

"""
Root part of a force evaluation with streamed particles (the streamed form of `_hz_root_part!`): frame, pass A (the pending ops + Rmax + topgrid / tier deposits + the deposits of the levels
1:min(ldm, lmax_dep)), the streamed-level deposits, shell, hole, lattice hole, the isolated solve.  `lmax_dep` = the highest level that gets a deposit (S3b-2c-2 P1); `log = false`: no entry in Wlog /
xclog / Wqlog.  Returns the context of `_hz_gather_frame!`.
"""
function _hz_root_part_streamed!(hz::HybridZoom, a::Real, ps::PStream; log::Bool = true, lmax_dep::Int = typemax(Int))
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
    if log
        push!(hz.Wlog, (Float64(a), hz.W[1], hz.W[2], hz.W[3])); push!(hz.xclog, (Float64(a), hz.xc[1], hz.xc[2], hz.xc[3]))
        push!(hz.Wqlog, (Float64(a), Wn[1], Wn[2], Wn[3]))
    end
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
    dlev_all = [l for l in 1:min(lmx, hz.ldm, lmax_dep) if !isempty(hier.levels[l + 1].live)]
    for l in dlev_all; _ensure_tables!(hier, l); end
    # ADR-0009 S8: streamed grid levels — the store sorted by chunk (particle_stream_grid.jl); their deposits are grid passes
    sgl = amr ? [l for l in _psg_streamed_levels(hier) if l <= lmx] : Int[]
    gmode = !isempty(sgl)
    (gmode && ps.pb !== nothing) && error("particle bins (set_particle_bins!, S9) are unsupported together with streamed grid levels (S8): call clear_particle_bins!")
    gst = gmode ? _psg_ensure!(ps, ps.main, hier) : nothing
    dlev = [l for l in dlev_all if !_isstreamed(hier.levels[l + 1])]
    dlev_s = [l for l in dlev_all if _isstreamed(hier.levels[l + 1])]
    for l in dlev; _dm_prepare!(hier, l); end
    fill!(hz.rho, 0.0f0)
    top64 = TOPDEP64[]; acc64 = top64 ? _top64_begin!(hz.rho) : nothing
     # P18: Float64-accumulated top-grid deposit (zoom_external.jl)
    for i in eachindex(ps.rhog)
        length(ps.rhog[i]) == N^3 || (ps.rhog[i] = device_zeros(be, Float32, (N^3,)))
        fill!(ps.rhog[i], 0.0f0)
    end
    latc = get(_LATHOLE, hz, nothing)
    accg = top64 ? [_top64_begin!(g) for g in ps.rhog] : nothing
    if latc !== nothing
        # a dynamic (baryon) frame moves the expansion centre to c_b: the ψ = 0 image follows it (as `_lattice_parts`), so the cache is keyed by the shift
        sq = ntuple(c -> Float64(cb[c] * L) / hz.L - 0.5, 3)
        (ps.qdep === nothing || get(_PS_QSHIFT, ps, (0.0, 0.0, 0.0)) != sq) && _ps_qdep!(hz, ps, latc, sq)
    end
    # ── pass A: deferred ops (K2 of the previous step, K1, drift, shift) + Rmax + topgrid / tier / level deposits ──
    L_, S_ = _ps_pend_classes(ps)
    loads = unique(vcat(L_, collect(_PS_X), [ps.massk], (isempty(dlev) && !gmode) ? Symbol[] : [:mass]))
    gmode && fill!(gst.ovf[:cnt], Int32(0))
    c1 = Float32(cb[1]); c2 = Float32(cb[2]); c3 = Float32(cb[3])
    useR = hz.use_ext || !nw
    ntile = cld(ps.main.n, ps.tile)
    pbA = (ps.pb !== nothing && ps.pb.active) ? ps.pb : nothing
    planA = nothing
    if pbA !== nothing
        baseA = unique(vcat(collect(_PS_X), [ps.massk], isempty(dlev) ? Symbol[] : [:mass]))
        loads = unique(vcat(baseA, collect(_PS_V), collect(_PS_A), [:bin], pbA.pending_new ? [:bin2, :mass] : Symbol[], ps.comp ? collect(_PS_C) : Symbol[]))
        S_ = unique(vcat(collect(_PS_V), collect(_PS_X), ps.comp ? collect(_PS_C) : Symbol[], collect(_PS_A)))
        planA = k -> _pb_plan(ps, pbA, k, baseA, false)
    end
    # P20: pass B overwrites the acceleration of EVERY particle before anything reads it again, so the pending ops' write-back of :ax:ay:az
    # (the `:sub` op) is dead (bit-identical; host readers see the raw gather, as after pass B)
    (pbA === nothing && ASTORE_SKIP[]) && (S_ = Symbol[k for k in S_ if !(k in _PS_A)])
    mvA = _ps_moves(ps)
    pdA = (pbA === nothing && !gmode) ? _pd_begin!(hz, ps, mvA) : nothing       # in-pass envelope (particle_diag.jl)
    (pdA !== nothing && ps.comp) && (loads = unique(vcat(loads, collect(_PS_C))))
    finA = ps.comp && any(l -> _isfine(hier, l), dlev)                      # BAM_PLMAX > 21-bit bound: the fine deposits read the low parts
    finA && (loads = unique(vcat(loads, collect(_PS_C))))
    _ps_pass!(ps, ps.main, loads, S_; tag = :ps_passA, plan = planA) do t, r, k
        n = length(r)
        _ta = _tic(be)
        pbA === nothing ? _ps_apply_pending!(ps, t, n) : _pb_tile_apply!(ps, pbA, t, n, k; materialize = false)
        _toc(be, :pa_apply, 0, _ta); _ta = _tic(be)
        pdA === nothing || _pd_tile!(ps, pdA, t, r, k, n)
        _toc(be, :pa_diag, 0, _ta); _ta = _tic(be)
        if useR
            px_, py_, pz_ = t[:px], t[:py], t[:pz]
            _devreduce!(view(ps.tmax, k:k), identity, max, (px_ .- c1) .^ 2 .+ (py_ .- c2) .^ 2 .+ (pz_ .- c3) .^ 2)
        end
        _toc(be, :pa_rmax, 0, _ta); _ta = _tic(be)
        if top64
            _top64_add!(acc64, hz.rho, t[:px], t[:py], t[:pz], t[ps.massk], N, hz.bad; i0 = first(r))
        else
            _cic_top_k!(be)(hz.rho, t[:px], t[:py], t[:pz], t[ps.massk], Float32(N)^3, Int32(N), hz.bad, 1.0f0; ndrange = n)
        end
        _toc(be, :pa_top, 0, _ta); _ta = _tic(be)
        for g in ps.groups[k]
            spt, msub = _ps_group_points(t, g)
            _ps_sub_add!(be, top64, accg, ps.rhog[g.gi], g.gi, spt, msub, N, hz.bad, first(r), length(g.offx))
        end
        _toc(be, :pa_groups, 0, _ta)
        for l in dlev
            _dm_deposit_views!(hier, l, t[:px], t[:py], t[:pz], t[:mass]; lo = (finA && _isfine(hier, l)) ? (t[:cx], t[:cy], t[:cz]) : (nothing, nothing, nothing))
        end
        gmode && _psg_misplace!(ps, gst, t, r)              # S8: the particles the drift moved out of their chunk bucket
    end
    empty!(ps.pend); mvA && _ps_note_moves!(ps)
    pdA === nothing || _pd_end!(ps, pdA)
    if pbA !== nothing && pbA.pending_new
        pbA.init_sums && (R_ = Array(sum(reshape(view(pbA.gpartb, 1:3 * 8 * ntile), 3, 8, ntile); dims = 3)); pbA.S .= reshape(R_, 3, 8); pbA.init_sums = false)
        ps.main.host[:bin], ps.main.host[:bin2] = ps.main.host[:bin2], ps.main.host[:bin]
        copyto!(pbA.tmin, pbA.tmin_new); pbA.pending_new = false
    end
    if gmode
        _psg_misplace_done!(ps, gst, hier)
        if isempty(dlev_s)
        elseif _psg_batch_ok(hier, dlev_s)             # M6: one particle sweep per group of chunks of several levels
            _ts = _tic(be); _stream_deposit_ps_levels!(hier, collect(Int, dlev_s), PSel(ps, ps.main, _PS_X, :mass)); _toc(be, :hz_sdeposit, dlev_s[1], _ts)
        else
            for l in dlev_s
                _ts = _tic(be); _stream_deposit_ps!(hier, l, PSel(ps, ps.main, _PS_X, :mass)); _toc(be, :hz_sdeposit, l, _ts)
            end
        end
    end
    Rev = NaN
    if useR
        _devreduce!(nb_.r2max, identity, max, view(ps.tmax, 1:ntile))
        if !nw
            _hwa!(:hz_rmax, nb_.r2max, 4)
            Rev = sqrt(Float64(Array(nb_.r2max)[1])) + 4 / N
        end
    end
    isfinite(Rbterm) && !nw && (Rev = max(Rev, Rbterm))
    top64 && _top64_finish!(hz.rho, acc64)
    top64 && for i in eachindex(ps.rhog); _top64_finish!(ps.rhog[i], accg[i]); end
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
    return (; dyn, tiers, lat, gh, cb, D, xcq, gf, dq, a = Float64(a), gst, gmode)
end


"""
Gather + frame part with streamed particles (the streamed form of `_hz_gather_frame!`): the streamed-level gather, pass B (gather, tier gather, frame forces, sums, the fused K2 of `gaszoom_step!`), the
pending frame subtraction.
"""
function _hz_gather_frame_streamed!(hz::HybridZoom, ctx, ps::PStream)
    (; dyn, D, xcq, gf, gst, gmode) = ctx
    a = ctx.a
    sp = hz.spec; N = hz.N; L = hz.L; hier = hz.hier; be = hier.be
    amr = hz.amr_levels > 0 && length(hier.levels) > 1
    ntile = cld(ps.main.n, ps.tile)
    nb_ = _hz_bufs(hz)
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
    # S8: the streamed levels gather first (fine → coarse, stamps), pass B the resident ones for the unclaimed particles
    lgs = Int[]; lres = lmax_dm
    if gmode && !fd4
        lgl = [l for l in min(lmax_dm, length(hier.levels) - 1, _plmax_f32(hier)):-1:1 if !isempty(hier.levels[l + 1].live)]
        lgs = [l for l in lgl if _isstreamed(hier.levels[l + 1])]
        if !isempty(lgs)
            lres = minimum(lgs) - 1
            gst.stamp += UInt32(1)
            if _psg_batch_ok(hier, lgs)                 # M6: one particle sweep per group, per particle fine → coarse
                _ts = _tic(be); _stream_gather_ps_levels!(hier, lgs, ps, gst; order, lmax_dm); _toc(be, :hz_sgather, lgs[1], _ts)
            else
                for (i, l) in enumerate(lgs)            # fine → coarse; each first gathers the resident levels finer than itself
                    _ts = _tic(be); _stream_gather_ps!(hier, l, ps, gst; first = i == 1, order, lmax_dm); _toc(be, :hz_sgather, l, _ts)
                end
            end
            loadsB = vcat(loadsB, [:ax, :ay, :az, :gst])
        end
    end
    pbB = (ps.pb !== nothing && ps.pb.active) ? ps.pb : nothing
    planB = nothing; abins = Int[]
    if pbB !== nothing
        sums === :zm && error("particle bins: zero-mean acceleration unsupported")
        n_end = hz.nstep - pbB.n0
        abins = [b for b in 0:pbB.B if n_end % (1 << b) == 0]
        sb = sums === :dyn
        loadsB = unique(vcat(collect(Symbol, loadsB), sb ? [:mass, :bin] : Symbol[], collect(_PS_V), ps.comp ? collect(_PS_C) : Symbol[]))
        sb && for b in abins; view(reshape(pbB.gpartb, 3, 8, :), :, b + 1, :) .= 0.0; end
        planB = k -> begin
            g = n_end % (1 << Int(pbB.tmin[k])) == 0
            pbB.gat[k] = g
            g || return nothing
            pr = pbB.dfacc[k] != 0.0
            return (unique(vcat(collect(_PS_X), pr ? collect(_PS_V) : Symbol[], ((pr || finB) && ps.comp) ? collect(_PS_C) : Symbol[], sb ? [:mass, :bin] : Symbol[])), collect(_PS_A))
        end
    end
    pbq = ps.pb
    want_tau = pbq !== nothing && (!pbq.active || (hz.nstep - pbq.n0) % (1 << pbq.B) == 0) && _pb_choose_B_dl(pbq, pbq.dl) > 0
    (pbq !== nothing && pbB === nothing) && fill!(pbq.gat, true)
    finB = ps.comp && _fine_active(hier) && lmax_dm >= _pfine_l0(hier)         # fine gather levels read the low parts
    finB && (loadsB = unique(vcat(collect(Symbol, loadsB), collect(_PS_C))))
    storesB = want_tau ? vcat(collect(_PS_A), [:tau]) : collect(_PS_A)
    if want_tau && planB !== nothing
        planB0 = planB; planB = k -> (pl = planB0(k); pl === nothing ? nothing : (pl[1], storesB))
    end
    gprev = dyn === nothing ? (0.0f0, 0.0f0, 0.0f0) : (Float32(dyn.g[1] / L), Float32(dyn.g[2] / L), Float32(dyn.g[3] / L))
    le_ = _pb_le(hier)
    # fused K2 (gaszoom_step!): the second half-kick of the step and max|v| ride on this gather pass (the deferred op list would apply the same kernels to the same values in the NEXT pass A / a flush + a vmax pass)
    fk2 = get(_PS_FK2, ps, nothing); fk2 === nothing || delete!(_PS_FK2, ps)
    fuse = fk2 !== nothing && _fuse_k2() && pbB === nothing && sums === :none && !want_tau && planB === nothing
    subg = nothing; vmx = nothing
    if fuse
        loadsB = unique(vcat(collect(Symbol, loadsB), collect(_PS_V))); storesB = unique(vcat(collect(Symbol, storesB), collect(_PS_V)))
        if dyn !== nothing                                # source = :l1: the frame force does not depend on the particle sums -> applied in-tile (was the deferred :sub op)
            g_ = _dyn_external_accel!(hz, dyn, D); dyn.g .= g_
            subg = (Float32(g_[1] / L), Float32(g_[2] / L), Float32(g_[3] / L))
        end
        vmx = device_zeros(be, Float32, (3 * ntile,))
    end
    _ps_pass!(ps, ps.main, loadsB, storesB; tag = :ps_passB, plan = planB) do t, r, k
        n = length(r)
        pbB === nothing || pbB.dfacc[k] == 0.0 || _pb_predict!(ps, t, n, pbB.dfacc[k])
        tp = finB ? (px = t[:px], py = t[:py], pz = t[:pz], cx = t[:cx], cy = t[:cy], cz = t[:cz]) : (px = t[:px], py = t[:py], pz = t[:pz])
        if fd4
            _cic_gather_k!(be)(t[:ax], t[:ay], t[:az], hz.g1, hz.g2, hz.g3, t[:px], t[:py], t[:pz], Int32(N); ndrange = n)
        elseif isempty(lgs)
            gather_accel_particles!(hier, tp, t[:ax], t[:ay], t[:az]; lmax_dm, order)
        else
            gather_accel_particles!(hier, tp, t[:ax], t[:ay], t[:az]; lmax_dm, order, done = _psg_tile_done!(ps, gst, t, r), skip_streamed = true)
        end
        for g in ps.groups[k]
            spt, _ = _ps_group_points(t, g)
            ns3 = length(g.offx); ng_ = length(g.idl)
            asx = similar(t[:ax], ns3 * ng_); asy = similar(t[:ax], ns3 * ng_); asz = similar(t[:ax], ns3 * ng_)
            if fd4
                gather_topgrid_fd4!(asx, asy, asz, spt, hz.φ, hz.N, hz.g1, hz.g2, hz.g3)
            else
                gather_accel_particles!(hier, spt, asx, asy, asz; lmax_dm = amr ? (gmode && gst.soft_in ? hz.amr_levels : min(hz.amr_levels, lres)) : 0)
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
        if fuse
            subg === nothing || (t[:ax] .-= subg[1]; t[:ay] .-= subg[2]; t[:az] .-= subg[3])
            _pkick_k!(be)(t[:vx], t[:vy], t[:vz], t[:ax], t[:ay], t[:az], fk2; ndrange = n)
            for (j, q) in enumerate(_PS_V); _devreduce!(view(vmx, (3 * (k - 1) + j):(3 * (k - 1) + j)), abs, max, t[q]); end
        end
        if want_tau                                                  # ADR-0009 S9: the rebin criterion rides on this pass (period boundary: every tile is gathered)
            plev = device_zeros(be, UInt8, (n,))
            particle_levels!(hier, tp, plev; lmax_dm)
            _pb_lt_k!(be)(t[:tau], plev, t[:ax], t[:ay], t[:az], gprev, le_; ndrange = n)
        end
        if sums === :dyn && pbB !== nothing
            _pb_pass_b_sums!(t, pbB, k, abins)
        elseif sums === :dyn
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
    if fuse
        _PS_VMAX[ps] = (nstep = hz.nstep, a = Float64(a), vm = vmx); _PS_K2DONE[ps] = true
    end
    _toc(be, :hz_gather, 0, _t); _t = _tic(be)
    pbB !== nothing && (pbB.tilesum += count(pbB.gat) / max(length(pbB.gat), 1))
    pbq === nothing || (pbq.tau_ok = want_tau)
    if sums !== :none
        if pbB !== nothing
            G = _pb_pass_b_finish!(pbB, abins, ntile)
        else
            for c in 1:3
                _devreduce!(view(nb_.g3.dev, c:c), identity, +, view(ps.gpart, c:3:3 * ntile))
            end
            issue!(nb_.g3)
            G, _ = fetch!(nb_.g3; site = sums === :dyn ? :hz_dyn_g : :hz_zm)
        end
        if sums === :dyn
            g = [hz.L * G[c] / ps.wsum for c in 1:3]
            dyn.g .= g
            push!(ps.pend, (:sub, (Float32(g[1] / L), Float32(g[2] / L), Float32(g[3] / L))))
        else
            push!(ps.pend, (:sub, (Float32(G[1] / ps.wsum), Float32(G[2] / ps.wsum), Float32(G[3] / ps.wsum))))
        end
    elseif dyn !== nothing && !fuse                       # source = :l1: no particle sum
        g = _dyn_external_accel!(hz, dyn, D)
        dyn.g .= g
        push!(ps.pend, (:sub, (Float32(g[1] / L), Float32(g[2] / L), Float32(g[3] / L))))
    end
    _toc(be, :hz_frameforce, 0, _t)
    hz.acc_valid = true
    return nothing
end

function _hz_accel_streamed!(hz::HybridZoom, a::Real, ps::PStream)
    ctx = _hz_root_part_streamed!(hz, a, ps)
    if hz.amr_levels > 0 && length(hz.hier.levels) > 1
        _hz_level_background!(hz, ctx)
        for l in 1:min(hz.amr_levels, length(hz.hier.levels) - 1)
            _hz_level_solve!(hz, l)
        end
    end
    _hz_gather_frame_streamed!(hz, ctx, ps)
    return nothing
end

"""
    _regrid_all_static(hz) -> Bool

True when EVERY level `regrid!` flags (0 … min(lmax, Lcap) − 1) is a must-refine level, flagged by presence of the FROZEN static selection (tier
refinement set, no live-particle / gas / Jeans criterion): then the flags are a function of the frozen selection and the mesh alone, and a regrid
that changed no block is a fixed point (newlev_delay = 0), so the next regrid is exactly a no-op.
"""
function _regrid_all_static(hz)
    pol = hz.policy; pol === nothing && return false
    get(_TIERREF, hz, nothing) === nothing && return false
    ltop = min(pol.lmax, hz.hier.Lcap) - 1
    return pol.dm_criterion && pol.must_refine_lmax > 0 && ltop < pol.must_refine_lmax && pol.jeans_ncells == 0 && pol.dm_thresh == 0 &&
           pol.newlev_delay == 0 && length(hz.hier.levels) - 1 <= pol.lmax
end

function _hz_step_streamed!(hz::HybridZoom, a_next::Real, ps::PStream)
    a = hz.a; sp = hz.spec
    a_next > a || error("hybrid_step!: a_next must exceed a")
    hz.acc_valid || hybrid_compute_accel!(hz, a)
    be = hz.hier.be
    if hz.policy !== nothing && hz.nstep % hz.regrid_every == 0
        if RGSKIP[] && get(_RGFIX, hz, 0) >= 1 && _regrid_all_static(hz)
            RGSKIPPED[] += 1
        else
            _t = _tic(be)
            _do_regrid!(hz, get(_TIERREF, hz, nothing))
            _RGFIX[hz] = LAST_REGRID_CHANGED[] ? 0 : get(_RGFIX, hz, 0) + 1
            _toc(be, :hz_regrid, 0, _t)
        end
    end
    pb = ps.pb
    pb === nothing || (pb.dl = log(a_next / a); _pb_rebin_maybe!(hz, pb, a, a_next))
    pb === nothing || pb.active && _pb_account!(hz, pb, hz.nstep - pb.n0)
    hz.nstep += 1
    am = sqrt(a * a_next); k = 1.5 * sp.Ωm
    dyn = get(_DYNFRAME, hz, nothing)
    kf1 = k * sp.kick_factor(a, am); df = sp.drift_factor(a, a_next)
    tb = (pb !== nothing && !pb.active) ? nothing : get(_TIMEBINS, hz, nothing)
    if tb === nothing
        push!(ps.pend, (:kick, Float32(kf1)))
    else
        hz.nstep -= 1
        pb !== nothing && pb.pending_new ? push!(ps.pend, (:binkick, _binned_factors!(hz, tb, :K1, a, a_next, am), :new)) :
                                           push!(ps.pend, (:binkick, _binned_factors!(hz, tb, :K1, a, a_next, am)))
        hz.nstep += 1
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
    lpm = min(L, _plmax_f32(hier))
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

