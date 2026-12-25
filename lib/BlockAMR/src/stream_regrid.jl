# stream_regrid.jl — ADR-0009 S7: dynamic topology on streamed levels (regrid without `stream_unconfigure!`).
#
# `regrid!` runs with streamed levels in place:
#   1. the criterion flags of a streamed level are computed chunk by chunk (`_stream_criterion!`): pass 1 flags each
#      chunk and exports the flag rectangles its neighbours' ghosts need into a device face buffer, pass 2 recomputes
#      the flags, imports the cross-chunk ghosts, dilates and reduces to the 8 octant bits per block — the reference's
#      sibling copy + dilation + octant reduction, chunk-local;
#   2. the topology change (rebuild, Morton compaction, the table build) treats a streamed level as POOL-LESS: only
#      metadata, registries and scales move (the `:st_regrid` mark);
#   3. every streamed level whose topology or parent changed is RE-STREAMED coarse → fine (`_st_restream!`): the
#      pinned host pools are migrated by block origin (survivors keep their data, block by block, on CPU threads), the
#      new blocks are prolonged from the parent exactly as `_rebuild_level!` does (resident parent, or a window of the
#      re-streamed parent), and the chunk machinery is rebuilt (`stream_level!(…; host_in)`, host table builds threaded);
#   4. a resident level under a streamed parent gets its new blocks' data after the parent's re-stream (window).

# ── M7: topology-keyed cache of the static sub-store deposits ─────────────────────────────────────────────────────────────
# The must-refine levels' DM criterion deposits a FROZEN static selection (a sub-store whose positions and masses never change,
# `_ps_trigger_deposits!`) into the streamed level: a function of the level's mesh alone, ~156 GB of PCIe per step at L29.  Its
# host dm (the Int64 deposit makes it order independent, so the cached array is the very array a fresh deposit would produce) is
# kept per (level, sub-store, classes) and put back by a memcpy while the mesh (epoch, block set, chunk layout) is unchanged.
const _STATIC_DM = IdDict{Any,Dict{Any,Any}}()
const _STATIC_DM_REF = Ref{Union{Nothing,Bool}}(nothing)
_static_dm_on() = (v = _STATIC_DM_REF[]; v === nothing ? get(ENV, "BAM_STATIC_DMCACHE", "1") == "1" : v)
const _STATIC_DM_STATS = Dict{Symbol,Int}(:hit => 0, :miss => 0)
function _static_dm_deposit!(hier::AMRHierarchy, l::Int, dparts, dmcode)
    lev = hier.levels[l + 1]
    ok = _static_dm_on() && _depint_on() && dparts isa PSel && dparts.st !== dparts.ps.main && _isstreamed(lev)
    if !ok
        deposit_particles_level!(hier, l, dparts; mass_code = dmcode)
        return nothing
    end
    ss = _stream(lev); cache = get!(() -> Dict{Any,Any}(), _STATIC_DM, hier)
    key = (l, objectid(dparts.st), dparts.pos, dparts.mass, dmcode)
    topo = (_topo_epoch(lev), length(lev.live), ss.cb, ss.shared[:pack]::Bool, hash(Origin[lev.meta[s].origin for s in lev.live]))
    e = get(cache, key, nothing)
    if e !== nothing && e.topo == topo && length(e.dm) == length(ss.host[:dm])
        _psg_tcopy!(ss.host[:dm], e.dm)
        _STATIC_DM_STATS[:hit] += 1
        return nothing
    end
    deposit_particles_level!(hier, l, dparts; mass_code = dmcode)
    _st_sync!(ss.eng)
    cache[key] = (; topo, dm = _psg_tcopy!(Vector{Float32}(undef, length(ss.host[:dm])), ss.host[:dm]))
    _STATIC_DM_STATS[:miss] += 1
    return nothing
end

# ── 1. chunk-wise criterion flags ─────────────────────────────────────────────────────────────────────────────────────
function _stream_criterion!(hier::AMRHierarchy, l::Int, pol; parts = nothing, mass_code = 0.0, jeans_coef = 0.0,
                            jeans_efix = 0.0, static_parts = nothing, static_mass_code = 0.0, violations = nothing, predone::Bool = false, gas_off::Bool = false)
    lev = hier.levels[l + 1]; ss = _stream(lev); be = lev.be
    is_mustref = pol.dm_criterion && pol.must_refine_lmax > 0 && l < pol.must_refine_lmax
    sp = static_parts isa Function ? static_parts(l) : static_parts
    sm = static_mass_code isa Function ? static_mass_code(l) : static_mass_code
    dparts = (is_mustref && sp !== nothing) ? sp : parts
    dmcode = (is_mustref && sp !== nothing) ? sm : mass_code
    usedm = pol.dm_criterion && dparts !== nothing && l <= _plmax_default(hier)
    additive = usedm && pol.dm_thresh > 0
    if usedm
        predone || _static_dm_deposit!(hier, l, dparts, dmcode)      # predone (M6): the batched sweep of `_ps_trigger_deposits!` already filled the host dm
        dmmul = 1.0f0
        thr = is_mustref ? Float32(pol.must_refine_thr) : (pol.dm_pmass > 0 && !additive) ? Float32(pol.dm_pmass * 8.0^l) : Float32((additive ? pol.dm_thresh : pol.dthresh) * 8.0^l * dm_mass_factor(pol, l))
        gthr = additive ? Float32(pol.dthresh * pol.lfac^l) : Inf32
        tthr = (is_mustref || additive || pol.dm_pmass_in <= 0) ? nothing : _nrefp_block_thr(hier, l, pol.dm_pmass_in * 8.0^l, thr)      # halo-local NREFP (off unless set_nrefp_region!)
    else
        tthr = nothing
        dmmul = 0.0f0; thr = Inf32; gthr = gas_off ? Inf32 : _gas_density_thr(pol, l, dparts)      # (M21 S2: the resident `_criterion_flags` honours gas_off (M20); the streamed path did not: a rebuild without particles flagged every cell above dthresh*lfac^l)
    end
    usejeans = pol.jeans_ncells > 0 && jeans_coef > 0 && !ss.gravity_only
    jcoef = usejeans ? Float32(jeans_coef) : 0.0f0
    jdx2 = usejeans ? Float32((pol.jeans_ncells * level_dx(hier, l))^2) : 0.0f0
    jmask = usejeans ? _jeans_block_mask(hier, l) : nothing      # set_jeans_region!: per-slot enable (compacted level: slot = position)
    jfloor, jef, jfloor2 = _jeans_terms(pol, jeans_efix)
    nb = ss.nb; B = lev.B; nslot = ss.shared[:nslot]::Int          # nb live blocks (rank space: octants), nslot host slots (slot space: counts)
    cnt_g = device_zeros(be, Int32, (nslot,)); oct_g = device_zeros(be, UInt8, (8 * nb,))
    fbF = ss.fbx === nothing ? device_zeros(be, UInt8, (max(ss.nx, 1),)) : _st_hfb_new!(ss, UInt8, :flag)
    loads = Symbol[]
    ss.gravity_only || push!(loads, :D)
    usedm && push!(loads, :dm)
    usejeans && push!(loads, :Ge)
    function flags!(ch, cl)
        F = device_zeros(cl.be, UInt8, (ch.n * cl.stride,)); cnt = device_zeros(cl.be, Int32, (ch.n,))
        dmarr = usedm ? cl.dm : cl.D
        gearr = usejeans ? cl.Ge : cl.D; escarr = usejeans ? cl.Gsc : cl.Dsc
        _flag_k!(cl.be)(F, cnt, cl.D, dmarr, cl.live_d, cl.Dsc, gearr, escarr, thr, gthr, dmmul, Float32(pol.dm_gas_weight), jcoef, jdx2, jfloor,
                        jef, jfloor2, usejeans ? view(jmask, ch.s0:ch.s1) : device_ones(cl.be, UInt8, (ch.n,)),
                        tthr === nothing ? device_ones(cl.be, Float32, (1,)) : view(tthr, ch.s0:ch.s1), Int32(tthr === nothing ? 0 : 1), Int32(B), Int32(cl.ng), Int32(cl.nd),
                        Int32(cl.stride); ndrange = ch.nl * B^3)
        return F, cnt
    end
    # gaszoom-stream G3: `violations = (cm, om, octpat)` turns this into the regrid TRIGGER check — the number of flagged LEAF cells whose
    # child block the regrid would keep (`_flag_violations`: F ≠ 0 & not covered by the child level & refinable octant), counted per chunk
    # on the device; pass 2 (ghost import, dilation, octants) is skipped.
    vcnt = violations === nothing ? nothing : device_zeros(be, Float32, (length(ss.chunks),))
    _st_pass!(ss, loads, Symbol[]; tag = :st_flag1) do ch, cl
        F, cnt = flags!(ch, cl)
        copyto!(view(cnt_g, ch.s0:ch.s1), cnt)
        if violations === nothing
            _sx_export!(cl.be, fbF, F, ch.xexp, cl.nd, cl.stride)
        else
            cm, om, octpat = violations
            cms = cm isa Function ? cm(ch, cl) : view(cm, ((ch.s0 - 1) * cl.stride + 1):(ch.s1 * cl.stride))      # M13: a chunk-wise provider (no level-wide mask)
            Oc = view(om, :, ch.s0:ch.s1)[octpat, :]
            _devreduce!(view(vcnt, ch.c:ch.c), (f, c, o) -> (f != 0x00 && c == 0x00 && o != 0x00) ? 1.0f0 : 0.0f0, +,
                        view(F, 1:(ch.n * cl.stride)), cms, vec(Oc))
        end
    end
    if violations !== nothing
        _st_sync!(ss.eng)
        return Int(round(sum(Array(vcnt))))
    end
    _st_pass!(ss, loads, Symbol[]; tag = :st_flag2) do ch, cl
        F, _ = flags!(ch, cl)
        _run_copy!(cl.be, _tabt(cl, :sib), F, F, cl.nd, cl.stride)
        _sx_import!(cl.be, F, fbF, ch.ximp, cl.nd, cl.stride)
        G = device_zeros(cl.be, UInt8, (ch.n * cl.stride,))
        _dilate_flags_k!(cl.be)(G, F, cl.live_d, Int32(pol.nbuf), Int32(B), Int32(cl.ng), Int32(cl.nd), Int32(cl.stride);
                                ndrange = ch.nl * B^3)
        _octant_any_k!(cl.be)(view(oct_g, (8 * ch.roff + 1):(8 * (ch.roff + ch.nl))), G, cl.live_d, Int32(B), Int32(cl.ng),
                              Int32(cl.nd), Int32(cl.stride); ndrange = 8 * ch.nl)
    end
    _st_sync!(ss.eng)
    _hwa!(:rg_flagcount, cnt_g, 4 * nb)
    hc = Array(cnt_g); ho = Array(oct_g)
    cnt = zeros(Int32, lev.cap); cnt[1:nslot] .= hc
    bits = zeros(UInt8, nb)
    for bi in 1:nb, oo in 0:7
        ho[8 * (bi - 1) + oo + 1] != 0 && (bits[bi] |= UInt8(1) << oo)
    end
    return cnt, (Origin[lev.meta[s].origin for s in lev.live], bits)
end

# ── 3. re-stream a level after its topology (or its parent's) changed ─────────────────────────────────────────────────
_st_copy_block!(dst, i, src, j, bs) = (copyto!(dst, (i - 1) * bs + 1, src, (j - 1) * bs + 1, bs); nothing)
# block j of an unpacked (frame) store → packed actives of block i, and the reverse
function _st_frame2pk!(dst, i, src, j, B, ng, nd, stride)
    o = (j - 1) * stride; p = (i - 1) * B^3
    @inbounds for k in 0:B-1, jj in 0:B-1, ii in 0:B-1
        dst[p + (k * B + jj) * B + ii + 1] = src[o + ((k + ng) * nd + (jj + ng)) * nd + ii + ng + 1]
    end
end
function _st_pk2frame!(dst, i, src, j, B, ng, nd, stride)
    o = (i - 1) * stride; p = (j - 1) * B^3
    @inbounds for k in 0:B-1, jj in 0:B-1, ii in 0:B-1
        dst[o + ((k + ng) * nd + (jj + ng)) * nd + ii + ng + 1] = src[p + (k * B + jj) * B + ii + 1]
    end
end

"Counters of `_st_restream!`: levels whose host stores were kept (:reuse) vs migrated block by block (:migrate)."
# ── 0. stream-born levels (M7) ────────────────────────────────────────────────────────────────────────────────────────
# A level the regrid creates (or grows) that the residency policy puts on the host is built POOL-LESS from the start
# (`defer_level!` for an empty level, `_drop_pools!` after a host copy for a small resident one that outgrows the budget): the
# topology change then runs exactly as for a streamed level (`:st_regrid`), and `_st_restream!` creates the pinned host pools
# (migrating the old blocks by origin, prolonging the new ones from the parent) and the chunk machinery.  No dense device
# pool is ever allocated for it.
"Resident set size of this process [GiB] (Linux)."
_rss_gib() = try parse(Int, split(read("/proc/self/statm", String))[2]) * 4096 / 2.0^30 catch; NaN end
_stlog() = get(ENV, "GAS_STREAMLOG", "0") == "1"
"The `ss_old` stand-in of a stream-born / migrated level: the chunking parameters and (migration) the host copy of the old pools."
struct StBorn
    cb::Int
    K::Int
    plan::Any
    gravity_only::Bool
    host::Dict{Symbol,Any}
end
mutable struct StreamBornCfg
    budget::Float64            # device bytes the RESIDENT levels' pools may total (a level that would exceed it is born streamed)
    chunk_blocks::Int
    K::Int
    forced::Set{Int}           # levels that are always streamed when (re)built (the planner's levels)
    stats::Dict{Symbol,Int}
    lr::Int                    # S4 R1/R2: > 0 = residency BY SUFFIX: levels 1..lr-1 streamed, lr..finest resident; only level lr may move to the host.  0 = off (rules of M7)
    pending::Bool              # suffix mode: a finer resident level outgrew the budget; level lr moves at its own next rebuild or at the next root-step start
end
const STREAM_BORN = Ref{Union{Nothing,StreamBornCfg}}(nothing)
"""
    set_stream_born!(; budget, chunk_blocks, K = 3, forced = Int[])

Enable stream-born levels for `regrid!` (memory mode `:stream`): a level that gets its first blocks, or whose rebuild would push the
resident pools past `budget` bytes, is built pool-less and streamed instead of allocating a dense device pool.  `forced` levels are
always streamed.  `clear_stream_born!()` disables it.
"""
set_stream_born!(; budget::Real, chunk_blocks::Int, K::Int = 3, forced = Int[], lr::Integer = 0) =
    (STREAM_BORN[] = StreamBornCfg(Float64(budget), chunk_blocks, K, Set{Int}(forced), Dict{Symbol,Int}(:born => 0, :migrated => 0), Int(lr), false); nothing)
clear_stream_born!() = (STREAM_BORN[] = nothing; nothing)
"""
    set_subcycle_lmin!(l)

M20: levels `>= l` (the first level that takes more than one substep per root step) are never born / migrated to the host by `_born_wants_stream`; they are resident
so the per-substep growth (`GROWREGRID`, `grow_level!`) can refine them.  `typemax(Int)` (default) = off.
"""
const SUBCYCLE_LMIN = Ref(typemax(Int))
set_subcycle_lmin!(l::Integer) = (SUBCYCLE_LMIN[] = Int(l); nothing)

"Device bytes per slot a level would need resident (gas R+O f16/T pools, species, φ, rhs, dm)."
function _born_slot_bytes(lev::Level)
    T = eltype(lev.D); go = isempty(lev.Do) && !haskey(lev.tabs, :deferred) || get(lev.tabs, :deferred, false) === true
    return ((go ? 1 : 12) * sizeof(T) + lev.nsp * (3 * sizeof(UInt16) + sizeof(Float32)) + 3 * sizeof(Float32)) * lev.stride
end
"Should level `lc` (about to get `nwant` blocks, `nnew` of them new) be built streamed?"
function _born_wants_stream(hier::AMRHierarchy, lc::Int, nwant::Int, nnew::Int)
    cfg = STREAM_BORN[]
    (cfg === nothing || memory_mode() !== :stream || lc < 1 || nnew == 0) && return false
    lc >= SUBCYCLE_LMIN[] && return false                  # M20: subcycling levels stay resident
    hier.scheme in (:ctu, :rk2) || return false
    if lc + 1 > length(hier.levels)                        # a level that does not exist yet
        (lc in cfg.forced) && return true
        cfg.lr > 0 || return nwant * _born_slot_bytes(hier.levels[1]) > cfg.budget
        # suffix mode: count the resident pools too; a new finest level is never moved alone (see below)
        res = sum((level_bytes(lv).total for lv in hier.levels if !(_isstreamed(lv) || haskey(lv.tabs, :deferred))); init = 0.0)
        res + nwant * _born_slot_bytes(hier.levels[1]) > cfg.budget && (cfg.pending = true)
        return false
    end
    lev = hier.levels[lc + 1]
    (_isstreamed(lev) || haskey(lev.tabs, :st_regrid)) && return false
    # an existing level with streamed children cannot be migrated (parents are configured before children)
    !isempty(lev.live) && lc + 2 <= length(hier.levels) && _isstreamed(hier.levels[lc + 2]) && return false
    lc in cfg.forced && return true
    other = 0.0
    for (il, lv) in enumerate(hier.levels)
        (il == lc + 1 || _isstreamed(lv) || haskey(lv.tabs, :deferred)) && continue
        other += level_bytes(lv).total
    end
    over = other + nwant * _born_slot_bytes(lev) > cfg.budget
    (cfg.lr > 0 && over) || return over
    # suffix mode: the streamed set stays 1..lr-1, so only the coarsest resident level moves; any other level is built resident now and the move is left to level lr
    lc == cfg.lr || (cfg.pending = true; return false)
    push!(cfg.forced, lc); cfg.lr += 1
    cfg.pending = cfg.lr > _plmax_default(hier)            # past the particle depth nothing may stay resident: the rest follows at the next root-step start
    return true
end

"""
    stream_suffix_demote!(hier, lr_new) -> Vector{Int}

S4 R2: move the resident levels `lr..lr_new-1` to the host, coarsest first (a streamed level needs a streamed or level-0 parent), at a root-step start (all levels synchronous).  Suffix mode only.
The state of the cells is unchanged.  Returns the levels moved.
"""
function stream_suffix_demote!(hier::AMRHierarchy, lr_new::Int)
    cfg = STREAM_BORN[]
    (cfg !== nothing && cfg.lr > 0) || error("stream_suffix_demote!: residency by suffix is not on (set_stream_born!(; lr))")
    lr_new >= cfg.lr || error("stream_suffix_demote!: level \$(lr_new) < the current first resident level \$(cfg.lr); host -> device happens only at a restart")
    moved = Int[]
    _ensure_all_tables!(hier)
    for l in cfg.lr:lr_new-1
        push!(cfg.forced, l)
        (l + 1 <= length(hier.levels) && !isempty(hier.levels[l + 1].live) && !is_streamed(hier, l)) || continue
        stream_level!(hier, l; chunk_blocks = cfg.chunk_blocks, K = cfg.K)
        cfg.stats[:migrated] += 1; push!(moved, l)
    end
    cfg.lr = lr_new; cfg.pending = false
    return moved
end

"""
Make level `lc` pool-less for the coming rebuild (see above); returns the `StBorn` stand-in for `_st_restream!`.
"""
function _born_prepare!(hier::AMRHierarchy, lc::Int)
    cfg = STREAM_BORN[]::StreamBornCfg
    if lc + 1 > length(hier.levels)
        defer_pools(() -> ensure_level!(hier, lc))
    end
    lev = hier.levels[lc + 1]
    host = Dict{Symbol,Any}()
    if isempty(lev.live)
        defer_level!(hier, lc) || error("stream-born: level $lc cannot be made pool-less")
        go = lev.tabs[:deferred]::Bool
        cfg.stats[:born] += 1
    else                                                   # a resident level outgrowing the budget: its pools go to the host
        go = isempty(lev.Do)
        be = lev.be; st = lev.stride; nsl = Int(maximum(lev.live)); n_el = nsl * st; nsp = lev.nsp
        T = eltype(lev.D)
        slimO = _slim_is(lev)
        keys_ = Symbol[_ST_GAS...; :phi; :dm]
        slimO || append!(keys_, _ST_GASO)
        for q in 1:nsp; push!(keys_, _spk(q), _sprk(q)); slimO || push!(keys_, _spok(q)); end
        for k in keys_
            src = _st_arr(lev, k)
            length(src) >= n_el || continue
            h = _st_host_alloc(be, eltype(src), n_el)
            copyto!(h, 1, src, 1, n_el)
            host[k] = h
        end
        _drop_pools!(lev)
        lev.tabs[:deferred] = go
        for k in (:chembuf, :chembufhd, :chembuf32); haskey(lev.tabs, k) && delete!(lev.tabs, k); end
        for k in (:stash, :phi0, 1, 2); st_ = pop!(PFCACHE, (objectid(lev), k), nothing); st_ === nothing || _pf_free!(st_); end
        cfg.stats[:migrated] += 1
    end
    lev.tabs[:st_regrid] = true
    _stlog() && (println("STREAM BORN level $lc: ", isempty(host) ? "born pool-less" : "migrated to the host", " (live blocks before: ", length(lev.live), ") RSS ", round(_rss_gib(); digits = 1), " GiB"); flush(stdout))
    return StBorn(cfg.chunk_blocks, cfg.K, nothing, go, host)
end

"""
M17: a streamed level whose last block was derefined (L28 NREFP run: L18 20 -> 0 blocks at a steady regrid).  There is nothing to re-stream: the
machinery (device slot sets, face buffers, host pools, host metadata, windows) is released and the level becomes an EMPTY POOL-LESS level
(`tabs[:deferred]`, as `defer_level!` leaves it), so a later birth takes the stream-born path (`_born_prepare!`).  Before this the re-stream ran
`stream_level!` on the empty level and died with "the streamed parent level .. stores packed pools" (its parent had just been flipped to a leaf).
"""
function _st_release_empty!(hier::AMRHierarchy, l::Int, ss_old)
    lev = hier.levels[l + 1]; be = lev.be
    _st_sync!(ss_old.eng); KA.synchronize(be)
    get(ss_old.shared, :slotpool, false) === true || for set in ss_old.sets, a in values(set); a isa AbstractArray && finalize(a); end
    for ch in ss_old.chunks
        if ch.hm !== nothing
            _st_free_dev!(ch.cl.tabs[:vb]); continue
        end
        _st_free_dev!((ch.nbr, ch.ximp, ch.xexp, ch.xseed, ch.cfidx, ch.cl.tabs, ch.cl.Dsc, ch.cl.Ssc, ch.cl.Esc, ch.cl.Gsc, ch.cl.live_d)); ch.resident && _st_free_dev!(ch.set)
    end
    ss_old.fbx === nothing || (for a in values(ss_old.fbx.rstage); finalize(a); end)
    _st_free_dev!(ss_old.fb); _st_free_dev!(ss_old.smax)
    for (k, v) in ss_old.shared; (k in (:pss, :lev, :pwin) || (k === :wsets && get(ss_old.shared, :slotpool, false) === true)) || _st_free_dev!(v); end
    for (k, v) in ss_old.host; _st_host_free!(be, v); end
    ss_old.host = Dict{Symbol,Any}()
    if get(ss_old.shared, :gmode, false)::Bool
        for (k, v) in ss_old.shared[:hostg]; _st_host_free!(be, v); end
        ss_old.shared[:hostg] = Dict{Symbol,Any}()
    end
    for ch in ss_old.chunks; ch.hm === nothing || _st_host_free_tree!(be, collect(values(ch.hm.blobs))); end
    for v in values(ss_old.fb), x in (v isa Vector ? v : [v]); x isa HostFB && _st_host_free!(be, x.host); end
    let c = pop!(ss_old.shared, :childcf, nothing); c === nothing || _st_cf_free!(be, c); end
    for k in (:pfstash, :pfphi0, :pfring, :r0h, :xh)
        v = pop!(ss_old.shared, k, nothing); v === nothing || _st_host_free_tree!(be, v)
    end
    for k in (:stream, :st_regrid, :bsmg, :seg, :st_compacted, :pkey, :pslot, :sib, :sibf, :pro, :proint, :res, :gi0, :gfr, :gfl, :mgd, :mgd_host, :mgbk, :dminj, :bsmg_host, :sibphi, :covmask)
        delete!(lev.tabs, k)
    end
    lev.tabs[:deferred] = ss_old.gravity_only; lev.tabs[:st_released] = true      # M21: a later birth that is NOT streamed must get pools (`_st_revive_resident!`)
    gc_site!("st_release_empty", false)
    _stlog() && (println("RESTREAM L$l: level emptied, streamed machinery released (empty pool-less level)"); flush(stdout))
    return nothing
end

"""
M21: a level emptied by `_st_release_empty!` is pool-less.  When it gets blocks again and that birth is not streamed (`_born_wants_stream` false), no `stream_level!` follows
that would create its data: before this fix the rebuild then prolonged into zero-length pools (out-of-bounds writes under `@inbounds`).  Reset it in place to a new level
(the state in which `ensure_level!` creates one), so that the birth is identical to a first birth.  Gravity-only levels keep the old behaviour outside
`evolve` (HybridZoom calls `stream_level!` itself).
"""
const ST_REVIVED = Ref(0)
function _st_revive_resident!(hier::AMRHierarchy, l::Int, evolve::Bool)
    lev = hier.levels[l + 1]
    (haskey(lev.tabs, :st_released) && haskey(lev.tabs, :deferred) && isempty(lev.live) && isempty(lev.phi)) || return false
    (_isstreamed(lev) || haskey(lev.tabs, :st_regrid) || _DEFER_POOLS[]) && return false
    go = lev.tabs[:deferred]::Bool
    (go && !evolve) && return false
    new = Level(; l, B = lev.B, ng = lev.ng, nbase = hier.nbase, be = lev.be, T = eltype(lev.D), nsp = lev.nsp, cap0 = 8, gravity_only = go)
    for k in (:stash, :phi0, 1, 2); st = pop!(PFCACHE, (objectid(lev), k), nothing); st === nothing || _pf_free!(st); end
    for f in fieldnames(typeof(lev)); setfield!(lev, f, getfield(new, f)); end
    if _slim_is(lev)                                       # the shared O twins must follow `lev`, not the temporary object
        so = _SHARED_O[lev.be]
        filter!(w -> w.value !== new && w.value !== lev, so.levs); push!(so.levs, WeakRef(lev))
    end
    ST_REVIVED[] += 1
    return true
end

const _ST_RESTREAM = Dict{Symbol,Int}(:reuse => 0, :migrate => 0)
"""
    _st_restream!(hier, l, oldmap, params)

Rebuild the streamed level `l` for its new topology: migrate the pinned host pools by block origin (`oldmap`: origin →
old slot of the pre-regrid store), prolong the new blocks from the parent, and rebuild the chunk machinery.
"""
function _st_restream!(hier::AMRHierarchy, l::Int, ss_old, oldmap::Dict{Origin,Int32}; own::Bool = true, pchanged::Bool = true, keepreg::Bool = false, evolve::Bool = false)
    lev = hier.levels[l + 1]; be = lev.be; plev = hier.levels[l]
    _tr = _tic(be); _t0r = time(); _tq = _t0r; _stlog() && (println("RESTREAM L$l start: ", length(lev.live), " blocks, RSS ", round(_rss_gib(); digits = 1), " GiB"); flush(stdout))
    born = ss_old isa StBorn                     # M7: a level born (or migrated from the device) pool-less: no old machinery to free
    (!born && isempty(lev.live)) && return _st_release_empty!(hier, l, ss_old)      # M17: every block derefined
    if born
        K = ss_old.K; cb = ss_old.cb; plan = ss_old.plan
    else
        _st_sync!(ss_old.eng)
        nres = count(c -> c.resident, ss_old.chunks)
        nres == 0 || error("re-stream: resident chunks are not supported across a regrid yet")
        K = length(ss_old.sets); cb = ss_old.cb; plan = ss_old.plan
    end
    # M18: the slot-set count and chunk size of a level born with a few blocks (1 chunk -> K = 1, cb = nb) must not stay that small
    # for the life of the level: K = 1 serialises H2D | compute | D2H (CUPTI: 1.1 % of the transfer time hidden)
    let cfg = STREAM_BORN[]
        if cfg !== nothing && get(ENV, "BAM_STREAM_KKEEP", "0") != "1"
            K = max(K, cfg.K); cb = max(cb, cfg.chunk_blocks)
        end
    end
    o_from_r = false
    go0 = born ? ss_old.gravity_only : ss_old.gravity_only
    iplan = _st_incr_plan(hier, l, ss_old, pchanged, go0)            # layout (a) S2: chunks that keep their tables
    keepfb = iplan !== nothing && !isempty(iplan.reuse) && _st_incr_fb_on()
    keepch = iplan === nothing ? Base.IdSet{Any}() : Base.IdSet{Any}(sn.ch for sn in values(iplan.reuse))
    pss = _isstreamed(plev) ? _stream(plev) : nothing
    delete!(lev.tabs, :stream)
    nb = length(lev.live); B = lev.B; ng = lev.ng; nd = lev.nd; st = lev.stride; nsp = lev.nsp
    go = born ? ss_old.gravity_only : ss_old.gravity_only
    haskids = l + 2 <= length(hier.levels) && !isempty(hier.levels[l + 2].live)
    pack = _st_pack_rule(hier, l, go, haskids)
    pk(k) = pack && _st_packed(k)
    pk_old = born ? false : ss_old.shared[:pack]::Bool
    gmode = pack && haskids                                    # M11: packed parent + F ghost-frame pool (`_st_fset` of the NEW child topology)
    gmode_old = !born && (ss_old.shared[:gmode]::Bool)
    fidx, nF = gmode ? _st_fset(hier, l) : (Int32[], 0)
    hostkeys = Symbol[]
    go || append!(hostkeys, _ST_GAS)
    rk2 = hier.scheme === :rk2                                 # gaszoom-stream G1: O is a host store between the two RK2 passes
    ((haskids || rk2) && !go) && append!(hostkeys, _ST_GASO)
    for q in 1:nsp; push!(hostkeys, _spk(q), _sprk(q)); (haskids || rk2) && push!(hostkeys, _spok(q)); end
    push!(hostkeys, :phi, :dm)
    T = eltype(lev.D)
    eltp(k) = k in _ST_GAS || k in _ST_GASO ? T : (startswith(String(k), "spr") ? Float32 : startswith(String(k), "sp") ? UInt16 : Float32)
    seg = get(lev.tabs, :seg, nothing)                         # layout (a) S1: slot space = the segments (holes included); else slot space = 1:nb
    nslot = seg === nothing ? nb : seg_nslot(seg)
    src_of = zeros(Int32, nslot)                               # new slot s ← old slot (0 = new block / hole)
    for s in lev.live; src_of[s] = get(oldmap, lev.meta[s].origin, Int32(0)); end
    news = Int32[s for s in lev.live if src_of[s] == 0]
    host = Dict{Symbol,Any}()
    # gaszoom-stream: a level whose OWN topology did not change (only its parent's did) keeps its slots, so its pinned host stores are kept as they are
    # (no ~GB page-locked allocation + copy per regrid); only the chunk machinery / window tables are rebuilt
    reuse = !born && !own && pk_old == pack && nb == ss_old.nb && nslot == get(ss_old.shared, :nslot, nb) && isempty(news) && all(src_of[s] == s for s in lev.live) &&
            Set(keys(ss_old.host)) == Set(hostkeys) && !(get(lev.tabs, :st_compacted, false) === true) &&
            gmode == gmode_old && (!gmode || fidx == ss_old.shared[:fidx])
    reuse && (host = ss_old.host)
    hostg = Dict{Symbol,Any}()
    _ST_RESTREAM[reuse ? :reuse : :migrate] += 1
    # M12: ONE pass over the keys: the new pool (and its F ghost frames) is built from the old, then the old pool is released at once (unpin + free), so the
    # peak is max(old, new) + one key instead of old + new (the NREFP = 8 regrid cascade hit the host wall at old 466 k + new 1.03 M blocks of one level)
    ofidx = gmode_old ? ss_old.shared[:fidx]::Vector{Int32} : Int32[]
    ohg = (gmode_old && !reuse) ? ss_old.shared[:hostg] : nothing
    gnew = gmode && !reuse
    oldbytes = 0
    # layout (a) S1: a segmented level whose pools keep their format keeps its pinned arrays IN PLACE (survivors never move; only blocks the layout
    # relocated -- split / merge / compaction -- are copied, through a scratch); the arrays grow (copy once, with headroom) only when the layout
    # added segments.  BAM_SEG_FORCE_MIGRATE=1 forces the generic block-by-block migration (test of both paths).
    inplace = seg !== nothing && !born && !reuse && pk_old == pack && Set(keys(ss_old.host)) == Set(hostkeys) &&
              get(ENV, "BAM_SEG_FORCE_MIGRATE", "0") != "1"
    movedS = inplace ? Int[s for s in lev.live if src_of[s] != 0 && src_of[s] != s] : Int[]
    for k in (reuse ? Symbol[] : hostkeys)
        bs = pk(k) ? B^3 : st
        old = get(ss_old.host, k, nothing)      # (born: the migrated device pools, or none)
        h = nothing
        if !inplace
            h = _st_host_alloc(be, eltp(k), nslot * bs)
            seg === nothing || fill!(h, zero(eltp(k)))
            if old !== nothing
                pko = pk_old && _st_packed(k)
                Threads.@threads :static for i in 1:nslot
                    j = src_of[i]
                    j == 0 && continue
                    if pko == pk(k)
                        _st_copy_block!(h, i, old, j, bs)
                    elseif pko                                   # packed → frame (ghosts zero; only dm can change format)
                        _st_pk2frame!(h, i, old, j, B, ng, nd, st)
                    else
                        _st_frame2pk!(h, i, old, j, B, ng, nd, st)
                    end
                end
            end
            host[k] = h
        end
        if gnew && _st_isgk(k)                                 # M11: the F ghost frames: survivors keep theirs (old F or old unpacked frames), the rest start at zero
            hg = _st_host_alloc(be, eltp(k), nF * st)
            if old !== nothing
                Threads.@threads :static for i in 1:nslot
                    r = fidx[i]; j = src_of[i]
                    (r == 0 || j == 0) && continue
                    if ohg !== nothing
                        ro = ofidx[j]; ro != 0 && _st_copy_block!(hg, r, ohg[k], ro, st)
                    elseif !(pk_old && _st_packed(k))
                        _st_copy_block!(hg, r, old, j, st)
                    end
                end
            end
            hostg[k] = hg
        end
        if inplace                                             # (after the ghost-frame rows were copied from the OLD blocks)
            need = nslot * bs
            if length(old) >= need
                h = old
            else
                h = _st_host_alloc(be, eltp(k), ceil(Int, nslot * 1.0625) * bs)
                fill!(h, zero(eltp(k))); copyto!(h, 1, old, 1, length(old))
            end
            if !isempty(movedS)
                tmp = Vector{eltp(k)}(undef, length(movedS) * bs)
                for (a, i) in enumerate(movedS); copyto!(tmp, (a - 1) * bs + 1, old, (Int(src_of[i]) - 1) * bs + 1, bs); end
                for (a, i) in enumerate(movedS); copyto!(h, (i - 1) * bs + 1, tmp, (a - 1) * bs + 1, bs); end
            end
            host[k] = h
            if h !== old; oldbytes += sizeof(old); _st_host_free!(be, old); end
            delete!(ss_old.host, k)
        elseif old !== nothing                                 # the old pool (and its ghost frames) are dead now
            oldbytes += sizeof(old); delete!(ss_old.host, k); _st_host_free!(be, old)
        end
        if ohg !== nothing && haskey(ohg, k)
            og = pop!(ohg, k); oldbytes += sizeof(og); _st_host_free!(be, og)
        end
    end
    if gmode && reuse
        hostg = ss_old.shared[:hostg]
    end
    # the device compaction makes O := R (regrid.jl, compact_level!): the same on the host for a compacted level
    if pop!(lev.tabs, :st_compacted, false) === true
        for (k, ko) in zip(_ST_GAS, _ST_GASO); haskey(host, ko) && copyto!(host[ko], host[k]); end
        for q in 1:nsp; haskey(host, _spok(q)) && copyto!(host[_spok(q)], host[_spk(q)]); end
        o_from_r = true
        if gmode && !reuse
            for (k, ko) in zip(_ST_GAS, _ST_GASO); haskey(hostg, ko) && copyto!(hostg[ko], hostg[k]); end
            for q in 1:nsp; haskey(hostg, _spok(q)) && copyto!(hostg[_spok(q)], hostg[_spk(q)]); end
        end
    end
    _toc(be, :rs_migrate, l, _tr); _tr = _tic(be); _tq = _rgp("  rs_migrate L$l (reuse=$reuse)", _tq)
    _tq = _rgp("  rs_free.0 (pre)", _tq)
    if !born
    # free the old machinery (device slot sets, face buffers, windows) before the new one is allocated.  The old face buffers, chunk tables and chunk Levels
    # were left to the GC: at the first regrid they coexisted with the new ones (a transient of the size of the whole machinery, ~2.5 GiB at C5: the 11 GiB OOM)
    KA.synchronize(be)
    get(ss_old.shared, :slotpool, false) === true || for set in ss_old.sets, a in values(set); a isa AbstractArray && finalize(a); end     # (a shared pool outlives its levels)
    for ch in ss_old.chunks
        ch in keepch && continue                              # S2: a kept chunk's machinery lives on
        if ch.hm !== nothing                                  # W7: the metadata is host-resident (the slot sets' mt_* arrays are freed with the sets)
            _st_free_dev!(ch.cl.tabs[:vb]); continue
        end
        _st_free_dev!((ch.nbr, ch.ximp, ch.xexp, ch.xseed, ch.cfidx, ch.cl.tabs, ch.cl.Dsc, ch.cl.Ssc, ch.cl.Esc, ch.cl.Gsc, ch.cl.live_d)); ch.resident && _st_free_dev!(ch.set)
    end
    ss_old.fbx === nothing || (for a in values(ss_old.fbx.rstage); finalize(a); end)
    _st_free_dev!(ss_old.fb); _st_free_dev!(ss_old.smax)
    for (k, v) in ss_old.shared; (k in (:pss, :lev, :pwin) || (k === :wsets && get(ss_old.shared, :slotpool, false) === true)) || _st_free_dev!(v); end     # (the shared window buffers outlive the level)
    _tq = _rgp("  rs_free.1 (device machinery)", _tq)
    if !reuse                                                 # M12: pools of keys the new level does not have, the old face buffers / host metadata / stashes
        for (k, v) in ss_old.host; oldbytes += sizeof(v); _st_host_free!(be, v); end
        ss_old.host = Dict{Symbol,Any}()
        if get(ss_old.shared, :gmode, false)::Bool
            for (k, v) in ss_old.shared[:hostg]; oldbytes += sizeof(v); _st_host_free!(be, v); end
            ss_old.shared[:hostg] = Dict{Symbol,Any}()
        end
        _tq = _rgp("  rs_free.2a (host pools/ghost pools)", _tq)
        for ch in ss_old.chunks; (ch.hm === nothing || ch in keepch) || _st_host_free_tree!(be, collect(values(ch.hm.blobs))); end
        _tq = _rgp("  rs_free.2b (hm blobs)", _tq)
        keepfb || (for v in values(ss_old.fb), x in (v isa Vector ? v : [v]); x isa HostFB && _st_host_free!(be, x.host); end)
        _tq = _rgp("  rs_free.2c (face buffers)", _tq)
        let c = pop!(ss_old.shared, :childcf, nothing); c === nothing || _st_cf_free!(be, c); end       # M13: pinned per-chunk C/F tables
        _tq = _rgp("  rs_free.2d (childcf)", _tq)
        for k in (:pfstash, :pfphi0, :pfring, :r0h, :xh)            # between steps these are dead scratch: re-made on first use at the new size
            v = pop!(ss_old.shared, k, nothing); v === nothing || _st_host_free_tree!(be, v)
        end
    end
    end
    if born
        for (k, v) in ss_old.host; oldbytes += sizeof(v); _st_host_free!(be, v); end
        empty!(ss_old.host)
    end
    # M7: the old pinned host pools are garbage now; a young-generation collection does not return big promoted arrays, and a regrid that
    # re-streams a dozen levels holds old + new of ALL of them (2 x the host pools: the NREFP = 8 restart peaked past 1.4 TB RSS) -> a full
    # collection when the level is big (~1.4 s: cheap against the page-locked memory it returns)
    # M14: the big pinned pools are released EXPLICITLY above (`_st_host_free!`: unpin + free), so the full collection of the 1.5 TB heap per re-streamed level (193 s at L12) is dead
    # weight: a young-generation collection finalizes the small garbage; `device_reclaim!` runs one full collection per regrid.  BAM_RS_FULLGC=1 restores the per-level full GC.
    reuse || (evolve && !_evolve_fullgc()) || ((oldbytes > 4_000_000_000 && get(ENV, "BAM_RS_FULLGC", "0") == "1") ? gc_site!("st_restream", true) : gc_site!("st_restream", false))
    # new blocks: the prolongation `_rebuild_level!` applies (gas R limited-linear with scales, species, φ) from the parent
    _toc(be, :rs_free, l, _tr); _tr = _tic(be); _tq = _rgp("  rs_free(+gc) L$l", _tq)
    # layout (a) fix: in-place pools keep stale contents in recycled holes; a new block starts from zero in every key the prolongation does not write
    # (sigma-delta residuals spr, dm, the O twins) -- the from-scratch / SEG=0 path allocates new blocks zeroed
    if inplace && !reuse && !isempty(news)
        for k in hostkeys
            h = host[k]; bs = pk(k) ? B^3 : st
            for s in news; fill!(view(h, (s - 1) * bs + 1:s * bs), zero(eltype(h))); end
        end
    end
    isempty(news) || _st_prolong_news!(hier, l, news, host, pk, pss, go, hostg, fidx)
    _toc(be, :rs_prolong, l, _tr); _tr = _tic(be); _tq = _rgp("  rs_prolong L$l ($(length(news)) news)", _tq)
    if o_from_r                   # the news were prolonged into R before the device compaction's O := R
        for (a, s) in enumerate(news), (k, ko) in zip(_ST_GAS, _ST_GASO)
            bs = pk(ko) ? B^3 : st                            # packed O (RK2 leaf) stores the B³ actives only
            haskey(host, ko) && copyto!(host[ko], (s - 1) * bs + 1, host[k], (s - 1) * bs + 1, bs)
            (gmode && haskey(hostg, ko) && fidx[s] != 0) && copyto!(hostg[ko], (fidx[s] - 1) * st + 1, hostg[k], (fidx[s] - 1) * st + 1, st)
        end
        for s in news, q in 1:nsp
            bs = pk(_spok(q)) ? B^3 : st
            haskey(host, _spok(q)) && copyto!(host[_spok(q)], (s - 1) * bs + 1, host[_spk(q)], (s - 1) * bs + 1, bs)
            (gmode && haskey(hostg, _spok(q)) && fidx[s] != 0) && copyto!(hostg[_spok(q)], (fidx[s] - 1) * st + 1, hostg[_spk(q)], (fidx[s] - 1) * st + 1, st)
        end
    end
    if !go
        # M21 S2 `keepreg`: the level's own blocks and its parent are unchanged (only its CHILDREN changed, e.g. a packed parent's ghost-frame set), so the C/F register entries are
        # identical and the register is PARTLY FILLED (the parent's coarse flux captured at the start of this step, or the fine captures of earlier substeps): carry it over
        oreg = keepreg ? (get(lev.tabs, :cfreg, nothing), get(lev.tabs, :cfres, nothing), get(lev.tabs, :cfn, -1)) : nothing
        build_cf_register!(hier, l)
        if oreg !== nothing && oreg[1] !== nothing && oreg[3] == get(lev.tabs, :cfn, 0)
            length(oreg[1]) == length(lev.tabs[:cfreg]) || error("EvolveLevel: the C/F register of the re-streamed level $l changed size although its topology did not")
            copyto!(lev.tabs[:cfreg], oreg[1])
            oreg[2] !== nothing && length(oreg[2]) == length(lev.tabs[:cfres]) && copyto!(lev.tabs[:cfres], oreg[2])
        end
    end
    _tq = _rgp("  rs_build_cf_register L$l", _tq)
    lev.tabs[:deferred] = go                                  # the level's kind (its own pools are zero-length)
    ss = stream_level!(hier, l; chunk_blocks = cb, K, nresident = 0, plan, host_in = host, gin = gmode ? (; hostg, fidx, nF) : nothing,
                      prev = iplan === nothing ? nothing : (; iplan.reuse, iplan.nbuild, iplan.oexpr, oldfb = keepfb ? ss_old.fb : nothing))
    _toc(be, :rs_stream_level, l, _tr); _tq = _rgp("  rs_stream_level(+cf register) L$l", _tq)
    born || for k in (:pfstash, :pfphi0, :pfring, :r0h, :xh)           # pinned scratch of the old level object: lengths are checked at use
        haskey(ss_old.shared, k) && (ss.shared[k] = ss_old.shared[k])
    end
    _stlog() && (println(Libc.strftime("[%H:%M:%S] ", time()), "RESTREAM L$l done: ", round(time() - _t0r; digits = 1), " s, RSS ", round(_rss_gib(); digits = 1), " GiB"); flush(stdout))
    (get(ENV, "BAM_STREAM_INV", "0") == "1" && l == findlast(_isstreamed, hier.levels) - 1) && (stream_inventory(hier); flush(stdout))      # M8
    return ss
end

# M14: the parent classes the news prolongation reads: gas R (not the O twins), species R, φ -- not dm
function _st_prolong_wkeys(pss, go::Bool, nsp::Int)
    get(ENV, "BAM_ST_WINKEYS", "1") == "1" || return nothing
    ks = Symbol[]
    (go || pss.gravity_only) || append!(ks, _ST_GAS)
    for q in 1:nsp; push!(ks, _spk(q)); end
    push!(ks, :phi)
    return ks
end
# the new blocks of a re-streamed level, in batches, prolonged on the device from the parent (resident, or a window of
# the streamed parent) and written into the migrated host pools
function _st_prolong_news!(hier::AMRHierarchy, l::Int, news::Vector{Int32}, host, pk, pss, go::Bool, hostg = nothing, fidx = Int32[])
    lev = hier.levels[l + 1]; plev = hier.levels[l]; be = lev.be
    get(ENV, "BAM_EVAR", "total") == "internal" && error("re-stream: BAM_EVAR=internal is not supported")
    B = lev.B; st = lev.stride; nsp = lev.nsp
    phi_off_ensure!(hier, l)
    pss === nothing || _st_ftrace(pss, "before news of L$l")
    nbat = parse(Int, get(ENV, "BAM_STNEWS_BATCH", "2048"))       # M7: 512 -> 2048 (a stream-born level of ~10^6 blocks is all news: 1450 window set-ups were the cost)
    for i0 in 1:nbat:length(news)
        sl = news[i0:min(i0 + nbat - 1, length(news))]; n = length(sl)
        nl = _st_sublevel(lev, sl)
        P = plev; wb = nothing
        if pss !== nothing
            win = _st_window(nl, plev)
            wb = _st_win_buffers(pss, win.nw, plev)
            wk = _st_prolong_wkeys(pss, go, nsp)
            _st_ord_begin!(pss.eng)
            _st_win_copy!((d, doff, h, hoff, m) -> _st_h2d!(pss.eng, d, doff, h, hoff, m), pss, win, wb, st, B; keys = wk, stg = (pss.eng, 0))
            _st_ord_end!(pss.eng)
            _st_win_unpack!(pss, win, wb; keys = wk)
            P = _st_bind_win!(win.wl, wb, pss)
        end
        tab = to_device_table(be, build_prolong_jobs(nl, P; interior = true))
        dz(TT) = device_zeros(be, TT, (n * st,))
        out = Dict{Symbol,Any}()
        if !go
            for (k, fR, scs) in zip(_ST_GAS, gasfields(P), classes(P))
                fd = dz(eltype(lev.D)); scd = classes(nl)[findfirst(==(k), _ST_GAS)]
                _run_prolong!(be, tab, fd, fR, fR, 0.0f0, lev.nd, st, scd, scs)
                out[k] = fd
            end
        end
        for q in 1:nsp
            fd = dz(UInt16); _run_prolong!(be, tab, fd, P.sp[q], P.sp[q], 0.0f0, lev.nd, st); out[_spk(q)] = fd
        end
        fd = dz(Float32); _phi_seed!(be, tab, fd, P.phi, lev.nd, st, _phi_delta(lev, plev)); out[:phi] = fd
        KA.synchronize(be)
        for (k, d) in out
            hd = Array(d); h = host[k]
            Threads.@threads :static for a in 1:n          # M14: disjoint block ranges (was a serial loop on the main thread)
                s = sl[a]
                if pk(k)
                    _st_frame2pk!(h, s, hd, a, B, lev.ng, lev.nd, st)
                    (hostg !== nothing && haskey(hostg, k) && fidx[s] != 0) && copyto!(hostg[k], (fidx[s] - 1) * st + 1, hd, (a - 1) * st + 1, st)
                else
                    copyto!(h, (s - 1) * st + 1, hd, (a - 1) * st + 1, st)
                end
            end
        end
    end
    return nothing
end

# ── 4. a resident level under a streamed parent: its new blocks prolonged through the (re-streamed) parent's window ──
function _st_resident_news!(hier::AMRHierarchy, lc::Int, origins::Vector{Origin})
    lev = hier.levels[lc + 1]
    news = Int32[get(lev.byorigin, o, Int32(0)) for o in origins]
    filter!(!=(0), news)
    isempty(news) && return nothing
    _st_with_parent!(hier, lc) do
        plev = hier.levels[lc]
        tab = to_device_table(lev.be, build_prolong_jobs(lev, plev; interior = true, only_slots = news))
        for (fd, fR, scd, scs) in zip(gasfields(lev), gasfields(plev), classes(lev), classes(plev))
            isempty(fd) && continue
            _run_prolong!(lev.be, tab, fd, fR, fR, 0.0f0, lev.nd, lev.stride, scd, scs)
        end
        for (sd, sR) in zip(lev.sp, plev.sp)
            _run_prolong!(lev.be, tab, sd, sR, sR, 0.0f0, lev.nd, lev.stride)
        end
        phi_off_ensure!(hier, lc)
        _phi_seed!(lev.be, tab, lev.phi, plev.phi, lev.nd, lev.stride, _phi_delta(lev, plev))
    end
    return nothing
end

# refresh_phi_ghosts! on a streamed level (after a regrid): the ghost shell prolonged from the parent, then the full
# sibling exchange — intra-chunk copies + the cross-chunk import of the neighbours' interiors (face buffer = current φ)
# M14: the φ-ring refresh reads the parent's φ only (`_phi_ring!`); BAM_ST_WINKEYS=0 restores the full window copy
_st_phikeys() = get(ENV, "BAM_ST_WINKEYS", "1") == "1" ? Symbol[:phi] : nothing
const PHI_INCR_STATS = zeros(Int, 2)          # M19: [chunks skipped, chunks total] of the incremental φ refresh
function _stream_refresh_phi!(hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]; ss = _stream(lev)
    l >= 1 || return nothing
    phi_off_ensure!(hier, l)
    proxy = _st_proxy!(ss, hier)
    # M19: only the DIRTY chunks (TOPO / NBR / PAR classes of this regrid's incremental plan): the φ ghosts of a kept chunk are rewritten before any use
    # (layout-a S0 dead-store probe C1, bitwise with FRESH_PGHOST=1); BAM_ST_PHIINCR=0 refreshes every chunk
    pc_ = get(ss.shared, :ph_clean, nothing); sub = nothing
    if pc_ !== nothing && pc_[1] == _INCR_EPOCH[] && length(pc_[2]) == length(ss.chunks) && get(ENV, "BAM_ST_PHIINCR", "1") == "1" && any(pc_[2])
        sub = StChunk[ch for ch in ss.chunks if !pc_[2][ch.c]]
        PHI_INCR_STATS[1] += length(ss.chunks) - length(sub); PHI_INCR_STATS[2] += length(ss.chunks)
    elseif pc_ !== nothing
        PHI_INCR_STATS[2] += length(ss.chunks)
    end
    _st_pass!(ss, Symbol[:phi], Symbol[:phi]; tag = :st_refresh_phi, pwin = true, winkeys = _st_phikeys(), chunks = sub) do ch, cl
        p = proxy.levels[l]; pro = _tabt(cl, :pro)
        _phi_ring!(cl.be, cl.phi, p.phi, pro, cl.nd, cl.stride, _phi_delta(cl, p))
        _run_copy!(cl.be, _tabt(cl, :sib), cl.phi, cl.phi, cl.nd, cl.stride)
        _sx_import!(cl.be, cl.phi, ss.fb[:phi][1], ch.ximp, cl.nd, cl.stride)
    end
    return nothing
end
