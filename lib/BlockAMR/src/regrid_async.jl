# regrid_async.jl — ADR-0009 S1: the regrid's host table builds on CPU threads, overlapped with the device step.
#
# A HybridZoom regrid (`_do_regrid!`, switch `:asyncregrid`) is in two parts:
#   1. the TOPOLOGY change (criterion flags on the device, want maps, block add/remove, Morton compaction) — unchanged,
#      on the calling thread, at the same point of the step as the reference;
#   2. the per-level host builds that only depend on the new topology: sibling / face / prolongation / restriction job
#      tables, block geometry, the particle block lookup, the MG interior-seed and dm-injection tables and the masked-MG
#      cluster geometry.  These are SPAWNED per dirty level (`Threads.@spawn`) and the step carries on: kick, drift, the
#      topgrid deposit / isolated FFT / Φ_ext launch while the workers build; each level's tables are uploaded (on the
#      compute stream, by the main task — workers never touch the device) the first time the force evaluation reaches
#      that level (`_ensure_tables!`).  Coarse levels are small and needed first; the large fine levels' builds overlap
#      with the coarse levels' solves.
#
# The decision data are unchanged (the reference regrids at the start of step n+1 from the positions at the end of step
# n, and so does this), so the topology and every table are the same: the result is bit-identical.  One reference
# operation is dropped: the regrid-time φ ghost refresh of the dirty levels.  Under HybridZoom's `init = :parent` level
# solves every value it writes is overwritten before it is read (the force evaluation refreshes the shell from the
# parent's current φ, the solve re-seeds the interior from the parent, and the masked MG takes its Dirichlet ring only
# from union-exterior ghosts), which the equivalence test checks.  Gas (W-cycle) regrids keep the synchronous path.
#
# Thread safety: workers only READ the host topology (meta, live, tilemap, byorigin of the level and its parent); the
# main task does not mutate topology until the next regrid, which first waits for every pending build.

const _TABKEYS = (:sib, :sibf, :pro, :res, :gi0, :gfr, :pkey, :pslot, :proint, :dminj, :mgd, :mgd_host, :mg2, :covmask, :mgbk, :bsmg, :bsmg_host)

"Host part of `sync_block_geometry!` (per-slot integer topgrid cell + fraction)."
function _block_geometry_host(lev)
    hi0 = zeros(Int32, 3 * lev.cap)
    hfr = zeros(Float32, 3 * lev.cap)
    l = lev.l
    for s in lev.live
        m = lev.meta[s]
        for d in 1:3
            hi0[3(Int(s)-1)+d] = Int32(m.origin[d] >> l)
            hfr[3(Int(s)-1)+d] = Float32((m.origin[d] & ((UInt128(1) << l) - 1)) / exp2(l))
        end
    end
    return hi0, hfr
end

"Host part of `build_block_lookup!` (sorted packed lattice keys + slots)."
function _block_lookup_host(hier, l::Int)
    lev = hier.levels[l + 1]
    nlat = ntuple(d -> (UInt128(hier.nbase[d]) << l) ÷ UInt128(hier.B), 3)
    all(n -> n <= UInt128(1) << 21, nlat) ||
        error("level $l block lattice exceeds the 21-bit particle-lookup key")
    keys_ = Vector{Int64}(undef, length(lev.live))
    slots = Vector{Int32}(undef, length(lev.live))
    for (i, s) in enumerate(lev.live)
        m = lev.meta[s]
        k = ntuple(d -> Int64(m.origin[d] ÷ UInt128(hier.B)), 3)
        keys_[i] = k[1] | (k[2] << 21) | (k[3] << 42)
        slots[i] = s
    end
    p = sortperm(keys_)
    return keys_[p], slots[p]
end

# one task per independent build (the large fine levels' sibling / prolongation / MG-cluster builds are each ~0.3 s at
# 20k blocks; a single task per level left the level-4 build exposed in the N1 benchmark)
_nothing_task() = (t = Task(() -> nothing); schedule(t); t)
const _TBUILD = Tuple{Symbol,Int,Float64,Float64}[]      # (table, level, start, end) of the host builds when BAM_RGPROF is set
const _TBUILD_LOCK = ReentrantLock()
function _host_tables(hier, lev, plev, l::Int, cache::Bool, lmaxp::Int)
    prof = haskey(ENV, "BAM_RGPROF")
    function sp(f, name::Symbol = :t)
        prof || return Threads.@spawn f()
        return Threads.@spawn begin
            t0 = time(); r = f(); t1 = time()
            lock(() -> push!(_TBUILD, (name, l, t0, t1)), _TBUILD_LOCK)
            r
        end
    end
    pl = _poolless(lev)                                   # ADR-0009 S8: chunk tables only (stream_level! builds them)
    sib = pl ? _nothing_task() : sp(() -> build_sibling_jobs(lev), :sib)
    sibf = pl ? _nothing_task() : sp(() -> build_sibling_face_jobs(lev), :sibf)
    geom = sp(() -> _block_geometry_host(lev), :geom)
    hasp = plev !== nothing && !pl
    pro = hasp ? sp(() -> build_prolong_jobs(lev, plev), :pro) : _nothing_task()
    res = hasp ? sp(() -> build_restrict_jobs(lev, plev), :res) : _nothing_task()
    proint = (hasp && cache) ? sp(() -> build_prolong_jobs(lev, plev; interior = true), :proint) : _nothing_task()
    dminj = (hasp && cache) ? sp(() -> _dminj_host(lev), :dminj) : _nothing_task()
    pk = (l <= lmaxp && !isempty(lev.live) && !pl) ? sp(() -> _block_lookup_host(hier, l), :pk) : _nothing_task()
    sparse = mgsolver() === :sparse
    mgd = (l >= 1 && !isempty(lev.live) && !sparse) ? sp(() -> _mgd_clusters_host(lev), :mgd) : _nothing_task()
    bsmg = (l >= 1 && !isempty(lev.live) && sparse && !pl) ? sp(() -> _bsmg_host(lev), :bsmg) : _nothing_task()
    return (; sib, sibf, geom, pro, res, proint, dminj, pk, mgd, bsmg)
end

"Replace `build_level_tables!(hier, l)` by a spawned host build (installed later by `_ensure_tables!`)."
function _defer_level_tables!(hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]
    old = get(lev.tabs, :_pending, nothing)
    old === nothing || (foreach(wait, values(old)); delete!(lev.tabs, :_pending))     # superseded (topology changed again)
    _bump_topo_epoch!(lev)
    for k in _TABKEYS
        delete!(lev.tabs, k)
    end
    l >= 1 && delete!(hier.levels[l].tabs, :covmask)
    plev = l >= 1 ? hier.levels[l] : nothing
    cache = overlap(:cache); lmaxp = particle_lmax(hier)
    lev.tabs[:_pending] = _host_tables(hier, lev, plev, l, cache, lmaxp)
    return nothing
end

"True when level `l` has a pending asynchronous table build."
tables_pending(hier::AMRHierarchy, l::Int) = l + 1 <= length(hier.levels) && haskey(hier.levels[l + 1].tabs, :_pending)

"Install level `l`'s asynchronously built tables (waits for the worker if it is not done).  No-op when none pending."
function _ensure_tables!(hier::AMRHierarchy, l::Int)
    l + 1 <= length(hier.levels) || return nothing
    lev = hier.levels[l + 1]
    t = get(lev.tabs, :_pending, nothing)
    t === nothing && return nothing
    _t = _tic(lev.be)
    r = map(fetch, t)                    # CPU-thread waits, not device waits
    delete!(lev.tabs, :_pending)
    be = lev.be
    r.sib === nothing || (lev.tabs[:sib]  = to_device_table(be, r.sib))
    r.sibf === nothing || (lev.tabs[:sibf] = to_device_table(be, r.sibf))
    lev.tabs[:gi0] = to_device(be, r.geom[1], Int32)
    lev.tabs[:gfr] = to_device(be, r.geom[2], Float32)
    if r.pro !== nothing
        lev.tabs[:pro] = to_device_table(be, r.pro)
        lev.tabs[:res] = to_device_table(be, r.res)
    end
    r.proint === nothing || (lev.tabs[:proint] = to_device_table(be, r.proint))
    r.dminj === nothing || (lev.tabs[:dminj] = (to_device(be, r.dminj[1], Int32), to_device(be, r.dminj[2], Int32)))
    if r.pk !== nothing
        lev.tabs[:pkey] = to_device(be, r.pk[1], Int64)
        lev.tabs[:pslot] = to_device(be, r.pk[2], Int32)
    end
    r.mgd === nothing || (lev.tabs[:mgd_host] = r.mgd)
    r.bsmg === nothing || (lev.tabs[:bsmg_host] = r.bsmg)
    _toc(lev.be, :rg_await, l, _t)
    return nothing
end

"Install every pending asynchronous table build of `hier` (coarse → fine)."
function _ensure_all_tables!(hier::AMRHierarchy)
    for l in 0:length(hier.levels)-1
        _ensure_tables!(hier, l)
    end
    return nothing
end
