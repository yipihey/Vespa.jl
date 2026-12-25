# memory_report.jl — per-root-step memory report computed from the LIVE data structures (array eltypes x lengths; nothing is estimated
# except the Julia-heap metadata objects, flagged "meta~").  Cost: O(levels + chunks + arrays), no device synchronisation.
#
#     live_memory_report(hier, hz = nothing; io = stdout, full = true, step = 0, z = NaN, csv = nothing, pool = nothing) -> NamedTuple
#
# Groups (bytes, host-pinned/heap vs device):
#   hydro   gas R + O twins (D S1 S2 S3 Tau Ge)          species  u16 codes (R, O) + f32 sigma-delta residuals
#   phi     level potential (+ rhs)                      dm       per-level deposit pool
#   frames  ghost-frame pool + index of packed parents   stash    parent-first stash, phi0/ring, parked MG vectors
#   fbuf    face buffers (cross-chunk rectangles)        tabs     chunk/level job tables, host-meta blobs, scales (host+device)
#   mg      block-sparse MG tables + shared work vectors stage    slot sets / windows / shared scratch (device staging)
#   meta~   BlockMeta objects + dict tables of the Julia heap (estimated from counts)
# DM: streamed main store by array, sub-stores, sort/bucket buffers, overflow lists, device tiles; top-grid fields.
# Totals are compared with the process RSS (/proc/self/statm) and the CUDA pool (`pool = (used, cached)` bytes, supplied by the caller).

using Printf

const _MR_GROUPS = (:hydro, :species, :phi, :dm, :frames, :stash, :fbuf, :tabs, :mg, :stage, :meta)
const _MR_BIGSKIP = (:lev, :pss, :slotpool, :childref, :plan, :hier, :cur_ch, :cur_set, :pend)

"(host, device) bytes of `x` (identity-deduplicated through `seen`); virtual (lean-store) vectors count 0."
function _mr_bytes(x, seen::IdDict{Any,Bool})
    x === nothing && return (0, 0)
    tmp = Dict{String,NTuple{2,Int}}()
    _mr_walk!(tmp, x, seen)
    return get(tmp, "x", (0, 0))
end
function _mr_walk!(tmp, x, seen)
    if x isa VirtVec || x isa ZeroVec; return nothing; end
    if x isa AbstractArray && !(x isa Array) && !isbitstype(eltype(x)); return nothing; end
    _inv_walk!(tmp, "x", x, seen)
end
_mr_add(a::NTuple{2,Int}, b::NTuple{2,Int}) = (a[1] + b[1], a[2] + b[2])

_mr_gasgroup(k::Symbol) = k in _ST_GAS || k in _ST_GASO ? :hydro :
                          (s = String(k); startswith(s, "sp") ? :species : k === :phi ? :phi : k === :dm ? :dm : :stage)

"Heap estimate of the per-block host metadata of `lev` (BlockMeta objects, byorigin/tilemap dict tables): counts x object sizes."
function _mr_meta_bytes(lev::Level)
    nm = length(lev.meta); obj = 16 * cld(8 + sizeof(BlockMeta), 16) + 8
    return nm * obj + length(lev.byorigin) * (sizeof(Origin) + 4 + 1) * 3 ÷ 2 + length(lev.tilemap) * 100 + sizeof(Int32) * (length(lev.live) + length(lev.freelist))
end

"Bytes by group of one level: Dict(group => (host, device))."
function _mr_level(lev::Level, seen::IdDict{Any,Bool})
    g = Dict{Symbol,NTuple{2,Int}}(k => (0, 0) for k in _MR_GROUPS)
    add!(k, b) = (g[k] = _mr_add(g[k], b))
    add!(:meta, (_mr_meta_bytes(lev), 0))
    for k in (:D, :S1, :S2, :S3, :Tau, :Ge, :Do, :S1o, :S2o, :S3o, :Tauo, :Geo); add!(:hydro, _mr_bytes(getfield(lev, k), seen)); end
    add!(:species, _mr_bytes((lev.sp, lev.spo, lev.spr), seen))
    add!(:phi, _mr_bytes((lev.phi, lev.rhs), seen)); add!(:dm, _mr_bytes(lev.dm, seen))
    add!(:tabs, _mr_bytes((lev.Dsc, lev.Ssc, lev.Esc, lev.Gsc, lev.live_d, lev.live, lev.freelist), seen))
    for (k, v) in lev.tabs
        k === :stream && continue
        add!(startswith(String(k), "bsmg") ? :mg : :tabs, _mr_bytes(v, seen))
    end
    if _isstreamed(lev)
        ss = _stream(lev)
        for (k, h) in ss.host; add!(_mr_gasgroup(k), _mr_bytes(h, seen)); end
        for (k, h) in get(ss.shared, :hostg, Dict{Symbol,Any}()); add!(:frames, _mr_bytes(h, seen)); end
        add!(:frames, _mr_bytes(get(ss.shared, :fidx, nothing), seen))
        for (k, h) in ss.fb; add!(:fbuf, _mr_bytes(_fb_hostarr(h), seen)); end
        for ch in ss.chunks
            ch.hm === nothing || add!(:tabs, _mr_bytes(collect(values(ch.hm.blobs)), seen))
            cl = ch.cl
            add!(:tabs, _mr_bytes((cl.tabs, cl.Dsc, cl.Ssc, cl.Esc, cl.Gsc, cl.live_d, cl.live, cl.freelist, ch.nbr, ch.ximp, ch.xexp, ch.xseed, ch.cfidx), seen))
            ch.set === nothing || add!(:stage, _mr_bytes(ch.set, seen))
            add!(:meta, (_mr_meta_bytes(cl), 0))
        end
        add!(:stage, _mr_bytes(ss.sets, seen)); add!(:stage, _mr_bytes(ss.smax, seen))
        for (k, v) in ss.shared
            k in _MR_BIGSKIP && continue
            k in (:hostg, :fidx) && continue
            grp = k in (:pfstash, :pfphi0, :pfring, :r0h, :xh) ? :stash : k === :pwin ? :tabs : :stage
            add!(grp, _mr_bytes(v, seen))
        end
    end
    return g
end

"DM / particle accounting: (n, host bytes, device bytes, per-array host bytes Dict, top-grid device bytes)."
function _mr_particles(hz, seen::IdDict{Any,Bool})
    arr = Dict{String,Int}(); h = 0; d = 0; n = 0; ntier0 = 0
    hz === nothing && return (; n, h, d, arr, top = 0, nsub = 0)
    add_h!(k, b) = (arr[k] = get(arr, k, 0) + b; h += b)
    ps = get(_PSTREAM, hz, nothing)
    if ps !== nothing
        n = ps.main.n
        for (k, a) in ps.main.host
            (a isa VirtVec || a isa ZeroVec || !(a isa AbstractArray) || !isbitstype(eltype(a))) && continue
            add_h!("main." * String(k), length(a) * sizeof(eltype(a)))
        end
        nsub = 0
        for (l, st) in ps.subs
            nsub += st.n
            for (k, a) in st.host; (a isa VirtVec || a isa ZeroVec || !(a isa AbstractArray)) && continue; add_h!("sub." * String(k), length(a) * sizeof(eltype(a))); end
        end
        g = _psg(ps)
        if g !== nothing
            for (nm, a) in (("psg.ids", g.ids), ("psg.inv", g.inv), ("psg.okeys", g.okeys), ("psg.bounds", g.bounds))
                a === nothing || add_h!(nm, length(a) * sizeof(eltype(a)))
            end
            for (k, s) in g.sorts; add_h!("psg.cum", length(s.cum) * 8); end
            d += sum(_mr_bytes((g.ovf, g.ovfm, g.cum_d, g.bounds_d, g.cid_d, g.dbuf), seen))
        end
        bk = _PSG_BK[]; bk === nothing || add_h!("psg.bucket_buf", length(bk) * sizeof(eltype(bk)))
        for (st, sp) in _PSG_SPARE; st === ps.main && for (k, a) in sp; add_h!("psg.spare." * String(k), length(a) * sizeof(eltype(a))); end; end
        d += sum(_mr_bytes((ps.bufs, ps.tmax, ps.gpart, ps.qdep, ps.rhog, ps.groups), seen))
        ps.pb === nothing || (d += sum(_mr_bytes(ps.pb, seen)))
    else
        nsub = 0
        n = length(hz.parts.px)
        hh, dd = _mr_bytes((hz.parts, hz.mass, hz.ax, hz.ay, hz.az, hz.fine_idx), seen)
        h += hh; d += dd; arr["resident.particles"] = hh + dd
    end
    top = sum(_mr_bytes((hz.rho, hz.rhos, hz.rhoext, hz.φ, hz.g1, hz.g2, hz.g3, hz.bad), seen))
    return (; n, h, d, arr, top, nsub)
end

_mr_rss_bytes() = try; parse(Int, split(read("/proc/self/statm", String))[2]) * 4096; catch; 0; end
_mr_gb(b) = b / 2.0^30

# module-level device buffers that belong to no level and no particle store: (label, constant).  Walked LAST with the shared `seen`, so an array already
# counted elsewhere is not counted twice.  Only buffer caches are listed (walking hz / store objects here would count virtual vectors).
_mr_caches() = (("parent-first work (PFCACHE)", PFCACHE), ("parent windows", _WINPOOLS), ("ghost buffers", _ST_GBUF), ("signal buffers", _MXBUF), ("hybrid step buffers", _HZBUF),
                ("top-grid f64 deposit", _TOP64BUF), ("top-grid i64 deposit", _I64GRID), ("deposit scratch", _DMI_POOL), ("deposit scratch, active", _DMI_ACTIVE),
                ("HF sweep tiles", _HF_POOL), ("lattice-hole deposit", _PS_QBUF), ("lattice shift", _LATSHIFT), ("lattice hole", _LATHOLE), ("conformal mark", _CONFMARK),
                ("static DM deposits", _STATIC_DM), ("static trigger deposits", _TRIG_STATIC), ("outer LPT gas", _GASLPT), ("outer LPT i64", _GASLPT_I64), ("leaf interior", _LS_INTERIOR))
"Rows (label, host bytes, device bytes) of the caches with at least 1 MiB on the device, largest first, and the totals of all of them."
function _mr_cache_rows(seen::IdDict{Any,Bool})
    rows = Tuple{String,Int,Int}[]; h = 0; d = 0
    for (nm, c) in _mr_caches()
        b = _mr_bytes(collect(Any, values(c)), seen); h += b[1]; d += b[2]
        b[2] >= 2^20 && push!(rows, (nm, b[1], b[2]))
    end
    return (; rows = sort!(rows; by = r -> -r[3]), h, d)
end

"""
    live_memory_report(hier, hz = nothing; io, full, step, z, csv, pool) -> NamedTuple

Prints the memory report (`full = true`: per-level table; false: one summary line) and appends a CSV row (`csv` path).
`pool = (used, cached)` are the CUDA pool bytes (the caller owns the CUDA dependency).  Returns the totals.
"""
function live_memory_report(hier::AMRHierarchy, hz = nothing; io::IO = stdout, full::Bool = true, step::Integer = 0, z::Real = NaN,
                       csv::Union{Nothing,AbstractString} = nothing, pool = nothing)
    seen = IdDict{Any,Bool}()
    tot = Dict{Symbol,NTuple{2,Int}}(k => (0, 0) for k in _MR_GROUPS)
    rows = Any[]; nblk_tot = 0; act_tot = 0; sto_tot = 0
    for (il, lev) in enumerate(hier.levels)
        nb = length(lev.live); nb == 0 && continue
        g = _mr_level(lev, seen)
        act = nb * lev.B^3; sto = nb * lev.nd^3
        nblk_tot += nb; act_tot += act; sto_tot += sto
        for k in _MR_GROUPS; tot[k] = _mr_add(tot[k], g[k]); end
        push!(rows, (; l = il - 1, nb, act, sto, g, streamed = _isstreamed(lev)))
    end
    gi = try; stream_global_inventory(hier.be); catch; (; mg_scratch = 0, shared_scratch = 0, shared_O = 0, slot_pool = 0); end
    tot[:mg] = _mr_add(tot[:mg], (0, gi.mg_scratch)); tot[:stage] = _mr_add(tot[:stage], (0, gi.shared_scratch + gi.shared_O + gi.slot_pool))
    pt = _mr_particles(hz, seen)
    gas_h = sum(v[1] for v in values(tot)); gas_d = sum(v[2] for v in values(tot))
    cr = _mr_cache_rows(seen)                       # device caches outside the levels; the host part stays in "unexplained" (it is small)
    host_acc = gas_h + pt.h; dev_acc = gas_d + pt.d + pt.top + cr.d
    rss = _mr_rss_bytes()
    pool_used = pool === nothing ? 0 : Int(pool[1]); pool_cached = pool === nothing ? 0 : Int(pool[2])
    unx_h = rss - host_acc; unx_d = pool === nothing ? 0 : pool_used - dev_acc
    if full
        @printf(io, "MEMREPORT step %d z=%.4f | blocks %d, active cells %.4g, stored cells %.4g (ghost+pad share %.1f %%)\n", step, z, nblk_tot, Float64(act_tot), Float64(sto_tot), 100 * (1 - act_tot / max(sto_tot, 1)))
        @printf(io, "  %3s %9s %10s | host B per active cell: %6s %6s %6s %5s %6s %6s %6s %6s %6s | dev B/cell %7s | host GiB %8s dev GiB %7s\n",
                "L", "blocks", "cells", "hydro", "spec", "phi", "dm", "frame", "stash", "fbuf", "tabs", "meta~", "(all)", "", "")
        for r in rows
            hb(k) = r.g[k][1] / r.act
            dv = sum(r.g[k][2] for k in _MR_GROUPS) / r.act
            @printf(io, "  %3d %9d %10.3g%s| %27s %6.1f %6.1f %6.1f %5.1f %6.1f %6.1f %6.1f %6.1f %6.1f | %7.1f | %8.3f %7.3f\n", r.l, r.nb, Float64(r.act), r.streamed ? "s " : "r ", "",
                    hb(:hydro), hb(:species), hb(:phi), hb(:dm), hb(:frames), hb(:stash), hb(:fbuf), hb(:tabs) + hb(:mg) + hb(:stage), hb(:meta), dv,
                    _mr_gb(sum(r.g[k][1] for k in _MR_GROUPS)), _mr_gb(sum(r.g[k][2] for k in _MR_GROUPS)))
        end
        hbc(k) = tot[k][1] / max(act_tot, 1)
        @printf(io, "  GAS TOTAL host B/active cell: hydro %.1f spec %.1f phi %.1f dm %.1f frames %.1f stash %.1f fbuf %.1f tabs %.1f meta~ %.1f | host %.1f GiB dev %.2f GiB (mg %.2f, stage %.2f)\n",
                hbc(:hydro), hbc(:species), hbc(:phi), hbc(:dm), hbc(:frames), hbc(:stash), hbc(:fbuf), hbc(:tabs), hbc(:meta), _mr_gb(gas_h), _mr_gb(gas_d), _mr_gb(tot[:mg][2]), _mr_gb(tot[:stage][2]))
        if hz !== nothing
            top = sort!(collect(pt.arr); by = p -> -p.second)[1:min(end, 6)]
            @printf(io, "  DM n=%d (sub-store %d) host %.1f GiB = %.1f B/particle, dev %.2f GiB (+ top grid %.2f GiB); main: %s\n", pt.n, pt.nsub, _mr_gb(pt.h), pt.h / max(pt.n, 1), _mr_gb(pt.d), _mr_gb(pt.top),
                    join((@sprintf("%s %.1fG", replace(k, "main." => ""), _mr_gb(b)) for (k, b) in top), " "))
        end
        @printf(io, "  GRAVITY dev: MG tables+vectors %.2f GiB, top grid %.2f GiB; host: phi pools %.1f GiB, stash(phi0/ring/r0h) %.1f GiB\n", _mr_gb(tot[:mg][2]), _mr_gb(pt.top), _mr_gb(tot[:phi][1]), _mr_gb(tot[:stash][1]))
        isempty(cr.rows) || @printf(io, "  CACHES dev %.2f GiB: %s\n", _mr_gb(cr.d), join((@sprintf("%s %.2f", nm, _mr_gb(b)) for (nm, _, b) in cr.rows), ", "))
    end
    @printf(io, "MEMSUM step %d z=%.4f blocks=%d cells=%.4g | host acc %.1f GiB (gas %.1f + dm %.1f) RSS %.1f GiB unexplained %.1f GiB (%.1f %%) | dev acc %.2f GiB pool used %.2f cached %.2f unexplained %.2f GiB\n",
            step, z, nblk_tot, Float64(act_tot), _mr_gb(host_acc), _mr_gb(gas_h), _mr_gb(pt.h), _mr_gb(rss), _mr_gb(unx_h), 100 * unx_h / max(rss, 1), _mr_gb(dev_acc), _mr_gb(pool_used), _mr_gb(pool_cached), _mr_gb(unx_d))
    if csv !== nothing
        new = !isfile(csv)
        open(csv, "a") do f
            new && println(f, "step,z,blocks,active_cells,stored_cells,", join(("$(k)_host,$(k)_dev" for k in _MR_GROUPS), ","), ",dm_n,dm_host,dm_dev,topgrid_dev,rss,pool_used,pool_cached,host_acc,dev_acc,unexplained_host,unexplained_dev")
            println(f, step, ",", z, ",", nblk_tot, ",", act_tot, ",", sto_tot, ",", join(("$(tot[k][1]),$(tot[k][2])" for k in _MR_GROUPS), ","), ",", pt.n, ",", pt.h, ",", pt.d, ",", pt.top, ",",
                    rss, ",", pool_used, ",", pool_cached, ",", host_acc, ",", dev_acc, ",", unx_h, ",", unx_d)
        end
    end
    return (; blocks = nblk_tot, active = act_tot, stored = sto_tot, groups = tot, gas_host = gas_h, gas_dev = gas_d, dm = pt, caches = cr, rss, pool_used, pool_cached, host_acc, dev_acc, unexplained_host = unx_h, unexplained_dev = unx_d)
end

const _MR_STATE = Dict{Symbol,Any}(:nblk => -1, :nstep => 0)

"""
    live_memory_report_step!(hier, hz; mode, step, z, csv, pool, io)

Driver entry, once per root step.  `mode` 0: off; 1: summary line every step + the full table every 10 steps and after every regrid
(total block count changed); 2: the full table every step.
"""
function live_memory_report_step!(hier::AMRHierarchy, hz = nothing; mode::Integer = 1, step::Integer = 0, z::Real = NaN, csv = nothing, pool = nothing, io::IO = stdout)
    mode <= 0 && return nothing
    nb = sum(length(l.live) for l in hier.levels)
    regridded = _MR_STATE[:nblk] >= 0 && nb != _MR_STATE[:nblk]
    _MR_STATE[:nblk] = nb; _MR_STATE[:nstep] += 1
    full = mode >= 2 || regridded || _MR_STATE[:nstep] == 1 || step % 10 == 0
    return live_memory_report(hier, hz; io, full, step, z, csv, pool)
end
