# stream_inventory.jl — M8: exact host / device byte inventory of the streamed machinery, by category.
#
#     stream_inventory(hier; io = stdout, verbose = true) -> Dict{String,NTuple{2,Int}}   (category => (host bytes, device bytes))
#
# Walks the StreamLevels of `hier` (host pools, chunk metadata blobs, chunk Levels, face buffers, slot sets, shared work arrays,
# MG hierarchy, windows, topology tables) and counts every array once (identity-deduplicated, first category wins).  An `Array`
# counts as host (pinned) memory, any other AbstractArray (CuArray, ...) as device.  Per-block rates use the level's live blocks.

const _INV_SKIP = (:be, :eng, :proxy, :childref, :lev, :pss, :slotpool, :plan, :fbx, :hier, :cur_ch, :cur_set, :pend)

function _inv_add!(acc, cat::String, host::Int, dev::Int)
    h, d = get(acc, cat, (0, 0)); acc[cat] = (h + host, d + dev)
end

function _inv_walk!(acc, cat::String, x, seen::IdDict{Any,Bool}, depth::Int = 0)
    depth > 12 && return nothing
    x === nothing && return nothing
    (x isa Level || x isa StreamLevel || x isa Ptr) && return nothing
    if x isa AbstractArray
        haskey(seen, x) && return nothing
        seen[x] = true
        if isbitstype(eltype(x))
            b = length(x) * sizeof(eltype(x))
            x isa Array ? _inv_add!(acc, cat, b, 0) : _inv_add!(acc, cat, 0, b)
        else
            x isa Array && _inv_add!(acc, cat, length(x) * 8, 0)
            for e in x; _inv_walk!(acc, cat, e, seen, depth + 1); end
        end
        return nothing
    elseif x isa AbstractDict
        haskey(seen, x) && return nothing
        seen[x] = true
        _inv_add!(acc, cat, length(x) * ((isbitstype(keytype(x)) ? sizeof(keytype(x)) : 8) + (isbitstype(valtype(x)) ? sizeof(valtype(x)) : 8) + 1) * 3 ÷ 2, 0)      # table estimate (load factor ~2/3), no traversal
        for (_, v) in x; _inv_walk!(acc, cat, v, seen, depth + 1); end
        return nothing
    elseif x isa Tuple || x isa NamedTuple
        for e in x; _inv_walk!(acc, cat, e, seen, depth + 1); end
        return nothing
    elseif x isa Ref
        _inv_walk!(acc, cat, x[], seen, depth + 1); return nothing
    elseif x isa Union{Number,Symbol,String,Bool,Function,DataType,Module,UnitRange}
        return nothing
    elseif isstructtype(typeof(x)) && !(x isa Function)
        ismutable(x) && (haskey(seen, x) && return nothing; seen[x] = true)
        for f in fieldnames(typeof(x))
            f in _INV_SKIP && continue
            isdefined(x, f) || continue
            try; _inv_walk!(acc, cat, getfield(x, f), seen, depth + 1); catch; end
        end
    end
    return nothing
end

function stream_inventory(hier::AMRHierarchy; io = stdout, verbose::Bool = true)
    acc = Dict{String,NTuple{2,Int}}(); seen = IdDict{Any,Bool}()
    nblk = Dict{String,Int}()
    w!(cat, x) = _inv_walk!(acc, cat, x, seen)
    for (il, lev) in enumerate(hier.levels)
        l = il - 1; nb = length(lev.live); tag = "L$l"
        _isstreamed(lev) || continue
        ss = _stream(lev); nblk[tag] = nb
        for (k, h) in ss.host; w!("$tag host.pool.$(startswith(String(k), "sp") ? "species" : String(k))", h); end
        for (k, h) in get(ss.shared, :hostg, Dict{Symbol,Any}()); w!("$tag host.pool.ghostF(M11)", h); end
        w!("$tag host.pool.fidx(M11)", get(ss.shared, :fidx, Int32[]))
        for (k, h) in ss.fb; w!("$tag host.facebuf", h isa Vector ? [x.host for x in h] : h.host); end
        for ch in ss.chunks
            ch.hm === nothing || w!("$tag host.chunk.hm_blobs", collect(values(ch.hm.blobs)))
        end
        for ch in ss.chunks
            cl = ch.cl
            w!("$tag host.chunk.level.meta+dicts", (cl.meta, cl.tilemap, cl.byorigin, cl.live, cl.freelist))
            w!("$tag dev.chunk.level.tabs", cl.tabs); w!("$tag dev.chunk.level.scales", (cl.Dsc, cl.Ssc, cl.Esc, cl.Gsc, cl.live_d))
            w!("$tag dev.chunk.tables", (ch.nbr, ch.ximp, ch.xexp, ch.xseed, ch.cfidx))
            ch.set === nothing || w!("$tag dev.resident.sets", ch.set)
        end
        w!("$tag dev.slotsets(shared pool)", ss.sets)
        for (k, v) in ss.shared
            k in (:lev, :pss, :slotpool, :childref, :hostg, :fidx) && continue
            k === :wsets ? w!("$tag dev.windows", v) : k === :pwin ? w!("$tag host.windows", v) : w!("$tag dev.shared.$(k)", v)
        end
        w!("$tag dev.smax", ss.smax)
        for (k, v) in lev.tabs
            k === :stream && continue
            w!("$tag dev.level.tabs.$(k)", v)
        end
        w!("$tag host.level.meta+dicts", (lev.meta, lev.live, lev.freelist, lev.tilemap, lev.byorigin))
        w!("$tag dev.level.scales", (lev.Dsc, lev.Ssc, lev.Esc, lev.Gsc, lev.live_d))
    end
    for (il, lev) in enumerate(hier.levels)
        _isstreamed(lev) && continue
        w!("resident levels L$(il - 1)", lev)
    end
    g = stream_global_inventory(hier.be)
    _inv_add!(acc, "global dev.mg_scratch (fine MG work vectors, largest level)", 0, g.mg_scratch)
    _inv_add!(acc, "global dev.shared_scratch", 0, g.shared_scratch); _inv_add!(acc, "global dev.shared_O", 0, g.shared_O)
    _inv_add!(acc, "global dev.slot_pool", 0, g.slot_pool)
    verbose && _inv_print(io, acc, nblk)
    return acc
end

function _inv_print(io, acc, nblk)
    println(io, "STREAM INVENTORY (bytes; per-block rate relative to the owning level's live blocks)")
    for tag in sort!(collect(keys(nblk)); by = t -> parse(Int, t[2:end]))
        nb = nblk[tag]; th = 0; td = 0
        println(io, "  $tag: $nb blocks")
        for (k, (h, d)) in sort!(collect(acc); by = p -> -(p.second[1] + p.second[2]))
            startswith(k, tag * " ") || continue
            th += h; td += d
            println(io, "    ", rpad(k[length(tag)+2:end], 36), " host ", lpad(Base.format_bytes(h), 11), " dev ", lpad(Base.format_bytes(d), 11),
                    "   host/blk ", lpad(round(h / nb; digits = 1), 10), "  dev/blk ", lpad(round(d / nb; digits = 1), 10))
        end
        println(io, "    ", rpad("TOTAL", 36), " host ", lpad(Base.format_bytes(th), 11), " dev ", lpad(Base.format_bytes(td), 11),
                "   host/blk ", lpad(round(th / nb; digits = 1), 10), "  dev/blk ", lpad(round(td / nb; digits = 1), 10))
    end
    for (k, (h, d)) in sort!(collect(acc)); startswith(k, "global") && println(io, "  ", k, " dev ", Base.format_bytes(d)); end
    for (k, (h, d)) in sort!(collect(acc)); startswith(k, "resident") && println(io, "  ", k, " host ", Base.format_bytes(h), " dev ", Base.format_bytes(d)); end
    return nothing
end
