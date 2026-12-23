# checkpoint.jl — save/restore the full hierarchy at a root-step boundary.
#
# Saved state is exactly what a root step consumes: topology (origins /
# parent / offset per live block, parents as LIVE-ORDER indices so slots can
# renumber freely on restore), ACTIVE cells of the R gas fields + u16 species
# + φ (warm start), per-block scales, and the substep clocks.  Ghosts, O
# twins, rhs/dm pools and all tables are derived state — rebuilt on restore
# (fill_ghosts!/solves recreate them before anything reads them), so a
# restored hierarchy continues BIT-IDENTICALLY on the same backend for
# deterministic paths.  Serialization format: plain arrays/tuples only (no
# custom structs), one `Serialization.serialize` blob.

import Serialization

"Host-side snapshot of `hier` (+ a caller NamedTuple `extra`, e.g. particles/clock)."
function checkpoint_state(hier::AMRHierarchy; extra = NamedTuple())
    levels = Vector{Any}()
    for l in 0:length(hier.levels)-1
        push!(levels, _ckpt_level(hier, l))
    end
    return merge(_ckpt_header(hier), (; levels, extra))
end
_ckpt_header(hier::AMRHierarchy) = (; nbase = hier.nbase, B = hier.B, ng = hier.ng, box = hier.box,
            Lcap = hier.Lcap, gamma = hier.gamma, cfl = hier.cfl,
            scheme = hier.scheme, T = eltype(hier.levels[1].D),
            nsp = hier.levels[1].nsp, nstep = copy(hier.nstep))
"One level of the host snapshot (the per-level body of `checkpoint_state`; M15: callable alone so a chunked save holds one level's compact copy at a time)."
function _ckpt_level(hier::AMRHierarchy, l::Int)
    begin
        lev = hier.levels[l + 1]
        nl = length(lev.live)
        T = eltype(lev.D); B = lev.B; ng = lev.ng; nd = lev.nd
        pidx = Int32[]
        if l >= 1
            plev = hier.levels[l]
            pmap = Dict{Int32,Int32}(s => Int32(i) for (i, s) in enumerate(plev.live))
            pidx = Int32[pmap[lev.meta[s].parent] for s in lev.live]
        end
        origins = [lev.meta[s].origin for s in lev.live]
        offsets = [lev.meta[s].offset for s in lev.live]
        hasgas = _isstreamed(lev) || length(lev.S1) > 0                    # a gravity-only (DMO) level allocates D (a density scratch) but zero-size momentum/energy pools (pool.jl `gz()`): nothing to read (the gather below read past the empty arrays)
        gf = ntuple(_ -> hasgas ? Array{T}(undef, B^3, nl) : zeros(T, B^3, nl), 6)
        fsp = [Array{UInt16}(undef, B^3, nl) for _ in 1:lev.nsp]
        fphi = Array{Float32}(undef, B^3, nl)
        hostf = ntuple(i -> hostpool(hier, lev, _ST_GAS[i]), 6)           # streamed levels: the pinned host stores (gaszoom-stream G4)
        hsp = [hostpool(hier, lev, _spk(q)) for q in 1:lev.nsp]
        hphi = hostpool(hier, lev, :phi)
        hspr = [hostpool(hier, lev, _sprk(q)) for q in 1:lev.nsp]          # sigma-delta carries of the u16 species stores (state: they follow the cell)
        fspr = [Array{Float32}(undef, B^3, nl) for _ in 1:lev.nsp]
        live = lev.live
        # per-block gather into compacted [B³,nl] columns — disjoint output columns
        # per block ⇒ parallel over blocks (bounded by -t auto; serial otherwise).
        Threads.@threads for i in eachindex(live)
            s = live[i]
            base = (Int(s) - 1) * lev.stride
            q = 0
            for k in 1:B, j in 1:B, ii in 1:B
                idx = base + ((ng+k-1) * nd + (ng+j-1)) * nd + (ng+ii-1) + 1
                q += 1
                if hasgas
                    for f in 1:6
                        @inbounds gf[f][q, i] = hostf[f][idx]
                    end
                end
                for t in 1:lev.nsp
                    @inbounds fsp[t][q, i] = hsp[t][idx]
                end
                @inbounds fphi[q, i] = hphi[idx]
                for t in 1:lev.nsp
                    @inbounds fspr[t][q, i] = hspr[t][idx]
                end
            end
        end
        li = Int.(lev.live)
        # exact restart: the ghost zones of the last step are state too (the hydro reads them before they are refilled: zeros there made the first step after a restore diverge); full padded copies per live block
        full = nothing
        if hasgas && get(ENV, "BAM_CKPT_GHOSTS", "1") == "1" && !(_isstreamed(lev))
            gcol(h) = (a = Array{eltype(h)}(undef, lev.stride, nl); Threads.@threads for i in eachindex(live); @inbounds copyto!(view(a, :, i), 1, h, (Int(live[i]) - 1) * lev.stride + 1, lev.stride); end; a)
            full = (; f = ntuple(i -> gcol(hostf[i]), 6), sp = [gcol(h) for h in hsp], phi = gcol(hphi))
        end
        return (; origins, parents = pidx, offsets, full, phioff = phi_off_state(lev),
                       D = gf[1], S1 = gf[2], S2 = gf[3], S3 = gf[4],
                       Tau = gf[5], Ge = gf[6], sp = fsp, spr = fspr, phi = fphi,
                       Dsc = Array(lev.Dsc)[li], Ssc = Array(lev.Ssc)[li],
                       Esc = Array(lev.Esc)[li], Gsc = Array(lev.Gsc)[li],
                       seglayout = haskey(lev.tabs, :seg) ? seg_export(lev.tabs[:seg]::SegLayout) : nothing)
    end
end

"""
    save_checkpoint(path, hier; extra = NamedTuple())

Serialize the full hierarchy state (see `checkpoint_state`) to `path`.  Call at
a root-step boundary only.  `extra` carries driver state (particles, `a`, …).
"""
function save_checkpoint(path::AbstractString, hier::AMRHierarchy;
                         extra = NamedTuple())
    _ensure_all_tables!(hier)
    tmp = path * ".tmp"
    if get(ENV, "BAM_CKPT_CHUNKED", "0") == "1"
        # M15: chunked file = header, then ONE serialized object per level, then `extra`; each level's compact host copy is written and dropped before the next is built
        # (the monolithic `checkpoint_state` copy of a 3.4 M-block state added ~160 GB of host RSS).  `_ckpt_read` reassembles the same NamedTuple.
        open(tmp, "w") do io
            nl = length(hier.levels)
            Serialization.serialize(io, merge(_ckpt_header(hier), (; chunked_levels = nl)))
            for l in 0:nl-1
                Serialization.serialize(io, _ckpt_level(hier, l)); GC.gc(false)
            end
            Serialization.serialize(io, extra)
        end
    else
        Serialization.serialize(tmp, checkpoint_state(hier; extra))
    end
    mv(tmp, path; force = true)                # crash-safe: never a torn file
    return nothing
end
"Read a checkpoint file written by `save_checkpoint` (monolithic or chunked) as the `checkpoint_state` NamedTuple."
function _ckpt_read(path::AbstractString)
    open(path, "r") do io
        h = Serialization.deserialize(io)
        hasproperty(h, :chunked_levels) || return h
        levels = Any[Serialization.deserialize(io) for _ in 1:h.chunked_levels]
        extra = Serialization.deserialize(io)
        return merge(Base.structdiff(h, NamedTuple{(:chunked_levels,)}), (; levels, extra))
    end
end

"""
    load_checkpoint(path; backend = :cpu, Lcap = nothing) -> (hier, extra)

Rebuild an `AMRHierarchy` from a checkpoint: topology re-added block-by-block
(slots renumber freely; parents resolve through the saved live order), fields,
species, φ and scales restored to the ACTIVE cells, all tables and C/F
registers rebuilt.  `Lcap` may EXCEED the checkpoint's (deepen-later restarts).
"""
function load_checkpoint(path::AbstractString; backend::Symbol = :cpu,
                         Lcap = nothing, T = nothing)
    dbg = get(ENV, "BAM_LOADDBG", "0") == "1"
    _t() = time()
    dbg && (@info "load: deserialize start"; flush(stderr))
    t0 = _t()
    ck = _ckpt_read(path)
    dbg && (@printf("load: deserialized in %.1fs\n", _t()-t0); flush(stdout))
    # T override: widen an f16 checkpoint into an f32 hierarchy (the per-cell host
    # scatter converts on assignment).  Restored scales stay valid (stored=phys/scale).
    Tp = T === nothing ? ck.T : T
    hier = AMRHierarchy(; nbase = ck.nbase, B = ck.B, ng = ck.ng, box = ck.box,
                        backend, T = Tp, nsp = ck.nsp,
                        Lcap = Lcap === nothing ? ck.Lcap : Lcap,
                        gamma = ck.gamma, cfl = ck.cfl, scheme = ck.scheme)
    init_base_level!(hier)
    _restore_levels!(hier, ck, dbg)
    return hier, ck.extra
end

"""
    restore_checkpoint!(hier, path_or_state) -> extra

Restore a checkpoint INTO an existing hierarchy that holds only its base level (fresh `init_base_level!`, no refined blocks): the topology, fields, species, φ and scales of the saved state
replace level 0's contents and the refined levels are re-added.  Lets a driver build all its other state (particles, tables, gravity, policy) normally and then resume.  Returns the `extra` NamedTuple.
"""
function restore_checkpoint!(hier::AMRHierarchy, src; stream = nothing)
    ck = src isa AbstractString ? _ckpt_read(src) : src
    (hier.nbase == ck.nbase && hier.B == ck.B && hier.ng == ck.ng && eltype(hier.levels[1].D) == ck.T && hier.levels[1].nsp == ck.nsp) || error("restore_checkpoint!: hierarchy geometry/type differs from the checkpoint")
    length(hier.levels) == 1 || error("restore_checkpoint!: hierarchy already has refined levels")
    _restore_levels!(hier, ck, false; stream)
    return ck.extra
end

"""
`stream`: `nothing`, or a Dict/NamedTuple-like `level => (chunk_blocks, K, nresident)` (memory mode `:stream` required): those levels are created POOL-LESS
(`defer_level!`), their topology and tables are built on the host, then `stream_level!` + a chunk-wise fill from the checkpoint arrays (`stream_map!`) put their data
straight into pinned host memory — the device never holds them (gaszoom-stream: the restart peak stays within the device budget).  Ascending order, parents first.
"""
function _restore_levels!(hier::AMRHierarchy, ck, dbg::Bool; stream = nothing)
    if stream isa Function                 # gaszoom-stream: a planner `(blocks, substeps per root step) -> Dict(level => spec)` evaluated on the checkpoint's own level census
        blocks = [length(ckl.origins) for ckl in ck.levels]
        nsub = [Float64(ck.nstep[l]) / max(Float64(ck.nstep[1]), 1.0) for l in 1:length(ck.levels)]
        stream = stream(blocks, nsub)
    end
    sl = stream === nothing ? Int[] : sort!(filter(l -> 1 <= l < length(ck.levels) && !isempty(ck.levels[l + 1].origins), collect(Int, keys(stream))))
    isempty(sl) || memory_mode() === :stream || error("restore_checkpoint!(; stream): memory mode :stream required")
    _t() = time()
    slotmaps = Vector{Vector{Int32}}()
    push!(slotmaps, Int32[hier.levels[1].byorigin[org] for org in ck.levels[1].origins])
    tg = _t()
    for l in 1:length(ck.levels)-1
        ensure_level!(hier, l)                 # checkpoints may carry EMPTY levels
        l in sl && defer_level!(hier, l)       # pool-less: metadata only until `stream_level!`
        ckl = ck.levels[l + 1]
        reserve!(hier.levels[l + 1], length(ckl.origins) + 8)  # one alloc, no grow cascade
        sm = Int32[]
        for (i, org) in enumerate(ckl.origins)
            s = add_block!(hier, l, slotmaps[l][ckl.parents[i]], Int.(ckl.offsets[i]))
            @assert hier.levels[l + 1].meta[s].origin == org "restored origin mismatch"
            push!(sm, s)
        end
        push!(slotmaps, sm)
        dbg && (@printf("load: grew L%d to %d blocks in %.1fs\n", l, length(sm), _t()-tg);
                flush(stdout); tg = _t())
    end
    for l in 0:length(ck.levels)-1
        lev = hier.levels[l + 1]; ckl = ck.levels[l + 1]
        # φ frame of the level (phi_offset.jl); pre-offset checkpoints hold ABSOLUTE φ (c = 0, frame set)
        hasproperty(ckl, :phioff) ? phi_off_restore!(lev, ckl.phioff[1], ckl.phioff[2]) : phi_off_restore!(lev, 0.0, true)
        if l in sl                               # scales only (device, per slot); the data is filled chunk-wise after `stream_level!`
            hDsc = ones(Float32, lev.cap); hSsc = ones(Float32, lev.cap); hEsc = ones(Float32, lev.cap); hGsc = ones(Float32, lev.cap)
            ckGsc = hasproperty(ckl, :Gsc) ? ckl.Gsc : ckl.Esc
            for (i, s) in enumerate(slotmaps[l + 1])
                hDsc[s] = ckl.Dsc[i]; hSsc[s] = ckl.Ssc[i]; hEsc[s] = ckl.Esc[i]; hGsc[s] = ckGsc[i]
                lev.meta[s].flags &= ~FLAG_NEW
            end
            copyto!(lev.Dsc, hDsc); copyto!(lev.Ssc, hSsc); copyto!(lev.Esc, hEsc); copyto!(lev.Gsc, hGsc)
            continue
        end
        T = eltype(lev.D); B = lev.B; ng = lev.ng; nd = lev.nd
        n = lev.cap * lev.stride
        hosts = ntuple(_ -> zeros(T, n), 6)
        hsp = [zeros(UInt16, n) for _ in 1:lev.nsp]
        hphi = zeros(Float32, n)
        hspr = hasproperty(ckl, :spr) ? [zeros(Float32, n) for _ in 1:lev.nsp] : nothing
        hDsc = ones(Float32, lev.cap); hSsc = ones(Float32, lev.cap)
        hEsc = ones(Float32, lev.cap); hGsc = ones(Float32, lev.cap)
        ckf = (ckl.D, ckl.S1, ckl.S2, ckl.S3, ckl.Tau, ckl.Ge)
        # backward-compat: pre-split checkpoints have no Gsc — Ge was encoded on
        # the shared Esc, so Gsc = Esc reproduces the old physical Ge exactly.
        ckGsc = hasproperty(ckl, :Gsc) ? ckl.Gsc : ckl.Esc
        ts = _t()
        cksp = ckl.sp; ckphi = ckl.phi; smap = slotmaps[l + 1]
        # per-block interior scatter — each block owns a disjoint `base` region of
        # every host pool, so this is embarrassingly parallel (bounded by -t auto;
        # serial when single-threaded).  The dominant single-thread restore cost.
        Threads.@threads for i in eachindex(smap)
            s = smap[i]
            base = (Int(s) - 1) * lev.stride
            hDsc[s] = ckl.Dsc[i]; hSsc[s] = ckl.Ssc[i]; hEsc[s] = ckl.Esc[i]; hGsc[s] = ckGsc[i]
            q = 0
            for k in 1:B, j in 1:B, ii in 1:B
                idx = base + ((ng+k-1) * nd + (ng+j-1)) * nd + (ng+ii-1) + 1
                q += 1
                for f in 1:6
                    @inbounds hosts[f][idx] = ckf[f][q, i]
                end
                for t in 1:lev.nsp
                    @inbounds hsp[t][idx] = cksp[t][q, i]
                end
                @inbounds hphi[idx] = ckphi[q, i]
                hspr === nothing || for t in 1:lev.nsp; @inbounds hspr[t][idx] = ckl.spr[t][q, i]; end
            end
            lev.meta[s].flags &= ~FLAG_NEW
        end
        if hasproperty(ckl, :full) && ckl.full !== nothing          # ghost zones of the checkpointed state (overwrites the interior just scattered with the same values)
            fl = ckl.full
            Threads.@threads for i in eachindex(smap)
                base = (Int(smap[i]) - 1) * lev.stride
                for f in 1:6; copyto!(hosts[f], base + 1, view(fl.f[f], :, i), 1, lev.stride); end
                for t in 1:lev.nsp; copyto!(hsp[t], base + 1, view(fl.sp[t], :, i), 1, lev.stride); end
                copyto!(hphi, base + 1, view(fl.phi, :, i), 1, lev.stride)
            end
        end
        dbg && (@printf("load: scattered L%d (%d blocks) in %.1fs\n", l, length(smap), _t()-ts); flush(stdout))
        tc = _t()
        for (dev, hh) in zip(gasfields(lev), hosts)
            copyto!(dev, hh)
        end
        for (t, sp) in enumerate(lev.sp)
            copyto!(sp, hsp[t])
        end
        copyto!(lev.phi, hphi)
        hspr === nothing || for (t, a) in enumerate(lev.spr); copyto!(a, hspr[t]); end
        copyto!(lev.Dsc, hDsc); copyto!(lev.Ssc, hSsc); copyto!(lev.Esc, hEsc); copyto!(lev.Gsc, hGsc)
        dbg && (@printf("load: uploaded L%d fields in %.1fs\n", l, _t()-tc); flush(stdout))
    end
    copyto!(hier.nstep, ck.nstep)
    tb = _t()
    grav_only = isempty(hier.levels[1].Do)   # DMO: no hydro flux → no reflux register
    for l in 0:length(hier.levels)-1
        build_level_tables!(hier, l)
        (l >= 1 && !grav_only) && build_cf_register!(hier, l)
        dbg && (@printf("load: built tables L%d in %.1fs\n", l, _t()-tb); flush(stdout); tb = _t())
    end
    for l in sl                                  # parents first: a streamed child's windows read the filled parent
        sp_ = stream[l]
        (_seg_on() && hasproperty(ck.levels[l + 1], :seglayout) && ck.levels[l + 1].seglayout !== nothing) && (hier.levels[l + 1].tabs[:seg_spec] = ck.levels[l + 1].seglayout)     # layout (a): restore the exact segments
        stream_level!(hier, l; chunk_blocks = sp_.chunk_blocks, K = get(sp_, :K, 3), nresident = get(sp_, :nresident, 0))
        _restore_stream_fill!(hier, l, ck.levels[l + 1])
        dbg && (@printf("load: streamed L%d (%d blocks) in %.1fs\n", l, length(hier.levels[l + 1].live), _t()-tb); flush(stdout); tb = _t())
    end
    isempty(sl) || device_reclaim!(hier.be)            # the restore's host->device temporaries sit in the allocator cache: give them back before the first step
    return nothing
end

# chunk-wise fill of a (just) streamed level from the checkpoint arrays, by block origin (the level was Morton-compacted by `stream_level!`)
function _restore_stream_fill!(hier::AMRHierarchy, l::Int, ckl)
    lev = hier.levels[l + 1]; ss = _stream(lev)
    T = eltype(ss.host[:D])
    B = lev.B; ng = lev.ng; nd = lev.nd; st = lev.stride; nsp = lev.nsp
    byo = Dict{Origin,Int}(o => i for (i, o) in enumerate(ckl.origins))
    ckf = (ckl.D, ckl.S1, ckl.S2, ckl.S3, ckl.Tau, ckl.Ge)
    hasspr = hasproperty(ckl, :spr)
    fl = hasproperty(ckl, :full) ? ckl.full : nothing
    keys_ = vcat(collect(_ST_GAS), [_spk(q) for q in 1:nsp], hasspr ? [_sprk(q) for q in 1:nsp] : Symbol[], [:phi])
    stream_map!(hier, l, Symbol[], keys_) do cl, s0
        n = cl.cap
        hg = ntuple(_ -> zeros(T, n * st), 6)
        hs = [zeros(UInt16, n * st) for _ in 1:nsp]
        hp = zeros(Float32, n * st)
        hr = hasspr ? [zeros(Float32, n * st) for _ in 1:nsp] : nothing
        for b in cl.live                                # (layout (a): a chunk may carry holes; its live blocks sit at cl.live)
            i = byo[lev.meta[s0 + b - 1].origin]
            base = (b - 1) * st; q = 0
            for k in 1:B, j in 1:B, ii in 1:B
                idx = base + ((ng + k - 1) * nd + (ng + j - 1)) * nd + (ng + ii - 1) + 1; q += 1
                for f in 1:6; @inbounds hg[f][idx] = ckf[f][q, i]; end
                for t in 1:nsp; @inbounds hs[t][idx] = ckl.sp[t][q, i]; end
                @inbounds hp[idx] = ckl.phi[q, i]
                hr === nothing || for t in 1:nsp; @inbounds hr[t][idx] = ckl.spr[t][q, i]; end
            end
            if fl !== nothing       # ghost zones of the checkpointed state (BAM_CKPT_GHOSTS; same as the resident restore: the hydro reads them before they are refilled)
                for f in 1:6; copyto!(hg[f], base + 1, view(fl.f[f], :, i), 1, st); end
                for t in 1:nsp; copyto!(hs[t], base + 1, view(fl.sp[t], :, i), 1, st); end
                copyto!(hp, base + 1, view(fl.phi, :, i), 1, st)
            end
        end
        for (dev, h) in zip(gasfields(cl), hg); copyto!(dev, 1, h, 1, n * st); end
        for (t, h) in enumerate(hs); copyto!(cl.sp[t], 1, h, 1, n * st); end
        hr === nothing || for (t, h) in enumerate(hr); copyto!(cl.spr[t], 1, h, 1, n * st); end
        copyto!(cl.phi, 1, hp, 1, n * st)
    end
    return nothing
end
