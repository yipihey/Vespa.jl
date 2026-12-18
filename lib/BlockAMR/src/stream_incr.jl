# stream_incr.jl — layout (a) stage S2: INCREMENTAL per-chunk tables of a segmented streamed level (BAM_STREAM_INCR=1, needs BAM_STREAM_SEG=1,
# host metadata + host face buffers).
#
# A re-stream under the segmented layout rebuilds only the DIRTY chunks' tables and keeps the others' (host-metadata blobs, chunk Levels,
# parent windows), patching the few fields that depend on the global rank / register numbering (X field 15, `cfidx`) and the scales.
# Chunks are identified by their SEGMENT id (stable under alloc / free / compaction; a split gives the new half a new segment).
#
# Dirty classes of a chunk (all computed from diffs of the level's own block table against the snapshot kept at the last build):
#   TOPO  the chunk's own blocks changed (slot, origin, parent slot, offset) — covers alloc / free / move / split / merge / parent remap;
#   NBR   a live block of the chunk lies in the 26-neighbourhood of a block that changed (anywhere): sibling / cross-chunk / C-F tables,
#         the face-buffer pair sizes;
#   PAR   a block of the chunk has its parent in the 26-neighbourhood of a changed PARENT-level block (prolongation / restriction sources,
#         the window, the C/F targets).
# `from scratch` = every chunk dirty; the check mode BAM_SEG_INCR_CHECK=1 recomputes every table the old way (global sibling jobs) and
# compares it entry for entry with what the incremental build produced.

_st_incr_on() = get(ENV, "BAM_STREAM_INCR", "0") == "1"
_st_incr_fb_on() = get(ENV, "BAM_STREAM_INCR_FB", "0") == "1"      # OFF: the old fb content of a kept chunk is NOT the current export (energy differs by ~0.2 %, see s2/STATUS.md)
_st_incr_check_on() = get(ENV, "BAM_SEG_INCR_CHECK", "0") == "1"
const _INCR_EPOCH = Ref(0)                                  # bumped at every regrid! (stamps the changed-origin sets of the levels)
const INCR_STATS = Dict{Symbol,Float64}(:reused => 0, :built => 0, :full => 0, :levels => 0)

mutable struct IncrSnap
    ch     :: Any                       # the StChunk of the last build
    win    :: Any                       # its parent window (pstr levels) or nothing
    s0     :: Int
    lorg   :: Vector{Origin}            # per local slot 1:n
    lpar   :: Vector{Int32}
    loff   :: Vector{NTuple{3,Int16}}
    lalive :: Vector{Bool}
    lvv    :: Vector{Int32}             # chunk-local live slots (rank order)
    plen   :: Dict{Int32,Int}           # import pair lengths: SOURCE segment id => cells
    ncf    :: Int
end

# ── pair-major face-buffer layout from per-chunk import pair lengths (same numbers as `_st_fb_layout`) ───────────────────────────
function _st_fb_layout_pairs(plen::Vector{Dict{Int,Int}}, nch::Int)
    pr = Tuple{Int,Int,Int}[]                                  # (cs, cd, len)
    for cd in 1:nch, (cs, len) in plen[cd]; push!(pr, (cs, cd, len)); end
    sort!(pr; by = t -> (t[1], t[2]))
    cur = 0
    expstart = fill(typemax(Int), nch); expend = zeros(Int, nch)
    b0 = Dict{Tuple{Int,Int},Int}()
    for (cs, cd, len) in pr
        b0[(cs, cd)] = cur; expstart[cs] = min(expstart[cs], cur); cur += len; expend[cs] = cur
    end
    imp = [Tuple{Int,Int,Int}[] for _ in 1:nch]
    istart = Dict{Tuple{Int,Int},Int}()
    run = zeros(Int, nch)
    for (cs, cd, len) in sort(pr; by = t -> (t[2], t[1]))
        istart[(cs, cd)] = run[cd]
        push!(imp[cd], (b0[(cs, cd)] + 1, run[cd] + 1, len))
        run[cd] += len
    end
    expr = UnitRange{Int}[expstart[c] == typemax(Int) ? (1:0) : (expstart[c] + 1:expend[c]) for c in 1:nch]
    return (; nx = cur, expr, imp, cap_exp = maximum(length, expr; init = 0), cap_imp = maximum(run; init = 0), b0, istart, expstart)
end

# ── the plan: which chunks of the new layout can keep their tables ────────────────────────────────────────────────────────────
"""
    _st_incr_plan(hier, l, ss_old, pchanged, go) -> nothing | NamedTuple(reuse::Dict{Int32,IncrSnap}, ...)

Called by `_st_restream!` BEFORE the old machinery is freed.  Records the level's changed-origin set in `lev.tabs[:st_cset]` (stamped with the
regrid epoch; `nothing` = everything changed) for the level's children.
"""
function _st_incr_plan(hier::AMRHierarchy, l::Int, ss_old, pchanged::Bool, go::Bool)
    lev = hier.levels[l + 1]; plev = hier.levels[l]
    stamp(C) = (lev.tabs[:st_cset] = (_INCR_EPOCH[], C); nothing)
    (_st_incr_on() && _st_hostmeta_on() && _st_hostfb_on() && haskey(lev.tabs, :seg) && !(ss_old isa StBorn)) || return stamp(nothing)
    snaps = get(ss_old.shared, :incr, nothing)
    (snaps === nothing || ss_old.gravity_only != go) && return stamp(nothing)
    seg = lev.tabs[:seg]::SegLayout; cap = seg.cap; B = lev.B
    sck = [c for c in seg.chunks if !isempty(c.live)]
    C = Set{Origin}(); own = Dict{Int32,Bool}()
    present = Set{Int32}(c.seg for c in sck)
    for (g, sn) in snaps
        g in present || (for ls in 1:length(sn.lalive); sn.lalive[ls] && push!(C, sn.lorg[ls]); end)       # a vanished segment: all its blocks changed
    end
    for c in sck
        g = c.seg; sn = get(snaps, g, nothing); base = _seg_base(seg, c)
        n = Int(maximum(c.live))
        alive = falses(n); alive[c.live] .= true
        if sn === nothing || sn.s0 != base + 1
            own[g] = false
            for ls in c.live; push!(C, lev.meta[base + ls].origin); end
            sn === nothing || (for ls in 1:length(sn.lalive); sn.lalive[ls] && push!(C, sn.lorg[ls]); end)
            continue
        end
        same = true
        for ls in 1:max(n, length(sn.lalive))
            a = ls <= n ? alive[ls] : false; b = ls <= length(sn.lalive) ? sn.lalive[ls] : false
            if a && b
                m = lev.meta[base + ls]
                if !(m.origin == sn.lorg[ls] && m.parent == sn.lpar[ls] && m.offset == sn.loff[ls])
                    same = false; push!(C, m.origin); push!(C, sn.lorg[ls])
                end
            elseif a || b
                same = false
                a && push!(C, lev.meta[base + ls].origin)
                b && push!(C, sn.lorg[ls])
            end
        end
        own[g] = same
    end
    dirty = Set{Int32}()
    cands = Int32[]
    for o in C                                                                   # NBR: the 26 neighbours of every changed block
        lattice_neighbors!(cands, lev, o, B)
        for s in cands; push!(dirty, Int32((Int(s) - 1) ÷ cap + 1)); end
    end
    # PAR
    if l >= 1
        pc = get(plev.tabs, :st_cset, nothing)
        if pc !== nothing && pc[1] == _INCR_EPOCH[]
            Cp = pc[2]
            Cp === nothing && return stamp(nothing)
            if !isempty(Cp)
                pmark = falses(length(plev.meta))
                for o in Cp
                    lattice_neighbors!(cands, plev, o, B)
                    for s in cands; pmark[s] = true; end
                end
                for c in sck
                    base = _seg_base(seg, c); g = c.seg
                    g in dirty && continue
                    for ls in c.live
                        p = lev.meta[base + ls].parent
                        if p >= 1 && p <= length(pmark) && pmark[p]; push!(dirty, g); break; end
                    end
                end
            end
        elseif pchanged
            return stamp(nothing)
        end
    end
    reuse = Dict{Int32,IncrSnap}()
    for c in sck
        g = c.seg
        (own[g] && !(g in dirty)) && (reuse[g] = snaps[g])
    end
    stamp(C)
    oexpr = Dict{Int32,UnitRange{Int}}(g => ss_old.fbx.expr[sn.ch.c] for (g, sn) in reuse)       # old export ranges (host face buffers) of the kept chunks
    return (; reuse, nbuild = length(sck) - length(reuse), oexpr)
end

# chunk snapshot (kept in ss.shared[:incr])
function _st_incr_snap(lev::Level, g::Int32, s0::Int, s1::Int, lvv, ch, win, plen_seg::Dict{Int32,Int}, ncf::Int)
    n = s1 - s0 + 1
    lorg = Vector{Origin}(undef, n); lpar = zeros(Int32, n); loff = fill((Int16(0), Int16(0), Int16(0)), n); lalive = falses(n)
    z = (UInt128(0), UInt128(0), UInt128(0)); fill!(lorg, z)
    for ls in lvv
        m = lev.meta[s0 - 1 + ls]; lorg[ls] = m.origin; lpar[ls] = m.parent; loff[ls] = m.offset; lalive[ls] = true
    end
    return IncrSnap(ch, win, s0, lorg, lpar, loff, Bool.(lalive), Int32.(lvv), plen_seg, ncf)
end

# patch of a kept chunk's metadata blob: X field 15 (source rank), the register indices, the block scales; cl.meta flags
function _st_incr_patch!(sn::IncrSnap, lev::Level, hsc, slot2rank::Vector{Int32}, cfbase::Int)
    ch = sn.ch; hm = ch.hm; n = ch.n; s0 = ch.s0
    blob = hm.blobs[Int32]
    (T, o, len) = hm.idx[:X_j]
    for j in 1:hm.scal[:X_n]
        b = o - 1 + (j - 1) * _JOB
        blob[b + 15] = slot2rank[blob[b + 14]]
    end
    if ch.ncf > 0
        (T, o, len) = hm.idx[:cfidx]
        for i in 1:ch.ncf; blob[o - 1 + i] = Int32(cfbase + i); end
    end
    for (nm, i) in ((:Dsc, 1), (:Ssc, 2), (:Esc, 3), (:Gsc, 4))
        (T, o, len) = hm.idx[nm]; fb = hm.blobs[T]
        len == n || error("incr patch: scale length")
        for k in 1:n; fb[o - 1 + k] = Float32(hsc[i][s0 - 1 + k]); end
    end
    for ls in ch.cl.live; ch.cl.meta[ls].flags = lev.meta[s0 - 1 + ls].flags; end
    return nothing
end

"import pair lengths of a cross-chunk (X) accumulator: source chunk index => cells"
function _incr_plen_acc(acc::_JobAcc, sc_of)
    d = Dict{Int,Int}(); J = acc.jobs
    for j in 1:acc.n
        b = (j - 1) * _JOB; cs = Int(sc_of[J[b + 14]])
        d[cs] = get(d, cs, 0) + Int(J[b + 9]) * Int(J[b + 10]) * Int(J[b + 11])
    end
    return d
end

# X jobs of a kept chunk (from its blob) as a plain job vector view
function _incr_xjobs(sn::IncrSnap)
    hm = sn.ch.hm; (T, o, len) = hm.idx[:X_j]
    return hm.blobs[T], o - 1, hm.scal[:X_n]
end

"""
    _incr_partition(...) -> (; accI, accX, accE, nx, lay, ncf, cfloc, cfent, plen)

The per-chunk job tables of the BUILD chunks (sibling jobs of the chunk's own blocks, cross-chunk import / export records with the pair-major
face-buffer offsets, C/F entries); kept chunks contribute only their pair lengths and (as peers) their import jobs.
"""
function _incr_partition(lev, plev, nch, segid, isreuse, reuse, sc_s0, sc_lv, sc_of, slot2rank, go::Bool)
    idx_of_seg = Dict{Int32,Int}(segid[c] => c for c in 1:nch)
    raw = Vector{Any}(nothing, nch)
    plen = Vector{Dict{Int,Int}}(undef, nch)
    cfraw = Vector{Vector{Int32}}(undef, nch)
    Threads.@threads :dynamic for c in 1:nch
        if isreuse[c]
            sn = reuse[segid[c]]
            plen[c] = Dict{Int,Int}(idx_of_seg[sg] => len for (sg, len) in sn.plen)
            cfraw[c] = Int32[]
        else
            slots = Int32[Int32(sc_s0[c] - 1) + ls for ls in sc_lv[c]]
            acc = _JobAcc(0); _sibling_jobs!(acc, lev, slots)
            raw[c] = acc
            d = Dict{Int,Int}(); J = acc.jobs
            for j in 1:acc.n
                b = (j - 1) * _JOB; cs = Int(sc_of[J[b + 2]]); cs == c && continue
                d[cs] = get(d, cs, 0) + Int(J[b + 9]) * Int(J[b + 10]) * Int(J[b + 11])
            end
            plen[c] = d
            e = Int32[]
            go || _cf_faces_slots!(e, lev, plev, slots)
            cfraw[c] = e
        end
    end
    lay = _st_fb_layout_pairs(plen, nch)
    s0c(c) = sc_s0[c]
    accI = [_JobAcc(0) for _ in 1:nch]; accX = [_JobAcc(0) for _ in 1:nch]; accE = [_JobAcc(0) for _ in 1:nch]
    Threads.@threads :dynamic for c in 1:nch
        isreuse[c] && continue
        acc = raw[c]; J = acc.jobs; wp = Dict{Int,Int}()
        for j in 1:acc.n
            b = (j - 1) * _JOB
            dst = J[b+1]; src = J[b+2]
            doff = (J[b+3], J[b+4], J[b+5]); soff = (J[b+6], J[b+7], J[b+8]); ext = (J[b+9], J[b+10], J[b+11])
            cs = Int(sc_of[src])
            if cs == c
                _push_job!(accI[c], dst - s0c(c) + 1, src - s0c(c) + 1, doff, soff, ext)
            else
                w = get(wp, cs, 0); wp[cs] = w + prod(Int.(ext))
                ioff = lay.istart[(cs, c)] + w
                _push_job!(accX[c], dst - s0c(c) + 1, src - s0c(cs) + 1, doff, soff, ext, (Int32(ioff), dst, src))
                accX[c].jobs[(accX[c].n - 1) * _JOB + 15] = Int32(slot2rank[src])
            end
        end
    end
    raw = nothing
    rev = [Int[] for _ in 1:nch]
    for p in 1:nch, cs in keys(plen[p]); push!(rev[cs], p); end
    Threads.@threads :dynamic for c in 1:nch
        isreuse[c] && continue
        sort!(rev[c])
        for p in rev[c]
            if isreuse[p]
                J, o, nj = _incr_xjobs(reuse[segid[p]])
            else
                J = accX[p].jobs; o = 0; nj = accX[p].n
            end
            for j in 1:nj
                b = o + (j - 1) * _JOB
                Int(sc_of[J[b + 14]]) == c || continue
                within = Int(J[b + 12]) - lay.istart[(c, p)]
                eoff = (lay.b0[(c, p)] - lay.expstart[c]) + within
                _push_job!(accE[c], J[b+1], J[b+2], (J[b+3], J[b+4], J[b+5]), (J[b+6], J[b+7], J[b+8]), (J[b+9], J[b+10], J[b+11]),
                           (Int32(eoff), J[b+13], J[b+14]))
            end
        end
    end
    # C/F entries
    ncfc = zeros(Int, nch)
    for c in 1:nch; ncfc[c] = isreuse[c] ? reuse[segid[c]].ncf : length(cfraw[c]) ÷ 16; end
    cfloc = [Int32[] for _ in 1:nch]; cfent = [Int32[] for _ in 1:nch]
    base = 0
    for c in 1:nch
        cfloc[c] = Int32.(base + 1:base + ncfc[c]); base += ncfc[c]
        if !isreuse[c]
            e = cfraw[c]
            for i in 1:ncfc[c]; e[16(i-1)+7] = Int32(e[16(i-1)+7] - s0c(c) + 1); end
            cfent[c] = e
        end
    end
    return (; accI, accX, accE, nx = lay.nx, lay, ncf = base, cfloc, cfent, plen)
end

function _incr_check_partition!(ref, inc, reuse, segid, isreuse, nch, go)
    ref.nx == inc.nx || error("incr check: nx $(ref.nx) vs $(inc.nx)")
    ref.lay.expr == inc.lay.expr || error("incr check: export ranges")
    ref.lay.imp == inc.lay.imp || error("incr check: import ranges")
    (ref.lay.cap_exp == inc.lay.cap_exp && ref.lay.cap_imp == inc.lay.cap_imp) || error("incr check: caps")
    ref.ncf == inc.ncf || error("incr check: ncf")
    ref.cfloc == inc.cfloc || error("incr check: cfloc")
    for c in 1:nch
        isreuse[c] && continue
        ref.cfent[c] == inc.cfent[c] || error("incr check: cfent chunk $c")
        for (nm, a, b) in ((:I, ref.accI[c], inc.accI[c]), (:X, ref.accX[c], inc.accX[c]), (:E, ref.accE[c], inc.accE[c]))
            (a.n == b.n && a.jobs[1:a.n*_JOB] == b.jobs[1:b.n*_JOB]) || error("incr check: $nm jobs of chunk $c")
        end
    end
    return nothing
end
