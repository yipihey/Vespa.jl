# stream_layout.jl — layout (a) stage S1: segmented, slot-stable host layout of a streamed level (BAM_STREAM_SEG=1).
#
# A streamed level's blocks sit in fixed-size host SEGMENTS (`cap` slots each, slot = (seg-1)*cap + local).  A CHUNK is a Morton-key
# interval [klo, khi) that owns ONE segment; its blocks occupy local slots 1:hw (holes allowed, free list) and `live` lists the live
# local slots in Morton-key order.  The chunks tile key space and are kept in key order, so the global RANK order (chunks in order,
# `live` inside) is the global Morton order — the compute order of every order-dependent reduction is the same as for the compacted
# layout.  Segment bases are arbitrary (chunk order ≠ slot order after a split).
#
# Pure host data structure (no device, no hierarchy): the allocator is property-tested alone (test_stream_layout.jl).
const SEG_ON = Ref{Union{Nothing,Bool}}(nothing)
_seg_on() = (v = SEG_ON[]; v === nothing ? get(ENV, "BAM_STREAM_SEG", "0") == "1" : v)
_seg_cap_default() = parse(Int, get(ENV, "BAM_SEG_CAP", "1024"))
_seg_fill_default() = parse(Float64, get(ENV, "BAM_SEG_FILL", "0.875"))

mutable struct ChunkSeg
    klo::UInt64
    khi::UInt128                 # exclusive; UInt128 so that the last interval can end at 2^64
    seg::Int32
    hw::Int32                    # high-water mark: local slots 1:hw are live or holes
    free::Vector{Int32}          # hole local slots below hw (LIFO)
    live::Vector{Int32}          # live local slots, sorted by key
    keys::Vector{UInt64}         # keys of `live` (parallel, sorted)
end

mutable struct SegLayout
    cap::Int
    f0::Float64
    chunks::Vector{ChunkSeg}     # sorted by klo; tile [0, 2^64)
    segfree::Vector{Int32}       # released segments
    nseg::Int
    moved::Vector{Vector{Pair{Int32,Int32}}}   # log of block moves by split / merge / compact since the last `seg_take_moves!`: one batch per operation (a batch is a SIMULTANEOUS permutation old slot => new slot)
end

"drain the move log (the caller moves data / meta / registries old => new, reading all sources before writing)"
function seg_take_moves!(L::SegLayout)
    m = seg_compose(L.moved)
    empty!(L.moved)
    return m
end
"""
    seg_compose(batches) -> Vector{Pair}

Compose a log of BATCHES (each a simultaneous permutation old => new) into the NET move of every ORIGINAL block (original slot => final slot).
Markers: `0 => slot` = a fresh block was allocated at `slot` (its identity is not an original block: a later move of it must not be
attributed to the block that used to sit there), `slot => 0` = the block at `slot` was freed.
"""
function seg_compose(batches)
    cur2org = Dict{Int32,Int32}(); org2cur = Dict{Int32,Int32}()
    for batch in batches
        os = Int32[old == 0 ? -new : get(cur2org, old, old) for (old, new) in batch]      # identity of each mover (negative = fresh block)
        for (old, _) in batch; old != 0 && delete!(cur2org, old); end
        for (i, (_, new)) in enumerate(batch)
            if new == 0
                os[i] > 0 && delete!(org2cur, os[i])
            else
                cur2org[new] = os[i]; os[i] > 0 && (org2cur[os[i]] = new)
            end
        end
    end
    return Pair{Int32,Int32}[o => c for (o, c) in sort!(collect(org2cur)) if o != c]
end

_seg_base(L::SegLayout, c::ChunkSeg) = (Int(c.seg) - 1) * L.cap
"number of host slots the layout addresses"
seg_nslot(L::SegLayout) = L.nseg * L.cap
seg_nlive(L::SegLayout) = sum(c -> length(c.live), L.chunks; init = 0)

"""
    seg_build(keys_in_order, cap, f0) -> (L, slots)

Layout of blocks given by their Morton keys (ascending, distinct): runs of `round(f0*cap)` blocks per chunk, chunk i in segment i.
`slots[r]` = host slot of rank r.
"""
function seg_build(keys::AbstractVector{UInt64}, cap::Int, f0::Float64 = _seg_fill_default())
    n = length(keys)
    issorted(keys; lt = <=) || error("seg_build: keys must be strictly ascending")
    per = max(1, min(cap, round(Int, f0 * cap)))
    nch = max(1, cld(n, per))
    L = SegLayout(cap, f0, ChunkSeg[], Int32[], nch, Vector{Pair{Int32,Int32}}[])
    slots = Vector{Int32}(undef, n)
    for c in 1:nch
        a = (c - 1) * per + 1; b = min(c * per, n)
        klo = c == 1 ? UInt64(0) : keys[a]
        ch = ChunkSeg(klo, UInt128(typemax(UInt64)) + 1, Int32(c), Int32(max(b - a + 1, 0)), Int32[], Int32[], UInt64[])
        for (j, r) in enumerate(a:b)
            push!(ch.live, Int32(j)); push!(ch.keys, keys[r]); slots[r] = Int32((c - 1) * cap + j)
        end
        push!(L.chunks, ch)
        c > 1 && (L.chunks[c - 1].khi = UInt128(klo))
    end
    return L, slots
end

"index of the chunk whose interval contains key k"
seg_chunk_of_key(L::SegLayout, k::UInt64) = begin
    lo = 1; hi = length(L.chunks)
    while lo < hi
        mid = (lo + hi + 1) >> 1
        L.chunks[mid].klo <= k ? (lo = mid) : (hi = mid - 1)
    end
    lo
end

function _seg_new_segment!(L::SegLayout)
    isempty(L.segfree) || return pop!(L.segfree)
    L.nseg += 1
    return Int32(L.nseg)
end

"""
    seg_free!(L, key) -> slot

Free the block of key `key` (the slot becomes a hole of its chunk, reused by the next alloc of that chunk).
"""
function seg_free!(L::SegLayout, key::UInt64)
    ci = seg_chunk_of_key(L, key); c = L.chunks[ci]
    j = searchsortedfirst(c.keys, key)
    (j <= length(c.keys) && c.keys[j] == key) || error("seg_free!: key $key not present")
    ls = c.live[j]; deleteat!(c.live, j); deleteat!(c.keys, j)
    push!(c.free, ls)
    slot = Int32(_seg_base(L, c) + ls)
    push!(L.moved, [slot => Int32(0)])
    return slot
end

"""
    seg_alloc!(L, key) -> slot

Allocate a slot for a new block of key `key` in the chunk whose interval contains it (splitting a full chunk first).
"""
function seg_alloc!(L::SegLayout, key::UInt64)
    ci = seg_chunk_of_key(L, key); c = L.chunks[ci]
    if length(c.live) >= L.cap
        seg_split!(L, ci)
        ci = seg_chunk_of_key(L, key); c = L.chunks[ci]
    end
    ls = isempty(c.free) ? (c.hw += Int32(1); c.hw) : pop!(c.free)
    j = searchsortedfirst(c.keys, key)
    (j <= length(c.keys) && c.keys[j] == key) && error("seg_alloc!: key $key already present")
    insert!(c.live, j, ls); insert!(c.keys, j, key)
    slot = Int32(_seg_base(L, c) + ls)
    push!(L.moved, [Int32(0) => slot])
    return slot
end

"""
    seg_split!(L, ci) -> (moved::Vector{Pair{Int32,Int32}})

Cut chunk `ci` at the median key; the upper half moves to a fresh segment (dense, slots 1:n_hi).  Returns old slot => new slot of
every moved block (the CALLER moves data / meta).
"""
function seg_split!(L::SegLayout, ci::Int)
    c = L.chunks[ci]; n = length(c.live)
    n >= 2 || error("seg_split!: chunk too small")
    m = n ÷ 2 + 1                                  # upper half = live[m:end]
    ns = _seg_new_segment!(L)
    hi = ChunkSeg(c.keys[m], c.khi, ns, Int32(n - m + 1), Int32[], Int32[], UInt64[])
    moved = Pair{Int32,Int32}[]
    for (j, r) in enumerate(m:n)
        push!(moved, Int32(_seg_base(L, c) + c.live[r]) => Int32((Int(ns) - 1) * L.cap + j))
        push!(hi.live, Int32(j)); push!(hi.keys, c.keys[r])
    end
    resize!(c.live, m - 1); resize!(c.keys, m - 1)
    c.khi = UInt128(hi.klo)
    # the lower chunk keeps its slots; holes above hw stay free; recompute free list = local slots in 1:hw not live
    used = falses(c.hw); for ls in c.live; used[ls] = true; end
    empty!(c.free); for ls in Int32(c.hw):-1:Int32(1); used[ls] || push!(c.free, ls); end
    insert!(L.chunks, ci + 1, hi)
    isempty(moved) || push!(L.moved, moved)
    return moved
end

"""
    seg_merge!(L, ci) -> moved

Merge chunk ci+1 into chunk ci (the caller guarantees n_ci + n_ci+1 <= cap): the upper chunk's blocks move into ci's holes / tail.
"""
function seg_merge!(L::SegLayout, ci::Int)
    a = L.chunks[ci]; b = L.chunks[ci + 1]
    length(a.live) + length(b.live) <= L.cap || error("seg_merge!: too large")
    moved = Pair{Int32,Int32}[]
    for (j, ls) in enumerate(b.live)
        nl = isempty(a.free) ? (a.hw += Int32(1); a.hw) : pop!(a.free)
        push!(moved, Int32(_seg_base(L, b) + ls) => Int32(_seg_base(L, a) + nl))
        push!(a.live, nl); push!(a.keys, b.keys[j])
    end
    p = sortperm(a.keys); a.live = a.live[p]; a.keys = a.keys[p]
    a.khi = b.khi
    push!(L.segfree, b.seg)
    deleteat!(L.chunks, ci + 1)
    isempty(moved) || push!(L.moved, moved)
    return moved
end

"""
    seg_compact!(L, ci) -> moved

Dense repack of chunk ci inside its segment, in key order (live local slots become 1:n).
"""
function seg_compact!(L::SegLayout, ci::Int)
    c = L.chunks[ci]; moved = Pair{Int32,Int32}[]
    for (j, ls) in enumerate(c.live)
        ls == j || push!(moved, Int32(_seg_base(L, c) + ls) => Int32(_seg_base(L, c) + j))
    end
    n = length(c.live); c.live = Int32.(1:n); c.hw = Int32(n); empty!(c.free)
    isempty(moved) || push!(L.moved, moved)
    return moved
end

"rank order: the host slots of all live blocks, chunks in key order, inside a chunk in key order"
function seg_ranks(L::SegLayout)
    out = Int32[]; sizehint!(out, seg_nlive(L))
    for c in L.chunks, ls in c.live; push!(out, Int32(_seg_base(L, c) + ls)); end
    return out
end
"rank offset (number of live blocks in earlier chunks) per chunk"
seg_roff(L::SegLayout) = (r = zeros(Int, length(L.chunks)); a = 0; for (i, c) in enumerate(L.chunks); r[i] = a; a += length(c.live); end; r)
"host slot -> chunk index (0 = hole / unused segment)"
function seg_slotchunk(L::SegLayout)
    sc = zeros(Int32, seg_nslot(L))
    for (i, c) in enumerate(L.chunks), ls in c.live; sc[_seg_base(L, c) + ls] = Int32(i); end
    return sc
end

"invariants; returns true or throws"
function seg_check(L::SegLayout)
    ch = L.chunks
    ch[1].klo == 0 || error("seg_check: first interval does not start at 0")
    ch[end].khi == UInt128(typemax(UInt64)) + 1 || error("seg_check: last interval does not reach 2^64")
    segs = Set{Int32}()
    for (i, c) in enumerate(ch)
        i > 1 && (UInt128(c.klo) == ch[i - 1].khi || error("seg_check: gap/overlap at chunk $i"))
        c.seg in segs && error("seg_check: segment $(c.seg) owned twice"); push!(segs, c.seg)
        (c.seg in L.segfree) && error("seg_check: segment $(c.seg) in segfree")
        (1 <= c.seg <= L.nseg) || error("seg_check: segment out of range")
        issorted(c.keys; lt = <=) || error("seg_check: keys unsorted in chunk $i")
        length(c.keys) == length(c.live) || error("seg_check: keys/live length")
        for k in c.keys; (c.klo <= k && UInt128(k) < c.khi) || error("seg_check: key outside its interval in chunk $i"); end
        length(c.live) <= L.cap && c.hw <= L.cap || error("seg_check: overfull chunk $i")
        used = falses(L.cap)
        for ls in c.live
            (1 <= ls <= c.hw) || error("seg_check: live slot outside hw"); used[ls] && error("seg_check: slot reused"); used[ls] = true
        end
        for ls in c.free; (1 <= ls <= c.hw) && !used[ls] || error("seg_check: bad free slot"); used[ls] = true; end
        count(used) == c.hw || error("seg_check: hw $(c.hw) != live+free $(count(used))")
    end
    return true
end

"Deep copy"
seg_copy(L::SegLayout) = SegLayout(L.cap, L.f0, [ChunkSeg(c.klo, c.khi, c.seg, c.hw, copy(c.free), copy(c.live), copy(c.keys)) for c in L.chunks], copy(L.segfree), L.nseg, [copy(b) for b in L.moved])

# ── attaching a layout to a level ────────────────────────────────────────────────────────────────────────────────────────
# TEST-ONLY hook (layout-a S1): `_TEST_SEG[] = L::SegLayout -> nothing` may perturb a freshly built layout in place (shuffle the local
# slots of a chunk, open holes, ...) before any data is placed; it must keep `seg_check(L)` valid and the key order.
const _TEST_SEG = Ref{Any}(nothing)

"number of host slots of level `lev` (live count for a compacted level, segment capacity for a seg level)"
_nslot(lev) = (L = get(lev.tabs, :seg, nothing); L === nothing ? length(lev.live) : seg_nslot(L::SegLayout))

"""
    seg_apply!(hier, l) -> (L, changed)

Give the (compacted, slot = Morton rank) level `l` its segment layout: block meta, `live`, registries, scales and the children's `parent`
move to the host slots of `seg_build`; the level's pools are NOT touched (the caller places the data: `stream_level!` copies rank r to slot
`seg_ranks(L)[r]`).  A level that already has a layout keeps it (`lev.live` must follow its ranks).  The caller rebuilds the tables of l, l+1.
"""
function seg_apply!(hier::AMRHierarchy, l::Int; cap::Int = _seg_cap_default())
    lev = hier.levels[l + 1]; n = length(lev.live)
    L0 = get(lev.tabs, :seg, nothing)
    if L0 !== nothing
        seg_ranks(L0::SegLayout) == lev.live || error("seg_apply!: lev.live does not follow the segment layout")
        return L0::SegLayout, false
    end
    order = sort(lev.live; by = s -> _morton(lev.meta[s], lev.B))
    order == Int32.(1:n) || error("seg_apply!: the level must be Morton-compacted first")      # (slot r = rank r; `lev.live` itself may still list them unsorted)
    keys = UInt64[_morton(lev.meta[s], lev.B) for s in 1:n]
    spec = pop!(lev.tabs, :seg_spec, nothing)                   # a checkpoint's layout (restore): the exact chunks / slots of the saved run
    if spec !== nothing
        L = seg_import(spec, keys)
    else
        L, _ = seg_build(keys, cap, _seg_fill_default())
        _TEST_SEG[] === nothing || _TEST_SEG[](L)
    end
    seg_check(L)
    slots = seg_ranks(L); nslot = seg_nslot(L)
    meta = [BlockMeta() for _ in 1:nslot]
    for r in 1:n; meta[slots[r]] = lev.meta[r]; end
    lev.meta = meta; lev.live = copy(slots); empty!(lev.freelist)
    empty!(lev.tilemap); empty!(lev.byorigin)
    for s in lev.live; _register!(lev, s); end
    if l + 2 <= length(hier.levels)
        clev = hier.levels[l + 2]
        for s in clev.live; clev.meta[s].parent = slots[clev.meta[s].parent]; end
    end
    be = lev.be
    for f in (:Dsc, :Ssc, :Esc, :Gsc)
        old = Array(getfield(lev, f)); new = ones(Float32, nslot)
        for r in 1:n; new[slots[r]] = old[r]; end
        setfield!(lev, f, to_device(be, new, Float32))
    end
    lev.cap = nslot
    sync_live!(lev)
    lev.tabs[:seg] = L
    return L, true
end

# ── per-level allocation (add_block! / remove_block! on a segmented level) ───────────────────────────────────────────────
_morton_origin(org::Origin, B::Int) = _morton(BlockMeta(org, Int32(0), (Int16(0), Int16(0), Int16(0)), FLAG_ALIVE), B)

"allocate a host slot for a new block at `org` (grows the level's metadata / scale arrays when a segment is added)"
function seg_alloc_slot!(lev::Level, org::Origin)
    L = lev.tabs[:seg]::SegLayout
    s = seg_alloc!(L, _morton_origin(org, lev.B))
    need = seg_nslot(L)
    need > lev.cap && _grow!(lev, need)
    c0 = get(lev.tabs, :seg_cursor, 0)::Int                 # a split moved blocks: their meta follows NOW (the vacated slots may be re-allocated at once);
    mv = seg_compose(@view L.moved[c0 + 1:end])             # the full log stays in L.moved for the net composition at seg_flush!
    lev.tabs[:seg_cursor] = length(L.moved)
    isempty(mv) || _seg_move_meta!(lev, mv)
    return s
end
function _seg_move_meta!(lev::Level, mv)
    vals = [(old, new, lev.meta[old]) for (old, new) in mv]
    for (old, _, _) in vals; lev.meta[old] = BlockMeta(); end
    for (_, new, m) in vals; lev.meta[new] = m; end
    for f in (:Dsc, :Ssc, :Esc, :Gsc)                  # the per-block scales follow their blocks (slot-indexed device arrays)
        a = getfield(lev, f); h = Array(a); v = [h[old] for (old, _) in mv]
        for (i, (_, new)) in enumerate(mv); h[new] = v[i]; end
        copyto!(a, h)
    end
    return nothing
end
"free the host slot of the block in slot `s` (its meta still holds the origin)"
function seg_free_slot!(lev::Level, s::Int32)
    L = lev.tabs[:seg]::SegLayout
    got = seg_free!(L, _morton_origin(lev.meta[s].origin, lev.B))
    got == s || error("seg_free_slot!: layout slot $got != level slot $s")
    return nothing
end

"""
    seg_flush!(hier, l) -> moved::Dict{Int32,Int32}

Finish a topology change of the segmented level `l`: apply the block moves logged by splits / merges / compactions to the level's meta,
re-register the moved blocks, remap the children's `parent`, and set `lev.live` to the rank order of the layout.  Returns old => new slots.
"""
function seg_flush!(hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]; L = lev.tabs[:seg]::SegLayout
    c0 = pop!(lev.tabs, :seg_cursor, 0)::Int
    rest = seg_compose(@view L.moved[c0 + 1:end])      # rebalance moves (nothing was allocated since the last alloc)
    isempty(rest) || _seg_move_meta!(lev, rest)
    mv = seg_compose(L.moved); empty!(L.moved)         # NET move of every original block over the whole regrid
    moved = Dict{Int32,Int32}(mv)
    if !isempty(mv) && l + 2 <= length(hier.levels)
        clev = hier.levels[l + 2]
        for s in clev.live
            p = clev.meta[s].parent; haskey(moved, p) && (clev.meta[s].parent = moved[p])
        end
    end
    lev.live = seg_ranks(L)
    # the tile registry lists the blocks of a tile in RANK (Morton) order, as the compacted layout does (its slot order): table builders that pick
    # among several blocks covering a ghost cell (prolongation source, sibling) are then slot-independent.  O(nb) per changed level (S2: incremental).
    empty!(lev.tilemap); empty!(lev.byorigin)
    for s in lev.live; _register!(lev, s); end
    sync_live!(lev)
    return moved
end

"""
    seg_rebalance!(L; hole_frac = 1/8, merge_frac)

Compaction policy: a chunk whose holes exceed `hole_frac*cap` is repacked, adjacent small chunks are merged.  Moves are logged in `L.moved`.
"""
function seg_rebalance!(L::SegLayout; hole_frac::Real = 1 / 8, merge_below::Real = 1 / 4)
    for ci in 1:length(L.chunks)
        c = L.chunks[ci]
        Int(c.hw) - length(c.live) > hole_frac * L.cap && seg_compact!(L, ci)
    end
    ci = 1
    while ci < length(L.chunks)
        a = L.chunks[ci]; b = L.chunks[ci + 1]
        na = length(a.live); nb = length(b.live)
        if (na < merge_below * L.cap || nb < merge_below * L.cap) && na + nb <= round(Int, L.f0 * L.cap)
            seg_merge!(L, ci)
        else
            ci += 1
        end
    end
    return nothing
end

# ── checkpoint: the layout is state (restart reproduces the exact chunks / slots) ──────────────────────────────────────
"layout spec in RANK order (serializable): chunk key intervals + segments + per-block local slots"
function seg_export(L::SegLayout)
    ne = [c for c in L.chunks if !isempty(c.live)]
    return (; cap = L.cap, f0 = L.f0, nseg = L.nseg, klo = UInt64[c.klo for c in ne], seg = Int32[c.seg for c in ne], hw = Int32[c.hw for c in ne],
            n = Int32[length(c.live) for c in ne], slot = Int32[ls for c in ne for ls in c.live])
end
"rebuild a layout from `seg_export` and the blocks' Morton keys in rank order (must reproduce the same chunk membership)"
function seg_import(spec, keys::AbstractVector{UInt64})
    nc = length(spec.klo); L = SegLayout(Int(spec.cap), Float64(spec.f0), ChunkSeg[], Int32[], Int(spec.nseg), Pair{Int32,Int32}[])
    r = 0; used = Set{Int32}()
    for i in 1:nc
        n = Int(spec.n[i]); hw = Int(spec.hw[i])
        ls = Int32.(spec.slot[r+1:r+n]); ks = UInt64.(keys[r+1:r+n]); r += n
        i == 1 || (ks[1] >= spec.klo[i] || error("seg_import: checkpoint layout does not match the blocks"))
        lo = i == 1 ? UInt64(0) : spec.klo[i]
        c = ChunkSeg(lo, UInt128(typemax(UInt64)) + 1, spec.seg[i], Int32(hw), Int32[l for l in Int32(hw):-1:Int32(1) if !(l in ls)], ls, ks)
        push!(L.chunks, c); push!(used, c.seg)
        i > 1 && (L.chunks[i - 1].khi = UInt128(lo))
    end
    r == length(keys) || error("seg_import: block count mismatch")
    L.segfree = Int32[s for s in Int32(1):Int32(spec.nseg) if !(s in used)]
    seg_check(L)
    return L
end

"slot -> rank of a (segmented) level, cached per topology epoch"
function _seg_slot2rank(lev::Level)
    c = get(lev.tabs, :seg_s2r, nothing)
    key = (objectid(lev.live), length(lev.live), length(lev.meta))      # (seg_flush! / seg_apply! install a NEW live vector at every topology change)
    (c !== nothing && c.key == key) && return c.a
    a = zeros(Int32, length(lev.meta))
    for (r, s) in enumerate(lev.live); a[s] = Int32(r); end
    lev.tabs[:seg_s2r] = (; key, a)
    return a
end
