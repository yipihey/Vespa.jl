# particle_sort.jl — ADR-0009 S2: the particle SoA sorted by owner block (pre-order Morton order of the finest covering block).
#
# Every particle gets the ORDINAL of the finest block covering it (all levels 0..particle_lmax; 0 = no block).  Ordinals number the
# blocks of all levels in pre-order of the octree (Morton code of the block origin on the finest lattice, coarser level first on ties),
# so the particles INSIDE any block A at any level — the ones owned by A and by every descendant of A — occupy ONE contiguous range of
# the sorted SoA: [cum(ord A), cum(end A)).  A chunk of a streamed level (a slot range of Morton-compacted blocks) is therefore one range
# of particles, and a fused per-chunk particle pass costs O(N_part) over all chunks instead of O(N_part x N_chunks).
#
# The sort is a COUNTING sort on the ordinals (classification, histogram, scan, scatter: no comparison sort), done at every force
# evaluation from the final positions, because particles move between blocks every step and a stale order would make the ranges wrong.
# All per-particle state is permuted IN PLACE (the same array objects, so every holder of `hz.parts` stays valid); `ids` keeps
# slot -> original index, and the host-facing readers (`hybrid_positions`, `hybrid_momenta`, tier diagnostics) return the ORIGINAL
# order.  Index-valued state (`fine_idx`, the tier groups' `idx`) is remapped through the sort's destination array.
#
# OPT-IN: `enable_psort!(hz)` after the setup calls (`set_tiers!`, `set_time_bins!`, `set_lattice_hole!`, `set_tier_refinement!` may also
# be called afterwards: they map their original-order inputs through `ids`).

const _PSORT = IdDict{Any,Any}()
const _PSORT_STATS = zeros(Int, 4)               # streamed paths: [deposit chunks, deposit particles, gather chunks, gather particles] processed through sorted ranges
const _PSORTPLAN = IdDict{Any,Any}()          # hier -> PSortPlan of the last sort (read by the streamed deposit / gather)

mutable struct PSortPlan
    lmaxp::Int
    epochs::Vector{Int}
    nlive::Vector{Int}
    nord::Int
    ordtab::Vector{Any}                       # per level: device Int32 ordinal aligned with the level's :pkey table
    ord_slot::Vector{Vector{Int32}}           # host: ordinal of each slot (0 = dead)
    end_slot::Vector{Vector{Int32}}           # host: exclusive end ordinal of each slot's subtree
    cum::Vector{Int32}                        # host (nord + 2): cum[o + 1] = number of particles with ordinal < o  (valid after a sort)
    px::Any                                   # the sorted SoA's x array (identity check for the streamed paths)
    np::Int
    tabs::Dict{Symbol,Any}                    # derived per-topology tables (compact format)
end

mutable struct PSortState
    plan::Union{Nothing,PSortPlan}
    ids::Any                                  # device Int32: slot -> original particle index
    inv::Any                                  # device Int32: original -> slot (lazy)
    inv_ok::Bool
    nsort::Int
    secs::Float64
    scratch::Dict{Any,Any}
    keep_ord::Bool                            # keep the per-slot ordinal array (compact format)
    transient::Bool                           # free the sort's device temporaries after every sort (out-of-core runs live at the device limit)
    fetch_cum::Bool                           # read the per-ordinal counts back to the host after each sort (streamed levels need ranges)
end

@inline function _spread3(x::UInt64)
    x &= 0x1fffff
    x = (x | (x << 32)) & 0x1f00000000ffff
    x = (x | (x << 16)) & 0x1f0000ff0000ff
    x = (x | (x << 8)) & 0x100f00f00f00f00f
    x = (x | (x << 4)) & 0x10c30c30c30c30c3
    x = (x | (x << 2)) & 0x1249249249249249
    return x
end
@inline _morton3(x, y, z) = _spread3(UInt64(x)) | (_spread3(UInt64(y)) << 1) | (_spread3(UInt64(z)) << 2)

"Build the ordinal tables of `hier` (host) and upload the per-level ordinals aligned with the :pkey lookup tables."
function build_psort_plan(hier::AMRHierarchy)
    be = hier.be
    lmaxp = min(length(hier.levels) - 1, particle_lmax(hier))
    ents = Tuple{UInt64,Int,Int}[]
    for l in 0:lmaxp
        lev = hier.levels[l + 1]
        sh = lmaxp - l
        for s in lev.live
            o = lev.meta[s].origin
            c = ntuple(d -> UInt64(o[d] ÷ UInt128(hier.B)) << sh, 3)
            push!(ents, (_morton3(c[1], c[2], c[3]), l, Int(s)))
        end
    end
    sort!(ents)
    n = length(ents)
    ord_slot = [zeros(Int32, lev.cap) for lev in hier.levels[1:lmaxp+1]]
    end_slot = [zeros(Int32, lev.cap) for lev in hier.levels[1:lmaxp+1]]
    ms = [e[1] for e in ents]
    for (i, (m, l, s)) in enumerate(ents)
        ord_slot[l + 1][s] = Int32(i)
        end_slot[l + 1][s] = Int32(searchsortedfirst(ms, m + (UInt64(1) << (3 * (lmaxp - l)))))
    end
    ordtab = Any[]
    for l in 0:lmaxp
        lev = hier.levels[l + 1]
        if isempty(lev.live)
            push!(ordtab, nothing); continue
        end
        _, sl = _block_lookup_host(hier, l)
        push!(ordtab, to_device(be, ord_slot[l + 1][sl], Int32))
    end
    return PSortPlan(lmaxp, [_topo_epoch(hier.levels[l + 1]) for l in 0:lmaxp], [length(hier.levels[l + 1].live) for l in 0:lmaxp], n,
                     ordtab, ord_slot, end_slot, Int32[], nothing, 0, Dict{Symbol,Any}())
end

_psort_plan_ok(plan::PSortPlan, hier::AMRHierarchy) =
    plan.lmaxp == min(length(hier.levels) - 1, particle_lmax(hier)) &&
    all(l -> _topo_epoch(hier.levels[l + 1]) == plan.epochs[l + 1] && length(hier.levels[l + 1].live) == plan.nlive[l + 1], 0:plan.lmaxp)

# lookup returning the INDEX into the sorted key table (so one kernel can read both the slot and the ordinal)
@inline function _lookup_idx(pkey, nkey::Int32, key::Int64)
    lo = Int32(1); hi = nkey
    while lo <= hi
        mid = (lo + hi) >> 0x01
        @inbounds km = pkey[mid]
        if km == key
            return mid
        elseif km < key
            lo = mid + Int32(1)
        else
            hi = mid - Int32(1)
        end
    end
    return Int32(0)
end

@kernel function _psort_ord_k!(ordp, @Const(px), @Const(py), @Const(pz), @Const(pkey), @Const(pord), nkey::Int32, N::Float32, B::Int32)
    p = @index(Global)
    @inbounds if ordp[p] == Int32(0)
        cx = unsafe_trunc(Int32, px[p] * N); cy = unsafe_trunc(Int32, py[p] * N); cz = unsafe_trunc(Int32, pz[p] * N)
        key = Int64(cx ÷ B) | (Int64(cy ÷ B) << 21) | (Int64(cz ÷ B) << 42)
        i = _lookup_idx(pkey, nkey, key)
        i != Int32(0) && (ordp[p] = pord[i])
    end
end
@kernel function _psort_count_k!(cnt, @Const(ordp))
    p = @index(Global)
    @inbounds KA.@atomic cnt[ordp[p] + Int32(1)] += Int32(1)
end
@kernel function _psort_dest_k!(dest, @Const(ordp), pos)
    p = @index(Global)
    @inbounds begin
        d = KA.@atomic pos[ordp[p] + Int32(1)] += Int32(1)     # the new value = the old (0-based start + count so far) + 1 = 1-based slot
        dest[p] = d
    end
end
@kernel function _psort_scatter_k!(dst, @Const(src), @Const(dest))
    p = @index(Global)
    @inbounds dst[dest[p]] = src[p]
end
@kernel function _psort_gather_k!(dst, @Const(src), @Const(dest))     # dst[p] = src[dest[p]]
    p = @index(Global)
    @inbounds dst[p] = src[dest[p]]
end
@kernel function _psort_inv_k!(inv, @Const(ids))
    p = @index(Global)
    @inbounds inv[ids[p]] = Int32(p)
end

"Permute `A` (particle-valued, length np) in place: A_new[dest[p]] = A_old[p]."
function _psort_permute!(st::PSortState, be, A::AbstractVector{T}, dest) where {T}
    tmp = get(st.scratch, T, nothing)
    if tmp === nothing || length(tmp) != length(A)
        tmp = st.scratch[T] = similar(A)
    end
    _psort_scatter_k!(be)(tmp, A, dest; ndrange = length(A))
    copyto!(A, tmp)
    return A
end

"""
    enable_psort!(hz; fetch_cum = false) -> hz

Sort `hz`'s particles by owner block at every force evaluation (see the file header).  `fetch_cum` also reads the per-ordinal counts back to
the host after each sort (needed by streamed levels, which launch one particle range per chunk; the memory mode `:stream` sets it).
"""
function enable_psort!(hz::HybridZoom; fetch_cum::Bool = false, transient::Bool = false)
    n = length(hz.parts.px)
    be = hz.hier.be
    _PSORT[hz] = PSortState(nothing, to_device(be, Int32.(1:n), Int32), nothing, false, 0, 0.0, Dict{Any,Any}(), fetch_cum, transient, fetch_cum)
    return hz
end
disable_psort!(hz::HybridZoom) = (delete!(_PSORT, hz); delete!(_PSORTPLAN, hz.hier); hz)
psort_state(hz::HybridZoom) = get(_PSORT, hz, nothing)

# install a level's :pkey/:pslot from its pending async build WITHOUT waiting for the other tables
function _ensure_pk!(hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]
    isempty(lev.live) && return nothing
    t = get(lev.tabs, :_pending, nothing)
    if t !== nothing
        r = fetch(t.pk)
        if r !== nothing
            lev.tabs[:pkey] = to_device(lev.be, r[1], Int64); lev.tabs[:pslot] = to_device(lev.be, r[2], Int32)
        end
    end
    haskey(lev.tabs, :pkey) || build_block_lookup!(hier, l)
    return nothing
end

"""
    psort!(hz) -> hz

Counting-sort the particles of `hz` by owner-block ordinal now (positions as they are).  Returns `hz`.
"""
function psort!(hz::HybridZoom)
    st = _PSORT[hz]
    parts = hz.parts
    perms = Any[getfield(parts, f) for f in keys(parts)]
    push!(perms, hz.mass, st.ids)
    remaps = Any[]
    tr = get(_TIERS, hz, nothing)
    if tr !== nothing
        push!(perms, tr.mass_main)
        for g in tr.groups; push!(remaps, g.idx); end       # index-valued: old slot -> new slot
    end
    hz.fine_idx === nothing || push!(remaps, hz.fine_idx)
    tb = get(_TIMEBINS, hz, nothing)
    tb === nothing || push!(perms, tb.bin)
    lat = get(_LATHOLE, hz, nothing)
    lat === nothing || foreach(f -> push!(perms, getfield(lat.qparts, f)), keys(lat.qparts))
    _psort_core!(st, hz.hier, parts, perms, remaps)
    st.inv_ok = false
    return hz
end

"""
    psort_particles!(hier, parts; extra = (), fetch_cum = true) -> parts

Hierarchy-level sort for particle SoAs that are not a `HybridZoom` (the synthetic W-cycle benchmark, `deposit_particles_level!` users):
sorts every array of the NamedTuple `parts` (and the arrays in `extra`, all particle-valued) by owner block, in place, and registers
the ranges for the streamed deposit / gather.  Call at the positions the deposit and gather will see.
"""
function psort_particles!(hier::AMRHierarchy, parts; extra = (), fetch_cum::Bool = true)
    st = get!(_PSORT, parts.px) do
        PSortState(nothing, nothing, nothing, false, 0, 0.0, Dict{Any,Any}(), false, true, fetch_cum)
    end
    _psort_core!(st, hier, parts, Any[getfield(parts, f) for f in keys(parts)], Any[]; extra_perms = collect(Any, extra))
    return parts
end

function _psort_core!(st::PSortState, hier::AMRHierarchy, parts, perms, remaps; extra_perms = Any[])
    be = hier.be
    np = length(parts.px)
    t0 = time()
    plan = st.plan
    if plan === nothing || !_psort_plan_ok(plan, hier)
        for l in 0:min(length(hier.levels) - 1, particle_lmax(hier)); _ensure_pk!(hier, l); end
        plan = build_psort_plan(hier); st.plan = plan
    end
    ordp = get!(st.scratch, :ord) do; device_zeros(be, Int32, (np,)); end
    length(ordp) == np || (ordp = st.scratch[:ord] = device_zeros(be, Int32, (np,)))
    fill!(ordp, Int32(0))
    for l in plan.lmaxp:-1:0
        plan.ordtab[l + 1] === nothing && continue
        lev = hier.levels[l + 1]
        N = Float32(hier.nbase[1] * exp2(l))
        _psort_ord_k!(be)(ordp, parts.px, parts.py, parts.pz, lev.tabs[:pkey], plan.ordtab[l + 1], Int32(length(lev.live)), N, Int32(hier.B); ndrange = np)
    end
    cnt = device_zeros(be, Int32, (plan.nord + 1,))
    _psort_count_k!(be)(cnt, ordp; ndrange = np)
    incl = cumsum(cnt)
    pos = incl .- cnt                                   # exclusive scan = the start of each ordinal's range (0-based)
    dest = device_zeros(be, Int32, (np,))
    _psort_dest_k!(be)(dest, ordp, pos; ndrange = np)
    alias = false
    if !st.keep_ord && st.transient && !haskey(st.scratch, Float32)  # the ordinals are dead after `dest`: their memory is the Float32 permutation scratch
        st.scratch[Float32] = reinterpret(Float32, ordp); alias = true
    end
    for A in perms; _psort_permute!(st, be, A, dest); end            # particle-valued state: permuted in place
    for A in extra_perms; _psort_permute!(st, be, A, dest); end
    for A in remaps; _psort_remap!(be, A, dest); end
    if st.keep_ord
        os_ = get!(st.scratch, :ord_sorted) do; similar(ordp); end
        length(os_) == np || (os_ = st.scratch[:ord_sorted] = similar(ordp))
        _psort_scatter_k!(be)(os_, ordp, dest; ndrange = np)          # the ordinal of every SLOT (compact format, tests)
    end
    if st.fetch_cum
        c = Array(incl)                                 # one small D2H per sort (nord + 1 Int32)
        plan.cum = vcat(Int32(0), c)
    end
    plan.px = parts.px; plan.np = np
    _PSORTPLAN[hier] = plan
    st.nsort += 1; st.secs += time() - t0
    if st.transient                                      # give the temporaries back (the out-of-core executor lives at the device limit)
        for k in collect(keys(st.scratch))
            k === :ord_sorted && continue
            (alias && k === Float32) ? nothing : finalize(st.scratch[k])
            delete!(st.scratch, k)
        end
        finalize(dest)
    end
    return nothing
end

function _psort_remap!(be, idx::AbstractVector{Int32}, dest)
    n = length(idx)
    tmp = similar(idx)
    _psort_gather_k!(be)(tmp, dest, idx; ndrange = n)        # tmp[i] = dest[idx[i]]
    copyto!(idx, tmp)
    return idx
end

# ── original-order access (host side) ────────────────────────────────────────────────────────────────────────────────────
"slot -> original index (host Vector{Int}); the identity when `hz` is not sorted."
function _ids_host(hz::HybridZoom)
    st = get(_PSORT, hz, nothing)
    st === nothing ? collect(1:length(hz.parts.px)) : Int.(Array(st.ids))
end
"A particle-valued device array in ORIGINAL order (host copy)."
function _orig_host(hz::HybridZoom, a::AbstractArray)
    h = to_host(a)
    st = get(_PSORT, hz, nothing)
    st === nothing && return h
    out = similar(h); out[Int.(Array(st.ids))] = h
    return out
end
"Reorder an original-order host array into slot order."
function _slot_host(hz::HybridZoom, a::AbstractVector)
    st = get(_PSORT, hz, nothing)
    st === nothing ? a : a[Int.(Array(st.ids))]
end
"Original indices -> current slots (host)."
function _slots_of(hz::HybridZoom, orig::AbstractVector{<:Integer})
    st = get(_PSORT, hz, nothing)
    st === nothing && return orig
    if !st.inv_ok
        st.inv === nothing && (st.inv = device_zeros(hz.hier.be, Int32, (length(st.ids),)))
        _psort_inv_k!(hz.hier.be)(st.inv, st.ids; ndrange = length(st.ids)); st.inv_ok = true
    end
    return Int.(Array(st.inv))[orig]
end

"Particle index range of the sorted SoA covering the blocks `slots` (a slot range) of level `l`, or `nothing` when not usable."
function psort_slot_range(hier::AMRHierarchy, l::Int, s0::Int, s1::Int, parts)
    plan = get(_PSORTPLAN, hier, nothing)
    (plan === nothing || isempty(plan.cum) || plan.px !== parts.px || l > plan.lmaxp) && return nothing
    _psort_plan_ok(plan, hier) || return nothing
    os = plan.ord_slot[l + 1]; es = plan.end_slot[l + 1]
    lo = typemax(Int32); hi = Int32(0)
    for s in s0:s1
        o = os[s]; o == 0 && continue
        lo = min(lo, o); hi = max(hi, es[s])
    end
    lo > hi && return 1:0
    return (Int(plan.cum[lo + 1]) + 1):Int(plan.cum[hi + 1])     # ordinals [lo, hi) hold the (0-based) particles cum[lo+1] .. cum[hi+1]-1
end
