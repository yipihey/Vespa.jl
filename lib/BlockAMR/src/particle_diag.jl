# particle_diag.jl — in-pass reductions of the streamed particle store (l29 host-diagnostic reduction).
#
# The host diagnostics that feed the solution (tier-0 envelope -> Jeans region, DM core state -> time step) needed O(N) host gathers of the 1.3e9-particle store
# (~10 s + ~9 s per call at L29).  The streamed pass A already holds every tile on the device with its FINAL positions of the step, so the reductions ride on it:
#   * sums (centre) are tile-wise Float64 reductions;
#   * every order statistic is EXACT: a predicted band (previous call's value +- a margin) is collected on the device (values below the band are only counted),
#     the host selects the k-th element inside the band; a margin check proves that no element outside the band can be the k-th (else: nothing is returned and the
#     caller runs the original host algorithm, which also re-seeds the prediction).
# Results equal the host algorithm's: order statistics bit-for-bit, centres to the Float64 summation order (~1e-16 relative).

const _PDIAG = IdDict{Any,Any}()              # PStream -> PDiag
const _PD_SRC = IdDict{Any,Any}()             # PStream -> the fine_idx object the envelope mask was built from
_PDC_DBG = nothing
_pdc_bandvals(hz, d) = (ps = _PSTREAM[hz]; co = _PDIAG[ps].core; nb = Int(Array(co.cnt)[d]); Array(view(co.bandm, (d - 1) * co.cap + 1:(d - 1) * co.cap + nb)))
const _HF_POOL = IdDict{Any,Any}()          # PStream -> persistent device tile buffers of the HF sweep cache (x, y, z per slot)
const _PS_MOVES = IdDict{Any,Int}()           # PStream -> number of passes that consumed position-moving pending ops (stamp of the in-pass records)
@inline _ps_moves_count(ps) = get(_PS_MOVES, ps, 0)
@inline _ps_note_moves!(ps) = (_PS_MOVES[ps] = get(_PS_MOVES, ps, 0) + 1; nothing)
_passdiag_on() = get(ENV, "BAM_PASSDIAG", "1") != "0"
_pdwhy(args...) = (get(ENV, "BAM_PDVERBOSE", "0") == "1" && (println(stderr, "   PDWHY ", args...); flush(stderr)); nothing)

# membership of a particle subset (tier-0 envelope set / DM core set) by store slot: a host UInt8 array uploaded tile by tile (nothing = the whole store)
struct PDMask
    host::Union{Nothing,Vector{UInt8}}
    nmem::Int
    key::NTuple{6,Int}
    refidx::Vector{Int}           # the first <=1000 member indices (original order of the subset): the reference of the envelope
end
_pdkey0(idx) = isempty(idx) ? (0, 0, 0, 0) : (length(idx), Int(idx[1]), Int(idx[end]), Int(idx[(length(idx) + 1) ÷ 2]))
# M17: the mask is by STORE SLOT, so it is only valid for the order of the store it was built for: the key carries the sort epoch of the PSG sorts
# (every `_psg_sort!` / incremental re-sort bumps `stats[:sorts]`; an unsort flips `ids`).  Before, a mask cached before the first sort of a streamed-grid run
# (step 1201 of the L28 restart) was reused on the permuted store: the device HF core velocity then averaged a wrong particle set (n 70528565 vs 70642367).
function _pdkey(ps::PStream, idx)
    g = _psg(ps)
    ep = g === nothing ? (0, 0) : (Int(get(g.stats, :sorts, 0.0)), g.ids === nothing ? 0 : 1)
    return (_pdkey0(idx)..., ep...)
end
function _pd_mask(ps::PStream, idx)
    n = ps.main.n
    ri = Int[Int(idx[i]) for i in 1:min(1000, length(idx))]
    if length(idx) == n && (n == 0 || (idx isa UnitRange && first(idx) == 1))
        return PDMask(nothing, n, _pdkey(ps, idx), ri)
    end
    sl = _psg_slots_t(ps, idx)                      # M17: original index -> store slot (identity on an unsorted store): sorted (S8) stores are supported
    m = zeros(UInt8, n)
    nt = Threads.nthreads(); ch = cld(length(sl), nt)
    Threads.@threads :static for t in 1:nt
        @inbounds for a in (t - 1) * ch + 1:min(length(sl), t * ch); m[sl[a]] = 0x01; end
    end
    return PDMask(m, count(!iszero, m), _pdkey(ps, idx), ri)
end
"mask for `idx`, reusing `old` when it is the same subset"
function _pd_mask_cached(ps::PStream, old, idx)
    (old !== nothing && old.key == _pdkey(ps, idx)) && return old
    return _pd_mask(ps, idx)
end
"upload the membership of tile `r` into the device buffer `buf` (returns the device view, or nothing for the whole store)"
function _pd_tile_mask!(mk::PDMask, buf, r::UnitRange{Int}, n::Int)
    mk.host === nothing && return nothing
    v = view(buf, 1:n); copyto!(v, 1, mk.host, first(r), n)
    return v
end

mutable struct PDiag
    mask::Any                     # PDMask of the envelope subset
    mtile::Any                    # device UInt8 tile buffer
    cap::Int
    # tile work buffers (device, Float32, length = tile)
    rx::Any; ry::Any; rz::Any; d2::Any
    # per-tile reductions (device)
    sums::Any                     # 3 x ntile Float64: sum of the relative coordinates
    below::Any                    # ntile Float64: count(d2 < lo2)
    cnt::Any                      # 1 Int32: band fill counter
    band::Any                     # 3 x cap Float32: relative coordinates of the band members
    # the pass in progress / the record of the last pass
    q::Float64
    ref::NTuple{3,Float32}
    est::NTuple{3,Float32}
    lo2::Float32; hi2::Float32
    stamp::Int                    # _ps_moves_count when the record was taken (-1 = none)
    # prediction (previous result)
    seeded::Bool
    center::NTuple{3,Float64}     # Float64(ref) + mean(rel), the envelope centre
    r::Float64                    # envelope radius
    w::Float64                    # relative band half-width
    n_ok::Int; n_fail::Int
    env_on::Bool                  # the envelope is computed in the pass in progress
    cprev::NTuple{3,Float64}; rprev::Float64; have_prev::Bool    # previous record (linear extrapolation of the centre and radius)
    cpred::NTuple{3,Float64}; rpred::Float64
    core::Any                     # PDCore or nothing
end

function _pd_get!(ps::PStream, q::Real)
    pd = get(_PDIAG, ps, nothing)
    if pd === nothing
        be = ps.be; nt = cld(ps.main.n, ps.tile); cap = 1 << 24
        Z(T, n) = device_zeros(be, T, (n,))
        pd = PDiag(nothing, Z(UInt8, ps.tile), cap, Z(Float32, ps.tile), Z(Float32, ps.tile), Z(Float32, ps.tile), Z(Float32, ps.tile), Z(Float64, 3 * nt), Z(Float64, nt), Z(Int32, 1), Z(Float32, 3 * cap),
                   Float64(q), (0f0, 0f0, 0f0), (0f0, 0f0, 0f0), 0f0, 0f0, -1, false, (0.0, 0.0, 0.0), 0.0, 0.005, 0, 0, false, (0.0, 0.0, 0.0), 0.0, false, (0.0, 0.0, 0.0), 0.0, nothing)
        _PDIAG[ps] = pd
    end
    return pd
end

@kernel function _pd_band_k!(cnt, band, @Const(d2), @Const(rx), @Const(ry), @Const(rz), lo2::Float32, hi2::Float32, cap::Int32)
    p = @index(Global)
    @inbounds begin
        d = d2[p]
        if d >= lo2 && d <= hi2
            i = KA.@atomic cnt[1] += Int32(1)
            if i <= cap
                j = 3 * (Int(i) - 1)
                band[j + 1] = rx[p]; band[j + 2] = ry[p]; band[j + 3] = rz[p]
            end
        end
    end
end

"the reference of the envelope: the Float32 mean of the first 1000 particles (original order) — what `tier0_envelope` uses — with the pending ops applied to the gathered subset"
function _pd_ref(hz, ps::PStream, refidx)
    n = length(refidx)
    xs = hz_gather_host_cur(hz, (:px, :py, :pz), refidx)
    return ntuple(d -> Float32(sum(identity, view(xs[d], 1:n)) / n), 3)
end

"""
    _pd_begin!(hz, ps) -> PDiag or nothing

Called by pass A right before the tile loop.  Returns the armed state when the in-pass envelope is enabled, seeded (a previous exact result exists) and this pass moves the particles
(or no valid record exists); `nothing` otherwise (the host path runs).
"""
function _pd_begin!(hz, ps::PStream, mv::Bool)
    _passdiag_on() || return nothing
    pd = get(_PDIAG, ps, nothing)
    pd === nothing && return nothing
    (ps.pb !== nothing && ps.pb.active) && return nothing
    mc = _ps_moves_count(ps)
    env = pd.seeded && pd.mask !== nothing && (mv || pd.stamp != mc)
    co = pd.core; coreon = co !== nothing && co.armed && co.seeded && (mv || co.stamp != mc)
    (env || coreon) || return nothing
    pd.env_on = env
    if env
        ref = _pd_ref(hz, ps, pd.mask.refidx)
        c = pd.have_prev ? ntuple(d -> 2 * pd.center[d] - pd.cprev[d], 3) : pd.center
        rp = pd.have_prev ? 2 * pd.r - pd.rprev : pd.r
        pd.cpred = c; pd.rpred = rp
        est = ntuple(d -> Float32(c[d] - Float64(ref[d])), 3)
        lo = rp * (1 - pd.w); hi = rp * (1 + pd.w)
        pd.ref = ref; pd.est = est; pd.lo2 = Float32(lo^2); pd.hi2 = Float32(hi^2)
        fill!(pd.cnt, Int32(0)); fill!(pd.sums, 0.0); fill!(pd.below, 0.0)
        pd.stamp = -1
    end
    coreon ? _pdc_begin!(co) : (co === nothing || (co.on = false))
    return pd
end

"One tile of pass A (positions final): relative coordinates, Float64 sums, below-band counts, band members."
function _pd_tile!(ps::PStream, pd::PDiag, t, r::UnitRange{Int}, k::Int, n::Int)
    be = ps.be
    px, py, pz = t[:px], t[:py], t[:pz]
    (pd.core !== nothing && pd.core.on) && _pdc_tile!(ps, pd.core, t, r, k, n)
    pd.env_on || return nothing
    rx = view(pd.rx, 1:n); ry = view(pd.ry, 1:n); rz = view(pd.rz, 1:n); d2 = view(pd.d2, 1:n)
    r1, r2_, r3 = pd.ref
    if ps.comp
        rx .= (px .- r1) .+ t[:cx]; ry .= (py .- r2_) .+ t[:cy]; rz .= (pz .- r3) .+ t[:cz]
    else
        rx .= px .- r1; ry .= py .- r2_; rz .= pz .- r3
    end
    mt = _pd_tile_mask!(pd.mask, pd.mtile, r, n)
    if mt !== nothing                                  # non-members: zero in the sums, +Inf distance (never below / in the band)
        rx .= ifelse.(mt .!= 0x00, rx, 0f0); ry .= ifelse.(mt .!= 0x00, ry, 0f0); rz .= ifelse.(mt .!= 0x00, rz, 0f0)
    end
    for (d, rr) in enumerate((rx, ry, rz)); j = 3 * (k - 1) + d; _devreduce!(view(pd.sums, j:j), Float64, +, rr); end
    e1, e2, e3 = pd.est
    d2 .= (rx .- e1) .^ 2 .+ (ry .- e2) .^ 2 .+ (rz .- e3) .^ 2
    mt === nothing || (d2 .= ifelse.(mt .!= 0x00, d2, Inf32))
    lo2 = pd.lo2; hi2 = pd.hi2
    _devreduce!(view(pd.below, k:k), x -> Float64(x < lo2), +, d2)
    _pd_band_k!(be)(pd.cnt, pd.band, d2, rx, ry, rz, lo2, hi2, Int32(pd.cap); ndrange = n)
    return nothing
end

"The pass is over: stamp the record."
function _pd_end!(ps::PStream, pd::PDiag)
    mc = _ps_moves_count(ps)
    pd.env_on && (pd.stamp = mc)
    (pd.core !== nothing && pd.core.on) && (pd.core.stamp = mc; pd.core.on = false)
    pd.env_on = false
    return nothing
end

"""
    pass_envelope(hz; q) -> (; center, r, n) or nothing

The tier-0 envelope of the streamed particles from the in-pass record of the last pass A (exact order statistic, see the file header); `nothing` = no valid record / margin check failed
(the caller falls back to the host algorithm and calls `pass_envelope_seed!`).
"""
function pass_envelope(hz; q::Real = 0.99, src = nothing)
    ps = get(_PSTREAM, hz, nothing); ps === nothing && return nothing
    get(_PD_SRC, ps, nothing) === src || return _pdwhy("envelope: subset object changed")
    pd = get(_PDIAG, ps, nothing)
    (pd === nothing || !pd.seeded || pd.q != Float64(q)) && return _pdwhy("envelope: not seeded ", pd === nothing ? "nopd" : (pd.seeded, pd.q, q))
    (pd.stamp == _ps_moves_count(ps) && !_ps_moves(ps) && !(ps.pb !== nothing && ps.pb.active)) || return _pdwhy("envelope: stale record stamp=", pd.stamp, " moves=", _ps_moves_count(ps), " pendmoves=", _ps_moves(ps), " pb=", ps.pb !== nothing)
    n = pd.mask.nmem; ntile = cld(ps.main.n, ps.tile)
    KA.synchronize(ps.be)
    msum = zeros(3); sm = Array(pd.sums)
    for t in 1:ntile, d in 1:3; msum[d] += sm[3 * (t - 1) + d]; end
    mrel = msum ./ n
    nbelow = round(Int, sum(Array(pd.below)))
    nband = Int(Array(pd.cnt)[1])
    kq = clamp(ceil(Int, q * n), 1, n)
    if nband > pd.cap          # band too wide for the buffer: narrow it (proportionally), the host path re-seeds
        pd.n_fail += 1; pd.seeded = false; pd.have_prev = false; pd.w = max(pd.w * 0.5 * pd.cap / nband, 5e-5)
        return _pdwhy("envelope: band overflow nband=", nband, " -> w=", pd.w)
    end
    ok = true
    j = kq - nbelow
    v = Float32(NaN); δ = NaN
    if ok && 1 <= j <= nband
        bd = Array(view(pd.band, 1:3 * nband))
        ma = Float32(mrel[1]); mb = Float32(mrel[2]); mc = Float32(mrel[3])
        r2 = Vector{Float32}(undef, nband)
        @inbounds for i in 1:nband; r2[i] = (bd[3i - 2] - ma)^2 + (bd[3i - 1] - mb)^2 + (bd[3i] - mc)^2; end
        v = partialsort!(r2, j)
        # margin proof: |r_true - r_est| <= |c_true - c_est| for every particle (triangle inequality), so everything counted below the band has r_true <= sqrt(lo2) + δ' < sqrt(v),
        # everything above has r_true >= sqrt(hi2) - δ' > sqrt(v): the j-th band member is the kq-th of all.  δ' also absorbs the Float32 rounding of the classification.
        δ = sqrt((Float64(ma) - Float64(pd.est[1]))^2 + (Float64(mb) - Float64(pd.est[2]))^2 + (Float64(mc) - Float64(pd.est[3]))^2)
        rl = sqrt(Float64(pd.lo2)); rh = sqrt(Float64(pd.hi2)); δp = δ + 1e-5 * rh
        rv = sqrt(Float64(v))
        ok = (nbelow == 0 || rl + δp < rv) && (nbelow + nband == n || rv < rh - δp)
        (nbelow + nband == n) && (ok = ok && true)
    else
        ok = false
    end
    if !ok
        pd.n_fail += 1; pd.w = min(2 * pd.w + 0.01, 0.5); pd.seeded = false; pd.have_prev = false      # re-seeded by the host fallback
        return _pdwhy("envelope: margin/band failed nband=", nband, " nbelow=", nbelow, " j=", j, " n=", n, " δ=", δ, " lo2=", pd.lo2, " hi2=", pd.hi2)
    end
    pd.n_ok += 1
    _pdwhy("envelope hit: nband=", nband, " nbelow=", nbelow, " w=", pd.w)
    r = sqrt(Float64(v))
    center = ntuple(d -> Float64(pd.ref[d]) + mrel[d], 3)
    # adapt the band: the motion of the centre and of the radius since the last call, generously
    resid = sqrt(sum(d -> (center[d] - pd.cpred[d])^2, 1:3)) + abs(r - pd.rpred)      # miss of the linear prediction
    pd.w = clamp(8 * resid / max(r, 1e-30) + 1e-4, 1e-4, 0.2)
    pd.cprev = pd.center; pd.rprev = pd.r; pd.have_prev = true
    pd.center = center; pd.r = r
    return (; center, r, n)
end

"Seed / re-seed the prediction of the in-pass envelope with an exact (host) result."
function pass_envelope_seed!(hz, e; q::Real = 0.99, idx = nothing, src = nothing)
    ps = get(_PSTREAM, hz, nothing); (ps === nothing || !_passdiag_on()) && return nothing
    pd = _pd_get!(ps, q)
    idx === nothing && (idx = 1:ps.main.n)
    mk = _pd_mask_cached(ps, pd.mask, idx)
    mk === nothing && return nothing
    pd.mask = mk; _PD_SRC[ps] = src
    # keep the motion of the previous record after a failed (re-seeded) call, as pass_core_seed! does: without it the next prediction has no velocity term, the band misses again at large dlna,
    # and the host fallback (~7 s/step at L29) repeats every step
    hadp = pd.r > 0 && all(isfinite, pd.center)
    pd.q = Float64(q); pd.cprev = hadp ? pd.center : e.center; pd.rprev = hadp ? pd.r : e.r; pd.center = e.center; pd.r = e.r; pd.seeded = true; pd.stamp = -1; pd.have_prev = hadp
    return nothing
end


# ── DM core state (core_state feeds the time step through rho10): exact medians + r10 from the same pass ───────────────────────────────────
mutable struct PDCore
    mask::Any; mtile::Any
    cap::Int
    armed::Bool; seeded::Bool; on::Bool
    stamp::Int
    # prediction
    c::NTuple{3,Float64}; cprev::NTuple{3,Float64}; r10::Float64      # r10 in BOX units
    wm::NTuple{3,Float64}          # half-width of the median bands (box units)
    wr::Float64                    # relative half-width of the r10 band
    # pass in progress
    lo::NTuple{3,Float32}; hi::NTuple{3,Float32}; est::NTuple{3,Float32}; lo2::Float32; hi2::Float32
    d2::Any
    below::Any                     # (3 + 1) x ntile Float64
    cnt::Any                       # 4 Int32
    bandm::Any                     # 3 x cap Float32 (coordinate bands)
    bandr::Any                     # 3 x cap Float32 (r10 band triples)
    n_ok::Int; n_fail::Int
end
function _pdc_get!(ps::PStream)
    pd = _pd_get!(ps, 0.99)
    if pd.core === nothing
        be = ps.be; nt = cld(ps.main.n, ps.tile); cap = 1 << 24
        Z(T, n) = device_zeros(be, T, (n,))
        pd.core = PDCore(nothing, Z(UInt8, ps.tile), cap, false, false, false, -1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0), 0.0,
                         (0f0, 0f0, 0f0), (0f0, 0f0, 0f0), (0f0, 0f0, 0f0), 0f0, 0f0, Z(Float32, ps.tile), Z(Float64, 4 * nt), Z(Int32, 4), Z(Float32, 3 * cap), Z(Float32, 3 * cap), 0, 0)
    end
    return pd.core
end
"Arm the in-pass core state for the NEXT step's pass A (call before the step whose result `core_state` will read)."
function arm_core_state!(hz)
    ps = get(_PSTREAM, hz, nothing); (ps === nothing || !_passdiag_on()) && return nothing
    _pdc_get!(ps).armed = true; return nothing
end
function _pdc_begin!(co::PDCore)
    p = co.c
    # linear extrapolation of the median (the bulk motion is smooth), the band half-width adapts to the residual
    pe = ntuple(d -> p[d] + (p[d] - co.cprev[d]), 3)
    pe = all(isfinite, pe) ? pe : p
    co.lo = ntuple(d -> Float32(pe[d] - co.wm[d]), 3); co.hi = ntuple(d -> Float32(pe[d] + co.wm[d]), 3)
    co.est = ntuple(d -> Float32(pe[d]), 3)
    lo = co.r10 * (1 - co.wr); hi = co.r10 * (1 + co.wr)
    co.lo2 = Float32(lo^2); co.hi2 = Float32(hi^2)
    fill!(co.cnt, Int32(0)); fill!(co.below, 0.0)
    co.on = true
    return nothing
end
@kernel function _pdc_bandm_k!(cnt, band, @Const(x), lo::Float32, hi::Float32, cap::Int32, off::Int32, slot::Int32)
    p = @index(Global)
    @inbounds begin
        v = x[p]
        if v >= lo && v <= hi
            i = KA.@atomic cnt[slot] += Int32(1)
            i <= cap && (band[Int(off) + Int(i)] = v)
        end
    end
end
function _pdc_tile!(ps::PStream, co::PDCore, t, r::UnitRange{Int}, k::Int, n::Int)
    be = ps.be
    X = (t[:px], t[:py], t[:pz])
    mt = _pd_tile_mask!(co.mask, co.mtile, r, n)
    for d in 1:3
        lo = co.lo[d]; hi = co.hi[d]
        if mt === nothing
            _devreduce!(view(co.below, (4 * (k - 1) + d):(4 * (k - 1) + d)), x -> Float64(x < lo), +, X[d])
            _pdc_bandm_k!(be)(co.cnt, co.bandm, X[d], lo, hi, Int32(co.cap), Int32((d - 1) * co.cap), Int32(d); ndrange = n)
        else
            xm = view(co.d2, 1:n); xm .= ifelse.(mt .!= 0x00, X[d], Inf32)     # non-members: +Inf (neither below nor in the band)
            _devreduce!(view(co.below, (4 * (k - 1) + d):(4 * (k - 1) + d)), x -> Float64(x < lo), +, xm)
            _pdc_bandm_k!(be)(co.cnt, co.bandm, xm, lo, hi, Int32(co.cap), Int32((d - 1) * co.cap), Int32(d); ndrange = n)
        end
    end
    e1, e2, e3 = co.est
    d2 = view(co.d2, 1:n)
    d2 .= (X[1] .- e1) .^ 2 .+ (X[2] .- e2) .^ 2 .+ (X[3] .- e3) .^ 2
    mt === nothing || (d2 .= ifelse.(mt .!= 0x00, d2, Inf32))
    lo2 = co.lo2; hi2 = co.hi2
    _devreduce!(view(co.below, (4 * (k - 1) + 4):(4 * (k - 1) + 4)), x -> Float64(x < lo2), +, d2)
    _pd_band_k!(be)(view(co.cnt, 4:4), co.bandr, d2, X[1], X[2], X[3], lo2, hi2, Int32(co.cap); ndrange = n)
    return nothing
end

"""
    pass_core_state(hz; L, RCORE, ncore) -> (; r10, ρ10, c) or nothing

== the host `core_state_host` (medians of the coordinates, r10 = the (n÷10)-th smallest distance*L from the median centre), from the in-pass record of the last armed pass A
(only when the core is the WHOLE store: `ncore == n`).  Exact order statistics; `nothing` = no valid record / a margin check failed (the caller runs the host algorithm and seeds).
"""
function pass_core_state(hz; L::Real, RCORE::Real, ncore::Integer)
    ps = get(_PSTREAM, hz, nothing); ps === nothing && return nothing
    pd = get(_PDIAG, ps, nothing); (pd === nothing || pd.core === nothing) && return nothing
    co = pd.core; n = co.mask === nothing ? 0 : co.mask.nmem
    (co.seeded && ncore == n && co.stamp == _ps_moves_count(ps) && !_ps_moves(ps)) || return _pdwhy("core: seeded=", co.seeded, " ncore=", ncore, " n=", n, " stamp=", co.stamp, " moves=", _ps_moves_count(ps), " pend=", _ps_moves(ps), " armed=", co.armed)
    KA.synchronize(ps.be)
    nt = cld(ps.main.n, ps.tile)
    bl = Array(co.below); cnt = Array(co.cnt)
    nbelow = zeros(Int, 4); for t in 1:nt, d in 1:4; nbelow[d] += round(Int, bl[4 * (t - 1) + d]); end
    global _PDC_DBG = (; lo = co.lo, hi = co.hi, est = co.est, nbelow = copy(nbelow), cnt = copy(cnt), n, lo2 = co.lo2, hi2 = co.hi2)
    fail() = (_pdwhy("core: band/margin failed cnt=", cnt, " nbelow=", nbelow, " n=", n); co.n_fail += 1; co.seeded = false; co.wr = min(2 * co.wr + 0.01, 0.5); co.wm = ntuple(d -> min(2 * co.wm[d] + 1e-5, 0.1), 3); nothing)
    if any(d -> cnt[d] > co.cap, 1:4); co.n_fail += 1; co.seeded = false; co.wr = max(co.wr / 2, 1e-3); co.wm = ntuple(d -> co.wm[d] / 2, 3); return nothing; end
    k = (n + 1) ÷ 2; need = isodd(n) ? 1 : 2
    med = zeros(3)
    for d in 1:3
        nb = Int(cnt[d]); j = k - nbelow[d]
        (1 <= j && j + need - 1 <= nb) || return fail()
        v = Array(view(co.bandm, (d - 1) * co.cap + 1:(d - 1) * co.cap + nb))
        if need == 2
            ab = partialsort!(v, j:j + 1); a = ab[1]; b = ab[2]      # (partialsort!(v, j) leaves the tail unordered: its minimum is NOT the next order statistic)
        else
            a = partialsort!(v, j); b = a
        end
        med[d] = isodd(n) ? Float64(a) : (Float64(a) + Float64(b)) / 2
    end
    # r10 band: members' exact distances from the TRUE median centre, same Float64 expression as the host
    nb = Int(cnt[4]); k10 = max(2, n ÷ 10); j = k10 - nbelow[4]
    (1 <= j <= nb) || return fail()
    bd = Array(view(co.bandr, 1:3 * nb))
    r = Vector{Float64}(undef, nb)
    @inbounds for i in 1:nb; r[i] = sqrt((Float64(bd[3i - 2]) - med[1])^2 + (Float64(bd[3i - 1]) - med[2])^2 + (Float64(bd[3i]) - med[3])^2) * L; end
    r10 = partialsort!(r, j)
    δ = sqrt(sum(d -> (med[d] - Float64(co.est[d]))^2, 1:3))
    rl = sqrt(Float64(co.lo2)); rh = sqrt(Float64(co.hi2)); δp = δ + 1e-5 * rh
    s = r10 / L
    ok = (nbelow[4] == 0 || rl + δp < s) && (nbelow[4] + nb == n || s < rh - δp)
    ok || return fail()
    co.n_ok += 1
    c = (med[1], med[2], med[3])
    rb = r10 / L
    co.wr = clamp(6 * (δ + abs(rb - co.r10)) / max(rb, 1e-30) + 1e-3, 1e-3, 0.3)
    co.wm = ntuple(d -> clamp(6 * abs(c[d] - (2 * co.c[d] - co.cprev[d])) + 0.001 * rb, 0.001 * rb, 0.1), 3)
    co.cprev = co.c; co.c = c; co.r10 = rb; co.armed = false
    return (; r10, ρ10 = 0.1 * (RCORE / r10)^3, c)
end

"Seed / re-seed the in-pass core state with an exact (host) result (`L`: box length of the host's r10 scaling); disarms until the driver re-arms."
function pass_core_seed!(hz, st; L::Real, idx = nothing)
    ps = get(_PSTREAM, hz, nothing); (ps === nothing || !_passdiag_on()) && return nothing
    co = _pdc_get!(ps)
    idx === nothing && (idx = 1:ps.main.n)
    mk = _pd_mask_cached(ps, co.mask, idx); mk === nothing && return nothing
    co.mask = mk
    c = Tuple(Float64.(st.c)); rb = st.r10 / L
    co.cprev = any(!iszero, co.c) ? co.c : c; co.c = c; co.r10 = rb      # keep the motion of the previous record even after a failed (re-seeded) call
    if co.wm[1] == 0.0; co.wm = ntuple(_ -> 0.003 * rb, 3); co.wr = 0.01; end
    co.seeded = true; co.stamp = -1; co.armed = false
    return nothing
end

# ── HF core velocity: shrinking-sphere centre + mean velocity of the DM core as read-only tile passes (no host gather of the 1.3e9-particle core) ──
"""
    pass_core_vel(hz; c0, rad0, HF_R, ncore) -> (; c, n, v) or nothing

The shrinking-sphere core velocity of `dm_core_vel_host` (same radii, same predicates, positions/velocities with every pending op applied) from 3-4 read-only streamed passes over the
particle tiles, with Float64 sums/means (the host reference averages in Float32: agreement ~1e-6 of the sphere radius in the centre).  Core must be the whole store.
"""
function pass_core_vel(hz; c0, rad0::Real, HF_R::Real, idx)
    ps = get(_PSTREAM, hz, nothing); ps === nothing && return nothing
    (ps.pb !== nothing && ps.pb.active) && return nothing
    co = _pdc_get!(ps); mk = _pd_mask_cached(ps, co.mask, idx); mk === nothing && return _pdwhy("hf: no mask")
    co.mask = mk
    be = ps.be; nt = cld(ps.main.n, ps.tile)
    function loads_(needv)
        L, _ = _ps_pend_classes(ps)
        return unique(vcat(L, collect(_PS_X), needv ? collect(_PS_V) : Symbol[]))
    end
    # M17: ORDER-INDEPENDENT sums.  The member count and the sums are exact Int64 (fixed point: position terms (x - c)/rad and velocity terms v/vb scaled to
    # <= 2^nbits per particle, n <= 2^ceil(log2 n) members -> |sum| <= 2^60), so the result is a function of the particle SET only: the same bits for the resident store, the
    # PSG-sorted streamed store, any tile order, any reduction tree (the Float64 tile sums depended on the store order -> the HF frame boost differed between layouts).
    # vb: bound of the member velocities (code units); the velocity sweep also reduces max|v| and is repeated with a larger vb if it was exceeded.
    R = device_zeros(be, Int64, (5 * nt,))
    RV = device_zeros(be, Float32, (nt,))
    nbits = 60 - ceil(Int, log2(max(ps.main.n, 2)))
    vb = Ref(2.0^-8); vmaxr = Ref(0.0)
    pend0 = ps.pend
    if !any(op -> op[1] === :kick || op[1] === :binkick, pend0)      # :sub only changes the acceleration, which the read-only passes never use (no :kick after it): do not load it
        ps.pend = Any[op for op in pend0 if op[1] !== :sub]
    end
    try
    # Phase B: exact tile skipping.  Sweep 1 records the bounding box of the MEMBERS of every tile (min/max of the positions the sweeps see, pending ops applied); a later sweep never loads a tile whose
    # box lies outside its ball (such a tile contributes exactly zero to every sum).  Off for the lean store (virtual classes do not support per-tile plans): BAM_HFSKIP=0 disables.
    skipok = get(ENV, "BAM_HFSKIP", "1") != "0"
    bb = skipok ? device_zeros(be, Float32, (6 * nt,)) : nothing
    bbh = Ref{Any}(nothing); nskip = Ref(0)
    # Phase B / BAM_COMPACT: a COMPACT device member cache.  The shrinking balls are nested up to the (tiny) centre moves.  A sweep >= 2 that loads a tile compacts the MEMBERS inside its ball (positions
    # + the tile-local index, 16 B per member instead of 12 B x tile) into a device cache entry stamped with that ball; a later sweep whose ball lies inside the stamped ball (|c'-c| + r' <= r) reads the
    # entry from the device (no PCIe), a velocity sweep loads only V of the tile and gathers it at the stored indices, an entry with no members is never loaded, and an entry is re-compacted to the
    # smaller ball when that frees >= 30 % (the memory then admits more tiles).  Exact: a cached entry holds precisely the points the sweep would have loaded and kept (sums differ from the dense
    # tile reduction only by the Float64 summation order).  Only without pending ops; BAM_COMPACT=1 enables (BAM_HFCACHE=0 disables); budget BAM_HFCACHE_GB (default 12).
    capb = skipok && isempty(ps.pend) && get(ENV, "BAM_COMPACT", "0") == "1" && get(ENV, "BAM_HFCACHE", "1") != "0" ? parse(Float64, get(ENV, "BAM_HFCACHE_GB", "12")) * 2.0^30 : 0.0
    cache = Dict{Int,Any}(); cbytes = Ref(0.0); lastcnt = Ref(0.0); nact_last = Ref(1); full = Ref(false)
    centry_bytes(m) = 16.0 * m
    function sweep(c, rad2, needv)
        fill!(R, Int64(0)); fill!(RV, 0.0f0); tsw = time(); nskip[] = 0
        c1, c2, c3 = Float64(c[1]), Float64(c[2]), Float64(c[3]); rad_ = sqrt(rad2)
        mkbb = skipok && bbh[] === nothing
        ld_ = loads_(needv)
        d2t(k) = (b = bbh[]; j = 6 * (k - 1); d2 = 0.0;
                  for (q, cc) in enumerate((c1, c2, c3)); lo = Float64(b[j + q]); hi = Float64(b[j + 3 + q]); d = max(lo - cc, cc - hi, 0.0); d2 += d * d; end; d2)
        act = (skipok && bbh[] !== nothing) ? [k for k in 1:nt if d2t(k) < rad2 * (1 + 1e-9)] : nothing
        actset = act === nothing ? nothing : Set(act)
        inb(a, b, c_) = (da = Float64(a) - c1; db = Float64(b) - c2; dc = Float64(c_) - c3; da * da + db * db + dc * dc < rad2)
        sx = 2.0^nbits / rad_; sv = 2.0^nbits / vb[]
        fq(t_, sc) = unsafe_trunc(Int64, round(t_ * sc))
        function body(k, x, y, z, vv)
            j = 5 * (k - 1)
            _devreduce!(view(R, j + 1:j + 1), (a, b, c_) -> inb(a, b, c_) ? Int64(1) : Int64(0), +, x, y, z)
            if vv !== nothing
                _devreduce!(view(R, j + 2:j + 2), (a, b, c_, v) -> inb(a, b, c_) ? fq(Float64(v), sv) : Int64(0), +, x, y, z, vv[1])
                _devreduce!(view(R, j + 3:j + 3), (a, b, c_, v) -> inb(a, b, c_) ? fq(Float64(v), sv) : Int64(0), +, x, y, z, vv[2])
                _devreduce!(view(R, j + 4:j + 4), (a, b, c_, v) -> inb(a, b, c_) ? fq(Float64(v), sv) : Int64(0), +, x, y, z, vv[3])
                _devreduce!(view(RV, k:k), (a, b, c_, v1, v2, v3) -> inb(a, b, c_) ? max(abs(v1), abs(v2), abs(v3)) : 0.0f0, max, x, y, z, vv[1], vv[2], vv[3])
            else
                _devreduce!(view(R, j + 2:j + 2), (a, b, c_) -> inb(a, b, c_) ? fq(Float64(a) - c1, sx) : Int64(0), +, x, y, z)
                _devreduce!(view(R, j + 3:j + 3), (a, b, c_) -> inb(a, b, c_) ? fq(Float64(b) - c2, sx) : Int64(0), +, x, y, z)
                _devreduce!(view(R, j + 4:j + 4), (a, b, c_) -> inb(a, b, c_) ? fq(Float64(c_) - c3, sx) : Int64(0), +, x, y, z)
            end
        end
        # an entry serves this sweep when its stamped ball contains this one
        contained(e) = (dc_ = sqrt((c1 - e.c[1])^2 + (c2 - e.c[2])^2 + (c3 - e.c[3])^2); dc_ + rad_ <= e.r * (1 - 1e-9))
        function recompact!(k, e)                         # shrink the entry to this sweep's ball when that frees a lot
            e.m == 0 && return
            mk_ = map(inb, e.x, e.y, e.z); ix = findall(mk_); m2 = length(ix)
            m2 > 0.7 * e.m && return
            cbytes[] -= centry_bytes(e.m)
            cache[k] = (x = e.x[ix], y = e.y[ix], z = e.z[ix], ix = e.ix[ix], m = m2, c = (c1, c2, c3), r = rad_)
            cbytes[] += centry_bytes(m2); full[] = false
        end
        # tiles served from the cache without any transfer (position-only sweeps)
        ncache = 0
        if act !== nothing && !needv
            for k in act
                e = get(cache, k, nothing)
                (e === nothing || !contained(e)) && continue
                e.m > 0 && body(k, e.x, e.y, e.z, nothing); ncache += 1
                recompact!(k, e)
            end
        end
        # tiles that will be inserted into the cache by this sweep (the nearest ones the budget admits; members per tile estimated from the previous sweep's count)
        ins = Set{Int}()
        if act !== nothing && !needv && capb > 0 && !full[]
            cand = [k for k in act if !(haskey(cache, k) && contained(cache[k]))]
            per = max(16.0 * (lastcnt[] / max(nact_last[], 1)), 16.0 * 1024)
            nfit = Int(clamp(floor(max(capb - cbytes[], 0.0) / per), 0, length(cand)))
            sort!(cand; by = d2t); for k in first(cand, nfit); push!(ins, k); end
        end
        cvk = collect(Symbol, _PS_V)
        plan = act === nothing ? nothing : (k -> begin
            if !(k in actset); nskip[] += 1; return nothing; end
            e = get(cache, k, nothing)
            if e !== nothing && contained(e)
                e.m == 0 && (nskip[] += 1; return nothing)
                return needv ? (cvk, Symbol[]) : (nskip[] += 1; nothing)
            end
            return (ld_, Symbol[])
        end)
        _ps_pass!(ps, ps.main, ld_, Symbol[]; tag = :ps_hf, plan = plan) do t, r, k
            n = length(r)
            e = get(cache, k, nothing)
            if e !== nothing && act !== nothing && contained(e)   # velocity sweep over a cached tile: positions from the cache, V gathered at the members
                if e.m > 0
                    vv = (view(t[:vx], 1:n)[e.ix], view(t[:vy], 1:n)[e.ix], view(t[:vz], 1:n)[e.ix])
                    body(k, e.x, e.y, e.z, vv)
                end
                return
            end
            _ps_apply_pending!(ps, t, n)
            x, y, z = t[:px], t[:py], t[:pz]
            mt = _pd_tile_mask!(mk, co.mtile, r, n)
            if mkbb
                for (q, a_) in enumerate((x, y, z))
                    amin = mt === nothing ? a_ : ifelse.(mt .!= 0x00, a_, Inf32); amax = mt === nothing ? a_ : ifelse.(mt .!= 0x00, a_, -Inf32)
                    _devreduce!(view(bb, 6 * (k - 1) + q:6 * (k - 1) + q), identity, min, amin)
                    _devreduce!(view(bb, 6 * (k - 1) + 3 + q:6 * (k - 1) + 3 + q), identity, max, amax)
                end
            end
            if mt !== nothing; x = ifelse.(mt .!= 0x00, x, Inf32); end          # non-members: +Inf never inside a sphere
            body(k, x, y, z, needv ? (t[:vx], t[:vy], t[:vz]) : nothing)
            if k in ins && !full[]
                try
                    ix = findall(map(inb, x, y, z)); m = length(ix)
                    if cbytes[] + centry_bytes(m) > capb
                        full[] = true
                    else
                        haskey(cache, k) && (cbytes[] -= centry_bytes(cache[k].m))
                        cache[k] = (x = x[ix], y = y[ix], z = z[ix], ix = Int32.(ix), m, c = (c1, c2, c3), r = rad_)
                        cbytes[] += centry_bytes(m)
                    end
                catch err
                    err isa OutOfMemoryError || (err isa ErrorException && occursin("memory", lowercase(err.msg))) || rethrow()
                    full[] = true                                  # out of device memory: the cache stops growing
                end
            end
        end
        KA.synchronize(be); h = Array(R); S = zeros(Int64, 4)
        for t in 1:nt, d in 1:4; S[d] += h[5 * (t - 1) + d]; end
        s = zeros(4); s[1] = Float64(S[1])
        if needv
            for d in 1:3; s[1 + d] = Float64(S[1 + d]) / sv; end                  # sum of v (exact integer / power of two)
            vmaxr[] = Float64(maximum(Array(RV)))
        else
            for d in 1:3; s[1 + d] = s[1] * (d == 1 ? c1 : d == 2 ? c2 : c3) + Float64(S[1 + d]) / sx; end     # sum of x = n c + (exact integer) / sx
        end
        mkbb && (bbh[] = Array(bb))
        !needv && (lastcnt[] = s[1]; nact_last[] = act === nothing ? nt : length(act))
        _pdwhy("hf sweep rad=", sqrt(rad2), " count=", s[1], " needv=", needv, " tiles skipped=", nskip[], " from cache=", ncache, " cached=", length(cache), "/", nt, " cache GB=", round(cbytes[] / 2.0^30, digits = 2), " t=", round(time() - tsw, digits = 3))
        return s            # count, sum1..3
    end
    c = collect(Float64.(c0)); rad = Float64(rad0)
    for _ in 1:40
        rad = max(HF_R, rad * 0.75)
        s = sweep(c, rad^2, false)
        s[1] < 50 && return nothing
        c = [s[2] / s[1], s[3] / s[1], s[4] / s[1]]
        rad <= HF_R && break
    end
    s = sweep(c, Float64(HF_R)^2, true)
    if vmaxr[] > vb[]                         # a member velocity beyond the fixed-point bound: repeat with a larger bound (power of two)
        vb[] = 2.0^ceil(log2(vmaxr[])); s = sweep(c, Float64(HF_R)^2, true)
    end
    s[1] < 1 && return nothing
    return (; c, n = Int(round(s[1])), v = ntuple(d -> s[1 + d] / s[1], 3))
    finally
        ps.pend = pend0
        @isdefined(cache) && empty!(cache)
    end
end
