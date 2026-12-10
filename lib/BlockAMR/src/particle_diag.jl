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
const _PS_MOVES = IdDict{Any,Int}()           # PStream -> number of passes that consumed position-moving pending ops (stamp of the in-pass records)
@inline _ps_moves_count(ps) = get(_PS_MOVES, ps, 0)
@inline _ps_note_moves!(ps) = (_PS_MOVES[ps] = get(_PS_MOVES, ps, 0) + 1; nothing)
_passdiag_on() = get(ENV, "BAM_PASSDIAG", "1") != "0"

mutable struct PDiag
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
end

function _pd_get!(ps::PStream, q::Real)
    pd = get(_PDIAG, ps, nothing)
    if pd === nothing
        be = ps.be; nt = cld(ps.main.n, ps.tile); cap = 1 << 23
        Z(T, n) = device_zeros(be, T, (n,))
        pd = PDiag(cap, Z(Float32, ps.tile), Z(Float32, ps.tile), Z(Float32, ps.tile), Z(Float32, ps.tile), Z(Float64, 3 * nt), Z(Float64, nt), Z(Int32, 1), Z(Float32, 3 * cap),
                   Float64(q), (0f0, 0f0, 0f0), (0f0, 0f0, 0f0), 0f0, 0f0, -1, false, (0.0, 0.0, 0.0), 0.0, 0.05, 0, 0)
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
function _pd_ref(hz, ps::PStream)
    n = min(ps.main.n, 1000)
    xs = hz_gather_host_cur(hz, (:px, :py, :pz), 1:n)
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
    (pd === nothing || !pd.seeded) && return nothing
    (ps.pb !== nothing && ps.pb.active) && return nothing
    (!mv && pd.stamp == _ps_moves_count(ps)) && return nothing        # a valid record of these positions exists already
    ref = _pd_ref(hz, ps)
    c = pd.center
    est = ntuple(d -> Float32(c[d] - Float64(ref[d])), 3)
    lo = pd.r * (1 - pd.w); hi = pd.r * (1 + pd.w)
    pd.ref = ref; pd.est = est; pd.lo2 = Float32(lo^2); pd.hi2 = Float32(hi^2)
    fill!(pd.cnt, Int32(0)); fill!(pd.sums, 0.0); fill!(pd.below, 0.0)
    pd.stamp = -1
    return pd
end

"One tile of pass A (positions final): relative coordinates, Float64 sums, below-band counts, band members."
function _pd_tile!(ps::PStream, pd::PDiag, t, k::Int, n::Int)
    be = ps.be
    px, py, pz = t[:px], t[:py], t[:pz]
    rx = view(pd.rx, 1:n); ry = view(pd.ry, 1:n); rz = view(pd.rz, 1:n); d2 = view(pd.d2, 1:n)
    r1, r2_, r3 = pd.ref
    if ps.comp
        rx .= (px .- r1) .+ t[:cx]; ry .= (py .- r2_) .+ t[:cy]; rz .= (pz .- r3) .+ t[:cz]
    else
        rx .= px .- r1; ry .= py .- r2_; rz .= pz .- r3
    end
    for (d, rr) in enumerate((rx, ry, rz)); j = 3 * (k - 1) + d; _devreduce!(view(pd.sums, j:j), Float64, +, rr); end
    e1, e2, e3 = pd.est
    d2 .= (rx .- e1) .^ 2 .+ (ry .- e2) .^ 2 .+ (rz .- e3) .^ 2
    lo2 = pd.lo2; hi2 = pd.hi2
    _devreduce!(view(pd.below, k:k), x -> Float64(x < lo2), +, d2)
    _pd_band_k!(be)(pd.cnt, pd.band, d2, rx, ry, rz, lo2, hi2, Int32(pd.cap); ndrange = n)
    return nothing
end

"The pass is over: stamp the record."
_pd_end!(ps::PStream, pd::PDiag) = (pd.stamp = _ps_moves_count(ps); nothing)

"""
    pass_envelope(hz; q) -> (; center, r, n) or nothing

The tier-0 envelope of the streamed particles from the in-pass record of the last pass A (exact order statistic, see the file header); `nothing` = no valid record / margin check failed
(the caller falls back to the host algorithm and calls `pass_envelope_seed!`).
"""
function pass_envelope(hz; q::Real = 0.99)
    ps = get(_PSTREAM, hz, nothing); ps === nothing && return nothing
    pd = get(_PDIAG, ps, nothing)
    (pd === nothing || !pd.seeded || pd.q != Float64(q)) && return nothing
    (pd.stamp == _ps_moves_count(ps) && !_ps_moves(ps) && !(ps.pb !== nothing && ps.pb.active)) || return nothing
    n = ps.main.n; ntile = cld(n, ps.tile)
    KA.synchronize(ps.be)
    msum = zeros(3); sm = Array(pd.sums)
    for t in 1:ntile, d in 1:3; msum[d] += sm[3 * (t - 1) + d]; end
    mrel = msum ./ n
    nbelow = round(Int, sum(Array(pd.below)))
    nband = Int(Array(pd.cnt)[1])
    kq = clamp(ceil(Int, q * n), 1, n)
    ok = nband <= pd.cap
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
        pd.n_fail += 1; pd.w = min(2 * pd.w + 0.01, 0.5); pd.seeded = false      # re-seeded by the host fallback
        return nothing
    end
    pd.n_ok += 1
    r = sqrt(Float64(v))
    center = ntuple(d -> Float64(pd.ref[d]) + mrel[d], 3)
    # adapt the band: the motion of the centre and of the radius since the last call, generously
    pd.w = clamp(4 * (δ + abs(r - pd.r)) / max(r, 1e-30) + 2e-3, 2e-3, 0.2)
    pd.center = center; pd.r = r
    return (; center, r, n)
end

"Seed / re-seed the prediction of the in-pass envelope with an exact (host) result."
function pass_envelope_seed!(hz, e; q::Real = 0.99)
    ps = get(_PSTREAM, hz, nothing); (ps === nothing || !_passdiag_on()) && return nothing
    pd = _pd_get!(ps, q)
    pd.q = Float64(q); pd.center = e.center; pd.r = e.r; pd.seeded = true; pd.stamp = -1
    return nothing
end
