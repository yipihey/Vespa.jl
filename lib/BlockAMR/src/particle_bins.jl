# particle_bins.jl — ADR-0009 S9: hierarchical (block) particle time steps for HybridZoom.
#
# `set_particle_bins!(hz; bmax, fac, qref, dlna_cap)` (opt-in, a PHYSICS change) turns the S4 machinery (`set_time_bins!`: a bin-b
# particle takes one KDK per 2^b base steps, drifting at constant momentum in between) into a self-adjusting scheme:
#
#   * bins are assigned from a local criterion tau_i = sqrt(eps_i/|a_i|) (eps_i = cell size of the finest block covering the particle,
#     a_i the peculiar acceleration incl. the dynamic-frame subtraction), relative to the qref-quantile tau_ref of the particle set
#     (the core particles that set the global rule):  bin_i = clamp(floor(log2(fac tau_i/tau_ref)), 0, B);
#   * B = min(bmax, floor(log2(dlna_cap/dlna_g))) with dlna_g the global step about to be taken: a bin-b step never exceeds dlna_cap;
#   * bins change ONLY at a rebin event = a global synchronisation (every 2^B base steps, all long steps end together);
#   * the dynamic frame uses per-bin sums S_b = sum_{i in b} m_i a_i refreshed when bin b synchronises (stale for the others);
#   * streamed particles: per-tile minimum bin; a tile that nobody in is active is not kicked, not gathered and not written back —
#     its positions are PREDICTED (x + v*sum df since its last write-back) for the deposit (drift on demand, "epoch" dfacc[k]).
#
# With bmax = 0, or while every bin is 0 (B = 0), no code of this file runs on the step path: bit-identical to the global KDK.

const _PBINS = IdDict{Any,Any}()

mutable struct PBins
    bmax::Int; fac::Float64; qref::Float64; dlna_cap::Float64
    B::Int                       # current period exponent (all bins <= B); a period = 2^B base steps
    n0::Int                      # hz.nstep at the start of the current period
    due::Bool                    # a rebin decision is due at the next step
    active::Bool                 # some bin >= 1 exists (else the plain global path)
    S::Matrix{Float64}           # 3 x 8: raw sum m*a per bin (dynamic frame)
    counts::Vector{Int}
    tmin::Vector{UInt8}          # streamed: minimum bin per tile
    dfacc::Vector{Float64}       # streamed: pending drift (box units) per tile since its last write-back
    gat::Vector{Bool}            # streamed: tile gathered in the last pass B
    gpartb::Any                  # streamed: device Float64 3*8*ntile partial sums
    lt_ref::Float64
    nrebin::Int
    steps::Int; actsum::Float64; tilesum::Float64      # statistics: steps taken, sum of active-particle fractions, of gathered-tile fractions
    log::Vector{Any}
    tau_ok::Bool                 # streamed: tau was computed in the last pass B (the rebin needs no extra pass)
    tmin_new::Vector{UInt8}; pending_new::Bool; init_sums::Bool
    dl::Float64                  # ln(a_next/a) of the step being taken
    gprev::Vector{Float64}       # in-core: the frame acceleration of the evaluation before the last one
    pds::Matrix{Float64}         # 3 x 8: frame momentum (after its K1) at the start of each bin's current long step
    cum::Matrix{Float64}         # 3 x 8: cumulative frame-relative drift correction per bin (box units)
    cum_e::Array{Float64,3}      # streamed: cum at each tile's last write-back
end

function _pb_check_hz(hz)
    get(_PSORT, hz, nothing) === nothing || get(_PSTREAM, hz, nothing) === nothing || error("set_particle_bins!: psort + streamed particles unsupported")
    get(_MEANACC, hz, false) && error("set_particle_bins!: incompatible with set_zero_mean_accel! (use the dynamic frame)")
    return nothing
end

"""
    set_particle_bins!(hz; bmax = 5, fac = 1.0, qref = 0.003, dlna_cap = 0.016) -> PBins | nothing

Opt-in hierarchical particle time steps (ADR-0009 S9); call between steps (any time before the first step is ideal).  `bmax = 0` is
a no-op (the global KDK, bit-identical).  `clear_particle_bins!(hz)` removes it (call at a synchronisation: `particle_bins_sync!`).
"""
function set_particle_bins!(hz::HybridZoom; bmax::Int = 5, fac::Real = 1.0, qref::Real = 0.003, dlna_cap::Real = 0.016)
    0 <= bmax <= 7 || error("set_particle_bins!: bmax is 0 … 7")
    clear_particle_bins!(hz)
    bmax == 0 && return nothing
    _pb_check_hz(hz)
    haskey(_DYNFRAME, hz) || error("set_particle_bins!: needs the dynamic frame (set_dynamic_frame!): inactive particles must follow the accelerating frame")
    np = hz_nparticles(hz)
    set_time_bins!(hz, zeros(Int, np))                           # all bin 0: the S4 storage (device array, or the host store's :bin)
    ps = get(_PSTREAM, hz, nothing)
    nt = ps === nothing ? 0 : cld(np, ps.tile)
    pb = PBins(bmax, Float64(fac), Float64(qref), Float64(dlna_cap), 0, hz.nstep, true, false, zeros(3, 8), [np, 0, 0, 0, 0, 0, 0, 0],
               zeros(UInt8, nt), zeros(nt), fill(true, nt), nothing, NaN, 0, 0, 0.0, 0.0, Any[], false, zeros(UInt8, nt), false, false, 0.0, zeros(3), zeros(3, 8), zeros(3, 8), zeros(3, 8, max(nt, 1)))
    if ps !== nothing
        ps.pb = pb
        pb.gpartb = device_zeros(ps.be, Float64, (3 * 8 * max(nt, 1),))
        haskey(ps.main.host, :tau) || (ps.main.host[:tau] = _st_host_alloc(ps.be, Float32, ps.main.n))
        haskey(ps.main.host, :bin2) || (ps.main.host[:bin2] = _st_host_alloc(ps.be, UInt8, ps.main.n))
    end
    _PBINS[hz] = pb
    return pb
end

function clear_particle_bins!(hz::HybridZoom)
    pb = get(_PBINS, hz, nothing)
    pb === nothing && return nothing
    ps = get(_PSTREAM, hz, nothing)
    ps === nothing || (_ps_flush!(ps); ps.pb = nothing)
    delete!(_PBINS, hz); clear_time_bins!(hz)
    if ps !== nothing
        delete!(ps.main.host, :bin); delete!(ps.main.host, :bin2); delete!(ps.main.host, :tau)
    end
    return nothing
end

"The bins as a host vector (original order, UInt8), or nothing."
function particle_bins(hz::HybridZoom)
    ps = get(_PSTREAM, hz, nothing)
    ps === nothing || return copy(ps.main.host[:bin])
    tb = get(_TIMEBINS, hz, nothing)
    return tb === nothing ? nothing : _orig_host(hz, tb.bin)
end

"The rebin log (one NamedTuple per rebin) and the run statistics of the particle bins of `hz`."
function particle_bins_report(hz::HybridZoom)
    pb = get(_PBINS, hz, nothing)
    pb === nothing && return nothing
    return (; log = pb.log, steps = pb.steps, mean_active = pb.steps == 0 ? NaN : pb.actsum / pb.steps,
            mean_gathered_tiles = pb.steps == 0 ? NaN : pb.tilesum / pb.steps, nrebin = pb.nrebin, B = pb.B, counts = copy(pb.counts))
end

# ── the criterion ──────────────────────────────────────────────────────────────────────────────────────────────────────────
@kernel function _pb_lt_k!(lt, @Const(plev), @Const(ax), @Const(ay), @Const(az), g::NTuple{3,Float32}, le::NTuple{32,Float32})
    p = @index(Global)
    @inbounds begin
        l = Int(plev[p]); l = l >= 32 ? 0 : l
        x = ax[p] - g[1]; y = ay[p] - g[2]; z = az[p] - g[3]
        a2 = x * x + y * y + z * z
        lt[p] = le[l + 1] - 0.25f0 * log2(a2 + 1.0f-30)           # log2 tau = 0.5 log2 eps - 0.25 log2 a^2
    end
end
_pb_le(hier) = ntuple(l -> Float32(0.5 * log2(level_dx(hier, l - 1))), 32)

# quantile q of the finite values of `lt` (host, threaded histogram of 2^16 buckets between the extrema)
function _pb_quantile(lt::AbstractVector{Float32}, q::Real)
    nt = Threads.nthreads(); n = length(lt); ch = cld(n, nt)
    lo = fill(Inf32, nt); hi = fill(-Inf32, nt)
    Threads.@threads :static for t in 1:nt
        a = Inf32; b = -Inf32
        @inbounds for i in ((t - 1) * ch + 1):min(n, t * ch)
            v = lt[i]; isfinite(v) || continue
            v < a && (a = v); v > b && (b = v)
        end
        lo[t] = a; hi[t] = b
    end
    mn = minimum(lo); mx = maximum(hi)
    (isfinite(mn) && mx > mn) || return Float64(isfinite(mn) ? mn : 0.0)
    nb = 1 << 16; w = (mx - mn) / nb
    H = zeros(Int, nb, nt)
    Threads.@threads :static for t in 1:nt
        @inbounds for i in ((t - 1) * ch + 1):min(n, t * ch)
            v = lt[i]; isfinite(v) || continue
            H[clamp(unsafe_trunc(Int, (v - mn) / w) + 1, 1, nb), t] += 1
        end
    end
    tot = sum(H); target = q * tot; c = 0
    for b in 1:nb
        c += sum(@view H[b, :])
        c >= target && return Float64(mn) + (b - 1) * Float64(w)           # lower edge of the bucket: conservative (finer bins)
    end
    return Float64(mx)
end

_pb_choose_B(pb::PBins, a, a_next) = _pb_choose_B_dl(pb, log(a_next / a))
_pb_choose_B_dl(pb::PBins, dl) = dl <= 0 ? 0 : min(pb.bmax, max(0, floor(Int, log2(pb.dlna_cap / dl) + 1e-9)))

# per-bin sums of the raw acceleration for the dynamic frame
_pb_need_sums(hz) = (d = get(_DYNFRAME, hz, nothing); d !== nothing && d.source !== :l1)
_pb_gL(hz) = (d = get(_DYNFRAME, hz, nothing); d === nothing ? zeros(3) : [Float64(Float32(d.g[c] / hz.L)) for c in 1:3])

_free_hint(args...) = nothing
CUDA_free_hint(args...) = _free_hint(args...)
# ── the accelerating frame ───────────────────────────────────────────────────────────────────────────────────────────────
# A particle between its kicks has constant WORLD momentum p, but the stored v' = (p - pd_s)/L is relative to the frame momentum at the start
# of its long step; the frame accelerates (pd_j), so its frame-relative drift per base step is df (v' + (pd_s - pd_j)/L): the extra uniform
# shift df (pd_s - pd_j)/L is accumulated per bin (cum) and applied to inactive particles (in-core: each step; streamed: lazily per tile).
@kernel function _pfshift_k!(px, py, pz, cx, cy, cz, @Const(bin), s::NTuple{24,Float32})
    p = @index(Global)
    @inbounds begin
        b = Int(bin[p]) * 3
        px[p], cx[p] = _cdrift(px[p], cx[p], s[b + 1])
        py[p], cy[p] = _cdrift(py[p], cy[p], s[b + 2])
        pz[p], cz[p] = _cdrift(pz[p], cz[p], s[b + 3])
    end
end
@kernel function _pfshift_nc_k!(px, py, pz, @Const(bin), s::NTuple{24,Float32})
    p = @index(Global)
    @inbounds begin
        b = Int(bin[p]) * 3
        px[p] = mod(px[p] + s[b + 1], 1.0f0); py[p] = mod(py[p] + s[b + 2], 1.0f0); pz[p] = mod(pz[p] + s[b + 3], 1.0f0)
    end
end
_pb_tuple24(M::AbstractMatrix) = ntuple(i -> Float32(M[(i - 1) % 3 + 1, (i - 1) ÷ 3 + 1]), 24)

# called right after the frame's K1 + drift: pd is the frame momentum used by this step's drift; returns the per-bin shifts of this step
function _pb_frame_update!(hz, pb::PBins, dyn, df)
    nl = hz.nstep - 1 - pb.n0                       # local index of the step being taken (hz.nstep was incremented)
    term = zeros(3, 8)
    for b in 0:pb.B
        nl % (1 << b) == 0 && (pb.pds[:, b + 1] .= dyn.pd)
        for c in 1:3
            term[c, b + 1] = df * (pb.pds[c, b + 1] - dyn.pd[c]) / hz.L / hz.hier.box
        end
    end
    pb.cum .+= term
    return term
end

# in-core: shift every particle by its bin's term (inactive particles; synchronised ones have term 0)
function _pb_incore_fshift!(hz, pb::PBins, term)
    tb = _TIMEBINS[hz]; be = hz.hier.be; P_ = hz.parts; s = _pb_tuple24(term)
    for r in ptile_ranges(length(P_.px))
        if hasproperty(P_, :cx)
            _pfshift_k!(be)(view(P_.px, r), view(P_.py, r), view(P_.pz, r), view(P_.cx, r), view(P_.cy, r), view(P_.cz, r), view(tb.bin, r), s; ndrange = length(r))
        else
            _pfshift_nc_k!(be)(view(P_.px, r), view(P_.py, r), view(P_.pz, r), view(tb.bin, r), s; ndrange = length(r))
        end
    end
    return nothing
end

# streamed tile: apply the pending shift (cum - cum_e[k]) with the tile's (old) bins
function _pb_fshift!(ps::PStream, pb::PBins, t, n::Int, k::Int)
    D = pb.cum .- view(pb.cum_e, :, :, k)
    any(!=(0.0), D) || return nothing
    s = _pb_tuple24(D)
    if ps.comp
        _pfshift_k!(ps.be)(t[:px], t[:py], t[:pz], t[:cx], t[:cy], t[:cz], t[:bin], s; ndrange = n)
    else
        _pfshift_nc_k!(ps.be)(t[:px], t[:py], t[:pz], t[:bin], s; ndrange = n)
    end
    return nothing
end

# ── in-core: rebin + sums ──────────────────────────────────────────────────────────────────────────────────────────────────
function _pb_rebin_maybe!(hz::HybridZoom, pb::PBins, a, a_next)
    (pb.due || hz.nstep - pb.n0 >= (1 << pb.B)) || return nothing
    haskey(_PSTREAM, hz) ? _pb_rebin_streamed!(hz, pb, a, a_next) : _pb_rebin_incore!(hz, pb, a, a_next)
    return nothing
end

function _pb_set_period!(hz, pb, B, counts, lt_ref)
    pb.B = B; pb.n0 = hz.nstep; pb.due = false; pb.counts .= counts; pb.lt_ref = lt_ref
    pb.active = any(>(0), @view counts[2:end])
    tb = _TIMEBINS[hz]
    _TIMEBINS[hz] = merge(tb, (n0 = hz.nstep, bmax = B, counts = copy(counts)))
    pb.nrebin += 1
    push!(pb.log, (; nstep = hz.nstep, a = hz.a, B, counts = copy(counts), lt_ref))
    return nothing
end

function _pb_rebin_incore!(hz::HybridZoom, pb::PBins, a, a_next)
    be = hz.hier.be; tb = _TIMEBINS[hz]
    B = _pb_choose_B(pb, a, a_next)
    np = length(hz.parts.px)
    if B == 0 || !pb.tau_ok            # as the streamed path: the criterion needs the evaluation at the period boundary (pass B) to have run with a predicted B > 0
        if pb.active
            fill!(tb.bin, 0x00)
        end
        _pb_set_period!(hz, pb, 0, [np, 0, 0, 0, 0, 0, 0, 0], NaN); pb.due = true      # decide again at the next step (no data work)
        return nothing
    end
    plev = device_zeros(be, UInt8, (np,))
    particle_levels!(hz.hier, hz.parts, plev; lmax_dm = hz.amr_levels > 0 ? min(hz.amr_levels, length(hz.hier.levels) - 1) : 0)
    lt = device_zeros(be, Float32, (np,))
    d_ = get(_DYNFRAME, hz, nothing)
    gq = d_ === nothing ? (0.0f0, 0.0f0, 0.0f0) : ntuple(c -> Float32(pb.gprev[c] / hz.L) - Float32(d_.g[c] / hz.L), 3)     # a_raw - g_prev/L, as the streamed pass B (which cannot know the new g)
    for r in ptile_ranges(np)
        _pb_lt_k!(be)(view(lt, r), view(plev, r), view(hz.ax, r), view(hz.ay, r), view(hz.az, r), gq, _pb_le(hz.hier); ndrange = length(r))
    end
    ref = _pb_quantile(to_host(lt), pb.qref)
    lf = Float32(log2(pb.fac)); rf = Float32(ref); Bf = Float32(B)
    tb.bin .= UInt8.(clamp.(floor.(ifelse.(isnan.(lt), 0.0f0, lt .- rf .+ lf)), 0.0f0, Bf))
    pb.tau_ok = false
    hb = to_host(tb.bin); counts = zeros(Int, 8); for v in hb; counts[Int(v) + 1] += 1; end
    CUDA_free_hint(plev, lt)
    _pb_set_period!(hz, pb, B, counts, ref)
    _pb_sums_init_incore!(hz, pb)
    return nothing
end

function _pb_sums_init_incore!(hz, pb)
    _pb_need_sums(hz) || return nothing
    tb = _TIMEBINS[hz]; gL = _pb_gL(hz)
    fill!(pb.S, 0.0)
    for b in 0:pb.B, (c, a) in enumerate((hz.ax, hz.ay, hz.az))
        g = gL[c]; bb = UInt8(b)
        pb.S[c, b + 1] = mapreduce((u, v, w) -> w == bb ? (Float64(u) + g) * Float64(v) : 0.0, +, a, hz.mass, tb.bin; init = 0.0)
    end
    return nothing
end

# the dynamic frame's external acceleration with stale sums for the bins that did not synchronise at this evaluation
function _pb_dyn_g_incore(hz::HybridZoom, pb::PBins)
    tb = _TIMEBINS[hz]; n_end = hz.nstep - pb.n0; wsum = _mass_sum(hz)
    for b in 0:pb.B
        n_end % (1 << b) == 0 || continue
        bb = UInt8(b)
        for (c, a) in enumerate((hz.ax, hz.ay, hz.az))
            pb.S[c, b + 1] = mapreduce((u, v, w) -> w == bb ? Float64(u) * Float64(v) : 0.0, +, a, hz.mass, tb.bin; init = 0.0)
        end
    end
    return [hz.L * sum(@view pb.S[c, :]) / wsum for c in 1:3]
end

# in-core mirror of the streamed pass B's `want_tau` (end of every step)
_pb_after_step!(hz, pb::PBins) = (pb.tau_ok = (!pb.active || (hz.nstep - pb.n0) % (1 << pb.B) == 0) && _pb_choose_B_dl(pb, pb.dl) > 0; nothing)

function _pb_account!(hz, pb::PBins, nloc::Int)
    pb.steps += 1
    np = sum(pb.counts)
    act = sum(pb.counts[b + 1] for b in 0:pb.B if nloc % (1 << b) == 0; init = 0)
    pb.actsum += act / max(np, 1)
    return nothing
end

# ── streamed particles ──────────────────────────────────────────────────────────────────────────────────────────────────
"Tile scratch: drift the tile's positions by `acc` (box units) with the stored velocity (predicted positions)."
function _pb_predict!(ps::PStream, t, n::Int, acc::Real)
    be = ps.be; c = Float32(acc)
    if ps.comp
        _pdrift_kc!(be)(t[:px], t[:py], t[:pz], t[:cx], t[:cy], t[:cz], t[:vx], t[:vy], t[:vz], c; ndrange = n)
    else
        _pdrift_k!(be)(t[:px], t[:py], t[:pz], t[:vx], t[:vy], t[:vz], c; ndrange = n)
    end
    return nothing
end

_pb_predict_tile!(ps, pb, t, n, k, acc) = (_pb_fshift!(ps, pb, t, n, k); _pb_predict!(ps, t, n, acc); nothing)

# what a tile does with the pending ops: (kicked, sub, acc)
function _pb_tile_state(ps::PStream, pb::PBins, k::Int)
    kicked = false; sub = false; acc = pb.dfacc[k]
    for op in ps.pend
        kind = op[1]
        if kind === :binkick
            m = Int(length(op) >= 3 ? pb.tmin_new[k] : pb.tmin[k]) + 1
            op[2][m] != 0 && (kicked = true)
        elseif kind === :kick
            kicked = true
        elseif kind === :sub
            pb.gat[k] && (sub = true)
        elseif kind === :drift
            acc += Float64(op[2])
        else
            error("particle bins: pending op $kind is not supported while bins are active")
        end
    end
    return kicked, sub, acc
end

# (loads, stores) of tile k for the pending ops; `base` = classes the caller needs anyway; materialize = write positions back
function _pb_plan(ps::PStream, pb::PBins, k::Int, base, materialize::Bool)
    kicked, sub, acc = _pb_tile_state(ps, pb, k)
    C = ps.comp ? collect(_PS_C) : Symbol[]
    if kicked
        return unique(vcat(base, collect(_PS_X), collect(_PS_V), collect(_PS_A), [:bin], pb.pending_new ? [:bin2, :mass] : Symbol[], C)),
               vcat(collect(_PS_V), collect(_PS_X), C, sub ? collect(_PS_A) : Symbol[])
    elseif acc != 0.0
        return unique(vcat(base, collect(_PS_X), collect(_PS_V), [:bin], C)), (materialize ? vcat(collect(_PS_X), C) : Symbol[])
    else
        return (isempty(base) ? nothing : (unique(vcat(base, collect(_PS_X))), Symbol[]))
    end
end

# apply the tile's pending ops to the loaded tile (the old velocity drifts first, then the kicks, then the new drifts)
function _pb_tile_apply!(ps::PStream, pb::PBins, t, n::Int, k::Int; materialize::Bool)
    be = ps.be; acc = pb.dfacc[k]; kicked = false
    (acc != 0.0 || any(op -> op[1] === :drift, ps.pend)) && _pb_fshift!(ps, pb, t, n, k)
    for op in ps.pend
        kind = op[1]
        if kind === :sub
            if pb.gat[k]
                s = op[2]; t[:ax] .-= s[1]; t[:ay] .-= s[2]; t[:az] .-= s[3]
                pb.init_sums && _pb_init_sums_tile!(pb, t, k, s)
            end
        elseif kind === :kick
            acc != 0.0 && (_pb_predict!(ps, t, n, acc); acc = 0.0)
            kicked = true
            _pkick_k!(be)(t[:vx], t[:vy], t[:vz], t[:ax], t[:ay], t[:az], op[2]; ndrange = n)
        elseif kind === :binkick
            new = length(op) >= 3
            m = Int(new ? pb.tmin_new[k] : pb.tmin[k]) + 1
            if op[2][m] != 0
                if acc != 0.0
                    _pb_predict!(ps, t, n, acc); acc = 0.0
                end
                kicked = true
                _pkick_bin_k!(be)(t[:vx], t[:vy], t[:vz], t[:ax], t[:ay], t[:az], new ? t[:bin2] : t[:bin], op[2]; ndrange = n)
            end
        elseif kind === :drift
            acc += Float64(op[2])
        end
    end
    acc != 0.0 && _pb_predict!(ps, t, n, acc)
    pb.dfacc[k] = (kicked || materialize) ? 0.0 : acc
    (kicked || materialize) && (pb.cum_e[:, :, k] .= pb.cum)
    return kicked
end

# raw per-bin sums of the new bins from the freshly subtracted accelerations (rebin step, pass A)
function _pb_init_sums_tile!(pb::PBins, t, k::Int, s)
    for b in 0:pb.B, (c, key) in enumerate(_PS_A)
        j = ((k - 1) * 8 + b) * 3 + c; g = Float64(s[c]); bb = UInt8(b)
        _devreduce!(view(pb.gpartb, j:j), (u, v, w) -> w == bb ? (Float64(u) + g) * Float64(v) : 0.0, +, t[key], t[:mass], t[:bin2])
    end
    return nothing
end

"Bring every streamed tile's positions to the present and apply the pending ops (bins active)."
function _pb_flush!(ps::PStream, pb::PBins; positions::Bool = false)
    pending = !isempty(ps.pend) && !(positions && !any(op -> op[1] === :drift, ps.pend))
    any(!=(0.0), pb.dfacc) || pending || return nothing
    UL = unique(vcat(collect(_PS_X), collect(_PS_V), collect(_PS_A), [:bin], ps.comp ? collect(_PS_C) : Symbol[]))
    US = unique(vcat(collect(_PS_V), collect(_PS_X), ps.comp ? collect(_PS_C) : Symbol[], collect(_PS_A)))
    _ps_pass!(ps, ps.main, UL, US; tag = :ps_flush, plan = k -> _pb_plan(ps, pb, k, Symbol[], true)) do t, r, k
        _pb_tile_apply!(ps, pb, t, length(r), k; materialize = true)
    end
    empty!(ps.pend)
    return nothing
end

function _pb_tiles_assign!(ps::PStream, pb::PBins)
    h = ps.main.host[:bin]; n = ps.main.n; tile = ps.tile; nt = length(pb.tmin)
    cnt = zeros(Int, 8, Threads.nthreads())
    Threads.@threads :static for t in 1:Threads.nthreads()
        ch = cld(nt, Threads.nthreads())
        for k in ((t - 1) * ch + 1):min(nt, t * ch)
            lo = (k - 1) * tile + 1; hi = min(n, k * tile); m = 0xff
            @inbounds for i in lo:hi
                b = h[i]; b < m && (m = b); cnt[Int(b) + 1, t] += 1
            end
            pb.tmin[k] = m
        end
    end
    return vec(sum(cnt; dims = 2))
end

function _pb_rebin_streamed!(hz::HybridZoom, pb::PBins, a, a_next)
    ps = _PSTREAM[hz]; n = ps.main.n
    B = _pb_choose_B(pb, a, a_next)
    if B == 0 || !pb.tau_ok
        if pb.active
            _ps_flush!(ps); _ps_sync!(ps)
            fill!(ps.main.host[:bin], 0x00); fill!(pb.tmin, 0x00); fill!(pb.dfacc, 0.0)
        end
        _pb_set_period!(hz, pb, 0, [n, 0, 0, 0, 0, 0, 0, 0], NaN); pb.due = true; pb.active = false
        return nothing
    end
    # tau was computed inside the last pass B (all tiles gathered at the period boundary): no extra pass over the particles
    tau = ps.main.host[:tau]; bin2 = ps.main.host[:bin2]
    ref = _pb_quantile(tau, pb.qref)
    lf = Float32(log2(pb.fac)); rf = Float32(ref); Bf = Float32(B)
    nt = Threads.nthreads(); ch = cld(n, nt)
    Threads.@threads :static for t in 1:nt
        @inbounds for i in ((t - 1) * ch + 1):min(n, t * ch)
            v = tau[i]
            bin2[i] = isnan(v) ? 0x00 : UInt8(clamp(floor(v - rf + lf), 0.0f0, Bf))
        end
    end
    # tile minima + counts of the NEW bins
    tile = ps.tile; ntl = length(pb.tmin_new); cnt = zeros(Int, 8, nt)
    Threads.@threads :static for t in 1:nt
        c2 = cld(ntl, nt)
        for k in ((t - 1) * c2 + 1):min(ntl, t * c2)
            lo = (k - 1) * tile + 1; hi = min(n, k * tile); m = 0xff
            @inbounds for i in lo:hi
                b = bin2[i]; b < m && (m = b); cnt[Int(b) + 1, t] += 1
            end
            pb.tmin_new[k] = m
        end
    end
    counts = vec(sum(cnt; dims = 2))
    _pb_set_period!(hz, pb, B, counts, ref)           # sets active; the step pushes its K1 with the new bins (tagged), pass A swaps bins
    pb.tau_ok = false
    if !pb.active                                  # every new bin is 0: nothing to swap in, the plain path continues
        ps.main.host[:bin], ps.main.host[:bin2] = ps.main.host[:bin2], ps.main.host[:bin]; copyto!(pb.tmin, pb.tmin_new)
        return nothing
    end
    pb.pending_new = true
    if _pb_need_sums(hz)
        pb.init_sums = true; fill!(pb.gpartb, 0.0)
    end
    return nothing
end

# frame sums of the streamed pass B: partial sums of the bins that synchronise at this evaluation
function _pb_pass_b_sums!(t, pb::PBins, k::Int, abins)
    for b in abins, (c, key) in enumerate(_PS_A)
        j = ((k - 1) * 8 + b) * 3 + c; bb = UInt8(b)
        _devreduce!(view(pb.gpartb, j:j), (u, v, w) -> w == bb ? Float64(u) * Float64(v) : 0.0, +, t[key], t[:mass], t[:bin])
    end
    return nothing
end
function _pb_pass_b_finish!(pb::PBins, abins, ntile::Int)
    R = Array(sum(reshape(view(pb.gpartb, 1:3 * 8 * ntile), 3, 8, ntile); dims = 3))
    for b in abins, c in 1:3
        pb.S[c, b + 1] = R[c, b + 1, 1]
    end
    return [sum(@view pb.S[c, :]) for c in 1:3]
end
