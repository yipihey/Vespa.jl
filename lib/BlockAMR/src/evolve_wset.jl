# evolve_wset.jl — M21 S3b-2b: the nested DM working set of a root step of `gaszoom_evolve_step!(...; wset = true)` (SPEC.md Amendment 8, W1-W7; Amendment 5, D10).
#
# W1  l_w = the coarsest level >= 1 whose dt_need (gas, gravity and the crossing time of the particles it contains) is < the root step; none = path 2a (nothing here runs).
# W2  At t^n the particles that are in, or can reach during the root step, the region of level l_w are copied (order kept) with their g^n to the compact set W = P_{l_w}.  ACTIVE = contained in a level
#     >= l_w (owner = the finest containing level); PASSIVE = the others of W (owner 0, never stepped, predicted from t^n for the deposits).  All particles still take the root-step K1 + drift in
#     hz.parts; for W particles that is the prediction of x(t^{n+1}) used by the root solve and by the deposits of the levels < l_w.  Before the final solve the true x of the active ones is
#     written back to hz.parts, after K2 of the others their true v.
# W3  Selection (`_ws_select!`): the paths of the particles of the parent set over the step are known (reference state, owner time, v, g: x + v D + g S, as the D2 deposit); one margin per selection
#     m = max_p (|v| dD + |g| dS) + 2 cells + rounding; a particle is taken when its start point dilated by m meets a block of the region (cell list of supercells of side >= 2m), or when its owner is the child level
#     or finer.  Flag, prefix sum, ordered compaction on the device; no particle array goes to the host.
# W4  Nesting: at every step of a level l >= l_w with children, P_{l+1} is selected from P_l (after the rebuild, K1, drift, phi^{n+1}, K2 of the own particles) and the DMState is retargeted to it; after the
#     children the owner, x, v, g of the particles with owner > l are written back to P_l.  `nest = false` (test switch): P_l = W at every level.
# W5  (evolve_zoom.jl) with a refinement policy the levels > l_w are rebuilt at every step of their parent from the DM of P_l (evolve_rebuild!(...; dm)).
# W6  The kick of a particle gets the frame kick dv(t0, t1) of the gas; the stored g contains it (`_dm_kick!`, `_dmo_frame_k!`), so that the prediction does too.
# W7  Errors: a soft-tier particle in W, a particle array of another length / permuted between copy and write-back, a level >= l_w beyond hz.ldm, an empty set.
# Test support: `wcheck` (F2) deposits, at every solve time of a level >= l_w, ALL particles (the t^n snapshot, W entries replaced by their current predicted state) and counts the cells that differ
# bitwise from the deposit of W (the deposit of W is kept); needs nest = false.  `wmargin` scales m (0 = the negative control).

@kernel function _ws_bound_k!(out, @Const(vx), @Const(vy), @Const(vz), @Const(ax), @Const(ay), @Const(az), @Const(plev), @Const(d1), @Const(d2))
    p = @index(Global)
    @inbounds begin
        o = Int(plev[p]) + 1
        a = d1[o]; b = d2[o]
        sx = abs(vx[p]) * a + abs(ax[p]) * b
        sy = abs(vy[p]) * a + abs(ay[p]) * b
        sz = abs(vz[p]) * a + abs(az[p]) * b
        out[p] = max(sx, max(sy, sz))
    end
end
@inline _ws_sc(x::Float32, Nf::Float32, N::Int32, Bs::Int32) = mod(unsafe_trunc(Int32, floor(x * Nf)), N) ÷ Bs
# take = the start point dilated by m meets a block of the child level (cell list: supercells of Bs cells >= 2 m N, two per axis), or the owner is the child level or finer
@kernel function _ws_flag_k!(flag, @Const(qx), @Const(qy), @Const(qz), @Const(plev), @Const(skey), @Const(sslot), nkey::Int32, N::Int32, Bs::Int32, m::Float32, lc::UInt8)
    p = @index(Global)
    @inbounds begin
        Nf = Float32(N)
        x = qx[p]; y = qy[p]; z = qz[p]
        hit = plev[p] >= lc
        if !hit
            x1 = _ws_sc(x - m, Nf, N, Bs); x2 = _ws_sc(x + m, Nf, N, Bs)
            y1 = _ws_sc(y - m, Nf, N, Bs); y2 = _ws_sc(y + m, Nf, N, Bs)
            z1 = _ws_sc(z - m, Nf, N, Bs); z2 = _ws_sc(z + m, Nf, N, Bs)
            for iz in 0:1, iy in 0:1, ix in 0:1
                sx = ix == 0 ? x1 : x2; sy = iy == 0 ? y1 : y2; sz = iz == 0 ? z1 : z2
                key = Int64(sx) | (Int64(sy) << 21) | (Int64(sz) << 42)
                _lookup_slot(skey, sslot, nkey, key) != Int32(0) && (hit = true)
            end
        end
        flag[p] = ifelse(hit, Int32(1), Int32(0))
    end
end
@kernel function _ws_take_k!(dst, @Const(src), @Const(flag), @Const(pos))
    p = @index(Global)
    @inbounds if flag[p] != Int32(0)
        dst[pos[p]] = src[p]
    end
end
@kernel function _ws_idx_k!(idx, @Const(flag), @Const(pos))
    p = @index(Global)
    @inbounds if flag[p] != Int32(0)
        idx[pos[p]] = Int32(p)
    end
end
# write back: dst[idx[j]] = src[j] where the owner of the entry is >= L
@kernel function _ws_put_k!(dst, @Const(src), @Const(idx), @Const(own), L::UInt8)
    j = @index(Global)
    @inbounds if own[j] >= L
        dst[idx[j]] = src[j]
    end
end
@kernel function _ws_owner_k!(own, @Const(pl), lw::UInt8)
    p = @index(Global)
    @inbounds begin
        f = pl[p]
        own[p] = ifelse(f != UInt8(0xff) && f >= lw, f, UInt8(0))
    end
end
@kernel function _ws_vmax_k!(out, @Const(vx), @Const(vy), @Const(vz), @Const(pl), l::UInt8)
    p = @index(Global)
    @inbounds begin
        s = sqrt(vx[p] * vx[p] + vy[p] * vy[p] + vz[p] * vz[p])
        out[p] = ifelse(pl[p] != UInt8(0xff) && pl[p] >= l && isfinite(s), s, 0.0f0)
    end
end
# frame kick of the owned particles: v += dv, stored g += dv / f
@kernel function _dmo_frame_k!(vx, vy, vz, ax, ay, az, @Const(plev), lid::UInt8, dx::Float32, dy::Float32, dz::Float32, invf::Float32)
    p = @index(Global)
    @inbounds if plev[p] == lid
        vx[p] += dx; vy[p] += dy; vz[p] += dz
        ax[p] += dx * invf; ay[p] += dy * invf; az[p] += dz * invf
    end
end

# ── storage ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
mutable struct WBuf
    cap::Int
    n::Int
    a::Any                  # NamedTuple of capacity arrays: the Float32 fields `WSet.names` and the owner `plev`
    idx::Any                # Int32: index of each entry in the parent set (W: in hz.parts)
end
"Working-set store of one HybridZoom: compact arrays (allocated once, grown with slack) per nesting depth, scratch, counters.  Depth 0 = W = P_{l_w}."
mutable struct WSet
    names::Tuple            # Float32 per-particle fields of a set: px, py, pz, [cx, cy, cz], vx, vy, vz, ax, ay, az[, mass]
    pnames::Tuple           # the DMState `parts` fields
    massvec::Bool
    mass0::Any
    bufs::Vector{WBuf}
    scr::Any
    scap::Int
    lw::Int
    nest::Bool
    scale::Float64
    check::Bool
    np::Int
    S::Any
    stats::Dict{Symbol,Float64}
    sizes::Dict{Int,Vector{Int}}     # level l => sizes of P_l at its steps
    snap::Any
    qa::Any
    zero8::Any
end
const _WSET = IdDict{Any,Any}()
_ws_get!(hz) = get!(() -> WSet((), (), false, nothing, WBuf[], nothing, 0, 0, true, 1.0, false, 0, nothing, Dict{Symbol,Float64}(), Dict{Int,Vector{Int}}(), nothing, nothing, nothing), _WSET, hz)

"The working-set counters of the last root step with a working set (empty when none was used)."
wset_stats(gs) = (w = get(_WSET, gs.hz, nothing); w === nothing ? (; stats = Dict{Symbol,Float64}(), sizes = Dict{Int,Vector{Int}}(), lw = 0) : (; stats = w.stats, sizes = w.sizes, lw = w.lw))

_ws_zeros(be, T, n) = device_zeros(be, T, (n,))
function _ws_scratch!(w::WSet, be, n::Int)
    (w.scr !== nothing && w.scap >= n) && return w.scr
    cap = n + n ÷ 8 + 16
    f(T) = _ws_zeros(be, T, cap)
    w.scr = (; flag = f(Int32), pos = f(Int32), pl = f(UInt8), done = f(UInt8), own = f(UInt8), qx = f(Float32), qy = f(Float32), qz = f(Float32), tmp = f(Float32))
    w.scap = cap
    return w.scr
end
function _ws_buf!(w::WSet, be, depth::Int, n::Int)
    while length(w.bufs) < depth + 1
        push!(w.bufs, WBuf(0, 0, nothing, nothing))
    end
    b = w.bufs[depth + 1]
    if b.cap < n
        cap = n + n ÷ 4 + 16
        a = NamedTuple{w.names}(map(_ -> _ws_zeros(be, Float32, cap), w.names))
        b.a = merge(a, (; plev = _ws_zeros(be, UInt8, cap)))
        b.idx = _ws_zeros(be, Int32, cap)
        b.cap = cap
    end
    b.n = n
    return b
end
_wsv(b::WBuf, nm::Symbol) = view(getproperty(b.a, nm), 1:b.n)

function _ws_recount!(S, hier)
    for m in 0:63; S.nown[m + 1] = m <= length(hier.levels) ? count(==(UInt8(m)), S.plev) : 0; end
    return nothing
end
"Point the DMState at the set `b` (views of its arrays and of the shared scratch)."
function _ws_target!(S, w::WSet, hier, b::WBuf)
    n = b.n; sc = w.scr
    n > 0 || error("EvolveLevel working set: an empty particle set (W7); the level has no particle in reach")
    v(a) = view(a, 1:n)
    S.parts = NamedTuple{w.pnames}(map(nm -> v(getproperty(b.a, nm)), w.pnames))
    S.mass = w.massvec ? v(b.a.mass) : w.mass0
    S.plev = v(b.a.plev); S.pl = v(sc.pl); S.done = v(sc.done)
    S.ax = v(b.a.ax); S.ay = v(b.a.ay); S.az = v(b.a.az)
    S.qx = v(sc.qx); S.qy = v(sc.qy); S.qz = v(sc.qz); S.tmp = v(sc.tmp)
    _ws_recount!(S, hier)
    return nothing
end
function _ws_state(w::WSet, hier, b::WBuf, order::Int, eta_x::Real, lw::Int)
    n = b.n; sc = w.scr
    v(a) = view(a, 1:n)
    parts = NamedTuple{w.pnames}(map(nm -> v(getproperty(b.a, nm)), w.pnames))
    mass = w.massvec ? v(b.a.mass) : w.mass0
    S = DMState(parts, mass, v(b.a.plev), v(sc.pl), v(sc.done), v(b.a.ax), v(b.a.ay), v(b.a.az), v(sc.qx), v(sc.qy), v(sc.qz), v(sc.tmp),
                zeros(Float64, 64), zeros(Int, 64), order, Float64(eta_x), nothing, false, true, Dict{Symbol,Float64}(:stale => 0.0, :reown => 0.0), lw, true, w)
    _ws_recount!(S, hier)
    return S
end

# ── selection ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
"""
Flag, scan: the entries of `src` (full views of n entries: the fields, `plev`) to take into the set of level `lc`.  `c10, c20` = the prediction factors to the start time of the step per owner (x + v c1 + g c2),
`d1, d2` = the factors of the displacement over the step.  Returns (number taken, margin m); the flags and positions are left in the scratch.
"""
function _ws_select!(w::WSet, hier, src, n::Int, lc::Int, c10, c20, d1, d2)
    be = hier.be; sc = w.scr; hasc = haskey(src, :cx)
    qx = view(sc.qx, 1:n); qy = view(sc.qy, 1:n); qz = view(sc.qz, 1:n); tmp = view(sc.tmp, 1:n)
    dev(c) = to_device(be, Float32.(c), Float32)
    _dmo_predict_k!(be)(qx, qy, qz, src.px, src.py, src.pz, hasc ? src.cx : src.px, hasc ? src.cy : src.py, hasc ? src.cz : src.pz, hasc,
                        src.vx, src.vy, src.vz, src.ax, src.ay, src.az, src.plev, dev(c10), dev(c20), src.plev, false; ndrange = n)
    _ws_bound_k!(be)(tmp, src.vx, src.vy, src.vz, src.ax, src.ay, src.az, src.plev, dev(d1), dev(d2); ndrange = n)
    mb = Float64(maximum(tmp))
    isfinite(mb) || error("EvolveLevel working set: non-finite displacement bound of the particles (level $lc selection)")
    Nl = Int(hier.nbase[1]) << lc
    Nl < 2^30 || error("EvolveLevel working set: level $lc is beyond the 21-bit particle path")
    m = w.scale * (mb + 2.0 / Nl + 8 * Float64(eps(Float32)))
    flag = view(sc.flag, 1:n); pos = view(sc.pos, 1:n)
    if 2 * m >= 1.0
        fill!(flag, Int32(1))
    else
        lev = hier.levels[lc + 1]
        B = Int(hier.B); k = 0
        while B * 2^k < 2 * m * Nl; k += 1; end
        Bs = Int128(B) << k
        keys = Int64[]
        for s in lev.live
            o = lev.meta[s].origin
            push!(keys, Int64(o[1] ÷ Bs) | (Int64(o[2] ÷ Bs) << 21) | (Int64(o[3] ÷ Bs) << 42))
        end
        sort!(keys); unique!(keys)
        skey = to_device(be, keys, Int64); sslot = to_device(be, ones(Int32, length(keys)), Int32)
        _ws_flag_k!(be)(flag, qx, qy, qz, src.plev, skey, sslot, Int32(length(keys)), Int32(Nl), Int32(Bs), Float32(m), UInt8(lc); ndrange = n)
    end
    cumsum!(pos, flag)
    ns = Int(Array(view(pos, n:n))[1])
    return ns, m
end

function _ws_compact!(w::WSet, hier, src, n::Int, dst::WBuf)
    be = hier.be; sc = w.scr
    flag = view(sc.flag, 1:n); pos = view(sc.pos, 1:n)
    for nm in (w.names..., :plev)
        _ws_take_k!(be)(getproperty(dst.a, nm), getproperty(src, nm), flag, pos; ndrange = n)
    end
    _ws_idx_k!(be)(dst.idx, flag, pos; ndrange = n)
    return nothing
end

# prediction / displacement factors per owner level at the step [t0, t1] (box fractions): the same `_dm_factors` as the D2 deposit
function _ws_factors(hier, ev, S, t0::Float64, t1::Float64)
    c10 = zeros(64); c20 = zeros(64); d1 = zeros(64); d2 = zeros(64)
    for m in 0:63
        S.nown[m + 1] > 0 || continue
        D0, S0 = _dm_factors(ev, S.pt[m + 1], t0); D1, S1 = _dm_factors(ev, S.pt[m + 1], t1)
        c10[m + 1] = D0 / hier.box; c20[m + 1] = S0 / hier.box
        d1[m + 1] = abs(D1 - D0) / hier.box; d2[m + 1] = abs(S1 - S0) / hier.box
    end
    return c10, c20, d1, d2
end

"W4: before the children of the step [t0, t1] of level `l`: P_{l+1} from P_l, DMState retargeted to it."
function _ws_enter!(hier::AMRHierarchy, ev, l::Int, t0::Float64, t1::Float64)
    S = ev.grav.dm; w = S.wset
    w === nothing && return nothing
    (w.nest && l >= w.lw) || return nothing
    be = hier.be; lc = l + 1; depth = l - w.lw
    pb = w.bufs[depth + 1]; n = pb.n
    src = NamedTuple{(w.names..., :plev)}(map(nm -> _wsv(pb, nm), (w.names..., :plev)))
    c10, c20, d1, d2 = _ws_factors(hier, ev, S, t0, t1)
    ns, m = _ws_select!(w, hier, src, n, lc, c10, c20, d1, d2)
    cb = _ws_buf!(w, be, depth + 1, ns)
    ns > 0 && _ws_compact!(w, hier, src, n, cb)
    push!(get!(() -> Int[], w.sizes, lc), ns)
    w.stats[:margin_max] = max(get(w.stats, :margin_max, 0.0), m)
    _ws_target!(S, w, hier, cb)
    return nothing
end

"After the children of level `l`: owner, x, v, g of the particles with owner > l back to P_l; the DMState points at P_l again."
function _ws_leave!(hier::AMRHierarchy, ev, l::Int)
    S = ev.grav.dm; w = S.wset
    w === nothing && return nothing
    (w.nest && l >= w.lw) || return nothing
    be = hier.be; lc = l + 1; depth = l - w.lw
    pb = w.bufs[depth + 1]; cb = w.bufs[depth + 2]; n = cb.n
    own = _wsv(cb, :plev); idx = view(cb.idx, 1:n)
    for nm in (filter(!=(:mass), w.names)..., :plev)
        _ws_put_k!(be)(getproperty(pb.a, nm), _wsv(cb, nm), idx, own, UInt8(lc); ndrange = n)
    end
    _ws_target!(S, w, hier, pb)
    return nothing
end

# ── the root step ──────────────────────────────────────────────────────────────────────────────────────────────────────────
"W1: the coarsest level >= 1 whose dt_need (D4 over the particles it contains, from the t^n state) is below the root step, or `nothing`.  `mkev()` installs a plain EvolveLevel state (no DM) for the gas / gravity limits."
function _ws_find_lw(gs::GasZoom, st::EZState, w::WSet, mkev, eta_x::Real)
    hz = gs.hz; hier = gs.hier; be = hier.be
    np = length(hz.parts.px); sc = _ws_scratch!(w, be, np)
    pl = view(sc.pl, 1:np); tmp = view(sc.tmp, 1:np)
    particle_levels!(hier, hz.parts, pl)
    prev = (LEVELSTEP[], EVOLVE[])
    try
        mkev(); ev = EVOLVE[]; fill!(ev.tl, 0.0)
        for l in 1:_ez_nlev(hz)
            isempty(hier.levels[l + 1].live) && continue
            need = _evolve_dtneed(hier, l, ev)
            _ws_vmax_k!(be)(tmp, hz.parts.vx, hz.parts.vy, hz.parts.vz, pl, UInt8(l); ndrange = np)
            vm = Float64(maximum(tmp))
            vm > 0 && (need = min(need, Float64(eta_x) * level_dx(hier, l) / vm))
            need < st.T * (1 - 1e-10) && return l
        end
        return nothing
    finally
        LEVELSTEP[] = prev[1]; EVOLVE[] = prev[2]
    end
end

"W2/W3: copy W at t^n (`grav` = the zoom EvolveLevel options: kick / drift factors) and make its DMState."
function _ws_build!(gs::GasZoom, st::EZState, w::WSet, lw::Int, grav; nest::Bool, scale::Real, check::Bool, eta_x::Real)
    hz = gs.hz; hier = gs.hier; be = hier.be; parts = hz.parts
    hz.gradient in (:native, :fd4amr) || error("EvolveLevel working set: the particle gather must be :native or :fd4amr (the topgrid FD4 gather has no per-level form)")
    get(_PSORT, hz, nothing) === nothing || error("EvolveLevel working set: particle sorting permutes hz.parts between the copy and the write-back (W7)")
    check && nest && error("EvolveLevel working set: the F2 check (wcheck) needs nest = false")
    lw >= 1 || error("EvolveLevel working set: l_w must be >= 1")
    (allequal(hier.nbase) && ispow2(hier.nbase[1] ÷ hier.B)) || error("EvolveLevel working set: the supercell list needs a cubic root of 2^k blocks per axis (nbase = $(hier.nbase), B = $(hier.B))")
    isempty(hier.levels[lw + 1].live) && error("EvolveLevel working set: level $lw has no blocks")
    _isfine(hier, _ez_nlev(hz)) && error("EvolveLevel working set: a level is beyond the 21-bit particle path")
    np = length(parts.px); np > 0 || error("EvolveLevel working set: no particles")
    hasc = hasproperty(parts, :cx)
    w.pnames = hasc ? (:px, :py, :pz, :cx, :cy, :cz, :vx, :vy, :vz) : (:px, :py, :pz, :vx, :vy, :vz)
    w.massvec = hz.mass isa AbstractVector
    w.mass0 = w.massvec ? nothing : hz.mass
    w.names = (w.pnames..., :ax, :ay, :az, (w.massvec ? (:mass,) : ())...)
    w.lw = lw; w.nest = nest; w.scale = Float64(scale); w.check = check; w.np = np
    empty!(w.stats); empty!(w.sizes)
    w.stats[:chk_cells] = 0.0; w.stats[:chk_solves] = 0.0; w.stats[:margin_max] = 0.0
    sc = _ws_scratch!(w, be, np)
    pl = view(sc.pl, 1:np); own = view(sc.own, 1:np)
    particle_levels!(hier, parts, pl)
    _ws_owner_k!(be)(own, pl, UInt8(lw); ndrange = np)
    vals = map(w.names) do nm
        nm === :ax ? hz.ax : nm === :ay ? hz.ay : nm === :az ? hz.az : nm === :mass ? hz.mass : getproperty(parts, nm)
    end
    src = NamedTuple{(w.names..., :plev)}((vals..., own))
    evs = (; grav)
    D, Sq = _dm_factors(evs, 0.0, st.T)
    z = zeros(64)
    ns, m = _ws_select!(w, hier, src, np, lw, z, z, fill(abs(D) / hier.box, 64), fill(abs(Sq) / hier.box, 64))
    b0 = _ws_buf!(w, be, 0, ns)
    ns > 0 && _ws_compact!(w, hier, src, np, b0)
    w.sizes[lw] = [ns]; w.stats[:margin_max] = m; w.stats[:n_all] = Float64(np)
    tiers = get(_TIERS, hz, nothing)
    if tiers !== nothing && tiers.nsoft > 0                                 # W7: soft-tier particles belong to the group R
        soft = device_zeros(be, UInt8, (np,))
        for g in tiers.groups; soft[g.idx] .= UInt8(1); end
        nbad = Int(sum(Int32.(soft) .* view(sc.flag, 1:np)))
        nbad > 0 && error("EvolveLevel working set: $nbad soft-tier particle(s) are in the working set of level $lw (W7); they must stay in group R")
    end
    if check
        w.snap = NamedTuple{(w.pnames..., :ax, :ay, :az)}(map(nm -> copy(nm === :ax ? hz.ax : nm === :ay ? hz.ay : nm === :az ? hz.az : getproperty(parts, nm)), (w.pnames..., :ax, :ay, :az)))
        w.qa = (; x = copy(parts.px), y = copy(parts.py), z = copy(parts.pz))
        w.zero8 = device_zeros(be, UInt8, (np,))
    end
    order = hz.gradient === :fd4amr ? 4 : 2
    w.S = _ws_state(w, hier, b0, order, eta_x, lw)
    return w.S
end

"Test support (F2): the deposit of level `l` at time `t` from ALL particles; the cells that differ bitwise from the deposit of W are counted, the deposit of W stays."
function _ws_check!(hier::AMRHierarchy, ev, hz, l::Int, t::Float64)
    S = ev.grav.dm; w = S.wset; be = hier.be; lev = hier.levels[l + 1]; np = w.np
    sn = w.snap; hasc = haskey(sn, :cx)
    dm1 = copy(lev.dm)
    P = _dm_parts_at!(hier, ev, t)
    D, Sq = _dm_factors(ev, 0.0, t)
    c1 = zeros(Float32, 64); c2 = zeros(Float32, 64); c1[1] = Float32(D / hier.box); c2[1] = Float32(Sq / hier.box)
    qa = w.qa; z = w.zero8
    _dmo_predict_k!(be)(qa.x, qa.y, qa.z, sn.px, sn.py, sn.pz, hasc ? sn.cx : sn.px, hasc ? sn.cy : sn.py, hasc ? sn.cz : sn.pz, hasc,
                        sn.vx, sn.vy, sn.vz, sn.ax, sn.ay, sn.az, z, to_device(be, c1, Float32), to_device(be, c2, Float32), z, false; ndrange = np)
    b0 = w.bufs[1]; n = b0.n; idx = view(b0.idx, 1:n); own = _wsv(b0, :plev)
    _ws_put_k!(be)(qa.x, P.px, idx, own, UInt8(0); ndrange = n)
    _ws_put_k!(be)(qa.y, P.py, idx, own, UInt8(0); ndrange = n)
    _ws_put_k!(be)(qa.z, P.pz, idx, own, UInt8(0); ndrange = n)
    deposit_particles_level!(hier, l, (px = qa.x, py = qa.y, pz = qa.z); mass_code = hz.mass)
    w.stats[:chk_cells] += Int(sum(lev.dm .!= dm1)); w.stats[:chk_solves] += 1
    copyto!(lev.dm, dm1)
    return nothing
end

"D2 deposit of level `l` at the solve time `t` from the current set P_l (levels >= l_w of a working-set run)."
function _ws_deposit!(hier::AMRHierarchy, ev, hz, l::Int, t::Float64)
    l <= hz.ldm || error("EvolveLevel working set: level $l is beyond hz.ldm = $(hz.ldm): the injected DM of such a level is not stepped here (W7)")
    _dm_deposit_at!(hier, ev, l, t)
    ev.grav.dm.wset.check && _ws_check!(hier, ev, hz, l, t)
    return nothing
end

"Write the true positions (`:x`) or velocities (`:v`) of the active particles (owner >= l_w) of W back to hz.parts."
function _ws_finish!(w::WSet, hz, which::Symbol)
    length(hz.parts.px) == w.np || error("EvolveLevel working set: the particle arrays changed length between the copy and the write-back (W7)")
    be = hz.hier.be; b = w.bufs[1]; n = b.n
    names = which === :x ? (hasproperty(hz.parts, :cx) ? (:px, :py, :pz, :cx, :cy, :cz) : (:px, :py, :pz)) : (:vx, :vy, :vz)
    own = _wsv(b, :plev); idx = view(b.idx, 1:n)
    for nm in names
        _ws_put_k!(be)(getproperty(hz.parts, nm), _wsv(b, nm), idx, own, UInt8(w.lw); ndrange = n)
    end
    return nothing
end

"W5: rebuild of the levels > l at every step of level l >= l_w with the DM of P_l predicted to the time of the step (needs a refinement policy)."
function _ws_regrid(gs::GasZoom, lw::Int)
    hz = gs.hz; pol = hz.policy
    return (h, l, th) -> begin
        l >= lw || return false
        ev = EVOLVE[]; S = ev.grav.dm
        P = _dm_parts_at!(h, ev, ev.tl[l + 1])
        set_jeans_efix!(gs.gc, gs.a, h.gamma)
        jc = pol.jeans_ncells > 0 ? 8π^2 * h.gamma * (h.gamma - 1) / (3 * hz.spec.Ωm * gs.a) : 0.0
        evolve_rebuild!(h, l, pol; jeans_coef = jc, jeans_efix = 0.0, th, dm = (; parts = P, mass_code = S.mass))
    end
end
