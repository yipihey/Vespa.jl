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
# W7  Errors: a soft-tier particle in W, a particle array of another length / permuted between copy and write-back, an empty set.  Levels beyond the particle depth ldm = min(hz.ldm, particle_lmax) get the DM of their parent by injection (Amendment 12): l_w > ldm: W stays empty; l_w <= ldm: the deposit of P_l on level ldm is injected down at every solve.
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
    ldm::Int                # finest level with particle deposits and owners (levels beyond it get the DM of their parent by injection; Amendment 12)
end
const _WSET = IdDict{Any,Any}()
_ws_get!(hz) = get!(() -> WSet((), (), false, nothing, WBuf[], nothing, 0, 0, true, 1.0, false, 0, nothing, Dict{Symbol,Float64}(), Dict{Int,Vector{Int}}(), nothing, nothing, nothing, typemax(Int)), _WSET, hz)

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
(S3b-2c-2: the four pieces `_ws_bound!`, `_ws_margin`, `_ws_keys`, `_ws_flag!` are also what the tile passes of a streamed W build run.)
"""
function _ws_select!(w::WSet, hier, src, n::Int, lc::Int, c10, c20, d1, d2)
    sc = w.scr
    mb = _ws_bound!(w, hier, src, n, c10, c20, d1, d2)
    m, Nl = _ws_margin(w, hier, mb, lc)
    kk = _ws_keys(hier, lc, m, Nl)
    _ws_flag!(w, hier, src, n, lc, m, Nl, kk)
    pos = view(sc.pos, 1:n); flag = view(sc.flag, 1:n)
    cumsum!(pos, flag)
    ns = Int(Array(view(pos, n:n))[1])
    return ns, m
end

"Predicted start point (scratch qx, qy, qz) and the displacement bound of every entry (scratch tmp); returns the largest bound."
function _ws_bound!(w::WSet, hier, src, n::Int, c10, c20, d1, d2)
    be = hier.be; sc = w.scr; hasc = haskey(src, :cx)
    qx = view(sc.qx, 1:n); qy = view(sc.qy, 1:n); qz = view(sc.qz, 1:n); tmp = view(sc.tmp, 1:n)
    dev(c) = to_device(be, Float32.(c), Float32)
    _dmo_predict_k!(be)(qx, qy, qz, src.px, src.py, src.pz, hasc ? src.cx : src.px, hasc ? src.cy : src.py, hasc ? src.cz : src.pz, hasc,
                        src.vx, src.vy, src.vz, src.ax, src.ay, src.az, src.plev, dev(c10), dev(c20), src.plev, false; ndrange = n)
    _ws_bound_k!(be)(tmp, src.vx, src.vy, src.vz, src.ax, src.ay, src.az, src.plev, dev(d1), dev(d2); ndrange = n)
    return Float64(maximum(tmp))
end
"The selection margin of the largest displacement bound `mb` at level `lc`: (m, N_lc).  Two cells of the level that is deposited for `lc` (level `ldm` when `lc` is beyond it) are added for the CIC support."
function _ws_margin(w, hier, mb::Float64, lc::Int)
    isfinite(mb) || error("EvolveLevel working set: non-finite displacement bound of the particles (level $lc selection)")
    Nl = Int(hier.nbase[1]) << lc
    Nd = Int(hier.nbase[1]) << (_EWP_CTL[] === :lcmargin ? lc : min(lc, w.ldm))       # (:lcmargin = negative control of the tests)
    return w.scale * (mb + 2.0 / Nd + 8 * Float64(eps(Float32))), Nl
end
"The supercell list of the blocks of level `lc` for the margin `m`; `nothing` when 2m >= 1 (everything is taken)."
function _ws_keys(hier, lc::Int, m::Float64, Nl::Int)
    2 * m >= 1.0 && return nothing
    be = hier.be; lev = hier.levels[lc + 1]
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
    # The kernel works in Int32 cells.  Level with N >= 2^30 (level 23 of a 128^3 root): the same supercells counted in cells of a coarser lattice (N, Bs both / 2^sh; all powers of two, so the
    # supercell of a point is identical).  No particle is deposited on such a level (`_ws_build!`), only the supercells matter.
    sh = 0
    while (Nl >> sh) >= 2^30; sh += 1; end
    (Bs % (Int128(1) << sh) == 0 && Int128(Nl) <= Bs << 21) || error("EvolveLevel working set: the supercells (Bs = $Bs) of level $lc do not fit the 21-bit keys")
    return (; skey, sslot, nkey = Int32(length(keys)), Bs, Nk = Int32(Nl >> sh), Bk = Int32(Bs >> sh))
end
"Flags (scratch flag) of the entries of `src` for the set of level `lc` (needs the predicted points of `_ws_bound!`)."
function _ws_flag!(w, hier, src, n::Int, lc::Int, m::Float64, Nl::Int, kk)
    be = hier.be; sc = w.scr
    qx = view(sc.qx, 1:n); qy = view(sc.qy, 1:n); qz = view(sc.qz, 1:n)
    flag = view(sc.flag, 1:n)
    if kk === nothing
        fill!(flag, Int32(1))
    else
        _ws_flag_k!(be)(flag, qx, qy, qz, src.plev, kk.skey, kk.sslot, kk.nkey, kk.Nk, kk.Bk, Float32(m), UInt8(lc); ndrange = n)
    end
    return nothing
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

# ── streamed particles (S3b-2c-2): W is built from tile passes over the host store; the write-backs scatter into the host store ───────────────────────────────────
"Test hooks of the streamed working set (SPEC.md Amendment 11, H2/H3): `:slot` write-back by slot instead of original id, `:noflush` W copied without the flush of the pending ops, `:nov` no v write-back,
`:lastmargin` margin from the last tile only; `_EWP_RESORT[]` = re-sort the store (when it is grid-sorted) before each write-back."
const _EWP_CTL = Ref(:none)
const _EWP_RESORT = Ref(false)
"Test hook: called as `f(gs, st, l)` after every rebuild inside the step (nothing: not called)."
const _EWP_RGHOOK = Ref{Any}(nothing)
"Counters for the tests: the grid-sort count of the store at the last W copy (`sorts_copy`); the number of position / velocity write-backs after which the store had been re-sorted since the copy (`resort_x`, `resort_v`) or was permuted (`perm_x`, `perm_v`)."
const _EWP_STAT = Dict{Symbol,Int}()

_ws_streamed(hz) = get(_PSTREAM, hz, nothing)
_ws_nparts(hz) = (ps = _ws_streamed(hz); ps === nothing ? length(hz.parts.px) : ps.main.n)

"Fields of the tile views of a streamed pass: (positions [+ low parts], velocities, accelerations [, mass])."
_ws_tile_loads(ps; mass::Bool = false) = unique(vcat(collect(_PS_X), ps.comp ? collect(_PS_C) : Symbol[], collect(_PS_V), collect(_PS_A), mass ? [:mass] : Symbol[]))

"Grow the set buffer `b` to capacity >= `need`, keeping its first `keep` entries (the streamed build appends to it)."
function _ws_grow!(w::WSet, be, b::WBuf, need::Int, keep::Int)
    b.cap >= need && return b
    cap = max(need, b.cap + b.cap ÷ 2) + 16
    a = NamedTuple{w.names}(map(_ -> _ws_zeros(be, Float32, cap), w.names))
    a = merge(a, (; plev = _ws_zeros(be, UInt8, cap)))
    idx = _ws_zeros(be, Int32, cap)
    if keep > 0 && b.a !== nothing
        for nm in (w.names..., :plev); copyto!(getproperty(a, nm), 1, getproperty(b.a, nm), 1, keep); end
        copyto!(idx, 1, b.idx, 1, keep)
    end
    b.a = a; b.idx = idx; b.cap = cap
    return b
end

"The tile `t` (n entries) as a `_ws_select!` source: the fields, the owner (level >= lw -> its level, else 0) in `plev`."
function _ws_tile_src(w::WSet, hier, ps, t, n::Int, lw::Int; mass::Bool)
    be = hier.be; sc = w.scr
    tp = ps.comp ? (px = t[:px], py = t[:py], pz = t[:pz], cx = t[:cx], cy = t[:cy], cz = t[:cz]) : (px = t[:px], py = t[:py], pz = t[:pz])
    pl = view(sc.pl, 1:n); own = view(sc.own, 1:n)
    particle_levels!(hier, tp, pl)
    _ws_owner_k!(be)(own, pl, UInt8(lw); ndrange = n)
    nms = mass ? w.names : filter(!=(:mass), w.names)
    return NamedTuple{(nms..., :plev)}((map(nm -> t[nm], nms)..., own))
end

@kernel function _ws_idx_id_k!(idx, @Const(flag), @Const(pos), @Const(ids))
    p = @index(Global)
    @inbounds if flag[p] != Int32(0)
        idx[pos[p]] = ids[p]
    end
end

"Original particle ids (Int32) of the store slots `r`."
function _ws_tile_ids(ps, r)
    g = _psg(ps)
    h = (g === nothing || g.ids === nothing) ? Int32.(collect(r)) : Int32.(view(g.ids, r))
    return to_device(ps.be, h, Int32)
end

"""
W2/W3 of a streamed store: flush the pending ops, pass 1 over the tiles (owner level, displacement bound -> the global maximum -> the margin), pass 2 (flag, scan, append the taken entries to b0 in store
order, growing b0).  `idx` = the ORIGINAL particle id.  Returns (ns, m).
"""
function _ws_copy_streamed!(w::WSet, hz, ps, st::EZState, lw::Int, grav)
    hier = hz.hier; be = hier.be; ctl = _EWP_CTL[]
    ctl === :noflush || _ps_flush!(ps)
    _ps_sync!(ps)
    g = _psg(ps); _EWP_STAT[:sorts_copy] = g === nothing ? 0 : Int(g.stats[:sorts])
    sc = _ws_scratch!(w, be, ps.tile)
    D, Sq = _dm_factors((; grav), 0.0, st.T)
    z = zeros(64); d1 = fill(abs(D) / hier.box, 64); d2 = fill(abs(Sq) / hier.box, 64)
    # pass 1: the global maximum of the displacement bound
    mb = -Inf
    _ps_pass!(ps, ps.main, _ws_tile_loads(ps), Symbol[]; tag = :ws_pass1) do t, r, k
        n = length(r)
        src = _ws_tile_src(w, hier, ps, t, n, lw; mass = false)
        mt = _ws_bound!(w, hier, src, n, z, z, d1, d2)
        mb = ctl === :lastmargin ? mt : max(mb, mt)
    end
    m, Nl = _ws_margin(w, hier, mb, lw)
    kk = _ws_keys(hier, lw, m, Nl)
    # pass 2: flag, scan, append
    b0 = _ws_buf!(w, be, 0, 0); off = 0
    _ps_pass!(ps, ps.main, _ws_tile_loads(ps; mass = true), Symbol[]; tag = :ws_pass2) do t, r, k
        n = length(r)
        src = _ws_tile_src(w, hier, ps, t, n, lw; mass = true)
        _ws_bound!(w, hier, src, n, z, z, d1, d2)                         # the predicted points (scratch q)
        _ws_flag!(w, hier, src, n, lw, m, Nl, kk)
        flag = view(sc.flag, 1:n); pos = view(sc.pos, 1:n)
        cumsum!(pos, flag)
        nt = Int(Array(view(pos, n:n))[1])
        nt > 0 || return
        _ws_grow!(w, be, b0, off + nt, off)
        for nm in (w.names..., :plev)
            _ws_take_k!(be)(view(getproperty(b0.a, nm), off + 1:b0.cap), getproperty(src, nm), flag, pos; ndrange = n)
        end
        _ws_idx_id_k!(be)(view(b0.idx, off + 1:b0.cap), flag, pos, _ws_tile_ids(ps, r); ndrange = n)
        off += nt
    end
    off > 0 || error("EvolveLevel working set: an empty particle set (W7); level $lw has no particle in reach")
    b0.n = off
    _ws_scratch!(w, be, max(off, ps.tile))                                # the DMState scratch is sized to the set
    return off, m
end

"W7 of a streamed store: the original ids of the soft-tier members against the ids of W."
function _ws_soft_check_streamed(ps, b0::WBuf, lw::Int)
    gh = get(_PSGHOST, ps, nothing)
    (gh === nothing || isempty(gh.ghost)) && return nothing
    ids = Array(view(b0.idx, 1:b0.n)); inw = falses(ps.main.n); inw[ids] .= true
    nbad = 0
    for (idx, _, _) in gh.ghost, i in idx; nbad += inw[i]; end
    nbad > 0 && error("EvolveLevel working set: $nbad soft-tier particle(s) are in the working set of level $lw (W7); they must stay in group R")
    return nothing
end

"The max |v| (Float64) of the particles with owner level >= l for l = 1..nl, in one pass over the tiles of a streamed store."
function _ws_vmax_streamed(w::WSet, hz, ps, nl::Int)
    hier = hz.hier; be = hier.be
    _ps_flush!(ps); _ps_sync!(ps)
    sc = _ws_scratch!(w, be, ps.tile)
    vms = zeros(Float64, nl)
    loads = unique(vcat(collect(_PS_X), ps.comp ? collect(_PS_C) : Symbol[], collect(_PS_V)))
    _ps_pass!(ps, ps.main, loads, Symbol[]; tag = :ws_vmax) do t, r, k
        n = length(r)
        tp = ps.comp ? (px = t[:px], py = t[:py], pz = t[:pz], cx = t[:cx], cy = t[:cy], cz = t[:cz]) : (px = t[:px], py = t[:py], pz = t[:pz])
        pl = view(sc.pl, 1:n); tmp = view(sc.tmp, 1:n)
        particle_levels!(hier, tp, pl)
        for l in 1:nl
            isempty(hier.levels[l + 1].live) && continue
            _ws_vmax_k!(be)(tmp, t[:vx], t[:vy], t[:vz], pl, UInt8(l); ndrange = n)
            vms[l] = max(vms[l], Float64(maximum(tmp)))
        end
    end
    return vms
end

"Write-back into the host store: the entries of W with owner >= lw, the fields `names`, to the slots of their original ids taken now."
function _ws_scatter_streamed!(w::WSet, ps, names)
    b = w.bufs[1]; n = b.n; be = ps.be
    KA.synchronize(be)
    own = Array(_wsv(b, :plev)); idx = Array(view(b.idx, 1:n))
    sel = findall(>=(UInt8(w.lw)), own)
    ids = idx[sel]
    sl = _ws_streamed_slots(ps, ids)
    for nm in names
        src = Array(_wsv(b, nm)); h = ps.main.host[nm]
        Threads.@threads :static for j in eachindex(sel)
            @inbounds h[sl[j]] = src[sel[j]]
        end
    end
    return nothing
end
function _ws_streamed_slots(ps, ids)
    _EWP_CTL[] === :slot && return Int.(ids)                              # negative control: the ids are taken as slots
    return _psg_slots_t(ps, ids)
end

function _ws_finish_streamed!(w::WSet, hz, ps, which::Symbol)
    ps.main.n == w.np || error("EvolveLevel working set: the particle store changed length between the copy and the write-back (W7)")
    g = _psg(ps)
    if _EWP_RESORT[] && g !== nothing
        _ps_flush!(ps); _ps_sync!(ps)
        _psg_sort!(ps, ps.main, g)                                         # test hook: the store order changes before the write-back
    end
    if g !== nothing
        kr = which === :x ? :resort_x : :resort_v; kp = which === :x ? :perm_x : :perm_v      # write-backs with a re-sorted / permuted store (accumulated over the steps)
        _EWP_STAT[kr] = get(_EWP_STAT, kr, 0) + Int(g.stats[:sorts] > get(_EWP_STAT, :sorts_copy, 0))
        _EWP_STAT[kp] = get(_EWP_STAT, kp, 0) + Int(g.ids !== nothing)
    end
    if which === :x
        isempty(ps.pend) || error("EvolveLevel working set: the position write-back needs the pending ops of the store applied (pass A of the root solve) -- $(length(ps.pend)) pending")
        _ps_sync!(ps)
        _ws_scatter_streamed!(w, ps, ps.comp ? (:px, :py, :pz, :cx, :cy, :cz) : (:px, :py, :pz))
        _ps_note_moves!(ps); g === nothing || (g.ovf_ok = false)
    else
        _ps_flush!(ps); _ps_sync!(ps)                                      # K2 of all
        _EWP_CTL[] === :nov || _ws_scatter_streamed!(w, ps, (:vx, :vy, :vz))
    end
    delete!(_PS_VMAX, ps)                                                  # the fused max|v| of a pass B and the frozen records are stale
    return nothing
end

# ── the root step ──────────────────────────────────────────────────────────────────────────────────────────────────────────
"W1: the coarsest level >= 1 whose dt_need (D4 over the particles it contains, from the t^n state) is below the root step, or `nothing`.  `mkev()` installs a plain EvolveLevel state (no DM) for the gas / gravity limits."
function _ws_find_lw(gs::GasZoom, st::EZState, w::WSet, mkev, eta_x::Real)
    hz = gs.hz; hier = gs.hier; be = hier.be
    ps = _ws_streamed(hz)
    if ps === nothing
        np = length(hz.parts.px); sc = _ws_scratch!(w, be, np)
        pl = view(sc.pl, 1:np); tmp = view(sc.tmp, 1:np)
        particle_levels!(hier, hz.parts, pl)
        vms = nothing
    else
        vms = _ws_vmax_streamed(w, hz, ps, _ez_nlev(hz))                  # S3b-2c-2: one pass over the tiles (max |v| per level)
    end
    prev = (LEVELSTEP[], EVOLVE[])
    try
        mkev(); ev = EVOLVE[]; fill!(ev.tl, 0.0)
        for l in 1:_ez_nlev(hz)
            isempty(hier.levels[l + 1].live) && continue
            need = _evolve_dtneed(hier, l, ev)
            if vms === nothing
                _ws_vmax_k!(be)(tmp, hz.parts.vx, hz.parts.vy, hz.parts.vz, pl, UInt8(l); ndrange = np)
                vm = Float64(maximum(tmp))
            else
                vm = vms[l]
            end
            vm > 0 && (need = min(need, Float64(eta_x) * level_dx(hier, l) / vm))
            need < st.T * (1 - 1e-10) && return l
        end
        return nothing
    finally
        LEVELSTEP[] = prev[1]; EVOLVE[] = prev[2]
    end
end

"Finest level that particles are deposited on and can belong to."
_ws_ldm(hz) = min(hz.ldm, particle_lmax(hz.hier))
"Q4 of Amendment 12: levels beyond the particle depth need hz.ldm == particle_lmax (else a level would be owned or gathered without its own deposit)."
function _ws_check_depth(hz)
    _ez_nlev(hz) <= _ws_ldm(hz) || hz.ldm == particle_lmax(hz.hier) ||
        error("EvolveLevel working set: levels beyond the particle depth need hz.ldm ($(hz.ldm)) == particle_lmax ($(particle_lmax(hz.hier)))")
    return nothing
end

"W2/W3: copy W at t^n (`grav` = the zoom EvolveLevel options: kick / drift factors) and make its DMState."
function _ws_build!(gs::GasZoom, st::EZState, w::WSet, lw::Int, grav; nest::Bool, scale::Real, check::Bool, eta_x::Real)
    hz = gs.hz; hier = gs.hier; be = hier.be; parts = hz.parts
    ps = _ws_streamed(hz)
    hz.gradient in (:native, :fd4amr) || error("EvolveLevel working set: the particle gather must be :native or :fd4amr (the topgrid FD4 gather has no per-level form)")
    get(_PSORT, hz, nothing) === nothing || error("EvolveLevel working set: particle sorting permutes hz.parts between the copy and the write-back (W7)")
    check && nest && error("EvolveLevel working set: the F2 check (wcheck) needs nest = false")
    lw >= 1 || error("EvolveLevel working set: l_w must be >= 1")
    (allequal(hier.nbase) && ispow2(hier.nbase[1] ÷ hier.B)) || error("EvolveLevel working set: the supercell list needs a cubic root of 2^k blocks per axis (nbase = $(hier.nbase), B = $(hier.B))")
    isempty(hier.levels[lw + 1].live) && error("EvolveLevel working set: level $lw has no blocks")
    w.ldm = _ws_ldm(hz)
    _isfine(hier, min(_ez_nlev(hz), w.ldm)) && error("EvolveLevel working set: a level with particle deposits is beyond the 21-bit particle path")
    lw <= w.ldm || error("EvolveLevel working set: l_w = $lw is beyond the particle depth $(w.ldm): no particle belongs to such a level (W stays empty)")
    np = _ws_nparts(hz); np > 0 || error("EvolveLevel working set: no particles")
    ps === nothing || np <= typemax(Int32) || error("EvolveLevel working set: N_R = $np exceeds the Int32 original ids of the streamed working set (P5)")
    ps === nothing || check === false || error("EvolveLevel working set: the F2 check (wcheck) is a resident test (P5)")
    hasc = ps === nothing ? hasproperty(parts, :cx) : ps.comp
    w.pnames = hasc ? (:px, :py, :pz, :cx, :cy, :cz, :vx, :vy, :vz) : (:px, :py, :pz, :vx, :vy, :vz)
    w.massvec = ps === nothing ? hz.mass isa AbstractVector : true
    w.mass0 = w.massvec ? nothing : hz.mass
    w.names = (w.pnames..., :ax, :ay, :az, (w.massvec ? (:mass,) : ())...)
    w.lw = lw; w.nest = nest; w.scale = Float64(scale); w.check = check; w.np = np
    empty!(w.stats); empty!(w.sizes)
    w.stats[:chk_cells] = 0.0; w.stats[:chk_solves] = 0.0; w.stats[:margin_max] = 0.0
    if ps === nothing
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
    else
        ns, m = _ws_copy_streamed!(w, hz, ps, st, lw, grav)
        b0 = w.bufs[1]
        _ws_soft_check_streamed(ps, b0, lw)
        sc = w.scr
    end
    w.sizes[lw] = [ns]; w.stats[:margin_max] = m; w.stats[:n_all] = Float64(np)
    tiers = get(_TIERS, hz, nothing)
    if ps === nothing && tiers !== nothing && tiers.nsoft > 0                                 # W7: soft-tier particles belong to the group R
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
    ld = min(l, ev.grav.dm.wset.ldm)                                   # Amendment 12 Q2: beyond the particle depth: the deposit of P_l on level ldm at this time, injected down to l
    if ld == l
        _dm_deposit_at!(hier, ev, ld, t)
        ev.grav.dm.wset.check && _ws_check!(hier, ev, hz, ld, t)
        return nothing
    end
    down!(ks) = for k in ks
        _ez_dmdone!(hier.levels[k])
        _ensure_tables!(hier, k)
        _st_with_parent!(() -> dm_from_parent!(hier, k), hier, k)      # (no-op wrapper when the parent is resident or already replaced by its window)
        _ez_dmdone!(hier.levels[k + 1])
    end
    # l0 = the first resident level when its streamed parent is replaced by a window right now (this solve may belong to a deeper level, inside l0's step):
    # the deposit and the chain down to l0-1 run on the real levels, then the window takes the new density and serves l0
    l0 = _st_swapped_level(hier, ld + 1, l)
    _st_unswapped_dm!(hier, l0) do
        _dm_deposit_at!(hier, ev, ld, t)
        ev.grav.dm.wset.check && _ws_check!(hier, ev, hz, ld, t)
        down!(ld+1:(l0 == 0 ? l : l0 - 1))
        l0 == 0 || _ez_dmdone!(hier.levels[l0])
    end
    l0 == 0 || down!(l0:l)
    return nothing
end

"Write the true positions (`:x`) or velocities (`:v`) of the active particles (owner >= l_w) of W back to hz.parts."
function _ws_finish!(w::WSet, hz, which::Symbol)
    ps = _ws_streamed(hz)
    ps === nothing || return _ws_finish_streamed!(w, hz, ps, which)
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
# Policy of the rebuilds inside the step: the BUILD-margin policy of the root regrid (`_gz_regrid!`: adaptive trigger, `_scaled_policy(policy, build_margin)`); with the bare policy the first rebuild after a
# root regrid removes the blocks that regrid added for the margin.  Kept until the policy or the margin changes: the memo key of evolve_rebuild! holds objectid(pol).
const _WS_POL = IdDict{Any,Any}()
function _ws_build_policy(gs::GasZoom)
    pol = gs.hz.policy; tr = regrid_trigger(gs); m = tr === nothing ? 0.0 : Float64(tr.build_margin)
    (m == 0 || _EWP_CTL[] === :barepol) && return pol                    # (:barepol = negative control of the test)
    c = get(_WS_POL, gs.hz, nothing)
    (c !== nothing && c.base === pol && c.m == m) && return c.pol
    c = (; base = pol, m, pol = _scaled_policy(pol, m)); _WS_POL[gs.hz] = c
    return c.pol
end
# `st` (W empty because l_w is beyond the particle depth, Amendment 12 Q1): no DM criterion; the stored DM densities of the rebuilt levels are injected again.
function _ws_regrid(gs::GasZoom, lw::Int, st = nothing)
    hz = gs.hz; pol = _ws_build_policy(gs)
    return (h, l, th) -> begin
        l >= lw || return false
        dm = nothing
        if st === nothing && l <= _plmax_default(h)                    # (deeper levels have no DM criterion)
            ev = EVOLVE[]; S = ev.grav.dm
            dm = (; parts = _dm_parts_at!(h, ev, ev.tl[l + 1]), mass_code = S.mass)
        end
        set_jeans_efix!(gs.gc, gs.a, h.gamma)
        jc = pol.jeans_ncells > 0 ? 8π^2 * h.gamma * (h.gamma - 1) / (3 * hz.spec.Ωm * gs.a) : 0.0
        ch = evolve_rebuild!(h, l, pol; jeans_coef = jc, jeans_efix = 0.0, th, dm)
        ch && st !== nothing && _EWP_CTL[] !== :noreinj && _ez_reinject!(gs, st, l)      # (:noreinj = negative control of the tests)
        _EWP_RGHOOK[] === nothing || _EWP_RGHOOK[](gs, st, l)
        return ch
    end
end
