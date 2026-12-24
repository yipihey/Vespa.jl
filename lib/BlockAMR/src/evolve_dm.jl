# evolve_dm.jl — M21 S3b-1: collisionless DM particles on the per-level steps of `set_evolve!(hier; grav = (...; dm = (; parts, mass, ...)))` (SPEC.md Amendment 4, D1-D7).
#
# D1 OWNERSHIP.  `plev[p]` = owner level of particle p = the finest level whose active cells contain it.  An owned particle is kicked and drifted ONLY with its owner's steps
#    (position and velocity are at the owner's time `S.pt[owner + 1]`, Float64).  Ownership changes only at times at which the levels involved are synchronous:
#    at the start and at the end of a step of level L, every particle with owner >= L takes the owner max(L, finest level containing it) (`_dm_reown!`).
#    A particle that leaves its owner's region inside the parent step keeps the owner's dt; it gathers from the finest level <= its owner that contains it, the immediate parent's
#    potential interpolated linearly in time (the child's ring pair, theta0 for K1, theta1 for K2), farther ancestors at the pool value (counted in `S.stats[:stale]`).
#    A coarse-owned particle that enters a finer region inside the step is NOT given the finer level's potential (that level is not yet advanced): it is reassigned at the next step of its owner.
# D2 DEPOSIT AT A TIME.  The DM density of level l at time t uses ALL particles, whatever their owner, at predicted positions x + v D(tp,t) + g S(tp,t) (`_dm_parts_at!`), S = int K(tp,t') dD(t')
#    (midpoint rule, 64 intervals; exact for the plain interval); particles at t enter unpredicted (the very same arrays).  The prediction is never written back.
# D3 ORDER: phi^n; dt; K1 gas + own particles (gather at x^n); drift own particles; hydro + chemistry; phi^{n+1}; K2 gas + own (gather at x^{n+1}); children; restrict, reflux; re-own.
# D4 TIME STEP: eta_x dx_l / max|v| over the particles owned by l is one more limit of `_eg_dtneed`.
# D5 EXPANSION: grav.kick(t0, t1) / grav.drift(t0, t1) are the exact factors over the actual interval (unset = the plain interval); nu = kick/drift enters the limits.
# D6 GATHER: `gather_accel_particles!` itself (same kernels, order 2 or 4), restricted to the particles owned by the stepping level through its `done` mask.
# D7 MG CONVERGENCE: gravity_bsmg.jl records per level (MGREC) the final relative residual, the cycle count and the number of solves that hit the cycle cap; `grav.mgerror = true` makes a hit an error.

"State of the DM particles of an evolve run (resident).  `parts` = (px, py, pz, vx, vy, vz[, cx, cy, cz]) device Float32 arrays, positions are fractions of the box."
mutable struct DMState{P,A,U}
    parts::P
    mass::Any                       # code mass per particle (density x volume), scalar or device vector (as deposit_particles_level!)
    plev::U                         # owner level (UInt8)
    pl::U                           # scratch: finest containing level
    done::U                         # scratch: gather mask
    ax::A; ay::A; az::A             # the last gathered acceleration (at the particle's own time)
    qx::A; qy::A; qz::A             # predicted positions (deposit only)
    tmp::A                          # scratch (max |v|)
    pt::Vector{Float64}             # time of the particles owned by level m (index m + 1)
    nown::Vector{Int}               # owned counts per level (index m + 1), refreshed at every re-own
    order::Int
    eta_x::Float64
    fixed::Union{Nothing,U}         # test support (a static background of particles, e.g. the clump of A7): never kicked or drifted
    frozen::Bool
    inited::Bool
    stats::Dict{Symbol,Float64}
    lmin::Int                       # M21 S3b-2b: levels below `lmin` have no DM hooks (the particle set is a working set of the levels >= lmin); 0 = all levels
    always::Bool                    # always take the predicted-position path of the deposit (bitwise the same for a particle whatever the set that holds it)
    wset::Any                       # the working-set store of evolve_wset.jl, or nothing
end

function DMState(hier::AMRHierarchy, parts; mass, order::Int = 2, eta_x::Real = 0.4, frozen::Bool = false, fixed = nothing)
    be = hier.be; np = length(parts.px)
    z() = device_zeros(be, Float32, (np,))
    plev = device_zeros(be, UInt8, (np,))
    return DMState(parts, mass, plev, device_zeros(be, UInt8, (np,)), device_zeros(be, UInt8, (np,)), z(), z(), z(), z(), z(), z(), z(),
                   zeros(Float64, 64), zeros(Int, 64), order, Float64(eta_x), fixed, frozen, false, Dict{Symbol,Float64}(:stale => 0.0, :reown => 0.0), 0, false, nothing)
end

# ── kernels ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
@kernel function _dmo_reown_k!(plev, @Const(pl), L::UInt8)
    p = @index(Global)
    @inbounds begin
        o = plev[p]; f = pl[p]
        f = ifelse(f == UInt8(0xff), L, f)
        plev[p] = ifelse(o >= L, max(L, f), o)
    end
end
@kernel function _dmo_done_k!(done, @Const(plev), lid::UInt8)
    p = @index(Global)
    @inbounds done[p] = ifelse(plev[p] == lid, UInt8(0), UInt8(1))
end
@kernel function _dmo_kick_k!(vx, vy, vz, @Const(ax), @Const(ay), @Const(az), @Const(plev), @Const(fx), hasfx::Bool, lid::UInt8, f::Float32)
    p = @index(Global)
    @inbounds if plev[p] == lid && !(hasfx && fx[p] != UInt8(0))
        vx[p] += ax[p] * f; vy[p] += ay[p] * f; vz[p] += az[p] * f
    end
end
@kernel function _dmo_drift_k!(px, py, pz, @Const(vx), @Const(vy), @Const(vz), @Const(plev), @Const(fx), hasfx::Bool, lid::UInt8, c::Float32)
    p = @index(Global)
    @inbounds if plev[p] == lid && !(hasfx && fx[p] != UInt8(0))
        px[p] = mod(px[p] + vx[p] * c, 1.0f0)
        py[p] = mod(py[p] + vy[p] * c, 1.0f0)
        pz[p] = mod(pz[p] + vz[p] * c, 1.0f0)
    end
end
@kernel function _dmo_drift_kc!(px, py, pz, cx, cy, cz, @Const(vx), @Const(vy), @Const(vz), @Const(plev), @Const(fx), hasfx::Bool, lid::UInt8, c::Float32)
    p = @index(Global)
    @inbounds if plev[p] == lid && !(hasfx && fx[p] != UInt8(0))
        px[p], cx[p] = _cdrift(px[p], cx[p], vx[p] * c)
        py[p], cy[p] = _cdrift(py[p], cy[p], vy[p] * c)
        pz[p], cz[p] = _cdrift(pz[p], cz[p], vz[p] * c)
    end
end
@kernel function _dmo_vmax_k!(out, @Const(vx), @Const(vy), @Const(vz), @Const(plev), lid::UInt8)
    p = @index(Global)
    @inbounds begin
        s = sqrt(vx[p] * vx[p] + vy[p] * vy[p] + vz[p] * vz[p])
        out[p] = ifelse(plev[p] == lid && isfinite(s), s, 0.0f0)
    end
end
# predicted positions: x + v c1 + g c2 per owner level (c1 = D(tp,t)/box, c2 = S(tp,t)/box); c1 = c2 = 0: x itself
@kernel function _dmo_predict_k!(qx, qy, qz, @Const(px), @Const(py), @Const(pz), @Const(cx), @Const(cy), @Const(cz), hascx::Bool,
                                 @Const(vx), @Const(vy), @Const(vz), @Const(ax), @Const(ay), @Const(az), @Const(plev), @Const(c1), @Const(c2), @Const(fx), hasfx::Bool)
    p = @index(Global)
    @inbounds begin
        o = Int(plev[p]) + 1
        a1 = c1[o]; a2 = c2[o]
        (hasfx && fx[p] != UInt8(0)) && (a1 = 0.0f0; a2 = 0.0f0)       # fixed particles never move
        x = px[p]; y = py[p]; z = pz[p]
        if hascx
            x = x + cx[p]; y = y + cy[p]; z = z + cz[p]
        end
        qx[p] = mod(x + vx[p] * a1 + ax[p] * a2, 1.0f0)
        qy[p] = mod(y + vy[p] * a1 + ay[p] * a2, 1.0f0)
        qz[p] = mod(z + vz[p] * a1 + az[p] * a2, 1.0f0)
    end
end

# ── time factors ────────────────────────────────────────────────────────────────────────────────────────────────────────
@inline _dm_sgn(f, t0::Float64, t1::Float64) = t1 >= t0 ? Float64(f(t0, t1)) : -Float64(f(t1, t0))

"Exact factors over [tp, t] (signed; t < tp = backwards): (D, S) with D = drift(tp, t), S = int_tp^t kick(tp, t') d drift(t')  (midpoint rule, 64 intervals)."
function _dm_factors(ev, tp::Float64, t::Float64)
    g = ev.grav
    dr = g.drift === nothing ? ((a, b) -> b - a) : g.drift
    kk = g.kick === nothing ? ((a, b) -> b - a) : g.kick
    D = _dm_sgn(dr, tp, t)
    n = 64; S = 0.0
    for j in 1:n
        t0 = tp + (t - tp) * (j - 1) / n; t1 = tp + (t - tp) * j / n; tm = 0.5 * (t0 + t1)
        S += _dm_sgn(kk, tp, tm) * _dm_sgn(dr, t0, t1)
    end
    return D, S
end

"Particle arrays (px, py, pz) at time `t`: the live arrays when every owned level is at `t`, else predicted positions (never written back)."
function _dm_parts_at!(hier::AMRHierarchy, ev, t::Float64)
    S = ev.grav.dm; nl = length(hier.levels)
    c1 = zeros(Float32, 64); c2 = zeros(Float32, 64); any_ = false
    for m in 0:nl-1
        (S.nown[m + 1] > 0 && S.pt[m + 1] != t) || continue
        D, Sq = _dm_factors(ev, S.pt[m + 1], t)
        c1[m + 1] = Float32(D / hier.box); c2[m + 1] = Float32(Sq / hier.box); any_ = true
    end
    any_ || S.always || return S.parts
    P = S.parts; be = hier.be; hasc = hasproperty(P, :cx)
    _dmo_predict_k!(be)(S.qx, S.qy, S.qz, P.px, P.py, P.pz, hasc ? P.cx : P.px, hasc ? P.cy : P.py, hasc ? P.cz : P.pz, hasc,
                        P.vx, P.vy, P.vz, S.ax, S.ay, S.az, S.plev, to_device(be, c1, Float32), to_device(be, c2, Float32), S.fixed === nothing ? S.plev : S.fixed, S.fixed !== nothing; ndrange = length(P.px))
    return (px = S.qx, py = S.qy, pz = S.qz)
end

"D2: DM density of level `l` at time `t` into `lev.dm` (all particles, predicted to t)."
function _dm_deposit_at!(hier::AMRHierarchy, ev, l::Int, t::Float64)
    S = ev.grav.dm; lev = hier.levels[l + 1]
    isempty(lev.live) && return nothing
    _isfine(hier, l) && error("EvolveLevel DM: level $l is beyond the 21-bit particle path")
    P = _dm_parts_at!(hier, ev, t)
    deposit_particles_level!(hier, l, P; mass_code = S.mass)
    return nothing
end

"D1: every particle with owner >= L takes the owner max(L, finest level containing it); levels >= L are synchronised at time `t`."
function _dm_reown!(hier::AMRHierarchy, ev, L::Int, t::Float64)
    S = ev.grav.dm; be = hier.be; np = length(S.parts.px)
    if !S.inited
        fill!(S.plev, UInt8(0)); S.inited = true
    end
    if !S.frozen                                                  # the frozen control keeps every particle on the root step
        particle_levels!(hier, S.parts, S.pl)
        _dmo_reown_k!(be)(S.plev, S.pl, UInt8(L); ndrange = np)
    end
    for m in 0:min(length(hier.levels), 63)
        S.nown[m + 1] = count(==(UInt8(m)), S.plev)
    end
    for m in L:63; S.pt[m + 1] = t; end
    S.stats[:reown] += 1
    return nothing
end

"D6: gather -grad phi of the particles owned by level `l` (all particles for the frozen control) from the finest level <= l that contains them; `ring` = the parent's potential at the time of this kick."
function _dm_gather!(hier::AMRHierarchy, ev, l::Int, ring)
    S = ev.grav.dm; P = S.parts; be = hier.be
    if S.frozen
        fill!(S.done, UInt8(0))
    else
        _dmo_done_k!(be)(S.done, S.plev, UInt8(l); ndrange = length(P.px))
    end
    lmx = S.frozen ? length(hier.levels) - 1 : l
    ring === nothing || ring isa AbstractArray || ring isa _StRing || error("EvolveLevel DM: the parent ring of the kick must be nothing, a potential array or the ring of a streamed parent (got $(typeof(ring)))")
    real = nothing                                                   # streamed parent: the real level, when a window stands in for it (resident child)
    if ring isa _StRing && !S.frozen
        # a streamed parent: its host potential holds the blend of its two nodes at the kick time while the children run (never the live one)
        l >= 1 && ring.l == l - 1 || error("EvolveLevel DM: the ring of a streamed parent belongs to level $(ring.l), not to the parent of level $l")
        haskey(ring.ss.shared, :pfring_src) || error("EvolveLevel DM: the ring of the streamed parent of level $l is not active (the live potential would be gathered)")
        _EZS_CTL[] === :liveparent ? _st_ring_apply!(_StRing(ring.hier, ring.l, 1.0f0, ring.ss)) : _st_ring_at!(ring)      # (:liveparent = negative control of the tests: the end-of-step potential)
        rl = ring.ss.shared[:lev]
        hier.levels[l] === rl || (real = hier.levels[l]; hier.levels[l] = rl)
    end
    swap = ring isa AbstractArray && !S.frozen && l >= 1 && length(ring) == length(hier.levels[l].phi) && typeof(ring) === typeof(hier.levels[l].phi)
    old = swap ? hier.levels[l].phi : nothing
    swap && (hier.levels[l].phi = ring)
    try
        gather_accel_particles!(hier, P, S.ax, S.ay, S.az; lmax_dm = lmx, order = S.order, done = S.done)
    finally
        swap && (hier.levels[l].phi = old)
        real === nothing || (hier.levels[l] = real)
    end
    return nothing
end

"K1 / K2 of the owned particles: gather at the current positions, v += g f.  Working set (S3b-2b): `t0, t1` = the kick interval; the uniform frame kick of the zoom over it is added to v and, divided by f, to the stored g (W6)."
function _dm_kick!(hier::AMRHierarchy, ev, l::Int, ring, f::Real; t0 = nothing, t1 = nothing)
    S = ev.grav.dm; P = S.parts
    _dm_gather!(hier, ev, l, ring)
    lid = S.frozen ? UInt8(0) : UInt8(l)
    _dmo_kick_k!(hier.be)(P.vx, P.vy, P.vz, S.ax, S.ay, S.az, S.plev, S.fixed === nothing ? S.plev : S.fixed, S.fixed !== nothing, lid, Float32(f); ndrange = length(P.px))
    if S.wset !== nothing && t0 !== nothing && ev.grav.zoom !== nothing
        dv = Float32.(ev.grav.zoom.dv(t0, t1))
        (f != 0 && !all(==(0), dv)) && _dmo_frame_k!(hier.be)(P.vx, P.vy, P.vz, S.ax, S.ay, S.az, S.plev, lid, dv[1], dv[2], dv[3], Float32(1 / f); ndrange = length(P.px))
    end
    return nothing
end

"Drift of the owned particles over [t0, t1] (exact factor `grav.drift`, or the plain `dt`)."
function _dm_drift!(hier::AMRHierarchy, ev, l::Int, t0::Float64, t1::Float64, dt::Float64)
    S = ev.grav.dm; P = S.parts; be = hier.be
    dr = ev.grav.drift === nothing ? dt : Float64(ev.grav.drift(t0, t1))
    c = Float32(dr / hier.box); lid = S.frozen ? UInt8(0) : UInt8(l)
    if hasproperty(P, :cx)
        _dmo_drift_kc!(be)(P.px, P.py, P.pz, P.cx, P.cy, P.cz, P.vx, P.vy, P.vz, S.plev, S.fixed === nothing ? S.plev : S.fixed, S.fixed !== nothing, lid, c; ndrange = length(P.px))
    else
        _dmo_drift_k!(be)(P.px, P.py, P.pz, P.vx, P.vy, P.vz, S.plev, S.fixed === nothing ? S.plev : S.fixed, S.fixed !== nothing, lid, c; ndrange = length(P.px))
    end
    S.pt[(S.frozen ? 0 : l) + 1] = t1
    return nothing
end

"D4: max |v| over the particles owned by level `l`."
function _dm_vmax(hier::AMRHierarchy, ev, l::Int)
    S = ev.grav.dm; P = S.parts
    S.nown[l + 1] > 0 || return 0.0
    _dmo_vmax_k!(hier.be)(S.tmp, P.vx, P.vy, P.vz, S.plev, UInt8(l); ndrange = length(P.px))
    return Float64(maximum(S.tmp))
end

# ── diagnostics / helpers for the root solvers ──────────────────────────────────────────────────────────────────────────
@kernel function _global_from_level0_dm_k!(g, @Const(F), @Const(live_d), @Const(gi0), n1::Int32, n2::Int32, n3::Int32,
                                           B::Int32, ng::Int32, nd::Int32, stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    B3 = B * B * B
    bi = t0 ÷ B3; c = t0 % B3
    @inbounds begin
        slot = live_d[bi + Int32(1)]
        base = (slot - Int32(1)) * stride
        ci = c % B; cj = (c ÷ B) % B; ck = c ÷ (B * B)
        gi = gi0[3*(slot-Int32(1))+Int32(1)] + ci
        gj = gi0[3*(slot-Int32(1))+Int32(2)] + cj
        gk = gi0[3*(slot-Int32(1))+Int32(3)] + ck
        idx = base + _lidx(ci + ng, cj + ng, ck + ng, nd)
        g[(gk * n2 + gj) * n1 + gi + Int32(1)] += Float32(F[idx])
    end
end
"Add the level-0 DM density (`lev.dm`, filled by the D2 deposit) to the global nbase^3 array `g` (the root solvers of the evolve runs call this after the gas gather)."
function add_dm_level0!(hier::AMRHierarchy, g)
    lev = hier.levels[1]
    (isempty(lev.live) || isempty(lev.dm)) && return g
    haskey(lev.tabs, :gi0) || sync_block_geometry!(lev)
    n = length(lev.live) * lev.B^3
    _global_from_level0_dm_k!(lev.be)(g, lev.dm, lev.live_d, _tabi(lev, :gi0), Int32.(hier.nbase)..., Int32(lev.B), Int32(lev.ng), Int32(lev.nd), Int32(lev.stride); ndrange = n)
    return g
end

"Total particle momentum (Float64 sums, code units: sum of mass x v)."
function dm_momentum(hier::AMRHierarchy, ev = EVOLVE[])
    S = ev.grav.dm; P = S.parts
    m = S.mass isa AbstractVector ? Float64.(Array(S.mass)) : fill(Float64(S.mass), length(P.px))
    return (sum(m .* Float64.(Array(P.vx))), sum(m .* Float64.(Array(P.vy))), sum(m .* Float64.(Array(P.vz))))
end

"The particles at time `t` as host Float64 arrays (px, py, pz) (fractions of the box), predicted like the deposit does; for the refinement criterion of the rebuild and for the diagnostics."
function dm_parts_at(hier::AMRHierarchy, t::Real = EVOLVE[].tl[1]; ev = EVOLVE[])
    return _dm_parts_at!(hier, ev, Float64(t))
end

"Max DM density over all levels at time t (deposits every level at t first): the frozen control's t_ff."
function _dm_rhomax_all!(hier::AMRHierarchy, ev, t::Float64)
    r = 0.0
    for l in 0:length(hier.levels)-1
        isempty(hier.levels[l + 1].live) && continue
        _dm_deposit_at!(hier, ev, l, t)
        r = max(r, _census_levelmax(hier, l, :dm))
    end
    return r
end
