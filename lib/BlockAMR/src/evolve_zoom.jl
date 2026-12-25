# evolve_zoom.jl — M21 S3b-2a: one root step of a two-fluid `GasZoom` with the EvolveLevel gas steps (`gaszoom_evolve_step!`; SPEC.md Amendments 4-5, D8-D9).
#
# Stage 2a: resident levels, resident particles, working set W empty: every particle is of group R (production treatment: K1 + drift at the start of the root step, K2 at its END with the final
# potentials of all levels).  Streamed levels / particles, particle bins, the gathered frame source and the mean-acceleration removal raise an error.
#
# Order of one root step (a -> a_next):
#   (1) install_bc, regrid of the root step, drag snapshot;
#   (2) phi^n of the root and all levels: the cached final solve of the last step, else one force evaluation at a (`_ez_phi_n!`); the background (hz.rhoext) and the DM density of every level at t^n are kept;
#   (3) the root step is given (a_next);
#   (4) K1 of the root gas (phi^n + the frame kick w(T/2) - w(0)), K1 + drift of R, the dynamic frame advanced over the whole step;
#   (5) after the root's own hydro step, before the children: root part of the force evaluation at a_next (R at x^{n+1}): the root potential and the background / DM density of every level at t^{n+1}
#       (from the gas before that step the ring of level 1 would be first-order in the root step);
#   (6) the levels l >= 1 by the EvolveLevel order of stepping.jl (phi^n, K1, hydro, phi^{n+1}, K2, children, restrict, reflux), their solves with the background and the DM density linear in time
#       between t^n and t^{n+1} at the level's solve time, the ring from the parent's potential, solver options of hz.mg, source coef 1, rho_mean 0; level 0 is the root (`zr` in advance_level_w!);
#   (7) final solve at t^{n+1} of the root and all levels (the force evaluation of hybrid_compute_accel! on the restricted, refluxed gas, the deposit of R of (5) reused), K2 of the root gas;
#   (8) K2 of R with the potentials of (7), the frame momentum;
#   (9) outside state, Compton drag, outer buffer (`_gz_finish!`).
# Clock: `tl` = drift time since the start of the root step (Float64, T = Float64(lambda) dx_0 of the root); a(t) inverts gc.drift(a, .) (the Float32 lambda of the root is absorbed in a time scale cs, so
# that the kicks of all steps add up to the production factor kick(a, a_next)); coef = 1; grav.kick(t0, t1) = 1.5 Om gc.kick(a(t0), a(t1)); grav.drift = the plain interval.
# Frame (D9): the uniform kick of gas over [t0, t1] is s (w(t1) - w(t0)) / L, s = -1 (dynamic frame: the frame accelerates with g) or +1 (table frame force), w quadratic in t through
# (0, 0), (t(a_m), kf1 g^n), (T, kf1 g^n + kf2 g^{n+1}) with the force at both ends (source = :l1 or the table force); the kicks of any partition of the root step add up to w(T).

mutable struct EZState
    a0::Float64; a1::Float64
    T::Float64                          # root step in clock units (Float64(lambda) dx_0)
    cs::Float64                         # drift time (gc.drift) per clock unit
    tm::Float64                         # clock time of the kick mid-point a_m
    k::Float64                          # 1.5 Om
    sgn::Float64                        # frame kick sign
    kf1::Float64; kf2::Float64
    g0::NTuple{3,Float64}; g1::NTuple{3,Float64}
    L::Float64
    rho0::Any; rho1::Any; rhoT::Any     # level background at t^n, t^{n+1} and at a solve time
    dm0::Dict{Int,Any}; dm1::Dict{Int,Any}
    valid::Bool                         # rho0 / dm0 and the potentials are the final solve of the last step
    a_end::Float64
    sig::Vector{Tuple{Int,Int}}
end
const _EZSTATE = IdDict{Any,Any}()

function _ez_state!(gs::GasZoom)
    st = get(_EZSTATE, gs, nothing)
    st === nothing || return st
    hz = gs.hz
    st = EZState(0.0, 0.0, 0.0, 1.0, 0.0, 1.5 * hz.spec.Ωm, 1.0, 0.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), hz.L,
                 similar(hz.rhoext), similar(hz.rhoext), similar(hz.rhoext), Dict{Int,Any}(), Dict{Int,Any}(), false, NaN, Tuple{Int,Int}[])
    _EZSTATE[gs] = st
    return st
end

_ez_sig(hier::AMRHierarchy) = [(length(l.live), length(l.dm)) for l in hier.levels]

function _ez_check(gs::GasZoom)
    hz = gs.hz; hier = gs.hier
    hz === nothing && error("gaszoom_evolve_step!: needs a HybridZoom")
    (pb = get(_PBINS, hz, nothing)) === nothing || error("gaszoom_evolve_step!: particle bins are not supported")
    if (ps = get(_PSTREAM, hz, nothing)) !== nothing                    # S3b-2c-2 (P5): streamed particles
        ps.pb === nothing || error("gaszoom_evolve_step!: particle bins are not supported with streamed particles")
        ps.main.n <= typemax(Int32) || error("gaszoom_evolve_step!: N_R = $(ps.main.n) exceeds the Int32 original ids of streamed particles")
        (!isempty(_psg_streamed_levels(hier)) && any(k -> startswith(String(k), "selm_"), keys(get(_PSVIRT, ps, Dict{Symbol,Any}())))) && error("gaszoom_evolve_step!: streamed particles with streamed grid levels need the legacy particle store (BAM_PLEAN=0)")
    end
    get(_MEANACC, hz, false) && error("gaszoom_evolve_step!: the mean-acceleration removal is not supported")
    hz.mode === :frame || error("gaszoom_evolve_step!: needs mode = :frame")
    dyn = get(_DYNFRAME, hz, nothing)
    (dyn !== nothing && dyn.source !== :l1) && error("gaszoom_evolve_step!: the frame force source must be :l1 (it is known at any a); :gathered is not supported")
    for l in 1:length(hier.levels)-1                                   # S3b-2c-1: streamed gas levels (resident root, resident particles)
        lev = hier.levels[l + 1]
        _isstreamed(lev) || continue
        ss = _stream(lev)
        any(ch -> ch.resident, ss.chunks) && error("gaszoom_evolve_step!: streamed level $l keeps resident chunks (nresident > 0): the host stores of the DM density would be stale; stream it with nresident = 0")
        (hier.phi_periodic || !_spans_faces(lev)) || error("gaszoom_evolve_step!: streamed level $l reaches opposite box faces under an isolated root")
        (get(_PSORT, hz, nothing) === nothing && get(_PSORTPLAN, hier, nothing) === nothing) || error("gaszoom_evolve_step!: sorted particles with streamed levels are not supported")
    end
    for l in hz.amr_levels+1:length(hier.levels)-1
        isempty(hier.levels[l + 1].live) || error("gaszoom_evolve_step!: level $l is above hz.amr_levels = $(hz.amr_levels) and has no potential solve")
    end
    return nothing
end

# ── clock and factors ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
"Scale factor at clock time t of the root step (bisection on gc.drift(a0, a) = t cs; exact at t = 0 and t = T)."
function _ez_a(gc, st::EZState, t::Real)
    t <= 0 && return st.a0
    t == st.T && return st.a1
    s = Float64(t) * st.cs
    lo = st.a0; hi = max(st.a1, st.a0 * (1 + 1e-9))
    while gc.drift(st.a0, hi) < s
        hi = st.a0 + 2 * (hi - st.a0)
    end
    for _ in 1:90
        mid = 0.5 * (lo + hi)
        gc.drift(st.a0, mid) < s ? (lo = mid) : (hi = mid)
    end
    return 0.5 * (lo + hi)
end
_ez_kick(gc, st::EZState, t0::Real, t1::Real) = st.k * Float64(gc.kick(_ez_a(gc, st, t0), _ez_a(gc, st, t1)))

"w(t) of D9 (3-vector): the quadratic through (0, 0), (tm, kf1 g0), (T, kf1 g0 + kf2 g1)."
function _ez_w(st::EZState, t::Real)
    T = st.T; tm = st.tm; t = Float64(t)
    l1 = t * (t - T) / (tm * (tm - T)); l2 = t * (t - tm) / (T * (T - tm))
    return ntuple(i -> (y1 = st.kf1 * st.g0[i]; y2 = y1 + st.kf2 * st.g1[i]; y1 * l1 + y2 * l2), 3)
end

"Uniform frame kick (code velocity increment) over the clock interval [t0, t1]."
function _ez_dv(st::EZState, t0::Real, t1::Real)
    w1 = _ez_w(st, t1); w0 = _ez_w(st, t0)
    return ntuple(i -> st.sgn * (w1[i] - w0[i]) / st.L, 3)
end

function _ez_ukick!(hier::AMRHierarchy, l::Int, g)
    (g[1] == 0 && g[2] == 0 && g[3] == 0) && return nothing
    lev = hier.levels[l + 1]
    isempty(lev.live) && return nothing
    _uniform_kick_k!(lev.be)(lev.S1, lev.S2, lev.S3, lev.Tau, lev.D, lev.live_d, lev.Dsc, lev.Ssc, lev.Esc,
                             Float32(g[1]), Float32(g[2]), Float32(g[3]), Int32(lev.B), Int32(lev.ng), Int32(lev.nd), Int32(lev.stride); ndrange = length(lev.live) * lev.B^3)
    return nothing
end

# ── potentials ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
"The DM density pool of a level as it is stored: the device array, or the pinned host array of a streamed level (all transfers finished)."
function _ez_dmpool(lev)
    _isstreamed(lev) || return lev.dm
    ss = _stream(lev); _st_sync!(ss.eng)
    return ss.host[:dm]
end
"After the host DM pool of a streamed level was written: the windows of its children must read it again."
_ez_dmdone!(lev) = (_isstreamed(lev) && (ss = _stream(lev); ss.shared[:version] = ss.shared[:version]::Int + 1); nothing)

function _ez_store!(d::Dict{Int,Any}, l::Int, lev::Level)
    src = _ez_dmpool(lev)
    a = get(d, l, nothing)
    (a === nothing || length(a) != length(src) || typeof(a) !== typeof(src)) && (a = _isstreamed(lev) ? Vector{eltype(src)}(undef, length(src)) : similar(src); d[l] = a)
    copyto!(a, src)
    return nothing
end
function _ez_lerp!(dst, a, b, θ::Float64, lev = nothing)
    if θ == 0.0
        copyto!(dst, a)
    elseif θ == 1.0
        copyto!(dst, b)
    else
        t = Float32(θ); s = 1.0f0 - t
        lev !== nothing && _isstreamed(lev) ? _st_host_lerp!(dst, a, b, s, t, _st_dev_fma(lev.be)) : (@. dst = s * a + t * b)      # host pools: the device's rounding (stream.jl)
    end
    return dst
end
_ez_nlev(hz) = min(hz.amr_levels, length(hz.hier.levels) - 1)

"""
After a rebuild of the levels > l (l beyond the particle depth) inside a root step: their stored DM densities at both ends of the step are injected again from those of level l (Amendment 12 Q1).
Injection is linear: the later interpolation in time equals the injection of the interpolated density up to rounding.  The DM pool of level l itself is refilled at each of its solves.
"""
function _ez_reinject!(gs::GasZoom, st::EZState, l::Int)
    hz = gs.hz; hier = gs.hier; levl = hier.levels[l + 1]; nl = length(hier.levels) - 1
    for k in l+1:max(nl, maximum(keys(st.dm0); init = 0), maximum(keys(st.dm1); init = 0))
        (k > nl || isempty(hier.levels[k + 1].live)) && (delete!(st.dm0, k); delete!(st.dm1, k))
    end
    for X in (st.dm0, st.dm1)
        pool = _ez_dmpool(levl)
        (haskey(X, l) && length(X[l]) == length(pool)) || error("EvolveLevel zoom: no stored DM density of level $l for the injection into the rebuilt levels")
        copyto!(pool, X[l]); _ez_dmdone!(levl)
        for k in l+1:_ez_nlev(hz)
            isempty(hier.levels[k + 1].live) && continue
            _ensure_tables!(hier, k)
            _st_with_parent!(() -> dm_from_parent!(hier, k), hier, k)
            _ez_dmdone!(hier.levels[k + 1])
            _ez_store!(X, k, hier.levels[k + 1])
        end
    end
    return nothing
end

"(2) one force evaluation at `a` that also keeps the level background and the DM density of every level at t^n (the same parts as hybrid_compute_accel!)."
function _ez_phi_n!(gs::GasZoom, a::Real; log::Bool = true)
    hz = gs.hz; hier = gs.hier; st = _ez_state!(gs)
    ctx = _hz_root_part!(hz, a; log)
    if hz.amr_levels > 0 && length(hier.levels) > 1
        _hz_level_background!(hz, ctx)
        copyto!(st.rho0, hz.rhoext)
        for l in 1:_ez_nlev(hz)
            isempty(hier.levels[l + 1].live) && continue
            _hz_level_solve!(hz, l)
            _ez_store!(st.dm0, l, hier.levels[l + 1])
        end
    end
    _hz_gather_frame!(hz, ctx)
    return nothing
end

"(5) root part at a_next (log = false), level background and DM density of every level at t^{n+1}."
function _ez_root_solve1!(gs::GasZoom, st::EZState, lw::Int = typemax(Int))
    hz = gs.hz; hier = gs.hier
    streamed = haskey(_PSTREAM, hz)
    ctx = _hz_root_part!(hz, st.a1; log = false, lmax_dep = min(_ez_nlev(hz), lw - 1))      # (streamed particles: pass A deposits the levels <= lmax_dep)
    if hz.amr_levels > 0 && length(hier.levels) > 1
        _hz_level_background!(hz, ctx)
        copyto!(st.rho1, hz.rhoext)
        for l in 1:min(_ez_nlev(hz), lw - 1)                          # (levels >= l_w of a working-set run deposit from their own set)
            lev = hier.levels[l + 1]
            isempty(lev.live) && continue
            _st_with_parent!(hier, l) do
                l <= hz.ldm ? (streamed || deposit_particles_level!(hier, l, hz.parts; mass_code = hz.mass)) : dm_from_parent!(hier, l)
            end
            _ez_store!(st.dm1, l, lev)
        end
    end
    return nothing
end

"(7) final evaluation at a_next on the restricted, refluxed gas: root part, background, all level solves (the deposit of (5) reused), gather."
function _ez_final!(gs::GasZoom, st::EZState, lw::Int = typemax(Int); all::Bool = false)
    hz = gs.hz; hier = gs.hier
    ctx = _hz_root_part!(hz, st.a1; lmax_dep = lw == typemax(Int) ? 0 : (all ? _ez_nlev(hz) : min(_ez_nlev(hz), lw - 1)))      # (streamed particles: the levels with a deposit of pass A; W empty reuses dm1)
    if hz.amr_levels > 0 && length(hier.levels) > 1
        _hz_level_background!(hz, ctx)
        for l in 1:(all ? _ez_nlev(hz) : min(_ez_nlev(hz), lw - 1))   # working set: the levels >= l_w keep the potential of their last step; the others see the true particles
            _hz_level_solve!(hz, l; dmfill = lw == typemax(Int) ? (l_ -> (lv = hier.levels[l_ + 1]; copyto!(_ez_dmpool(lv), st.dm1[l_]); _ez_dmdone!(lv))) : nothing)
        end
    end
    _hz_gather_frame!(hz, ctx)
    return nothing
end

"Level solve of the EvolveLevel steps at clock time t: background and DM density linear in time between t^n and t^{n+1}, ring `bc` from the parent."
function _ez_level_solve!(gs::GasZoom, st::EZState, hier::AMRHierarchy, l::Int, t::Real, bc)
    hz = gs.hz; lev = hier.levels[l + 1]
    isempty(lev.live) && return nothing
    θ = Float64(t) / st.T
    ev = EVOLVE[]; Sd = ev.grav.dm
    if Sd !== nothing && Sd.wset !== nothing && l >= Sd.lmin
        _ws_deposit!(hier, ev, hz, l, Float64(t))                      # S3b-2b: D2 deposit of the set P_l at the solve time
    else
        haskey(st.dm0, l) && haskey(st.dm1, l) || error("EvolveLevel zoom: no DM deposit of level $l at the two ends of the root step")
        _ez_lerp!(_ez_dmpool(lev), st.dm0[l], st.dm1[l], θ, lev); _ez_dmdone!(lev)
    end
    _ez_lerp!(st.rhoT, st.rho0, st.rho1, θ)
    _ensure_tables!(hier, l)
    _isstreamed(lev) || (bc = _st_bc(bc))                              # a resident level under a streamed parent: the parent's ring is evaluated into its window first (a streamed level does it itself)
    solve_gravity_level_mg!(hier, l; source_coef = 1.0, rho_mean = 0.0, use_dm = true, rho_ext = st.rhoT, init = :parent, bc_phi = bc, hz.mg...)
    return nothing
end

"The EvolveLevel gravity options of a root step (zoom closures, clock factors); `dm` = `(; state)` of a working set or nothing."
function _ez_grav(gs::GasZoom, st::EZState, eta_acc, eta_ff, mgerror, lw::Int, dm)
    gc = gs.gc
    zoom = (; rootsolve = () -> _ez_root_solve1!(gs, st, lw), solve = (h, l, t, bc) -> _ez_level_solve!(gs, st, h, l, t, bc), ukick = (h, l, t0, t1) -> _ez_ukick!(h, l, _ez_dv(st, t0, t1)), dv = (t0, t1) -> _ez_dv(st, t0, t1))
    g = (; coef = 1.0, root = (h, c) -> error("EvolveLevel zoom: no root solver"), eta_acc = Float64(eta_acc), eta_ff = Float64(eta_ff), zoom, mgerror,
         kick = (t0, t1) -> _ez_kick(gc, st, t0, t1), drift = (t0, t1) -> t1 - t0, nu_h = 1e-3 * st.T)
    return dm === nothing ? g : merge(g, (; dm))
end

"""
    gaszoom_evolve_step!(gs, a_next; one_step = false, cfl = nothing, eta_acc = 0.3, eta_ff = 0.03, dtfun = nothing, maxsub = 100_000, mgerror = false) -> dτ

One root step a -> a_next of the two-fluid run with the EvolveLevel gas steps (evolve_zoom.jl header: stage S3b-2a, W empty).  `one_step = true` forces every level to one step per root step.
The DM (group R) stays on the root step.  Without this call every other path is unchanged.

`wset = true` (S3b-2b, evolve_wset.jl): l_w = coarsest level that needs more than one step -> the particles of the levels >= l_w are stepped by D1-D7 on the nested working set (`eta_x` = D4 factor);
none: W empty, the path above.  Test switches: `lw_force` (l_w by hand), `wnest = false` (P_l = W at every level), `wmargin` (scale of the selection margin; 0 = negative control), `wcheck` (F2),
`wk2final` (F4, one_step only: K2 of the active particles from the final solve of all levels, as without a working set).
"""
function gaszoom_evolve_step!(gs::GasZoom, a_next::Real; one_step::Bool = false, cfl = nothing, eta_acc::Real = 0.3, eta_ff::Real = 0.03, dtfun = nothing, maxsub::Int = 100_000, mgerror::Bool = false,
                              wset::Bool = false, eta_x::Real = 0.4, lw_force = nothing, wnest::Bool = true, wmargin::Real = 1.0, wcheck::Bool = false, wk2final::Bool = false)
    wk2final && !one_step && error("gaszoom_evolve_step!: wk2final needs one_step = true")
    gc = gs.gc; hier = gs.hier; hz = gs.hz; a = gs.a
    a_next > a || error("gaszoom_evolve_step!: a_next must exceed a")
    _ez_check(gs)
    am = sqrt(a * a_next)
    dτ = gc.drift(a, a_next); dx0 = level_dx(hier, 0)
    hier.λ = Float32(dτ / dx0)
    # (1)
    install_bc!(gs, a, a_next)
    o = gs.outside
    did = _gz_regrid!(gs, a)
    hz.nstep += 1
    xe0 = gas_xe(gc, o)
    gs.drag && drag_snapshot!(hier)
    st = _ez_state!(gs)
    st.a0 = a; st.a1 = a_next; st.L = hz.L; st.k = 1.5 * hz.spec.Ωm
    st.T = Float64(hier.λ) * dx0; st.cs = dτ / st.T
    st.kf1 = st.k * gc.kick(a, am); st.kf2 = st.k * gc.kick(am, a_next)
    st.tm = gc.drift(a, am) / st.cs
    # (2)
    if did || !st.valid || !hz.acc_valid || st.a_end != a || st.sig != _ez_sig(hier)
        _ez_phi_n!(gs, a; log = !hz.acc_valid)       # (a valid cached evaluation is already in the window logs)
    end
    dyn = get(_DYNFRAME, hz, nothing)
    if dyn === nothing
        st.sgn = 1.0
        st.g0 = Tuple(Float64.(_frame(hz.spec, a)[4])); st.g1 = Tuple(Float64.(_frame(hz.spec, a_next)[4]))
    else
        st.sgn = -1.0
        st.g0 = Tuple(Float64.(dyn.g)); st.g1 = Tuple(Float64.(_dyn_external_accel!(hz, dyn, _frame(hz.spec, a_next)[1])))
    end
    # (3b) working set (S3b-2b): l_w from the actual dt_need; W copied at t^n before K1 + drift
    nl = length(hier.levels)
    fr = one_step ? [[1.0] for _ in 1:nl] : nothing
    lw = typemax(Int); ws = nothing; Sws = nothing; lwd = 0              # lwd = l_w when it is beyond the particle depth (W empty, Amendment 12 Q1)
    if wset
        ws = _ws_get!(hz); _ws_check_depth(hz)
        lwc = lw_force !== nothing ? Int(lw_force) : _ws_find_lw(gs, st, ws, () -> set_evolve!(hier; cfl, maxsub, fracs = nothing, dtfun, grav = _ez_grav(gs, st, eta_acc, eta_ff, mgerror, typemax(Int), nothing)), eta_x)
        if lwc !== nothing && lwc > _ws_ldm(hz)
            lwd = lwc
            empty!(ws.stats); empty!(ws.sizes); ws.lw = lwd
        elseif lwc !== nothing
            lw = lwc
            Sws = _ws_build!(gs, st, ws, lw, _ez_grav(gs, st, eta_acc, eta_ff, mgerror, lw, nothing); nest = wnest, scale = wmargin, check = wcheck, eta_x)
        else
            empty!(ws.stats); empty!(ws.sizes); ws.lw = 0
        end
    end
    # (4)
    Th = 0.5 * st.T
    grav_kick_level_pool!(hier, 0, _ez_kick(gc, st, 0.0, Th))
    _ez_ukick!(hier, 0, _ez_dv(st, 0.0, Th))
    lev0 = hier.levels[1]
    p0 = get(PFCACHE, (objectid(lev0), :phi0), nothing)
    (p0 === nothing || length(p0) != length(lev0.phi) || typeof(p0) !== typeof(lev0.phi)) && (p0 = similar(lev0.phi); PFCACHE[(objectid(lev0), :phi0)] = p0)
    copyto!(p0, lev0.phi)                                                   # phi^n of the root: the ring of level 1 runs from here to the root potential of (5)
    _gz_pkick!(hz, st.kf1)
    dyn === nothing || _dyn_kick_drift!(dyn, st.kf1, hz.spec.drift_factor(a, a_next))
    _gz_pdrift!(hz, gc.drift(a, a_next))
    # (6), with (5) inside: advance_level_w! calls `rootsolve` after the hydro step of the root and before the children
    _gm_units!(gs, am)
    prev = (LEVELSTEP[], EVOLVE[])
    try
        grav = _ez_grav(gs, st, eta_acc, eta_ff, mgerror, lw, Sws === nothing ? nothing : (; state = Sws))
        set_evolve!(hier; cfl, maxsub, fracs = fr, dtfun, grav, regrid = hz.policy === nothing ? nothing : Sws !== nothing ? _ws_regrid(gs, lw) : lwd > 0 ? _ws_regrid(gs, lwd, st) : nothing)
        ev = EVOLVE[]; fill!(ev.tl, 0.0)
        ns0 = copy(hier.nstep)
        advance_level_w!(hier, 0, hier.λ; chem = gs.chem === nothing ? nothing : _chem_args(gs, am))
        Sws === nothing || (ws.stats[:lowsteps] = Float64(count(l -> hier.nstep[l + 1] - ns0[l + 1] > 1, 0:min(lw - 1, length(hier.nstep) - 1))))   # W1: levels < l_w that took more than one step (counted, not an error)
    finally
        LEVELSTEP[] = prev[1]; EVOLVE[] = prev[2]
    end
    Sws === nothing || _ws_finish!(ws, hz, :x)                         # the true x of the active particles, before the final solve
    outside_chem_step!(o, gc, a, a_next, dτ; itcap = get(something(gs.chem, (;)), :itcap, 5000), dtfrac = get(something(gs.chem, (;)), :dtfrac, 0.1))
    # (7)
    _ez_final!(gs, st, lw; all = wk2final && Sws !== nothing)
    grav_kick_level_pool!(hier, 0, _ez_kick(gc, st, Th, st.T))
    _ez_ukick!(hier, 0, _ez_dv(st, Th, st.T))
    # The covered root cells already hold the restriction of the kicked level 1; the root kick above adds a second half kick there.  Restore the restriction: these cells
    # enter the slopes of the ghost prolongation and the root fluxes next to level 1 in the next step (density, hence phi, is unchanged by this).
    length(hier.levels) > 1 && !isempty(hier.levels[2].live) && restrict_level!(hier, 1)
    # (8)
    _gz_pkick!(hz, st.kf2)
    (Sws === nothing || wk2final) || _ws_finish!(ws, hz, :v)                         # their true v (K2 of the others is done)
    dyn === nothing || (dyn.pd .+= st.kf2 .* dyn.g)
    hz.a = a_next
    # (9)
    _gz_finish!(gs, a, a_next, am, dτ, xe0)
    st.rho0, st.rho1 = st.rho1, st.rho0
    st.dm0, st.dm1 = st.dm1, st.dm0
    st.valid = Sws === nothing; st.a_end = a_next; st.sig = _ez_sig(hier)
    _pools_check(hier, "end of gaszoom_evolve_step!")
    return dτ
end

# ── S4 R3: the root step of GAS_EVOLVE=2 (SPEC.md Amendment 14, CORRECTION of 25 Dec 2026) ─────────────────────────────────────────────────────────────────────────────────────────────
# dt_root = min(level-0 hydro CFL, particle crossing 0.3 dx0 / vmax, level-0 dt_need (acceleration, free fall), DMAX, cadence).  No DMIN, no floor, no clamp.  The cadence is an output / stop-check interval
# (one root step could otherwise run through the whole collapse), not a stability limit.

"Free-fall coefficient of `H t_ff = c / sqrt(rho / rho_b)` for a density relative to the BARYON mean: c = (pi/2) sqrt(Om / Ob) (3.958 at Planck-like values; the old 0.44 is 9 times too small)."
rootstep_ff_coef(Ωm::Real, Ωb::Real) = (π / 2) * sqrt(Float64(Ωm) / Float64(Ωb))

"Largest `a_next` with `gc.drift(a, a_next) = dτ` (the fixed point on the RK2 map and the exact drift of `gas_timestep`)."
function _a_after_drift(gc, a::Real, dτ::Real)
    k1 = gas_dadtau(gc, a); amid = a + 0.5 * k1 * dτ
    an = a + gas_dadtau(gc, amid) * dτ
    for _ in 1:3
        d = gc.drift(a, an)
        an += (dτ - d) * gas_dadtau(gc, 0.5 * (a + an))
    end
    return an
end

"""
    rootstep_dtneed_level0(ga, rho0, ν, dx0; eta_acc = 0.3, eta_ff = 0.03) -> (acc, ff)

The gravity limits of `_eg_dtneed_level` for the root level (same formulas, drift units; clock = drift to the Float32 rounding of lambda): `acc = eta_acc sqrt(dx0 / (nu ga))`
with `ga` = max |grad phi| of level 0 and `nu` = kick / drift (code acceleration per unit drift); `ff = eta_ff sqrt(3 pi / (32 (nu / 4 pi) rho0))`, `rho0` = max density of level 0 (code units).
A limit is Inf when its input is not positive.
"""
function rootstep_dtneed_level0(ga::Real, rho0::Real, ν::Real, dx0::Real; eta_acc::Real = 0.3, eta_ff::Real = 0.03)
    acc = ga > 0 ? Float64(eta_acc) * sqrt(Float64(dx0) / (Float64(ν) * Float64(ga))) : Inf
    ff = (rho0 > 0 && ν > 0) ? Float64(eta_ff) * sqrt(3π / (32 * (Float64(ν) / 4π) * Float64(rho0))) : Inf
    return (; acc, ff)
end

"Cadence limit in dln a: `frac` (GAS_CADENCE) x the TRUE free-fall time of the densest gas cell, `coef / sqrt(rhomax_b)` with rhomax_b relative to the baryon mean (Inf if rhomax_b <= 0)."
rootstep_cadence_dlna(frac::Real, coef::Real, rhomax_b::Real) = rhomax_b > 0 ? Float64(frac) * Float64(coef) / sqrt(Float64(rhomax_b)) : Inf

"""
    rootstep_select(gc, a; cfl, part, acc, ff, dlna_max, dlna_cad) -> (; a_next, dtau, active, limits)

The root step from the individual limits.  `cfl`, `part`, `acc`, `ff` are drift times (Inf = absent); `dlna_max` (DMAX) and `dlna_cad` are limits in ln a.  `limits` holds every limit in drift units
(the two dln a limits converted by `gc.drift(a, a exp(dl))`) and `active` the name of the smallest (first in the order cfl, part, acc, ff, dmax, cadence on a tie).  When a dln a limit is active
`a_next = a exp(dl)` exactly; otherwise `a_next` inverts `gc.drift(a, a_next) = dtau`.  Nothing is floored.
"""
function rootstep_select(gc, a::Real; cfl::Real, part::Real = Inf, acc::Real = Inf, ff::Real = Inf, dlna_max::Real, dlna_cad::Real = Inf)
    dmax = gc.drift(a, a * exp(Float64(dlna_max)))
    cad = isfinite(dlna_cad) ? gc.drift(a, a * exp(Float64(dlna_cad))) : Inf
    limits = (; cfl = Float64(cfl), part = Float64(part), acc = Float64(acc), ff = Float64(ff), dmax = Float64(dmax), cadence = Float64(cad))
    names = keys(limits); vals = values(limits)
    i = argmin(collect(vals)); active = names[i]
    if active === :dmax
        an = a * exp(Float64(dlna_max)); dτ = dmax
    elseif active === :cadence
        an = a * exp(Float64(dlna_cad)); dτ = cad
    else
        dτ = vals[i]; an = _a_after_drift(gc, a, dτ); dτ = gc.drift(a, an)
    end
    return (; a_next = an, dtau = dτ, active, limits)
end

"""
    root_step_limits(gs; dlna_max, cadence, ff_coef, rhomax_b, eta_acc = 0.3, eta_ff = 0.03, cfl_part = 0.3) -> (; a_next, dtau, active, limits, nu, ga, rho0)

R3: the root step of `gaszoom_evolve_step!` before it is taken.  Hydro CFL and particle limit: `_gas_dtau_limits` (the pieces of `gas_timestep`).  Level-0 dt_need: `rootstep_dtneed_level0` from the max |grad phi| and
max density of level 0 as they stand now.  REQUIRES the root potential at the current `a`: `hz.acc_valid` (the final solve of the previous root step, which is also the phi^n the step uses; the first step needs
`hybrid_compute_accel!(hz, a)` first) -- an error otherwise, never a stale value.  `nu` = kick/drift is evaluated on the sub-interval 1e-3 x min(CFL limits, DMAX) as `_eg_nu` does on 1e-3 T
(the step T is not known yet; the difference is O(1e-3 dln a)).  `rhomax_b` = current maximum gas density relative to the baryon mean (the caller refreshes it every step); `ff_coef` from `rootstep_ff_coef`.
"""
function root_step_limits(gs::GasZoom; dlna_max::Real, cadence::Real, ff_coef::Real, rhomax_b::Real, eta_acc::Real = 0.3, eta_ff::Real = 0.03, cfl_part::Real = 0.3)
    gc = gs.gc; hier = gs.hier; hz = gs.hz; a = gs.a
    (hz !== nothing && hz.acc_valid) || error("root_step_limits: the root potential at a = $a is not valid (hz.acc_valid = false); call hybrid_compute_accel!(hz, a) first")
    cfl, part = _gas_dtau_limits(gs; cfl_part)
    h = 1.0e-3 * min(cfl, part, Float64(gc.drift(a, a * exp(Float64(dlna_max)))))
    ah = _a_after_drift(gc, a, h)
    k = 1.5 * hz.spec.Ωm
    ν = k * Float64(gc.kick(a, ah)) / Float64(gc.drift(a, ah))
    dx0 = level_dx(hier, 0)
    ga = Float64(_census_levelmax(hier, 0, :phi)); ρ0 = Float64(max_rho(hier, 0))
    nd = rootstep_dtneed_level0(ga, ρ0, ν, dx0; eta_acc, eta_ff)
    r = rootstep_select(gc, a; cfl, part, acc = nd.acc, ff = nd.ff, dlna_max, dlna_cad = rootstep_cadence_dlna(cadence, ff_coef, rhomax_b))
    return (; r..., nu = ν, ga, rho0 = ρ0)
end
