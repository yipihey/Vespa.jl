# evolve_grav.jl — M21 S3a: gas self-gravity on the per-level steps of `set_evolve!(hier; grav = (...))`.
#
# Order of one step of level l (SPEC.md, Amendment 3):
#   (a) phi_l^n : level solve (MG) with the Dirichlet ring of the parent's phi interpolated linearly in time to the ACTUAL time of this step
#       (root: the root solver on the current level-0 density).  It is done in the PARENT's child loop BEFORE dt is chosen (`_eg_presolve!`), so that
#   (b) dt_need = min(CFL, eta_acc sqrt(dx/|g|max), eta_ff sqrt(3 pi/(32 G rho_max)), dtfun) sees the potential of the child's current state;
#   (c) K1 (dt/2) with phi^n, stash the old state, hydro (+ chemistry);
#   (d) phi_l^{n+1} from the advanced density, ring at theta1 (every level, leaf included; root: the root solver);
#   (e) the children, whose ring is linear in time between phi^n and phi^{n+1}; then K2 (dt/2) with phi^{n+1} (a leaf level: K2 at once).  K2 comes after the children so that both
#       states their coarse-fine ghosts are interpolated from carry this level's half kick; `_eg_ghost_kick!` adds the rest of the kick up to the child's own time (SPEC Amendment 6);
#   (f) restrict + reflux; the next step's (a) sees the corrected density.
# With grav set, the chemistry runs BEFORE K2 (hydro, chem, solve, K2); without it the order is hydro, K2, chem as before.
# `grav` = (coef, root, eta_acc = 0.3, eta_ff = 0.03, solve = (; mg = true, ncycle, mgeps, rho_mean, ...)):
#   coef  : 4 pi G in code units (source of  lap(phi) = coef (rho - rho_mean)), a number or a function of the level time t_l (Float64 drift time);
#   root  : (hier, coef) -> flat nbase^3 Float32 phi (device array) from the current level-0 density (periodic FFT or isolated Hockney); level 0's pool is filled by `phi_from_global!`.
#   periodic : false when `root` is an isolated solve (`set_phi_periodic!`: no multigrid coupling across the box faces); unset: the hierarchy's flag stays (default periodic).
# The Float64 level times live in EVOLVE[].tl (index level + 1): a parent sets its child's start time before the child's presolve.
# `grav.zoom` (M21 S3b-2a, evolve_zoom.jl; nothing = unchanged): (solve(hier, l, t, bc), ukick(hier, l, t0, t1), dv(t0, t1), rootsolve()) = the level solve of a HybridZoom (background and DM density at the level time t) and the
# uniform frame kick of a level step; level 0 is the root of a root step driven by `gaszoom_evolve_step!` (its phi, K1/K2 and phi stash are done there, K2 after the children).

const _EG_DEFAULT_SOLVE = (; mg = true, ncycle = 4, nu1 = 3, nu2 = 3, nub = 80, mgeps = 1.0e-5)

function _eg_normalize(g, hier = nothing)
    hasproperty(g, :coef) && hasproperty(g, :root) || error("set_evolve!: grav needs `coef` (number or function of t) and `root` (hier, coef) -> flat phi")
    solve = merge(_EG_DEFAULT_SOLVE, hasproperty(g, :solve) ? g.solve : (;))
    frozen = hasproperty(g, :frozen) ? Bool(g.frozen) : false
    dm = nothing
    if hasproperty(g, :dm) && g.dm !== nothing
        hier === nothing && error("set_evolve!: grav.dm needs the hierarchy")
        d = g.dm
        dm = hasproperty(d, :state) ? d.state : DMState(hier, d.parts; mass = d.mass, order = hasproperty(d, :order) ? d.order : 2, eta_x = hasproperty(d, :eta_x) ? d.eta_x : 0.4, frozen, fixed = hasproperty(d, :fixed) ? d.fixed : nothing)
        solve = merge(solve, (; use_dm = true))
    end
    kick = hasproperty(g, :kick) ? g.kick : nothing
    drift = hasproperty(g, :drift) ? g.drift : nothing
    (kick !== nothing && drift === nothing) && (drift = (t0, t1) -> t1 - t0)
    (hasproperty(g, :periodic) && hier !== nothing) && set_phi_periodic!(hier, Bool(g.periodic))
    empty!(MGREC)
    return (; coef = g.coef, root = g.root, eta_acc = Float64(hasproperty(g, :eta_acc) ? g.eta_acc : 0.3),
            eta_ff = Float64(hasproperty(g, :eta_ff) ? g.eta_ff : 0.03), solve,
            frozen, root_floor = Float64(hasproperty(g, :root_floor) ? g.root_floor : 0.0),
            dm, kick, drift, nu_h = Float64(hasproperty(g, :nu_h) ? g.nu_h : 1e-4), zoom = hasproperty(g, :zoom) ? g.zoom : nothing,
            global_step = hasproperty(g, :global_step) ? Bool(g.global_step) : false,
            mgerror = hasproperty(g, :mgerror) ? Bool(g.mgerror) : false, mglog = Any[])
end

"Kick factor over [t0, t1]: `grav.kick` or the plain interval value `plain` (bitwise the S3a value when unset)."
_eg_kick(ev, t0::Real, t1::Real, plain::Real) = ev.grav.kick === nothing ? plain : Float64(ev.grav.kick(Float64(t0), Float64(t1)))
"nu = kick/drift (code acceleration per unit drift time) at time t; 1 when unset."
_eg_nu(ev, t::Real) = ev.grav.kick === nothing ? 1.0 : (h = ev.grav.nu_h; Float64(ev.grav.kick(Float64(t), Float64(t) + h)) / Float64(ev.grav.drift(Float64(t), Float64(t) + h)))

"selfgrav NamedTuple of the solver options at level time `t` (coef evaluated)."
function _eg_sg(ev, t::Real)
    g = ev.grav
    m = merge(g.solve, (; coef = g.coef isa Function ? Float64(g.coef(Float64(t))) : Float64(g.coef)))
    return (g.dm === nothing && g.zoom === nothing) ? m : merge(m, (; t = Float64(t)))
end

"Max density over the active cells of level `l` (resident or streamed; evolve_census.jl's reduction)."
max_rho(hier::AMRHierarchy, l::Int) = _census_levelmax(hier, l, :rho)

# (b) the gravity limits of dt_need (drift-time units)
function _eg_dtneed(hier::AMRHierarchy, l::Int, ev)
    g = ev.grav
    if g.frozen
        # NEGATIVE CONTROL (the L28P1 scheme): phi is solved once per ROOT step and frozen; the root step is max(0.44 t_ff(rho_max), floor), the children follow the CFL step only
        l == 0 || return Inf
        c = g.coef isa Function ? Float64(g.coef(ev.tl[l + 1])) : Float64(g.coef)
        ρm = maximum(max_rho(hier, ll) for ll in 0:length(hier.levels)-1)
        g.dm === nothing || (ρm = max(ρm, _dm_rhomax_all!(hier, ev, ev.tl[1])))       # rho_max of gas AND DM
        tff = ρm > 0 ? sqrt(3π / (32 * (c / 4π) * ρm)) : Inf
        return max(0.44 * tff, g.root_floor)
    end
    if g.global_step                                     # reference run: ONE global step = the smallest dt_need of any level (all levels solved top-down first); the children take exactly the root step
        l == 0 || return Inf
        sg = _eg_sg(ev, ev.tl[1])
        dt = Inf
        for ll in 0:length(hier.levels)-1
            isempty(hier.levels[ll + 1].live) && continue
            ll >= 1 && (g.dm === nothing || _dm_deposit_at!(hier, ev, ll, ev.tl[1]); _level_grav_solve!(hier, ll, sg, true, nothing))
            dt = min(dt, _eg_dtneed_level(hier, ll, ev))
        end
        return dt
    end
    return _eg_dtneed_level(hier, l, ev)
end
function _eg_dtneed_level(hier::AMRHierarchy, l::Int, ev)
    g = ev.grav; dt = Inf
    tt = g.global_step ? ev.tl[1] : ev.tl[l + 1]
    c = g.coef isa Function ? Float64(g.coef(tt)) : Float64(g.coef)
    ν = _eg_nu(ev, tt)
    c *= ν
    ga = _census_levelmax(hier, l, :phi)      # max |grad phi| (the kick's own operator), resident or streamed
    ga > 0 && (dt = min(dt, g.eta_acc * sqrt(level_dx(hier, l) / (ν == 1.0 ? ga : ν * ga))))
    ρm = max_rho(hier, l)
    (ρm > 0 && c > 0) && (dt = min(dt, g.eta_ff * sqrt(3π / (32 * (c / 4π) * ρm))))
    if g.dm !== nothing && l >= g.dm.lmin                   # D4: particle crossing of the particles owned by l (levels below a working set's l_w have no particles of their own)
        vm = _dm_vmax(hier, ev, l)
        vm > 0 && (dt = min(dt, g.dm.eta_x * level_dx(hier, l) / vm))
    end
    return dt
end

# phi of level l from the current state: root = root solver + level-0 pool fill; l >= 1 = the level MG solve with the Dirichlet ring `bc`
# (DM: the D2 deposit at the time sg.t first; D7: the MG record of the solve is checked)
function _eg_phi_solve!(hier::AMRHierarchy, l::Int, ev, sg, bc)
    if ev.grav.zoom !== nothing
        l >= 1 || error("EvolveLevel zoom: the root potential is solved by the root part of the force evaluation")
        c0 = get(MGREC, l, nothing); c0 = c0 === nothing ? 0.0 : c0[2]
        ev.grav.zoom.solve(hier, l, sg.t, bc)
        _eg_mgcheck!(ev, l, c0)
        return nothing
    end
    dm = ev.grav.dm
    if l == 0
        dm === nothing || _dm_deposit_at!(hier, ev, 0, sg.t)
        φg = ev.grav.root(hier, sg.coef)
        phi_from_global!(hier, φg)
        if ev.grav.frozen                                  # control: every level solved ONCE, top-down, at the start of the root step; never again
            for ll in 1:length(hier.levels)-1
                isempty(hier.levels[ll + 1].live) && continue
                dm === nothing || _dm_deposit_at!(hier, ev, ll, sg.t)
                _level_grav_solve!(hier, ll, sg, true, nothing)
                _eg_mgcheck!(ev, ll, 0.0)
            end
        end
    else
        dm === nothing || _dm_deposit_at!(hier, ev, l, sg.t)
        c0 = get(MGREC, l, nothing); c0 = c0 === nothing ? 0.0 : c0[2]
        _level_grav_solve!(hier, l, sg, true, bc)
        _eg_mgcheck!(ev, l, c0)
    end
    return nothing
end
# D7: a solve that reached the cycle cap above the tolerance is an error when grav.mgerror
function _eg_mgcheck!(ev, l::Int, c0::Float64)
    ev.grav.mgerror || return nothing
    r = get(MGREC, l, nothing)
    (r !== nothing && r[2] > c0) && error("EvolveLevel D7: the level-$l multigrid solve hit the cycle cap above the tolerance (relative residual $(r[3]), cycles $(r[4]))")
    return nothing
end

_eg_kick_signed(ev, t0::Real, t1::Real) = t1 == t0 ? 0.0 : t1 > t0 ? _eg_kick(ev, t0, t1, t1 - t0) : -_eg_kick(ev, t1, t0, t0 - t1)
"Set the kick that `fill_ghosts!` adds to the coarse-fine ghosts of level `l`: from the parent's half step ev.th[l] (the kick both parent states carry) to the time `t`.  `phi` = parent potential of the fill (nothing: the parent's pool)."
function _eg_ghost_kick!(ev, l::Int, t::Real, phi)
    ev.gk[l + 1] = nothing
    l >= 1 || return false
    th = ev.th[l]
    kf = Float32(_eg_kick_signed(ev, th, t))
    dv = (ev.grav.zoom === nothing || t == th) ? (0.0f0, 0.0f0, 0.0f0) : Float32.(ev.grav.zoom.dv(th, t))
    (kf == 0 && all(==(0), dv)) && return false
    phi isa _StRing && _st_ring_at!(phi)                          # streamed parent: its window serves the ring at the time of this fill
    ev.gk[l + 1] = (; kf, dv, phi = phi isa AbstractArray ? phi : nothing)
    return true
end

# the parent's child loop solved phi^n of level `l` before choosing its dt: mark it so that the step does not solve again
function _eg_presolve!(hier::AMRHierarchy, l::Int, ev, ring)
    ev.grav.frozen && return nothing
    isempty(hier.levels[l + 1].live) && return nothing
    if ev.grav.zoom !== nothing && ev.tl[l + 1] == 0.0                     # the potentials of the start of the root step were solved by the root-step driver
        ev.pres[l] = true
        return nothing
    end
    (ev.grav.dm === nothing || l < ev.grav.dm.lmin) || _dm_reown!(hier, ev, l, ev.tl[l + 1])        # D1: the levels >= l are synchronous at the start of this step
    _st_with_parent!(() -> _eg_phi_solve!(hier, l, ev, _eg_sg(ev, ev.tl[l + 1]), ring === nothing ? nothing : ring.a), hier, l)     # (a resident level under a streamed parent solves through the parent's window)
    ev.pres[l] = true
    return nothing
end
function _eg_take_pres!(ev, l::Int)
    ev.grav.frozen && return l != 0                             # (control: only the root step's entry solves, every level at once)
    r = get(ev.pres, l, false)
    r && (ev.pres[l] = false)
    return r
end

"""
    evolve_root!(hier, t_end; maxsteps = 1_000_000) -> nsteps

Root steps of the per-level scheme with gravity (`set_evolve!(...; grav)`): phi^n of the root, dt_need of the root level (all limits), `dt = rem/ceil(rem/dt_need)`,
`advance_level_w!`.  The Float64 clock `EVOLVE[].tl[1]` runs to `t_end` exactly (the last step is the remainder).
"""
function evolve_root!(hier::AMRHierarchy, t_end::Real; maxsteps::Int = 1_000_000, on_step = nothing)
    ev = EVOLVE[]; (ev === nothing || ev.grav === nothing) && error("evolve_root!: set_evolve!(hier; grav = ...) first")
    dx0 = level_dx(hier, 0); k = 0
    while true
        rem = Float64(t_end) - ev.tl[1]
        rem > 1e-12 * abs(Float64(t_end)) || break
        k += 1; k > maxsteps && error("evolve_root!: more than $maxsteps root steps (runaway)")
        ev.tl[1] = ev.tl[1]                                   # (clock unchanged)
        ev.grav.dm === nothing || _dm_reown!(hier, ev, 0, ev.tl[1])
        ev.grav.frozen || (_eg_phi_solve!(hier, 0, ev, _eg_sg(ev, ev.tl[1]), nothing); ev.pres[0] = true)
        dn = _evolve_dtneed(hier, 0, ev)
        n = isfinite(dn) && dn > 0 ? max(1, ceil(Int, rem / dn - 1e-10)) : 1
        dt = rem / n
        λ = Float32(dt / dx0)
        t0 = ev.tl[1]
        advance_level_w!(hier, 0, λ)
        ev.tl[1] = n == 1 ? Float64(t_end) : t0 + Float64(λ) * dx0
        isempty(MGREC) || push!(ev.grav.mglog, (ev.tl[1], Dict(kk => copy(v) for (kk, v) in MGREC)))      # D7: reported at every root step
        on_step === nothing || on_step(hier, ev.tl[1]) === true && break                # (callback returning true stops the run)
    end
    return k
end
