# stepping.jl — hierarchy time integration.
#
# Phase 1 (this file, no subcycling yet): every level advances the SAME dt per
# hierarchy step, SSP-RK2, with the coarse–fine machinery live: fine ghosts
# prolong from the parent stage state (θ=0 for stage 1, θ=1 for stage 2 —
# exactly the RK boundary state), C/F fluxes are captured per stage (weight ½
# each), then reflux corrects the uncovered coarse cells and restriction
# overwrites the covered ones.  λ_l = dt/dx_l per level here; the strict-2:1
# W-cycle (Phase 3) collapses them into the single global λ.

# ── phase timers (ENV-gated, sync-accurate) ──────────────────────────────────
# Attribute per-root-step wall time to (phase, level).  OFF by default (zero
# overhead — the _tic guard returns before any sync).  enable_timers!() turns it
# on; each _tic/_toc pair synchronizes the backend so async GPU kernels are
# actually attributed to their phase (perturbs overlap, but that's the point of
# a cost breakdown).  Report with timer_report().
const _TIMERS = Dict{Tuple{Symbol,Int},Float64}()
const _TCOUNT = Dict{Tuple{Symbol,Int},Int}()
const _TON    = Ref(false)
enable_timers!(on::Bool = true) = (_TON[] = on; on)
reset_timers!() = (empty!(_TIMERS); empty!(_TCOUNT); nothing)

@inline function _tic(be)
    _TON[] || return 0.0
    KA.synchronize(be)
    return time()
end
@inline function _toc(be, phase::Symbol, l::Int, t0)
    _TON[] || return nothing
    KA.synchronize(be)
    k = (phase, l)
    _TIMERS[k] = get(_TIMERS, k, 0.0) + (time() - t0)
    _TCOUNT[k] = get(_TCOUNT, k, 0) + 1
    return nothing
end

"Formatted per-(phase,level) timing breakdown since the last reset_timers!()."
function timer_report(; io = stdout)
    isempty(_TIMERS) && (println(io, "[timers] (none)"); return nothing)
    tot = sum(values(_TIMERS))
    println(io, "── phase timers ── total ", round(tot, digits = 3), " s")
    # by phase (summed over levels)
    byphase = Dict{Symbol,Float64}()
    for ((p, _), v) in _TIMERS; byphase[p] = get(byphase, p, 0.0) + v; end
    for (p, v) in sort(collect(byphase); by = x -> -x[2])
        @printf(io, "  %-16s %8.3f s  %5.1f%%\n", p, v, 100v / tot)
    end
    println(io, "  ── by (phase, level) ──")
    for ((p, l), v) in sort(collect(_TIMERS); by = x -> -x[2])
        v / tot < 0.01 && continue
        @printf(io, "  %-16s L%-2d %8.3f s  %5.1f%%  (%d calls)\n",
                p, l, v, 100v / tot, _TCOUNT[(p, l)])
    end
    return nothing
end

"""
    hierarchy_rk2_step!(hier, dt) -> nothing

One synchronous SSP-RK2 step of the whole hierarchy over `dt` (same dt on every
level — the Phase-1/2 integrator).  Final state lands in the R buffers.
"""
function hierarchy_rk2_step!(hier::AMRHierarchy, dt::Real; reflux::Bool = true)
    L = length(hier.levels) - 1
    λl(l) = Float32(dt / level_dx(hier, l))
    for l in 0:L                                     # ── stage 1: O = R − λΔF(R)
        isempty(hier.levels[l+1].live) && continue
        fill_ghosts!(hier, l; θ = 0.0f0, buf = :R)
        stage_level!(hier, l, λl(l); w = 0.0f0, IN = :R, OUT = :O)
        reflux && l >= 1 && capture_cf!(hier, l; buf = :R, wf = 0.5f0, wc = 0.5f0)
    end
    for l in 0:L                                     # ── stage 2: R = ½R + ½(O − λΔF(O))
        isempty(hier.levels[l+1].live) && continue
        fill_ghosts!(hier, l; θ = 1.0f0, buf = :O)
        stage_level!(hier, l, λl(l); w = 0.5f0, IN = :O, OUT = :R)
        reflux && l >= 1 && capture_cf!(hier, l; buf = :O, wf = 0.5f0, wc = 0.5f0)
    end
    for l in L:-1:1                                  # ── couple levels downward
        isempty(hier.levels[l+1].live) && continue
        reflux && reflux_apply!(hier, l, λl(l - 1))
        restrict_level!(hier, l)
    end
    hier.nstep[1] += 1
    return nothing
end

# ── strict 2:1 W-cycle (fine-first, frozen coarse ghosts) ─────────────────────
"""
    compute_lambda!(hier) -> λ::Float32

The ONE global fraction λ = dt_l/dx_l for the whole hierarchy: under strict 2:1
binary subcycling every level satisfies its CFL iff λ ≤ cfl/smax_l for all l, so
λ = cfl / max_l(smax_l).  Stored in `hier.λ`.
"""
function compute_lambda!(hier::AMRHierarchy)
    smax = 0.0f0
    for l in 0:length(hier.levels)-1
        isempty(hier.levels[l+1].live) && continue
        smax = max(smax, max_signal(hier.levels[l+1], hier.gamma))
    end
    # BAM_SMAXCAP (absolute signal cap, code units; 0 = off): cells beyond the
    # cap are numerical garbage the epilogue/reflux guards keep frozen — they
    # must not strangle the global dτ (the observed 470× collapse), or the
    # λ-relative guards ratchet ever hotter.  Clamp the CFL denominator too.
    scap = Float32(parse(Float64, get(ENV, "BAM_SMAXCAP", "0")))
    scap > 0.0f0 && (smax = min(smax, scap))
    hier.λ = Float32(hier.cfl) / max(smax, 1.0f-30)
    return hier.λ
end

"""
    advance_level_w!(hier, l, λ)

One level-`l` step of the strict-2:1 W-cycle over dt_l = λ·dx_l, RAMSES
fine-first: children take their two half-steps FIRST (their coarse ghosts frozen
at this level's current time — the parent R buffer is untouched until after they
finish), then this level's SSP-RK2 substep runs, then the children are restricted
in and the (l, l+1) reflux corrects this level's uncovered boundary cells.
Reflux weights: fine ¼ per fine stage (RK ½ × time-average ½), coarse ½ per
coarse stage; the apply multiplies the single global λ.
"""
# NaN-stage hunt (BAM_NANSTAGE=1): reduce the level's decoded signal after each
# W-cycle stage and abort at the FIRST poisoned one.  A post-advance check only
# sees the NaN after restriction has smeared it across every level (it reports
# "level 0" no matter where it started); this pins (level, stage, substep).
# One device reduction per stage — hunt-mode cost only, off by default.
@inline function _nanstage!(hier::AMRHierarchy, l::Int, stage::Symbol)
    get(ENV, "BAM_NANSTAGE", "0") == "1" || return nothing
    lev = hier.levels[l + 1]
    s = max_signal(lev, hier.gamma)
    ok = isfinite(s)
    if ok
        # max_signal derives cs from one energy field — a lone NaN in the OTHER
        # dual-energy field is invisible to it (chem later converts Ge-NaN into
        # Tau-NaN and only THEN the signal trips, misattributing the stage).
        # Hunt mode: check both energy pools directly (pool-wide count; ghosts
        # and dead slots hold finite data in practice).
        ok = count(x -> !isfinite(Float32(x)), lev.Ge) == 0 &&
             count(x -> !isfinite(Float32(x)), lev.Tau) == 0
    end
    if ok && !isempty(lev.phi)
        # φ poisoning is invisible to the gas gates once the kicks are
        # nonfinite-safe (they absorb NaN ∇φ) — the haloA step-99 meltdown
        # poisoned L2–L9 φ pool-wide while every gas gate stayed green.
        nphi = count(x -> !isfinite(Float32(x)), lev.phi)
        if nphi > 0
            println("NANSTAGE   phi: $nphi nonfinite at level $l after :$stage")
            for (nm, arr) in ((:rhs, lev.rhs), (:dm, lev.dm))
                isempty(arr) && continue
                nb = count(x -> !isfinite(Float32(x)), arr)
                mx = mapreduce(x -> isfinite(Float32(x)) ? abs(Float32(x)) : 0.0f0,
                               max, arr; init = 0.0f0)
                println("NANSTAGE   $nm: nonfinite=$nb  max|finite|=$mx")
            end
            ok = false
        end
    end
    if !ok
        # which field carries it? (counts cover the whole pool incl. ghosts and
        # dead slots — a live-interior nonfinite is already established by smax)
        for (nm, arr) in ((:D, lev.D), (:S1, lev.S1), (:S2, lev.S2), (:S3, lev.S3),
                          (:Tau, lev.Tau), (:Ge, lev.Ge))
            nb = count(x -> !isfinite(Float32(x)), arr)
            nb > 0 && println("NANSTAGE   field $nm: $nb nonfinite (pool-wide)")
        end
        # block forensics: which LIVE blocks, what scales, R (output) AND O
        # (input) values — a dead/freed slot's stale garbage must not misdirect
        # the hunt, and R-NaN with O-finite proves the stage CREATED it while
        # R-NaN with O-NaN proves it PREDATES the stage (input side).
        hge = Array(lev.Ge); htau = Array(lev.Tau); hd = Array(lev.D)
        hgeo = Array(lev.Geo); htauo = Array(lev.Tauo); hdo = Array(lev.Do)
        hDsc = Array(lev.Dsc); hSsc = Array(lev.Ssc)
        hEsc = Array(lev.Esc); hGsc = Array(lev.Gsc)
        vbt = get(lev.tabs, :vb, nothing)
        hvb = vbt === nothing ? nothing : Array(vbt)
        liveset = Set(Int.(lev.live))
        seen = Set{Int}(); ndead = 0
        for ii in eachindex(hge)
            (isfinite(Float32(hge[ii])) && isfinite(Float32(htau[ii]))) && continue
            slot = (ii - 1) ÷ lev.stride + 1
            slot in liveset || (ndead += 1; continue)
            slot in seen && continue
            push!(seen, slot)
            length(seen) > 6 && break
            c = (ii - 1) % lev.stride
            i_ = c % lev.nd; j_ = (c ÷ lev.nd) % lev.nd; k_ = c ÷ (lev.nd * lev.nd)
            inint = all(x -> lev.ng <= x < lev.B + lev.ng, (i_, j_, k_))
            m = lev.meta[slot]
            vbs = hvb === nothing ? "n/a" :
                  string((hvb[3(slot-1)+1], hvb[3(slot-1)+2], hvb[3(slot-1)+3]))
            println("NANSTAGE   LIVE slot $slot origin $(Int128.(m.origin)) ",
                    inint ? "INTERIOR" : "GHOST", " cell ($i_,$j_,$k_)  scales: ",
                    "Dsc=$(hDsc[slot]) Ssc=$(hSsc[slot]) Esc=$(hEsc[slot]) Gsc=$(hGsc[slot])",
                    "  vb=$vbs")
            println("NANSTAGE     R(out): D=$(Float32(hd[ii])) Ge=$(Float32(hge[ii])) Tau=$(Float32(htau[ii]))",
                    "   O(in): D=$(Float32(hdo[ii])) Ge=$(Float32(hgeo[ii])) Tau=$(Float32(htauo[ii]))")
            # LAUNCH-COVERAGE forensics: over this block's ACTIVE cells, how many
            # R cells are (a) nonfinite, (b) bitwise-IDENTICAL to the pre-launch
            # output buffer's content?  A kernel-processed block has R ≠ stale-R
            # nearly everywhere; R≡stale on a swath ⇒ those cells were NEVER
            # WRITTEN by the launch (live_d/coverage bug, not arithmetic).
            base_ = (slot - 1) * lev.stride
            nnf = 0; nact = 0
            for kk in 1:lev.B, jj in 1:lev.B, ii2 in 1:lev.B
                q_ = base_ + ((lev.ng+kk-1)*lev.nd + (lev.ng+jj-1))*lev.nd + (lev.ng+ii2-1) + 1
                nact += 1
                isfinite(Float32(hge[q_])) || (nnf += 1)
            end
            println("NANSTAGE     block actives: $nact  nonfinite-Ge: $nnf")
        end
        ndead > 0 && println("NANSTAGE   (+$ndead nonfinite in DEAD/freed slots — stale, ignored)")
        # live vs live_d consistency (stale device list ⇒ launch skipped blocks)
        hlv = Array(lev.live_d)
        println("NANSTAGE   live(host)=$(length(lev.live))  live_d(dev)=$(length(hlv))  ",
                "same=$(length(lev.live) == length(hlv) && all(Int.(lev.live) .== Int.(hlv[1:length(lev.live)])))")
        println("NANSTAGE   tabs keys: ", sort(collect(keys(lev.tabs))))
        # full-state dump for offline CPU replay (BAM_NANDUMP=path prefix)
        dpre = get(ENV, "BAM_NANDUMP", "")
        if dpre != ""
            dump = (l = l, stage = stage, substep = hier.nstep[l + 1],
                    λ = hier.λ, B = lev.B, ng = lev.ng, nd = lev.nd,
                    stride = lev.stride, cap = lev.cap, nsp = lev.nsp,
                    live = copy(lev.live),
                    origins = [lev.meta[s].origin for s in lev.live],
                    D = Array(lev.D), S1 = Array(lev.S1), S2 = Array(lev.S2),
                    S3 = Array(lev.S3), Tau = Array(lev.Tau), Ge = Array(lev.Ge),
                    Do = Array(lev.Do), S1o = Array(lev.S1o), S2o = Array(lev.S2o),
                    S3o = Array(lev.S3o), Tauo = Array(lev.Tauo), Geo = Array(lev.Geo),
                    sp = [Array(s) for s in lev.sp], spo = [Array(s) for s in lev.spo],
                    Dsc = Array(lev.Dsc), Ssc = Array(lev.Ssc),
                    Esc = Array(lev.Esc), Gsc = Array(lev.Gsc),
                    vb = get(lev.tabs, :vb, nothing) === nothing ? nothing :
                         Array(lev.tabs[:vb]))
            fn = dpre * "_L$(l)_$(stage)_ss$(hier.nstep[l+1]).jls"
            open(fn, "w") do io
                Serialization.serialize(io, dump)
            end
            println("NANSTAGE   dumped $fn")
        end
        flush(stdout)
        error("NANSTAGE: level $l nonfinite after :$stage (substep $(hier.nstep[l + 1]))")
    end
    return nothing
end

# BAM_SPWATCH=<level>: print the watched level's max species codes (decoded)
# after every W-cycle operation — the codec is monotonic, so one device
# reduction per species suffices.  The first jump names the guilty operation.
function _spwatch(hier::AMRHierarchy, l::Int, tag::Symbol)
    wl = parse(Int, get(ENV, "BAM_SPWATCH", "-1"))
    wl < 0 && return nothing
    lev = hier.levels[wl + 1]
    isempty(lev.live) && return nothing
    m1 = decode_log2sp(Float64, maximum(lev.sp[1]))
    m2 = decode_log2sp(Float64, maximum(lev.sp[2]))
    o1 = isempty(lev.spo) ? 0.0 : decode_log2sp(Float64, maximum(lev.spo[1]))
    o2 = isempty(lev.spo) ? 0.0 : decode_log2sp(Float64, maximum(lev.spo[2]))
    @printf("SPWATCH L%d after %s(l=%d ss=%d): R %.5e %.5e | O %.5e %.5e\n",
            wl, tag, l, Int(hier.nstep[l + 1]), m1, m2, o1, o2)
    flush(stdout)
    return nothing
end

# ── ADR-0009 S10: per-level adaptive time steps (opt-in; the strict 2:1 W-cycle stays the reference) ───────────────────────
# `LEVELSTEP[] = (cfl, nmax, nfix)`: at every level step the number of child substeps is n = ceil(dt_l / own_{l+1}) with the child's
# OWN stable step own = cfl·dx_{l+1}/max-signal over the child level's grids (equal division of the parent step, so the last substep
# ends exactly at the parent time).  `nfix` (Vector, index = child level) overrides n for tests.  Flux registers weigh the child
# captures by 1/n (capture_fine! w = ½/n per RK2 stage, 1/n CTU); `reflux_apply!` is unchanged (it multiplies the parent's λ).
const LEVELSTEP = Ref{Any}(nothing)
"Fine flux-capture weight: `h/nsub` (equal child steps, the legacy arithmetic) or `h·cw` with cw = dt_child/dt_parent (M21 variable steps)."
@inline _wfine(nsub::Int, cw, h::Float32) = cw === nothing ? h / Float32(nsub) : h * Float32(cw)

"""
    set_levelstep!(; cfl = nothing, nmax = 64, nfix = nothing)

Enable Enzo-style per-level time steps for `advance_level_w!` (FINE-FIRST, parent frozen over the child cycle).  `clear_levelstep!()` restores the strict 2:1.
"""
function set_levelstep!(hier::AMRHierarchy; cfl::Union{Nothing,Real} = nothing, nmax::Int = 64, nfix = nothing, parent_first::Bool = true)
    # gaszoom-stream G2: fine-first (frozen parent) per-level steps run on streamed levels; the parent-first time-interpolated
    # ghost / φ-ring protocol is not available for streamed levels (the stash + ring are host-pool operations not ported)
    cfl === Inf || _check_cfl(hier.scheme, cfl === nothing ? hier.cfl : cfl)      # (`cfl = Inf`: explicitly no CFL limit, the caller's nfix / dtfun sets the step; tests)
    LEVELSTEP[] = (; cfl = Float64(cfl === nothing ? hier.cfl : cfl), nmax, nfix = nfix === nothing ? nothing : collect(Int, nfix), pf = parent_first)
    return LEVELSTEP[]
end
clear_levelstep!() = (LEVELSTEP[] = nothing; EVOLVE[] = nothing; nothing)

# ── M21 S1: variable hydro steps ("EvolveLevel") ────────────────────────────────────────────────────────────────────────────────────
# `set_evolve!` (opt-in, parent-first only): the child loop of a parent step of length dt_p = λ·dx_l runs
#     rem = dt_p − t_child (Float64);  dt = rem / ceil(rem / dt_need);  dt_need re-evaluated from the child's CURRENT state before every child step;
#     the last step is the remainder, so the loop ends exactly at the parent's end.  θ0, θ1 are the ACTUAL fractions of the parent step, the child's
#     flux-register weights are dt_child/dt_parent (the last one 1 − Σ previous, so the Float32 weights sum to 1), chemistry gets the actual dt.
# No nmax clamp: more than `maxsub` child steps in one parent step is an ERROR.  Test hooks: `nfix` (forced equal partition, legacy arithmetic ==
# LEVELSTEP nfix bitwise) and `fracs` (forced unequal fractions of the parent step per child level, index = child level).
const EVOLVE = Ref{Any}(nothing)
const EVOLVE_TRACE = Ref{Any}(nothing)      # test hook: a Vector; every child step pushes (child level, k, dt_child/dt_parent, λc)
const CHEM_DT_TRACE = Ref{Any}(nothing)     # test hook: a Vector; every chemistry call pushes (level, dt handed to the chemistry solver, in drift units)

"""
    set_evolve!(hier; cfl = nothing, maxsub = 100_000, nfix = nothing, fracs = nothing, dtfun = nothing, regrid = nothing, grav = nothing)

M21 S3a: `grav = (coef, root, eta_acc = 0.3, eta_ff = 0.03, solve = (; mg = true, ...))` switches on gas self-gravity on the level steps (evolve_grav.jl): the order of every
level step is (a) phi^n (b) dt (c) K1 + hydro (d) phi^{n+1} (e) K2 (f) children, restrict, reflux.  `selfgrav` of advance_level_w! must then be `nothing`.

Enable the variable-step child loop (implies parent-first level steps).  `dtfun(hier, l) -> Float64` (optional) is an extra per-level limit on the step in
drift-time units, min-ed with the CFL step.  `regrid(hier, l, th)` (M21 S2, e.g. `(h, l, th) -> evolve_rebuild!(h, l, pol; ...)`) runs at the entry of every step of level `l` and
rebuilds the levels `> l` (refine + derefine) from the current, synchronised state; see evolve_regrid.jl.  `clear_levelstep!()` (or `clear_evolve!()`) restores the existing paths.
"""
function set_evolve!(hier::AMRHierarchy; cfl::Union{Nothing,Real} = nothing, maxsub::Int = 100_000, nfix = nothing, fracs = nothing, dtfun = nothing, regrid = nothing, grav = nothing)
    set_levelstep!(hier; cfl, nmax = typemax(Int), nfix, parent_first = true)
    gv = grav === nothing ? nothing : _eg_normalize(grav, hier)
    (gv !== nothing && nfix !== nothing) && error("set_evolve!: forced equal steps (nfix) and grav (self-gravity on level steps) are mutually exclusive")
    EVOLVE[] = (; cfl = Float64(cfl === nothing ? hier.cfl : cfl), maxsub, nfix = nfix === nothing ? nothing : collect(Int, nfix),
                fracs = fracs === nothing ? nothing : [Float64.(f) for f in fracs], dtfun, regrid,
                grav = gv, tl = zeros(Float64, 64), pres = Dict{Int,Bool}(), th = zeros(Float64, 64), gk = Any[nothing for _ in 1:64])
    return EVOLVE[]
end
"Ghost kick of level `l` (`_eg_ghost_kick!`, evolve_grav.jl); nothing unless EvolveLevel gravity set one."
@inline _ghost_kick(l::Int) = (ev = EVOLVE[]; (ev === nothing || ev.grav === nothing) ? nothing : ev.gk[l + 1])
clear_evolve!() = clear_levelstep!()

@inline function _evolve_dtneed(hier::AMRHierarchy, l::Int, ev)
    dt = _own_dt(hier, l, ev.cfl)
    ev.dtfun === nothing || (dt = min(dt, Float64(ev.dtfun(hier, l))))
    ev.grav === nothing || (dt = min(dt, _eg_dtneed(hier, l, ev)))
    return dt
end

"""
Run the children of a parent step of length λ·dx_l with the variable-step rule.  `runchild(λc, θ0, θ1, nsub, cw)` advances one child step
(cw === nothing: legacy 1/nsub flux weights).  Returns the number of child steps.
"""
function _evolve_children!(runchild, hier::AMRHierarchy, l::Int, λ::Float32; presolve = nothing)
    ev = EVOLVE[]
    dxc = level_dx(hier, l + 1); dtp = Float64(λ) * level_dx(hier, l)
    tr = EVOLVE_TRACE[]
    if ev.nfix !== nothing                                   # forced equal partition: the LEVELSTEP arithmetic, bit for bit
        n = clamp(ev.nfix[l + 2], 1, ev.maxsub)
        λc = n == 2 ? λ : (2.0f0 * λ) / Float32(n)
        for k in 1:n
            tr === nothing || push!(tr, (l + 1, k, 1.0 / n, λc))
            runchild(λc, Float32((k - 1) / n), Float32(k / n), n, nothing)
        end
        return n
    end
    fr = ev.fracs === nothing ? nothing : ev.fracs[l + 2]
    fr === nothing || (abs(sum(fr) - 1) < 1e-12 || error("set_evolve!: the forced fractions of level $(l + 1) must sum to 1 (got $(sum(fr)))"))
    t = 0.0                                                  # elapsed time of this parent step (Float64, from the Float32 λc actually used)
    cwacc = 0.0f0                                            # Float32 sum of the flux weights handed out
    nplan = 0; eq = false                                    # dynamic mode: while the steps are an equal partition the LEVELSTEP arithmetic is used
    k = 0
    while true
        k += 1
        k > ev.maxsub && error("EvolveLevel: more than $(ev.maxsub) child steps of level $(l + 1) in one parent step (dt_parent = $dtp): runaway step count")
        rem = dtp - t
        rem > 0 || error("EvolveLevel: level $(l + 1) child loop has no time left (k=$k rem=$rem dtp=$dtp)")
        if fr !== nothing
            k > length(fr) && error("EvolveLevel: forced fractions exhausted before the parent step ended")
            ev.grav === nothing || (ev.tl[l + 2] = ev.tl[l + 1] + t)
            presolve === nothing || presolve(Float32(t / dtp))
            dtk = fr[k] * dtp; last = k == length(fr); n = length(fr) - k + 1
        else
            ev.grav === nothing || (ev.tl[l + 2] = ev.tl[l + 1] + t)
            presolve === nothing || presolve(Float32(t / dtp))                     # M21 S3a (a): phi^n of the child BEFORE its dt is chosen
            dn = _evolve_dtneed(hier, l + 1, ev)
            n = isfinite(dn) && dn > 0 ? max(1, ceil(Int, rem / dn - 1e-10)) : 1
            n > ev.maxsub && error("EvolveLevel: level $(l + 1) wants $n child steps in one parent step (dt_need = $dn, remaining $rem): runaway step count")
            if k == 1; nplan = n; eq = ev.grav === nothing; end
            eq = eq && n == nplan - k + 1
            dtk = rem / n; last = n == 1
        end
        if fr === nothing && eq
            λc = nplan == 2 ? λ : (2.0f0 * λ) / Float32(nplan)
            tr === nothing || push!(tr, (l + 1, k, 1.0 / nplan, λc))
            runchild(λc, Float32((k - 1) / nplan), Float32(k / nplan), nplan, nothing)
            cwacc += 1.0f0 / Float32(nplan)
            t = dtp * (k / nplan)
            last && break
            continue
        end
        λc = last ? Float32(rem / dxc) : Float32(dtk / dxc)
        dta = Float64(λc) * dxc
        θ0 = Float32(t / dtp); θ1 = last ? 1.0f0 : Float32((t + dta) / dtp)
        cw = last ? 1.0f0 - cwacc : Float32(dta / dtp)
        cw > 0 || error("EvolveLevel: non-positive flux weight $cw at child step $k of level $(l + 1)")
        tr === nothing || push!(tr, (l + 1, k, dta / dtp, λc))
        runchild(λc, θ0, θ1, max(n, 1), cw)
        cwacc += cw; t += dta
        last && break
    end
    return k
end

@inline function _own_dt(hier::AMRHierarchy, l::Int, cfl::Real)
    lev = hier.levels[l + 1]
    smax = Float64(max_signal(lev, hier.gamma))
    scap = parse(Float64, get(ENV, "BAM_SMAXCAP", "0")); scap > 0 && (smax = min(smax, scap))
    return smax > 0 ? Float64(cfl) * level_dx(hier, l) / smax : Inf
end

function _child_nsub(hier::AMRHierarchy, l::Int, λ::Float32)
    p = LEVELSTEP[]
    p === nothing && return 2
    if p.nfix !== nothing
        return clamp(p.nfix[l + 2], 1, p.nmax)
    end
    dt_l = Float64(λ) * level_dx(hier, l)
    own = _own_dt(hier, l + 1, p.cfl)
    isfinite(own) || return 1
    get(ENV, "BAM_NSUBDBG", "0") == "1" && println("NSUBDBG l=", l, " lam=", repr(λ), " dt_l=", repr(dt_l), " own=", repr(own), " ratio=", repr(dt_l / own))      # restart-continuity diagnostics
    return clamp(ceil(Int, dt_l / own - 1e-6), 1, p.nmax)
end

"Root step of the per-level scheme: dt = min(dt_max, level-0 own CFL step) -> λ_0 = dt/dx_0."
function levelstep_root_λ(hier::AMRHierarchy; dt_max::Real = Inf)
    p = LEVELSTEP[]; p === nothing && error("levelstep_root_λ: set_levelstep! first")
    dt = min(Float64(dt_max), _own_dt(hier, 0, p.cfl))
    return Float32(dt / level_dx(hier, 0))
end

"One root step of the per-level scheme (cf. `advance_hierarchy!`); returns dt_root."
function advance_hierarchy_levelstep!(hier::AMRHierarchy; dt_max::Real = Inf, φ = nothing, chem = nothing, selfgrav = nothing)
    λ = levelstep_root_λ(hier; dt_max); hier.λ = λ
    selfgrav !== nothing && φ !== nothing && phi_from_global!(hier, φ)
    advance_level_w!(hier, 0, λ; φ, chem, selfgrav)
    return Float64(λ) * level_dx(hier, 0)
end

# Enzo/RAMSES-style per-substep refinement (see grow_level!): the driver stores
# (pol = policy, jc = jeans_coef) here each root step; nothing = disabled.  A
# Ref because advance_level_w! recurses — the policy travels with the hierarchy
# walk without threading another kwarg through every call site.
const GROWREGRID = Ref{Any}(nothing)
# M20 per-substep growth statistics (calls, seconds, blocks added), total and per flagged level; reset by `reset_growstats!`
const GROWSTATS = Dict{Symbol,Float64}(:calls => 0.0, :sec => 0.0, :blocks => 0.0, :hits => 0.0)
const GROWSTATS_L = Dict{Int,NTuple{3,Float64}}()
function _growstat!(l::Int, na::Integer, dt::Float64)
    GROWSTATS[:calls] += 1; GROWSTATS[:sec] += dt; GROWSTATS[:blocks] += na; na > 0 && (GROWSTATS[:hits] += 1)
    c, s_, b = get(GROWSTATS_L, l, (0.0, 0.0, 0.0)); GROWSTATS_L[l] = (c + 1, s_ + dt, b + na)
    return nothing
end
function reset_growstats!()
    for k in keys(GROWSTATS); GROWSTATS[k] = 0.0; end
    empty!(GROWSTATS_L)
    return nothing
end
# M20 diagnostic hook: called as hook(hier, l) at the END of every resident level-l substep (after restriction / reflux); nothing = off
const GROWDIAG = Ref{Any}(nothing)

"Slim pools (shared O twins) are valid only for the RK2 scheme with parent-first per-level steps."
function _slim_check(hier::AMRHierarchy)
    any(_slim_is, hier.levels) || return nothing
    p = LEVELSTEP[]
    (hier.scheme === :rk2 && p !== nothing && p.pf) ||
        error("slim pools (BAM_SLIM / slim_pools!) share the O twins across levels: they need scheme = :rk2 and set_levelstep!(...; parent_first = true)")
    return nothing
end

# ── parent-first support (ADR-0009 S10): old-state stash, R/O re-arrangement, time-interpolated φ ring ──
# A parent that has stepped holds the NEW state in R (O = dead RK stage).  The child ghost prolongation reads (1-θ)·R + θ·O of the parent,
# so after the parent's step we put the OLD state (stashed before the hydro stage) in R and the new state in O, run the children, and swap back.
const PFCACHE = Dict{Any,Any}()      # per-level scratch of the parent-first scheme (kept out of lev.tabs: pool.jl walks those)
"""
    free_pf_cache!()

Free the parent-first scratch (start-of-step stash of every level with children, φ ring).  It is rewritten at every use and dead between root steps, so a
regrid or a memory-hungry diagnostic may drop it (the stash is ~20 % of the gas pools: 6-9 GiB at 60 k blocks).  Never call inside a level step.
"""
function free_pf_cache!()
    for st in values(PFCACHE); _pf_free!(st); end
    empty!(PFCACHE)
    return nothing
end
"""
    free_pf_cache!(hier, lkeep)

Free the parent-first scratch of the levels > `lkeep` only.  The entries of the levels <= `lkeep` are LIVE during a mid-step rebuild (M21 S2: `regrid!(...; lmin = lkeep, evolve = true)` runs inside the
step of a parent whose R fields currently hold its stash arrays and whose child steps read its φ ring): finalizing them frees arrays the parent still uses ("Attempt to use a freed reference" on the GPU).
"""
function free_pf_cache!(hier::AMRHierarchy, lkeep::Int)
    keep = Set(objectid(hier.levels[k + 1]) for k in 0:min(lkeep, length(hier.levels) - 1))
    for key in collect(keys(PFCACHE))
        key isa Tuple && key[1] in keep && continue
        _pf_free!(PFCACHE[key]); delete!(PFCACHE, key)
    end
    return nothing
end
function _pf_stash!(lev::Level)
    eltype(lev.D) === Float32 || error("parent-first level steps need Float32 gas pools (per-block scales would differ between the old and new state)")
    st = get!(PFCACHE, (objectid(lev), :stash)) do
        (f = map(similar, gasfields(lev)), sp = [similar(a) for a in lev.sp])
    end
    if length(st.f[1]) != length(lev.D) || typeof(st.f[1]) !== typeof(lev.D) || length(st.sp) != length(lev.sp) || (!isempty(lev.sp) && length(st.sp[1]) != length(lev.sp[1]))
        st = (f = map(similar, gasfields(lev)), sp = [similar(a) for a in lev.sp]); PFCACHE[(objectid(lev), :stash)] = st
    end
    for (d, a) in zip(st.f, gasfields(lev)); copyto!(d, a); end
    for (d, a) in zip(st.sp, lev.sp); copyto!(d, a); end
    return st
end
function _pf_arrange!(lev::Level, st)
    new = gasfields(lev); junk = gasfields_o(lev); nsp = lev.sp; jsp = lev.spo
    lev.Do, lev.S1o, lev.S2o, lev.S3o, lev.Tauo, lev.Geo = new
    lev.D, lev.S1, lev.S2, lev.S3, lev.Tau, lev.Ge = st.f
    lev.spo = nsp; lev.sp = st.sp
    lev.tabs[:pf_arranged] = true                    # slim pools: a growing child must not re-point the O fields (they hold the new state)
    return (junk, jsp, new)
end
function _pf_restore!(lev::Level, saved)
    junk, jsp, new = saved
    delete!(lev.tabs, :pf_arranged)
    lev.Do === new[1] || error("_pf_restore!: level $(lev.l) lost its new state during its children's steps (O was re-pointed)")
    lev.D, lev.S1, lev.S2, lev.S3, lev.Tau, lev.Ge = gasfields_o(lev)
    lev.sp = lev.spo
    if _slim_is(lev)                                 # the shared set may have been replaced by a child's growth: `junk` would be freed arrays
        _slim_point!(lev, _SHARED_O[lev.be])
    else
        lev.Do, lev.S1o, lev.S2o, lev.S3o, lev.Tauo, lev.Geo = junk
        lev.spo = jsp
    end
    return nothing
end
# Dirichlet ring for a child step spanning [θ0, θ1] of this level's step: φ(θ) = (1-θ)·φ_old + θ·φ_new, as a pair (start, end) (nothing when no pair was saved)
function _pf_phi_ring!(lev::Level, θ0::Float32, θ1::Float32)
    p0 = get(PFCACHE, (objectid(lev), :phi0), nothing)
    p0 === nothing && return nothing
    p1 = lev.phi
    typeof(p0) === typeof(p1) || return nothing                       # stale entry of a dead level object that shared this objectid (cpu/cuda in one process)
    bcs = ntuple(2) do i
        bc = get(PFCACHE, (objectid(lev), i), nothing)
        (bc === nothing || length(bc) != length(p1) || typeof(bc) !== typeof(p1)) && (bc = similar(p1); PFCACHE[(objectid(lev), i)] = bc)
        θ = i == 1 ? θ0 : θ1
        @. bc = (1.0f0 - θ) * p0 + θ * p1
        bc
    end
    return (a = bcs[1], b = bcs[2])
end

# one level Poisson solve (cadence / MG2 / MG / red-black selection) with an optional time-interpolated parent-φ ring `bc`
function _level_grav_solve!(hier::AMRHierarchy, l::Int, selfgrav, dosolve::Bool, bc)
    bc = _st_bc(bc)                                  # a streamed parent's φ ring (gaszoom-stream parent-first)
    if !dosolve
        # cadence substep: TRACK with warm-started red-black sweeps on the
        # POOLS (traffic ∝ real cells; no dense pyramid touched).  The
        # collapse-driven φ changes are LOCAL — RB converges them in a few
        # sweeps from the last solve; the long wavelengths (which RB cannot
        # move) evolve on the slow K·dt_l timescale and are corrected by
        # the full MG solve every gravk-th substep.  NEVER skip outright:
        # at the free-fall-capped finest level dt ≈ 0.1·t_ff, so a skipped
        # solve is ~t_ff-stale φ → infall overshoot and central mass
        # pile-up (the j256g 3.5e10 spike).
        solve_gravity_level!(hier, l; source_coef = selfgrav.coef,
                             nsweep = get(selfgrav, :gravk_nsweep, 8),
                             bc_phi = bc, rho_ext = get(selfgrav, :rho_ext, nothing),
                             rho_mean = get(selfgrav, :rho_mean, 0),
                             use_dm = get(selfgrav, :use_dm, false),
                             residual = false)
    elseif l >= max(1, get(selfgrav, :mg2_lmin, 3)) && get(selfgrav, :mg2, false)
        # MG2's coarse correction carries a Dirichlet-0 halo — valid only for
        # unions COMPACT relative to the periodic domain.  The shallow static
        # levels (L1/L2 zoom sphere) span the box → the correction's long-
        # wavelength part diverges (measured rend up to 1e9×r0; all 23 guard
        # fires in the m2g bench were l ≤ 2).  They stay on the dense masked
        # path (cheap there); mg2_lmin gates the handoff.
        # block-topology MG (MG2): resident-pool smoothing + one SMALL dense
        # coarse grid (bbox÷cfac) — no per-substep giant-pyramid traffic
        solve_gravity_level_mg2!(hier, l; source_coef = selfgrav.coef,
                                 bc_phi = bc, rho_ext = get(selfgrav, :rho_ext, nothing),
                                 rho_mean = get(selfgrav, :rho_mean, 0),
                                 use_dm = get(selfgrav, :use_dm, false),
                                 ncycle = get(selfgrav, :ncycle, 2),
                                 nsm = get(selfgrav, :nsm, 4),
                                 cfac = get(selfgrav, :cfac, 4),
                                 nub = get(selfgrav, :nub, 60),
                                 mgeps = get(selfgrav, :mgeps, 0))
    elseif l >= 1 && get(selfgrav, :mg, false)
        # masked multigrid (RAMSES multigrid_fine): CONVERGES the level φ —
        # gas (the level D pool) + optional DM deposit source — on any union
        # size; plain RB-GS below only tracks small unions.  The Dirichlet
        # ring uses the frozen parent φ (fine-first W-cycle convention; the
        # second substep's ring is lagged dt_parent/2 — a bc_phi extrapolation
        # from a parent φ_old is the known refinement if it ever matters).
        solve_gravity_level_mg!(hier, l; source_coef = selfgrav.coef,
                                bc_phi = bc, rho_ext = get(selfgrav, :rho_ext, nothing),
                                rho_mean = get(selfgrav, :rho_mean, 0),
                                use_dm = get(selfgrav, :use_dm, false),
                                ncycle = get(selfgrav, :ncycle, 4),
                                nu1 = get(selfgrav, :nu1, 3),
                                nu2 = get(selfgrav, :nu2, 3),
                                nub = get(selfgrav, :nub, 80),
                                mgeps = get(selfgrav, :mgeps, 0))
    else
        solve_gravity_level!(hier, l; source_coef = selfgrav.coef,
                             nsweep = l == 0 ? get(selfgrav, :nsweep0, 120) :
                                               get(selfgrav, :nsweep, 30),
                             bc_phi = bc, rho_ext = get(selfgrav, :rho_ext, nothing),
                             rho_mean = get(selfgrav, :rho_mean, 0),
                             use_dm = get(selfgrav, :use_dm, false),
                             residual = false)     # no diagnostic sync per substep
    end
end

const EV_HOOK = Ref{Any}(nothing)      # M21 S3b-2b diagnostic: hook(hier, l, tag, info) of the EvolveLevel recursion, tag = :enter (before the rebuild at the entry of the level step) | :rebuilt (after it)
const AW_HOOK = Ref{Any}(nothing)      # M5 bisect hook: called as hook(hier, l, tag) at W-cycle level entries and gaszoom_step! phase points (diagnostics only)
function advance_level_w!(hier::AMRHierarchy, l::Int, λ::Float32;
                          φ = nothing, chem = nothing, selfgrav = nothing, nsub::Int = 2,
                          th::NTuple{2,Float32} = (0.0f0, 0.0f0), bcφ = nothing, cw = nothing, _rb::Bool = true)
    lev = hier.levels[l + 1]
    ev0 = EVOLVE[]
    egrav = ev0 !== nothing && ev0.grav !== nothing                  # M21 S3a: self-gravity on level steps (evolve_grav.jl)
    if egrav
        (!_rb || (selfgrav === nothing && φ === nothing)) || error("EvolveLevel grav: pass selfgrav = nothing and φ = nothing (all gravity options come from set_evolve!(; grav = ...))")
        selfgrav = _eg_sg(ev0, ev0.tl[l + 1])
    end
    egdm = egrav && ev0.grav.dm !== nothing && l >= ev0.grav.dm.lmin  # M21 S3b: DM particles on level steps (evolve_dm.jl)
    zr = egrav && l == 0 && ev0.grav.zoom !== nothing                # zoom root: phi, K1, the phi stash and K2 of level 0 belong to the root-step driver (evolve_zoom.jl)
    AW_HOOK[] === nothing || AW_HOOK[](hier, l, :enter)
    l == 0 && _ensure_all_tables!(hier)            # ADR-0009 S1: no asynchronous build may be pending in a W-cycle
    l == 0 && SLIM_POOLS[] && _slim_check(hier)
    l == 0 && gamma_eff_active() && hier.scheme !== :rk2 && error("per-cell gamma_eff (set_gamma_eff!) supports the RK2 scheme only")
    isempty(lev.live) && return nothing
    _rb && ev0 !== nothing && EV_HOOK[] !== nothing && EV_HOOK[](hier, l, :enter, (; λ, nsub, th, t = ev0.tl[l + 1]))
    if egrav && _rb                                                  # Amendment 6: a rebuild at the entry reads this level's ghosts at its start time
        fill!(view(ev0.gk, l + 2:length(ev0.gk)), nothing)
        _eg_ghost_kick!(ev0, l, ev0.tl[l + 1], bcφ === nothing ? nothing : bcφ.a)
    end
    (l == 0 && EVOLVE[] !== nothing && ZOOMMOVIE[] !== nothing) && error("EvolveLevel: the zoom-movie tap stamps level times as hier.nstep[l]/2^l (equal substeps); it is undefined with variable steps")
    # M21 S2: rebuild levels > l from the current (synchronised) state, BEFORE this level's step and before any streamed / window redirection
    if _rb && (ev_ = EVOLVE[]) !== nothing && ev_.regrid !== nothing
        GROWREGRID[] === nothing || error("EvolveLevel: the per-level rebuild (set_evolve! regrid) and GROWREGRID are mutually exclusive")
        _t = _tic(lev.be)
        ev_.regrid(hier, l, th)
        _toc(lev.be, :evolve_rebuild, l, _t)
        EV_HOOK[] === nothing || EV_HOOK[](hier, l, :rebuilt, (; λ, nsub, th, t = ev0.tl[l + 1]))
    end
    if egdm && _rb                                                    # (_rb = false: the second pass of a resident level under a streamed parent, which runs on the parent's window)
        _dm_reown!(hier, ev0, l, ev0.tl[l + 1])                       # D1: after the rebuild of the finer levels, all levels >= l are synchronous with l
    end
    _isstreamed(lev) && return _stream_advance_w!(hier, l, λ; φ, chem, selfgrav, nsub, th, bcφ, cw)   # ADR-0009 S3 (stream.jl)
    # ADR-0009 S7: a resident level under a streamed parent runs with the parent's window in place of the parent
    # (inside, hier.levels[l] is the window — not streamed — so this recursion happens once)
    (l >= 1 && _isstreamed(hier.levels[l])) &&
        return _st_with_parent!(() -> advance_level_w!(hier, l, λ; φ, chem, selfgrav, nsub, th, bcφ, cw, _rb = false), hier, l)
    # per-substep GROW-ONLY refinement: refinement latency = one substep of the
    # level that wants it (Enzo RebuildHierarchy / RAMSES refine_fine cadence) —
    # kills the Truelove-wall over-heating built by root-cadence regridding.
    # The recursion grows l+2 at the child's own entry, so a fast collapse can
    # cascade multiple new levels within one root step.
    g = GROWREGRID[]
    # M20: `g.lmin` = lowest level that grows its children per substep (the GasZoomRun driver sets it to the first SUBCYCLING level: below it a substep IS a
    # root step and the root regrid already refines at that cadence); a streamed child level is never grown here
    if g !== nothing && l >= get(g, :lmin, 0) && !(l + 2 <= length(hier.levels) && _isstreamed(hier.levels[l + 2]))
        _t = _tic(lev.be); _tg0 = time()
        GHOST_TH[] = th[1]
        na = grow_level!(hier, l, g.pol; jeans_coef = g.jc, jeans_efix = g.ef,
                         on_newlevel = get(g, :dump, nothing))
        _toc(lev.be, :growregrid, l, _t)
        _growstat!(l, na, time() - _tg0)
        na > 0 && ZOOMMOVIE[] !== nothing && _zoommovie_regrid_hook!(hier, l)
        na > 0 && get(ENV, "BAM_GROWVERB", "0") == "1" &&
            (println("GROW L$(l + 1) +$na blocks (substep $(Int(hier.nstep[l + 1])) of L$l)"); flush(stdout))
        # Enzo "outputNow" analog: touch the trigger file in the run directory
        # and the NEXT level substep anywhere in the W-cycle writes an output
        # immediately — investigate a long run whenever you want, without
        # waiting hours for a root-step checkpoint.  The file is removed BEFORE
        # dumping (single-threaded walk ⇒ exactly one dump per touch).
        fpath = get(g, :force, nothing)
        if fpath !== nothing && get(g, :dump, nothing) !== nothing && isfile(fpath)
            rm(fpath; force = true)
            g.dump("forced")
        end
    end
    haskids = l + 2 <= length(hier.levels) && !isempty(hier.levels[l + 2].live)
    lsp = LEVELSTEP[]
    pf = haskids && lsp !== nothing && lsp.pf          # ADR-0009 S10 parent-first order (time-interpolated ghosts / φ ring)
    # children: n substeps of dt_l/n.  Fine-first (frozen parent) runs them BEFORE this level's step; parent-first runs them AFTER it,
    # with the parent's start/end states in R/O so the child ghost fill reads (1-θ)·old + θ·new at the child's own time θ.
    function run_children!(pfk)
        if pfk && EVOLVE[] !== nothing                                # M21 S1: variable steps (parent-first only)
            presolve = egrav ? (θ0 -> _eg_presolve!(hier, l + 1, ev0, _pf_phi_ring!(lev, θ0, θ0))) : nothing
            _evolve_children!(hier, l, λ; presolve) do λc, θ0, θ1, nsc, cwc
                bc = _pf_phi_ring!(lev, θ0, θ1)
                advance_level_w!(hier, l + 1, λc; φ, chem, selfgrav = egrav ? nothing : selfgrav, nsub = nsc, th = (θ0, θ1), bcφ = bc, cw = cwc)
            end
            return nothing
        end
        nc = _child_nsub(hier, l, λ)
        λc = nc == 2 ? λ : (2.0f0 * λ) / Float32(nc)
        for k in 1:nc
            if pfk
                θ0 = Float32((k - 1) / nc); θ1 = Float32(k / nc)
                bc = _pf_phi_ring!(lev, θ0, θ1)
                advance_level_w!(hier, l + 1, λc; φ, chem, selfgrav, nsub = nc, th = (θ0, θ1), bcφ = bc)
            else
                advance_level_w!(hier, l + 1, λc; φ, chem, selfgrav, nsub = nc)
            end
        end
    end
    if haskids && !pf                             # fine first (frozen parent state)
        # out-of-core: keep THIS (parent) level resident while its children run —
        # they read its φ/gas for C/F ghost prolongation + Dirichlet gravity BCs.
        prefetch_level!(lev)
        fresh_pghost() && !_isstreamed(lev) && fill_ghosts!(hier, l; θ = th[1], buf = :R)   # M9: children read this parent's FRESH ghosts
        # ADR-0009 S10: opt-in per-level steps (`set_levelstep!`): n children substeps of dt_l/n, λ_child = λ·(dx_l/dx_child)/n.
        # Off (or n == 2) ⇒ λ_child = λ exactly and the two calls below are the strict 2:1 W-cycle, bit for bit.
        run_children!(false)
    end
    # out-of-core: pull THIS level's pools onto the GPU right before its kernels
    # (children ran first and may have evicted it).  Cold levels stay host-
    # preferred; the working set is resident at ~1.2× vs fully-resident. No-op
    # unless memory_mode() === :managed.
    prefetch_level!(lev)
    dt_l = Float64(λ) * level_dx(hier, l)
    # KDK K1.  Native self-gravity (selfgrav = (coef=…, nsweep=…, rho_ext=…)):
    # levels ≥ 1 SOLVE their own Poisson (warm-started red-black on the block
    # union, Dirichlet from the parent φ pool) and kick from it; level 0 kicks
    # from the external topgrid φ (whose pool copy seeds the level-1 BCs).
    # gravity solve CADENCE (gravk ≥ 2): at levels ≥ gravk_lmin, run the level
    # Poisson solve only every gravk-th substep and kick from the existing pool
    # φ in between.  With λ_J resolved by N_J cells, φ drifts by ~1/N_J per
    # fine substep — but each solve must TOUCH its dense pyramid (gather +
    # residual) even when the ε-exit skips the cycles, and once the deep
    # levels' pyramids exceed the device the per-substep touch pages the
    # whole thing over PCIe.  Skipping the solve entirely is the only way to
    # skip the traffic.  Staleness = gravk·dt_l, smallest at the finest levels
    # (dt_l ∝ 2^-l) — restrict to l ≥ gravk_lmin so coarse φ stays fresh.
    dosolve = true
    if selfgrav !== nothing
        gravk = get(selfgrav, :gravk, 0)
        (gravk > 1 && EVOLVE[] !== nothing) && error("EvolveLevel: the gravity-solve cadence gravk counts level steps (hier.nstep) and assumes equal substeps; it is undefined with variable steps")
        # cadence band [gravk_lmin, gravk_lmax]: the original out-of-core use
        # capped traffic at DEEP levels (lmin=6, lmax=∞); the shallow-static-
        # union case (DM-criterion runs: L1-L3 = 90+% of wall time in full-MG
        # every substep) wants the OPPOSITE band — cadence the big shallow
        # unions, keep every-substep converged solves at the collapse levels
        # (stale φ at the free-fall-capped finest level = central-mass pile-up).
        if gravk > 1 && get(selfgrav, :gravk_lmin, 6) <= l <= get(selfgrav, :gravk_lmax, 999)
            dosolve = hier.nstep[l + 1] % gravk == 0
        end
    end
    if zr
        # (nothing: see above)
    elseif egrav
        _t = _tic(lev.be)
        _eg_take_pres!(ev0, l) || _eg_phi_solve!(hier, l, ev0, selfgrav, bcφ === nothing ? nothing : bcφ.a)       # (a) phi^n (already solved by the parent's child loop when it chose dt)
        _toc(lev.be, :grav_solve, l, _t)
        tl0 = ev0.tl[l + 1]
        kf1 = _eg_kick(ev0, tl0, tl0 + 0.5 * dt_l, 0.5 * dt_l)
        _t = _tic(lev.be); grav_kick_level_pool!(hier, l, kf1); _toc(lev.be, :grav_kick, l, _t)       # (c) K1 with phi^n
        ev0.grav.zoom === nothing || ev0.grav.zoom.ukick(hier, l, tl0, tl0 + 0.5 * dt_l)               # + the uniform frame kick of the half step
        if egdm                                                                 # D3: K1 of the own particles (gather at x^n), drift over the whole step
            _dm_kick!(hier, ev0, l, bcφ === nothing ? nothing : bcφ.a, kf1; t0 = tl0, t1 = tl0 + 0.5 * dt_l)
            _dm_drift!(hier, ev0, l, tl0, tl0 + dt_l, dt_l)
        end
    elseif selfgrav !== nothing && (l >= 1 || φ === nothing)
        # cosmological convention: the source is coef·(ρ_tot − rho_mean) = coef·δ
        # at EVERY level (matching the mean-subtracted topgrid FFT that feeds the
        # level-1 Dirichlet BCs); use_dm adds the per-level particle deposit.
        # The K1 KICK runs every substep (pool φ); only the SOLVE obeys the cadence.
        _t = _tic(lev.be)
        _level_grav_solve!(hier, l, selfgrav, dosolve, bcφ === nothing ? nothing : bcφ.a)
        _toc(lev.be, :grav_solve, l, _t)
        _t = _tic(lev.be); grav_kick_level_pool!(hier, l, 0.5 * dt_l); _toc(lev.be, :grav_kick, l, _t)
    elseif φ !== nothing
        _t = _tic(lev.be); grav_kick_level!(hier, l, φ, 0.5 * dt_l); _toc(lev.be, :grav_kick, l, _t)
    end
    if egrav                                                         # Amendment 6: the coarse-fine ghosts of this step carry the kick up to its middle
        ev0.th[l + 1] = ev0.tl[l + 1] + 0.5 * dt_l
        _eg_ghost_kick!(ev0, l, ev0.th[l + 1], bcφ === nothing ? nothing : bcφ.a)
    end
    _nanstage!(hier, l, :grav_K1)
    pfst = nothing
    if pf
        pfst = _pf_stash!(lev)                                       # start-of-step state (after K1), for the children's ghost interpolation
        if zr
            # (the driver stashed phi^n of the root before it overwrote the pool with phi^{n+1})
        elseif selfgrav !== nothing && (l >= 1 || egrav)
            p0 = get(PFCACHE, (objectid(lev), :phi0), nothing)
            (p0 === nothing || length(p0) != length(lev.phi) || typeof(p0) !== typeof(lev.phi)) && (p0 = similar(lev.phi); PFCACHE[(objectid(lev), :phi0)] = p0)
            copyto!(p0, lev.phi)
        else
            delete!(PFCACHE, (objectid(lev), :phi0))                             # level 0: φ is the fixed external top-grid field (ring constant)
        end
    end
    if hier.scheme === :ctu
        # single-pass CTU: one ghost fill, one fused launch (R→O), captures from
        # the intact R, then swap.  Single-stage weights: fine ½/substep (time
        # average over the 2:1 pair), coarse 1 — same per-coarse-step totals as
        # the RK2 path's (¼,½)×2.
        _t = _tic(lev.be); fill_ghosts!(hier, l; θ = 0.5f0 * (th[1] + th[2]), buf = :R); _toc(lev.be, :ghost, l, _t)
        _t = _tic(lev.be); ctu_level!(hier, l, λ); _toc(lev.be, :hydro, l, _t)
        _t = _tic(lev.be)
        l >= 1   && capture_fine!(hier, l, :R, _wfine(nsub, cw, 1.0f0); λ)
        haskids  && capture_coarse!(hier, l + 1, :R, 1.0f0; λ)
        swap_buffers!(lev)
        _toc(lev.be, :capture, l, _t)
    else
        _t = _tic(lev.be)
        fill_ghosts!(hier, l; θ = th[1], buf = :R)
        _spwatch(hier, l, :ghost1)
        stage_level!(hier, l, λ; w = 0.0f0, IN = :R, OUT = :O)
        l >= 1   && capture_fine!(hier, l, :R, _wfine(nsub, cw, 0.5f0))
        haskids  && capture_coarse!(hier, l + 1, :R, 0.5f0)
        fill_ghosts!(hier, l; θ = th[2], buf = :O)
        _spwatch(hier, l, :ghost2)
        stage_level!(hier, l, λ; w = 0.5f0, IN = :O, OUT = :R)
        _spwatch(hier, l, :stage2)
        l >= 1   && capture_fine!(hier, l, :O, _wfine(nsub, cw, 0.5f0))
        haskids  && capture_coarse!(hier, l + 1, :O, 0.5f0)
        _toc(lev.be, :hydro, l, _t)                       # RK2 hydro: ghost fills + both stages + captures
    end
    _nanstage!(hier, l, :hydro)
    if egrav
        # (d)/(e) run AFTER the chemistry below: phi^{n+1} from the advanced state, then K2
    elseif selfgrav !== nothing && (l >= 1 || φ === nothing)           # KDK: K2
        _t = _tic(lev.be); grav_kick_level_pool!(hier, l, 0.5 * dt_l); _toc(lev.be, :grav_kick, l, _t)
    elseif φ !== nothing
        _t = _tic(lev.be); grav_kick_level!(hier, l, φ, 0.5 * dt_l); _toc(lev.be, :grav_kick, l, _t)
    end
    _nanstage!(hier, l, :grav_K2)
    if chem !== nothing                                           # analytic H+H₂
        # chem CADENCE (chemk ≥ 2): run every chemk-th substep with the
        # ACCUMULATED dt.  Chem is a per-cell ODE with internal subcycling —
        # non-stiff cells (dt ≪ t_cool by definition) tolerate the coarser
        # cadence, stiff cells do the same total iterations either way; what
        # the cadence removes is the fixed per-cell solver overhead (~19 ns ×
        # cells × 2^l calls — the deepest level's dominant cost at high N_J).
        ck = get(chem, :chemk, 1)
        (ck > 1 && EVOLVE[] !== nothing) && error("EvolveLevel: the chemistry cadence chemk > 1 accumulates dt_l over equal substeps; it is undefined with variable steps")
        if ck <= 1 || hier.nstep[l + 1] % ck == ck - 1
            cdt = dt_l * max(ck, 1)
            CHEM_DT_TRACE[] === nothing || push!(CHEM_DT_TRACE[], (l, cdt))
            chemargs = Base.structdiff(chem, NamedTuple{(:chemk,)})
            _t = _tic(lev.be); chem_level!(hier, l, cdt; chemargs...); _toc(lev.be, :chem, l, _t)
            _nanstage!(hier, l, :chem)
        end
    end
    if egrav && !zr
        # (d) phi^{n+1} from the advanced density (every level, leaf included; ring at theta1; root: the root solver); K2 of the gas follows the children (Amendment 6)
        _t = _tic(lev.be)
        ev0.grav.frozen || _eg_phi_solve!(hier, l, ev0, _eg_sg(ev0, ev0.tl[l + 1] + dt_l), bcφ === nothing ? nothing : bcφ.b)
        _toc(lev.be, :grav_solve, l, _t)
        egdm && _dm_kick!(hier, ev0, l, bcφ === nothing ? nothing : bcφ.b, _eg_kick(ev0, ev0.tl[l + 1] + 0.5 * dt_l, ev0.tl[l + 1] + dt_l, 0.5 * dt_l); t0 = ev0.tl[l + 1] + 0.5 * dt_l, t1 = ev0.tl[l + 1] + dt_l)       # K2 of the own particles at x^{n+1}
    end
    if zr                                                            # zoom root: phi^{n+1}, background and DM density at the end of the root step, from the root gas AFTER its own hydro step
        _t = _tic(lev.be); ev0.grav.zoom.rootsolve(); _toc(lev.be, :grav_solve, l, _t)
    end
    if pf
        prefetch_level!(lev)
        if selfgrav !== nothing && l >= 1 && !egrav                  # φ at the END of the step: the ring's second node
            _level_grav_solve!(hier, l, selfgrav, true, bcφ === nothing ? nothing : bcφ.b)
        end
        saved = _pf_arrange!(lev, pfst)
        egrav && _eg_ghost_kick!(ev0, l, ev0.th[l + 1], bcφ === nothing ? nothing : bcφ.b)
        if fresh_pghost()        # M9: children read the parent's ghosts: refresh both arranged states (old in R at θ0, new in O at θ1) like a normal exchange
            fill_ghosts!(hier, l; θ = th[1], buf = :R)
            fill_ghosts!(hier, l; θ = th[2], buf = :O)
        end
        egdm && _ws_enter!(hier, ev0, l, ev0.tl[l + 1], ev0.tl[l + 1] + dt_l)      # S3b-2b: the nested working set of the children (no-op without a working set)
        try
            run_children!(true)
        finally
            _pf_restore!(lev, saved)
        end
        egdm && _ws_leave!(hier, ev0, l)
    end
    if egrav && !zr                                                  # (e) K2 of the gas with phi^{n+1}, after the children and before restriction / reflux
        tl0 = ev0.tl[l + 1]
        _t = _tic(lev.be); grav_kick_level_pool!(hier, l, _eg_kick(ev0, tl0 + 0.5 * dt_l, tl0 + dt_l, 0.5 * dt_l)); _toc(lev.be, :grav_kick, l, _t)
        ev0.grav.zoom === nothing || ev0.grav.zoom.ukick(hier, l, tl0 + 0.5 * dt_l, tl0 + dt_l)
        _nanstage!(hier, l, :grav_K2)
    end
    egrav && (ev0.gk[l + 1] = nothing)
    if haskids
        _t = _tic(lev.be)
        restrict_level!(hier, l + 1)
        _spwatch(hier, l, :restrict)
        reflux_apply!(hier, l + 1, λ)
        _spwatch(hier, l, :reflux)
        _toc(lev.be, :restrict_reflux, l, _t)
        _nanstage!(hier, l, :restrict_reflux)
        # out-of-core: the child level is now fully advanced AND consumed by this
        # level's restrict/reflux — MOVE it back to host RAM, freeing the device
        # for the working set.  (No-op unless memory_mode() === :managed.)
        evict_level!(hier.levels[l + 2])
    end
    GROWDIAG[] === nothing || GROWDIAG[](hier, l)
    egdm && _dm_reown!(hier, ev0, l, ev0.tl[l + 1] + dt_l)           # D1: end of the step: every level >= l has reached t_l + dt
    egrav && (ev0.tl[l + 1] += dt_l)
    hier.nstep[l + 1] += 1
    # zoom movie: this level and all its descendants are synchronized HERE
    ZOOMMOVIE[] === nothing || _zoommovie_hook!(hier, l)
    return nothing
end

"""
    advance_hierarchy!(hier) -> dt_root

One root step of the strict-2:1 W-cycle: λ from the global CFL, then the
recursive fine-first advance.  Level l takes exactly 2^l substeps of λ·dx_l.
"""
function advance_hierarchy!(hier::AMRHierarchy; φ = nothing, chem = nothing,
                            selfgrav = nothing)
    λ = compute_lambda!(hier)
    selfgrav !== nothing && φ !== nothing && phi_from_global!(hier, φ)
    advance_level_w!(hier, 0, λ; φ, chem, selfgrav)
    return λ * level_dx(hier, 0)
end

"CFL timestep from the finest occupied level: dt = cfl·dx_finest/max_signal."
function compute_dt(hier::AMRHierarchy)
    smax = 0.0f0; lfin = 0
    for l in 0:length(hier.levels)-1
        isempty(hier.levels[l+1].live) && continue
        smax = max(smax, max_signal(hier.levels[l+1], hier.gamma))
        lfin = l
    end
    return hier.cfl * level_dx(hier, lfin) / max(Float64(smax), 1e-30)
end

# ── diagnostics (host; exact f64 sums for the conservation gates) ─────────────
"""
    total_conserved(hier) -> (mass, px, py, pz, E)

Volume-weighted totals over the composite grid: fine cells count where they
exist; covered coarse cells are excluded (their mass lives on the fine level).
"""
function total_conserved(hier::AMRHierarchy)
    tot = zeros(Float64, 5)
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l+1]
        isempty(lev.live) && continue
        dV = level_dx(hier, l)^3
        flev = l + 1 <= length(hier.levels) - 1 ? hier.levels[l+2] : nothing
        hD  = Array(lev.D); hS1 = Array(lev.S1); hS2 = Array(lev.S2)
        hS3 = Array(lev.S3); hT = Array(lev.Tau)
        hdsc = Array(lev.Dsc); hssc = Array(lev.Ssc); hesc = Array(lev.Esc)
        for s in lev.live
            m = lev.meta[s]; base = (Int(s) - 1) * lev.stride
            dsc = Float64(hdsc[s]); ssc = Float64(hssc[s]); esc = Float64(hesc[s])
            # per-cell covered mask from the fine level (host, test-grade)
            for k in 0:lev.B-1, j in 0:lev.B-1, i in 0:lev.B-1
                if flev !== nothing && !isempty(flev.live)
                    g = (Int128(m.origin[1]) + i, Int128(m.origin[2]) + j,
                         Int128(m.origin[3]) + k)
                    gf = ntuple(d -> Int128(2) * g[d], 3)
                    covered = !isempty(overlapping_blocks(flev, gf, (2, 2, 2)))
                    covered && continue
                end
                idx = base + ((k + lev.ng) * lev.nd + (j + lev.ng)) * lev.nd +
                      (i + lev.ng) + 1
                tot[1] += Float64(hD[idx])  * dsc * dV
                tot[2] += Float64(hS1[idx]) * ssc * dV
                tot[3] += Float64(hS2[idx]) * ssc * dV
                tot[4] += Float64(hS3[idx]) * ssc * dV
                tot[5] += Float64(hT[idx])  * esc * dV
            end
        end
    end
    return (tot[1], tot[2], tot[3], tot[4], tot[5])
end
