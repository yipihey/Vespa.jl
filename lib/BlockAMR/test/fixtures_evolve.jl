# fixtures_evolve.jl — shared helpers of test_evolve.jl (M21 S1) and test_evolve_regrid.jl (M21 S2).  Needs test_hydro.jl (set_ic!, sedov) and test_subcycle.jl (tower3) loaded first.
const BA = BlockAMR
include(joinpath(@__DIR__, "exact_riemann_2gamma.jl"))

_ev_state(h) = [Array(getfield(h.levels[il], f)) for il in 1:length(h.levels) for f in (:D, :S1, :S2, :S3, :Tau, :Ge) if !isempty(h.levels[il].live)]

# 2-level periodic hierarchy, N³ root, blocks of B, level 1 over the central half of the domain (parent blocks with origin in [N/4, 3N/4))
function _ev_hier(N, B; backend = :cpu, gamma = 5 / 3, cfl = 0.4, scheme = :rk2, plo = 0.25, phi = 0.75, patch = true)
    hier = AMRHierarchy(; nbase = (N, N, N), B, ng = 2, backend, T = Float32, nsp = 0, gamma, cfl, Lcap = 1, scheme)
    init_base_level!(hier)
    if !patch
        build_level_tables!(hier, 0); return hier
    end
    plev = hier.levels[1]; Pp = Int(plev.P[1]); lo = round(Int, plo * Pp); hi = round(Int, phi * Pp)
    parents = [s for s in plev.live if all(d -> lo <= Int(plev.meta[s].origin[d]) < hi, 1:3)]
    lev = BA.ensure_level!(hier, 1)
    for p in parents, oz in (0, B ÷ 2), oy in (0, B ÷ 2), ox in (0, B ÷ 2)
        add_block!(hier, 1, p, (ox, oy, oz); sync = false)
    end
    BA.sync_live!(lev)
    @test check_nesting(hier)
    for l in 0:1
        build_level_tables!(hier, l); l >= 1 && build_cf_register!(hier, l)
    end
    return hier
end

# leaf cells (not covered by a finer level) of a hierarchy, decoded to primitives (host, Float64)
function _ev_cells(h)
    nl = length(h.levels); γ = h.gamma
    cov = [Set{NTuple{3,Int}}() for _ in 1:nl]
    for l in 1:nl-1
        fl = h.levels[l + 1]; isempty(fl.live) && continue
        for s in fl.live
            o = ntuple(d -> Int(fl.meta[s].origin[d]), 3)
            for k in 0:fl.B-1, j in 0:fl.B-1, i in 0:fl.B-1; push!(cov[l], ((o[1] + i) ÷ 2, (o[2] + j) ÷ 2, (o[3] + k) ÷ 2)); end
        end
    end
    c = (l = Int[], x = Float64[], y = Float64[], z = Float64[], dV = Float64[], ρ = Float64[], u = Float64[], v = Float64[], w = Float64[], P = Float64[])
    for l in 0:nl-1
        lev = h.levels[l + 1]; isempty(lev.live) && continue
        dx = BA.level_dx(h, l); B = lev.B; ng = lev.ng; nd = lev.nd
        D = Array(lev.D); S1 = Array(lev.S1); S2 = Array(lev.S2); S3 = Array(lev.S3); T = Array(lev.Tau)
        dsc = Array(lev.Dsc); ssc = Array(lev.Ssc); esc = Array(lev.Esc)
        for s in lev.live
            o = ntuple(d -> Int(lev.meta[s].origin[d]), 3); base = (Int(s) - 1) * lev.stride
            for k in 0:B-1, j in 0:B-1, i in 0:B-1
                g = (o[1] + i, o[2] + j, o[3] + k)
                (l < nl - 1 && g in cov[l + 1]) && continue
                idx = base + ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1
                ρ = Float64(D[idx]) * Float64(dsc[s]); u = Float64(S1[idx]) * Float64(ssc[s]) / ρ
                v = Float64(S2[idx]) * Float64(ssc[s]) / ρ; w = Float64(S3[idx]) * Float64(ssc[s]) / ρ
                Et = Float64(T[idx]) * Float64(esc[s])
                push!(c.l, l); push!(c.x, (g[1] + 0.5) * dx); push!(c.y, (g[2] + 0.5) * dx); push!(c.z, (g[3] + 0.5) * dx); push!(c.dV, dx^3)
                push!(c.ρ, ρ); push!(c.u, u); push!(c.v, v); push!(c.w, w); push!(c.P, (γ - 1) * (Et - 0.5 * ρ * (u^2 + v^2 + w^2)))
            end
        end
    end
    return c
end

# Advance a hierarchy to physical time T (drift units = λ·dx_0 summed in Float64).  mode: :w21 (strict 2:1 W-cycle, global CFL), :evolve (set_evolve! active).
# The last root step is shortened to land on T.  Returns the time actually reached (= T to Float32 λ round-off).
function _ev_run!(h, T; mode, safety = 0.9, maxroot = 100_000)
    t = 0.0; dx0 = BA.level_dx(h, 0); nroot = 0
    while t < T * (1 - 1e-12)
        λ = mode === :w21 ? BA.compute_lambda!(h) : BA.levelstep_root_λ(h)
        λ = Float32(safety) * λ
        dt = Float64(λ) * dx0
        if t + dt > T
            λ = Float32((T - t) / dx0); dt = Float64(λ) * dx0
        end
        advance_level_w!(h, 0, λ)
        t += dt; nroot += 1
        nroot > maxroot && error("_ev_run!: runaway root step count")
    end
    return t
end

_ev_dtfun(cfl; amp = 0.35, base = 0.65) = (h, l) -> (base + amp * sin(1.3 * h.nstep[l + 1] + 0.7 * l)) * BA._own_dt(h, l, cfl)   # deterministic function of the level clock: varies from step to step

function _a1_exact(c, t; ε, u0 = 0.3, ρ0 = 1.0, γ = 5 / 3)
    cs = 1.0; p0 = ρ0 * cs^2 / γ; k = 2π
    ρ = ρ0 * (1 + ε * cos(k * (c.x - (u0 + cs) * t)) + ε * sin(k * (c.x - u0 * t)))
    u = u0 + ε * cs * cos(k * (c.x - (u0 + cs) * t))
    return ρ, u
end
function _a1_ic(ε; u0 = 0.3, ρ0 = 1.0, γ = 5 / 3)
    cs = 1.0; p0 = ρ0 * cs^2 / γ; k = 2π
    return x -> (ρ0 * (1 + ε * cos(k * x[1]) + ε * sin(k * x[1])), u0 + ε * cs * cos(k * x[1]), 0.0, 0.0, p0 * (1 + γ * ε * cos(k * x[1])))
end
function _a1_err(h, t, ε, T)
    c = _ev_cells(h); lo = 0.25 + 1.3 * T + 0.05; hi = 0.75 - 0.05
    sel = findall(i -> c.l[i] == 1 && lo <= c.x[i] < hi, eachindex(c.l))
    eρ = 0.0; eu = 0.0
    for i in sel
        ρe, ue = _a1_exact((x = c.x[i],), t; ε)
        eρ += abs(c.ρ[i] - ρe); eu += abs(c.u[i] - ue)
    end
    selp = findall(i -> c.l[i] == 1, eachindex(c.l))                 # the FULL patch: every level-1 cell (Amendment 1: no window; the window made the order erratic)
    ρp = 0.0; up = 0.0
    for i in selp
        ρe, ue = _a1_exact((x = c.x[i],), t; ε)
        ρp += abs(c.ρ[i] - ρe); up += abs(c.u[i] - ue)
    end
    ra = findall(i -> true, eachindex(c.l)); eall = 0.0
    for i in ra; ρe, _ = _a1_exact((x = c.x[i],), t; ε); eall += abs(c.ρ[i] - ρe) * c.dV[i]; end
    return (rho = eρ / length(sel) / ε, u = eu / length(sel) / ε, all = eall / ε, n = length(sel), rho_p = ρp / length(selp) / ε, u_p = up / length(selp) / ε, n_p = length(selp))
end

function _sod_ic(x)
    inside = 0.3 <= x[1] < 0.7
    return inside ? (1.0, 0.0, 0.0, 0.0, 1.0) : (0.125, 0.0, 0.0, 0.0, 0.1)
end
function _sod_exact(x, t, γ)
    rL = rp2g(1.0, 0.0, 1.0, γ, 0.125, 0.0, 0.1, γ)               # discontinuity at 0.7: left = dense state
    rR = rp2g(0.125, 0.0, 0.1, γ, 1.0, 0.0, 1.0, γ)               # discontinuity at 0.3: left = light state
    if x > 0.5
        r = sample(rL, (x - 0.7) / t); return r[1], r[2], r[3]
    else
        r = sample(rR, (x - 0.3) / t); return r[1], r[2], r[3]
    end
end
function _cons_err(h, M0, P0s, E0)
    M1, P1, _, _, E1 = total_conserved(h)
    return (dM = abs(M1 - M0) / M0, dP = abs(P1) / P0s, dE = abs(E1 - E0) / E0)
end

function _sedov_radius(c; dr)
    # shock radius: outermost radius where the azimuthal-mean density falls through the half-height (1 + ρ_peak)/2 of the shell (bins of one fine cell, linear interpolation in the bin-mean radius)
    r = sqrt.((c.x .- 0.5) .^ 2 .+ (c.y .- 0.5) .^ 2 .+ (c.z .- 0.5) .^ 2)
    nb = ceil(Int, 0.45 / dr); s = zeros(nb); w = zeros(nb); rb = zeros(nb)
    for i in eachindex(r); b = floor(Int, r[i] / dr) + 1; b <= nb || continue; s[b] += c.ρ[i] * c.dV[i]; w[b] += c.dV[i]; rb[b] += r[i] * c.dV[i]; end
    prof = s ./ max.(w, 1e-30); rb = rb ./ max.(w, 1e-30)
    pk = maximum(prof); lev = (1.0 + pk) / 2
    for b in nb:-1:2
        if w[b] > 0 && w[b - 1] > 0 && prof[b - 1] >= lev && prof[b] < lev
            f = (prof[b - 1] - lev) / (prof[b - 1] - prof[b])
            return rb[b - 1] + f * (rb[b] - rb[b - 1])
        end
    end
    return NaN
end
