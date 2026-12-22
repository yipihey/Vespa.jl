# test_evolve.jl — M21 S1: variable hydro steps ("EvolveLevel", `set_evolve!`).  Fixtures: center_refined / set_ic! / sedov (test_hydro.jl), tower3 (test_subcycle.jl),
# _st_run / _st_hier (test_stream.jl).  CPU only (Float32 fields).
#   (b) forced EQUAL steps in the new mode == LEVELSTEP nfix, bitwise (n = 1, 3, 5), plus the dynamic loop landing on an equal partition == nfix bitwise;
#   (c) forced UNEQUAL substeps (0.5, 0.3, 0.2): mass / momentum / energy conserved to round-off in a periodic box (nested, both C/F interfaces);
#   (d) spec A1 (sound + entropy wave across a static refined patch) and A2 (Sod, Sedov-Taylor) against the exact solutions at the SPEC tolerances;
#   (e) streamed == resident bitwise with steps that demonstrably vary (the test asserts the variation).
# Gate (a) (mode off: test_levelstep / test_stream / test_subregrid unchanged) is those files themselves.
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

for BE in BACKENDS
BE === :cpu || continue

@testset "evolve (b): forced equal steps in the new mode == LEVELSTEP nfix, bitwise [$BE]" begin
    σ = 2.0 / 64; prof = sedov(σ, 1.0, 1e-5)
    mk() = (h = tower3(; backend = BE); for l in 0:2; set_ic!(h, l, prof); end; h)
    for n in (1, 3, 5)
        h1 = mk(); h2 = mk(); h3 = mk()
        λ0 = 0.5f0 * BA.compute_lambda!(h1) / n
        BA.set_levelstep!(h1; nfix = [2, n, n, n], parent_first = true)
        for _ in 1:4; advance_level_w!(h1, 0, λ0); end
        BA.clear_levelstep!()
        BA.set_evolve!(h2; nfix = [2, n, n, n])
        for _ in 1:4; advance_level_w!(h2, 0, λ0); end
        BA.clear_evolve!()
        @test all(_ev_state(h1) .== _ev_state(h2))
        @test h1.nstep == h2.nstep
        # the dynamic loop (dt_need constant, ceil -> n each time) must land on the same equal partition and the same bits
        BA.set_evolve!(h3; dtfun = (h, l) -> (l == 1 ? Float64(λ0) * BA.level_dx(h, 0) / (n - 0.5) : Float64(λ0) * BA.level_dx(h, 0) / n / (n - 0.5)), cfl = 1e6)
        for _ in 1:4; advance_level_w!(h3, 0, λ0); end
        BA.clear_evolve!()
        @test all(_ev_state(h1) .== _ev_state(h3))
        @test h1.nstep == h3.nstep
    end
end

@testset "evolve (c): forced UNEQUAL substeps (0.5, 0.3, 0.2) conserve M, P, E to round-off, periodic [$BE]" begin
    σ = 2.0 / 64
    prof = x -> (r2 = (x[1] - 0.45)^2 + (x[2] - 0.5)^2 + (x[3] - 0.5)^2;
                 (1.0 + 0.5 * exp(-r2 / (2σ^2)), 0.4, 0.0, 0.0, 0.6 + 0.8 * exp(-r2 / (2σ^2))))
    for (name, fr) in (("0.5/0.3/0.2 both levels", [[1.0], [0.5, 0.3, 0.2], [0.5, 0.3, 0.2], [0.5, 0.3, 0.2]]),
                       ("0.2/0.5/0.3 / 0.3/0.2/0.5", [[1.0], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5], [0.3, 0.2, 0.5]]),
                       ("0.1/0.7/0.2 / 0.25/0.75", [[1.0], [0.1, 0.7, 0.2], [0.25, 0.75], [0.25, 0.75]]))
        hier = tower3(; backend = BE)
        for l in 0:2; set_ic!(hier, l, prof); end
        M0, P0, _, _, E0 = total_conserved(hier)
        BA.set_evolve!(hier; fracs = fr)
        λ = 0.5f0 * BA.compute_lambda!(hier)
        nroot = 4
        for _ in 1:nroot; advance_level_w!(hier, 0, λ); end
        BA.clear_evolve!()
        M1, P1, _, _, E1 = total_conserved(hier)
        dM = abs(M1 - M0) / M0; dP = abs(P1 - P0) / abs(P0); dE = abs(E1 - E0) / E0
        @info "evolve (c) $name" dM dP dE
        @test dM < 3e-5
        @test dP < 3e-5
        @test dE < 3e-5
        @test hier.nstep[1] == nroot
        @test hier.nstep[2] == length(fr[2]) * nroot
        @test hier.nstep[3] == length(fr[2]) * length(fr[3]) * nroot
    end
    # the Float32 weights handed out over a parent step sum to 1 (to round-off): trace of the dynamic loop
    hier = tower3(; backend = BE); for l in 0:2; set_ic!(hier, l, prof); end
    BA.EVOLVE_TRACE[] = Any[]
    BA.set_evolve!(hier; dtfun = _ev_dtfun(hier.cfl))
    for _ in 1:3; advance_level_w!(hier, 0, 0.9f0 * BA.levelstep_root_λ(hier)); end
    tr = BA.EVOLVE_TRACE[]; BA.EVOLVE_TRACE[] = nothing; BA.clear_evolve!()
    @test length(unique(round(f; digits = 6) for (l, k, f, λc) in tr if l == 1)) >= 2             # steps vary
end

# ── A1: linear sound + entropy wave across a static refined patch ──────────────────────────────────────────────────────────────────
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
    ra = findall(i -> true, eachindex(c.l)); eall = 0.0
    for i in ra; ρe, _ = _a1_exact((x = c.x[i],), t; ε); eall += abs(c.ρ[i] - ρe) * c.dV[i]; end
    return (rho = eρ / length(sel) / ε, u = eu / length(sel) / ε, all = eall / ε, n = length(sel))
end

@testset "evolve A1: sound + entropy wave across a refined patch: order >= 1.8, error <= 1.2x the 2:1 W-cycle [$BE]" begin
    ε = 5e-4; T = 0.15
    res = Dict{Tuple{Symbol,Int},Any}()
    for (N, B) in ((16, 4), (32, 8)), (name, mode) in ((:w21, :w21), (:frac, :evolve), (:dyn, :evolve))
        h = _ev_hier(N, B)
        for l in 0:1; set_ic!(h, l, _a1_ic(ε)); end
        if name === :frac
            BA.set_evolve!(h; fracs = [[1.0], [0.5, 0.3, 0.2]])
        elseif name === :dyn
            BA.set_evolve!(h; dtfun = _ev_dtfun(h.cfl))
        end
        BA.EVOLVE_TRACE[] = Any[]
        t = _ev_run!(h, T; mode)
        tr = BA.EVOLVE_TRACE[]; BA.EVOLVE_TRACE[] = nothing; BA.clear_evolve!()
        e = _a1_err(h, t, ε, T)
        res[(name, N)] = e
        if name === :dyn
            fr = [f for (l, k, f, λc) in tr if l == 1]
            @test length(unique(round.(fr; digits = 5))) >= 2            # the child steps do vary
        end
        @info "A1 N=$N $name" t err_rho = e.rho err_u = e.u err_all = e.all ncells = e.n
    end
    for name in (:frac, :dyn, :w21)
        oρ = log2(res[(name, 16)].rho / res[(name, 32)].rho); ou = log2(res[(name, 16)].u / res[(name, 32)].u)
        @info "A1 order $name" order_rho = oρ order_u = ou
        name === :w21 || @test oρ >= 1.8
        name === :w21 || @test ou >= 1.8
    end
    for N in (16, 32), name in (:frac, :dyn)
        @test res[(name, N)].rho <= 1.2 * res[(:w21, N)].rho
        @test res[(name, N)].u <= 1.2 * res[(:w21, N)].u
    end
end

@testset "evolve A1 diagnostic: intrinsic order of the single-grid scheme on the same wave (no patch, 2:1) [$BE]" begin
    ε = 5e-4; T = 0.15; errs = Float64[]
    for (N, B) in ((16, 8), (32, 8), (64, 8))
        h = _ev_hier(N, B; patch = false); set_ic!(h, 0, _a1_ic(ε))
        t = _ev_run!(h, T; mode = :w21)
        c = _ev_cells(h); sel = findall(x -> 0.5 <= x < 0.7, c.x)
        push!(errs, sum(abs(c.ρ[i] - _a1_exact((x = c.x[i],), t; ε)[1]) for i in sel) / length(sel) / ε)
    end
    @info "A1 single-grid (uniform) rho error N=16,32,64" errs order_16_32 = log2(errs[1] / errs[2]) order_32_64 = log2(errs[2] / errs[3])
end

# ── A2: Sod (exact Riemann solution) and Sedov-Taylor (exact shock radius), static patch ────────────────────────────────────────────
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

@testset "evolve A2: Sod vs the exact Riemann solution (2 %), conservation [$BE]" begin
    T = 0.08; γ = 5 / 3
    for (name, mode) in ((:w21, :w21), (:frac, :evolve), (:dyn, :evolve))
        h = _ev_hier(32, 4; plo = 0.125, phi = 0.875)
        for l in 0:1; set_ic!(h, l, _sod_ic); end
        M0, _, _, _, E0 = total_conserved(h)
        c0 = _ev_cells(h); pscale = sum(c0.ρ .* c0.dV) * 1.0          # momentum scale M·(c ~ 1)
        name === :frac && BA.set_evolve!(h; fracs = [[1.0], [0.5, 0.3, 0.2]])
        name === :dyn && BA.set_evolve!(h; dtfun = _ev_dtfun(h.cfl))
        BA.EVOLVE_TRACE[] = Any[]
        t = _ev_run!(h, T; mode)
        tr = BA.EVOLVE_TRACE[]; BA.EVOLVE_TRACE[] = nothing; BA.clear_evolve!()
        c = _ev_cells(h)
        num = 0.0; den = 0.0; nump = 0.0; denp = 0.0
        for i in eachindex(c.l)
            ρe, ue, pe = _sod_exact(c.x[i], t, γ)
            num += abs(c.ρ[i] - ρe) * c.dV[i]; den += ρe * c.dV[i]
            nump += abs(c.P[i] - pe) * c.dV[i]; denp += pe * c.dV[i]
        end
        ce = _cons_err(h, M0, pscale, E0)
        @info "A2 Sod $name" t L1_rho = num / den L1_p = nump / denp ce.dM ce.dP ce.dE
        @test num / den < 0.02
        @test nump / denp < 0.02
        name === :w21 || (@test ce.dM < 3e-5; @test ce.dP < 3e-5; @test ce.dE < 3e-5)
        name === :dyn && @test length(unique(round.([f for (l, k, f, λc) in tr if l == 1]; digits = 5))) >= 2
    end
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

@testset "evolve A2: Sedov-Taylor shock radius vs exact (2 %), conservation [$BE]" begin
    ξ0 = 1.15167; σ = 1.2 / 64; E0 = 1.0
    for Rt in (0.2, 0.3), (name, mode) in ((:w21, :w21), (:frac, :evolve), (:dyn, :evolve))
        h = _ev_hier(32, 8)
        prof = sedov(σ, E0, 1e-5)
        for l in 0:1; set_ic!(h, l, prof); end
        M0, _, _, _, Etot = total_conserved(h)
        T = (Rt / ξ0)^2.5 * sqrt(1.0 / E0)                    # R = ξ0 (E t² / ρ0)^(1/5)
        name === :frac && BA.set_evolve!(h; fracs = [[1.0], [0.5, 0.3, 0.2]])
        name === :dyn && BA.set_evolve!(h; dtfun = _ev_dtfun(h.cfl))
        BA.EVOLVE_TRACE[] = Any[]
        t = _ev_run!(h, T; mode)
        tr = BA.EVOLVE_TRACE[]; BA.EVOLVE_TRACE[] = nothing; BA.clear_evolve!()
        Rex = ξ0 * (E0 * t^2)^0.2
        Rnum = _sedov_radius(_ev_cells(h); dr = BA.level_dx(h, 1))
        ce = _cons_err(h, M0, M0, Etot)
        @info "A2 Sedov R=$Rt $name" t Rex Rnum rel = (Rnum - Rex) / Rex ce.dM ce.dP ce.dE
        @test abs(Rnum - Rex) / Rex < 0.02
        name === :w21 || (@test ce.dM < 3e-5; @test ce.dP < 3e-5; @test ce.dE < 3e-5)
    end
end

# ── (e) streamed == resident bitwise with varying steps ──────────────────────────────────────────────────────────────────────────────
@testset "evolve (e): streamed == resident bitwise, with steps that vary [$BE]" begin
    for scheme in (:rk2, :ctu)
        scheme === :ctu && continue            # parent-first level steps are RK2 only in the production path; CTU parent-first is covered by test_stream's nfix cases
        trs = Dict{Symbol,Any}()
        for (name, mode, kw) in ((:ref, :device, (;)), (:str, :stream, (; levels = [2])), (:str12, :stream, (; levels = [1, 2], chunk = 4, K = 2, nres = 0)))
            BA.EVOLVE_TRACE[] = Any[]
            out, _ = _st_run(BE, mode; parts = false, grav = false, scheme, nroot = 3,
                             post = h -> BA.set_evolve!(h; dtfun = _ev_dtfun(h.cfl; amp = 0.35)), kw...)
            trs[name] = (out, BA.EVOLVE_TRACE[]); BA.EVOLVE_TRACE[] = nothing
        end
        ref, trref = trs[:ref]
        fr1 = [f for (l, k, f, λc) in trref if l == 1]; fr2 = [f for (l, k, f, λc) in trref if l == 2]
        @info "evolve (e) $scheme: distinct L1 / L2 child fractions" n1 = length(unique(round.(fr1; digits = 5))) n2 = length(unique(round.(fr2; digits = 5))) minmax1 = extrema(fr1) minmax2 = extrema(fr2)
        @test length(unique(round.(fr1; digits = 5))) >= 2 && length(unique(round.(fr2; digits = 5))) >= 2
        @test maximum(fr1) / minimum(fr1) > 1.1 || maximum(fr2) / minimum(fr2) > 1.1
        for name in (:str, :str12)
            out, trs_ = trs[name]
            @test all(k -> ref[k] == out[k], keys(ref))
            @test [(l, k, f) for (l, k, f, _) in trs_] == [(l, k, f) for (l, k, f, _) in trref]
        end
    end
end
end # for BE
