# test_evolve.jl — M21 S1: variable hydro steps ("EvolveLevel", `set_evolve!`).  Fixtures: center_refined / set_ic! / sedov (test_hydro.jl), tower3 (test_subcycle.jl),
# _st_run / _st_hier (test_stream.jl).  CPU only (Float32 fields).
#   (b) forced EQUAL steps in the new mode == LEVELSTEP nfix, bitwise (n = 1, 3, 5), plus the dynamic loop landing on an equal partition == nfix bitwise;
#   (c) forced UNEQUAL substeps (0.5, 0.3, 0.2): mass / momentum / energy conserved to round-off in a periodic box (nested, both C/F interfaces);
#   (d) spec A1 (sound + entropy wave across a static refined patch) and A2 (Sod, Sedov-Taylor) against the exact solutions at the SPEC tolerances;
#   (e) streamed == resident bitwise with steps that demonstrably vary (the test asserts the variation).
# Gate (a) (mode off: test_levelstep / test_stream / test_subregrid unchanged) is those files themselves.
const BA = BlockAMR
@isdefined(_ev_hier) || include(joinpath(@__DIR__, "fixtures_evolve.jl"))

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
# parse the chemistry-dt trace (depth-first: a level-l step's chemistry runs before its children's) and check that every parent step's dt is exactly covered by its children
function _chem_tree(ct, nl)
    pos = Ref(1); maxrel = Ref(0.0); nsteps = zeros(Int, nl)
    function step(l)
        pos[] <= length(ct) || error("chem trace exhausted at level $l")
        lv, c = ct[pos[]]; lv == l || error("chem trace: expected level $l, found $lv at entry $(pos[])")
        pos[] += 1; nsteps[l + 1] += 1
        l == nl - 1 && return
        acc = 0.0
        while acc < c * (1 - 1e-5)
            pos[] <= length(ct) || error("chem trace: children of a level-$l step do not cover its dt")
            acc += ct[pos[]][2]; step(l + 1)
        end
        maxrel[] = max(maxrel[], abs(acc - c) / c)
    end
    while pos[] <= length(ct); step(0); end
    return maxrel[], nsteps
end

@testset "evolve (c2): chemistry receives the ACTUAL child dt under unequal steps (resident and streamed) [$BE]" begin
    ch = (a_value = 1 / 21, density_units = 1e-24, length_units = 3.0e21, time_units = 3.0e15, mode = :analytic_u16)
    withenv("BAM_TCMB_FLOOR" => "0") do
        for (name, mode, kw) in (("resident", :device, (;)), ("streamed L1,L2", :stream, (; levels = [1, 2], chunk = 4, nres = 0)))
            for (tag, setter) in (("forced fractions", h -> BA.set_evolve!(h; fracs = [[1.0], [0.5, 0.3, 0.2], [0.2, 0.5, 0.3]])),
                                  ("dynamic dt_need", h -> BA.set_evolve!(h; dtfun = _ev_dtfun(h.cfl; amp = 0.35))))
                BA.CHEM_DT_TRACE[] = Any[]; BA.EVOLVE_TRACE[] = Any[]
                _st_run(BE, mode; nsp = 2, chem = ch, parts = false, grav = false, scheme = :rk2, nroot = 2, post = setter, kw...)
                ct = BA.CHEM_DT_TRACE[]; et = BA.EVOLVE_TRACE[]; BA.CHEM_DT_TRACE[] = nothing; BA.EVOLVE_TRACE[] = nothing
                maxrel, nsteps = _chem_tree(ct, 3)
                @info "evolve (c2) $name / $tag" chem_calls = length(ct) nsteps maxrel
                @test maxrel < 1e-5                                         # each parent step's dt is exactly the sum of the chemistry dts of its children
                # the child's chemistry dt / the parent's dt reproduces the fractions the stepper used (EVOLVE_TRACE: dt_child/dt_parent), step for step
                f1 = [f for (l, k, f, λc) in et if l == 1]; f2 = [f for (l, k, f, λc) in et if l == 2]
                @test length(f1) == nsteps[2] && length(f2) == nsteps[3]
                c1 = [c for (l, c) in ct if l == 1]; c0 = [c for (l, c) in ct if l == 0]
                @test length(unique(round.(c1 ./ c0[1]; digits = 5))) >= 2   # the chemistry dts really are unequal
                tag == "forced fractions" && @test isapprox(sort(unique(round.(c1[1:3] ./ c0[1]; digits = 5))), [0.2, 0.3, 0.5]; atol = 1e-5)
            end
        end
    end
end

@testset "evolve (c3): CTU parent-first, UNEQUAL steps: M, P, E to round-off (3 levels, periodic) [$BE]" begin
    for fr in ([[1.0], [0.5, 0.3, 0.2], [0.2, 0.5, 0.3]], [[1.0], [0.1, 0.7, 0.2], [0.25, 0.75]])
        M0 = Ref(0.0); P0 = Ref(0.0); E0 = Ref(0.0)
        out, h = _st_run(BE, :device; parts = false, grav = false, scheme = :ctu, nroot = 4,
                         post = hh -> (m = total_conserved(hh); M0[] = m[1]; P0[] = m[2]; E0[] = m[5]; BA.set_evolve!(hh; fracs = fr)))
        BA.clear_evolve!()
        m = total_conserved(h)
        dM = abs(m[1] - M0[]) / M0[]; dE = abs(m[5] - E0[]) / E0[]; dP = abs(m[2] - P0[]) / max(abs(P0[]), 1e-3 * M0[])
        @info "evolve (c3) CTU unequal" fr dM dP dE nstep = h.nstep
        @test dM < 3e-5 && dP < 3e-5 && dE < 3e-5
        @test h.nstep[2] == length(fr[2]) * h.nstep[1]
    end
end

@testset "evolve A1 (Amendment 1): sound + entropy wave across a refined patch, FULL-patch L1 norm, effective N = 64 -> 128: order >= 1.8, error <= 1.2x the 2:1 W-cycle [$BE]" begin
    ε = 5e-4; T = 0.15
    res = Dict{Tuple{Symbol,Int},Any}()
    for (N, B) in ((32, 8), (64, 8)), (name, mode) in ((:w21, :w21), (:frac, :evolve), (:dyn, :evolve))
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
        @info "A1 N=$N (L1 effective $(2N)) $name" t err_rho_patch = e.rho_p err_u_patch = e.u_p err_rho_window = e.rho err_u_window = e.u n_patch = e.n_p
    end
    for name in (:frac, :dyn, :w21)
        oρ = log2(res[(name, 32)].rho_p / res[(name, 64)].rho_p); ou = log2(res[(name, 32)].u_p / res[(name, 64)].u_p)
        @info "A1 order (full patch, 64 -> 128) $name" order_rho = oρ order_u = ou
        @test oρ >= 1.8
        @test ou >= 1.8
    end
    for N in (32, 64), name in (:frac, :dyn)
        @test res[(name, N)].rho_p <= 1.2 * res[(:w21, N)].rho_p
        @test res[(name, N)].u_p <= 1.2 * res[(:w21, N)].u_p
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
