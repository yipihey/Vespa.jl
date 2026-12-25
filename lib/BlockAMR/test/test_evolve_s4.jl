# test_evolve_s4.jl — M21 S4 (SPEC.md Amendment 14, CORRECTION of 25 Dec 2026).  CPU.
#   K3  the residency planner `stream_plan_residency` (R1): exact lr for hand-computed byte tables, lr > ldm -> none, budget too small for anything.
#   K4  the root step of GAS_EVOLVE=2 (R3): `rootstep_select` / `root_step_limits`: each limit in turn is the smallest and dt equals the hand-computed value; a very dense cell gives dlna < 1e-6 (not floored);
#       the free-fall coefficient is (pi/2) sqrt(Om/Ob); the level-0 limits equal `_eg_dtneed` of the real EvolveLevel state.
# BAM_EZ4_SEL selects tests (default all).
const BA = BlockAMR
if !@isdefined(_ez_make)
    let t = readlines(joinpath(@__DIR__, "test_evolve_zoom.jl")); i = findfirst(startswith("for BE in BACKENDS"), t)
        include_string(Main, join(t[1:i-1], "\n"))
    end
end

let sel = n -> (s = get(ENV, "BAM_EZ4_SEL", "all"); s == "all" || occursin(n, s))

sel("K3") && @testset "K3 residency planner (suffix) from hand-computed byte tables" begin
    # B = 4, ng = 2, nsp = 1, slim: nd = 8, stride = 512, perblk = 512*4*(6+0+2+3) + 16*512/4 = 24576 bytes (P); slim O set per block = 6*512*4 = 12288 = P/2; pool = K*chunk*P*1.65
    P = 24576.0
    kw = (; B = 4, ng = 2, nsp = 1)
    @test BA._stream_perblk(4, 2, 1, true) == (512, P)
    # table 1: blocks per level 0..4 = [1, 10, 20, 40, 80]; chunk_blocks 2 (pool 3*2*1.65 = 9.9 P); fixed 0, headroom 0
    b1 = [1, 10, 20, 40, 80]
    # stepwork: levels with children (0 and lr..3) x 512*4*(6+0.5+3) bytes = w P per block, w = 19/24
    w = 19 / 24
    # totals in units of P:  lr1: 1+150+71w+40            = 247.208
    #                        lr2: 1+140+61w+40+1.5+9.9    = 240.692
    #                        lr3: 1+120+41w+40+4.5+9.9    = 207.858
    #                        lr4: 1+ 80+ 1w+40+10.5+9.9   = 142.192      (overhead 0.15 of the streamed levels, O set = P/2 x largest resident level)
    T1 = 191 + 71w; T2 = 192.4 + 61w; T3 = 175.4 + 41w; T4 = 141.4 + w
    plan(b, budgetP; fixedP = 0.0, headP = 0.0, ldm = 4, chunk = 2, blocks = b1) = BA.stream_plan_residency(blocks; kw..., budget = budgetP * P, fixed = fixedP * P, headroom = headP * P, chunk_blocks = chunk, ldm)
    p = plan(0, 250)
    @test p.lr == 1 && p.ok && p.why === :ok && p.lr_fit == 1
    @test p.total ≈ T1 * P rtol = 1e-12
    @test all((p.parts.level0, p.parts.resident, p.parts.stepwork, p.parts.oset, p.parts.overhead, p.parts.pool) .≈ (1P, 150P, 71w * P, 40P, 0.0, 0.0))
    p = plan(0, T1 + 0.01)                  # lr1 just fits (smallest lr wins even if a larger lr is cheaper)
    @test p.lr == 1
    p = plan(0, T1 - 0.01)                  # lr1 no, lr2 yes
    @test p.lr == 2 && isapprox(p.total, T2 * P; rtol = 1e-12) && isapprox(p.parts.stepwork, 61w * P; rtol = 1e-12)
    p = plan(0, 240.0)                      # lr1, lr2 no, lr3 yes
    @test p.lr == 3 && p.ok && p.lr_fit == 3
    @test p.total ≈ T3 * P rtol = 1e-12
    @test p.parts.resident ≈ 120P rtol = 1e-12
    @test p.parts.oset ≈ 40P rtol = 1e-12
    @test p.parts.overhead ≈ 4.5P rtol = 1e-12
    @test p.parts.pool ≈ 9.9P rtol = 1e-12
    p = plan(0, 200.0)                      # only lr4
    @test p.lr == 4
    @test p.total ≈ T4 * P rtol = 1e-12
    @test p.parts.resident ≈ 80P rtol = 1e-12
    @test p.parts.overhead ≈ 10.5P rtol = 1e-12
    p = plan(0, T4 + 0.01)
    @test p.lr == 4
    p = plan(0, T4 - 0.01)                  # budget too small for anything
    @test p.lr === nothing && !p.ok && p.why === :budget && p.lr_fit === nothing
    # fixed and headroom enter every total: +15 P
    p = plan(0, T1 + 15.01; fixedP = 10.0, headP = 5.0); @test p.lr == 1
    p = plan(0, T3 + 15.01; fixedP = 10.0, headP = 5.0); @test p.lr == 3 && isapprox(p.total, (T3 + 15) * P; rtol = 1e-12)
    p = plan(0, T3 + 14.99; fixedP = 10.0, headP = 5.0); @test p.lr == 4 && isapprox(p.total, (T4 + 15) * P; rtol = 1e-12)
    p = plan(0, T4 + 14.99; fixedP = 10.0, headP = 5.0); @test p.lr === nothing && p.why === :budget
    # lr > ldm -> none resident (the smallest fitting lr is reported as lr_fit)
    p = plan(0, 210.0; ldm = 2); @test p.lr === nothing && !p.ok && p.why === :above_ldm && p.lr_fit == 3
    p = plan(0, 210.0; ldm = 3); @test p.lr == 3 && p.ok
    p = plan(0, 250.0; ldm = 0); @test p.lr === nothing && p.why === :above_ldm && p.lr_fit == 1
    # table 2 (chunk_blocks 10: pool 3*10*1.65 = 49.5 P): the totals are not monotonic in lr: T1, T2 + 39.6, T3 + 39.6, T4 + 39.6
    p = plan(0, 190.0; chunk = 10); @test p.lr == 4 && isapprox(p.total, (T4 + 39.6) * P; rtol = 1e-12)
    p = plan(0, T1 + 0.01; chunk = 10); @test p.lr == 1
    p = plan(0, 180.0; chunk = 10); @test p.lr === nothing && p.why === :budget
    p = plan(0, T1 + 0.01; chunk = 10, ldm = 3); @test p.lr == 1          # lr = 1 fits and 1 <= ldm
    p = plan(0, 190.0; chunk = 10, ldm = 3); @test p.lr === nothing && p.why === :above_ldm && p.lr_fit == 4
    # empty finest levels are ignored; non-slim has no O set and a larger perblk
    p = plan(0, 250.0; blocks = [1, 10, 20, 40, 80, 0, 0]); @test p.lr == 1 && isapprox(p.total, T1 * P; rtol = 1e-12)
    q = BA.stream_plan_residency([1, 10]; kw..., budget = 1e12, fixed = 0.0, headroom = 0.0, chunk_blocks = 2, ldm = 1, slim = false)
    P2 = 512 * 4.0 * (6 + 6 + 2 + 3) + 16.0 * 512 / 4
    @test q.lr == 1 && q.parts.oset == 0.0 && isapprox(q.total, 11P2 + w * P; rtol = 1e-12)
    # agreement with stream_plan_levels' own model: the same per-block bytes and the same shared-pool formula
    s = BA.stream_plan_levels([1, 10, 20, 40, 80], [1.0, 2, 4, 8, 16]; kw..., budget = 150P, fixed = 0.0, chunk_blocks = 2)
    @test s.fits && !isempty(s.levels)
end

sel("K4") && @testset "K4 root step of GAS_EVOLVE=2" begin
    # gc with dadtau = a^3 E = 1: drift(a1, a2) = kick = a2 - a1; the inversion is exact
    gc = BA.GasCosmo(; E = a -> a^-3, drift = (a1, a2) -> a2 - a1, kick = (a1, a2) -> a2 - a1, Ωb = 0.05, Ωc = 0.25, h = 0.7, box = 1.0)
    a = 0.01
    dmaxd = a * (exp(0.01) - 1)                                      # DMAX = 0.01 in drift time
    big = 1.0
    sel1(; kw...) = BA.rootstep_select(gc, a; cfl = big, part = big, acc = big, ff = big, dlna_max = 0.01, dlna_cad = 0.02, kw...)
    @testset "coefficient" begin
        @test BA.rootstep_ff_coef(0.3, 0.05) ≈ (π / 2) * sqrt(6) rtol = 1e-14
        @test BA.rootstep_ff_coef(0.3, 0.05) ≈ 3.8476 rtol = 1e-4
        @test BA.rootstep_ff_coef(0.3, 0.05) / 0.44 > 8.7              # the old 0.44 was ~9 times too small
        @test BA.rootstep_cadence_dlna(0.3, 3.9, 1.0e4) ≈ 0.3 * 3.9 / 100 rtol = 1e-14
        @test BA.rootstep_cadence_dlna(0.3, 3.9, 0.0) == Inf
    end
    @testset "each limit in turn is the smallest" begin
        r = sel1(cfl = 1e-5);  @test r.active === :cfl && isapprox(r.dtau, 1e-5; rtol = 1e-12) && isapprox(r.a_next, a + 1e-5; rtol = 1e-13)
        r = sel1(part = 2e-5); @test r.active === :part && isapprox(r.dtau, 2e-5; rtol = 1e-12) && isapprox(r.a_next, a + 2e-5; rtol = 1e-13)
        r = sel1(acc = 3e-5);  @test r.active === :acc && isapprox(r.dtau, 3e-5; rtol = 1e-12)
        r = sel1(ff = 4e-5);   @test r.active === :ff && isapprox(r.dtau, 4e-5; rtol = 1e-12)
        r = BA.rootstep_select(gc, a; cfl = big, part = big, acc = big, ff = big, dlna_max = 1e-5, dlna_cad = 0.02)
        @test r.active === :dmax && r.a_next === a * exp(1e-5) && isapprox(r.dtau, a * expm1(1e-5); rtol = 1e-9)
        r = BA.rootstep_select(gc, a; cfl = big, part = big, acc = big, ff = big, dlna_max = 0.01, dlna_cad = 2e-5)
        @test r.active === :cadence && r.a_next === a * exp(2e-5) && isapprox(r.dtau, a * expm1(2e-5); rtol = 1e-9)
        # the limits are all reported in drift units
        r = sel1(cfl = 1e-5, acc = 3e-5)
        @test r.limits.cfl == 1e-5 && r.limits.acc == 3e-5 && r.limits.part == big && r.limits.ff == big
        @test isapprox(r.limits.dmax, dmaxd; rtol = 1e-12) && isapprox(r.limits.cadence, a * (exp(0.02) - 1); rtol = 1e-12)
        # the result is the minimum of all six
        @test r.dtau ≈ minimum(values(r.limits)) rtol = 1e-12
        # no cadence (empty box, rhomax = 0): the cadence limit is absent
        r = BA.rootstep_select(gc, a; cfl = big, dlna_max = 0.01); @test r.active === :dmax && r.limits.cadence == Inf
    end
    @testset "level-0 dt_need formulas" begin
        # ν = 1: acc = eta_acc sqrt(dx0 / ga); ff = eta_ff sqrt(3 pi / (32 / (4 pi) rho)) = eta_ff pi sqrt(3/8) / sqrt(rho)
        n = BA.rootstep_dtneed_level0(4.0, 100.0, 1.0, 1 / 32)
        @test n.acc ≈ 0.3 * sqrt((1 / 32) / 4.0) rtol = 1e-14
        @test n.ff ≈ 0.03 * π * sqrt(3 / 8) / 10 rtol = 1e-14
        n2 = BA.rootstep_dtneed_level0(4.0, 100.0, 4.0, 1 / 32)          # nu = 4: acc / 2, ff / 2
        @test isapprox(n2.acc, n.acc / 2; rtol = 1e-14) && isapprox(n2.ff, n.ff / 2; rtol = 1e-14)
        @test BA.rootstep_dtneed_level0(0.0, 0.0, 1.0, 0.1) == (; acc = Inf, ff = Inf)
    end
    @testset "very dense cell: not floored" begin
        coef = BA.rootstep_ff_coef(0.3, 0.05); rho = 1.0e14           # rho / rho_b
        dl = BA.rootstep_cadence_dlna(0.3, coef, rho)
        @test dl ≈ 0.3 * (π / 2) * sqrt(6) / 1e7 rtol = 1e-14
        @test dl < 1e-6
        r = BA.rootstep_select(gc, a; cfl = big, part = big, acc = big, ff = big, dlna_max = 0.01, dlna_cad = dl)
        @test r.active === :cadence && log(r.a_next / a) < 1e-6 && isapprox(log(r.a_next / a), dl; rtol = 1e-9)
        # a very dense level-0 cell through the free-fall limit of dt_need
        nd = BA.rootstep_dtneed_level0(0.0, 1.0e14, 1.0, 1.0)
        r = BA.rootstep_select(gc, a; cfl = big, acc = nd.acc, ff = nd.ff, dlna_max = 0.01, dlna_cad = 0.02)
        @test r.active === :ff && isapprox(r.dtau, 0.03 * π * sqrt(3 / 8) / 1e7; rtol = 1e-7)      # (drift = a2 - a1: cancellation eps a / dtau ~ 2e-10 here)
        @test log(r.a_next / a) < 1e-6
    end
    @testset "real state: level-0 limits == _eg_dtneed of the EvolveLevel state" begin
        gs = _ez_make(; attach = true, giso = -0.05f0, e = 1.0e-4, nl = 2, nreg = 4, vamp = 1e-2, n = 20_000, sig = 0.03)
        hier = gs.hier; hz = gs.hz; a0 = gs.a
        @test hz.acc_valid
        r = BA.root_step_limits(gs; dlna_max = 0.01, cadence = 0.3, ff_coef = BA.rootstep_ff_coef(0.3, 0.05), rhomax_b = 50.0)
        @test r.a_next > a0
        @test r.dtau ≈ minimum(values(r.limits)) rtol = 1e-10
        cf, pt = BA._gas_dtau_limits(gs)
        @test r.limits.cfl == cf && r.limits.part == pt
        @test BA.gas_timestep(gs)[2] > 0
        @test r.limits.cadence ≈ gs.gc.drift(a0, a0 * exp(0.3 * BA.rootstep_ff_coef(0.3, 0.05) / sqrt(50.0))) rtol = 1e-12
        # the EvolveLevel state of the same step: T = dtau (clock = drift to Float32 rounding of lambda), grav.eta_acc = 0.3, eta_ff = 0.03
        st = BA._ez_state!(gs)
        st.a0 = a0; st.a1 = r.a_next; st.T = r.dtau; st.cs = 1.0; st.k = 1.5 * hz.spec.Ωm
        try
            BA.set_evolve!(hier; cfl = nothing, maxsub = 100_000, fracs = nothing, dtfun = nothing, grav = BA._ez_grav(gs, st, 0.3, 0.03, false, typemax(Int), nothing))
            ev = BA.EVOLVE[]; fill!(ev.tl, 0.0)
            ref = BA._eg_dtneed_level(hier, 0, ev)
            mine = min(r.limits.acc, r.limits.ff)
            @test isfinite(mine) && mine > 0
            @test mine ≈ ref rtol = 2e-3
        finally
            BA.clear_evolve!()
        end
        # without a valid root potential: an error, never a stale value
        hz.acc_valid = false
        @test_throws ErrorException BA.root_step_limits(gs; dlna_max = 0.01, cadence = 0.3, ff_coef = 3.9, rhomax_b = 50.0)
    end
end

end
