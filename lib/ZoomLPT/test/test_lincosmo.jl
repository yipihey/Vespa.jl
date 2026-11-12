# P7a: radiation-aware background, scale-dependent growth law, filter hooks, schema /growth (ADR-0008).  CLASS-dependent part is skipped if the scratch tables are absent.
using Test, ZoomLPT, Random
const ZL = ZoomLPT

@testset "lincosmo (P7a)" begin
    @testset "analytic background: E, kick/drift" begin
        Ωc, Ωb, Ωr = 0.2596, 0.0489, 8.5e-5
        bg = ZL.LinBackground(; Ωc, Ωb, Ωr, amin = 1e-4)
        ΩΛ = 1 - Ωc - Ωb - Ωr
        Eex(a) = sqrt((Ωc + Ωb) / a^3 + Ωr / a^4 + ΩΛ)
        @test all(abs(lin_E(bg, a) / Eex(a) - 1) < 1e-7 for a in (2e-4, 1e-3, 0.03, 0.5, 1.0))
        @test abs(lin_dlnE(bg, 0.01) - (-(1.5 * (Ωc + Ωb) / 0.01^3 + 2 * Ωr / 0.01^4) / Eex(0.01)^2 / 1)) < 1e-4 * abs(lin_dlnE(bg, 0.01))   # dlnE/dlna
        # no radiation -> reproduces the legacy flat-ΛCDM factors
        bg0 = ZL.LinBackground(; Ωc = 0.25, Ωb = 0.05, Ωr = 0.0, amin = 1e-4)
        @test abs(ZL.kick_factor(0.01, 0.02, bg0) / ZL.kick_factor(0.01, 0.02, 0.3) - 1) < 1e-8
        @test abs(ZL.drift_factor(0.01, 0.02, bg0) / ZL.drift_factor(0.01, 0.02, 0.3) - 1) < 1e-8
        # smooth-baryon growth ODE with Ω_src = Ωm reproduces growth_D
        lnas = log.([1e-3, 1e-2, 0.1])
        y1, _ = ZL.growth_ode(bg0, 0.3, lnas, 1e-3, 1e-3)
        @test abs(y1[3] / y1[2] / (ZL.growth_D(0.1; Ωm = 0.3) / ZL.growth_D(1e-2; Ωm = 0.3)) - 1) < 2e-3   # initial condition is the EdS growing mode at a = 1e-3
        @test ZL.src_omega(bg, :smooth_baryon) == Ωc && ZL.src_omega(bg, :all) ≈ Ωc + Ωb
    end
    @testset "PMSim lin option: off = bit-identical, on (Ωr = 0) = same physics" begin
        Random.seed!(3); n = 200
        x = rand(3, n) .* 8; p = 1e-4 .* randn(3, n)
        mk(; kw...) = ZL.PMSim(; mode = :periodic, N = 8, h = 1.0, Ωm = 0.3, x = copy(x), p = copy(p), V = fill(512 / n, n), a = 0.02, kw...)
        s1 = mk(); s2 = mk(lin = nothing); s3 = mk(lin = ZL.lin_option(ZL.LinBackground(; Ωc = 0.25, Ωb = 0.05, Ωr = 0.0, amin = 1e-4), :all))
        for s in (s1, s2, s3); ZL.run!(s, [0.03, 0.05]); end
        @test s1.x == s2.x && s1.p == s2.p
        @test maximum(abs.(s3.x .- s1.x)) < 1e-6
    end
    @testset "DeepDisp filter hook" begin
        Random.seed!(5); N = 16; δ = randn(N, N, N); δ .-= sum(δ) / N^3
        ψ0, T0 = ZL.DeepDisp.poisson_all(δ, 0.5)
        ψ1, T1 = ZL.DeepDisp.poisson_all(δ, 0.5; filter = k -> 1.0)
        ψ2, _ = ZL.DeepDisp.poisson_all(δ, 0.5; filter = k -> 2.0)
        @test ψ0 == ψ1 && T0 == T1 && ψ2 ≈ 2 .* ψ0
    end
    @testset "LawTime legacy equivalence and schema round trip" begin
        a = collect(range(0.01, 1.0; length = 60)); D = a .^ 1.3        # arbitrary monotone D(a)
        W = vcat(D', (D .^ 2)'); dW = vcat((1.3 .* a .^ 0.3)', (2 .* D .* 1.3 .* a .^ 0.3)')
        aE = collect(range(0.01, 1.0; length = 50))
        d = Dict{String,Any}("a" => a, "D" => D, "W" => W, "dWda" => dW, "dDda" => dW[1, :], "aE" => aE, "E" => sqrt.(0.3 ./ aE .^ 3 .+ 0.7), "ncomp" => 1, "nord" => 2, "order2" => 1,
                             "kref" => 1.0, "scale" => 1.0, "Omega_c" => 0.25, "Omega_b" => 0.05, "species" => "c", "kband" => [1.0, 2.0], "err" => 0.0, "err_dg" => 0.0,
                             "Bk" => [1.0, 2.0], "B" => ones(2, 1))
        L = ZL.LawTime(d)
        Dq = 0.2
        @test maximum(abs.(ZL.order_weights(L, Dq, 2) .- ZL.order_weights(nothing, Dq, 2))) < 1e-9
        @test maximum(abs.(ZL.order_dweights(L, Dq, 2) .- ZL.order_dweights(nothing, Dq, 2))) < 1e-7
        @test maximum(abs.(ZL.order_d2weights(L, Dq, 2) .- ZL.order_d2weights(nothing, Dq, 2))) < 1e-4
        mp = [0.3 -0.1; 0.2 0.05; -0.4 0.2]
        @test all(isapprox.(ZL._frame_from_mean(zeros(3), mp, Dq, L)[1], ZL._frame_from_mean(zeros(3), mp, Dq)[1]; atol = 1e-9))
        @test ZL.lt_a(L, Dq) ≈ Dq^(1 / 1.3) rtol = 1e-6
        # momentum weights are the θ-based ones as stored
        @test ZL.lt_dWda(L, Dq)[1] ≈ 1.3 * (Dq^(1 / 1.3))^0.3 rtol = 1e-6
        # schema: legacy table has no /growth; with growth it round-trips (checksum verified by read_table)
        t = ZL.ZoomTable(; cosmology = Dict{String,Any}("Omega_m" => 0.3), provenance = Dict{String,Any}(), q_c = zeros(3), R_N = 0.1, R_S = 0.2, filter_n = 0.0, filter_kc = Inf, lpt_order = 2,
                         D = [0.1, 0.2, 0.3], lna = log.([0.1, 0.2, 0.3]), x_c = zeros(3, 3), dx_c_dD = zeros(3, 3), frame_accel = zeros(3, 3), alm = zeros(1, 3), l_max = 0, R_valid = ones(3),
                         shell = ZL.ShellData(zeros(3, 2), ones(2), zeros(3, 2), zeros(3, 2)), growth = d)
        mktempdir() do dir
            f = joinpath(dir, "t.h5"); ZL.write_table(f, t); t2 = ZL.read_table(f)
            @test t2.growth !== nothing && t2.growth["W"] == W && t2.growth["scale"] == 1.0 && Int(t2.growth["nord"]) == 2
            g = joinpath(dir, "u.h5"); ZL.write_table(g, ZL.ZoomTable(; (k => getfield(t, k) for k in fieldnames(ZL.ZoomTable) if k ∉ (:growth, :created))...))
            @test ZL.read_table(g).growth === nothing
        end
    end
    scratch = "/zpool/nvme/data/tabel_scratch/deepzoom/p7a/class"
    if isfile(joinpath(scratch, "p7a_k1e4_background.dat"))
        @testset "CLASS tables" begin
            bg = ZL.LinBackground(joinpath(scratch, "p7a_k1e4_background.dat"); Ωc = 0.2596, Ωb = 0.0489)
            lt = ZL.LinTransfer(scratch, "p7a_k1e4_", bg; kmax_ext = 1e7, zmax = 1000.0)
            @test lin_E(bg, 1.0) ≈ 1 atol = 1e-12
            @test lin_E(bg, 1 / 1001) / sqrt(0.3085 * 1001^3 + 1 - 0.3085) > 1.1        # radiation raises E by > 10 % at z = 1000
            g(k, a) = lin_T(lt, :c, k, a) / lin_T(lt, :c, k, 1 / 1001)
            @test abs(g(1.0e4 * 1.0001, 1 / 31) / g(1.0e4, 1 / 31) - 1) < 1e-3          # extension continuous at k_max
            @test 0.7 < lin_dlnT(lt, :c, 100.0, 1 / 1001) < 0.8                          # θ-based growth rate at z = 1000 is NOT 1
            l1 = ZL.separable(lt, :c; kband = (0.1, 10.0), rank = 1); l3 = ZL.separable(lt, :c; kband = (0.1, 10.0), arange = (1 / 1001, 1 / 31), rank = 3)
            @test l3.err < 1e-3 && l3.err < ZL.separable(lt, :c; kband = (0.1, 10.0), arange = (1 / 1001, 1 / 31), rank = 1).err
            L = ZL.LawTime(ZL.separable(lt, :c; kband = (1e4, 1e7), arange = (1 / 1001, 1 / 31), rank = 1, scale = 0.0012), bg)
            @test all(diff(L.D) .> 0) && ZL.lt_D(L, 1 / 100) > L.D[1]
        end
    end
end


@testset "lincosmo P9: tier law selection" begin
    using ZoomLPT: tier_dominant_k, tier_law_kind
    @test tier_dominant_k(1.0) == 0.5 * pi
    @test tier_law_kind(0.5 * pi / 2e4) == :ode          # k_dom = 2e4
    @test tier_law_kind(0.5 * pi / 1e3) == :class        # k_dom = 1e3
    @test tier_law_kind(0.5 * pi / 1e4) == :ode          # boundary: k_dom = 1e4
    d = 1024.0 / 2.0^34 .* 2.0 .^ (0:12)                  # the P8 microhalo tiers: ODE law up to tier 11 (k_dom 1.3e4), CLASS for the outermost
    @test [tier_law_kind(x) for x in d] == vcat(fill(:ode, 12), :class)
end
