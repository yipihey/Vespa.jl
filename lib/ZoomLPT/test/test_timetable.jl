using Test, Random, LinearAlgebra
import ZoomLPT
const ZL = ZoomLPT

@testset "timetable" begin
    f(D) = [sin(3D) + D^2, exp(-D) / (1 + D), 1 / (0.3 + D)]
    df(D) = [3cos(3D) + 2D, -exp(-D) / (1 + D) - exp(-D) / (1 + D)^2, -1 / (0.3 + D)^2]
    Dv = collect(range(0.05, 2.0; length=77))

    @testset "Chebyshev: spectral accuracy, values and d/dD" begin
        for var in (:D, :lnD)
            t = ZL.ChebTable(f, 0.05, 2.0, 40; var)
            @test maximum(maximum(abs.(t(D) .- f(D))) for D in Dv) < 1e-11
            @test maximum(maximum(abs.(ZL.deriv!(zeros(3), t, D) .- df(D))) for D in Dv) < 1e-8
        end
        t = ZL.ChebTable(f, 0.05, 2.0, 40)
        v, d = ZL.value_and_deriv(t, 1.0)
        @test isapprox(v, f(1.0); atol=1e-12)
        @test isapprox(d, df(1.0); atol=1e-9)
        # exact at the nodes, polynomial reproduction
        nodes = ZL.table_nodes(0.05, 2.0, 12)
        @test nodes[1] ≈ 0.05 && nodes[end] ≈ 2.0
        p(D) = [1 + 2D - 3D^4, D^7]
        tp = ZL.ChebTable(p, 0.05, 2.0, 9)
        @test all(D -> maximum(abs.(tp(D) .- p(D))) < 1e-12, Dv)
        @test_throws DomainError t(2.5)
    end

    @testset "Cubic spline: O(h^4), natural vs not-a-knot, derivative" begin
        g(D) = [sin(2D), exp(D)]
        dg(D) = [2cos(2D), exp(D)]
        err(N, bc) = (t = ZL.CubicTable(g, 0.0, 2.0, N; bc); maximum(maximum(abs.(t(D) .- g(D))) for D in range(0.0, 2.0; length=201)))
        @test err(41, :notaknot) < err(21, :notaknot) / 12      # ~16 for 4th order
        @test err(41, :notaknot) < err(41, :natural)
        t = ZL.CubicTable(g, 0.0, 2.0, 81)
        @test maximum(maximum(abs.(ZL.deriv!(zeros(2), t, D) .- dg(D))) for D in range(0.0, 2.0; length=101)) < 1e-4
        nodes = ZL.table_nodes(0.0, 2.0, 81; kind=:uniform)
        @test all(D -> maximum(abs.(t(D) .- g(D))) < 1e-12, nodes)
    end

    @testset "LPT-moving shell a_lm(D): tabulation error (l ≤ 12, 1500 elements)" begin
        prob = ZL.LPTShellProblem(; n=1500, seed=3)
        lmax = 12; Dmin, Dmax = 0.01, 1.0
        fa(D) = ZL.lpt_shell_alm(prob, D; lmax)[2:end]
        Dt = collect(range(Dmin, Dmax; length=41))
        Aex = hcat((fa(D) for D in Dt)...)
        sc = maximum(abs.(Aex))
        relerr(t) = maximum(maximum(abs.(t(D) .- fa(D))) for D in Dt) / sc
        eC = relerr(ZL.ChebTable(fa, Dmin, Dmax, 16; var=:D))
        eL = relerr(ZL.ChebTable(fa, Dmin, Dmax, 16; var=:lnD))
        eK = relerr(ZL.CubicTable(fa, Dmin, Dmax, 16; var=:D))
        @info "a_lm(D) tabulation, N=16" eC eL eK
        @test eC < 1e-8                     # Chebyshev in D: ≥100× better than needed
        @test eC < 1e-3 * eK && eC < eL     # and far better than cubic / ln D
    end
end
