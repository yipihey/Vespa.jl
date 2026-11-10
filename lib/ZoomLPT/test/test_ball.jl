using Test, Random, LinearAlgebra
import ZoomLPT
const ZL = ZoomLPT

@testset "ball + frame" begin
    R = 1.3; c = [0.2, -0.1, 0.4]
    lap(x; h=1e-3) = (s = -6 * ZL.ball_potential(x, R; c);
                      for d in 1:3; e = zeros(3); e[d] = h; s += ZL.ball_potential(x .+ e, R; c) + ZL.ball_potential(x .- e, R; c); end;
                      s / h^2)
    @testset "Laplacian: -1 inside, 0 outside; C1 across R" begin
        @test lap(c .+ [0.3, 0.2, -0.4]) ≈ -1 atol = 1e-5
        @test lap(c .+ [1.5, 1.0, 0.5]) ≈ 0 atol = 1e-5
        e = [1.0, 2.0, 2.0] / 3
        @test ZL.ball_potential(c .+ (R - 1e-9) * e, R; c) ≈ ZL.ball_potential(c .+ (R + 1e-9) * e, R; c) atol = 1e-8
        @test all(isapprox.(ZL.ball_accel(c .+ (R - 1e-9) * e, R; c), ZL.ball_accel(c .+ (R + 1e-9) * e, R; c); atol=1e-8))
        # g = -grad Phi
        x = c .+ [0.5, -0.2, 0.3]; h = 1e-6
        for d in 1:3
            ee = zeros(3); ee[d] = h
            @test -(ZL.ball_potential(x .+ ee, R; c) - ZL.ball_potential(x .- ee, R; c)) / 2h ≈ ZL.ball_accel(x, R; c)[d] atol = 1e-8
        end
        # self-gravity magnitude R/3 at the edge
        @test norm(ZL.ball_accel(c .+ [R, 0, 0], R; c)) ≈ R / 3
        # outside is -(point mass of the hole V=4πR³/3) : Φ = V/(4π r)
        @test ZL.ball_potential(c .+ [3.0, 0, 0], R; c) ≈ (4π / 3 * R^3) / (4π * 3.0)
    end

    @testset "uniform lattice ball + analytic hole cancels in the interior" begin
        Rb = 1.0
        # residual |g| of (lattice of h³ point volumes filling |q|<R) + (analytic δ=-1 ball), at
        # body-centred lattice sites (where the periodic lattice field vanishes by symmetry), in units of R/3
        function resid(h; depth)
            X, V = ZL.lattice_ball(Rb, h)
            nmax = floor(Int, Rb / h); pts = Vector{Vector{Float64}}()
            for k in -nmax:nmax-1, j in -nmax:nmax-1, i in -nmax:nmax-1
                p = h .* [i + 0.5, j + 0.5, k + 0.5]
                norm(p) < Rb - depth(h) && push!(pts, p)
            end
            P = reduce(hcat, pts)
            nrm = norm.(eachcol(ZL.direct_accel(X, V, P) .+ ZL.ball_accel(P, Rb))) ./ (Rb / 3)
            return maximum(nrm), sqrt(sum(abs2, nrm) / length(nrm))
        end
        hs = [1 / 6, 1 / 9, 1 / 12, 1 / 16]
        rd = [resid(h; depth=h -> 0.25) for h in hs]      # fixed depth 0.25 R: falls with h
        r3 = [resid(h; depth=h -> 3h) for h in hs]       # depth 3h: lattice-edge limit (max saturates, rms falls)
        @info "lattice-ball residual |g|/(R/3): (max, rms) at fixed depth 0.25R" hs rd
        @info "lattice-ball residual |g|/(R/3): (max, rms) at depth 3h" hs r3
        @test first.(rd)[end] < 0.5 * first.(rd)[1]
        @test last.(rd)[end] < 0.35 * last.(rd)[1]
        @test first.(rd)[end] < 0.006
        @test all(first.(r3) .< 0.01)                      # edge-limited, ≲1 % of the self-gravity
        @test last.(r3)[end] < last.(r3)[1]
    end

    @testset "frame round trip" begin
        rng = MersenneTwister(3)
        x = randn(rng, 3); X = randn(rng, 3, 7); xc = randn(rng, 3)
        @test ZL.from_frame(ZL.to_frame(x, xc), xc) ≈ x atol = 1e-15
        @test ZL.from_frame(ZL.to_frame(X, xc), xc) ≈ X atol = 1e-15
        @test ZL.to_frame(xc, xc) == zeros(3)
    end

    @testset "taper profile" begin
        R = 5.0; tt = 2.0
        @test ZL.taper_weight(3.9; R, t = tt) == 1.0
        @test ZL.taper_weight(6.1; R, t = tt) == 0.0
        @test ZL.taper_weight(R; R, t = tt) ≈ 0.5
        # C2 at both ends: one-sided second differences vanish
        wf(s) = ZL.taper_weight(s; R, t = tt)
        for (s0, sg) in ((R - tt / 2, 1), (R + tt / 2, -1))
            h = 1e-2
            @test abs(wf(s0 + sg * h) - wf(s0)) < 11 * (h / tt)^3     # cubic onset: w. = w.. = 0 there
        end
        p = ZL.TaperProfile(R, tt)
        # radial Laplacian  Φ'' + 2Φ'/r = δ = −w
        for r in (2.0, 3.9, 4.2, 4.8, 5.0, 5.5, 5.95, 6.5, 9.0)
            h = 1e-3
            lap = (ZL.profile_potential(p, r + h) - 2ZL.profile_potential(p, r) + ZL.profile_potential(p, r - h)) / h^2 +
                  2 * (ZL.profile_potential(p, r + h) - ZL.profile_potential(p, r - h)) / (2h) / r
            @test lap ≈ -wf(r) atol = 2e-5
        end
        # g = −∇Φ̂ consistent with the potential; continuity of the table across the taper
        x = [5.3, 0.4, -0.2] .+ 0.0
        g = ZL.profile_accel(p, x)
        r0 = norm(x)
        gr = -(ZL.profile_potential(p, r0 + 1e-5) - ZL.profile_potential(p, r0 - 1e-5)) / 2e-5
        @test norm(collect(g)) ≈ gr rtol = 1e-8
        @test ZL.profile_potential(p, 6.0 - 1e-9) ≈ ZL.profile_potential(p, 6.0 + 1e-9) rtol = 1e-8
        # exterior: Q/r with Q from the total mass; interior −r/3
        @test ZL.profile_potential(p, 8.0) ≈ p.Q / 8.0 rtol = 1e-14
        @test collect(ZL.profile_accel(p, [1.0, 2.0, 2.0])) ≈ [1.0, 2.0, 2.0] ./ 3 rtol = 1e-14
        # t → 0 reproduces the sharp ball
        ps = ZL.TaperProfile(R, 1e-7)
        for x in ([1.0, 2.0, 1.0], [4.0, 3.0, 2.0], [0.0, 7.0, 1.0])
            @test collect(ZL.profile_accel(ps, x)) ≈ collect(ZL.ball_accel(x, R)) rtol = 1e-6
            @test ZL.profile_potential(ps, x) ≈ ZL.ball_potential(x, R) rtol = 1e-6
        end
        @test collect(ZL.profile_accel(ZL.TaperProfile(R, 0.0), [4.0, 3.0, 2.0])) ≈ collect(ZL.ball_accel([4.0, 3.0, 2.0], R)) rtol = 1e-14
        # quadrature accuracy: compare with a 4000-panel midpoint-refined Simpson of −Φ̂' (exact _dphi)
        for r in (4.1, 5.0, 5.9)
            n = 4000; hh = (p.ru - r) / n
            sref = sum((-ZL._dphi(p, r + (i - 1) * hh) - 4ZL._dphi(p, r + (i - 0.5) * hh) - ZL._dphi(p, r + i * hh)) * hh / 6 for i in 1:n)
            @test ZL.profile_potential(p, r) ≈ p.Φu + sref rtol = 1e-10
        end
    end
end
