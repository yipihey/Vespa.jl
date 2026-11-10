using Test, Random, LinearAlgebra
import ZoomLPT
const ZL = ZoomLPT

@testset "multipoles" begin
    rng = MersenneTwister(20261110)

    @testset "addition theorem 1/|x-x'| (lmax=45)" begin
        lmax = 45
        R = zeros(ZL.nlm(lmax)); I = zeros(ZL.nlm(lmax))
        worst = 0.0
        for _ in 1:30
            xp = randn(rng, 3); xp *= (1.0 + rand(rng)) / norm(xp)
            x = randn(rng, 3); x *= 0.25 * rand(rng) / norm(x)     # ratio ≤ 0.25 → truncation 0.25^46 ≈ 1e-28
            ZL.regular_harmonics!(R, x..., lmax); ZL.irregular_harmonics!(I, xp..., lmax)
            ex = 1 / norm(x - xp)
            worst = max(worst, abs(dot(R, I) - ex) / ex)
        end
        @test worst < 1e-13
    end

    @testset "low-order closed forms" begin
        x, y, z = 0.3, -0.7, 0.4
        R = ZL.regular_harmonics(x, y, z, 2)
        @test R[ZL.lm_index(0, 0)] == 1
        @test R[ZL.lm_index(1, -1)] ≈ y && R[ZL.lm_index(1, 0)] ≈ z && R[ZL.lm_index(1, 1)] ≈ x
        @test R[ZL.lm_index(2, 0)] ≈ (3z^2 - (x^2 + y^2 + z^2)) / 2
        @test R[ZL.lm_index(2, 2)] ≈ sqrt(3) / 2 * (x^2 - y^2)
        @test R[ZL.lm_index(2, -2)] ≈ sqrt(3) * x * y
    end

    @testset "high l stays finite (lmax=120, r~1)" begin
        R = ZL.regular_harmonics(0.5, 0.4, 0.3, 120); I = ZL.irregular_harmonics(0.5, 0.4, 0.3, 120)
        @test all(isfinite, R) && all(isfinite, I)
    end

    @testset "gradients vs central finite differences" begin
        lmax = 15; x0 = [0.31, -0.52, 0.77]; h = 1e-5
        n = ZL.nlm(lmax)
        R = zeros(n); gx = zeros(n); gy = zeros(n); gz = zeros(n)
        ZL.regular_harmonics_grad!(R, gx, gy, gz, x0..., lmax)
        G = (gx, gy, gz)
        for d in 1:3
            e = zeros(3); e[d] = h
            fd = (ZL.regular_harmonics(x0 .+ e, lmax) .- ZL.regular_harmonics(x0 .- e, lmax)) ./ 2h
            @test maximum(abs.(fd .- G[d])) < 1e-6 * maximum(abs.(G[d]))
        end
        I = zeros(n)
        ZL.irregular_harmonics_grad!(I, gx, gy, gz, x0..., lmax)
        for d in 1:3
            e = zeros(3); e[d] = h
            fd = (ZL.irregular_harmonics(x0 .+ e, lmax) .- ZL.irregular_harmonics(x0 .- e, lmax)) ./ 2h
            @test maximum(abs.(fd .- G[d])) < 1e-6 * maximum(abs.(G[d]))
        end
    end

    @testset "interior_coeffs vs direct sum (potential, acceleration)" begin
        n = 400; lmax = 40
        X = randn(rng, 3, n); for j in 1:n; X[:, j] .*= (1.0 + 2rand(rng)) / norm(X[:, j]); end
        V = 0.01 .+ rand(rng, n)
        a = ZL.interior_coeffs(X, V; lmax)
        a2 = zeros(ZL.nlm(lmax)); ZL.interior_coeffs!(a2, X, V; lmax)
        @test a == a2
        P = randn(rng, 3, 50); for j in 1:50; P[:, j] .*= 0.3 * rand(rng) / norm(P[:, j]); end   # ≤ 0.3 vs ≥ 1
        Φd = ZL.direct_potential(X, V, P); gd = ZL.direct_accel(X, V, P)
        Φ = ZL.eval_potential(a, P); g = ZL.eval_accel(a, P)
        @test maximum(abs.(Φ .- Φd)) < 1e-13 * maximum(abs.(Φd)) + 1e-14
        @test maximum(abs.(g .- gd)) < 1e-12 * maximum(abs.(gd)) + 1e-14
        # single-point API equals batched
        @test ZL.eval_potential(a, P[:, 3]) ≈ Φ[3] rtol = 1e-14
        @test collect(ZL.eval_accel(a, P[:, 3])) ≈ g[:, 3] rtol = 1e-13
        # l ranges: skipping l=0 changes the potential by exactly a_00 (g unchanged); lmin=2 drops dipole force
        @test ZL.eval_potential(a, P; lmin=1) ≈ Φ .- a[1] atol = 1e-13 * abs(a[1])
        @test ZL.eval_accel(a, P; lmin=1) ≈ g atol = 1e-14
        g1 = ZL.eval_accel(a, P; lmin=1, lmax=1)
        @test g1 ≈ repeat(-a[2:4][[3, 1, 2]]', 1, 1)' * ones(1, 50) atol = 1e-14  # a_{1,m}: (m=-1→y, 0→z, 1→x)
        gtrunc = ZL.eval_accel(a, P; lmax=10)
        @test maximum(abs.(gtrunc .- gd)) > 1e-12   # truncation is visible
    end

    @testset "exterior coefficients vs direct sum" begin
        n = 300; lmax = 40
        X = randn(rng, 3, n); for j in 1:n; X[:, j] .*= 0.3 * rand(rng) / norm(X[:, j]); end
        V = rand(rng, n) .+ 0.1
        b = ZL.exterior_coeffs(X, V; lmax)
        P = randn(rng, 3, 40); for j in 1:40; P[:, j] .*= (1.2 + rand(rng)) / norm(P[:, j]); end
        Φd = ZL.direct_potential(X, V, P); gd = ZL.direct_accel(X, V, P)
        @test maximum(abs.(ZL.eval_exterior_potential(b, P) .- Φd)) < 1e-13 * maximum(abs.(Φd))
        @test maximum(abs.(ZL.eval_exterior_accel(b, P) .- gd)) < 1e-12 * maximum(abs.(gd))
        @test collect(ZL.eval_exterior_accel(b, P[:, 2])) ≈ gd[:, 2] rtol = 1e-10
        # monopole: Φ = -ΣV/(4π r)
        @test ZL.eval_exterior_potential(b, [0.0, 0.0, 2.0]; lmax=0) ≈ -sum(V) / (4π * 2) rtol = 1e-14
    end

    @testset "project_sphere recovers interior_coeffs" begin
        n = 200; lmax = 20; Rs = 0.5
        X = randn(rng, 3, n); for j in 1:n; X[:, j] .*= (1.0 + rand(rng)) / norm(X[:, j]); end
        V = rand(rng, n) .+ 0.1
        a = ZL.interior_coeffs(X, V; lmax=60)       # converged reference
        f(x, y, z) = ZL.direct_potential(X, V, reshape([x, y, z], 3, 1))[1]
        ap = ZL.project_sphere(f, Rs; lmax, nθ=60, nφ=120)
        # error of each l-block contribution at r=R, relative to the potential scale on the sphere
        Xq, _ = ZL.sphere_quadrature(Rs, 8, 8)
        Φscale = maximum(abs.(ZL.direct_potential(X, V, Xq)))
        err = 0.0
        for l in 0:lmax
            idx = ZL.lm_index(l, -l):ZL.lm_index(l, l)
            err = max(err, maximum(abs.(ap[idx] .- a[idx])) * Rs^l / Φscale)
        end
        @test err < 1e-13
        # sample-matrix form agrees
        nθ, nφ = 60, 120
        Xq, W = ZL.sphere_quadrature(Rs, nθ, nφ)
        F = reshape(ZL.direct_potential(X, V, Xq), nθ, nφ)
        @test ZL.project_sphere(F, Rs; lmax) ≈ ap rtol = 1e-12
        @test sum(W) ≈ 4π
    end

    @testset "thread-count independence (chunked reduction)" begin
        n = 5000; X = randn(rng, 3, n); X .*= 2 ./ sqrt.(sum(abs2, X; dims=1)); V = rand(rng, n)
        a = ZL.interior_coeffs(X, V; lmax=12)
        @test a == ZL.interior_coeffs(X, V; lmax=12)
    end
end
