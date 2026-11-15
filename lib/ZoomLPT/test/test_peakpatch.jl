# P13a: LPT peak-patch finder (CPU path; the GPU kernels are checked against it in scripts/p13a/gpu_check.jl)
using Test, ZoomLPT, LinearAlgebra, Random, FFTW, StreamFFT
const PP = ZoomLPT.PeakPatch

@testset "peakpatch (P13a)" begin
    @testset "StreamFFT top-hat window" begin
        Random.seed!(1); N = 16; A = randn(N, N, N); L = 3.0; h = L / N; R = 0.7
        e = StreamFFT.Engine(Float64; path=:cpu); out = zeros(N, N, N)
        spectral_apply!(e, A, [StreamFFT.Out(out; mult=StreamFFT.Mult(:id; win=R))]; h)
        F = fft(A); ref = zeros(N, N, N)
        q = [(i <= N ÷ 2 ? i : i - N) / N for i in 0:N-1]
        W(x) = x < 1e-3 ? 1.0 : 3 * (sin(x) - x * cos(x)) / x^3
        G = [F[i, j, k] * W(2π * sqrt(q[i]^2 + q[j]^2 + q[k]^2) * R / h) for i in 1:N, j in 1:N, k in 1:N]
        @test maximum(abs, out .- real(ifft(G))) < 1e-10
    end
    @testset "growth" begin
        g = PP.GrowthTable(0.3; n = 80)
        @test PP.growth_at(g, 0.0) ≈ 1 atol = 1e-12
        @test PP.growth_at(g, 20.0) ≈ ZoomLPT.growth_D(1 / 21; Ωm = 0.3) rtol = 2e-3
        @test PP.z_of_D(g, PP.growth_at(g, 7.3)) ≈ 7.3 rtol = 1e-6
        bg = ZoomLPT.LinBackground(; Ωc = 0.26, Ωb = 0.05, Ωr = 8.5e-5, amin = 1e-4)
        g2 = PP.GrowthTable(bg); @test PP.growth_at(g2, 30.0) < PP.growth_at(g2, 20.0) < 0.1
    end
    @testset "ellipsoid collapse" begin
        s = PP.ellipsoid_collapse(1.0, 1.0)
        @test 3s ≈ 1.60 atol = 0.02                                   # exact sphere at x = 0.178: delta_lin = 1.60 (cycloid), not 1.686
        c = PP.DELTA_SC / (3s)
        # Zel'dovich limit: the sheet-like case collapses much earlier in delta_lin at fixed l1; elongation lowers D_c l1 monotonically
        @test PP.ellipsoid_collapse(1.0, 1.0) < PP.ellipsoid_collapse(0.5, 0.5) < PP.ellipsoid_collapse(0.0, 0.0)
        @test PP.ellipsoid_collapse(0.5, -0.9) == Inf
        # BM/SMT fit cross-check along p = 0 (r2 = (1 + r3)/2): within 8 %
        for r3 in (0.0, 0.3)
            d0 = 1 + (1 + r3) / 2 + r3; e = (1 - r3) / (2d0)
            @test c * d0 * PP.ellipsoid_collapse((1 + r3) / 2, r3) ≈ PP.ec_fit(e, 0.0) rtol = 0.08
        end
        @test PP.smt_barrier(1e-6) ≈ sqrt(0.707) * PP.DELTA_SC atol = 1e-3
    end
    @testset "eigenvalues, h" begin
        Random.seed!(2); for _ in 1:20
            A = randn(3, 3); A = A + A'; e = sort(eigvals(Symmetric(A)); rev = true)
            @test collect(PP.eig3sym(A[1, 1], A[2, 2], A[3, 3], A[1, 2], A[1, 3], A[2, 3])) ≈ e atol = 1e-10
        end
        tab = PP.collapse_table(n = 9)
        @test PP.collapse_h(tab.lg, tab.n, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0) ≈ 1 / (PP.DELTA_SC / 3) rtol = 1e-4   # sphere: D_c = delta_sc / (3 l)
        @test PP.collapse_h(tab.lg, tab.n, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0) == 0
    end
    @testset "isolated Gaussian peak: one patch, centre, z_c, ladder, infall region" begin
        N = 48; L = 24.0; hh = L / N; c0 = (L / 2, L / 2, L / 2); σg = 1.8
        δ = [begin
                 x = (i - 0.5) * hh - c0[1]; y = (j - 0.5) * hh - c0[2]; z = (k - 0.5) * hh - c0[3]
                 8.0 * exp(-(x^2 + y^2 + z^2) / (2σg^2))
             end for i in 1:N, j in 1:N, k in 1:N]
        δ .-= sum(δ) / length(δ)
        g = PP.GrowthTable(0.3; n = 80); tab = PP.collapse_table(n = 11)
        radii = PP.ladder(1.0, 6.0; per_decade = 20)
        scan = PP.scan_peaks(δ, L, radii; growth = g, zmin = 0.0, table = tab)
        @test all(scan.sigma .> 0) && issorted(scan.sigma; rev = true)
        pat = PP.find_patches(scan, 0.0; growth = g, Ωm = 0.3, pyr = PP.sphere_pyramid(δ))
        @test length(pat) >= 1
        j = argmax(pat.R)
        @test norm(pat.q[:, j] .- collect(c0)) < 2hh
        @test pat.zc[j] >= 0 && isfinite(pat.zc[j])
        @test pat.lam[1, j] ≈ pat.lam[2, j] rtol = 0.2                  # round peak
        @test pat.M[j] ≈ PP.RHO_CRIT * 0.3 * 4π / 3 * pat.R[j]^3
        @test pat.isolated[j] && isnan(pat.env20[j])
        # collapse by z_c at R_p: D(z_c) delta_R ~ delta_ec of the sphere to the ladder step
        @test PP.growth_at(g, pat.zc[j]) * pat.delta[j] ≈ PP.DELTA_SC rtol = 0.12
        pr = PP.predict_infall(δ, L, pat.q[:, j], pat.R[j], 0.0; growth = g, order = 2, coarsen = 0)
        @test pr.nsel > 0 && norm(sum(pr.qrel; dims = 2) ./ pr.nsel) < 0.5 * pat.R[j]
    end
end
