# julia lib/ZoomLPT/scripts/gas/test_jeans_limiter.jl
using Test
include(joinpath(@__DIR__, "jeans_limiter.jl"))
@testset "Jeans-unstable free-fall limiter" begin
    # c9d-like sheet: 590 Msun above 1e3 cm^-3 at 670 K, 64 Msun above 4e4: far below M_J (several 1e3 Msun) -> stable, no limit
    nH = vcat(fill(1.2e3, 1000), fill(1e4, 100), fill(1e5, 10)); T = fill(700.0, length(nH)); m = vcat(fill(0.4, 1000), fill(0.1, 100), fill(0.05, 10))
    @test sum(m) < jeans_mass_msun(1e3, 700)
    @test jeans_unstable_contour(nH, T, m)[1] == 0.0
    @test jeans_dlna_limit(0.0, 2e-3) == Inf
    # a massive cold clump (1e4 Msun in n ~ 1e4 at 200 K, M_J(1e4,200 K) ~ 4e2) -> unstable; densest cell 1e7 (small mass above it, stable) must NOT set rho_ff
    nH2 = vcat(fill(1e4, 100), fill(1e7, 5)); T2 = fill(200.0, 105); m2 = vcat(fill(100.0, 100), fill(1e-3, 5))
    nff, Mab, MJ, Tw = jeans_unstable_contour(nH2, T2, m2)
    @test 5e3 < nff <= 1e4 && Mab >= MJ
    @test jeans_dlna_limit(nff, 2e-3) > jeans_dlna_limit(1e7, 2e-3)           # weaker limit than the old densest-cell rule
    @test jeans_dlna_limit(1e12, 1e-3; dlna_min = 1e-6) == 1e-6
    # M_J scaling: M_J ~ T^1.5 n^-0.5
    @test jeans_mass_msun(1e4, 800) / jeans_mass_msun(1e4, 200) ≈ 8 rtol = 1e-12
    @test jeans_mass_msun(1e2, 300) / jeans_mass_msun(1e4, 300) ≈ 10 rtol = 1e-12
    # mfac scales the criterion
    @test jeans_unstable_contour(nH, T, m; mfac = 100.0)[1] > 0
end
