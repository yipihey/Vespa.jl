# P6a target-selection unit tests (CPU, seconds):  julia --project=lib/ZoomLPT/test lib/ZoomLPT/scripts/p6a/target_tests.jl
using Test, Random, LinearAlgebra
include(joinpath(@__DIR__, "target_select.jl"))
@testset "target selection" begin
    Random.seed!(1)
    # stage-k sub-target: a clump of 200 points on a 40^3 lattice; mass, count and Lagrangian centre recovered
    s = 0.05; X = hcat(collect.(vec([(i, j, k) .* s for i in 1:40, j in 1:40, k in 1:40]))...)
    X = hcat(X, 0.9 .+ 0.02 .* randn(3, 200)); Q = copy(X)
    r = select_subtarget(X, Q, 1e7; mass_bin = (1e8, 1e12), spacing = s)
    @test r.n_halos == 1 && 80 < r.npart <= 200 && norm(r.qc_rel .- 0.9) < 0.01 && r.mass == 1e7 * r.npart
    @test_throws ErrorException select_subtarget(X, Q, 1e7; mass_bin = (1e12, 1e13), spacing = s)
    # catalogue choice: three halos, the middle-mass one far from everything is the most isolated, the heaviest the most massive
    L = 100.0
    cat = (; mass = [5e11, 3e11, 2e11, 1e10], xeul = [10.0 12.0 60.0 70.0; 10.0 10.0 60.0 70.0; 10.0 10.0 60.0 70.0], L, m_p = 5e9, N = 256)
    a = choose_halo(cat, 0.3099; mass_bin = (1.5e11, 6e11), pick = :most_massive); b = choose_halo(cat, 0.3099; mass_bin = (1.5e11, 6e11), pick = :most_isolated)
    @test a.index == 1 && b.index == 3 && b.d_iso_R > a.d_iso_R
    @test_throws ErrorException choose_halo(cat, 0.3099; mass_bin = (1e13, 1e14))
    # periodic centre across the box edge
    @test periodic_centre([99.0 1.0; 5.0 5.0; 5.0 5.0], 100.0)[1] ≈ 0.0 atol = 1e-12
end
