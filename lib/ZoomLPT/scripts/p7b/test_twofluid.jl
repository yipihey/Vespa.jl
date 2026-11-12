# Unit tests for ZoomLPT.TwoFluid (run: julia --project=lib/ZoomLPT/scripts lib/ZoomLPT/scripts/p7b/test_twofluid.jl)
using Test, ZoomLPT, Statistics
const TF = ZoomLPT.TwoFluid
@testset "linear_velocity_history: plane wave" begin
    n = 32; L = 64.0; h = L / n; kk = 2π / L * 2
    G = [0.01 * cos(kk * (i - 0.5) * h) for i in 1:n, j in 1:n, l in 1:n]             # cell-centred G_c = A cos(k x)
    k = exp.(range(log(1e-3), log(10), length=40)); nz = 2
    tc = repeat(reshape(k, 1, :) .^ 0, nz, 1); tb = 0.5 .* tc; tg = 2.0 .* tc          # constant-in-k transfers: species ratios 1, 0.5, 2
    tc[2, :] .*= 3.0; tb[2, :] .*= 3.0; tg[2, :] .*= 3.0
    tab = TF.ClassTables([1000.0, 500.0], k, tc, tb, tg, tc, tb, tg, 0.7, 2e-9, 0.96, 0.05)
    xt = [10.3, 5.0, 7.0]
    out = TF.linear_velocity_history(G, L, xt, tab, 1)
    vx = TF.CLIGHT_KMS / 0.7 * (-0.01 / kk) * sin(kk * xt[1])
    @test out.v_c[1, 1] ≈ vx rtol = 1e-10
    @test abs(out.v_c[2, 1]) < 1e-12 && abs(out.v_c[3, 1]) < 1e-12
    @test isapprox(out.v_b[1, 1], 0.5vx; rtol=1e-10) && isapprox(out.v_g[1, 1], 2vx; rtol=1e-10)
    @test out.v_c[1, 2] ≈ 3vx rtol = 1e-10
end
@testset "vgamma_of_a" begin
    a = [1 / 1001, 1 / 501]; vg = [1.0 3.0; 0.0 0.0; 0.0 0.0]; vc = zeros(3, 2)
    ics = TF.TwoFluidICs(1000.0, a[1], (;), (;), (;), (;), (;), (; z=[1000.0, 500.0], a, v_g=vg, v_c=vc, v_b=vc), (;), Dict{String,Any}())
    @test TF.vgamma_of_a(ics, (a[1] + a[2]) / 2)[1] ≈ 2.0
    @test_throws ErrorException TF.vgamma_of_a(ics, 0.5)
end
