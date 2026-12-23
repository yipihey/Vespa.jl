# test_cfl_limit.jl — the unsplit RK2 + piecewise-linear scheme in 3D: the step is cfl·dx/(max|v_d|+c_s), so gas at rest has Courant numbers adding to 3·cfl; stable only for
# cfl <= 1/3.  Grid noise in a uniform gas must decay at 0.33 and grow at 0.4 (forced step, past the guard), and the guard must reject cfl > 1/3 for :rk2 only.
@isdefined(_ev_hier) || include(joinpath(@__DIR__, "fixtures_evolve.jl"))
function _cfl_noise(cfl; N = 16, nstep = 200, amp = 1e-3)
    γ = 5 / 3; h = _ev_hier(N, 8; gamma = γ, cfl = 0.3, patch = false)
    u = (i, j, k, q) -> (x = sin(12.9898i + 78.233j + 37.719k + 4.581q) * 43758.5453; 2 * (x - floor(x)) - 1)       # deterministic white noise
    set_ic!(h, 0, x -> (g = floor.(Int, collect(x) .* N); e = [amp * u(g..., q) for q in 1:5]; (1 + e[1], e[2], e[3], e[4], (1 + e[5]) / γ)))
    dev() = (c = _ev_cells(h); m = sum(c.ρ) / length(c.ρ); sqrt(sum((c.ρ .- m) .^ 2) / length(c.ρ)))
    s0 = dev(); for _ in 1:nstep; advance_level_w!(h, 0, Float32(cfl)); end
    return dev() / s0
end
@testset "RK2 CFL limit in 3D: noise decays at 0.33, grows at 0.4; the guard" begin
    a = _cfl_noise(0.33); b = _cfl_noise(0.4)
    @info "CFL limit: std(rho) after 200 steps / initial" cfl_033 = a cfl_040 = b
    @test a < 1.5
    @test !(b < 10)                                      # (NaN counts as growth)
    mk(; kw...) = AMRHierarchy(; nbase = (16, 16, 16), B = 8, ng = 2, backend = :cpu, T = Float32, nsp = 0, kw...)
    @test_throws ErrorException mk(; cfl = 0.4, scheme = :rk2)
    @test mk(; cfl = 0.4, scheme = :ctu).cfl == 0.4
    h = mk(); @test h.cfl == 0.3
    @test_throws ErrorException BlockAMR.set_evolve!(h; cfl = 0.4)
    BlockAMR.clear_evolve!()
end
