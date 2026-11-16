# test_dynframe.jl — ADR-0008 P14: the opt-in dynamic frame of the hybrid zoom (CPU, duck-typed state; the GPU/synthetic-zoom checks are in ZoomLPT/scripts/p14/test_dynframe_gpu.jl).
const BA = BlockAMR

@testset "P14 dynamic frame: KDK of the frame against the exact integral (EdS, constant external acceleration)" begin
    # EdS: E = a^-3/2.  kick = ∫da/(a²E) = 2(√a2 − √a1); drift = ∫da/(a³E) = 2(a1^-1/2 − a2^-1/2); k = 1.5 Ωm = 1.5
    kick(a1, a2) = 2 * (sqrt(a2) - sqrt(a1)); drift(a1, a2) = 2 * (a1^-0.5 - a2^-0.5); k = 1.5
    g = [3e-4, -1e-3, 2e-4]; p0 = [1e-3, 2e-3, -5e-4]; x0 = [0.0, 0.1, 0.0]; a0 = 0.005; a1 = 0.04
    exact_p = p0 .+ 3 .* g .* (sqrt(a1) - sqrt(a0))
    exact_x = x0 .+ p0 .* 2 .* (a0^-0.5 - a1^-0.5) .+ 3 .* g .* (log(a1 / a0) + 2 * sqrt(a0) * (a1^-0.5 - a0^-0.5))
    function run(n)
        d = BA.DynFrame(:gathered, copy(x0), copy(p0), copy(g), zeros(3))
        as = exp.(range(log(a0), log(a1); length = n + 1))
        for i in 1:n
            a, an = as[i], as[i+1]; am = sqrt(a * an)
            BA._dyn_kick_drift!(d, k * kick(a, am), drift(a, an))
            d.pd .+= k * kick(am, an) .* d.g          # second half kick with g(a_next) (constant here)
        end
        return d
    end
    e(n) = (d = run(n); (maximum(abs.(d.pd .- exact_p)) / maximum(abs.(exact_p)), maximum(abs.(d.xd .- exact_x)) / maximum(abs.(exact_x))))
    e1, e2 = e(20), e(40)
    @test e1[1] < 1e-12                                  # the kicks integrate g exactly
    @test e1[2] < 2e-3 && e2[2] < e1[2] / 3              # the drift is second order (error ratio ≈ 4)
end

@testset "P14 dynamic frame: external acceleration sources" begin
    N = 7
    mass = Float32[1, 2, 3, 4, 1, 2, 1]
    ax = Float32[1, 2, 3, 4, 5, 6, 7] .* 1f-3; ay = zeros(Float32, N) .+ 2f-3; az = Float32[-1, 1, -1, 1, -1, 1, -1] .* 1f-3
    alm = zeros(16); alm[2] = 0.3; alm[3] = -0.2; alm[4] = 0.1                 # a_{1,-1} (y), a_{1,0} (z), a_{1,1} (x)
    hz = (; spec = (; alm_at = D -> alm), L = 1.5, mass, ax, ay, az)
    d = BA.DynFrame(:gathered, zeros(3), zeros(3), zeros(3), zeros(3))
    g = BA._dyn_external_accel!(hz, d, 0.05)
    w = Float64.(mass) ./ sum(Float64, mass)
    @test g ≈ 1.5 .* [sum(w .* Float64.(ax)), sum(w .* Float64.(ay)), sum(w .* Float64.(az))] rtol = 1e-12
    d1 = BA.DynFrame(:l1, zeros(3), zeros(3), zeros(3), zeros(3))
    @test BA._dyn_external_accel!(hz, d1, 0.05) == [-0.1, -0.3, 0.2]            # g = −(a_{1,1}, a_{1,−1}, a_{1,0}) = −(x, y, z gradient of a_{11} x + a_{1,-1} y + a_{10} z)
    # the fictitious force is minus this: the mass-weighted mean of the corrected acceleration vanishes to Float32 roundoff
    ax2 = ax .- Float32(g[1] / 1.5); @test abs(sum(Float64.(ax2) .* Float64.(mass)) / sum(Float64, mass)) < 1e-9
end
