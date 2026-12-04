# CPU check: core_dev.jl == the original host code, bit for bit.  julia test_core_dev.jl
include(joinpath(@__DIR__, "core_dev.jl")); using Random, Test
Random.seed!(7)
for n in (100_001, 100_000, 7)
    px = 0.5f0 .+ 0.01f0 .* randn(Float32, n); py = 0.5f0 .+ 0.01f0 .* randn(Float32, n); pz = 0.5f0 .+ 0.01f0 .* randn(Float32, n)
    n > 1000 && (px[1:50] .= px[51])   # ties
    a = core_state_dev(px, py, pz, 0.7, 1.3); b = core_state_ref(px, py, pz, 0.7, 1.3)
    @test a == b
    n > 1000 || continue
    vel = ntuple(_ -> randn(Float32, n), 3)
    for (c0, rad0, HF_R) in (((0.5, 0.5, 0.5), 0.05, 0.004), ((0.505, 0.49, 0.5), 0.05, 0.002), ((0.9, 0.9, 0.9), 0.05, 0.002))
        r1 = dm_core_vel_dev(px, py, pz, d -> vel[d], c0, rad0, HF_R); r2 = dm_core_vel_ref(px, py, pz, vel, c0, rad0, HF_R)
        @test r1 == r2; r1 === nothing && println("  (nothing case ok)")
    end
    c = (0.5, 0.5, 0.5); xs, ys, zs, idx = core_subset(px, py, pz, c, 0.02)
    mex = ((Float64.(px) .- 0.5) .^ 2 .+ (Float64.(py) .- 0.5) .^ 2 .+ (Float64.(pz) .- 0.5) .^ 2) .< 0.02^2
    @test mex == (let m = falses(n); m[idx] .= ((xs .- 0.5) .^ 2 .+ (ys .- 0.5) .^ 2 .+ (zs .- 0.5) .^ 2) .< 0.02^2; m end)
end
println("TEST core_dev OK")
