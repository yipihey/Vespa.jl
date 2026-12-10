# test_depint.jl — BAM_DEPINT Int64 fixed-point deposits: bit-reproducible under particle reordering, vs a Float64 reference.
using Random
for BE in BACKENDS
@testset "Int64 fixed-point dm deposit: order independent [$BE]" begin
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE)
    lev0 = init_base_level!(hier)
    p0 = lev0.byorigin[(UInt128(0), UInt128(0), UInt128(0))]
    add_block!(hier, 1, p0, (0, 0, 0)); add_block!(hier, 1, p0, (8, 0, 0))
    build_level_tables!(hier, 0); build_level_tables!(hier, 1)
    be = hier.be
    rng = MersenneTwister(7); n = 20000
    # clustered: many particles per cell so the Float32 sums are order dependent; straddling the c1|c2 face too
    xs = Float32.(clamp.(0.25 .* rand(rng, n) .^ 2 .+ 0.02, 0.01, 0.48)); ys = Float32.(0.02 .+ 0.2 .* rand(rng, n)); zs = Float32.(0.02 .+ 0.2 .* rand(rng, n))
    ms = Float32.(1e-6 .* (0.5 .+ rand(rng, n)))
    mk(ord) = (px = to_device(be, xs[ord], Float32), py = to_device(be, ys[ord], Float32), pz = to_device(be, zs[ord], Float32),
               vx = to_device(be, zeros(Float32, n), Float32), vy = to_device(be, zeros(Float32, n), Float32), vz = to_device(be, zeros(Float32, n), Float32))
    id = collect(1:n); sh = shuffle(MersenneTwister(1), id)
    for variant in (:scalar, :multimass, :spread)
        variant === :spread && (ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0; ms[1:300] .*= 4.0f4)      # adaptive top-hat cloud for the heavy particles
        outs = map((id, sh)) do ord
            deposit_particles_level!(hier, 1, mk(ord); mass_code = variant === :scalar ? 1.0e-6 : to_device(be, ms[ord], Float32))
            copy(Array(hier.levels[2].dm))
        end
        BlockAMR.dm_depint_check()
        @test outs[1] == outs[2]                                   # bit-identical under particle reordering
        @test any(!iszero, outs[1])
        variant === :spread && (delete!(ENV, "BAM_PSPREAD"); BlockAMR._RHODM[] = 0.0; continue)      # no CIC reference for the top-hat cloud
        # Float64 reference (active cells of the two blocks)
        lev1 = hier.levels[2]; dx1 = BlockAMR.level_dx(hier, 1)
        ref = Dict{NTuple{3,Int},Float64}()
        for p in 1:n
            g = (xs[p], ys[p], zs[p]) .* 64 .- 0.5; i0 = floor.(Int, g); f = g .- i0
            m = variant === :scalar ? 1.0e-6 : Float64(ms[p])
            for c3 in 0:1, c2 in 0:1, c1 in 0:1
                w = (c1 == 0 ? 1 - f[1] : f[1]) * (c2 == 0 ? 1 - f[2] : f[2]) * (c3 == 0 ? 1 - f[3] : f[3])
                key = (i0[1] + c1, i0[2] + c2, i0[3] + c3); ref[key] = get(ref, key, 0.0) + m / dx1^3 * w
            end
        end
        worst = 0.0; vmax = 0.0
        for s in lev1.live
            mt = lev1.meta[s]; base = (Int(s) - 1) * lev1.stride
            for k in 1:16, j in 1:16, i in 1:16
                gc = (Int(mt.origin[1]) + i - 1, Int(mt.origin[2]) + j - 1, Int(mt.origin[3]) + k - 1)
                v = Float64(outs[1][base + ((lev1.ng+k-1)*lev1.nd + (lev1.ng+j-1))*lev1.nd + (lev1.ng+i-1) + 1])
                r = get(ref, gc, 0.0); worst = max(worst, abs(v - r) / max(abs(r), 1e-3)); vmax = max(vmax, r)
            end
        end
        @test worst < 2e-6                                          # ≤ a few Float32 ulps (6e-8) incl. the 1.2e-10 absolute quantum on tiny cells
    end
end
end

for BE in BACKENDS
@testset "Int64 fixed-point top-grid deposit (TOPDEP64 partial grids): order independent, vs Float64 [$BE]" begin
    be = BlockAMR.backend(BE); N = 32; n = 60000
    rng = MersenneTwister(11)
    xs = Float32.(0.3 .+ 0.1 .* rand(rng, n)); ys = Float32.(0.3 .+ 0.1 .* rand(rng, n)); zs = Float32.(0.3 .+ 0.1 .* rand(rng, n))
    ms = Float32.(1e-6 .* (0.5 .+ rand(rng, n)))
    mk(ord) = (px = to_device(be, xs[ord], Float32), py = to_device(be, ys[ord], Float32), pz = to_device(be, zs[ord], Float32))
    id = collect(1:n); sh = shuffle(MersenneTwister(2), id)
    old = BlockAMR.TOPDEP64_CHUNK[]; BlockAMR.TOPDEP64_CHUNK[] = 10000
    try
        bad = device_zeros(be, Int32, (1,))
        outs = map((id, sh)) do ord
            rho = device_zeros(be, Float32, (N^3,))
            BlockAMR.deposit_topgrid!(rho, mk(ord), to_device(be, ms[ord], Float32), N, bad; top64 = true)
            copy(Array(rho))
        end
        @test outs[1] == outs[2]
        # a CHUNK is a range of the global index, so a shuffled order changes the chunk membership: compare the Float64 reference
        ref = zeros(Float64, N^3)
        for p in 1:n
            g = (xs[p], ys[p], zs[p]) .* N .- 0.5; i0 = floor.(Int, g); f = g .- i0
            for c3 in 0:1, c2 in 0:1, c1 in 0:1
                w = (c1 == 0 ? 1 - f[1] : f[1]) * (c2 == 0 ? 1 - f[2] : f[2]) * (c3 == 0 ? 1 - f[3] : f[3])
                ref[(i0[1]+c1) + N * ((i0[2]+c2) + N * (i0[3]+c3)) + 1] += Float64(ms[p]) * N^3 * w
            end
        end
        @test maximum(abs.(Float64.(outs[1]) .- ref) ./ max.(abs.(ref), 1e-3)) < 2e-6
        @test sum(Float64.(outs[1])) ≈ sum(ref) rtol = 1e-6
    finally
        BlockAMR.TOPDEP64_CHUNK[] = old
    end
end
end
