# test_tiers.jl — ADR-0008 P9 particle tiers: cube-averaged sub-point deposit/gather (softening of coarse tiers), mass conservation, contamination bookkeeping (CPU, duck-typed state).
const BA = BlockAMR
using Random

@testset "P9 tiers: cube-averaged deposit and gather" begin
    be = BA.backend(:cpu); N = 32
    # three particles: one fine (not softened), one coarse with block = 2.5 cells (ns = 3 -> 27 sub-points) and one with block 1.6 cells (ns = 2)
    px = Float32[0.50, 0.41, 0.62]; py = Float32[0.50, 0.48, 0.55]; pz = Float32[0.50, 0.52, 0.47]
    mass = Float32[1e-4, 8e-4, 8e-4]
    blk = [1.0, 2.5, 1.6] ./ N
    parts = (px = px, py = py, pz = pz)
    nsp = [1, 3, 2]
    groups = BA.TierGroup[]
    for ns in (3, 2)
        ids = findall(==(ns), nsp)
        c = ((0:ns-1) .+ 0.5) ./ ns .- 0.5
        ox = Float32[]; oy = Float32[]; oz = Float32[]
        for k in c, j in c, i in c; push!(ox, Float32(i)); push!(oy, Float32(j)); push!(oz, Float32(k)); end
        push!(groups, BA.TierGroup(Int32.(ids), ns, ox, oy, oz, (Float32.(blk[ids]), Float32.(mass[ids] ./ ns^3))))
    end
    mm = copy(mass); mm[2:3] .= 0
    tr = BA.ParticleTiers(Int8[0, 1, 1], blk .* N, true, groups, mm, 2, Dict(1 => 3))
    hz = (parts = parts, N = N, rho = zeros(Float32, N^3), rhoext = zeros(Float32, N^3), bad = zeros(Int32, 1))
    BA._tier_deposit!(hz, tr)
    @test hz.bad[1] == 0
    @test isapprox(sum(hz.rho) / Float32(N)^3, sum(mass); rtol = 1e-5)                    # mass conserved (density in rho-bar units: sum(rho)/N^3 = total code mass)
    # the cube deposit is wider than the point CIC: the peak cell density of particle 2 is lower
    pt = zeros(Float32, N^3); BA.deposit_topgrid!(pt, (px = px[2:2], py = py[2:2], pz = pz[2:2]), mass[2:2], N, zeros(Int32, 1))
    own = zeros(Float32, N^3); BA.deposit_topgrid!(own, (px = px[[2]], py = py[[2]], pz = pz[[2]]), Float32[0], N, zeros(Int32, 1))
    cube = zeros(Float32, N^3)
    sp, ms = BA._group_points(hz, groups[1]); BA.deposit_topgrid!(cube, sp, ms, N, zeros(Int32, 1))
    @test maximum(cube) < 0.7 * maximum(pt) && isapprox(sum(cube), sum(pt); rtol = 1e-5)
    # sub-points are symmetric about the particle (mean offset zero) and span the block
    @test abs(sum(sp.px) / length(sp.px) - px[2]) < 1e-6
    @test isapprox(maximum(sp.px) - minimum(sp.px), blk[2] * (3 - 1) / 3; rtol = 1e-4)
    # gather: for a LINEAR acceleration field (quadratic potential, exact FD4 gradient) the cube average equals the point value
    h = 1 / N
    phi = Float32[-0.5 * (((i + 0.5) * h - 0.5)^2 + 2 * ((j + 0.5) * h - 0.5)^2 + 3 * ((k + 0.5) * h - 0.5)^2) for i in 0:N-1, j in 0:N-1, k in 0:N-1]   # g = (x-.5, 2(y-.5), 3(z-.5))
    hz2 = merge(hz, (φ = vec(phi), gradient = :fd4, g1 = zeros(Float32, N^3), g2 = zeros(Float32, N^3), g3 = zeros(Float32, N^3),
                     ax = zeros(Float32, 3), ay = zeros(Float32, 3), az = zeros(Float32, 3), hier = nothing, amr_levels = 0))
    BA._tier_gather!(hz2, tr, false)
    @test isapprox(hz2.ax[2], px[2] - 0.5f0; atol = 2e-4) && isapprox(hz2.ay[2], 2 * (py[2] - 0.5f0); atol = 4e-4) && isapprox(hz2.az[3], 3 * (pz[3] - 0.5f0); atol = 6e-4)
    @test hz2.ax[1] == 0 && hz2.ax[2] != 0           # the fine particle is untouched by the group gather
end

@testset "P9b lattice hole: cancels the psi = 0 deposit exactly (CPU, duck-typed)" begin
    N = 32; n = 200
    rng = Random.Xoshiro(3)
    q = (px = 0.3f0 .+ 0.4f0 .* rand(rng, Float32, n), py = 0.3f0 .+ 0.4f0 .* rand(rng, Float32, n), pz = 0.3f0 .+ 0.4f0 .* rand(rng, Float32, n))
    m = fill(1f-3, n)
    lat = BA.LatticeHole(q, nothing, zeros(Float32, N^3), zeros(Float32, N^3), zeros(Float32, N^3), false)
    hz = (N = N, L = 1.0, mass = m, bad = zeros(Int32, 1))
    BA._lattice_hole!(hz, lat, nothing, 0.0, (0.5, 0.5, 0.5))      # off = c_b L = L/2 (table frame: the image is the frozen lattice)
    rho = zeros(Float32, N^3); BA.deposit_topgrid!(rho, q, m, N, zeros(Int32, 1))
    @test maximum(abs.(lat.buf .+ rho)) == 0 && sum(lat.buf) < 0
    # with softened tiers the hole uses the same sub-points
    groups = BA.TierGroup[]
    c = ((0:1) .+ 0.5) ./ 2 .- 0.5; ox = Float32[]; oy = Float32[]; oz = Float32[]
    for k in c, j in c, i in c; push!(ox, Float32(i)); push!(oy, Float32(j)); push!(oz, Float32(k)); end
    push!(groups, BA.TierGroup(Int32.(1:50), 2, ox, oy, oz, (fill(2.0f0 / N, 50), m[1:50] ./ 8)))
    mm = copy(m); mm[1:50] .= 0
    tr = BA.ParticleTiers(zeros(Int8, n), fill(1.0 / N, n), true, groups, mm, 50, Dict(1 => 2))
    BA._lattice_hole!(hz, lat, tr, 0.0, (0.5, 0.5, 0.5))
    h2 = (parts = q, N = N, rho = zeros(Float32, N^3), rhoext = zeros(Float32, N^3), bad = zeros(Int32, 1))
    BA._tier_deposit!(h2, tr)
    @test maximum(abs.(lat.buf .+ h2.rho)) < 1f-6
end

@testset "P9c refined union radius (validity of Phi_ext on refined levels)" begin
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = :cpu)
    lev0 = init_base_level!(hier)
    p0 = lev0.byorigin[(UInt128(0), UInt128(0), UInt128(0))]
    add_block!(hier, 1, p0, (0, 0, 0))                    # level-1 block [0,16)^3 level-1 cells = box [0, 0.25)^3
    R = BA.refined_union_radius(hier, (0.125, 0.125, 0.125))
    @test isapprox(R, sqrt(3) * 0.125; rtol = 1e-12)
    add_block!(hier, 1, p0, (8, 0, 0))                    # + [0.25,0.5) x [0,0.25)^2
    @test isapprox(BA.refined_union_radius(hier, (0.125, 0.125, 0.125)), sqrt(0.375^2 + 2 * 0.125^2); rtol = 1e-12)
end

@testset "P9c allow_invalid_ext flag registry" begin
    @test isempty(BA._ALLOW_BAD_EXT) || all(values(BA._ALLOW_BAD_EXT))
end

@testset "P11 compensated drift: sub-ulp increments are not lost" begin
    be = BA.backend(:cpu)
    n = 4; hier = (be = be, box = 1.0)
    px0 = Float32[0.5, 0.5, 0.5, 0.5]
    inc = 3.0e-9                      # 0.05 ulp of a Float32 near 0.5
    nsteps = 2000
    plain = (px = copy(px0), py = copy(px0), pz = copy(px0), vx = fill(Float32(inc), n), vy = fill(Float32(inc), n), vz = fill(Float32(inc), n))
    comp = (px = copy(px0), py = copy(px0), pz = copy(px0), cx = zeros(Float32, n), cy = zeros(Float32, n), cz = zeros(Float32, n),
            vx = fill(Float32(inc), n), vy = fill(Float32(inc), n), vz = fill(Float32(inc), n))
    for _ in 1:nsteps
        BA.particles_drift!(hier, plain, 1.0)
        BA.particles_drift!(hier, comp, 1.0)
    end
    exact = nsteps * Float64(Float32(inc))
    @test plain.px[1] == 0.5f0                                              # the uncompensated drift stalls (the bug this fixes)
    @test abs((Float64(comp.px[1]) + Float64(comp.cx[1])) - 0.5 - exact) < 1e-9 * 0.01 + 1e-12   # compensated: accurate to far below an ulp
end

@testset "P11 zero-mean acceleration helper" begin
    ax = Float32[1, 2, 3, 4]; ay = Float32[0, 0, 1, 1]; az = zeros(Float32, 4); m = Float32[1, 1, 2, 4]
    BA._zero_mean_accel!(ax, ay, az, m)
    @test abs(sum(Float64.(ax) .* m)) < 1e-5 && abs(sum(Float64.(ay) .* m)) < 1e-5
end
