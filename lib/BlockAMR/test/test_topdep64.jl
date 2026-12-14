# P18 (ADR-0008): the Float64-accumulated top-grid deposit (TOPDEP64) vs the plain Float32-atomic deposit, against a Float64 reference
# that sums the same Float32 CIC weights.  A dense clump (~1e6 particles in a few cells, as the level-28 tier-0 region on the top grid).
using Test, BlockAMR, KernelAbstractions, Random
const BA = BlockAMR
# serial Float64 reference accumulator for the CIC weights (production _dadd! has Float32 / Int64-fixed-point targets only)
BA._dadd!(dm::AbstractArray{Float64}, idx, x::Float32, S::Float32) = (dm[idx] += Float64(x); nothing)
@testset "TOPDEP64: Float64-accumulated top-grid deposit" begin
    rng = MersenneTwister(18); N = 16; n = 1_500_000
    px = Float32.(0.5 .+ 0.04 .* (rand(rng, n) .- 0.5)); py = Float32.(0.5 .+ 0.04 .* (rand(rng, n) .- 0.5)); pz = Float32.(0.5 .+ 0.04 .* (rand(rng, n) .- 0.5))
    m = Float32.((1 .+ 0.3 .* rand(rng, n)) ./ n ./ N^3)
    parts = (px = px, py = py, pz = pz)
    # reference: the kernel's Float32 weights summed in Float64 (serial)
    ref = zeros(Float64, N^3); badr = zeros(Int32, 1)
    for p in 1:n; BA._cic_add!(ref, px[p], py[p], pz[p], m[p] * Float32(N)^3, Int32(N), badr); end
    M = sum(ref)
    old = BA.TOPDEP64[]; oldc = BA.TOPDEP64_CHUNK[]
    # BAM_DEPINT (default on) deposits Int64 fixed point round(m*w*S); the production S = 2^33 is matched to δ_rms ~ 1 cell densities, but here a term is ~1e-6, so
    # the fixed-point quantum (not the Float64 accumulation) would dominate the mass error: use a finer scale for this unit-mass fixture (|ρ| << 2^62/S still holds)
    oldS = get(ENV, "BAM_DEPINT_LOG2", nothing); ENV["BAM_DEPINT_LOG2"] = "46"
    try
        BA.TOPDEP64[] = false; rho32 = zeros(Float32, N^3); bad = zeros(Int32, 1)
        BA.deposit_topgrid!(rho32, parts, m, N, bad)
        e32 = abs(sum(Float64, rho32) / M - 1); c32 = maximum(abs.(rho32 .- ref)) / maximum(ref)
        BA.TOPDEP64[] = true; BA.TOPDEP64_CHUNK[] = 1 << 14; rho64 = zeros(Float32, N^3)
        BA.deposit_topgrid!(rho64, parts, m, N, bad)
        e64 = abs(sum(Float64, rho64) / M - 1); c64 = maximum(abs.(rho64 .- ref)) / maximum(ref)
        @info "TOPDEP64 test" e32 e64 c32 c64
        @test bad[1] == 0 && badr[1] == 0
        @test e64 < 1e-7                      # total mass at the Float32 rounding of the cells
        @test c64 < 3e-6                      # per cell: the rounding of one chunk's Float32 partial sum (~1e4 terms per cell here)
        @test c64 < c32 / 10                  # the plain deposit's per-cell accumulated rounding is far larger
        # chunk size independence (all chunks give the reference to Float32 rounding)
        BA.TOPDEP64_CHUNK[] = n; rho64b = zeros(Float32, N^3); BA.deposit_topgrid!(rho64b, parts, m, N, bad)
        @test maximum(abs.(rho64b .- ref)) / maximum(ref) < 1e-4
        BA.TOPDEP64_CHUNK[] = 1 << 10; rho64c = zeros(Float32, N^3); BA.deposit_topgrid!(rho64c, parts, m, N, bad)
        @test maximum(abs.(rho64c .- ref)) / maximum(ref) < 1e-6
    finally
        BA.TOPDEP64[] = old; BA.TOPDEP64_CHUNK[] = oldc
        oldS === nothing ? delete!(ENV, "BAM_DEPINT_LOG2") : (ENV["BAM_DEPINT_LOG2"] = oldS)
    end
end

# diag28 §7: every top-grid deposit that enters the Poisson source (main, softened sub-points non-streamed + streamed, lattice-hole image) is
# Float64-accumulated: total deposited mass = particle mass sum with many particles per cell.
# Tolerance: the final per-cell rounding of the Float64 accumulator to Float32 (13824 cells, half-ulp 6e-8 each, random sign) sums to
# sigma ~ 3e-10 of the total, and the Float32 partial-grid atomics (order-dependent) move cells across rounding boundaries run to run.
# Measured over 40 repeated 8-thread CPU runs of this exact deposit: mean 1.7e-10, sigma ~ 5e-10, extremes -5.8e-10 / +1.14e-9
# (so the old 1e-9 gate was ~2 sigma and flaked).  Gate = 5e-9 (~10 sigma; still 20x below the plain Float32 deposit's drift ~1e-7..1e-6).
const _TD64_TOL = 5e-9
@testset "TOPDEP64: all deposit paths conserve mass (many per cell)" begin
    rng = MersenneTwister(28); N = 24; n = 3_000_000; ns3 = 8
    px = Float32.(0.2 .+ 0.6 .* rand(rng, n)); py = Float32.(0.2 .+ 0.6 .* rand(rng, n)); pz = Float32.(0.2 .+ 0.6 .* rand(rng, n))
    m = Float32.((1 .+ 0.3 .* rand(rng, n)) ./ n)
    Mref = sum(Float64, m); be = KernelAbstractions.CPU()
    old = BA.TOPDEP64[]; oldc = BA.TOPDEP64_CHUNK[]
    oldS = get(ENV, "BAM_DEPINT_LOG2", nothing); ENV["BAM_DEPINT_LOG2"] = "46"     # fixed-point quantum finer than the ~3e-7 terms of this fixture (see above)
    try
        BA.TOPDEP64[] = true; BA.TOPDEP64_CHUNK[] = 1 << 16
        # (1) deposit_topgrid! (main particles, sub-points in _tier_deposit!, lattice-hole tmp: same call, default top64)
        rho = zeros(Float32, N^3); bad = zeros(Int32, 1)
        BA.deposit_topgrid!(rho, (px = px, py = py, pz = pz), m, N, bad)
        @test abs(sum(Float64, rho) / (Mref * N^3) - 1) < _TD64_TOL
        # (2) streamed softened sub-points: 6 tiles, ns3 offsets per parent, helper _ps_sub_add!, two groups sharing a tile loop
        grho = zeros(Float32, N^3); acc = [BA._top64_begin!(grho)]
        tiles = [(i - 1) * (n ÷ 6) + 1 : i * (n ÷ 6) for i in 1:6]
        for r in tiles
            spx = repeat(px[r], inner = ns3); spy = repeat(py[r], inner = ns3); spz = repeat(pz[r], inner = ns3)
            ms = repeat(m[r] ./ ns3, inner = ns3)
            BA._ps_sub_add!(be, true, acc, grho, 1, (px = spx, py = spy, pz = spz), ms, N, bad, first(r), ns3)
        end
        BA._top64_finish!(grho, acc[1])
        @test abs(sum(Float64, grho) / (Mref * N^3) - 1) < _TD64_TOL
        @test bad[1] == 0
    finally
        BA.TOPDEP64[] = old; BA.TOPDEP64_CHUNK[] = oldc
        oldS === nothing ? delete!(ENV, "BAM_DEPINT_LOG2") : (ENV["BAM_DEPINT_LOG2"] = oldS)
    end
end
