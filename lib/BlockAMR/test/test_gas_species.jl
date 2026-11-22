# test_gas_species.jl — species-resolved gas ICs on refined levels (set_level_gas! / set_species_gas!): the callback's values land in the refined cells, the coarse cells under
# the refined block become their conservative means, everything else is untouched.
import ChemistryKernels
const CKs = ChemistryKernels
for BE in BACKENDS
@testset "set_species_gas!: per-level gas fields [$BE]" begin
    N = 16; fb = 0.16; e0 = 1.0e-3
    hier = AMRHierarchy(; nbase = (N, N, N), B = 8, backend = BE, T = Float32, nsp = 3, gamma = 5/3, cfl = 0.3)
    lev0 = init_base_level!(hier); p0 = first(values(lev0.byorigin))
    add_block!(hier, 1, p0, (0, 0, 0)); add_block!(hier, 1, p0, (4, 0, 0))             # two level-1 blocks: level-1 cells [0,16) x [0,8) x [0,8)
    build_level_tables!(hier, 0); build_level_tables!(hier, 1)
    sp = (CKs.encode_log2sp(1.0f-3), CKs.encode_log2sp(1.0f-9), CKs.encode_log2sp(1.0f-14))
    set_level0_gas!(hier; D = fill(fb, N^3), vx = zeros(N^3), vy = zeros(N^3), vz = zeros(N^3), e = fill(e0, N^3), sp1 = fill(sp[1], N^3), sp2 = fill(sp[2], N^3), sp3 = fill(sp[3], N^3))
    BlockAMR.set_level_gas!(hier, 1, (X, Y, Z) -> (fb .* ones(length(X)), zeros(length(X)), zeros(length(X)), zeros(length(X)), trues(length(X))); e = e0)      # a prolongation stand-in: uniform fine state
    fD(x, y, z) = fb * (1 + 0.2 * sin(2π * x) * cos(2π * y)); fvx(x, y, z) = 0.3 * sin(2π * z)
    fs = (l, X, Y, Z) -> (fD.(X, Y, Z), fvx.(X, Y, Z), zeros(length(X)), zeros(length(X)), (X .< 0.2) .& (Y .< 0.2))            # only the cells with x, y < 0.2 are set
    ns = BlockAMR.set_species_gas!(hier, fs; e = e0)
    lev1 = hier.levels[2]; P = 2N
    dec(lev, f, sc, s, i, j, k) = Float64(Array(getfield(lev, f))[(Int(s) - 1) * lev.stride + ((k - 1) * lev.nd + (j - 1)) * lev.nd + i]) * Float64(Array(getfield(lev, sc))[s])
    nbad = 0; nin = 0; nout = 0
    for s in lev1.live
        m = lev1.meta[s]
        for k in 1:8, j in 1:8, i in 1:8
            gi, gj, gk = Int(m.origin[1]) + i - 1, Int(m.origin[2]) + j - 1, Int(m.origin[3]) + k - 1
            x, y, z = (gi + 0.5) / P, (gj + 0.5) / P, (gk + 0.5) / P
            d = dec(lev1, :D, :Dsc, s, i + lev1.ng, j + lev1.ng, k + lev1.ng); v = dec(lev1, :S1, :Ssc, s, i + lev1.ng, j + lev1.ng, k + lev1.ng) / d
            if x < 0.2 && y < 0.2
                nin += 1; (abs(d / fD(x, y, z) - 1) < 1e-5 && abs(v - fvx(x, y, z)) < 1e-5) || (nbad += 1)
            else
                nout += 1; abs(d / fb - 1) < 1e-5 || (nbad += 1)                          # kept the stand-in state
            end
        end
    end
    @test nbad == 0 && nin > 0 && nout > 0 && sum(ns) == nin
    # level 0 under the refined blocks = the 2x2x2 mean of the children (conservative), elsewhere fb
    D0 = level0_field(hier, :D); idx(i, j, k) = i + N * (j - 1 + N * (k - 1))
    for (i, j, k) in ((1, 1, 1), (3, 2, 4), (6, 4, 2), (8, 1, 3))
        ch = [dec(lev1, :D, :Dsc, s, a + lev1.ng, b + lev1.ng, c + lev1.ng) for s in lev1.live for (a, b, c) in [(1, 1, 1)]]        # (only used to make sure the block exists)
        kids = Float64[]
        for s in lev1.live
            m = lev1.meta[s]
            for c in 1:8, b in 1:8, a in 1:8
                (Int(m.origin[1]) + a - 1) ÷ 2 + 1 == i && (Int(m.origin[2]) + b - 1) ÷ 2 + 1 == j && (Int(m.origin[3]) + c - 1) ÷ 2 + 1 == k && push!(kids, dec(lev1, :D, :Dsc, s, a + lev1.ng, b + lev1.ng, c + lev1.ng))
            end
        end
        @test length(kids) == 8 && isapprox(D0[idx(i, j, k)], sum(kids) / 8; rtol = 1e-5)
    end
    @test D0[idx(12, 12, 12)] ≈ fb rtol = 1e-6
end
end
