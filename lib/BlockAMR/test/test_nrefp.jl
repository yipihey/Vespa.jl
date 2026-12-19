# test_nrefp.jl — GAS_NREFP: BlockRefinementPolicy.dm_pmass sets the DM threshold in real-particle mass per cell; flags equal the analytic count.
const BA = BlockAMR
using Random
function _nrefp_flags(BE, pol, pts, m)
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 8, ng = 2, backend = BE, T = Float32, nsp = 0, gamma = 5 / 3, cfl = 0.3, Lcap = 1)
    init_base_level!(hier); build_level_tables!(hier, 0)
    dv(a) = BA.to_device(hier.be, a, Float32)
    P = (px = dv(Float32[p[1] for p in pts]), py = dv(Float32[p[2] for p in pts]), pz = dv(Float32[p[3] for p in pts]),
         vx = dv(zeros(Float32, length(pts))), vy = dv(zeros(Float32, length(pts))), vz = dv(zeros(Float32, length(pts))))
    fl = BA._criterion_flags(hier, 0, pol; parts = P, mass_code = m)
    lev = hier.levels[1]; f = Array(fl isa Tuple ? fl[1] : fl); dm = Array(lev.dm)
    return count(!=(0), f), maximum(dm), f
end
for BE in BACKENDS
    @testset "GAS_NREFP: dm_pmass threshold = analytic particle count [$BE]" begin
        c(i) = (i + 0.5f0) / 32          # level-0 cell centres: all of a cluster's CIC weight lands in one cell
        clusters = [(c(4), c(4), c(4), 3), (c(12), c(12), c(12), 5), (c(20), c(8), c(25), 8), (c(27), c(27), c(5), 1)]
        pts = Tuple{Float32,Float32,Float32}[]; for (x, y, z, k) in clusters, _ in 1:k; push!(pts, (x, y, z)); end
        m = 1.0f0
        _, ρ1max, _ = _nrefp_flags(BE, BlockRefinementPolicy(; dthresh = 1e30, nbuf = 0, lmax = 1, dm_criterion = true), [pts[1]], m)   # one particle: its cell density
        base = (; nbuf = 0, lmax = 1, dm_criterion = true)
        for (nthr, expect) in ((0.5, 4), (3.5, 2), (4.5, 2), (5.5, 1), (8.5, 0), (2.5, 3))
            pol = BlockRefinementPolicy(; base..., dthresh = 1e30, dm_pmass = nthr * ρ1max)      # level 0: density thr = dm_pmass·8^0
            n, _, _ = _nrefp_flags(BE, pol, pts, m)
            @test n == expect
        end
        # off (dm_pmass = 0) is the dthresh rule, unchanged: dthresh = 3.5 ρ1 flags the same as dm_pmass = 3.5 ρ1
        n_a, _, fa = _nrefp_flags(BE, BlockRefinementPolicy(; base..., dthresh = 3.5 * ρ1max), pts, m)
        n_b, _, fb = _nrefp_flags(BE, BlockRefinementPolicy(; base..., dthresh = 1e30, dm_pmass = 3.5 * ρ1max), pts, m)
        @test n_a == n_b == 2 && fa == fb
    end
end

# halo-local NREFP (dm_pmass_in + set_nrefp_region!): region everywhere == dm_pmass everywhere; tiny region == baseline; ramp is monotone; unset region == baseline
function _nrefp_region_flags(BE, pol, pts, m; region = nothing, lmax = 1)
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 8, ng = 2, backend = BE, T = Float32, nsp = 0, gamma = 5 / 3, cfl = 0.3, Lcap = lmax)
    init_base_level!(hier); build_level_tables!(hier, 0)
    region === nothing || BA.set_nrefp_region!(hier; region...)
    dv(a) = BA.to_device(hier.be, a, Float32)
    P = (px = dv(Float32[p[1] for p in pts]), py = dv(Float32[p[2] for p in pts]), pz = dv(Float32[p[3] for p in pts]),
         vx = dv(zeros(Float32, length(pts))), vy = dv(zeros(Float32, length(pts))), vz = dv(zeros(Float32, length(pts))))
    fl = BA._criterion_flags(hier, 0, pol; parts = P, mass_code = m)
    f = Array(fl isa Tuple ? fl[1] : fl)
    return f, hier
end
for BE in BACKENDS
    @testset "GAS_NREFP_REGION: halo-local threshold [$BE]" begin
        c(i) = (i + 0.5f0) / 32
        clusters = [(c(4), c(4), c(4), 3), (c(12), c(12), c(12), 5), (c(20), c(8), c(25), 8), (c(27), c(27), c(5), 1)]
        pts = Tuple{Float32,Float32,Float32}[]; for (x, y, z, k) in clusters, _ in 1:k; push!(pts, (x, y, z)); end
        m = 1.0f0
        _, ρ1, _ = _nrefp_flags(BE, BlockRefinementPolicy(; dthresh = 1e30, nbuf = 0, lmax = 1, dm_criterion = true), [pts[1]], m)
        base = (; nbuf = 0, lmax = 1, dm_criterion = true)
        pol_out = BlockRefinementPolicy(; base..., dthresh = 5.5 * ρ1)                       # outside: 5.5 particles/cell flags clusters of 8 only
        pol_all = BlockRefinementPolicy(; base..., dthresh = 1e30, dm_pmass = 2.5 * ρ1)      # NREFP everywhere: 3 clusters (3, 5, 8)
        pol_reg = BlockRefinementPolicy(; base..., dthresh = 5.5 * ρ1, dm_pmass_in = 2.5 * ρ1)
        f_out, _ = _nrefp_region_flags(BE, pol_out, pts, m); f_all, _ = _nrefp_region_flags(BE, pol_all, pts, m)
        f_reg0, _ = _nrefp_region_flags(BE, pol_reg, pts, m)                                   # no region installed: the outside rule
        @test f_reg0 == f_out && count(!=(0), f_out) == 1 && count(!=(0), f_all) == 3
        f_big, h = _nrefp_region_flags(BE, pol_reg, pts, m; region = (center = (0.5, 0.5, 0.5), radius = 2.0, buffer = 0.0))      # covers the box
        @test f_big == f_all
        f_none, _ = _nrefp_region_flags(BE, pol_reg, pts, m; region = (center = (0.9, 0.1, 0.9), radius = 0.01, buffer = 0.0))    # far from every cluster
        @test f_none == f_out
        # sphere around the second cluster only (12.5/32 = 0.39): the cluster of 5 refines, the cluster of 3 (at 0.14) does not; the cluster of 8 is flagged by the outside rule
        f_loc, _ = _nrefp_region_flags(BE, pol_reg, pts, m; region = (center = (c(12), c(12), c(12)), radius = 0.1, buffer = 0.0))
        @test count(!=(0), f_loc) == 2 && all(f_out .<= f_loc) && all(f_loc .<= f_all)
        # smooth ramp: the buffered region lies between the sharp region and the everywhere rule
        f_ramp, _ = _nrefp_region_flags(BE, pol_reg, pts, m; region = (center = (c(12), c(12), c(12)), radius = 0.1, buffer = 0.4))
        @test all(f_loc .<= f_ramp) && all(f_ramp .<= f_all)
        # inside rule weaker than the outside rule never lowers refinement (min)
        pol_weak = BlockRefinementPolicy(; base..., dthresh = 2.5 * ρ1, dm_pmass_in = 7.5 * ρ1)
        fw, _ = _nrefp_region_flags(BE, pol_weak, pts, m; region = (center = (0.5, 0.5, 0.5), radius = 2.0, buffer = 0.0))
        fw0, _ = _nrefp_region_flags(BE, BlockRefinementPolicy(; base..., dthresh = 2.5 * ρ1), pts, m)
        @test fw == fw0
    end
end
