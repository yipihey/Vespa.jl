# test_bsmg.jl — ADR-0009 S5: the block-sparse masked multigrid (gravity_bsmg.jl) against the dense per-cluster solver.
# Gates: φ and its gradient agree with the dense solver to MG tolerance on the gravsolve fixtures (compact union, Schwarz
# split stress, a spongy percolated union with many clusters and isolated blocks), the per-iteration contraction, the
# non-B-aligned fallback (bit-identical to dense), the hierarchy tables, and HybridZoom trajectories within the
# dense solver's own run-to-run spread.  Uses `_mg_fixture`, `_run_hz` from test_overlap.jl.
const BA = BlockAMR
using Random

φex_(x) = cos(2π * x[1]) * cos(2π * x[2]) * cos(2π * x[3])
function _stage_source!(hier)
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l + 1]; n = lev.cap * lev.stride
        hD = zeros(n); hz = zeros(n); hone = fill(1.0, n); dx = BA.level_dx(hier, l)
        for s in lev.live
            m = lev.meta[s]; base = (Int(s) - 1) * lev.stride
            for k in 1:lev.B, j in 1:lev.B, i in 1:lev.B
                x = ntuple(d -> (Float64(m.origin[d]) + (i, j, k)[d] - 0.5) * dx, 3)
                hD[base + ((lev.ng + k - 1) * lev.nd + (lev.ng + j - 1)) * lev.nd + (lev.ng + i - 1) + 1] = -12π^2 * φex_(x) * (1 + 0.3 * x[1])
            end
        end
        BA.encode_from_host!(lev, hD, hz, hz, hz, hone, hone)
    end
    lev0 = hier.levels[1]; hphi = zeros(Float32, lev0.cap * lev0.stride)
    for s in lev0.live
        m = lev0.meta[s]; base = (Int(s) - 1) * lev0.stride
        for k in 1:lev0.nd, j in 1:lev0.nd, i in 1:lev0.nd
            g = ntuple(d -> (Float64(m.origin[d]) + (i, j, k)[d] - 1 - lev0.ng + 0.5) / hier.nbase[d], 3)
            hphi[base + ((k - 1) * lev0.nd + (j - 1)) * lev0.nd + (i - 1) + 1] = Float32(φex_(g))
        end
    end
    copyto!(lev0.phi, hphi)
    return hier
end
# spongy percolated union: level 1 = the central 4×4×4 base blocks of a 64³ base refined fully (512 blocks), level 2 = a
# random fraction `frac` of the possible children of the non-boundary level-1 blocks (many clusters, isolated blocks, thin bridges)
function _sponge_fixture(BE; frac = 0.35, seed = 11)
    hier = AMRHierarchy(; nbase = (64, 64, 64), B = 8, ng = 2, backend = BE, T = Float32, nsp = 0, scheme = :ctu)
    lev0 = BA.init_base_level!(hier)
    for cz in 2:5, cy in 2:5, cx in 2:5
        p = lev0.byorigin[(UInt128(8cx), UInt128(8cy), UInt128(8cz))]
        for oz in (0, 4), oy in (0, 4), ox in (0, 4); BA.add_block!(hier, 1, p, (ox, oy, oz)); end
    end
    rng = Xoshiro(seed)
    lev1 = hier.levels[2]
    inner(s) = all(d -> 40 <= Int(lev1.meta[s].origin[d]) <= 80, 1:3)        # level-1 origins 32…88: skip the outer layer
    for s in copy(lev1.live), oz in (0, 4), oy in (0, 4), ox in (0, 4)
        inner(s) && rand(rng) < frac && BA.add_block!(hier, 2, s, (ox, oy, oz))
    end
    for l in 0:2; BA.build_level_tables!(hier, l); end
    return _stage_source!(hier)
end
_interior(lev, φ) = [φ[(Int(s) - 1) * lev.stride + ((k + lev.ng) * lev.nd + (j + lev.ng)) * lev.nd + i + lev.ng + 1]
                     for s in lev.live for k in 0:lev.B-1 for j in 0:lev.B-1 for i in 0:lev.B-1]
# block-local central-difference gradient magnitude components (interior cells one away from the block faces)
function _grad(lev, φ)
    g = Float32[]
    for s in lev.live, k in 1:lev.B-2, j in 1:lev.B-2, i in 1:lev.B-2
        at(a, b, c) = φ[(Int(s) - 1) * lev.stride + ((c + lev.ng) * lev.nd + (b + lev.ng)) * lev.nd + a + lev.ng + 1]
        push!(g, at(i + 1, j, k) - at(i - 1, j, k), at(i, j + 1, k) - at(i, j - 1, k), at(i, j, k + 1) - at(i, j, k - 1))
    end
    return g
end
function _solve_levels!(hier, solver; passes = 1, kw...)
    BA.set_mgsolver!(solver)
    try
        for l in 1:length(hier.levels)-1
            for p in 1:passes
                BA.solve_gravity_level_mg!(hier, l; source_coef = 1.0, init = p == 1 ? :parent : :warm, kw...)
            end
        end
    finally
        BA.set_mgsolver!(:sparse)
    end
    return [(Array(hier.levels[l + 1].phi)) for l in 1:length(hier.levels)-1]
end
relmax(a, b) = maximum(abs, a .- b) / maximum(abs, b)

for BE in BACKENDS
    @testset "S5 block-sparse MG hierarchy tables [$BE]" begin
        hier = _sponge_fixture(BE)
        lev = hier.levels[3]
        hc = BA._bsmg_host(lev)
        @test hc !== nothing && hc.levels[1].n == length(lev.live)
        @test all(L -> L.n >= 1, hc.levels) && !any(!=(0), hc.levels[end].nbr)        # coarsest: isolated blocks
        for k in 2:length(hc.levels)                                                     # child / parent tables consistent
            L = hc.levels[k]; Lf = hc.levels[k-1]
            @test sum(!=(0), L.child) == Lf.n
            @test all(i -> L.child[8 * (L.up[2i-1] - 1) + L.up[2i] + 1] == i, 1:Lf.n)
        end
        nb = hc.levels[1].nbr                                                            # face table symmetric
        @test all(i -> all(f -> nb[6(i-1)+f] == 0 || nb[6(nb[6(i-1)+f]-1) + (isodd(f) ? f + 1 : f - 1)] == i, 1:6), 1:hc.nb)
        # non-B-aligned origins (hand-placed offset 2) → nothing (dense fallback)
        h2 = AMRHierarchy(; nbase = (32, 32, 32), B = 8, ng = 2, backend = BE, T = Float32, nsp = 0, scheme = :ctu)
        l0 = BA.init_base_level!(h2); BA.add_block!(h2, 1, l0.live[1], (2, 2, 2)); BA.add_block!(h2, 1, l0.live[2], (0, 0, 0))
        @test BA._bsmg_host(h2.levels[2]) === nothing
    end

    @testset "S5 block-sparse MG ≡ dense MG to tolerance: compact union, Schwarz split, sponge [$BE]" begin
        # compact union (the deterministic S1 fixture): cold solves to a tight tolerance
        for kw in ((ncycle = 12, mgeps = 1e-6),)
            φd = _solve_levels!(_mg_fixture(BE), :dense; kw...)
            φs = _solve_levels!(_mg_fixture(BE), :sparse; kw...)
            h = _mg_fixture(BE)
            for l in 1:2
                lev = h.levels[l + 1]
                @test relmax(_interior(lev, φs[l]), _interior(lev, φd[l])) < 2e-5
                @test relmax(_grad(lev, φs[l]), _grad(lev, φd[l])) < 2e-3
            end
        end
        # fixed-cycle mode (mgeps = 0: ncycle iterations, the W-cycle's setting) converges too
        φd = _solve_levels!(_mg_fixture(BE), :dense; ncycle = 12, mgeps = 1e-6)
        φf = _solve_levels!(_mg_fixture(BE), :sparse; ncycle = 6, mgeps = 0.0)
        h = _mg_fixture(BE)
        @test all(l -> relmax(_interior(h.levels[l+1], φf[l]), _interior(h.levels[l+1], φd[l])) < 1e-4, 1:2)
        # Schwarz split stress: the dense solver split down to single-block parts (overlapping Schwarz, repeated passes)
        # converges to the same φ as one block-sparse solve
        φsp = withenv("BAM_MGCLUSTER_GIB" => "1e-6") do
            _solve_levels!(_mg_fixture(BE), :dense; passes = 10, ncycle = 4, mgeps = 0.0)
        end
        φs = _solve_levels!(_mg_fixture(BE), :sparse; ncycle = 12, mgeps = 1e-6)
        @test all(l -> relmax(_interior(h.levels[l+1], φs[l]), _interior(h.levels[l+1], φsp[l])) < 2e-3, 1:2)
        # spongy percolated union
        # spongy unions: percolated (35 %: one cluster full of holes and bridges) and fragmented (4 %: many clusters,
        # isolated blocks)
        for (frac, ncl) in ((0.35, 1), (0.04, 3))
            hs = _sponge_fixture(BE; frac)
            @test length(BA._mgd_clusters_host(hs.levels[3])) >= ncl
            φd = _solve_levels!(_sponge_fixture(BE; frac), :dense; ncycle = 12, mgeps = 1e-6)
            φs = _solve_levels!(_sponge_fixture(BE; frac), :sparse; ncycle = 12, mgeps = 1e-6)
            for l in 1:2
                lev = hs.levels[l + 1]
                @test relmax(_interior(lev, φs[l]), _interior(lev, φd[l])) < 2e-5
                @test relmax(_grad(lev, φs[l]), _grad(lev, φd[l])) < 2e-3
            end
        end
    end

    @testset "S5 block-sparse MG convergence per iteration (CG and stationary V-cycle) [$BE]" begin
        # (GPU: the communication-avoiding smoother's frozen block halos cost some contraction — measured 0.27 / 0.53)
        for (env, bound) in ((["BAM_BSMG_KRYLOV" => "1"], BE === :cpu ? 0.25 : 0.35), (["BAM_BSMG_KRYLOV" => "0"], BE === :cpu ? 0.5 : 0.65))
            withenv(env...) do
                BA._BSMG_HIST[] = Any[]; BA.reset_bsmg_stats!()
                φl = _solve_levels!(_sponge_fixture(BE), :sparse; ncycle = 12, mgeps = 1e-5)
                h = BA._BSMG_HIST[]
                for l in 1:2
                    rs = [x[3] for x in h if x[1] == l && x[2] >= 0]
                    ρ = (rs[end] / rs[1])^(1 / (length(rs) - 1))
                    @info "S5 contraction per iteration" BE env l iters = length(rs) - 1 ρ
                    @test ρ < bound
                    # the explicit defect ‖r0 − L e‖∞ of the applied correction meets the tolerance or its f32 floor
                    # (~6ε·|e|; this fixture's source is not the parent's φ*, so e = O(0.1))
                    floor_ = 12 * eps(Float32) * maximum(abs, φl[l])
                    @test [x[3] for x in h if x[1] == l && x[2] == -1][1] <= 2e-5 * h[findfirst(x -> x[1] == l, h)][4] + floor_
                end
                @test BA.bsmg_stats()[:revert] == 0 && BA.bsmg_stats()[:capped] == 0
                BA._BSMG_HIST[] = nothing
            end
        end
    end

    BE === :cpu || @testset "S5 communication-avoiding smoothing (one launch per smoothing phase) ≡ per-sweep launches to tolerance [$BE]" begin
        for frac in (0.35, 0.04)
            φ1, φ0 = (withenv("BAM_BSMG_CA" => ca) do
                          BA._BSMG_HIST[] = Any[]
                          φ = _solve_levels!(_sponge_fixture(BE; frac), :sparse; ncycle = 12, mgeps = 1e-6)
                          @info "S5 CA=$ca iterations" BE frac its = count(x -> x[2] > 0, BA._BSMG_HIST[])
                          BA._BSMG_HIST[] = nothing
                          φ
                      end for ca in ("1", "0"))
            hs = _sponge_fixture(BE; frac)
            for l in 1:2
                lev = hs.levels[l + 1]
                @test relmax(_interior(lev, φ1[l]), _interior(lev, φ0[l])) < 2e-5
                @test relmax(_grad(lev, φ1[l]), _grad(lev, φ0[l])) < 2e-3
            end
        end
    end

    @testset "S5 non-aligned topology falls back to the dense solver bit for bit [$BE]" begin
        mk() = begin
            h = AMRHierarchy(; nbase = (32, 32, 32), B = 8, ng = 2, backend = BE, T = Float32, nsp = 0, scheme = :ctu)
            l0 = BA.init_base_level!(h)
            p = l0.byorigin[(UInt128(8), UInt128(8), UInt128(8))]
            BA.add_block!(h, 1, p, (2, 2, 2))
            BA.add_block!(h, 1, l0.byorigin[(UInt128(16), UInt128(8), UInt128(8))], (0, 2, 2))
            for l in 0:1; BA.build_level_tables!(h, l); end
            _stage_source!(h)
        end
        φd = _solve_levels!(mk(), :dense; ncycle = 6, mgeps = 0.0)
        φs = _solve_levels!(mk(), :sparse; ncycle = 6, mgeps = 0.0)
        @test φd == φs
    end

    @testset "S5 HybridZoom with the block-sparse MG: trajectories within the dense solver's run-to-run spread [$BE]" begin
        BA.set_mgsolver!(:dense)
        rd, _, _ = try; _run_hz(BE, :s1); finally; BA.set_mgsolver!(:sparse); end
        rs, _, hz = _run_hz(BE, :s1)
        @test rs[:live] == rd[:live]                                     # same hierarchy
        dx = maximum(f -> maximum(abs, rs[f] .- rd[f]), (:px, :py, :pz))
        da = maximum(f -> maximum(abs, rs[f] .- rd[f]) / maximum(abs, rd[f]), (:ax, :ay, :az))
        BA.set_mgsolver!(:dense)
        rd2, _, _ = try; _run_hz(BE, :s1); finally; BA.set_mgsolver!(:sparse); end
        dxrr = maximum(f -> maximum(abs, rd2[f] .- rd[f]), (:px, :py, :pz))
        @info "S5 HybridZoom sparse vs dense" BE dx da dxrr
        @test dx <= max(10 * dxrr, 2e-6)                                 # positions in box units after 7 steps
        @test da < 1e-3
    end
end
