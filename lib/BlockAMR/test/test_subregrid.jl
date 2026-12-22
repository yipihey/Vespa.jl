# test_subregrid.jl — M20: Enzo-style per-substep refinement (GROWREGRID) with a resident subcycling tail under a streamed root-cadence prefix.
#   (a) GROWREGRID with `lmin` beyond every level ≡ GROWREGRID off, bit for bit (the gate of GAS_SUBREGRID=0);
#   (b) a collapsing 2-level hierarchy whose L2 is EMPTY: the per-substep growth at L1 births L2 in the middle of the root step; mass conserved to
#       roundoff, no NaN, the new level is stepped (nstep) and the run ≡ the growth-free run where nothing is flagged;
#   (c) planner / stream-born rules: `resident_from` keeps the subcycling levels off the host;
#   (d) regrid with a streamed prefix and a RESIDENT chain below it (L2 under streamed L1, L3 under resident L2) ≡ device, with fresh parent ghosts
#       (`_fresh_news_tail!`);
#   (e) per-substep growth of a resident level under a streamed parent (L1 streamed, L2 grows L3) ≡ device.
const BA = BlockAMR
@isdefined(_st_hier) || include(joinpath(@__DIR__, "test_stream.jl"))
@isdefined(_sp_regrid_run) || include(joinpath(@__DIR__, "test_stream_parent.jl"))

function _sg_fields(hier)
    out = Dict{Any,Any}()
    for (il, lev) in enumerate(hier.levels), f in (:D, :S1, :S2, :S3, :Tau, :Ge)
        a = Array(getfield(lev, f))
        out[(il - 1, f)] = Dict(lev.meta[s].origin => Float32[a[(Int(s) - 1) * lev.stride + ((k + lev.ng) * lev.nd + (j + lev.ng)) * lev.nd + i + lev.ng + 1]
                                for k in 0:lev.B-1 for j in 0:lev.B-1 for i in 0:lev.B-1] for s in lev.live)
    end
    return out
end

# nroot root steps of the gas W-cycle (no gravity) with per-substep growth `grow` = nothing | (; pol, lmin)
function _sg_run(BE; grow = nothing, nroot = 2, scheme = :ctu, levels = Int[], s2 = 0, s3 = 0, nfix = nothing, hk = (;))
    BA.set_memory_mode!(isempty(levels) ? :device : :stream)
    try
        hier = _st_hier(BE; scheme, s1 = 32, s2, s3, hk...)
        m0 = BA.total_conserved(hier)[1]
        for l in levels; BA.stream_level!(hier, l; chunk_blocks = 3, K = 2); end
        nfix === nothing || BA.set_levelstep!(hier; nfix, parent_first = false)
        BA.GROWREGRID[] = grow === nothing ? nothing : (pol = grow.pol, jc = 0.0, ef = 0.0, lmin = grow.lmin)
        BA.reset_growstats!()
        for _ in 1:nroot
            λ = compute_lambda!(hier)
            advance_level_w!(hier, 0, λ)
        end
        for l in reverse(levels); BA.is_streamed(hier, l) && BA.stream_unconfigure!(hier, l); end
        return (; hier, f = _sg_fields(hier), m0, m1 = BA.total_conserved(hier)[1], live = [length(l.live) for l in hier.levels], nstep = copy(hier.nstep),
                 stats = copy(BA.GROWSTATS), nan = any(l -> any(!isfinite, Array(l.D)[1:(isempty(l.live) ? 0 : Int(maximum(l.live)) * l.stride)]), hier.levels))
    finally
        BA.GROWREGRID[] = nothing; BA.set_memory_mode!(:device); BA.clear_levelstep!()
    end
end

for BE in BACKENDS
    BE === :metal && continue
    pol = BlockRefinementPolicy(; dthresh = 1.15, nbuf = 2, every = 1, lmax = 2)
    @testset "M20 per-substep growth births L2 mid-root-step [$BE]" begin
        for scheme in (:ctu, :rk2)
            off = _sg_run(BE; scheme)
            @test off.live[3] == 0                                          # L2 empty without growth
            never = _sg_run(BE; scheme, grow = (; pol, lmin = 99))          # growth armed but gated off: ≡ off, bitwise
            @test never.f == off.f && never.nstep == off.nstep && never.stats[:calls] == 0
            on = _sg_run(BE; scheme, grow = (; pol, lmin = 1))              # L1's substeps grow L2
            @test on.live[3] > 0                                            # L2 born inside the root step
            @test on.stats[:calls] >= 2 && on.stats[:hits] >= 1 && on.stats[:blocks] == on.live[3]
            @test on.nstep[3] > 0                                           # and stepped
            @test !on.nan
            @test abs(on.m1 - on.m0) <= 5.0e-6 * abs(on.m0)                 # composite mass conserved to f32 roundoff
            @test abs(off.m1 - off.m0) <= 5.0e-6 * abs(off.m0)
            # lmin = 2: the growth starts one level deeper (nothing at L1) -> still empty L2
            l2 = _sg_run(BE; scheme, grow = (; pol, lmin = 2))
            @test l2.live[3] == 0 && l2.stats[:calls] == 0
        end
    end
    @testset "M20 planner / stream-born: subcycling levels stay resident [$BE]" begin
        blocks = [100, 800, 600, 400, 200, 100, 50]; nsub = [1, 1, 1, 1, 2, 4, 8]
        p0 = BA.stream_plan_levels(blocks, nsub; B = 8, ng = 2, nsp = 2, budget = 1.0e6, fixed = 0.0, chunk_blocks = 64, fresh = true)
        @test !isempty(p0.levels)
        p1 = BA.stream_plan_levels(blocks, nsub; B = 8, ng = 2, nsp = 2, budget = 1.0e6, fixed = 0.0, chunk_blocks = 64, fresh = true, resident_from = 4)
        @test all(l -> l < 4, p1.levels) && !isempty(p1.levels)
        @test p1.resident_bytes >= p0.resident_bytes                         # the levels >= 4 are counted resident
        p2 = BA.stream_plan_levels(blocks, nsub; B = 8, ng = 2, nsp = 2, budget = 1.0e6, fixed = 0.0, chunk_blocks = :auto, fresh = true, resident_from = 4)
        @test all(l -> l < 4, p2.levels)
        BA.set_stream_born!(; budget = 0.0, chunk_blocks = 3, forced = [1, 2])
        BA.set_memory_mode!(:stream)
        try
            hier = _st_hier(BE; s1 = 32, s2 = 32)
            @test BA._born_wants_stream(hier, 1, 10, 10)
            BA.set_subcycle_lmin!(1)
            @test !BA._born_wants_stream(hier, 1, 10, 10) && !BA._born_wants_stream(hier, 2, 10, 10)
            BA.set_subcycle_lmin!(2)
            @test BA._born_wants_stream(hier, 1, 10, 10) && !BA._born_wants_stream(hier, 2, 10, 10)
        finally
            BA.set_subcycle_lmin!(typemax(Int)); BA.clear_stream_born!(); BA.set_memory_mode!(:device)
        end
    end
    @testset "M20 regrid: streamed prefix + resident chain below it ≡ device (fresh news tail) [$BE]" begin
        withenv("BAM_FRESH_PGHOST" => "1", "BAM_FRESH_NEWS" => "1", "BAM_STREAM_PACKPARENT" => "0") do
            for scheme in (:ctu, :rk2)
                hk = (; s1 = 32, s2 = 32, s3 = 32)
                polfn = (r, p) -> r == 2 ? BlockRefinementPolicy(; dthresh = 1.03, nbuf = 2, every = 1, lmax = 3) : p
                ref = _sp_regrid_run(BE, :device; scheme, hk, lmax = 3, nroot = 4, defer = true, polfn)
                @test length(unique(ref[:live])) > 1
                for levels in ([1], [1, 2])
                    str = _sp_regrid_run(BE, :stream; levels, scheme, hk, lmax = 3, nroot = 4, defer = true, polfn)
                    @test str[:live] == ref[:live]
                    ok = all(k -> k === :live || k === :born_stats || (k isa Tuple && k[2] in (:Do, :S1o, :S2o, :S3o, :Tauo, :Geo)) || ref[k] == str[k], keys(ref))
                    ok || @info "M20 resident chain" scheme levels [(k, maximum(o -> maximum(abs, ref[k][o] .- str[k][o]), keys(ref[k]))) for k in keys(ref) if k isa Tuple && keys(ref[k]) == keys(str[k]) && ref[k] != str[k]]
                    @test ok
                end
            end
        end
    end
    @testset "M20 growth of a resident level under a streamed parent ≡ device [$BE]" begin
        pol3 = BlockRefinementPolicy(; dthresh = 1.12, nbuf = 2, every = 1, lmax = 3)
        for scheme in (:ctu, :rk2)
            ref = _sg_run(BE; scheme, s2 = 32, s3 = 8, grow = (; pol = pol3, lmin = 2))
            @test ref.stats[:blocks] > 0 && !ref.nan
            str = _sg_run(BE; scheme, s2 = 32, s3 = 8, grow = (; pol = pol3, lmin = 2), levels = [1])
            @test str.live == ref.live
            if !BA.fresh_pghost()
                ok = all(k -> (k[1] == 1 && k[2] in (:Do,)) || ref.f[k] == str.f[k], keys(ref.f))
                ok || @info "M20 streamed-parent growth" scheme [(k, maximum(o -> maximum(abs, ref.f[k][o] .- str.f[k][o]), keys(ref.f[k]))) for k in keys(ref.f) if ref.f[k] != str.f[k]]
                @test ok
            end
            @test abs(str.m1 - str.m0) <= 5.0e-6 * abs(str.m0) && !str.nan
        end
    end
end
