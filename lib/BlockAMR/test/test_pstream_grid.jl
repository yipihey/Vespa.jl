# test_pstream_grid.jl — ADR-0009 S8: streamed particles TOGETHER with streamed grid levels ≡ device-resident.
# Uses `_pst_setup` (test_pstream.jl) on the synthetic HybridZoom of test_overlap.jl.  The sorted store deposits in another
# order than the reference (atomic CIC sums), so every comparison is within the reference's run-to-run spread, floored at
# 1e-5 (as the other HybridZoom gates); the sort itself (permutation, ranges, overflow, original-order readers) is exact.

function _psg_run(BE, levels; pstream = true, nsteps = 5, tile = 700, K = 2, debug = false, ovf = nothing, chunk = 4, cfg...)
    BA.set_overlap!(:s1)
    BA.set_memory_mode!(isempty(levels) ? :device : :stream)
    ovf === nothing || (ENV["BAM_PSG_OVF"] = string(ovf))
    try
        BA.stream_debug!(debug)
        hz = _pst_setup(BE; cfg...)
        h = hz.hier; BA._ensure_all_tables!(h)
        for l in 1:2; BA.compact_level!(h, l) && build_level_tables!(h, l); end
        for l in levels; BA.stream_level!(h, l; chunk_blocks = chunk, K = 2); end
        pstream && enable_particle_stream!(hz; tile, K)
        BA.stream_debug!(false)
        a = 0.02
        for _ in 1:nsteps; a *= 1.02; BA.hybrid_step!(hz, a); end
        x = BA.hybrid_positions(hz); p = BA.hybrid_momenta(hz)
        ax = Float64.(BA._hz_host(hz, :ax)); ay = Float64.(BA._hz_host(hz, :ay))
        live = [length(l.live) for l in h.levels]
        gs = pstream ? particle_grid_stats(hz) : nothing
        streamed = [BA.is_streamed(h, l) for l in levels]
        for l in reverse(levels); BA.stream_unconfigure!(h, l); end
        return (; x, p, ax, ay, live, gs, streamed, hz)
    finally
        BA.set_memory_mode!(:device); BA.stream_debug!(false); delete!(ENV, "BAM_PSG_OVF")
    end
end
_psg_dif(a, b) = max(maximum(abs, a.x .- b.x), maximum(abs, a.p .- b.p), maximum(abs, a.ax .- b.ax), maximum(abs, a.ay .- b.ay))

@testset "S8 host bucket sort: keys = the deposit kernel's owner block, permutation, ranges, original-order readers" begin
    # the key of a particle agrees with the block-lattice cell the kernels compute at every level ≤ Lk
    N0 = 32; B = Int32(8); Lk = 3
    for x in Float32[0.0, 0.1234567, 0.49999997, 0.5, 0.7071068, prevfloat(1.0f0)]
        k = BA._psg_key(x, x, x, Float32(N0 * 2^Lk), B)
        for l in 0:Lk
            kb = UInt64(unsafe_trunc(Int32, x * Float32(N0 * 2^l)) ÷ B)
            @test k >> (3 * (Lk - l)) == BA._morton3(kb, kb, kb)
        end
    end
    # searchsortedlast on the device helper
    v = UInt64[3, 7, 7, 10]
    @test [BA._psg_ssl(v, Int32(4), UInt64(x)) for x in 0:12] == [searchsortedlast(v, UInt64(x)) for x in 0:12]
end

for BE in BACKENDS
    BE === :metal && continue
    @testset "S8 streamed particles + streamed grid levels ≡ device (deposit, MG, gather, kick/drift, dynamic regrid) [$BE]" begin
        r0 = _psg_run(BE, Int[]; pstream = false); r1 = _psg_run(BE, Int[]; pstream = false)
        sp = _psg_dif(r0, r1)
        for (levels, ovf) in (([2], nothing), ([1, 2], nothing), ([1, 2], 8))
            rs = _psg_run(BE, levels; ovf)
            d = _psg_dif(r0, rs)
            d <= max(10sp, 1e-5) || @info "S8 streamed grid + particles vs device" BE levels ovf d sp rs.gs
            @test d <= max(10sp, 1e-5)
            @test rs.live == r0.live
            @test all(rs.streamed)
            @test rs.gs.sorts >= 1 && rs.gs.Lk == maximum(levels)
            ovf === nothing || @test (rs.gs.sorts > 2 || BA._seg_on())           # the overflow forced re-sorts after drifts (a seg layout's chunk bounds are stable: fewer re-sorts)
            ovf === nothing && @test rs.gs.ovf_max > 0          # particles did cross chunk buckets (handled by the list)
        end
    end
    @testset "M6 level-batched particle sweeps ≡ per-level sweeps (bitwise) [$BE]" begin
        for (levels, ovf) in (([1, 2], nothing), ([1, 2], 8), ([2], nothing))
            local ra, rb
            for (bt, setter) in ((true, :a), (false, :b))
                BA._PSG_BATCH[] = bt
                try
                    r = _psg_run(BE, levels; ovf)
                    setter === :a ? (ra = r) : (rb = r)
                finally
                    BA._PSG_BATCH[] = get(ENV, "BAM_PSG_BATCH", "1") == "1"
                end
            end
            @test ra.x == rb.x && ra.p == rb.p && ra.ax == rb.ax && ra.ay == rb.ay
            @test ra.live == rb.live
        end
        # adaptive top-hat clouds (BAM_PSPREAD=1, the gas driver's setting; run-constant rho_dm)
        ENV["BAM_PSPREAD"] = "1"; rho0 = BA._RHODM[]; BA._RHODM[] = 1.0
        try
            BA._PSG_BATCH[] = true; ra = _psg_run(BE, [1, 2]); BA._PSG_BATCH[] = false; rb = _psg_run(BE, [1, 2])
            @test ra.x == rb.x && ra.p == rb.p && ra.ax == rb.ax && ra.ay == rb.ay
        finally
            delete!(ENV, "BAM_PSPREAD"); BA._RHODM[] = rho0; BA._PSG_BATCH[] = get(ENV, "BAM_PSG_BATCH", "1") == "1"
        end
        # tiny group budget: several groups per sweep, still bitwise
        ENV["BAM_PSG_GROUPGB"] = "1e-6"
        try
            BA._PSG_BATCH[] = true; ra = _psg_run(BE, [1, 2]); BA._PSG_BATCH[] = false; rb = _psg_run(BE, [1, 2])
            @test ra.x == rb.x && ra.p == rb.p && ra.ax == rb.ax && ra.ay == rb.ay
        finally
            delete!(ENV, "BAM_PSG_GROUPGB"); BA._PSG_BATCH[] = get(ENV, "BAM_PSG_BATCH", "1") == "1"
        end
    end
    @testset "S8 streamed particles + streamed grid: tiers, time bins, lattice hole, static tier refinement, dynamic frame [$BE]" begin
        for cfg in ((tref = true, lathole = true), (tiers = true, bins = true, dyn = true))
            r0 = _psg_run(BE, Int[]; pstream = false, cfg...); r1 = _psg_run(BE, Int[]; pstream = false, cfg...)
            sp = _psg_dif(r0, r1)
            rs = _psg_run(BE, [1, 2]; cfg...)
            d = _psg_dif(r0, rs)
            d <= max(10sp, 1e-5) || @info "S8 streamed grid + particles (setup calls)" BE cfg d sp
            @test d <= max(10sp, 1e-5)
            @test rs.live == r0.live
        end
    end
    @testset "S8 residency debug: poisoned grid pools and particle arrays never touched [$BE]" begin
        r0 = _psg_run(BE, Int[]; pstream = false)
        rs = _psg_run(BE, [1, 2]; debug = true, tile = 555, K = 3)
        @test all(isfinite, rs.x) && all(isfinite, rs.p) && all(isfinite, rs.ax)
        @test _psg_dif(r0, rs) <= 1e-5 || _psg_dif(r0, rs) <= 10 * _psg_dif(r0, _psg_run(BE, Int[]; pstream = false))
        @test all(isnan, Array(rs.hz.parts.px))
    end
    @testset "S8 + S9: particle bins with streamed grid levels error clearly [$BE]" begin
        BA.set_overlap!(:s1); BA.set_memory_mode!(:stream)
        try
            hz = _pst_setup(BE); h = hz.hier; BA._ensure_all_tables!(h)
            for l in 1:2; BA.compact_level!(h, l) && build_level_tables!(h, l); end
            for l in [1, 2]; BA.stream_level!(h, l; chunk_blocks = 4, K = 2); end
            enable_particle_stream!(hz; tile = 700, K = 2)
            set_particle_bins!(hz; bmax = 2)
            @test_throws ErrorException BA.hybrid_step!(hz, 0.0204)
        finally
            BA.set_memory_mode!(:device)
        end
    end
end

# M7: the INCREMENTAL re-sort for a layout change (only the particles of the split old buckets are re-binned, inside their slot range) is
# exactly the full stable counting sort, arrays and maps and counts, when nothing drifted since the old sort; the merged / split / unchanged
# bucket cases are all in the layouts below
for BE in BACKENDS
    BE === :metal && continue
    @testset "M7 incremental re-sort ≡ full counting sort on a layout change [$BE]" begin
        function _incr_run(incr, lay2)
            BA.set_overlap!(:s1)
            hz = _pst_setup(BE)
            hier = hz.hier; BA._ensure_all_tables!(hier)
            enable_particle_stream!(hz; tile = 700, K = 2)
            ps = BA._PSTREAM[hz]
            g = BA._psg_get!(ps, hier)
            n = ps.main.n; H = ps.main.host
            g.Lk = 3; g.B = hier.B; g.N = Float32(hier.nbase[1] * 2^3)
            ks = [BA._psg_key(H[:px][i], H[:py][i], H[:pz][i], g.N, Int32(g.B)) for i in 1:n]
            sk = sort(ks); q(f) = sk[clamp(round(Int, f * n), 1, n)]
            A = unique(UInt64[q(f) for f in range(0.05, 0.95, length = 24)])
            Bn = lay2 === :split ? unique(sort(vcat(A, UInt64[q(f) for f in range(0.07, 0.93, length = 17)]))) :
                 lay2 === :merge ? A[1:3:end] :
                 unique(sort(vcat(A[1:2:end], UInt64[q(f) for f in range(0.11, 0.89, length = 9)])))
            set!(b) = (g.bounds = b; g.bounds_d = BA.to_device(hier.be, b, UInt64))
            set!(A); BA._psg_sort!(ps, ps.main, g)
            BA._PSG_INCR[] = incr; BA._PSG_INCR_MAX[] = 1.0
            set!(Bn); BA._psg_sort!(ps, ps.main, g)
            BA._PSG_INCR[] = nothing; BA._PSG_INCR_MAX[] = 0.06
            return (; H = Dict(k => copy(v) for (k, v) in H if v isa AbstractVector && length(v) >= n), ids = copy(g.ids), inv = copy(g.inv),
                      cum = copy(g.sorts[ps.main].cum), cumd = Array(g.cum_d), incr = get(g.stats, :incr, 0.0), nb = length(Bn))
        end
        for lay2 in (:split, :merge, :mixed)
            a = _incr_run(false, lay2); b = _incr_run(true, lay2)
            @test b.incr >= 1 || lay2 === :split        # (a layout that splits most buckets falls back to the full sort)
            @test a.cum == b.cum
            @test a.cumd == b.cumd
            @test a.ids == b.ids
            @test a.inv == b.inv
            @test all(k -> a.H[k] == b.H[k], keys(a.H))
        end
    end
end

# M17: the HF core velocity (pass_core_vel) is a function of the particle SET: the same bits before and after a PSG sort permutes the store (the cached
# membership mask is rebuilt for the new order; the sums are exact Int64 fixed point).  The stale mask of a store sorted AFTER the mask was built averaged a wrong set.
for BE in BACKENDS
    BE === :metal && continue
    @testset "M17 pass_core_vel: permuted (PSG-sorted) store ≡ unsorted store, bit for bit, ≡ the set mean [$BE]" begin
        BA.set_overlap!(:s1)
        hz = _pst_setup(BE)
        hier = hz.hier; BA._ensure_all_tables!(hier)
        enable_particle_stream!(hz; tile = 700, K = 2)
        ps = BA._PSTREAM[hz]
        g = BA._psg_get!(ps, hier)
        n = ps.main.n; H = ps.main.host
        rng = Random.Xoshiro(11)
        idx = sort!(Random.shuffle(rng, findall(rand(rng, n) .< 0.7)))
        c0 = (Float64(sum(H[:px][idx]) / length(idx)), Float64(sum(H[:py][idx]) / length(idx)), Float64(sum(H[:pz][idx]) / length(idx)))
        rad0 = 0.2; HF_R = 0.05
        r0 = BA.pass_core_vel(hz; c0, rad0, HF_R, idx)                     # unsorted store: builds + caches the mask
        @test r0 !== nothing
        g.Lk = 3; g.B = hier.B; g.N = Float32(hier.nbase[1] * 2^3)
        ks = [BA._psg_key(H[:px][i], H[:py][i], H[:pz][i], g.N, Int32(g.B)) for i in 1:n]
        sk = sort(ks); q(f) = sk[clamp(round(Int, f * n), 1, n)]
        A = unique(UInt64[q(f) for f in range(0.05, 0.95, length = 24)])
        g.bounds = A; g.bounds_d = BA.to_device(hier.be, A, UInt64)
        BA._psg_sort!(ps, ps.main, g)                                       # permutes the store; the cached mask is now stale
        @test g.inv !== nothing && g.ids != 1:n
        r1 = BA.pass_core_vel(hz; c0, rad0, HF_R, idx)
        @test r1 !== nothing
        @test r1.n == r0.n && r1.c == r0.c && r1.v == r0.v                  # bit for bit
        px, py, pz = ntuple(d -> Float64.(BA.hz_gather_host_cur(hz, (:px, :py, :pz), idx)[d]), 3)
        vx, vy, vz = ntuple(d -> Float64.(BA.hz_gather_host_cur(hz, (:vx, :vy, :vz), idx)[d]), 3)
        c = collect(Float64.(c0)); rad = rad0
        for _ in 1:40
            rad = max(HF_R, rad * 0.75); m = ((px .- c[1]) .^ 2 .+ (py .- c[2]) .^ 2 .+ (pz .- c[3]) .^ 2) .< rad^2
            c = [sum(px[m]) / count(m), sum(py[m]) / count(m), sum(pz[m]) / count(m)]; rad <= HF_R && break
        end
        m = ((px .- c[1]) .^ 2 .+ (py .- c[2]) .^ 2 .+ (pz .- c[3]) .^ 2) .< HF_R^2
        @test r1.n == count(m)
        @test maximum(abs.(r1.c .- c)) < 1e-12
        @test maximum(abs.(collect(r1.v) .- [sum(vx[m]), sum(vy[m]), sum(vz[m])] ./ count(m))) < 1e-9 * max(1.0, maximum(abs, vx))
    end
end
