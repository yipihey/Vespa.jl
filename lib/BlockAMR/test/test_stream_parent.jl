# test_stream_parent.jl — ADR-0009 S7: streamed PARENT levels (windows, restriction / reflux / coarse capture in the
# parent's pass).  The W-cycle fixture of test_stream.jl (3 levels, B = 8): stream L1 (the parent of L2) with L2
# resident, and L1 + L2 both streamed; bit-identical to device mode on one CPU thread (gas, gravity, chemistry,
# reflux); the DM deposit within the atomic spread.

for BE in BACKENDS
    BE === :metal && continue
    @testset "S7 streamed parent: hydro W-cycle (no gravity) ≡ device [$BE]" begin
        ref, _ = _st_run(BE, :device; grav = false)
        for levels in ([1], [1, 2])
            str, _ = _st_run(BE, :stream; grav = false, levels)
            @test ref[:nstep] == str[:nstep]
            ok = all(k -> ref[k] == str[k], keys(ref))
            ok || @info "streamed parent hydro" levels _st_maxdiff(ref, str)
            @test ok
        end
    end
    @testset "S7 streamed parent: gas + self-gravity W-cycle (MG, reflux, subcycle) ≡ device [$BE]" begin
        ref, _ = _st_run(BE, :device; parts = false)
        for (levels, chunk, K, nres) in (([1], 3, 2, 1), ([1, 2], 3, 2, 1), ([1, 2], 5, 3, 0))
            str, _ = _st_run(BE, :stream; parts = false, levels, chunk, K, nres)
            ok = all(k -> ref[k] == str[k], keys(ref))
            ok || @info "streamed parent gravity" levels chunk _st_maxdiff(ref, str)
            @test ok
        end
    end
    @testset "S7 streamed parent: chemistry + species W-cycle ≡ device [$BE]" begin
        ch = (a_value = 1 / 21, density_units = 1e-24, length_units = 3.0e21, time_units = 3.0e15, mode = :analytic_u16)
        withenv("BAM_TCMB_FLOOR" => "0") do
            ref, _ = _st_run(BE, :device; parts = false, nsp = 2, chem = ch)
            str, _ = _st_run(BE, :stream; parts = false, nsp = 2, chem = ch, levels = [1, 2])
            ok = all(k -> ref[k] == str[k], keys(ref))
            ok || @info "streamed parent chem" _st_maxdiff(ref, str)
            @test ok
        end
    end
    @testset "S7 streamed parent: DM deposit + gather W-cycle, residency debug [$BE]" begin
        ref, _ = _st_run(BE, :device)
        ref2, _ = _st_run(BE, :device)
        str, _ = _st_run(BE, :stream; levels = [1, 2], debug = true)
        sp = _st_maxrel(ref, ref2); d = _st_maxrel(ref, str)
        d <= max(10sp, 1e-5) || @info "streamed parent DM" BE d sp
        @test d <= max(10sp, 1e-5)          # the dm fold adds the cross-chunk half after the in-chunk half (as S3)
    end
end

# HybridZoom (gravity only, global KDK): L1 streamed with L2 resident (one resident window) or streamed (chunk windows);
# ldm = 1: L2's dm injected from the (streamed) L1 dm
function _sp_hz_accel(BE, levels; debug = false, ldm = 2)
    BA.set_memory_mode!(isempty(levels) ? :device : :stream)
    BA.stream_debug!(debug)
    try
        hz = _make_hz(BE; dyn = false); hz.ldm = ldm
        h = hz.hier
        BA._ensure_all_tables!(h)
        for l in 1:2; BA.compact_level!(h, l) && (build_level_tables!(h, l); build_cf_register!(h, l)); end
        for l in levels; BA.stream_level!(h, l; chunk_blocks = 4, K = 2); end
        out = Dict{Symbol,Any}()
        for (i, a) in enumerate((0.0204, 0.0206))
            BA.hybrid_compute_accel!(hz, a)
            out[Symbol(:ax, i)] = BA._orig_host(hz, hz.ax); out[Symbol(:ay, i)] = BA._orig_host(hz, hz.ay); out[Symbol(:az, i)] = BA._orig_host(hz, hz.az)
        end
        for l in reverse(levels); BA.stream_unconfigure!(h, l); end
        for l in 1:2
            lev = h.levels[l + 1]; A = Array(lev.phi); ng = lev.ng; nd = lev.nd; st = lev.stride
            out[Symbol(:phi, l)] = Float32[A[(Int(s) - 1) * st + ((k + ng) * nd + (j + ng)) * nd + i + ng + 1]
                                           for s in lev.live for k in 0:lev.B-1 for j in 0:lev.B-1 for i in 0:lev.B-1]   # actives
        end
        return out
    finally
        BA.set_memory_mode!(:device); BA.stream_debug!(false)
    end
end
for BE in BACKENDS
    BE === :metal && continue
    @testset "S7 streamed parent: HybridZoom deposit / dm injection / solve / gather (L1 streamed, L2 resident or streamed) [$BE]" begin
        rel(a, b) = maximum(abs, a .- b; init = 0.0f0) / max(maximum(abs, a; init = 0.0f0), 1.0f-30)
        for ldm in (2, 1)
            ref = _sp_hz_accel(BE, Int[]; ldm); ref2 = _sp_hz_accel(BE, Int[]; ldm)
            for levels in ([1], [1, 2])
                str = _sp_hz_accel(BE, levels; ldm, debug = true)
                for k in (:ax1, :ay1, :az1, :ax2, :ay2, :az2, :phi1, :phi2)
                    spread = rel(ref[k], ref2[k]); d = rel(ref[k], str[k])
                    d <= max(10 * spread, 1.0f-5) || @info "streamed parent HZ" BE ldm levels k d spread
                    @test d <= max(10 * spread, 1.0f-5)
                end
            end
        end
    end
end

# ── S7 restriction 3: regrid with streamed levels in place (chunk-wise flags, pool-less topology change, re-stream) ──
function _sp_regrid_run(BE, mode; levels = [1, 2], nroot = 3, chunk = 3, K = 2, debug = false, scheme = :ctu, hk = (;), born = nothing, lmax = 2, defer = false, pre = nothing, aft = nothing, polfn = nothing)   # pre/aft: layout-a S0 test hooks (hier, round) around each regrid!; aft(hier, 0) after the build
    BA.set_memory_mode!(mode === :device ? :device : :stream)
    BA.stream_debug!(debug)
    try
        hier = _st_hier(BE; scheme, hk...)
        pol = BlockRefinementPolicy(; dthresh = 1.15, nbuf = 2, every = 1, lmax)
        if mode === :stream
            for l in levels; BA.stream_level!(hier, l; chunk_blocks = chunk, K); end
            born === nothing || BA.set_stream_born!(; chunk_blocks = chunk, K, born...)
        end
        live = Any[]
        aft === nothing || aft(hier, 0)
        for r in 1:nroot
            λ = compute_lambda!(hier)
            advance_level_w!(hier, 0, λ; selfgrav = merge(_ST_SG, (use_dm = false,)))
            pre === nothing || r < nroot && pre(hier, r)
            r < nroot && regrid!(hier, polfn === nothing ? pol : polfn(r, pol); defer_tables = defer)
            aft === nothing || r < nroot && aft(hier, r)
            push!(live, [length(l.live) for l in hier.levels])
        end
        out = Dict{Any,Any}(:live => live, :lam => compute_lambda!(hier))
        stats = born === nothing ? nothing : copy(BA.STREAM_BORN[].stats)
        if mode === :stream
            for l in reverse(1:length(hier.levels)-1); BA.is_streamed(hier, l) && BA.stream_unconfigure!(hier, l); end
        end
        out[:born_stats] = stats
        # O twins compared on L1 only (a parent: kept and stored; a packed streamed leaf's O twins are scratch)
        for (il, lev) in enumerate(hier.levels), f in (il == 2 ? (:D, :S1, :S2, :S3, :Tau, :Ge, :phi, :Do, :S1o, :S2o, :S3o, :Tauo, :Geo) :
                                                                  (:D, :S1, :S2, :S3, :Tau, :Ge, :phi))
            a = Array(getfield(lev, f))
            out[(il - 1, f)] = Dict(lev.meta[s].origin => Float32[a[(Int(s) - 1) * lev.stride + ((k + lev.ng) * lev.nd + (j + lev.ng)) * lev.nd + i + lev.ng + 1]
                                    for k in 0:lev.B-1 for j in 0:lev.B-1 for i in 0:lev.B-1] for s in lev.live)
        end
        for (il, lev) in enumerate(hier.levels), q in 1:lev.nsp, (f, vec) in ((:sp, lev.sp), (:spr, lev.spr))     # species + sigma-delta residuals by block origin
            a = Array(vec[q])
            out[(il - 1, Symbol(f, q))] = Dict(lev.meta[s].origin => Float32[a[(Int(s) - 1) * lev.stride + ((k + lev.ng) * lev.nd + (j + lev.ng)) * lev.nd + i + lev.ng + 1]
                                    for k in 0:lev.B-1 for j in 0:lev.B-1 for i in 0:lev.B-1] for s in lev.live)
        end
        return out
    finally
        BA.clear_stream_born!(); BA.set_memory_mode!(:device); BA.stream_debug!(false)
    end
end
for BE in BACKENDS
    BE === :metal && continue
    @testset "M7 stream-born levels (regrid builds / migrates levels pool-less) [$BE]" begin
        for scheme in (:ctu, :rk2)
            kref = scheme === :rk2 ? (k -> k === :live || k === :born_stats || (k isa Tuple && k[2] in (:Do, :S1o, :S2o, :S3o, :Tauo, :Geo))) : (k -> k === :live || k === :born_stats)
            same(ref, str, tag) = begin
                @test str[:live] == ref[:live]
                ok = all(k -> kref(k) || ref[k] == str[k], keys(ref))
                ok || @info "M7 $tag" scheme [(k, maximum(o -> maximum(abs, ref[k][o] .- str[k][o]), keys(ref[k]))) for k in keys(ref) if k isa Tuple && keys(ref[k]) == keys(str[k]) && ref[k] != str[k]]
                @test ok
            end
            # (a) L2 EMPTY at the start, born at the first regrid under a streamed L1 (a leaf that becomes a parent: its packed host store has no ghost
            #     frames, so the born blocks are compared with the streamed run that builds L2 resident, not with the device run): L2 born pool-less
            ref = _sp_regrid_run(BE, :stream; levels = [1], scheme, hk = (; s2 = 0))
            @test ref[:live][end][3] > 0
            str = _sp_regrid_run(BE, :stream; levels = [1], scheme, hk = (; s2 = 0), born = (; budget = 0.0, forced = [2]))
            @test str[:born_stats][:born] >= 1
            same(ref, str, "born empty")
            # (b) L1 streamed (a parent), L2 resident and small: outgrows the tiny budget at a regrid -> migrated to the host; ≡ the DEVICE run
            devr = _sp_regrid_run(BE, :device; scheme, hk = (; s1 = 32, s2 = 16))
            @test length(unique(devr[:live])) > 1
            str = _sp_regrid_run(BE, :stream; levels = [1], scheme, hk = (; s1 = 32, s2 = 16), born = (; budget = 1.0e6))
            @test str[:born_stats][:migrated] >= 1
            same(devr, str, "migrate L2")
            # (c) nothing streamed up front: the budget moves L1 and L2 to the host at the regrids (≡ device)
            str = _sp_regrid_run(BE, :stream; levels = Int[], scheme, hk = (; s1 = 32, s2 = 16), born = (; budget = 1.0e6))
            @test str[:born_stats][:migrated] >= 1
            same(devr, str, "migrate L1+L2")
        end
    end
    # M10: a streamed LEAF becomes a parent at a regrid (L2 born under a packed streamed L1 whose frames carry no ghosts): with
    # BAM_FRESH_PGHOST=1 the re-stream unpacks it and the ghost exchange makes the children ≡ the device run
    BlockAMR.fresh_pghost() && @testset "M10 streamed leaf -> parent at regrid ≡ device (fresh parent ghosts) [$BE]" begin
        for scheme in (:ctu, :rk2), levels in ([1],)
            ref = _sp_regrid_run(BE, :device; scheme, hk = (; s2 = 0))
            @test ref[:live][end][3] > 0
            str = _sp_regrid_run(BE, :stream; levels, scheme, hk = (; s2 = 0))
            @test str[:live] == ref[:live]
            ok = all(k -> k === :live || k === :born_stats || (k isa Tuple && k[2] in (:Do, :S1o, :S2o, :S3o, :Tauo, :Geo)) || ref[k] == str[k], keys(ref))
            ok || @info "M10 leaf->parent" scheme levels [(k, maximum(o -> maximum(abs, ref[k][o] .- str[k][o]), keys(ref[k]))) for k in keys(ref) if k isa Tuple && keys(ref[k]) == keys(str[k]) && ref[k] != str[k]]
            @test ok
        end
    end
    # M17: a streamed level loses ALL its blocks at a regrid (L28: L18 20 -> 0), then is born again (stream-born) at a later one
    @testset "M17 streamed level emptied at a regrid (and its streamed parent flipped to a leaf), re-born later ≡ device [$BE]" begin
        for scheme in (:ctu, :rk2)
            polfn = (r, pol) -> r == 1 ? BlockRefinementPolicy(; dthresh = 1.0e9, nbuf = 2, every = 1, lmax = 2) : pol
            ref = _sp_regrid_run(BE, :device; scheme, nroot = 4, polfn)
            @test any(l -> l[3] == 0, ref[:live]) && ref[:live][end][3] > 0           # emptied, then re-born
            for levels in ([2], [1, 2])
                str = _sp_regrid_run(BE, :stream; levels, scheme, nroot = 4, polfn, born = (; budget = 0.0, forced = [2]))
                @test str[:live] == ref[:live]
                BlockAMR.fresh_pghost() || continue              # (the re-born blocks read the parent's FRESH ghosts only with BAM_FRESH_PGHOST=1, as in the M10 test)
                ok = all(k -> k === :live || k === :born_stats || (k isa Tuple && k[2] in (:Do, :S1o, :S2o, :S3o, :Tauo, :Geo)) || ref[k] == str[k], keys(ref))
                ok || @info "M17 emptied level" scheme levels [(k, maximum(o -> maximum(abs, ref[k][o] .- str[k][o]), keys(ref[k]))) for k in keys(ref) if k isa Tuple && keys(ref[k]) == keys(str[k]) && ref[k] != str[k]]
                @test ok
            end
        end
    end
    @testset "S7 regrid with streamed levels: gas + gravity W-cycle, topology changes, ≡ device [$BE]" begin
        ref = _sp_regrid_run(BE, :device)
        @test length(unique(ref[:live])) > 1                     # the topology does change
        for levels in ([2], [1], [1, 2])
            str = _sp_regrid_run(BE, :stream; levels)
            @test str[:live] == ref[:live]
            ok = all(k -> k === :live || ref[k] == str[k], keys(ref))
            ok || @info "regrid streamed" levels [(k, maximum(o -> maximum(abs, ref[k][o] .- str[k][o]), keys(ref[k]))) for k in keys(ref) if k isa Tuple && keys(ref[k]) == keys(str[k]) && ref[k] != str[k]]
            @test ok
        end
    end
    @testset "S7 regrid with streamed levels: RK2 (gaszoom-stream G1/G3) ≡ device [$BE]" begin
        ref = _sp_regrid_run(BE, :device; scheme = :rk2)
        @test length(unique(ref[:live])) > 1
        for levels in ([2], [1], [1, 2])
            str = _sp_regrid_run(BE, :stream; levels, scheme = :rk2)
            @test str[:live] == ref[:live]
            ok = all(k -> k === :live || (k isa Tuple && k[2] in (:Do, :S1o, :S2o, :S3o, :Tauo, :Geo)) || ref[k] == str[k], keys(ref))
            ok || @info "regrid streamed rk2" levels [(k, maximum(o -> maximum(abs, ref[k][o] .- str[k][o]), keys(ref[k]))) for k in keys(ref) if k isa Tuple && keys(ref[k]) == keys(str[k]) && ref[k] != str[k]]
            @test ok
        end
    end
    @testset "S7 regrid with streamed levels: HybridZoom dynamic regrid (L1 / L1+L2 streamed) within spread [$BE]" begin
        function hzrun(levels)
            BA.set_memory_mode!(isempty(levels) ? :device : :stream)
            try
                hz = _make_hz(BE; dyn = false)
                h = hz.hier; BA._ensure_all_tables!(h)
                for l in levels; BA.stream_level!(h, l; chunk_blocks = 4, K = 2); end
                a = 0.02
                for _ in 1:5; a *= 1.02; BA.hybrid_step!(hz, a); end
                x = BA.hybrid_positions(hz); live = [length(l.live) for l in h.levels]
                for l in reverse(levels); BA.stream_unconfigure!(h, l); end
                return x, live
            finally
                BA.set_memory_mode!(:device)
            end
        end
        x0, l0 = hzrun(Int[]); x1, _ = hzrun(Int[])
        sp = maximum(abs, x0 .- x1)
        for levels in ([1], [1, 2])
            xs, ls = hzrun(levels)
            d = maximum(abs, x0 .- xs)
            d <= max(10sp, 1e-5) || @info "HZ regrid streamed" BE levels d sp ls l0
            @test d <= max(10sp, 1e-5)
            @test ls == l0
        end
    end
end

# M11: a 4-level chain of streamed levels (L1 parent of L2 parent of L3): the mid-chain level is parent AND child; regrid with news at L2 and L3
for BE in BACKENDS
    BE === :metal && continue
    @testset "M11 4-level streamed chain, regrid ≡ device, packed parents ≡ unpacked [$BE]" begin
        withenv("BAM_FRESH_PGHOST" => "1") do
            for scheme in (:ctu, :rk2), levels in ([1, 2, 3], [1, 2])
                ref = _sp_regrid_run(BE, :device; scheme, hk = (; s1 = 32, s2 = 32, s3 = 32), lmax = 3, nroot = 4)
                @test length(unique(ref[:live])) > 1
                for pp in ("0", "1")
                    str = withenv(() -> _sp_regrid_run(BE, :stream; levels, scheme, hk = (; s1 = 32, s2 = 32, s3 = 32), lmax = 3, nroot = 4, debug = pp == "1"),
                                  "BAM_STREAM_PACKPARENT" => pp)
                    @test str[:live] == ref[:live]
                    ok = all(k -> k === :live || k === :born_stats || (k isa Tuple && k[2] in (:Do, :S1o, :S2o, :S3o, :Tauo, :Geo)) || ref[k] == str[k], keys(ref))
                    ok || @info "M11 chain" scheme levels pp [(k, maximum(o -> maximum(abs, ref[k][o] .- str[k][o]), keys(ref[k]))) for k in keys(ref) if k isa Tuple && keys(ref[k]) == keys(str[k]) && ref[k] != str[k]]
                    @test ok
                end
            end
        end
    end
end

# M11: gas + defer_tables (HybridZoom's :asyncregrid): fresh news only with BAM_FRESH_NEWS=1 / BAM_STREAM_PACKPARENT=1; the packed parent needs them
for BE in BACKENDS
    BE === :metal && continue
    @testset "M11 regrid with defer_tables: fresh news, packed parents ≡ device [$BE]" begin
        withenv("BAM_FRESH_PGHOST" => "1", "BAM_FRESH_NEWS" => "1") do
            for scheme in (:ctu, :rk2)
                hk = (; s1 = 32, s2 = 32, s3 = 32)
                ref = withenv(() -> _sp_regrid_run(BE, :device; scheme, hk, lmax = 3, nroot = 4, defer = true), "BAM_STREAM_PACKPARENT" => "0")
                for pp in ("0", "1")
                    str = withenv(() -> _sp_regrid_run(BE, :stream; levels = [1, 2, 3], scheme, hk, lmax = 3, nroot = 4, defer = true), "BAM_STREAM_PACKPARENT" => pp)
                    @test str[:live] == ref[:live]
                    ok = all(k -> k === :live || k === :born_stats || (k isa Tuple && k[2] in (:Do, :S1o, :S2o, :S3o, :Tauo, :Geo)) || ref[k] == str[k], keys(ref))
                    ok || @info "M11 defer fresh news" scheme pp [(k, maximum(o -> maximum(abs, ref[k][o] .- str[k][o]), keys(ref[k]))) for k in keys(ref) if k isa Tuple && keys(ref[k]) == keys(str[k]) && ref[k] != str[k]]
                    @test ok
                end
            end
        end
        # PACKPARENT alone (no BAM_FRESH_NEWS) implies the fresh news
        withenv("BAM_FRESH_PGHOST" => "1", "BAM_FRESH_NEWS" => "0") do
            hk = (; s1 = 32, s2 = 32, s3 = 32)
            ref = withenv(() -> _sp_regrid_run(BE, :device; hk, lmax = 3, nroot = 4, defer = true), "BAM_FRESH_NEWS" => "1", "BAM_STREAM_PACKPARENT" => "0")
            str = withenv(() -> _sp_regrid_run(BE, :stream; levels = [1, 2, 3], hk, lmax = 3, nroot = 4, defer = true), "BAM_STREAM_PACKPARENT" => "1")
            @test all(k -> k === :live || k === :born_stats || (k isa Tuple && k[2] in (:Do, :S1o, :S2o, :S3o, :Tauo, :Geo)) || ref[k] == str[k], keys(ref))
        end
    end
end

# M11: PACKED streamed parents (BAM_STREAM_PACKPARENT=1: B³ actives + the ghost-frame pool of the F blocks) ≡ unpacked streamed parents, bitwise,
# under the residency-debug poison (a ghost cell outside the F frames that is read turns into a NaN)
for BE in BACKENDS
    BE === :metal && continue
    @testset "M11 packed streamed parents ≡ unpacked (fresh parent ghosts, poison) [$BE]" begin
        withenv("BAM_FRESH_PGHOST" => "1") do
            for (kw, nsp, chem) in ((NamedTuple(), 0, nothing), ((; grav = false), 0, nothing))
                for (levels, chunk, K, nres) in (([1], 3, 2, 1), ([1, 2], 3, 2, 1), ([1, 2], 5, 3, 0))
                    ref = withenv(() -> _st_run(BE, :stream; parts = false, nsp, chem, levels, chunk, K, nres, debug = false, kw...)[1], "BAM_STREAM_PACKPARENT" => "0")
                    str = withenv(() -> _st_run(BE, :stream; parts = false, nsp, chem, levels, chunk, K, nres, debug = true, kw...)[1], "BAM_STREAM_PACKPARENT" => "1")
                    ok = all(k -> ref[k] == str[k], keys(ref))
                    ok || @info "M11 packed parent" kw levels chunk _st_maxdiff(ref, str)
                    @test ok
                end
            end
            ch = (a_value = 1 / 21, density_units = 1e-24, length_units = 3.0e21, time_units = 3.0e15, mode = :analytic_u16)
            withenv("BAM_TCMB_FLOOR" => "0") do
                ref = withenv(() -> _st_run(BE, :stream; parts = false, nsp = 2, chem = ch, levels = [1, 2])[1], "BAM_STREAM_PACKPARENT" => "0")
                str = withenv(() -> _st_run(BE, :stream; parts = false, nsp = 2, chem = ch, levels = [1, 2], debug = true)[1], "BAM_STREAM_PACKPARENT" => "1")
                ok = all(k -> ref[k] == str[k], keys(ref))
                ok || @info "M11 packed parent chem" _st_maxdiff(ref, str)
                @test ok
            end
        end
    end
end

# M8: byte inventory of the streamed machinery (host pools, chunk metadata, device tables)
for BE in BACKENDS
    BE === :metal && continue
    @testset "M8 stream_inventory counts the streamed machinery [$BE]" begin
        BA.set_memory_mode!(:stream)
        try
            hier = _st_hier(BE; nsp = 2)
            for l in 1:2; BA.stream_level!(hier, l; chunk_blocks = 8, K = 2, nresident = 0); end
            acc = BA.stream_inventory(hier; io = devnull)
            host(pfx) = sum(v[1] for (k, v) in acc if k == pfx || (endswith(pfx, "_") && occursin(pfx, k)); init = 0)
            nb1 = BA._nslot(hier.levels[2]); nb2 = BA._nslot(hier.levels[3])      # host slots (= live blocks on a compacted level; a seg layout adds segment headroom)
            # L1 is a parent (unpacked R + O twins, full frames), L2 a packed leaf: the parent's species pool alone is nsp x (2+2+4) B x stride per block
            if BA._st_packparent_on()       # M11: packed parent (B³ actives, both twins) + the F ghost-frame pool
                nF = BA._stream(hier.levels[2]).shared[:nF]
                @test 0 < nF <= nb1
                @test host("L1 host.pool.species") == nb1 * hier.levels[2].B^3 * 2 * (2 + 4 + 2)
                @test host("L1 host.pool.D") == nb1 * hier.levels[2].B^3 * sizeof(Float32)
                @test host("L1 host.pool.ghostF(M11)") == nF * hier.levels[2].stride * (12 * sizeof(Float32) + 2 * 2 * 2)
            else
                @test host("L1 host.pool.species") == nb1 * hier.levels[2].stride * 2 * (2 + 4 + 2)
                @test host("L1 host.pool.D") == nb1 * hier.levels[2].stride * sizeof(Float32)
            end
            @test host("L2 host.pool.D") == nb2 * hier.levels[3].B^3 * sizeof(Float32)      # packed leaf: B³ actives only
            @test sum(v[1] for (k, v) in acc if occursin("host.chunk.hm_blobs", k)) > 0
        finally
            BA.set_memory_mode!(:device)
        end
    end
end

# M12: host pools are released explicitly (CPU: emptied, so a stale use of a freed pool fails loudly); containers (dict / HostFB vectors) are walked
@testset "M12 _st_host_free! / _st_host_free_tree!" begin
    a = zeros(Float32, 16); BA._st_host_free!(nothing, a); @test isempty(a)
    d = Dict{Symbol,Any}(:x => ones(Float32, 4), :y => [zeros(UInt16, 3), zeros(UInt16, 2)])
    keep = ones(Float32, 5)
    BA._st_host_free_tree!(nothing, d); @test isempty(d[:x]) && all(isempty, d[:y])
    BA._st_host_free_tree!(nothing, nothing); @test length(keep) == 5
end
