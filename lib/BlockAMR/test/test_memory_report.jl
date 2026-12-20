# test_memory_report.jl — memory_report: totals equal explicit sizeof sums over the live arrays (CPU, resident + streamed levels, streamed particles).
using Test
using BlockAMR
const BA = BlockAMR

function _mr_hier(; nsp = 2, B = 8, ng = 2, nb = 32)
    hier = AMRHierarchy(; nbase = (nb, nb, nb), B, ng, backend = :cpu, T = Float32, nsp, gamma = 5 / 3, cfl = 0.3, Lcap = 2, scheme = :ctu)
    init_base_level!(hier)
    for (l, side) in ((1, 32), (2, 32))
        plev = hier.levels[l]; Pp = Int(plev.P[1]); half = side ÷ 4; lo = Pp ÷ 2 - half; hi = Pp ÷ 2 + half
        parents = [s for s in plev.live if all(d -> lo <= Int(plev.meta[s].origin[d]) < hi, 1:3)]
        lev = BA.ensure_level!(hier, l)
        for p in parents, oz in (0, B ÷ 2), oy in (0, B ÷ 2), ox in (0, B ÷ 2); add_block!(hier, l, p, (ox, oy, oz); sync = false); end
        BA.sync_live!(lev)
    end
    for l in 0:2; build_level_tables!(hier, l); l >= 1 && build_cf_register!(hier, l); end
    for l in 1:2; BA.compact_level!(hier, l) && (build_level_tables!(hier, l); build_cf_register!(hier, l)); end
    return hier
end

@testset "memory_report" begin
    hier = _mr_hier()
    r = live_memory_report(hier; io = devnull, full = true)
    nb = sum(length(l.live) for l in hier.levels)
    @test r.blocks == nb
    @test r.active == nb * 8^3 && r.stored == nb * 12^3
    # resident hydro group = 12 gas arrays + nothing else, exactly
    hyd = sum(length(getfield(l, k)) * 4 for l in hier.levels for k in (:D, :S1, :S2, :S3, :Tau, :Ge, :Do, :S1o, :S2o, :S3o, :Tauo, :Geo))
    @test r.groups[:hydro][1] == hyd && r.groups[:hydro][2] == 0
    spc = sum((length(a) * 2 for l in hier.levels for a in l.sp); init = 0) + sum((length(a) * 2 for l in hier.levels for a in l.spo); init = 0) + sum((length(a) * 4 for l in hier.levels for a in l.spr); init = 0)
    @test r.groups[:species][1] == spc + 3 * 3 * 2 * 8   # + container pointer slots (sp, spo, spr vectors of nsp arrays per level)
    @test r.groups[:phi][1] == sum((length(l.phi) + length(l.rhs)) * 4 for l in hier.levels)
    @test r.groups[:dm][1] == sum(length(l.dm) * 4 for l in hier.levels)
    # streamed levels: host pools by array
    BA.set_memory_mode!(:stream)
    try
        h2 = _mr_hier()
        for l in 1:2; BA.stream_level!(h2, l; chunk_blocks = 8, K = 2, nresident = 0); end
        r2 = live_memory_report(h2; io = devnull, full = true)
        for l in 1:2
            ss = BA._stream(h2.levels[l + 1])
            @test sum(length(h) * sizeof(eltype(h)) for (k, h) in ss.host if BA._mr_gasgroup(k) === :hydro) ==
                  sum(BA._mr_level(h2.levels[l + 1], IdDict{Any,Bool}())[:hydro][1] for _ in 1:1)
        end
        pools = sum(length(h) * sizeof(eltype(h)) for l in 1:2 for (k, h) in BA._stream(h2.levels[l + 1]).host)
        hostg = sum((length(h) * sizeof(eltype(h)) for l in 1:2 for (k, h) in get(BA._stream(h2.levels[l + 1]).shared, :hostg, Dict{Symbol,Any}())); init = 0)
        g = r2.groups
        @test g[:hydro][1] + g[:species][1] + g[:phi][1] + g[:dm][1] >= pools      # + the resident level-0 arrays
        @test g[:frames][1] >= hostg
        @test r2.rss > 0 && r2.host_acc > 0
        io = IOBuffer(); csv = tempname()
        live_memory_report(h2; io, full = true, step = 3, z = 12.5, csv)
        BA.live_memory_report_step!(h2; mode = 1, step = 4, z = 12.0, csv, io)
        s = String(take!(io)); @test occursin("MEMSUM step 3", s) && occursin("MEMREPORT step 3", s) && count(==('\n'), s) <= 25 + 3
        @test length(readlines(csv)) == 3
    finally
        BA.set_memory_mode!(:device)
    end
    # M17: BAM_STREAM_HOSTMETA=0 / HOSTFB=0 (device face buffers): the report must not assume HostFB entries ("CuArray has no field host")
    BA.set_memory_mode!(:stream)
    try
        withenv("BAM_STREAM_HOSTMETA" => "0", "BAM_STREAM_HOSTFB" => "0") do
            h3 = _mr_hier()
            for l in 1:2; BA.stream_level!(h3, l; chunk_blocks = 8, K = 2, nresident = 0); end
            @test !any(x -> x isa BA.HostFB, Iterators.flatten(v isa Vector ? v : [v] for v in values(BA._stream(h3.levels[2]).fb)))
            r3 = live_memory_report(h3; io = devnull, full = true)
            @test r3.rss > 0 && r3.groups[:hydro][1] > 0
        end
    finally
        BA.set_memory_mode!(:device)
    end
    # DM: resident synthetic HybridZoom
    hz = BA._pcw_hz(:cpu; n = 600)
    rd = live_memory_report(hz.hier, hz; io = devnull)
    @test rd.dm.n == 600 && rd.dm.h >= 600 * 4 * (length(keys(hz.parts)) + 4)
end
