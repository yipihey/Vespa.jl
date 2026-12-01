# ic-l29 Task B unit test (CPU, Float64): the level-streamed store reassembles to EXACTLY the in-memory NestedSources of tiered_sources_multi (mask tiers, 2 growth components,
# full and rmax-restricted), and write_deep_zoom_ics_levelstream writes the same file as write_deep_zoom_ics_streamed (h5 datasets bit-identical).
#   julia -t4 --project=../p10 test_levelstream.jl
using Test, KernelAbstractions, Random, FFTW, Statistics, HDF5
import ZoomLPT; const ZL = ZoomLPT; const DD = ZL.DeepDisp
include(joinpath(@__DIR__, "..", "p12", "tiered.jl")); include(joinpath(@__DIR__, "..", "icfast", "fastsrc.jl")); include(joinpath(@__DIR__, "..", "icfast", "levelstream.jl"))
include(joinpath(@__DIR__, "..", "icfast", "test_geo.jl"))
const LAW3 = (; c = zeros(2, 3)); const BF3 = [k -> 1.0, k -> 0.6 * exp(-(k / 0.4)^2)]
ZoomLPT.lin_Bfun(::typeof(LAW3), i::Int) = BF3[i]
@testset "levelstream == in-memory (mask tiers)" begin
    m = synth_music(; seed = 7); lmax = m.levelmax; L = m.boxlength
    q_ref = collect(ZL.music_level_center(m, lmax)); origin = ZL.lattice_origin(m, lmax); dxf = L / 2.0^lmax
    c6 = Int.(floor.(Float64.(origin.idx2) ./ 2 ./ 2^(lmax - 6)))
    cells = hcat([[c6[1] + i, c6[2] + j, c6[3] + k] for i in 0:1 for j in -1:0 for k in -1:1]...)
    mk = ZL.build_tier_mask(cells, 6; lmax, K=lmax - 6, dil=1, buf=1)
    rin = ZL.mask_rin!(Dict{Int,Any}(m.levelmin => 40 * dxf), mk)
    lays = music_layouts(m); D = 0.01; be = KernelAbstractions.CPU(); T = Float64
    geo = tiered_geometry(m; q_ref, origin, rin, smax = Inf)
    mkp(w) = (f, o) -> DD.deepdisp_provider_ka(lays; order = o, filter = f, backend = be, T, work = w)
    a = tiered_sources_multi([m], [geo]; q_ref, D, law = LAW3, make_provider = [mkp(DD.KAWork(be, T))])[1]
    for rmax in (Inf, 12 * dxf * 4)
        path = tempname() * ".h5"
        geo2 = tiered_geometry(m; q_ref, origin, rin, smax = Inf)
        levelstream_sources(m, geo2; q_ref, D, law = LAW3, make_provider = mkp(DD.KAWork(be, T)), path, rmax)
        b = ZL.levelstream_nested(path)
        if isinf(rmax)
            @test a.qrel == b.qrel && a.V == b.V && a.li == b.li && a.level_offsets == b.level_offsets && a.level_sizes == b.level_sizes && a.levels == b.levels && a.level_start == b.level_start
            @test all(a.psi[o] == b.psi[o] for o in 1:a.order) && a.bulk == b.bulk && a.order == b.order
        else
            keepmask = vec(sum(abs2, a.qrel; dims = 1)) .< rmax^2
            @test b.qrel == a.qrel[:, keepmask] && all(b.psi[o] == a.psi[o][:, keepmask] for o in 1:a.order) && b.bulk == a.bulk && b.V == a.V[keepmask]
            @test length(b.V) < length(a.V)
        end
        @info "levelstream store" rmax n = length(b.V) bytes = filesize(path)
        rm(path)
    end
end

@testset "levelstream ICs writer == write_deep_zoom_ics_streamed (real growth law)" begin
    include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
    m = synth_music(; seed = 11); lmax = m.levelmax; L = m.boxlength
    q_ref = collect(ZL.music_level_center(m, lmax)); origin = ZL.lattice_origin(m, lmax); dxf = L / 2.0^lmax
    c6 = Int.(floor.(Float64.(origin.idx2) ./ 2 ./ 2^(lmax - 6)))
    cells = hcat([[c6[1] + i, c6[2] + j, c6[3] + k] for i in 0:1 for j in -1:0 for k in -1:1]...)
    mk = ZL.build_tier_mask(cells, 6; lmax, K=lmax - 6, dil=1, buf=1)
    rin = ZL.mask_rin!(Dict{Int,Any}(m.levelmin => 40 * dxf), mk)
    bg, lt = load_lin13(); kt = exp.(lt.lnk[:m]); Din = ZL.lcdm_growth_ratio(200.0; Om = 0.3099)
    law = ode_law_all(lt; kband = (kt[1] * 1.0001, kt[end]), arange = (exp(lt.lna[1]), min(1 / 9, exp(lt.lna[end]))), nodes = 120, scale = Din)
    LT = ZL.LawTime(law, bg; order2 = true, kref = π / dxf)
    lays = music_layouts(m); be = KernelAbstractions.CPU(); T = Float64; a0 = 1 / 201; RT = 8 * 4 * dxf * 2
    geo = tiered_geometry(m; q_ref, origin, rin)
    mkp(w) = (f, o) -> DD.deepdisp_provider_ka(lays; order = o, filter = f, backend = be, T, work = w)
    src = tiered_sources_multi([m], [geo]; q_ref, D = Din, law, make_provider = [mkp(DD.KAWork(be, T))])[1]
    p1 = tempname() * ".h5"; p2 = tempname() * ".h5"; p3 = tempname() * ".h5"
    ZL.DZ2_CHUNK[] = 1 << 12
    r1 = ZL.write_deep_zoom_ics_streamed(p1, src, RT; a0, law = LT, origin, chunk = 1 << 12)
    levelstream_sources(m, tiered_geometry(m; q_ref, origin, rin); q_ref, D = Din, law, make_provider = mkp(DD.KAWork(be, T)), path = p2, rmax = Inf)
    r2 = ZL.write_deep_zoom_ics_levelstream(p3, p2, RT; a0, law = LT, origin, chunk = 1 << 12)
    @test r1.n == r2.n; @test r1.level == r2.level; @test r1.mean_psi == r2.mean_psi; @test r1.p_f0 == r2.p_f0; @test r1.x_c0 == r2.x_c0
    h5open(p1) do a; h5open(p3) do b
        for k in ("dxq", "prel", "level", "qidx"); @test read(a[k]) == read(b[k]); end
        for k in keys(HDF5.attributes(a)); k == "provenance" && continue; @test read(HDF5.attributes(a)[k]) == read(HDF5.attributes(b)[k]); end
    end; end
    # rmax = R_T store (the production setting: only the particle zone is kept) gives the same file
    p4 = tempname() * ".h5"; p5 = tempname() * ".h5"
    levelstream_sources(m, tiered_geometry(m; q_ref, origin, rin); q_ref, D = Din, law, make_provider = mkp(DD.KAWork(be, T)), path = p4, rmax = RT)
    ZL.write_deep_zoom_ics_levelstream(p5, p4, RT; a0, law = LT, origin, chunk = 1 << 12)
    h5open(p1) do a; h5open(p5) do b
        for k in ("dxq", "prel", "level", "qidx"); @test read(a[k]) == read(b[k]); end
    end; end
    @info "ICs file" n = r1.n store_full = filesize(p2) store_rmax = filesize(p4) ics = filesize(p1)
    foreach(rm, (p1, p2, p3, p4, p5))
end
