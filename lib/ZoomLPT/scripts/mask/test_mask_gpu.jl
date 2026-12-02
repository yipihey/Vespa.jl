# ic-l29: mask-tier sources: (1) tiered_geometry/tiered_sources_geo == tiered_sources (bit-identical selection and arithmetic, CPU F64),
# (2) CUDA Float32 provider vs the CPU Float64 oracle on the SAME mask geometry (selection bit-identical, psi within the Float32 chain tolerance).
#   JULIA_CUDA_HARD_MEMORY_LIMIT=6GiB flock /zpool/nvme/data/tabel_scratch/gpu.lock numactl --cpunodebind=6 --preferred=6 julia -t 8 --project=../p10 test_mask_gpu.jl [cuda]
using Test, KernelAbstractions, CUDA, Random, FFTW, Statistics
import ZoomLPT; const ZL = ZoomLPT; const DD = ZL.DeepDisp
include(joinpath(@__DIR__, "..", "p12", "tiered.jl")); include(joinpath(@__DIR__, "..", "icfast", "fastsrc.jl"))
include(joinpath(@__DIR__, "..", "icfast", "test_geo.jl"))
relerr(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
@testset "mask tiers: geo == tiered_sources; CUDA F32 vs CPU F64" begin
    m = synth_music(); lmax = m.levelmax; L = m.boxlength
    q_ref = collect(ZL.music_level_center(m, lmax)); origin = ZL.lattice_origin(m, lmax); dxf = L / 2.0^lmax
    c6 = Int.(floor.(Float64.(origin.idx2) ./ 2 ./ 2^(lmax - 6)))
    cells = hcat([[c6[1] + i, c6[2] + j, c6[3] + k] for i in 0:1 for j in -1:0 for k in -1:1]...)
    mk = ZL.build_tier_mask(cells, 6; lmax, K=lmax - 6, dil=1, buf=1)
    rin = ZL.mask_rin!(Dict{Int,Any}(m.levelmin => 40 * dxf), mk)
    D = 0.01; lays = music_layouts(m); filt = k -> 1 + 0.3 * tanh(log(k + 1e-3))
    geo = tiered_geometry(m; q_ref, origin, rin)
    @test isapprox(sum(length(g.sel) * g.dx^3 for g in geo), L^3; rtol=1e-12)
    for (order, filter) in ((2, nothing), (1, filt))
        mkp(be, T) = DD.deepdisp_provider_ka(lays; order, filter, backend=be, T)
        old = tiered_sources(m, order == 2 ? m : nothing; q_ref, D, provider=mkp(KernelAbstractions.CPU(), Float64), origin, rin)
        new = tiered_sources_geo(m, geo; q_ref, D, provider=mkp(KernelAbstractions.CPU(), Float64), order)
        @test new.qrel == old.qrel && new.V == old.V && new.li == old.li && all(new.psi[o] == old.psi[o] for o in 1:order)
        "cuda" in ARGS || continue
        gpu = tiered_sources_geo(m, geo; q_ref, D, provider=mkp(CUDABackend(), Float32), order)
        @test gpu.qrel == new.qrel && gpu.V == new.V && gpu.li == new.li
        for o in 1:order
            e = relerr(gpu.psi[o], new.psi[o]); @info "mask tiers CUDA F32 vs CPU F64" order o e n = length(new.V)
            @test e < 5e-5
        end
        @test relerr(gpu.delta, new.delta) < 1e-6
    end
end
