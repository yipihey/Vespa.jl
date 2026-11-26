# IC-fast 5: the device routing counts cuFFT's work areas (allocated outside the CUDA.jl pool): DeepDisp._iso_card_ok / ZoomLPTCUDAExt.cufft_work.
# (1) cufftEstimateMany work sizes of the resident pruned / full solves at the level-26 ... level-29 grid sizes (printed: the planner's model);
# (2) a solve that fits the pool but not the card (KA_CARD forced small) is rerouted (parity path) and agrees with the resident solve.
#   flock /zpool/nvme/data/tabel_scratch/gpu.lock env JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB julia --project=../p10 test_cardroute_gpu.jl
using Test, CUDA, KernelAbstractions, Printf
import ZoomLPT; const DD = ZoomLPT.DeepDisp
ext = Base.get_extension(ZoomLPT, :ZoomLPTCUDAExt)
@testset "IC-fast 5: cuFFT work areas in the device routing" begin
    for (P, n3) in ((820, 410), (1160, 580), (1584, 792), (2016, 1008), (3120, 1560))
        wp = ext.cufft_work(Float32, (P, P, P), n3, true); wf = ext.cufft_work(Float32, (P, P, P), n3, false)
        X = 8.0 * (P ÷ 2 + 1) * P * P
        @info @sprintf("P = %d: pruned work %.2f GiB (%.2f x the half spectrum), full 3-D %.2f GiB; resident pool %.2f GiB", P, wp / 2^30, wp / X, wf / 2^30, DD._iso_bytes(Float32, (P, P, P)) / 2^30)
        @test wp > 0
    end
    @test DD.CUFFT_WORK[](Float32, (1160, 1160, 1160), 580, true) == ext.cufft_work(Float32, (1160, 1160, 1160), 580, true)
    @test DD.KA_CARD[]() == Float64(CUDA.total_memory())
    w = DD.KAWork(CUDABackend(), Float32); n = (48, 40, 44); pad = 24
    src = CuArray(randn(Float32, n...)); ftab = DD._NOFILT(w)
    solve() = (d = [CUDA.zeros(Float32, n...) for _ in 1:3]; DD._iso_ka!(w, [(d[a], 1, a, 0, 1.0, 1.0, false) for a in 1:3], src, pad, 0.5; ftab); Array.(d))
    a = solve(); empty!(DD.CARD_REROUTED)
    @test isempty(DD.CARD_REROUTED)
    old = DD.KA_CARD[]; DD.KA_CARD[] = () -> 1.0
    b = try; solve(); finally; DD.KA_CARD[] = old; end
    @test !isempty(DD.CARD_REROUTED)
    @test maximum(maximum(abs.(a[k] .- b[k])) / maximum(abs.(a[k])) for k in 1:3) < 1e-5
    DD._ka_release!(w)
end
