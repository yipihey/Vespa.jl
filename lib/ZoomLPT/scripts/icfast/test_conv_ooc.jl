# IC-fast 4: the out-of-core device convolution (musicconv.jl: StreamFFT Path B Float64 + _conv_ooc_k!, the splice folded into one spectrum) vs the
# in-core convolution on a real MUSIC noise dump: every level after the top grid forced out of core, compared level by level (both TFs) on the TF grid
# and after music_conv_finish.  Also the planner (ic_layout / ic_plan) on the dump's layout.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB numactl --cpunodebind=6 --preferred=6 julia -t 16 --project=../p10 test_conv_ooc.jl <noise_dump_dir> [level]
using Test, CUDA, KernelAbstractions, Printf
import ZoomLPT; const ZL = ZoomLPT; const DD = ZL.DeepDisp
dir = ARGS[1]
relmax(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
@testset "IC-fast 4: out-of-core convolution == in-core (real noise dump $(basename(dirname(dir))))" begin
    t0 = time(); a = DD.music_conv(dir; backend=CUDABackend(), T=Float64, wait=false); ta = time() - t0
    t0 = time(); b = DD.music_conv(dir; backend=CUDABackend(), T=Float64, wait=false, ooc_force=true); tb = time() - t0
    @info "times" in_core = ta ooc = tb a.times b.times
    for t in 1:a.ntf, l in sort(collect(keys(a.data[t])))
        e = relmax(b.data[t][l], a.data[t][l])
        @test e < 1e-11
        @info @sprintf("TF %d level %d: max |ooc - incore| / max |incore| = %.2e", t, l, e)
    end
    fa = DD.music_conv_finish(a.meta, a.data[1]); fb = DD.music_conv_finish(b.meta, b.data[1])
    for l in sort(collect(keys(fa))); @test relmax(fb[l], fa[l]) < 1e-11; end
end
if length(ARGS) >= 2
    lev = parse(Int, ARGS[2])
    @testset "planner on the dump layout" begin
        lay = ZL.ic_layout_meta(dir; level=lev); p = ZL.ic_plan(lay); ZL.print_plan(p)
        @test p.level == lev && length(p.stages) == 5
    end
end
