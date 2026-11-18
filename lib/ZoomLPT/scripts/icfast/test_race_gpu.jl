# P18: regression tests for the IC-fast "warm-up race" (IC_fast4.md §11).  GPU; ~2 min.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=8GiB julia -t 8 --project=../p10 test_race_gpu.jl
# (1) CUFFT handles released from another task are ordered (StreamFFTCUDAExt): same-key plans executed and dropped on a second task while the main
#     task transforms the same size give bit-identical results (the unordered CUDA.jl default corrupts them; counted, not gated);
# (2) a DeepDisp KA chain on a second task while the owning task is alive is an ERROR (shared routing globals), and works once ownership is handed over.
using Test
include(joinpath(@__DIR__, "race_repro.jl"))
CUDA.functional() || (println("no functional GPU"); exit(77))
ext = Base.get_extension(StreamFFT, :StreamFFTCUDAExt)
@testset "IC-fast warm-up race regressions" begin
    @testset "CUFFT handle release ordered across tasks (conv-sized Float64 grids)" begin
        n = (288, 288, 288); Random.seed!(1); x = CuArray(randn(n...)); ref = Array(plan_rfft(x) * x)
        function trial(safe; iters=24)
            ext.CUFFT_SAFE_RELEASE[] = safe; stop = Ref(false)
            t = Threads.@spawn load_fft(stop, [(n[3], n[2], n[1])])
            sleep(1.0); bad = 0
            for _ in 1:iters; X = plan_rfft(x) * x; bad += Array(X) != ref; X = nothing; GC.gc(false); end
            stop[] = true; fetch(t); ext.CUFFT_SAFE_RELEASE[] = true
            return bad
        end
        nb = trial(false); @info "corrupted transforms with CUDA.jl's unordered handle release" nb
        @test trial(true) == 0
    end
    @testset "DeepDisp KA chains: one owning task at a time" begin
        lev, L, xs = _ka_hierarchy()
        DDk.ka_release_owner!()
        run_chain(CUDABackend(), Float32, lev, L, xs; order=2, filter=nothing)          # the main task owns the sweep
        t = Threads.@spawn try; run_chain(CUDABackend(), Float32, lev, L, xs; order=2, filter=nothing); :ran; catch e; e; end
        r = fetch(t); @test r isa ErrorException && occursin("owns the sweep", r.msg)
        DDk.ka_release_owner!()
        t2 = Threads.@spawn (run_chain(CUDABackend(), Float32, lev, L, xs; order=2, filter=nothing); :ran)
        @test fetch(t2) === :ran                                                         # handed over explicitly
        @test (run_chain(CUDABackend(), Float32, lev, L, xs; order=1, filter=nothing); true)   # the main task again: the spawned owner has finished
    end
end
