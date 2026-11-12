# StreamFFT vs FFTW accuracy + throughput, both paths.   julia --project=. -t 16 bench_fft.jl SIZES(comma) T(32|64) paths(AB) [budgetGiB]
using StreamFFT, CUDA, FFTW, Printf, LinearAlgebra, Random
FFTW.set_num_threads(1)
sizes = parse.(Int, split(ARGS[1], ',')); T = ARGS[2] == "32" ? Float32 : Float64; paths = ARGS[3]
bud = length(ARGS) >= 4 ? round(Int, parse(Float64, ARGS[4]) * 2^30) : nothing
for N in sizes
    Random.seed!(N); A = randn(T, N, N, N)
    tref = @elapsed Xr = rfft(Float64.(A))      # Float64 reference (FFTW, 1 thread)
    for pc in paths
        path = pc == 'A' ? :A : :B
        e = StreamFFT.Engine(T; path, budget = bud)
        est = StreamFFT.estimate_bytes(e, (N,N,N), (N,N,N), 1)
        if path == :A && est.devA > e.budget; @printf("%s N=%d path A: needs ~%.1f GB > budget %.1f GB, skipped\n", T, N, est.devA/2^30, e.budget/2^30); continue; end
        X = rfft3(e, A); GC.gc()                                             # warm-up
        reset_stats!(e)
        t = @elapsed X = rfft3(e, A)
        err = norm(X .- Xr) / norm(Xr)
        t2 = @elapsed B = irfft3(e, X, N)
        err2 = norm(B .- A) / norm(A)
        @printf("%s N=%4d path %s: rfft rel err vs FFTW64 %.2e (%.2fs, FFTW1 %.1fs) | round trip %.2e (%.2fs)\n", T, N, StreamFFT.last_path(e), err, t, tref, err2, t2)
        StreamFFT.report(e); flush(stdout)
        X = nothing; B = nothing; GC.gc(); CUDA.reclaim()
    end
    Xr = nothing; A = nothing; GC.gc()
end
