# Forced out-of-core check + zero-padding pruning measurement on a 512^3 padded Poisson-type problem (n=256 at offset 128).
#   julia --project=. -t 16 bench_ooc.jl [budget_MiB=512] [T=32]
using StreamFFT, CUDA, FFTW, Printf, LinearAlgebra, Random
include("gpumon.jl")
bud = (length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 512) * 2^20; T = (length(ARGS) >= 2 && ARGS[2] == "64") ? Float64 : Float32
n = (256, 256, 256); P = (512, 512, 512); off = (128, 128, 128)
Random.seed!(3); src = randn(T, n...)
mk() = vcat([Out(zeros(T, n...); mult=Mult(:grad, a), off) for a in 1:3], [Out(zeros(T, n...); mult=Mult(:tide, a, b), off) for (a, b) in ((1,1),(2,2),(3,3),(1,2),(1,3),(2,3))])
relmax(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
eA = StreamFFT.Engine(T; path=:A, budget=18 * 2^30); oA = mk()
spectral_apply!(eA, src, mk(); P, off, h=1.0)   # warm-up
mon = startmon()
tA = @elapsed spectral_apply!(eA, src, oA; P, off, h=1.0)
pkA = stopmon(mon)
@printf("Path A (in-core, 512^3 padded, 9 outputs): %.2f s, device peak %.2f GiB\n", tA, pkA)
for prune in (true, false)
    eB = StreamFFT.Engine(T; path=:B, budget=bud, prune=prune, verbose=true)
    spectral_apply!(eB, src, mk(); P, off, h=1.0); reset_stats!(eB)   # warm-up
    oB = mk(); mon = startmon()
    tB = @elapsed spectral_apply!(eB, src, oB; P, off, h=1.0)
    pk = stopmon(mon)
    err = maximum(relmax(a.dest, b.dest) for (a, b) in zip(oB, oA)); err2 = maximum(norm(a.dest .- b.dest) / norm(b.dest) for (a, b) in zip(oB, oA))
    @printf("Path B budget %d MiB prune=%s: %.2f s, device peak %.2f GiB (budget %.2f), max rel diff to A: %.2e (max-norm), %.2e (L2)\n", bud >> 20, prune, tB, pk, bud / 2^30, err, err2)
    StreamFFT.report(eB); flush(stdout)
end
