# IC-fast GPU unit tests: the KA DeepDisp chain on CUDA (Float32 fields, CUFFT) vs the CPU Float64 oracle (= solve_deep to 1e-13, test/test_deepdisp_ka.jl);
# the out-of-core fallback (StreamFFT host path) vs the resident path; prolong_ka CUDA vs CPU.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=8GiB numactl --cpunodebind=6 --preferred=6 julia -t 8 --project=../p10 test_ka_gpu.jl
using Test, CUDA, KernelAbstractions, StreamFFT, FFTW, LinearAlgebra, Random, Statistics, Printf
import ZoomLPT; const DDk = ZoomLPT.DeepDisp
include(joinpath(@__DIR__, "..", "..", "test", "test_deepdisp_ka.jl"))      # also re-runs the CPU parity test set
FFTW.set_num_threads(4)

relerr(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
function run_chain(be, T, lev, L, xstar; order, filter)
    lmax = lev[end].l; cidx(lv) = Tuple(Int((xstar[d] >> (lmax - lv.l)) - lv.start[d]) + 1 for d in 1:3)
    w = DDk.KAWork(be, T); hmin = L / 2.0^lmax
    ftab = DDk._filter_table(w, filter, 2π / L * 0.5, sqrt(3.0) * π / hmin * 1.01)
    s, ψ, ψ2 = DDk.ka_root!(w, lev[1], lev[2], L, cidx(lev[1]); order, filter, ftab)
    out = Any[(ψ, ψ2, copy(s.V), copy(s.V2))]
    for k in 2:length(lev)
        child = k < length(lev) ? lev[k+1] : nothing
        s, ψ, ψ2 = DDk.ka_level!(w, s, lev[k], child, L, cidx(lev[k]); order, ftab, filter_B0=(filter === nothing ? 1.0 : filter(0.0)))
        push!(out, (ψ, ψ2, copy(s.V), copy(s.V2)))
    end
    return out, w
end

@testset "deepdisp KA chain: CUDA Float32 vs CPU Float64" begin
    lev, L, xstar = _ka_hierarchy(; N=64, nf=64, nlev=5, seed=3)
    DDk.use_engine!(StreamFFT.Engine(Float32; budget=2 * 2^30))
    filt = k -> 1 + 0.3 * tanh(log(k + 1e-3))
    for (order, filter) in ((2, nothing), (1, filt))
        ref, _ = run_chain(KernelAbstractions.CPU(), Float64, lev, L, xstar; order, filter)
        gpu, wg = run_chain(CUDABackend(), Float32, lev, L, xstar; order, filter)
        for k in 1:length(lev)
            eψ = relerr(gpu[k][1], ref[k][1]); eV = relerr(gpu[k][3], ref[k][3])
            @test eψ < 2e-6
            @test eV < 2e-6
            if order == 2
                e2 = relerr(gpu[k][2], ref[k][2]); @test e2 < 5e-6
                @printf("order 2 level %d: psi %.2e V %.2e psi2 %.2e\n", lev[k].l, eψ, eV, e2)
            else
                @printf("order 1 level %d: psi %.2e V %.2e\n", lev[k].l, eψ, eV)
            end
        end
        order == 2 && println("KA GPU profile: ", Dict(k => round(v, digits=3) for (k, v) in wg.prof))
        # out-of-core fallback: every padded solve through the StreamFFT engine (host), forced Path B
        old = DDk.KA_FFT_BUDGET[]; DDk.KA_FFT_BUDGET[] = 0.0
        DDk.use_engine!(StreamFFT.Engine(Float32; budget=64 * 2^20, path=:B))
        hst, _ = run_chain(CUDABackend(), Float32, lev, L, xstar; order, filter)
        DDk.KA_FFT_BUDGET[] = old; DDk.use_engine!(StreamFFT.Engine(Float32; budget=2 * 2^30))
        for k in 2:length(lev)
            e = relerr(hst[k][1], ref[k][1]); @test e < 2e-6
            @printf("  out-of-core path, order %d level %d: psi %.2e vs CPU f64\n", order, lev[k].l, e)
        end
    end
end

@testset "prolong_ka: CUDA vs CPU, and accuracy on a smooth field" begin
    Random.seed!(2)
    c = DDk.DLevel(10, (100, 120, 140), (40, 44, 48), zeros(0, 0, 0)); f = DDk.DLevel(11, (220, 260, 300), (40, 40, 40), zeros(0, 0, 0))
    kv = (0.07, -0.05, 0.11)                                                       # radians per coarse cell
    A = [sin(kv[1] * (c.start[1] + i - 0.5) + kv[2] * (c.start[2] + j - 0.5) + kv[3] * (c.start[3] + k - 0.5) + 0.2q) for i in 1:c.n[1], j in 1:c.n[2], k in 1:c.n[3], q in 1:2]
    wc = DDk.KAWork(KernelAbstractions.CPU(), Float64); wg = DDk.KAWork(CUDABackend(), Float32)
    pc = DDk.prolong_ka(wc, A, c, f; m=8); pg = Array(DDk.prolong_ka(wg, CuArray(Float32.(A)), c, f; m=8))
    ex = [sin(kv[1] * ((f.start[1] + i - 0.5) / 2) + kv[2] * ((f.start[2] + j - 0.5) / 2) + kv[3] * ((f.start[3] + k - 0.5) / 2) + 0.2q) for i in 1:f.n[1], j in 1:f.n[2], k in 1:f.n[3], q in 1:2]
    @test relerr(pg, pc) < 1e-6
    @test maximum(abs.(pc .- ex)) < 1e-8
    @printf("prolong_ka: CUDA vs CPU %.2e ; CPU vs exact (k dx = 0.14) %.2e\n", relerr(pg, pc), maximum(abs.(pc .- ex)))
end
