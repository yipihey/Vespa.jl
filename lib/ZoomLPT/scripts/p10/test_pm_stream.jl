# P10: parent PM (pm_stream) tests.  (1) parity with gpu_periodic (same operator) on a synthetic IC; (2) chunked vs in-core and all3 vs seq (bit-close);
# (3) chunked with the Poisson solve done by StreamFFT (Path A/B) vs the CUFFT solve.
# usage: JULIA_CUDA_HARD_MEMORY_LIMIT=8GiB julia -t 8 --project=lib/ZoomLPT/scripts/p10 test_pm_stream.jl [N]
using CUDA, ZoomLPT, StreamFFT, FFTW, Printf, Random, Statistics, LinearAlgebra
const ZL = ZoomLPT
FFTW.set_num_threads(1)
N = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 128
L = 1.0; h = L / N; Ωm = 0.3099
function smoothfield(N, seed, amp)       # displacement-like field, rms amp (cells)
    Random.seed!(seed); F = fft(randn(N, N, N))
    for k in 1:N, j in 1:N, i in 1:N
        q = sqrt(min(i - 1, N - i + 1)^2 + min(j - 1, N - j + 1)^2 + min(k - 1, N - k + 1)^2) / N
        F[i, j, k] *= q == 0 ? 0 : exp(-(q / 0.08)^2) / q^1.2
    end
    f = real(ifft(F)); f .*= amp / std(f); f
end
S = Array{Float32}(undef, 3, N^3); P = similar(S)
for c in 1:3
    f = smoothfield(N, 100 + c, 3.0); S[c, :] = Float32.(vec(f))
    P[c, :] = 0.002f0 .* Float32.(vec(f)) .* 0.1f0 .+ 0f0
end
al = collect(range(1 / 201, 1 / 31; length = 21))
nodes = al
# (1) reference: gpu_periodic from the SAME state (x = q + s h, hi/lo)
q(i) = (i + 0.5) * h
X = Matrix{Float64}(undef, 3, N^3)
for k in 0:N-1, j in 0:N-1, i in 0:N-1
    e = i + 1 + N * j + N^2 * k
    X[1, e] = q(i) + S[1, e] * h; X[2, e] = q(j) + S[2, e] * h; X[3, e] = q(k) + S[3, e] * h
end
g = ZL.gpu_periodic(X, Float64.(P), fill(h^3, N^3); N, L, Ωm, a = al[1])
ZL.gpu_periodic_run!(g, al[2:end])
xr = ZL.gpu_periodic_positions(g); pr = ZL.gpu_periodic_momenta(g)
function run_pm(; kw...)
    pm = ZL.parent_pm(copy(S), copy(P); N, L, Ωm, a = al[1], kw...)
    t = @elapsed ZL.parent_pm_run!(pm, al)
    return pm, t
end
mind(a, b) = (d = abs.(a .- b); minimum(cat(d, L .- d; dims = 3); dims = 3)[:, :, 1])
function cmp(pm, label)
    x = ZL.parent_pm_positions(pm); p = ZL.parent_pm_state(pm)[2]
    dx = maximum(mind(Float64.(x), xr)) / h
    @printf "%-26s  max|dx| vs gpu_periodic = %.3e cell   max|dp|/rms p = %.3e\n" label dx maximum(abs.(Float64.(p) .- pr)) / sqrt(mean(abs2, pr))
    return x, p
end
# gpu_periodic's final state is after the last full KDK (p at a_N); parent_pm leaves p at a_N (kicked with k1 only) and x at a_N: same definition
pm1, t1 = run_pm(mesh_comps = :seq);   x1, p1 = cmp(pm1, "in-core seq")
pm2, t2 = run_pm(mesh_comps = :all3);  x2, p2 = cmp(pm2, "in-core all3")
pm2b, _ = run_pm(mesh_comps = :all3); x2b = ZL.parent_pm_positions(pm2b); p2b = ZL.parent_pm_state(pm2b)[2]
@printf "NOISE FLOOR (in-core all3 run twice, Float32-atomic order): max|dx| = %.3e cell, rms|dx| = %.3e, max|dp| = %.3e\n" maximum(mind(Float64.(x2b), Float64.(x2))) / h sqrt(mean(abs2, mind(Float64.(x2b), Float64.(x2)))) / h maximum(abs.(Float64.(p2b) .- Float64.(p2)))
@printf "in-core vs gpu_periodic rms|dx| = %.3e cell\n" sqrt(mean(abs2, mind(Float64.(x2), xr))) / h
ch = N^3 ÷ 7 + 3
pm3, t3 = run_pm(chunk = ch, mesh_comps = :all3); x3, p3 = cmp(pm3, "chunked all3")
pm4, t4 = run_pm(chunk = ch, mesh_comps = :seq);  x4, p4 = cmp(pm4, "chunked seq")
@printf "chunked(all3) vs in-core(all3): max|dx| = %.3e cell, max|dp| = %.3e\n" maximum(mind(Float64.(x3), Float64.(x2))) / h maximum(abs.(Float64.(p3) .- Float64.(p2)))
@printf "chunked(seq)  vs in-core(seq):  max|dx| = %.3e cell, max|dp| = %.3e\n" maximum(mind(Float64.(x4), Float64.(x1))) / h maximum(abs.(Float64.(p4) .- Float64.(p1)))
# (3) StreamFFT Poisson in the chunked path: phi = FFT^-1[-1/k^2 rho_hat]  via spectral_apply! with a filter
for (path, bud) in ((:A, 2^30), (:B, 2^23))
    eng = StreamFFT.Engine(Float32; budget = bud, path, chunk = path == :B ? 8 : 0)
    function poisson(phi, rho)
        ρ = Array{Float32}(rho) .- 1f0
        # spectral_apply!: filter k -> B(|k|) with physical k = 2pi|q|/h; B = -1/k^2 (k = 0 handled by the mean subtraction).
        out = StreamFFT.Out(phi; mult = StreamFFT.Mult(:id))
        StreamFFT.spectral_apply!(eng, ρ, [out]; h = h, filter = k -> k == 0 ? 0.0 : -1 / k^2)
    end
    pm5 = ZL.parent_pm(copy(S), copy(P); N, L, Ωm, a = al[1], chunk = ch, mesh_comps = :all3, poisson = poisson)
    t5 = @elapsed ZL.parent_pm_run!(pm5, al)
    x5 = ZL.parent_pm_positions(pm5); p5 = ZL.parent_pm_state(pm5)[2]
    @printf "chunked + StreamFFT path %s (used %s): max|dx| vs in-core all3 = %.3e cell, max|dp| = %.3e  (%.1f s)\n" path StreamFFT.last_path(eng) maximum(mind(Float64.(x5), Float64.(x2))) / h maximum(abs.(Float64.(p5) .- Float64.(p2))) t5
end
@printf "times: seq %.2f all3 %.2f chunked-all3 %.2f chunked-seq %.2f s (N=%d, %d nodes)\n" t1 t2 t3 t4 N length(al)
