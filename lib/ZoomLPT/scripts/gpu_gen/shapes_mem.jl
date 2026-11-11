# GPU nLPT shapes only: time and memory.   julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen shapes_mem.jl <Np> <fast|lean> <ext> [order]
using CUDA, DiscoDJNative, FFTW, Statistics, Printf
using ZoomLPT
Np = parse(Int, ARGS[1]); mode = Symbol(ARGS[2]); ext = parse(Int, ARGS[3]); order = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 3
L = 1.0
CUDA.seed!(1)
w = CUDA.randn(Float32, Np, Np, Np)
kf = Float32(2π / L) .* Float32[i <= Np ÷ 2 ? i : i - Np for i in 0:Np-1]; kh = Float32(2π / L) .* Float32.(0:Np÷2)
k = sqrt.(reshape(CuArray(kh), :, 1, 1) .^ 2 .+ reshape(CuArray(kf), 1, :, 1) .^ 2 .+ reshape(CuArray(kf), 1, 1, :) .^ 2)
amp = ifelse.(k .== 0f0, 0f0, sqrt.(40f0 .* (max.(k, 1f0) ./ 20f0) .^ (-1.5f0) .* exp.(-(k ./ 3000f0) .^ 2) .* Float32(Np^3)))
δ = irfft(rfft(w) .* amp, Np); δ .*= Float32(0.6 / std(δ))
CUDA.unsafe_free!(w); CUDA.unsafe_free!(k); CUDA.unsafe_free!(amp)
dh = Array{Float64}(δ); CUDA.unsafe_free!(δ); CUDA.reclaim()
GC.gc()
println("pool before: ", CUDA.used_memory() / 2^30, " GiB used")
t = @elapsed (P = ZoomLPT.gpu_nlpt_shapes(dh; L, order, mode, ext); CUDA.synchronize())
@printf("shapes Np=%d order=%d mode=%s ext=%d: %.2f s; rms psi1 = %.4e ; device holds %.2f GiB\n", Np, order, mode, ext, t, sqrt(mean(abs2, P[1])), CUDA.used_memory() / 2^30)
P = nothing; CUDA.reclaim()
t = @elapsed (P2 = ZoomLPT.gpu_nlpt_shapes(dh; L, order, mode, ext); CUDA.synchronize())
@printf("second call: %.2f s\n", t)
