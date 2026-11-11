# Accuracy of reduced de-aliasing grids ext < 3Np/2 in the GPU nLPT shapes (Float32), at Np=128.
#   julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen ext_accuracy.jl
using CUDA, DiscoDJNative, FFTW, Statistics, Printf
using ZoomLPT
Np = 128; L = 1.0
CUDA.seed!(2)
kmat = begin
    kf = Float32(2π / L) .* Float32[i <= Np ÷ 2 ? i : i - Np for i in 0:Np-1]; kh = Float32(2π / L) .* Float32.(0:Np÷2)
    sqrt.(reshape(CuArray(kh), :, 1, 1) .^ 2 .+ reshape(CuArray(kf), 1, :, 1) .^ 2 .+ reshape(CuArray(kf), 1, 1, :) .^ 2)
end
kNy = Float32(π * Np / L)
for (nm, slope, kc) in (("P~k^-2.5 unfiltered", -2.5f0, Inf), ("P~k^-2.5, filter k_c=0.4 kNy n=6", -2.5f0, 0.4f0 * kNy), ("P~k^-1.5 unfiltered (rough, worst)", -1.5f0, Inf))
    w = CUDA.randn(Float32, Np, Np, Np)
    amp = ifelse.(kmat .== 0f0, 0f0, sqrt.((max.(kmat, 1f0) ./ Float32(2π)) .^ slope .* Float32(Np^3)))
    δ = irfft(rfft(w) .* amp, Np); δ .*= Float32(0.5 / std(δ))
    dh = Array{Float64}(δ)
    ref = ZoomLPT.gpu_nlpt_shapes(dh; L, order = 3, k_c = kc, ext = 192, mode = :fast)
    rmsr = [sqrt(mean(abs2, r)) for r in ref]
    @printf("%s: rms psi1 %.3e psi2 %.3e psi3 %.3e (reference ext=192 = 3/2 rule)\n", nm, rmsr...)
    for ext in (128, 144, 160)
        P = ZoomLPT.gpu_nlpt_shapes(dh; L, order = 3, k_c = kc, ext, mode = :fast)
        @printf("   ext=%d: rms(Δpsi_n)/rms(psi_n): n=1 %.2e   n=2 %.2e   n=3 %.2e   max|Δpsi2|/rms %.2e max|Δpsi3|/rms %.2e\n", ext,
                (sqrt(mean(abs2, P[n] .- ref[n])) / rmsr[n] for n in 1:3)..., maximum(abs, P[2] .- ref[2]) / rmsr[2], maximum(abs, P[3] .- ref[3]) / rmsr[3])
        P = nothing; CUDA.reclaim()
    end
end
