# ZoomLPTGPUShapesExt — nLPT shape fields on the GPU (Float32) from DiscoDJNative's CUDA path.  Loaded when both CUDA and
# DiscoDJNative are present (WP-K, Np = 512 table generation: the CPU Float64 nLPT would take too long and too much memory).
#
#   gpu_nlpt_shapes(delta; L, order, k_c, n, ext) -> Vector{CuMatrix{Float32}}   (order entries, each Np³×3, e = i + Np(j−1) + Np²(k−1))
#
# Same mathematics and convention as ZoomLPTDiscoDJExt (φ̂ = δ̂/(−k²), ψ_n from `compute_core`), including the optional spectral
# super-Gaussian filter W(k) = exp(−(k/k_c)^n) applied to δ̂ before the nLPT (here directly in k-space).  `ext` is the de-aliasing
# grid (default 3Np/2, the exact 3/2 rule; a smaller ext, down to Np, saves memory at the price of some aliasing).
module ZoomLPTGPUShapesExt

using ZoomLPT, CUDA, DiscoDJNative
const DJ = DiscoDJNative

function ZoomLPT.gpu_nlpt_shapes(delta::AbstractArray{<:Real,3}; L::Real, order::Int, k_c::Real = Inf, n::Real = 4.0,
                                 ext::Int = 3 * size(delta, 1) ÷ 2, mode::Symbol = :fast)
    N = size(delta, 1)
    1 <= order <= 3 || throw(ArgumentError("GPU shapes: order must be 1:3"))
    K = DJ.to_gpu(DJ.nlpt_kernels(N, Float32(L); T = Float32, ext))
    kf = CuArray(DJ._kfull(N, Float32(L))); kh = CuArray(DJ._khalf(N, Float32(L)))
    k2 = reshape(kf, N, 1, 1) .^ 2 .+ reshape(kf, 1, N, 1) .^ 2 .+ reshape(kh, 1, 1, N ÷ 2 + 1) .^ 2
    fphi = DJ._rfftn(CuArray{Float32}(delta))
    if !isinf(k_c)
        kc = Float32(k_c); nn = Float32(n)
        fphi .*= exp.(-(sqrt.(k2) ./ kc) .^ nn)
    end
    fphi .*= ifelse.(k2 .== 0f0, 0f0, -1f0 ./ k2)
    CUDA.unsafe_free!(k2)
    out = DJ.compute_core(fphi, K; n_order = order, mode)
    CUDA.unsafe_free!(fphi)
    P = CuMatrix{Float32}[]
    for i in 1:order
        psi = out["psi_$i"]
        push!(P, reshape(psi, N^3, 3))
        delete!(out, "psi_$i")
    end
    return P
end

end # module
