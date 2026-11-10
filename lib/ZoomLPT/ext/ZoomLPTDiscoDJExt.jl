# ZoomLPTDiscoDJExt — nLPT shape fields from DiscoDJNative (weak dependency of ZoomLPT).
#
# Provides the method `ZoomLPT.nlpt_shapes(delta; L, order)`.
#
# Convention (verified in test_generator.jl): `compute_core` returns real-space shape fields
# ψ_n (N,N,N,3) in the units of L (comoving h⁻¹Mpc) such that, for a linear field δ(x) at D = 1,
#     Ψ(q; D) = Σ_n Dⁿ ψ_n(q),     ∇_q·ψ_1 = −δ,
# ψ_n for n ≥ 2 follow the EdS recursion (so ψ_2 already contains the factor −3/7 and the
# transverse part is included, n ≥ 3).  The array index (i,j,k,c) has i ↔ x, j ↔ y, k ↔ z.
module ZoomLPTDiscoDJExt

using ZoomLPT
using DiscoDJNative, FFTW
const DJ = DiscoDJNative

function ZoomLPT.nlpt_shapes(delta::AbstractArray{Float64,3}; L::Real, order::Int)
    N = size(delta, 1)
    (size(delta, 2) == N && size(delta, 3) == N) || throw(ArgumentError("δ must be an N³ cube"))
    1 <= order <= 7 || throw(ArgumentError("order must be in 1:7"))
    K = DJ.nlpt_kernels(N, Float64(L))
    kf = DJ._kfull(N, Float64(L)); kh = DJ._khalf(N, Float64(L))
    invk = [ (k2 = kf[i]^2 + kf[j]^2 + kh[l]^2; k2 == 0 ? 0.0 : -1 / k2)
             for i in 1:N, j in 1:N, l in 1:N÷2+1]
    fphi = rfft(Array{Float64}(delta), [3, 1, 2]) .* invk       # ∇²φ = δ
    out = DJ.compute_core(fphi, K; n_order=order)
    return [Array{Float64,4}(out["psi_$n"]) for n in 1:order]
end

end # module
