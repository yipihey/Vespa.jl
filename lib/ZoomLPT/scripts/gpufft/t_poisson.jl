using ZoomLPT, StreamFFT, CUDA, FFTW, LinearAlgebra, Random, Printf
const DD = ZoomLPT.DeepDisp
Random.seed!(1); N=32; δ = randn(N,N,N)
for (pad, taper) in ((0,0),(8,3))
    n=(N,N,N)
    DD.use_engine!(nothing); a = DD.poisson_all(δ, 0.5; pad, taper)
    DD.use_engine!(StreamFFT.Engine(Float64)); b = DD.poisson_all(δ, 0.5; pad, taper)
    @printf("pad=%d psi %.2e T %.2e\n", pad, norm(a[1].-b[1])/norm(a[1]), norm(a[2].-b[2])/norm(a[2]))
    for q in 1:6; @printf(" T%d %.2e", q, norm(a[2][:,:,:,q].-b[2][:,:,:,q])/norm(a[2][:,:,:,q])); end; println()
    for q in 1:3; @printf(" psi%d %.2e", q, norm(a[1][:,:,:,q].-b[1][:,:,:,q])/norm(a[1][:,:,:,q])); end; println()
end
