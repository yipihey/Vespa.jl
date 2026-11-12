# GPU DeepDisp (StreamFFT) vs the FFTW reference on a small synthetic 3-level hierarchy; run by test/test_deepdisp.jl in the gpufft environment.
using Test, Random, LinearAlgebra, FFTW, Statistics
using ZoomLPT, StreamFFT, CUDA
const DD = ZoomLPT.DeepDisp
FFTW.set_num_threads(1)
relerr(a, b) = norm(a .- b) / norm(b)
function smooth(n, seed; kc=0.3)
    Random.seed!(seed); F = fft(randn(n, n, n))
    for k in 1:n, j in 1:n, i in 1:n
        q = sqrt(min(i - 1, n - i + 1)^2 + min(j - 1, n - j + 1)^2 + min(k - 1, n - k + 1)^2) / n
        F[i, j, k] *= q == 0 ? 0 : exp(-(q / kc)^2) / q^1.5
    end
    return real(ifft(F)) .* 20
end
lv = [DD.DLevel(5, (0, 0, 0), (32, 32, 32), smooth(32, 1)), DD.DLevel(6, (12, 12, 12), (40, 40, 40), smooth(40, 2, kc=0.4)), DD.DLevel(7, (44, 44, 44), (40, 40, 40), smooth(40, 3, kc=0.4))]
c = lv[end]; xs = Int64.(c.start) .+ c.n .÷ 2
cidx(l) = Tuple(Int((xs[d] >> (7 - l.l)) - l.start[d]) + 1 for d in 1:3)
function run(eng)
    DD.use_engine!(eng)
    try
        r = DD.deep_root(lv[1], 10.0, cidx(lv[1])); out = [r]
        for k in 2:3; push!(out, DD.deep_step(out[end], lv[k-1], lv[k], 10.0, cidx(lv[k]))); end
        return out
    finally; DD.use_engine!(nothing); end
end
ref = run(nothing)
@testset "DeepDisp GPU vs CPU (synthetic 3 levels)" begin
    for (T, tol) in ((Float64, 1e-9), (Float32, 5e-5)), (path, bud) in ((:A, 2^28), (:B, 2^22))
        eng = StreamFFT.Engine(T; budget=bud, path, chunk=path == :B ? 6 : 0)
        got = run(eng)
        for (a, b) in zip(got, ref)
            @test relerr(a.ψ, b.ψ) < tol; @test relerr(a.T, b.T) < tol; @test relerr(a.ψ2, b.ψ2) < tol; @test relerr(a.S, b.S) < tol
        end
        @test StreamFFT.last_path(eng) == path
    end
end
