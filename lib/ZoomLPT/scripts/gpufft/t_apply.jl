using StreamFFT, CUDA, FFTW, Random, Printf, LinearAlgebra
FFTW.set_num_threads(1)
relerr(a,b) = norm(a .- b)/norm(b)
Random.seed!(2)
n = (20, 24, 18); P = (40, 48, 36); off = (10, 12, 9); h = 0.37
src = randn(n...)
filt = k -> 1/(1+(k/3)^2)
function mkouts(m)
    [Out(zeros(m...); mult=Mult(:grad, 1; coef=0.7), off=off), Out(zeros(m...); mult=Mult(:tide, 1, 3), off=off),
     Out(zeros(m...); mult=Mult(:id), Q=(60, 72, 54), off=(15, 18, 13))]
end
for filter in (nothing, filt)
  ref = mkouts(n); spectral_apply!(Engine(Float64; path=:cpu), src, ref; P, off, h, filter)
  for T in (Float64, Float32), path in (:A, :B), prune in (true, false)
    o = mkouts(n); e = Engine(T; path, prune, chunk = path==:B ? 7 : 0, budget=2^27)
    spectral_apply!(e, src, o; P, off, h, filter)
    @printf("filter=%s %s %s prune=%s: errs %s\n", filter===nothing, T, path, prune, join([@sprintf("%.1e", relerr(a.dest, b.dest)) for (a,b) in zip(o, ref)], " "))
  end
end
