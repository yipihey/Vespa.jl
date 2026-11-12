using StreamFFT, CUDA, FFTW, Random, Printf, LinearAlgebra
FFTW.set_num_threads(1)
relerr(a,b) = norm(a .- b)/norm(b)
for T in (Float32, Float64), N in (32, 64), path in (:A, :B)
    Random.seed!(1); A = randn(N, N+8, N-4)
    e = Engine(T; budget = 2^26, path, chunk = path==:B ? 5 : 0)
    X = rfft3(e, A); Xr = rfft(A)
    r = irfft3(e, X, N)
    @printf("%s N=%d %s: rfft err %.2e  irfft round-trip %.2e\n", T, N, path, relerr(X, Xr), relerr(r, A))
    C = randn(ComplexF64, N, N, N-4); Y = fft3(e, C); @printf("   c2c fwd %.2e", relerr(Y, fft(C))); Z = ifft3(e, Y); @printf(" inv %.2e\n", relerr(Z, C))
end
