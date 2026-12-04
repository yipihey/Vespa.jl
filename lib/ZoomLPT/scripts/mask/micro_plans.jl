using CUDA, CUDA.CUFFT, Printf, LinearAlgebra
fr() = CUDA.available_memory() / 2^30
for n in (256, 304, 384, 432, 496, 504, 540, 648, 672, 720)
    x = CUDA.rand(Float32, n, n, n); X = CUDA.zeros(ComplexF32, n ÷ 2 + 1, n, n); f0 = fr()
    p = plan_rfft(x); f1 = fr(); q = plan_brfft(X, n); f2 = fr()
    @printf("n=%d: rfft plan workspace %.2f GiB, brfft plan %.2f GiB (driver free drop)\n", n, f0 - f1, f1 - f2)
    CUDA.unsafe_free!(x); CUDA.unsafe_free!(X)
end
