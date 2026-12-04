using CUDA, CUDA.CUFFT, Printf, LinearAlgebra
function tm(f, n=5); f(); CUDA.synchronize(); t = time(); for _ in 1:n; f(); end; CUDA.synchronize(); (time() - t) / n; end
for n in (256, 288, 320, 360, 384, 392, 400, 432, 448, 480, 500, 504, 512, 540, 576, 640, 648, 672, 720, 768)
    x = CUDA.rand(Float32, n, n, n); p = plan_rfft(x); X = p * x; q = plan_brfft(X, n)
    t1 = tm(() -> mul!(X, p, x)); t2 = tm(() -> (Y = copy(X); q * Y))
    @printf("n=%d: rfft %.2f ms  copy+brfft %.2f ms   (n^3 = %.1f Mcells -> %.2f ns/cell)\n", n, 1e3t1, 1e3t2, n^3 / 1e6, 1e9 * t1 / n^3); CUDA.unsafe_free!(x); CUDA.unsafe_free!(X)
end
