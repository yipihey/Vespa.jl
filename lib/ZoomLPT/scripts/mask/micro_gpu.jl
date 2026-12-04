using LinearAlgebra
using CUDA, CUDA.CUFFT, Printf, FFTW
CUDA.allowscalar(false)
function tm(f, n=10); f(); CUDA.synchronize(); t = time(); for _ in 1:n; f(); end; CUDA.synchronize(); (time() - t) / n; end
for n in (256, 400, 512)
    x = CUDA.rand(Float32, n, n, n); p = plan_rfft(x); X = p * x; q = plan_brfft(X, n)
    t1 = tm(() -> p * x); t2 = tm(() -> (Y = copy(X); q * Y)); t3 = tm(() -> mul!(X, p, x))
    @printf("n=%d: rfft (alloc out) %.2f ms, copy+brfft %.2f ms, rfft into preallocated %.2f ms, bound %.2f ms\n", n, 1e3t1, 1e3t2, 1e3t3, 1e3 * (2 * 4 * n^3 * 2) / 700e9)
end
n = 400; A = rand(Float32, n, n, n); B = CUDA.zeros(Float32, n, n, n); P = CUDA.pin(A) ; pin = Array{Float32}(undef, n, n, n); CUDA.pin(pin); pin .= A
@printf("H2D pageable %.2f GB/s, pinned(registered copy) %.2f GB/s\n", 4n^3 / 1e9 / tm(() -> copyto!(B, A), 3), 4n^3 / 1e9 / tm(() -> copyto!(B, pin), 3))
y = CUDA.rand(Float32, n, n, n); @printf("broadcast y.+=y %.2f ms (bound %.2f)\n", 1e3 * tm(() -> (y .+= y)), 1e3 * 3 * 4 * n^3 / 700e9)
@printf("alloc+free 400^3 float32: %.3f ms\n", 1e3 * tm(() -> (z = CUDA.zeros(Float32, n, n, n); CUDA.unsafe_free!(z)), 20))
