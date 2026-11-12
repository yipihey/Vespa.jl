# Transform larger than GPU memory through Path B.   julia --project=. -t 16 bench_large.jl N kind(r2c|c2c) [budget_GiB=18]
using StreamFFT, CUDA, FFTW, Printf, LinearAlgebra, Random
include("gpumon.jl")
N = parse(Int, ARGS[1]); kind = ARGS[2]; bud = round(Int, (length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 18.0) * 2^30)
T = Float32; rd() = parse(Int, split(read(`grep VmHWM /proc/self/status`, String))[2]) / 2^20
mon = startmon()
e = StreamFFT.Engine(T; path=:B, budget=bud, verbose=true)
real_in = kind == "r2c"
@printf("N=%d %s: input %.1f GiB, spectrum %.1f GiB; GPU total 46 GiB, budget %.1f GiB\n", N, kind, N^3 * (real_in ? 4 : 8) / 2^30, (real_in ? (N÷2+1) * N^2 * 8 : N^3 * 8) / 2^30, bud / 2^30); flush(stdout)
function build(N, real_in, ::Type{T}) where {T}
    A = real_in ? StreamFFT.pinned_array(T, N, N, N) : StreamFFT.pinned_array(Complex{T}, N, N, N)
    waves = [((3, 5, 7), 40.0f0), ((N ÷ 2 - 1, 2, N - 4), 25.0f0), ((17, N - 9, 11), 33.0f0)]
    tab = [cis(Float32(2π * m / N)) for m in 0:N-1]
    Threads.@threads for k in 1:N
        rng = Random.Xoshiro(k); a = reinterpret(T, vec(view(A, :, :, k))); rand!(rng, a); a .-= T(0.5)
        for (kv, amp) in waves
            for j in 1:N
                base = (j - 1) * kv[2] + (k - 1) * kv[3]
                @inbounds for i in 1:N
                    w = tab[mod((i - 1) * kv[1] + base, N) + 1]
                    A[i, j, k] += real_in ? amp * real(w) : amp * w
                end
            end
        end
    end
    return A, waves
end
t0 = time()
A, waves = build(N, real_in, T)
@printf("input built in %.1f s\n", time() - t0); flush(stdout)
function dnorm(B, A)
    s = zeros(Float64, size(A, 3))
    Threads.@threads for k in 1:size(A, 3); s[k] = sum(abs2, view(B, :, :, k) .- view(A, :, :, k)); end
    return sqrt(sum(s))
end
function tnorm(A)
    s = zeros(Float64, size(A, 3)); Threads.@threads for k in 1:size(A, 3); s[k] = sum(abs2, view(A, :, :, k)); end; sqrt(sum(s))
end
nA = tnorm(A)
out = real_in ? StreamFFT.pinned_array(T, N, N, N) : StreamFFT.pinned_array(Complex{T}, N, N, N)
t0 = time(); Bw = fft3_blocked(e, A; tag=:spec); @printf("warm-up (incl. one-time pinning of all buffers): %.1f s\n", time() - t0); flush(stdout)
reset_stats!(e)
tf = @elapsed Bk = fft3_blocked(e, A; tag=:spec)
@printf("FORWARD %s N=%d -> blocked spectrum: %.2f s (%.1f GB/s effective on %.1f GB input)\n", kind, N, tf, sizeof(A) / tf / 1e9, sizeof(A) / 1e9); StreamFFT.report(e); flush(stdout)
X = Bk.data
# Parseval and plane-wave modes
function bnorm2(Bk)   # Parseval from the blocked layout (c2c: every stored element counts once, zero padding rows are zero)
    H = Bk.data; n = Bk.c * Bk.dims[2] * Bk.dims[3] * Bk.nb; s = zeros(Float64, 256); ch = cld(n, 256)
    Threads.@threads for q in 1:256; lo = (q-1)*ch+1; hi = min(n, q*ch); t = 0.0; @inbounds for i in lo:hi; t += abs2(H[i]); end; s[q] += t; end
    sum(s)
end
nX2 = bnorm2(Bk)
@printf("Parseval: sum|X|^2/N^3 / sum|A|^2 - 1 = %.2e\n", nX2 / N^3 / nA^2 - 1)
for (kv, amp) in waves
    c, nb = Bk.c, Bk.nb; i, j, k = kv[1] + 1, kv[2] + 1, kv[3] + 1; b = (i - 1) ÷ c + 1; ii = (i - 1) % c + 1
    val = X[(b - 1) * c * N * N + (k - 1) * c * N + (j - 1) * c + ii]
    @printf("mode %s: |X|/expected = %.6f\n", string(kv), abs(val) / (amp * N^3)); flush(stdout)
end
reset_stats!(e)
ti = @elapsed ifft3_blocked(e, Bk, out); B = out
@printf("INVERSE from blocked: %.2f s (%.1f GB/s effective); round-trip rel err %.2e\n", ti, sizeof(A) / ti / 1e9, dnorm(B, A) / nA); StreamFFT.report(e); flush(stdout)
@printf("device peak above baseline %.2f GiB (budget %.2f); host peak RSS %.1f GiB\n", stopmon(mon), bud / 2^30, Sys.maxrss() / 2^30); flush(stdout)
