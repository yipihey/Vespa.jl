# P10: 1024^3 parent PM step-time / memory benchmark on a synthetic state.  usage: bench_pm.jl N mode(incore|chunk) [nsteps]
using CUDA, ZoomLPT, Random, Printf
const ZL = ZoomLPT
N = parse(Int, ARGS[1]); mode = ARGS[2]; nst = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 3
n = N^3
S = Array{Float32}(undef, 3, n); P = Array{Float32}(undef, 3, n)
@inline hash32(x::UInt32) = (x ⊻= x >> 16; x *= 0x7feb352d; x ⊻= x >> 15; x *= 0x846ca68b; x ⊻= x >> 16; x)
Threads.@threads for j in 1:n
    for c in 1:3
        r = hash32(UInt32((j * 3 + c) % UInt32)); S[c, j] = (Float32(r) / 4.2949673f9) * 2f0 - 1f0
        P[c, j] = 1f-4 * ((Float32(hash32(r)) / 4.2949673f9) - 0.5f0)
    end
end
used() = parse(Int, strip(read(`nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`, String))) / 1024
pm = ZL.parent_pm(S, P; N, L = 0.5, Ωm = 0.3099, a = 1 / 201, chunk = mode == "chunk" ? 1 << 26 : 0)
@printf "built: chunked=%s all3=%s nc=%d  GPU %.1f GiB\n" pm.chunked pm.all3 pm.nc used()
al = collect(range(1 / 201, 1 / 150; length = nst + 1))
ts = ZL.parent_pm_run!(pm, al; verbose = 1)
@printf "node times: %s\npeak GPU %.1f GiB  timers %s\n" string(round.(ts; digits = 2)) used() string(pm.timers)
