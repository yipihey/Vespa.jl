using Panphasia, KernelAbstractions, CUDA, Printf; const P = Panphasia
be = CUDABackend(); N = 32 * 2^21
U = CuArray(rand(2N) .* 0.999 .+ 0.0005); Zk = CuArray(UInt32.(rand(1:2^31-1, 2N))); U0 = copy(U)
redo = CUDA.zeros(UInt32, N); cnt = CUDA.zeros(UInt32, 1)
e = P.Engine(be)
trE = P.ZivTr(CUDA.zeros(UInt32, 16), CUDA.zeros(Float64, 3, 16), UInt32(15))
@kernel function logonly!(U, tr)
    p = @index(Global, Linear); @inbounds begin; h, ok = P.ziv_log_fast(U[2p-1]); U[2p-1] = h; end
end
@kernel function sconly!(U, tr)
    p = @index(Global, Linear); @inbounds begin; r, ok = P.ziv_sincos_fast(U[2p]); U[2p] = r[1] + r[2]; end
end
@kernel function natv!(U)
    p = @index(Global, Linear); @inbounds begin; U[2p-1] = log(U[2p-1]); s, c = sincos(U[2p]); U[2p] = s + c; end
end
for (name, f) in (("full", () -> P._bm_fast_k!(be)(U, Zk, e.tr, redo, cnt; ndrange=N)), ("empty table", () -> P._bm_fast_k!(be)(U, Zk, trE, redo, cnt; ndrange=N)),
                  ("log only", () -> logonly!(be)(U, e.tr; ndrange=N)), ("sincos only", () -> sconly!(be)(U, e.tr; ndrange=N)), ("native", () -> natv!(be)(U; ndrange=N)))
    for it in 1:2
        copyto!(U, U0); fill!(cnt, 0)
        t = CUDA.@elapsed f()
        it == 2 && @printf("%-12s %.2f ns/pair\n", name, t / N * 1e9)
    end
end
