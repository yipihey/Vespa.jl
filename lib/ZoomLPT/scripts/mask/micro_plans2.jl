using CUDA, CUDA.CUFFT, Printf, LinearAlgebra
fr() = (GC.gc(); CUDA.reclaim(); CUDA.available_memory() / 2^30)
ws = CUDA.zeros(UInt8, 3 * 2^30)
for n in (432, 504, 648)
    x = CUDA.rand(Float32, n, n, n); f0 = fr(); p = plan_rfft(x); f1 = fr()
    sz = Ref{Csize_t}(0); CUDA.CUFFT.cufftGetSize(p.handle, sz); CUDA.CUFFT.cufftSetWorkArea(p.handle, pointer(ws)); f2 = fr()
    y = p * x; CUDA.synchronize(); ok = sum(abs, y) > 0
    @printf("n=%d: plan own workspace %.2f GiB (cufftGetSize %.2f), after SetWorkArea freed %.2f GiB, exec ok=%s\n", n, f0 - f1, sz[] / 2^30, f2 - f1, ok)
end
