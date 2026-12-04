using CUDA, CUDA.CUFFT, KernelAbstractions, Printf, LinearAlgebra
x = CUDA.rand(Float32, 256, 256, 256); p = plan_rfft(x); X = p * x
function loop(n, f); f(); t = time(); for _ in 1:n; f(); end; (time() - t) / n; end
spin() = (s = CUDA.stream(); while !CUDA.isdone(s); end)
for (nm, f) in (("rfft, no sync", () -> mul!(X, p, x)), ("rfft + KA.sync", () -> (mul!(X, p, x); KernelAbstractions.synchronize(CUDABackend()))),
                ("rfft + spin isdone", () -> (mul!(X, p, x); spin())), ("kernel x10 + KA.sync", () -> (for _ in 1:10; x .+= 1f0; end; KernelAbstractions.synchronize(CUDABackend()))))
    t_task = fetch(Threads.@spawn loop(30, f)); t_tasks = (ts = [Threads.@spawn loop(20, f) for _ in 1:3]; sum(fetch.(ts)) / 3)
    @printf("%-24s spawned task %.3f ms   3 tasks %.3f ms (each)\n", nm, 1e3t_task, 1e3t_tasks)
end
