using CUDA, CUDA.CUFFT, KernelAbstractions, Printf, LinearAlgebra
x = CUDA.rand(Float32, 256, 256, 256); p = plan_rfft(x); X = p * x
function loop(n, f); f(); t = time(); for _ in 1:n; f(); end; (time() - t) / n; end
for (nm, f) in (("kernel + CUDA.synchronize", () -> (x .+= 1f0; CUDA.synchronize())), ("kernel + KA.synchronize", () -> (x .+= 1f0; KernelAbstractions.synchronize(CUDABackend()))),
                ("rfft + KA.synchronize", () -> (mul!(X, p, x); KernelAbstractions.synchronize(CUDABackend()))), ("no sync (queue 10)", () -> (for _ in 1:10; x .+= 1f0; end)))
    t_main = loop(50, f); t_task = fetch(Threads.@spawn loop(50, f)); t_tasks = (ts = [Threads.@spawn loop(20, f) for _ in 1:3]; sum(fetch.(ts)) / 3)
    @printf("%-28s main %.3f ms   spawned task %.3f ms   3 tasks %.3f ms (each)\n", nm, 1e3t_main, 1e3t_task, 1e3t_tasks)
end
