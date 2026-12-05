# Loop 2 microbench: store-type noise build on the GPU engine vs the CPU engine for the same LevelGeom (Float32 pipeline).
# usage: julia -t 48 --project=../p10 bench_noise_gpu.jl <music_noise dir> <level> <n> [cpu=1]
using Panphasia, KernelAbstractions, CUDA, FFTW, Statistics, Printf
const P = Panphasia
dn, lv, n = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]); docpu = length(ARGS) < 4 || ARGS[4] == "1"
FFTW.set_num_threads(32)
pm = P.music_meta(dn); gl = P.level_geom(pm, lv)
gb = P.LevelGeom(gl.level, gl.level_p, (n, n, n), ntuple(a -> gl.rel[a] + 1234567 * a, 3), gl.abs0, gl.per)
eg = P.Engine(CUDABackend())
for rep in 1:2
    t0 = time(); Rg = P.level_noise(eg, gb; Ts=Float32, Tw=Float32); CUDA.synchronize(); dt = time() - t0
    @printf("GPU rep %d: %d^3 %.1f s = %.1f Mcells/s  rms %.5f\n", rep, n, dt, n^3 / dt / 1e6, std(Rg))
    if rep == 2 && docpu
        ec = P.Engine(KernelAbstractions.CPU()); t0 = time(); Rc = P.level_noise(ec, gb; Ts=Float32, Tw=Float32); dt = time() - t0
        @printf("CPU: %.1f s = %.1f Mcells/s; rms(gpu-cpu)/rms %.3e  max|d| %.3e\n", dt, n^3 / dt / 1e6, sqrt(mean(abs2, Rg .- Rc)) / std(Rc), maximum(abs, Rg .- Rc))
    end
end
