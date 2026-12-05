# Loop 2/4 microbench: store-type noise build on the GPU engine, FP64-exact Box-Muller vs the Float32 variant (P.BM32), same LevelGeom (Float32 pipeline); optional CPU reference.
# usage: julia -t 8 --project=../p10 bench_noise_gpu.jl <music_noise dir> <level> <n> [cpu=0]
using Panphasia, KernelAbstractions, CUDA, FFTW, Statistics, Printf
const P = Panphasia
dn, lv, n = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]); docpu = length(ARGS) >= 4 && ARGS[4] == "1"
FFTW.set_num_threads(32)
pm = P.music_meta(dn); gl = P.level_geom(pm, lv)
gb = P.LevelGeom(gl.level, gl.level_p, (n, n, n), ntuple(a -> gl.rel[a] + 1234567 * a, 3), gl.abs0, gl.per)
eg = P.Engine(CUDABackend()); res = Dict{Bool,Any}()
for mode in (false, true), rep in 1:2
    P.BM32[] = mode; tm = Dict{String,Float64}()
    t0 = time(); R = P.level_noise(eg, gb; Ts=Float32, Tw=Float32, timer=tm); CUDA.synchronize(); dt = time() - t0
    @printf("BM32=%s rep %d: %d^3 %.1f s = %.1f Mcells/s rms %.5f  timers %s\n", mode, rep, n, dt, n^3 / dt / 1e6, std(R), join(["$k=$(round(v; digits=1))" for (k, v) in tm], " "))
    rep == 2 && (res[mode] = R)
end
@printf("BM32 vs exact: rms diff/rms %.3e  max|d| %.3e\n", sqrt(mean(abs2, res[true] .- res[false])) / std(res[false]), maximum(abs, res[true] .- res[false]))
if docpu
    P.BM32[] = false; ec = P.Engine(KernelAbstractions.CPU()); t0 = time(); Rc = P.level_noise(ec, gb; Ts=Float32, Tw=Float32); dt = time() - t0
    @printf("CPU: %.1f s = %.1f Mcells/s; exact-GPU vs CPU %.3e ; BM32 vs CPU %.3e\n", dt, n^3 / dt / 1e6, sqrt(mean(abs2, res[false] .- Rc)) / std(Rc), sqrt(mean(abs2, res[true] .- Rc)) / std(Rc))
end
