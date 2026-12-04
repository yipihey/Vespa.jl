# CPU PANPHASIA rate: cell_fields! (bit-exact FP64) and the full level_noise of an n^3 box, KA CPU backend, N julia threads.
# usage: julia -t 32 --project=../p10 bench_cpu_noise.jl <meta dir> <level> <n> [Tw=64|32]
using Printf, KernelAbstractions, Panphasia, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const P = Panphasia
dn, l, n = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]); Tw = length(ARGS) >= 4 && ARGS[4] == "32" ? Float32 : Float64
FFTW.set_num_threads(min(Threads.nthreads(), parse(Int, get(ENV, "FFTWT", "32"))))
c = BL.bl_context(dn; l_base=22, order=1); gl = P.level_geom(c.pm, l); bs = BL.base_idx(c, l)
gb = P.LevelGeom(gl.level, gl.level_p, (n, n, n), ntuple(a -> gl.rel[a] + (0), 3), gl.abs0, gl.per)
e = c.e; SX = parse(Int, get(ENV, "SX", "16"))
F = [Array{Float64}(undef, n, n, SX) for _ in 1:9]
P.cell_fields!(F, e, gb, 0, SX)                                       # warm
t0 = time(); P.cell_fields!(F, e, gb, 0, SX); dt = time() - t0
@printf("cell_fields!: %d cells in %.3f s = %.3g cells/s on %d threads\n", n * n * SX, dt, n * n * SX / dt, Threads.nthreads())
nn = min(n, 128); g2 = P.LevelGeom(gl.level, gl.level_p, (nn, nn, nn), gb.rel, gl.abs0, gl.per)
R = P.level_noise(e, g2; Ts=(Tw == Float32 ? Float32 : Float64), Tw=Tw); t0 = time(); R = P.level_noise(e, g2; Ts=(Tw == Float32 ? Float32 : Float64), Tw=Tw); dt = time() - t0
@printf("level_noise %d^3 (Tw=%s): %.2f s = %.3g cells/s\n", nn, Tw, dt, nn^3 / dt)
if n > nn
    tmr = Dict{String,Float64}(); t0 = time(); R = P.level_noise(e, gb; Ts=(Tw == Float32 ? Float32 : Float64), Tw=Tw, timer=tmr); dt = time() - t0; println("timer: ", tmr)
    @printf("level_noise %d^3 (Tw=%s): %.2f s = %.3g cells/s\n", n, Tw, dt, n^3 / dt)
end
