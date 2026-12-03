# PANPHASIA noise: device Float32 (cells Float64; projection/FFTs Float32, device out) vs Float64 level_noise.  usage: julia test_noise32.jl <meta> <level> <n> [cuda]
using Printf, Statistics, ZoomLPT, Panphasia, KernelAbstractions
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const P = Panphasia
dn, lev, n = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]); backend = length(ARGS) >= 4 && ARGS[4] == "cuda" ? (using CUDA; CUDABackend()) : KernelAbstractions.CPU()
c = BL.bl_context(dn; l_base=18, order=1); e = backend isa KernelAbstractions.CPU ? c.e : P.Engine(backend)
gl = P.level_geom(c.pm, lev); org = c.mt.lev[lev].p_abs; N = c.mt.lev[lev].p_n; cen = ntuple(a -> org[a] + div(N[a], 2) - n ÷ 2, 3)
gb = P.LevelGeom(gl.level, gl.level_p, (n, n, n), ntuple(a -> gl.rel[a] + (cen[a] - BL.base_idx(c, lev)[a]), 3), gl.abs0, gl.per)
t0 = time(); R64 = Array(P.level_noise(c.e, gb)); t64 = time() - t0      # reference: the CPU engine, Float64, host output
for rep in 1:2
    t0 = time(); R32 = P.level_noise(e, gb; Ts=Float32, Tw=Float32, device_out=true); KernelAbstractions.synchronize(backend); t32 = time() - t0
    rep == 2 || continue
    R32 = Float64.(Array(R32)); rr(x) = sqrt(mean(abs2, x)); @printf("noise %d^3 level %d: Float32 device vs Float64: rel rms %.2e, max %.2e / rms ; time Float64 (host out) %.2f s, Float32 device %.2f s\n", n, lev, rr(R32 .- R64) / rr(R64), maximum(abs.(R32 .- R64)) / rr(R64), t64, t32)
end
