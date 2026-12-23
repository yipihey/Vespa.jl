# P6 noise gate: Panphasia.jl device white noise (level_noise) vs MUSIC's noise_LXX.bin, per level.
#   flock gpu.lock numactl --cpunodebind=6 --preferred=6 julia -t 8 --project=../p10 gate_noise.jl <noise dump dir> <lmin> <lmax> [Float32|Float64|F64toF32]
using Printf, Statistics, KernelAbstractions, CUDA, Panphasia
const P = Panphasia
dir = ARGS[1]; l0 = parse(Int, ARGS[2]); l1 = parse(Int, ARGS[3]); mode = length(ARGS) >= 4 ? ARGS[4] : "Float32"   # Float32 | Float64 | F64toF32 (Float64 device arithmetic, result stored Float32)
Tw = mode == "Float32" ? Float32 : Float64; store32 = mode == "F64toF32"
pm = P.music_meta(dir); pe = P.Engine(CUDABackend())
println("descriptor ", pm.descriptor, "  Tw=", Tw)
ok = true
for l in l0:l1
    g = P.level_geom(pm, l)
    t = @elapsed A = Array(P.level_noise(pe, g; Tw)); store32 && (A = Float64.(Float32.(A)))
    B = P.read_music_noise(dir, l, Tuple(g.n))
    size(A) == size(B) || error("size $(size(A)) vs $(size(B))")
    d = A .- B
    rms = sqrt(mean(abs2, d)) / sqrt(mean(abs2, B)); mx = maximum(abs, d)
    global ok &= rms <= (mode == "Float64" ? 1e-12 : 1e-7)
    @printf("noise L%02d n=%s rel_rms %.3e max_abs %.3e  (%.1f s)\n", l, string(g.n), rms, mx, t)
end
println(ok ? "NOISE GATE PASS" : "NOISE GATE FAIL"); println("===== EXIT $(ok ? 0 : 1) =====")
