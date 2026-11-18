using Panphasia, KernelAbstractions, Printf; const P = Panphasia
const GPU = get(ENV, "PGPU", "0") == "1"
GPU && (using CUDA)
be = GPU ? CUDABackend() : KernelAbstractions.CPU()
dir = ARGS[1]
meta = P.music_meta(dir)
e = P.Engine(be)
for l in meta.levelmin:meta.levelmax
    g = P.level_geom(meta, l)
    tm = Dict{String,Float64}()
    t = @elapsed R = P.level_noise(e, g; timer=tm, storage=Symbol(get(ENV, "PSTORE", "auto")))
    M = P.read_music_noise(dir, l, g.n)
    d = maximum(abs.(R .- M)); rms = sqrt(sum(abs2, M) / length(M))
    @printf("L%02d n=%d: max|d| %.3e  rms %.3f  rel %.3e  bitwise-equal %.4f  (%.2f s)\n", l, g.n[1], d, rms, d / rms, count(R .=== M) / length(M), t)
end
