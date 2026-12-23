using Panphasia, KernelAbstractions, CUDA, Printf; const P = Panphasia
be = CUDABackend(); noisedir = ARGS[1]; L = parse(Int, ARGS[2]); n = parse(Int, get(ARGS, 3, "192"))
pm = P.music_meta(noisedir); pe = P.Engine(be); desc = P.Descriptor(pm.descriptor)
a0 = (200000, 300000, 400000) .* 2 .+ 0
g = P.level_geom(desc, L; levelmin=pm.levelmin, levelmin_final=pm.levelmin_final, ileft=a0, n=(n, n, n), margin=0, shift=pm.shift)
for it in 1:3
    tm = Dict{String,Float64}()
    t = CUDA.@elapsed (h = P.level_noise(pe, g; Tw=Float64, device_gib=20, device_out=true, timer=tm); CUDA.synchronize())
    @printf("iter %d: %.3f s = %.1f ns/cell | %s\n", it, t, t / n^3 * 1e9, join([@sprintf("%s %.3f", k, v) for (k, v) in sort(collect(tm))], ", "))
    CUDA.unsafe_free!(h)
end
