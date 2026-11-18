# IC-fast 5 (docs/zoomlpt/reports/IC_fast5.md): the Panphasia -> convolution hand-off on a small layout (the Panphasia small dump's meta: levels 7-11,
# top grid 128^3, patches 52-60^3), every level of both TFs compared with the round-4 paths:
#   (a) in-core hand-off (device spectrum, no noise array / forward FFT)            vs  in-core with the Float64 noise array         -> round-off
#   (b) out-of-core hand-off (blocked spectra, spectral_apply_fill!, aliased store), Float64 storage, nspec 2 and 3
#                                                                                    vs  round-4 out-of-core (Path B from the noise)  -> round-off
#   (c) the same with Float32 spectra (the IC-fast 5 default)                        vs  (b)                                          -> ~1e-7
#   (d) Float32 noise (level_noise Ts = Float32, the non-fused GPU path)             vs  the Float64 noise                             -> ~1e-7
#   JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB numactl --cpunodebind=6 --interleave=all julia -t 16 --project=../p10 test_fast5_gpu.jl [dump_dir]
using Test, CUDA, KernelAbstractions, Printf, Panphasia
import ZoomLPT; const ZL = ZoomLPT; const DD = ZL.DeepDisp
ENV["DEEPDISP_CONV_OOC_GIB"] = "0.02"            # small Path B budget: several pencil blocks per level
dir = length(ARGS) >= 1 ? ARGS[1] : "/zpool/nvme/data/tabel_scratch/icfast/panphasia/small/noise"
relmax(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
meta = Panphasia.music_meta(dir); eng = Panphasia.Engine(CUDABackend())
noisef(Ts) = (l, np) -> Panphasia.level_noise(eng, Panphasia.level_geom(meta, l); storage=:host, nspec=3, Ts)
function specf(Ts, ns)
    incore = (l, np) -> Panphasia.level_spectrum(eng, Panphasia.level_geom(meta, l); nspec=3)
    blocked = function (l, np, c)
        bs = Panphasia.level_spectrum_blocked(eng, Panphasia.level_geom(meta, l); c, Ts, nspec=ns)
        (; c, fill=(xp, i0, cc, s) -> Panphasia.spec_fill!(bs, xp, i0, cc, s), store=bs.As, free=() -> Panphasia.release!(bs))
    end
    return (; incore, blocked)
end
cmp(a, b) = maximum(relmax(a.data[t][l], b.data[t][l]) for t in 1:a.ntf for l in keys(a.data[t]))
conv(; kw...) = DD.music_conv(dir; backend=CUDABackend(), T=Float64, wait=false, kw...)
@testset "IC-fast 5: Panphasia spectrum hand-off into the convolution" begin
    ref = conv(; noise=noisef(Float64))
    ooc = conv(; noise=noisef(Float64), ooc_force=true)
    a = conv(; noise_spec=specf(Float64, 3)); ea = cmp(a, ref)
    @info @sprintf("(a) in-core hand-off vs noise array: %.2e", ea); @test ea < 1e-12
    for ns in (2, 3)
        b = conv(; noise_spec=specf(Float64, ns), ooc_force=true); eb = cmp(b, ooc)
        @info @sprintf("(b) OOC hand-off nspec %d, Float64 vs round-4 OOC: %.2e  (fused levels %d)", ns, eb, get(b.times, "fused_levels", 0)); @test eb < 1e-12
        @test get(b.times, "fused_levels", 0) == meta.levelmax - meta.levelmin + 1
        c = conv(; noise_spec=specf(Float32, ns), ooc_force=true); ec = cmp(c, b)
        @info @sprintf("(c) OOC hand-off nspec %d, Float32 vs Float64 spectra: %.2e", ns, ec); @test 0 < ec < 1e-6
    end
    d = conv(; noise=noisef(Float32)); ed = cmp(d, ref)
    @info @sprintf("(d) Float32 noise vs Float64 noise: %.2e", ed); @test 0 < ed < 1e-6
    fa = DD.music_conv_finish(a.meta, a.data[1]); fr = DD.music_conv_finish(ref.meta, ref.data[1])
    @test maximum(relmax(fa[l], fr[l]) for l in keys(fa)) < 1e-12
end
