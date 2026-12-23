# debug: L27 f from GPU conv (music-noise file or PANPHASIA) vs MUSIC ref: global/sub-block rel rms, correlation, axis permutations
using KernelAbstractions, CUDA, Printf, Statistics, FFTW, Panphasia
FFTW.set_num_threads(8)
import ZoomLPT; const DD = ZoomLPT.DeepDisp; const P = Panphasia
refdir, noisedir, mode = ARGS[1], ARGS[2], ARGS[3]
be = CUDABackend()
noise = nothing
if mode == "panphasia"
    pm = P.music_meta(noisedir); pe = P.Engine(be)
    noise = (l, np) -> (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom $l"); P.level_noise(pe, g; Tw=Float64, device_gib=16))
end
r = DD.music_conv(noisedir; backend=be, T=(get(ENV,"DBG_T","32")=="64" ? Float64 : Float32), wait=false, noise, dc_fix=false, tfs=[get(ENV, "M2G_TF", "tf1.bin")])
meta = r.meta; Lmax = meta.levelmax
fh = DD.music_conv_finish(meta, r.data[1]); r = nothing
for L in Lmax:Lmax
    n = meta.lev[L].p_n
    B = Array{Float64,3}(undef, n[3], n[2], n[1]); open(io -> read!(io, B), joinpath(refdir, @sprintf("f_L%02d.f64", L)))
    A = fh[L]; println("L$L size ", size(A), " ref ", size(B))
    rr(a, b) = sqrt(sum(abs2, a .- b) / sum(abs2, b))
    @printf("L%d global rel rms %.3e  std A %.4e B %.4e  mean A %.3e B %.3e\n", L, rr(A, B), std(A), std(B), mean(A), mean(B))
    c = n[1] ÷ 2; s = 64
    open(joinpath(ENV["DBG_OUT"], "A_center.f32"), "w") do io; write(io, Float32.(A[c-s:c+s, c-s:c+s, c-s:c+s])); end
    open(joinpath(ENV["DBG_OUT"], "A_corner.f32"), "w") do io; write(io, Float32.(A[1:64, 1:64, 1:64])); end
    
    a = Float64.(A[c-s:c+s, c-s:c+s, c-s:c+s]); b = B[c-s:c+s, c-s:c+s, c-s:c+s]
    @printf("   center block rel rms %.3e corr %.6f\n", rr(a, b), cor(vec(a), vec(b)))
    a = Float64.(A[1:64, 1:64, 1:64]); b = B[1:64, 1:64, 1:64]; @printf("   corner block rel rms %.3e corr %.6f\n", rr(a, b), cor(vec(a), vec(b)))
    if L == Lmax && n[1] == n[2] == n[3]
        for p in ((1,2,3),(1,3,2),(2,1,3),(2,3,1),(3,1,2),(3,2,1))
            Bp = permutedims(B, p); @printf("   perm %s corr(center) %.5f\n", string(p), cor(vec(Float64.(A[c-s:c+s,c-s:c+s,c-s:c+s])), vec(Bp[c-s:c+s,c-s:c+s,c-s:c+s])))
        end
    end
end
println("===== DONE =====")
