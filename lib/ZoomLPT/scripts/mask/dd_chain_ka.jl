# R7 gate reference: the EXISTING generator (DeepDisp, FFTW reference path, Float64) on the real spliced hierarchy L9..LV (final MusicFields = music_conv + music_conv_finish), psi1/psi2 per level,
# absolute (psi' + V).  Saved for levels >= LSAVE as Serialization files in <outdir>.
# GPU variant (dd_chain_ka.jl): the PRODUCTION dense chain deepdisp_provider_ka (CUDA Float32), to compare with the CPU reference chain.
# usage: julia -t 24 --project=../p10 dd_chain_ka.jl <meta dir> <outdir> [lsave=20]
using Profile, Panphasia, ZoomLPT, KernelAbstractions, FFTW, Printf, Serialization, CUDA
const P = Panphasia; const DD = ZoomLPT.DeepDisp; const ZL = ZoomLPT
dn = ARGS[1]; out = ARGS[2]; lsave = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 20; mkpath(out); FFTW.set_num_threads(8)
pm = P.music_meta(dn); e = P.Engine(KernelAbstractions.CPU()); L = 16384.0
noise(l, np) = (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom $l"); P.level_noise(e, g))
t0 = time(); r = ZL.music_conv_fields(dn; backend=KernelAbstractions.CPU(), T=Float64, wait=false, noise, tabs=[DD.read_tf_table(joinpath(dn, "tf1.bin"))], shift=(0, 0, 0)); m = r.fields[1]
@printf("music_conv_fields: %.0f s, levels %d..%d\n", time() - t0, m.levelmin, m.levelmax)
lastl = m.levels[end]; dxL = L / 2.0^lastl.level; stL = ZL.music_true_start(m, lastl.level); q_ref = [(stL[a] + lastl.n[a] / 2 + 0.5) * dxL for a in 1:3]
VEL = get(ENV, "VEL", "0") == "1"
if VEL
    include(joinpath(@__DIR__, "..", "p13b", "lin13.jl")); const SP = ZL.Species; bg, lt = load_lin13(); a0 = 0.004975124378109453
    rc = k -> SP.class_ratio(lt, :Gc, :dc, min(k, 2.6e4), a0); rinf = rc(2.6e4); LKS = collect(range(log(1e-3), log(2.6e4); length=3000)); VAL = [rc(exp(x)) / rinf for x in LKS]
    global Bv = k -> (u = (log(clamp(k, 1e-3, 2.6e4)) - LKS[1]) / (LKS[2] - LKS[1]); i = clamp(floor(Int, u) + 1, 1, length(LKS) - 1); f = u - (i - 1); (1 - f) * VAL[i] + f * VAL[i+1])
end
lays = [(l.level, Tuple(Int64.(ZL.music_true_start(m, l.level))), Tuple(l.n)) for l in m.levels]
prov = VEL ? DD.deepdisp_provider_ka(lays; order=1, filter=Bv, backend=CUDABackend(), T=Float32) : DD.deepdisp_provider_ka(lays; order=2, backend=CUDABackend(), T=Float32)
function chain_loop()
for (il, lev) in enumerate(m.levels)
    l = lev.level; dx = L / 2.0^l; t1 = time()
    ld = (; level=l, dx, n=lev.n, start=Int64.(ZL.music_true_start(m, l)), shift=m.shift, boxlength=L, delta=ZL.music_delta(lev, 1.0), q_ref, D=1.0, order=VEL ? 1 : 2, first=il == 1)
    psi, psi2, V, V2 = prov(ld)
    @printf("  level %d n=%s: %.0f s, rms psi' %.3e\n", l, string(lev.n), time() - t1, sqrt(sum(abs2, psi) / length(psi)))
    if l >= lsave
        serialize(joinpath(out, @sprintf("L%02d%s.jls", l, VEL ? "_vel" : "")), (; level=l, dx, n=lev.n, start=ld.start, psi=Float32.(psi), psi2=(psi2 === nothing ? nothing : Float32.(psi2)), V, V2, q_ref))
    end
    flush(stdout)
end
end
if get(ENV, "PROFILE", "0") == "1"; pr = CUDA.@profile chain_loop(); show(stdout, pr); println()
elseif get(ENV, "PROFILE", "0") == "2"; using Profile; Profile.@profile chain_loop(); Profile.print(stdout; format=:flat, sortedby=:count, mincount=60, noisefloor=2.0, C=false, groupby=:thread)
else; chain_loop(); end
println("DD CHAIN DONE")
