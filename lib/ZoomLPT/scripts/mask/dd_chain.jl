# R7 gate reference: the EXISTING generator (DeepDisp, FFTW reference path, Float64) on the real spliced hierarchy L9..LV (final MusicFields = music_conv + music_conv_finish), psi1/psi2 per level,
# absolute (psi' + V).  Saved for levels >= LSAVE as Serialization files in <outdir>.
# usage: julia -t 24 --project=../p10 dd_chain.jl <meta dir> <outdir> [lsave=20]
using Panphasia, ZoomLPT, KernelAbstractions, FFTW, Printf, Serialization
const P = Panphasia; const DD = ZoomLPT.DeepDisp; const ZL = ZoomLPT
dn = ARGS[1]; out = ARGS[2]; lsave = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 20; mkpath(out); FFTW.set_num_threads(16)
pm = P.music_meta(dn); e = P.Engine(KernelAbstractions.CPU()); L = 16384.0
noise(l, np) = (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom $l"); P.level_noise(e, g))
t0 = time(); r = ZL.music_conv_fields(dn; backend=KernelAbstractions.CPU(), T=Float64, wait=false, noise, tabs=[DD.read_tf_table(joinpath(dn, "tf1.bin"))], shift=(0, 0, 0)); m = r.fields[1]
@printf("music_conv_fields: %.0f s, levels %d..%d\n", time() - t0, m.levelmin, m.levelmax)
lastl = m.levels[end]; dxL = L / 2.0^lastl.level; stL = ZL.music_true_start(m, lastl.level); q_ref = [(stL[a] + lastl.n[a] / 2 + 0.5) * dxL for a in 1:3]
prov = DD.deepdisp_provider(; order=2)
for (il, lev) in enumerate(m.levels)
    l = lev.level; dx = L / 2.0^l; t1 = time()
    ld = (; level=l, dx, n=lev.n, start=Int64.(ZL.music_true_start(m, l)), shift=m.shift, boxlength=L, delta=ZL.music_delta(lev, 1.0), q_ref, D=1.0, order=2, first=il == 1)
    psi, psi2, V, V2 = prov(ld)
    @printf("  level %d n=%s: %.0f s, rms psi' %.3e\n", l, string(lev.n), time() - t1, sqrt(sum(abs2, psi) / length(psi)))
    if l >= lsave
        serialize(joinpath(out, @sprintf("L%02d.jls", l)), (; level=l, dx, n=lev.n, start=ld.start, psi=Float32.(psi), psi2=Float32.(psi2), V, V2, q_ref))
    end
    flush(stdout)
end
println("DD CHAIN DONE")
