# R7: the opt-in full-patch export of the KA provider (export_level/export_cb): (a) provider results identical with and without the export (bit for bit, CPU KA backend, Float64), (b) the exported base fields vs the
# reference provider's capture (psi1, psi2, T).  usage: julia -t 8 --project=../p10 test_export_full.jl <meta dir> <levels to run, e.g. 9,10,11> <export level>
using Serialization, Printf, Statistics, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; const ZL = ZoomLPT; const P = Panphasia
include(joinpath(@__DIR__, "..", "p13b", "lin13.jl")) |> x -> nothing
dn = ARGS[1]; run = parse.(Int, split(ARGS[2], ",")); lx = parse(Int, ARGS[3]); FFTW.set_num_threads(4)
pm = P.music_meta(dn); e = P.Engine(KernelAbstractions.CPU()); L = 16384.0
noise(l, np) = (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom"); P.level_noise(e, g))
r = ZL.music_conv_fields(dn; backend=KernelAbstractions.CPU(), T=Float64, wait=false, noise, tabs=[DD.read_tf_table(joinpath(dn, "tf1.bin"))], shift=(0, 0, 0)); m = r.fields[1]
lays = [(lev.level, Int64.(ZL.music_true_start(m, lev.level)), lev.n) for lev in m.levels]; lastl = m.levels[end]; dxL = L / 2.0^lastl.level; stL = ZL.music_true_start(m, lastl.level); q_ref = [(stL[a] + lastl.n[a] / 2 + 0.5) * dxL for a in 1:3]
ctx = BL.bl_context(dn; l_base=lx, order=2); ctx2 = BL.bl_context(dn; l_base=lx, order=2)
cb = BL.bl_capture_ka(ctx); pe = DD.deepdisp_provider_ka(lays; order=2, backend=KernelAbstractions.CPU(), T=Float64, export_level=lx, export_cb=cb)
pn = DD.deepdisp_provider_ka(lays; order=2, backend=KernelAbstractions.CPU(), T=Float64)
pr = DD.deepdisp_provider(; order=2, capture=BL.bl_capture(ctx2))
tt = [0.0, 0.0]; global same = true
for (il, lev) in enumerate(m.levels)
    lev.level in run || continue; l = lev.level; dx = L / 2.0^l
    ld = (; level=l, dx, n=lev.n, start=Int64.(ZL.music_true_start(m, l)), shift=m.shift, boxlength=L, delta=ZL.music_delta(lev, 1.0), q_ref, D=1.0, order=2, first=il == 1)
    t0 = time(); a = pe(ld); tt[1] += time() - t0; t0 = time(); b = pn(ld); tt[2] += time() - t0; pr(ld)
    global same &= all(a[k] == b[k] for k in 1:4 if a[k] !== nothing) ; println("level $l: results with export == without: ", all(a[k] == b[k] for k in 1:4 if a[k] !== nothing))
end
x = ctx.base[lx]; y = ctx2.base[lx]; nrm(a) = sqrt(sum(abs2, a) / length(a))
@printf("export level %d: psi1 %.2e psi2 %.2e T %.2e (max |KA export - reference provider| / rms); bit-identical results with/without export: %s ; time with %.1f s without %.1f s\\n", lx,
        maximum(maximum(abs.(x.psi[c] .- y.psi[c])) for c in 1:3) / nrm(y.psi[1]), maximum(maximum(abs.(x.psi2[c] .- y.psi2[c])) for c in 1:3) / nrm(y.psi2[1]), maximum(maximum(abs.(x.T[q] .- y.T[q])) for q in 1:6) / nrm(y.T[1]), string(same), tt[1], tt[2])
