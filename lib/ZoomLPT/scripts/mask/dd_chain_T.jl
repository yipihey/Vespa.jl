# R7: DeepDisp chain on a hierarchy truncated at level LV, saving T (tidal, 6 comps), psi1, psi2 (frame-relative + V) at levels >= lsave (T is needed as the dense base of the local psi2 recursion).
using Panphasia, ZoomLPT, KernelAbstractions, FFTW, Printf, Serialization
const P = Panphasia; const DD = ZoomLPT.DeepDisp; const ZL = ZoomLPT
dn = ARGS[1]; out = ARGS[2]; lsave = parse(Int, ARGS[3]); mkpath(out); FFTW.set_num_threads(1)
pm = P.music_meta(dn); e = P.Engine(KernelAbstractions.CPU()); L = 16384.0
noise(l, np) = (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom $l"); P.level_noise(e, g))
r = ZL.music_conv_fields(dn; backend=KernelAbstractions.CPU(), T=Float64, wait=false, noise, tabs=[DD.read_tf_table(joinpath(dn, "tf1.bin"))], shift=(0, 0, 0)); m = r.fields[1]
lastl = m.levels[end]; dxL = L / 2.0^lastl.level; stL = ZL.music_true_start(m, lastl.level); q_ref = [(stL[a] + lastl.n[a] / 2 + 0.5) * dxL for a in 1:3]
state = Ref{Any}(nothing)
for (il, lev) in enumerate(m.levels)
    l = lev.level; dx = L / 2.0^l; t1 = time(); nl = Int64(2)^l; lmin = m.levelmin; f = Int64(2)^(l - lmin)
    st = il == 1 ? (0, 0, 0) : ntuple(d -> Int64(mod(Int64(ZL.music_true_start(m, l)[d]) + Int64(m.shift[d]) * f, nl)), 3)
    lv = DD.DLevel(l, st, lev.n, Array{Float64,3}(ZL.music_delta(lev, 1.0)))
    gt = ntuple(d -> mod(Int64(floor(q_ref[d] / dx)), nl), 3); gs = ntuple(d -> mod(gt[d] + Int64(m.shift[d]) * f, nl), 3); c = ntuple(d -> Int(mod(gs[d] - st[d], nl)) + 1, 3)
    res = il == 1 ? DD.deep_root(lv, L, c) : DD.deep_step(state[][2], state[][1], lv, L, c)
    state[] = (lv, res); @printf("  level %d: %.0f s\n", l, time() - t1); flush(stdout)
    l >= lsave && serialize(joinpath(out, @sprintf("T%02d.jls", l)), (; level=l, start=st, n=lev.n, psi=Float32.(res.ψ), psi2=Float32.(res.ψ2), T=Float32.(res.T), V=res.V, V2=res.V2, S=Float32.(res.S)))
end
println("DD T CHAIN DONE")
