# R7: music_conv_fields(...; lmax_conv = lb) gives, for every level <= lb, the SAME delta (bit for bit) as the full hierarchy (lb <= levelmax - 2), and empty geometry-only levels above.
using Printf, ZoomLPT, Panphasia, KernelAbstractions, FFTW
const DD = ZoomLPT.DeepDisp; const ZL = ZoomLPT; const P = Panphasia; FFTW.set_num_threads(8)
dn = ARGS[1]; lb = parse(Int, ARGS[2]); pm = P.music_meta(dn); e = P.Engine(KernelAbstractions.CPU())
noise(l, np) = (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom"); P.level_noise(e, g))
run(lc) = ZL.music_conv_fields(dn; backend=KernelAbstractions.CPU(), T=Float64, wait=false, noise, tabs=[DD.read_tf_table(joinpath(dn, "tf1.bin"))], shift=(0, 0, 0), lmax_conv=lc)
t0 = time(); a = run(nothing).fields[1]; ta = time() - t0; t0 = time(); b = run(lb).fields[1]; tb = time() - t0
global ok = true
for (la, lb_) in zip(a.levels, b.levels)
    @assert la.level == lb_.level && la.n == lb_.n && la.start == lb_.start
    if la.level <= lb; same = la.fields[:delta] == lb_.fields[:delta]; global ok &= same; println("level $(la.level): identical = $same")
    else; @assert isempty(lb_.fields); end
end
@printf("lmax_conv = %d: levels <= %d bit-identical to the full hierarchy: %s ; levels above empty with the same geometry ; time full %.0f s, truncated %.0f s\n", lb, lb, string(ok), ta, tb)
