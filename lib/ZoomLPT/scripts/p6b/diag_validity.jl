# P6b diagnostic: table-validity D_max versus w for the hierarchies of /p4a (music_* dirs), with the MUSIC provider (level 16 <= 20: MUSIC's own displacements are adequate there).
#   julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen lib/ZoomLPT/scripts/p6b/diag_validity.jl <workdir> <R_T> <h_top> <t>
using Printf
import ZoomLPT; const ZL = ZoomLPT
wd = ARGS[1]; R_T = parse(Float64, ARGS[2]); h_top = parse(Float64, ARGS[3]); t = parse(Float64, ARGS[4]); L = 128.0
rd(nm; fl=(:delta, :dx, :dy, :dz)) = (d = joinpath(wd, "music_" * nm); sh = ZL.music_domain_shift(joinpath(d, "music.conf_log.txt")); (ZL.read_music_generic(joinpath(d, "ic.hdf5"); boxlength=L, shift=sh, fields=fl), ZL.music_dplus_start(joinpath(d, "music.conf_log.txt"))))
in1, Din = rd("inside_1lpt"); in2, _ = rd("inside_2lpt"); out1, Dout = rd("outside_1lpt"); out2, _ = rd("outside_2lpt")
q_ref = collect(ZL.music_level_center(in1, in1.levelmax)); origin = ZL.lattice_origin(in1, in1.levelmax)
t_ = @elapsed begin
    src_in = ZL.nested_sources(in1, in2; q_ref, D=Din, provider=:music, origin)
    src_out = ZL.nested_sources(out1, out2; q_ref, D=Dout, provider=:music, origin)
end
@printf("sources (MUSIC provider): %.1f s; bulk in %s out %s\n", t_, string(round.(src_in.bulk, sigdigits=4)), string(round.(src_out.bulk, sigdigits=4)))
mpsi = ZL.nested_mean_psi(src_in, R_T)
println("frame offset (bulk_out - mean_psi_in) [Mpc/h at D=1]: psi1 ", round.(src_out.bulk[:, 1] .- mpsi[:, 1], sigdigits=4), "  psi2 ", round.(src_out.bulk[:, 2] .- mpsi[:, 2], sigdigits=4))
for w in (0.10, 0.20, 0.31, 0.45, 0.54)
    NSx = ZL.nested_setup(src_out; R_N=R_T, w=w, h_top=1e30, t=t, l_max=24, mean_psi=mpsi)
    vr = ZL.nested_valid_range(NSx)
    ks = [findfirst(>=(D), vr.D) for D in (0.02, 0.04, 0.06)]
    @printf("w = %.3f (R_S %.3f): D_max = %.2f ; at D = 0.02/0.04/0.06: R_valid %s  r_N %s\n", w, R_T + w, vr.Dmax, string(round.(vr.R_valid[ks], digits=4)), string(round.(vr.r_N[ks], digits=4)))
end
