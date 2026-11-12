# P7a task 5b (mechanics): re-use the cached MUSIC outputs of the P5 shallow case (z=50 EH shape, CDM δ̂) and build the hybrid-zoom inputs with the scale-dependent growth law fitted
# from CLASS between z_start=1000 and z=20: 3 growth components + 2LPT, DeepDisp components, law-aware table (GPU), θ-based ICs, law run.toml.  NOT a physical z=1000 IC (the δ̂ shape is
# the z=50 one; the law is normalised so that D_eff(z=20) equals the legacy D at the band top): it tests the machinery and the frame / C5 consistency.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen lib/ZoomLPT/scripts/p7a/shallow_law.jl
using ZoomLPT, CUDA, HDF5, TOML, Printf, LinearAlgebra
const ZL = ZoomLPT
include(joinpath(@__DIR__, "load.jl"))
wd5 = "/zpool/nvme/data/tabel_scratch/deepzoom/p5/shallow"; out = "/zpool/nvme/data/tabel_scratch/deepzoom/p8/shallow_ode" * get(ENV, "TAG", ""); mkpath(out)
zstart = parse(Float64, get(ENV, "ZSTART", "1000")); rank = parse(Int, get(ENV, "RANK", "3"))
prov = TOML.parsefile(joinpath(wd5, "provenance.toml")); reg = prov["region"]; cfg5 = TOML.parsefile(joinpath(wd5, "run.toml"))
L = 100.0; Ωm = 0.3099; z_end = 20.0; a_end = 1 / (1 + z_end)
R_T = reg["R_T"]; R_N = reg["R_N"]; wS = reg["w"]; h_top = reg["h_top"]; tt = reg["t"]; qc0 = Float64.(reg["q_requested"])
logf = open(joinpath(out, "driver.log"), "w"); log_(args...) = (s = string(args...); println(s); println(logf, s); flush(logf))
bg, lt = load_lin(; zstart, kmax_ext=1e5)
a0 = exp(lt.lna[1]); kband = (0.05, 80.0); kref = 80.0
law0 = ode_law(lt, :c; kband, arange=(a0, a_end), nodes=400)
unscaled = sum(lin_c(law0, a_end) .* lin_B(law0, kref)); scale = ZL.growth_D(a_end; Ωm) / unscaled
law = ode_law(lt, :c; kband, arange=(a0, a_end), nodes=400, scale)
LT = LawTime(law, bg; order2=true, kref)
log_(@sprintf("law: ODE rank %d over k in [%g, %g], z %g -> %g: max rel err %.2e (g), %.2e (dg/dlna); scale %.5f; D_eff(z=20) = %.5f (legacy %.5f)", 2, kband..., zstart, z_end, law.err, law.err_dg, scale,
              sum(lin_c(law, a_end) .* lin_B(law, kref)), ZL.growth_D(a_end; Ωm)))
rd(nm) = begin
    d = joinpath(wd5, "music_" * nm); sh = ZL.music_domain_shift(joinpath(d, "music.conf_log.txt"))
    ZL.read_music_generic(joinpath(d, "ic.hdf5"); boxlength=L, shift=sh, fields=(:delta,)), sh, ZL.music_dplus_start(joinpath(d, "music.conf_log.txt"))
end
in1, sh, Din = rd("inside_1lpt"); in2, _, _ = rd("inside_2lpt"); out1, _, Dout = rd("outside_1lpt"); out2, _, _ = rd("outside_2lpt")
q_ref = collect(ZL.music_level_center(in1, in1.levelmax; near=qc0)); origin = ZL.lattice_origin(in1, in1.levelmax)
mk = (f, o) -> ZL.DeepDisp.deepdisp_provider(; order=o, filter=f)
t0 = time()
src_in = ZL.nested_sources_law(in1, in2; q_ref, D=Din, law, make_provider=mk, origin)
src_out = ZL.nested_sources_law(out1, out2; q_ref, D=Dout, law, make_provider=mk, origin)
log_(@sprintf("components provider: %.1f s; orders %d; inside %d outside %d cells", time() - t0, src_in.order, length(src_in), length(src_out)))
mpsi = ZL.nested_mean_psi(src_in, R_T)
NS = ZL.nested_setup(src_out; R_N=R_T, w=wS, h_top, t=tt, l_max=24, mean_psi=mpsi, law=LT)
Dgrid = range(LT.D[1], LT.D[end]; length=120)
vr = ZL.nested_valid_range(NS; Dgrid)
D_end = lt_D(LT, a_end); D_run = min(D_end, 0.9 * vr.Dmax)
log_(@sprintf("validity: D_max = %.5f, D(z_end) = %.5f -> D_run = %.5f (a_run %.5f, z %.2f)", vr.Dmax, D_end, D_run, lt_a(LT, D_run), 1 / lt_a(LT, D_run) - 1))
ic = ZL.hybrid_particles(src_in, R_T; a0, Omega_m=Ωm, law=LT)
log_(@sprintf("hybrid particles %d, sumV %.6g; frame x_c0_rel %s, |p_f0| %.3e", length(ic.V), sum(ic.V), string(round.(ic.x_c0_rel, sigdigits=4)), norm(ic.p_f0)))
t1 = time()
tab = ZL.generate_table_nested(NS; N_t=parse(Int, get(ENV, "NT", "16")), Drange=(LT.D[1] * 0.97, D_run), device=:gpu, Omega_m=Ωm, filter_kc=reg["filter_kc"], filter_n=6.0, rel_frame=true,
                               cosmology=Dict("box_size" => L, "Omega_m" => Ωm, "z_start" => zstart), provenance=Dict("p7a" => "scale-dependent growth law, CLASS z_start=$zstart"),
                               growth=ZL.law_dict(LT, law))
tab.criterion["q_ref_level"] = origin.level; tab.criterion["q_ref_idx2"] = join(string.(origin.idx2), ",")
tp = joinpath(out, "table.h5"); ZL.write_table(tp, tab)
log_(@sprintf("table %.1f s: D in [%.5f, %.5f], shell %d elements (orders %d), growth law stored", time() - t1, tab.domain[1], tab.domain[2], length(tab.shell.V), tab.lpt_order))
ip = joinpath(out, "ics.h5"); ZL.write_deep_zoom_ics(ip, ic; attrs=Dict("R_N" => R_N, "R_T" => R_T, "spec" => "shallow_ode"), origin)
a_run = lt_a(LT, D_run)
cfg = copy(cfg5); cfg["table"] = tp; cfg["ics"] = ip; cfg["a_start"] = a0; cfg["a_end"] = a_run; cfg["n_steps"] = parse(Int, get(ENV, "NSTEPS", "120")); cfg["z_end_valid"] = 1 / a_run - 1
cfg["Omega_m"] = Ωm; cfg["name"] = "shallow_ode"
open(joinpath(out, "run.toml"), "w") do io; TOML.print(io, cfg); end
log_("done")
