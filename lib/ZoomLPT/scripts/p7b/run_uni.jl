# Periodic unigrid reference of the 128 Mpc/h universe (P4a descriptor), species velocity-field run B: DM_rho = G_c = t_c, BA_rho = G_b = t_b.
#   julia -t 8 --project=lib/ZoomLPT/scripts lib/ZoomLPT/scripts/p7b/run_uni.jl <zstart> <level> [tag]
include(joinpath(@__DIR__, "common.jl"))
z = parse(Int, ARGS[1]); lev = parse(Int, ARGS[2]); tag = length(ARGS) >= 3 ? ARGS[3] : "uni$(lev)"
cl = read_class(z); s8 = calibrate_sigma8(z)
tf = joinpath(P7B_ROOT, "tf", "tfB_z$(z).txt"); mkpath(dirname(tf))
write_tf(tf, cl.k; c2=cl.tc, c3=cl.tb, c7=ftot(cl))
out = run_music(music_conf(joinpath(P7B_ROOT, "uni", "$(tag)_B_z$z"); zstart=z, levelmin=lev, levelmax=lev, tf, sigma8=s8))
println(out)
