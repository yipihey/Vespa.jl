# Large random-phase box (MUSIC RNG) to test the amplitude/Maxwellian distribution of v_bc without the 128 Mpc/h box's missing long modes.
#   julia -t 8 --project=lib/ZoomLPT/scripts lib/ZoomLPT/scripts/p7b/run_bigbox.jl <zstart> <level> <boxlength> <seed>
include(joinpath(@__DIR__, "common.jl"))
z = parse(Int, ARGS[1]); lev = parse(Int, ARGS[2]); L = parse(Float64, ARGS[3]); seed = parse(Int, ARGS[4])
cl = read_class(z); s8 = calibrate_sigma8(z)
tf = joinpath(P7B_ROOT, "tf", "tfB_z$(z).txt"); isfile(tf) || write_tf(tf, cl.k; c2=cl.tc, c3=cl.tb, c7=ftot(cl))
out = run_music(music_conf(joinpath(P7B_ROOT, "big", "L$(Int(L))_n$(2^lev)_s$(seed)_B_z$z"); zstart=z, levelmin=lev, levelmax=lev, tf, sigma8=s8, boxlength=L, rng=:seed, seed))
println(out)
