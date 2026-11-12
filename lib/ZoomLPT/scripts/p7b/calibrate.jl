# julia -t 4 --project=lib/ZoomLPT/scripts lib/ZoomLPT/scripts/p7b/calibrate.jl 1000 1100 1500
include(joinpath(@__DIR__, "common.jl"))
for z in parse.(Int, ARGS); @printf("z=%d  sigma8_cal = %.6f\n", z, calibrate_sigma8(z)); end
