# P5 validation (i): shallow end-to-end case.   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen shallow_case.jl [dry33]
include(joinpath(@__DIR__, "prepare_deep_zoom.jl"))
const P5 = "/zpool/nvme/data/tabel_scratch/deepzoom/p5"
if get(ARGS, 1, "") == "dry33"
    spec = DeepZoomSpec(; name="dry33", descriptor="[Panph1,L9,(97,13,201),S1,CH-999,VESPA_P5_L100]", target=(; centre=(39.55, 33.50, 16.31)), levelmax=33, R_N=1.0e-6, z_end=20.0)   # microhalo-scale region: 86 finest cells per R_N
    r = prepare_deep_zoom(spec; workdir=joinpath(P5, "dry33"), dry_run=true)
    println(r.status, ": ", r.message)
else
    spec = DeepZoomSpec(; name="shallow_halo", descriptor="[Panph1,L9,(97,13,201),S1,CH-999,VESPA_P5_L100]", target=(; mass=1e11), z_end=20.0, tau=0.4)
    r = prepare_deep_zoom(spec; workdir=joinpath(P5, "shallow"))
    println(r.status)
end
