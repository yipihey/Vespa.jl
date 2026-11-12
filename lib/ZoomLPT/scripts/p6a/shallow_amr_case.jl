# P6a task 4: the shallow end-to-end case (1e11 Msun/h, 100 Mpc/h, z 50 -> 20, MUSIC levels 7..11) re-prepared with the P6a layout (MUSIC region sized by R_S, n_amr = 2).
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen lib/ZoomLPT/scripts/p6a/shallow_amr_case.jl
include(joinpath(@__DIR__, "..", "p5_driver", "prepare_deep_zoom.jl"))
spec = DeepZoomSpec(; name="shallow_halo_amr", descriptor="[Panph1,L9,(97,13,201),S1,CH-999,VESPA_P5_L100]", target=(; mass=1e11), z_end=20.0, tau=0.4, n_amr=2)
r = prepare_deep_zoom(spec; workdir="/zpool/nvme/data/tabel_scratch/deepzoom/p6a/shallow")
println(r.status)
