# P6a task 3: target modes (b) on the real parent: GPU periodic PM of the 100 Mpc/h PANPHASIA universe (256^3) + FoF; two picks.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen lib/ZoomLPT/scripts/p6a/select_targets_demo.jl
include(joinpath(@__DIR__, "..", "p5_driver", "prepare_deep_zoom.jl"))
wd = "/zpool/nvme/data/tabel_scratch/deepzoom/p6a/select"; mkpath(wd)
log_(s...) = (println(s...); open(joinpath(wd, "driver.log"), "a") do io; println(io, s...); end)
tf_in = TF_UNFILTERED; a0 = 1 / 51
for pick in (:most_massive, :most_isolated)
    spec = DeepZoomSpec(; name="sel_$pick", descriptor="[Panph1,L9,(97,13,201),S1,CH-999,VESPA_P5_L100]",
                        target=(; halo=(; mass_bin=(1e11, 1e12), z=0.0, pick, level=8, nsteps=60)))
    sel = resolve_halo_target(spec, wd, tf_in, a0, log_)
    println(pick, ": qc = ", sel.qc, " M = ", sel.mass, " R_L = ", sel.R_L, " d_iso/R200 = ", sel.d_iso_R, "; candidates ", length(sel.candidates.index))
end
