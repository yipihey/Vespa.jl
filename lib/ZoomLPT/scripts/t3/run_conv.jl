# T3 conventional-zoom runs on the GPU: conv-MUSIC and conv-merge for halo01-03 (6 runs), periodic multi-mass PM, Float32, same step list / mesh as the parent.
# Run: JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu lib/ZoomLPT/scripts/t3/run_conv.jl [variants=merge,music] [halos]
using CUDA, ZoomLPT, HDF5, Printf, Statistics
const ZL = ZoomLPT
include(joinpath(@__DIR__, "common.jl"))
const VARIANTS = split(length(ARGS) >= 1 ? ARGS[1] : "merge,music", ',')
const SEL = length(ARGS) >= 2 ? split(ARGS[2], ',') : HALOS
al = step_list(); snap_i = Dict(step_of_z(al, z) => (j, z) for (j, z) in enumerate(OUT_Z))
for name in SEL, var in VARIANTS
    fn = joinpath(WJ, "ics", "conv_$(var == "merge" ? "merge" : "music")_$name.h5")
    out = joinpath(WJ, "runs", "conv_$(var)_$name.h5")
    isfile(out) && (say("exists: $out"); continue)
    x, p, V, level, id = h5open(fn, "r") do h; (read(h["x"]), read(h["p"]), read(h["V"]), read(h["level"]), read(h["id"])); end
    n = size(x, 2)
    t_setup = @elapsed g = ZL.gpu_periodic(x, p, V; N = NP, L = L_BOX, Ωm = OMEGA_M, a = al[1])
    pos_out = zeros(3, n, 3); mom_out = zeros(3, n, 3); tstep = zeros(length(al) - 1)
    CUDA.@sync ZL.gpu_compute_accel!(g, al[1])
    tlast = Ref(time()); t0 = time()
    ZL.gpu_periodic_run!(g, al[2:end]; callback = (gg, i) -> begin
        tstep[i] = time() - tlast[]
        if haskey(snap_i, i + 1)
            j, z = snap_i[i+1]
            pos_out[:, :, j] = ZL.gpu_periodic_positions(gg); mom_out[:, :, j] = ZL.gpu_periodic_momenta(gg)
        end
        tlast[] = time()
    end)
    wall = time() - t0
    h5open(out * ".tmp", "w") do h
        h["pos_out"] = pos_out; h["mom_out"] = mom_out; h["V"] = V; h["level"] = level; h["id"] = id; h["out_z"] = OUT_Z
        h["a"] = al; h["step_seconds"] = tstep
        a = attrs(h); a["variant"] = var; a["target"] = name; a["n"] = n; a["mesh"] = NP; a["wall_run_s"] = wall; a["setup_s"] = t_setup
        a["gpu"] = "RTX A6000 Float32"; a["gpu_mem_gib"] = (CUDA.total_memory() - CUDA.free_memory()) / 2^30
        a["nsteps"] = length(al) - 1; a["median_step_s"] = median(tstep[2:end])
    end
    mv(out * ".tmp", out; force = true)
    say(@sprintf("%s %s: n=%d, run %.2f s, median %.1f ms/step", var, name, n, wall, 1e3 * median(tstep[2:end])))
    g = nothing; GC.gc(); CUDA.reclaim()
end
say("DONE")
