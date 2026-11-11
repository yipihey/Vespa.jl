# WP-L step 2b: parent PM run on the GPU (Float32 periodic CIC + FD4, hi/lo compensated positions), 512^3 particles on a 512^3 mesh,
# 200 steps (uniform in ln a per segment) z = 200 -> 20 with snapshots at z = 30, 25, 20.  mode "chaos": initial positions +U(-1,1) 1e-6 h_mesh.
# usage: JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/t4 parent_run.jl parent|chaos
using CUDA, ZoomLPT, DiscoDJNative, FFTW, HDF5, Printf, Random, Statistics, Dates
include(joinpath(@__DIR__, "common.jl"))
const ZL = ZoomLPT
mode = ARGS[1]; mode in ("parent", "chaos") || error("mode")
outdir = joinpath(WL, get(ENV, "T4_OUTNAME", mode)); mkpath(outdir)
const F64FINAL = get(ENV, "T4_F64FINAL", "0") == "1"      # also dump the final (z = 20) Float64 positions (hi + lo) for the chaos-amplification diagnostic
nvml_used() = parse(Int, strip(read(`nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`, String))) / 1024
t_load = @elapsed begin
    x = h5open(f -> read(f["x"]), joinpath(WL, "ics", "parent_ics.h5"), "r")
    p = h5open(f -> read(f["p"]), joinpath(WL, "ics", "parent_ics.h5"), "r")
end
V = fill(H_MESH^3, NP^3)
if mode == "chaos"
    rng = MersenneTwister(20261111)
    x .+= (2 .* rand(rng, size(x)...) .- 1) .* (1e-6 * H_MESH)
end
say(@sprintf("%s: ICs loaded (%.1f s), n = %d", mode, t_load, size(x, 2)))
al = step_list(); snap_i = Dict(step_of_z(al, z) => z for z in OUT_Z)
t_up = @elapsed g = ZL.gpu_periodic(x, p, V; N = NP, L = L_BOX, Ωm = OMEGA_M, a = al[1])
x = p = V = nothing; GC.gc()
say(@sprintf("gpu_periodic built (%.1f s); GPU used %.2f GiB (nvml)", t_up, nvml_used()))
tstep = zeros(length(al) - 1); peak = Ref(nvml_used()); tsnap = Ref(0.0)
CUDA.@sync ZL.gpu_compute_accel!(g, al[1])
peak[] = max(peak[], nvml_used())
tlast = Ref(time()); t0 = time()
ZL.gpu_periodic_run!(g, al[2:end]; callback = (gg, i) -> begin
    tstep[i] = time() - tlast[]
    if haskey(snap_i, i + 1)
        z = snap_i[i+1]
        ts = @elapsed begin
            pos = Float32.(ZL.gpu_periodic_positions(gg)); pos .= ifelse.(pos .>= Float32(L_BOX), 0f0, pos)
            h5open(joinpath(outdir, @sprintf("snap_z%.1f.h5", z)), "w") do h
                h["pos"] = pos; h["mom"] = Float32.(ZL.gpu_periodic_momenta(gg))
                a = attrs(h); a["z"] = z; a["a"] = gg.a; a["step"] = i; a["L"] = L_BOX; a["N"] = NP
                a["layout"] = "pos,mom: [3, N^3] Float32, lattice index e = i + N(j-1) + N^2(k-1); pos wrapped to [0,L) (hi+lo -> Float32); mom = a^2 dx/dt (H0 = 1)"
            end
        end
        tsnap[] += ts; say(@sprintf("snapshot z=%.1f (step %d, a=%.6f) written in %.1f s", z, i, gg.a, ts))
    end
    if i % 20 == 0
        peak[] = max(peak[], nvml_used())
        say(@sprintf("step %d/%d a=%.5f z=%.2f  %.1f ms/step  GPU %.2f GiB", i, length(al) - 1, gg.a, 1 / gg.a - 1, 1e3 * tstep[i], nvml_used()))
    end
    tlast[] = time()
end)
wall = time() - t0
h5open(joinpath(outdir, "steps.h5"), "w") do h
    h["a"] = al; h["z"] = 1 ./ al .- 1; h["step_seconds"] = tstep
    a = attrs(h)
    a["mode"] = mode; a["nsteps"] = length(al) - 1; a["wall_s"] = wall; a["snapshot_io_s"] = tsnap[]; a["upload_s"] = t_up
    a["gpu"] = "RTX A6000 Float32, JULIA_CUDA_HARD_MEMORY_LIMIT=" * get(ENV, "JULIA_CUDA_HARD_MEMORY_LIMIT", "unset")
    a["gpu_peak_gib_nvml"] = peak[]; a["n"] = NP^3; a["mesh"] = NP; a["Omega_m"] = OMEGA_M; a["L"] = L_BOX
    a["step_rule"] = "200 steps, uniform in ln a within the segments z200->30, 30->25, 25->20 (counts proportional to the ln a span)"
    a["perturbation"] = mode == "chaos" ? "x += uniform(-1,1)*1e-6*h_mesh per coordinate, MersenneTwister(20261111), applied to the 2LPT ICs (Float64) before the hi/lo split" : "none"
    for (k, v) in g.timers; a["timer_" * String(k)] = v; end
end
F64FINAL && h5open(f -> (f["x"] = ZL.gpu_periodic_positions(g)), joinpath(outdir, "final_x64.h5"), "w")
say(@sprintf("DONE %s: wall %.1f s, median step %.1f ms, snapshot I/O %.1f s, peak GPU %.2f GiB", mode, wall, 1e3 * median(tstep[2:end]), tsnap[], peak[]))
