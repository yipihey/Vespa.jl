# T3 floor: the unigrid parent on the GPU (Float32, periodic PM) from parent_ics with the same step list; snapshots at z = 1, 0.5, 0 (full).
# Also writes the parent 2LPT ICs (Float64) to WJ/ics/parent_ics.h5 for the conv-merge builder.
# Run: JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu lib/ZoomLPT/scripts/t3/run_floor.jl
using CUDA, ZoomLPT, DiscoDJNative, HDF5, FFTW, Printf, Random, Statistics
include(joinpath(@__DIR__, "common.jl")); include(joinpath(@__DIR__, "..", "t2a", "lib.jl"))
const OUT = joinpath(WJ, "floor")
icfile = joinpath(WJ, "ics", "parent_ics.h5")
t_ic = @elapsed begin
    f = load_field()
    x, p, V = make_ics(f)
    f = nothing
end
say(@sprintf("parent ICs: %.1f s, n = %d, sum V = %.6f (L^3 = %.6f)", t_ic, size(x, 2), sum(V), L_BOX^3))
if !isfile(icfile)
    h5open(icfile * ".tmp", "w") do h
        h["x"] = x; h["p"] = p; h["V"] = V
        a = attrs(h); a["a_start"] = 1 / (1 + ZSTART_PM); a["order"] = 2; a["Omega_m"] = OMEGA_M; a["layout"] = "lattice order e = i + N(j-1) + N^2(k-1); x,p,V as returned by ZoomLPT.parent_ics (Float64)"
    end
    mv(icfile * ".tmp", icfile)
end
al = step_list(); snap_i = Dict(step_of_z(al, z) => z for z in OUT_Z)
g = ZL.gpu_periodic(x, p, V; N = NP, L = L_BOX, Ωm = OMEGA_M, a = al[1])
x = p = nothing; GC.gc()
tstep = zeros(length(al) - 1)
CUDA.@sync ZL.gpu_compute_accel!(g, al[1])
tlast = Ref(time()); t0 = time()
ZL.gpu_periodic_run!(g, al[2:end]; callback = (gg, i) -> begin
    tstep[i] = time() - tlast[]
    if haskey(snap_i, i + 1)
        z = snap_i[i+1]
        pos = Float32.(ZL.gpu_periodic_positions(gg)); pos .= ifelse.(pos .>= Float32(L_BOX), 0f0, pos)
        h5open(joinpath(OUT, @sprintf("snap_z%.1f.h5", z)), "w") do h
            h["pos"] = pos; h["mom"] = Float32.(ZL.gpu_periodic_momenta(gg))
            a = attrs(h); a["z"] = z; a["a"] = gg.a; a["step"] = i; a["L"] = L_BOX; a["N"] = NP
        end
        say(@sprintf("snapshot z=%.1f (step %d)", z, i))
    end
    i % 25 == 0 && say(@sprintf("step %d/%d a=%.4f  %.1f ms/step", i, length(al) - 1, gg.a, 1e3 * tstep[i]))
    tlast[] = time()
end)
wall = time() - t0
h5open(joinpath(OUT, "steps.h5"), "w") do h
    h["a"] = al; h["step_seconds"] = tstep
    a = attrs(h); a["wall_s"] = wall; a["ics_s"] = t_ic; a["n"] = NP^3; a["mesh"] = NP; a["gpu"] = "RTX A6000 Float32"
    a["gpu_mem_gib"] = (CUDA.total_memory() - CUDA.free_memory()) / 2^30
    for (k, v) in g.timers; a["timer_" * String(k)] = v; end
end
say(@sprintf("DONE floor: wall %.1f s, median step %.1f ms", wall, 1e3 * median(tstep[2:end])))
