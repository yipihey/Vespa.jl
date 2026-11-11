# WP-L step 2a: 2LPT parent ICs at z = 200 on the GPU (see lib.jl), cached as Float64 x, p to WL/ics/parent_ics.h5.
# usage: JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/t4 ics_gpu.jl [ext]
using CUDA, ZoomLPT, DiscoDJNative, HDF5, FFTW, Printf, Statistics, Dates, SHA
include(joinpath(@__DIR__, "common.jl")); include(joinpath(@__DIR__, "lib.jl"))
FFTW.set_num_threads(1)
mkpath(joinpath(WL, "ics"))
ext = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 3NP ÷ 2
δ = load_delta()
MODE = Symbol(get(ENV, "ICMODE", "fast"))
t_gpu = @elapsed P = gpu_psi(δ; L = L_BOX, ext, mode = MODE)
mem_peak = (CUDA.total_memory() - CUDA.free_memory()) / 2^30
say(@sprintf("GPU shapes psi_1, psi_2: %.1f s (ext = %d, mode = %s)", t_gpu, ext, MODE))
a0 = 1 / (1 + ZSTART_PM)
t_asm = @elapsed x, p, V = assemble_ics(P; N = NP, L = L_BOX, a_start = a0, Omega_m = OMEGA_M)
say(@sprintf("assembled x, p: %.1f s; rms|psi1| = %.4e h, rms|psi2| = %.4e h (shape units); sum V = %.8f",
             t_asm, sqrt(mean(abs2, P[1])) / H_MESH, sqrt(mean(abs2, P[2])) / H_MESH, sum(V)))
h5open(joinpath(WL, "ics", "parent_ics.h5.tmp"), "w") do h
    h["x"] = x; h["p"] = p
    a = attrs(h)
    a["a_start"] = a0; a["z_start"] = ZSTART_PM; a["order"] = 2; a["Omega_m"] = OMEGA_M; a["L"] = L_BOX; a["N"] = NP
    a["method"] = "GPU Float32 DiscoDJNative compute_core (psi_1, psi_2), ext = $ext, mode = $MODE, host Float64 assembly as ZoomLPT.parent_ics"
    a["layout"] = "x,p: [3, N^3] lattice order e = i + N(j-1) + N^2(k-1); x = q + D psi1 + D^2 psi2 (cell-centred q, NOT wrapped); p = a^3 E dD/da (psi1 + 2 D psi2), H0 = 1"
    a["created"] = string(now()); a["gpu_mem_gib_after"] = mem_peak
end
mv(joinpath(WL, "ics", "parent_ics.h5.tmp"), joinpath(WL, "ics", "parent_ics.h5"); force = true)
say("wrote parent_ics.h5")
