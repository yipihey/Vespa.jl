# WP-M step A1: post-fix B = 10 and 15 tables for halo01-10 from the fixed GPU generator (lean), parameters of the pre-fix tables:
# order 3, k_c = 0.245, n = 6, N_t = 16, l_max = 24, w = 0.64 R_N, t = 4 h_mesh, D in [D(a=1/50), 1], defaults otherwise (mesh = :auto).
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen gen_tables.jl
using CUDA, DiscoDJNative, HDF5, FFTW, Printf, Statistics, SHA
using ZoomLPT
const ZL = ZoomLPT
include(joinpath(@__DIR__, "common_m.jl")); include(joinpath(@__DIR__, "..", "t2a", "lib.jl"))
ZL.IMAGE_DIPOLE_FIX[] || error("IMAGE_DIPOLE_FIX is false")
say("IMAGE_DIPOLE_FIX[] = $(ZL.IMAGE_DIPOLE_FIX[])  ZoomLPT git: " * strip(read(`git -C $(@__DIR__) rev-parse --short HEAD`, String)))
f = load_field(); D0 = ZL.growth_D(1 / (1 + ZSTART_PM); Ωm = OMEGA_M)
tg = h5open(joinpath(WG, "targets.h5"), "r")
for n in [@sprintf("halo%02d", i) for i in 1:10], B in (10.0, 15.0)
    path = joinpath(TDIR_F, tname(n, B)); isfile(path) && (say("exists: $path"); continue)
    q_c = read(tg[n]["q_c"]); R_L = read_attribute(tg[n], "R_L"); RN = R_L + B
    t0 = time()
    prov = Dict("target" => n, "B" => B, "variant" => "baseline-postfix", "R_L" => R_L, "generator" => "ZoomLPT GPU lean (WP-M, IMAGE_DIPOLE_FIX=true)",
                "panphasia_descriptor" => DESCRIPTOR, "delta_file" => "delta_L500_N256.h5", "w_over_RN" => 0.64)
    tab = ZL.generate_table(f; N_t = NT, Drange = (D0, 1.0), Omega_m = OMEGA_M, device = :gpu, lean = true, q_c, R_N = RN, w = 0.64RN, t = 4H_MESH,
                            order = 3, k_c = KC, n = NFILT, l_max = LMAX, provenance = prov,
                            cosmology = Dict("sigma_8" => 0.8102, "n_s" => 0.96822, "H0" => 67.742, "Omega_b" => 0.048891054, "transfer" => "CLASS"))
    tt = time() - t0
    ZL.write_table(path * ".tmp", tab); ZL.read_table(path * ".tmp"); mv(path * ".tmp", path)
    info = ZL.GPU_LAST[]
    # l >= 2 and l = 1 change relative to the pre-fix (WH) table
    old = ZL.read_table(joinpath(TDIR_PRE, tname(n, B)))
    l1 = [ZL.lm_index(1, 1), ZL.lm_index(1, -1), ZL.lm_index(1, 0)]
    gN = sqrt(mean(sum(abs2, tab.shell.psi1; dims = 1)))    # (shell rms; indicative only)
    d1 = maximum(abs.(tab.alm[l1, 1] .- old.alm[l1, 1])); rest = setdiff(1:size(tab.alm, 1), l1, 1)
    d2 = maximum(abs.(tab.alm[rest, 1] .- old.alm[rest, 1])); m2 = maximum(abs.(old.alm[rest, 1]))
    say(@sprintf("%s: %.1f s, M=%s, R_S=%.2f, nS=%d, |d a_1m|(D0)=%.3e, max|d a_l>=2|/max|a_l>=2|=%.2e, alm l=1 old=%s new=%s", basename(path), tt,
                 string(get(tab.criterion, "mesh_M", "?")), tab.R_S, length(tab.shell.V), d1, d2 / m2, string(round.(old.alm[l1, 1], sigdigits=4)), string(round.(tab.alm[l1, 1], sigdigits=4))))
    GC.gc(); CUDA.reclaim()
end
say("DONE")
