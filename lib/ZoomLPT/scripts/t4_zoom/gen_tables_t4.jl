# WP-M B1: T4 tables with the fixed GPU generator (lean).  Per (target, tau): R_N = r_tau (WL/rtau.csv), w = 0.64 R_N, t = 4 h_mesh, order 3,
# k_c = 0.4 k_Nyq (n = 6; or 0.2 k_Nyq for the labelled diagnostic), l_max = 24, N_t = 16, D in [D(z=200), D(z=20)], mesh = :auto.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen gen_tables_t4.jl main
#   ... gen_tables_t4.jl diag A1:0.5,A2:0.4,...     (k_c = 0.2 k_Nyq, tag _kc02)
using CUDA, DiscoDJNative, HDF5, FFTW, Printf, Statistics
using ZoomLPT
const ZL = ZoomLPT
include(joinpath(@__DIR__, "common_t4.jl"))
ZL.IMAGE_DIPOLE_FIX[] || error("IMAGE_DIPOLE_FIX is false")
say("IMAGE_DIPOLE_FIX[] = true, ZoomLPT git " * strip(read(`git -C $(@__DIR__) rev-parse --short HEAD`, String)))
mode = ARGS[1]
jobs = mode == "main" ? [(n, τ, KC_FAC, "") for n in TARGETS for τ in TAUS] :
       [(split(s, ':')[1], parse(Float64, split(s, ':')[2]), KC_DIAG_FAC, "_kc02") for s in split(ARGS[2], ',')]
rt = load_rtau()
δ = h5open(f -> read(f["delta"]), joinpath(WL, "delta_L1_N512.h5"), "r")
f = ZL.linear_field(δ; L = L_BOX); δ = nothing
D0 = ZL.growth_D(1 / (1 + ZSTART_PM); Ωm = OMEGA_M); D1 = ZL.growth_D(1 / 21; Ωm = OMEGA_M)
say(@sprintf("D range [%.6g, %.6g]  k_Nyq = %.2f", D0, D1, KNYQ))
tg = h5open(joinpath(WL, "targets.h5"), "r")
for (n, τ, kfac, tag) in jobs
    path = joinpath(TDIR, tname(n, τ, tag)); isfile(path) && (say("exists: $path"); continue)
    q_c = read(tg[n]["q_c"]); RN = rt[(n, τ)]
    t0 = time()
    prov = Dict("target" => n, "tau" => τ, "k_c_over_kNyq" => kfac, "R_N" => RN, "generator" => "ZoomLPT GPU lean (WP-M, IMAGE_DIPOLE_FIX=true)", "panphasia_descriptor" => DESCRIPTOR,
                "delta_file" => "wpL/delta_L1_N512.h5", "w_over_RN" => 0.64)
    tab = ZL.generate_table(f; N_t = NT, Drange = (D0, D1), Omega_m = OMEGA_M, device = :gpu, lean = true, q_c, R_N = RN, w = 0.64RN, t = 4H_MESH,
                            order = 3, k_c = kfac * KNYQ, n = NFILT, l_max = LMAX, provenance = prov,
                            cosmology = Dict("sigma_8" => SIGMA8, "n_s" => 0.96822, "H0" => 67.742, "Omega_b" => 0.048891054, "transfer" => "CLASS"))
    tt = time() - t0
    ZL.write_table(path * ".tmp", tab); ZL.read_table(path * ".tmp"); mv(path * ".tmp", path)
    info = ZL.GPU_LAST[]
    say(@sprintf("%s: table %.1f s, M=%d nN=%d nS=%d R_N=%.5f R_S=%.5f, timers: %s", basename(path), tt, info.M, info.nN, info.nS, tab.R_N, tab.R_S,
                 join(("$k=$(round(v, digits=2))" for (k, v) in sort(collect(info.timers); by = first)), " ")))
    GC.gc(true); CUDA.reclaim()
end
say("DONE")
