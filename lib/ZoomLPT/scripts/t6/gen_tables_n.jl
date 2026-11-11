# T6 step 2 (GPU): tables for the hybrid zooms.  generate_table's `R_N` is the radius of the Lagrangian sphere {s < R_N} whose lattice points are
# NOT in the table (they are the N-body particles); for the hybrid it is set to R_T (the particles tile exactly {s < R_T}, see build_blocks).
# w = 0.64 R_T, t = 4h, 3LPT, k_c = 0.245, n = 6, l_max = 24, N_t = 16 (as frozen).  Feasibility R_T + w + t/2 <= 0.35 L is checked.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen lib/ZoomLPT/scripts/t6/gen_tables_n.jl
using CUDA, DiscoDJNative, HDF5, FFTW, Printf, Statistics, SHA
using ZoomLPT
const ZL = ZoomLPT
include(joinpath(@__DIR__, "common_n.jl")); include(joinpath(@__DIR__, "..", "t2a", "lib.jl"))
ZL.IMAGE_DIPOLE_FIX[] || error("IMAGE_DIPOLE_FIX is false")
f = load_field(); D0 = ZL.growth_D(1 / (1 + ZSTART_PM); Ωm = OMEGA_M)
tg = h5open(joinpath(WG, "targets.h5"), "r")
for n in HALOS, fac in RT_FACS
    path = joinpath(TDIR, @sprintf("%s_%s.h5", n, rtname(fac))); isfile(path) && (say("exists: $path"); continue)
    q_c = read(tg[n]["q_c"]); R_L = read_attribute(tg[n], "R_L"); RN = R_L + BFINE; RT = fac * RN; w = 0.64RT; t = 4H_MESH
    feas = RT + w + t / 2 <= 0.35L_BOX
    say(@sprintf("%s %s: R_N=%.2f R_T=%.2f w=%.2f  R_T+w+t/2=%.2f vs 0.35L=%.1f -> %s", n, rtname(fac), RN, RT, w, RT + w + t / 2, 0.35L_BOX, feas ? "feasible" : "INFEASIBLE"))
    feas || error("infeasible case: report and choose closest feasible (not needed in this universe)")
    t0 = time()
    prov = Dict("target" => n, "variant" => "T6 hybrid", "R_L" => R_L, "R_N_fine" => RN, "R_T" => RT, "fac" => fac, "generator" => "ZoomLPT GPU lean (WP-N, IMAGE_DIPOLE_FIX=true)",
                "panphasia_descriptor" => DESCRIPTOR, "delta_file" => "delta_L500_N256.h5", "w_over_RT" => 0.64)
    tab = ZL.generate_table(f; N_t = NT, Drange = (D0, 1.0), Omega_m = OMEGA_M, device = :gpu, lean = true, q_c, R_N = RT, w, t,
                            order = 3, k_c = KC, n = NFILT, l_max = LMAX, provenance = prov,
                            cosmology = Dict("sigma_8" => 0.8102, "n_s" => 0.96822, "H0" => 67.742, "Omega_b" => 0.048891054, "transfer" => "CLASS"))
    tt = time() - t0
    ZL.write_table(path * ".tmp", tab); ZL.read_table(path * ".tmp"); mv(path * ".tmp", path)
    # consistency with the particle sets: shell q has s >= R_T, and (#particle lattice points) + nS = #{s < R_S + t/2}
    sl = lattice_s(q_c); nS = length(tab.shell.V)
    hy = joinpath(ICDIR, @sprintf("hyb_%s_%s.h5", n, rtname(fac)))
    npts = isfile(hy) ? sum(Int.(h5open(h -> read(h["npts"]), hy, "r"))) : -1
    smin = minimum(s_of(Tuple(tab.shell.q[:, j]), q_c) for j in 1:nS)
    say(@sprintf("%s: %.1f s, M=%s, R_S=%.2f, nS=%d, min s(shell)=%.4f >= R_T=%.4f; particle lattice pts %d + nS %d = %d vs #{s<R_S+t/2} = %d", basename(path), tt, string(get(tab.criterion, "mesh_M", "?")),
                 tab.R_S, nS, smin, RT, npts, nS, npts + nS, count(<(tab.R_S + t / 2), sl)))
    GC.gc(); CUDA.reclaim()
end
say("DONE")
