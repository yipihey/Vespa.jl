# P2 validation 3: deep nested case (levelmin 7 → levelmax LMAX, 128-cell finest patch).  Timing, memory, element counts per level, Chebyshev off-node error.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen lib/ZoomLPT/scripts/p2_nested/table_deep.jl LMAX
using CUDA, Random
include(joinpath(@__DIR__, "common_tab.jl"))
lmax = parse(Int, ARGS[1])
rss() = parse(Int, split(read("/proc/self/status", String), "VmRSS:")[2] |> x -> split(x)[1]) / 1e6      # GB
t0 = time()
src, meta = p2_read_nested("D$(lmax)_1lpt", "D$(lmax)_2lpt"; q_ref=:finest)
q_ref = meta.q_ref; println("q_ref (centre of the finest patch) = ", q_ref)
@printf("read + assemble: %.1f s (host RSS %.2f GB); shift %s; elements %d; tiling err %.2e\n", time() - t0, rss(), meta.shift, length(src), ZL.nested_check_tiling(src))
h = P2_BOX / 2^lmax
R_N = 0.05; w = 0.03
NS = ZL.nested_setup(src; R_N, w, h_top=h, l_max=24)
@printf("h_top %.4e  R_N %.3f  R_S %.4f  t %.4e  R_S+t/2 %.4f ; |ψ1 - mean| of finest cell in zone N ≲ %.3e\n", h, R_N, NS.R_S, NS.t, NS.R_S + NS.t / 2,
        maximum(abs, src.psi[1][:, NS.idxN] .- NS.mean_psi[:, 1]))
@printf("%5s %10s %20s %9s %9s %9s %9s %9s\n", "level", "dx", "n cells", "own", "zone N", "zone S", "inner", "rem")
for (il, l) in enumerate(src.levels)
    nN = count(e -> src.li[e] == il, NS.idxN)
    @printf("%5d %10.3e %20s %9d %9d %9d %9d %9d\n", l, src.level_dx[il], string(src.level_n[il]), src.level_sizes[il], nN, NS.info.per_level_S[il], NS.info.per_level_inner[il], NS.info.per_level_rem[il])
end
@printf("total: own %d  N %d  S %d  inner %d  rem %d ; non-root remainder elements: %d\n", NS.info.n_total, NS.info.n_N, NS.info.n_S, NS.info.n_inner, NS.info.n_rem, NS.info.n_rem_nonroot)
println("mean_psi = ", vec(NS.mean_psi))
DR = (0.02, 0.6)    # the tabulated range must stay inside the validity range (R_valid(D) > R_N,Euler/0.7); the first shell-crossing singularities of the F sources appear at D ≈ 0.9 for this random target
mem0 = CUDA.total_memory() - CUDA.available_memory()
tab = nothing
for rep in 1:2
    t1 = time()
    global tab = ZL.generate_table_nested(NS; N_t=16, Drange=DR, device=:gpu, filter_kc=2.0106, filter_n=6.0)
    mem = (CUDA.total_memory() - CUDA.available_memory()) / 2^30
    @printf("table #%d: %.2f s, M=%d, R_proj=%.3f, device mem (used after, incl. pool) %.2f GiB, host RSS %.2f GB\n", rep, time() - t1, tab.criterion["mesh_M"], tab.criterion["R_proj_fixed"], mem, rss())
end
alm, Rv, gi = ZL.gpu_far_fields_nested(NS, tab.D[1:3]; mesh=tab.criterion["mesh_M"])
println("engine timers (3 D nodes, s): ", Dict(k => round(v, digits=3) for (k, v) in gi.timers))
@printf("R_valid(D) at nodes: %s\n", join([@sprintf("%.3f", v) for v in tab.R_valid[[1, 4, 8, 12, 16]]], " "))
ZL.write_table(joinpath(P2DIR, "D$(lmax)_nested_table.h5"), tab)
# ---- Chebyshev off-node smoothness: engine at off-node D vs the interpolated table.  The multipole series is only valid inside the sources:
#      test points fill a ball of radius ρ·min_D R_valid(D) (ρ = 0.5 and 0.7, the T2a rule R_N,Euler ≤ 0.7 R_valid), NOT the Lagrangian R_N (R_valid shrinks to ~R_N at D → 1)
rng = MersenneTwister(1)
Doff = [0.0337, 0.0711, 0.1523, 0.31, 0.47, 0.57]
almo, Rvo, _ = ZL.gpu_far_fields_nested(NS, Doff; mesh=tab.criterion["mesh_M"])
Rvmin = minimum(tab.R_valid)
@printf("min_D R_valid = %.4f ; table nodes R_valid range %.4f … %.4f\n", Rvmin, maximum(tab.R_valid), Rvmin)
for ρ in (0.5, 0.7)
    pts = zeros(3, 400)
    for i in 1:400; v = randn(rng, 3); pts[:, i] = ρ * Rvmin * rand(rng)^(1 / 3) .* v ./ norm(v); end
    @printf("ρ = %.1f (ball radius %.4f)\n%8s  %12s %12s %12s   (rms |Δg| over 400 points relative to rms g of the engine value: all l / l≥2 / l=1)\n", ρ, ρ * Rvmin, "D", "tot", "l>=2", "l=1")
    for (k, D) in enumerate(Doff)
        a_t, = ZL.table_eval(tab, D)
        ge = ZL.eval_accel(almo[:, k], pts); gt = ZL.eval_accel(a_t, pts)
        ge2 = ZL.eval_accel(almo[:, k], pts; lmin=2); gt2 = ZL.eval_accel(a_t, pts; lmin=2)
        ge1 = ge .- ge2; gt1 = gt .- gt2
        @printf("%8.4f  %12.3e %12.3e %12.3e\n", D, rms_g(gt .- ge) / rms_g(ge), rms_g(gt2 .- ge2) / rms_g(ge2), rms_g(gt1 .- ge1) / rms_g(ge1))
    end
end
# the direct-sum part alone is analytic in D; the mesh parts are C²
println("done")
