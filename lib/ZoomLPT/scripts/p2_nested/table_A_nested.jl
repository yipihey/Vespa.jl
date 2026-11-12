# Nested-source table of the validation-2 universe (levelmin 7, levelmax 9) on the GPU.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen lib/ZoomLPT/scripts/p2_nested/table_A_nested.jl
using CUDA
include(joinpath(@__DIR__, "common_tab.jl"))
q_ref = [37.0, 52.0, 44.0]
t0 = time()
src, meta = p2_read_nested("A_nest_1lpt", "A_nest_2lpt"; q_ref)
@printf("read + assemble: %.1f s; shift %s D+ %.7f; elements %d; tiling err %.2e\n", time() - t0, meta.shift, meta.D, length(src), ZL.nested_check_tiling(src))
for (il, l) in enumerate(src.levels)
    @printf("  level %d: dx %.4f  cells %s  true start %s  own %d\n", l, src.level_dx[il], src.level_n[il], src.level_start[il], src.level_sizes[il])
end
h = P2_BOX / 2^9
NS = ZL.nested_setup(src; R_N=5.0, w=3.3, h_top=h, l_max=24)
@printf("R_S=%.3f t=%.3f R_out=%.1f t_out=%.1f ; per-level S %s inner %s rem %s ; nonroot rem %d\n", NS.R_S, NS.t, NS.R_out, NS.t_out,
        NS.info.per_level_S, NS.info.per_level_inner, NS.info.per_level_rem, NS.info.n_rem_nonroot)
println("mean_psi = ", NS.mean_psi)
t1 = time()
tab = ZL.generate_table_nested(NS; N_t=16, device=:gpu, filter_kc=2.0106, filter_n=6.0,
                               provenance=Dict("music2_config_outside" => read(joinpath(P2DIR, "A_nest_2lpt", "music.conf"), String)))
@printf("table: %.1f s, M=%d R_proj=%.3f, Rv(D) %s\n", time() - t1, tab.criterion["mesh_M"], tab.criterion["R_proj_fixed"], round.(tab.R_valid[[1, end]], digits=3))
ZL.write_table(joinpath(P2DIR, "A_nested_table.h5"), tab)
println("written")
