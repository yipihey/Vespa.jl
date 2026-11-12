# GPU-vs-CPU check of the NESTED-source table generator (P2), run in a subprocess by test/test_generator_gpu.jl.  Exit code 0 = pass, 77 = no GPU.
using CUDA, DiscoDJNative, Test, Random, Statistics, LinearAlgebra
import ZoomLPT; const ZL = ZoomLPT
CUDA.functional() || (println("no functional GPU"); exit(77))
Np = 32; L = 64.0; h = L / Np
pk(k) = 40.0 * (k / 0.3)^(-1.5) * exp(-(k / 3.0)^2)
f0 = ZL.linear_field_from_seed(Np, L, pk; seed=3)
f = ZL.linear_field(f0.delta .* (0.6 / std(f0.delta)); L)
q_c = [32.0, 32.0, 32.0]
rms(g) = sqrt(mean(sum(abs2, g; dims=1)))
S = ZL.ZoomSetup(f; q_c, R_N=6.0, w=8.0, order=2, l_max=16)
zs = S.zs
src = ZL.nested_from_unigrid(S.shapes.psi, L; q_ref=q_c, nlev=3, patches=[((2, 2, 2), (14, 14, 14)), ((6, 6, 6), (26, 26, 26))])
@testset "GPU nested far field vs CPU nested (Np = 32 restriction hierarchy)" begin
    for nrm in (false, true)
        NS = ZL.nested_setup(src; R_N=6.0, w=8.0, h_top=h, R_out=S.R_out, t_out=S.t_out, t=zs.t, l_max=16, normalize_profile=nrm, mean_psi=S.mean_psi)
        Dn = ZL.table_nodes(0.05, 1.0, 4)
        alm_g, Rv_g, gi = ZL.gpu_far_fields_nested(NS, Dn; mesh=3Np)
        for (k, D) in enumerate(Dn)
            alm_c, Rv_c, _ = ZL.far_field_nested(NS, D; M=3Np, R_proj=gi.R_proj)
            xc, = ZL.frame_center(S, D)
            pts = (zs.q[:, zs.idxN] .+ ZL.displacement(S.shapes, zs.idxN, D)) .- xc
            gc = ZL.eval_accel(alm_c, pts); gg = ZL.eval_accel(alm_g[:, k], pts)
            @test rms(gg .- gc) / rms(gc) < 3e-5
            @test isapprox(Rv_g[k], Rv_c; rtol=1e-5)
        end
        tab = ZL.generate_table_nested(NS; N_t=5, Drange=(0.05, 1.0), device=:gpu, mesh=3Np)
        @test tab.criterion["device"] == "gpu" && sum(tab.level_sizes) == length(tab.shell.V)
    end
end
