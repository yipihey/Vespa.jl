# Small GPU-vs-CPU check of the table generator (Np = 32), run in a subprocess by test/test_generator_gpu.jl.
#   julia --project=lib/ZoomLPT/scripts/gpu_gen test_gpu_small.jl      (exit code 0 = pass)
using CUDA, DiscoDJNative, Test
include(joinpath(@__DIR__, "common.jl"))
CUDA.functional() || (println("no functional GPU"); exit(77))
Np = 32
for geom in (:t1, :t2a)
    f, kw = geometry(geom, Np; sigma = 0.3)
    geom === :t2a && (kw = (; kw..., t = 2 * f.L / Np))      # keep R_N ≤ R_S − t/2 on the coarse Np = 32 lattice
    S = ZL.ZoomSetup(f; kw..., mesh_factor = 3)
    tc = ZL.generate_table(S; N_t = 8)
    tg = ZL.generate_table(S; N_t = 8, device = :gpu, mesh = :cpu)
    ta = ZL.generate_table(S; N_t = 8, device = :gpu, mesh = :auto)
    tl = ZL.generate_table(f; N_t = 8, device = :gpu, lean = true, mesh = :cpu, kw...)
    zs = S.zs
    @testset "GPU generate_table $geom Np=$Np" begin
        @test tg.x_c == tc.x_c && tg.frame_accel == tc.frame_accel && tg.shell.q == tc.shell.q && tg.shell.V == tc.shell.V
        @test tl.shell.q == tc.shell.q && tl.shell.V == tc.shell.V           # lean path: exact zone classification
        @test abs(tl.criterion["dQ_F"] - tc.criterion["dQ_F"]) < 1e-9 * abs(tc.criterion["dQ_F"]) + 1e-9
        for (name, tab, tol) in (("host-setup mesh=:cpu", tg, 2e-5), ("host-setup mesh=:auto", ta, 6e-5), ("lean mesh=:cpu", tl, 6e-5))
            worst = 0.0
            for D in (tc.D[1], tc.D[4], 0.3, 1.0)
                ac, xcc, _, _ = ZL.table_eval(tc, D); ag, _, _, _ = ZL.table_eval(tab, D)
                pts = zs.q[:, zs.idxN] .+ ZL.displacement(S.shapes, zs.idxN, D) .- xcc
                gN = D * sqrt(mean(sum(abs2, S.P[1][zs.idxN, :]; dims = 2)))
                dg = ZL.eval_accel(ag, pts) .- ZL.eval_accel(ac, pts)
                worst = max(worst, maximum(sqrt.(sum(abs2, dg; dims = 1))) / gN)
            end
            @info "GPU vs CPU" geom name worst
            @test worst < (geom === :t2a ? 5tol : tol)      # the coarse Np = 32 T2a-like case has a tiny zone N (few elements, small g_N)
        end
    end
end
