# lean (device-resident) path vs host ZoomSetup GPU path vs CPU at small Np: zone sets, shell, frame, alm.
#   julia -t 8 --project=lib/ZoomLPT/scripts/gpu lean_check.jl <geom> <Np>
using CUDA, DiscoDJNative, Serialization
include(joinpath(@__DIR__, "common.jl"))
geom = Symbol(ARGS[1]); Np = parse(Int, ARGS[2])
out = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpK"
f, kw = geometry(geom, Np)
S = ZL.ZoomSetup(f; kw..., mesh_factor = 3)
tg = ZL.generate_table(S; N_t = 16, device = :gpu, mesh = :auto)
tl = ZL.generate_table(f; N_t = 16, device = :gpu, lean = true, mesh = :auto, kw...)
info = ZL.GPU_LAST[]
tl = ZL.generate_table(f; N_t = 16, device = :gpu, lean = true, mesh = :auto, kw...); info = ZL.GPU_LAST[]
tc = deserialize(joinpath(out, "cpu_$(geom)_$(Np)_mf3.jls")).tab
@printf("lean: M=%d nN=%d nS=%d nU=%d  timers=%s\n", info.M, info.nN, info.nS, info.nU, info.timers)
@printf("zone N/S counts: host %d/%d, lean %d/%d   shell q identical %s  V identical %s  psi1 max|Δ| %.2e (Float32-vs-Float64 shapes)\n", length(S.zs.idxN), length(S.zs.idxS), info.nN, info.nS,
        tl.shell.q == tc.shell.q, tl.shell.V == tc.shell.V, maximum(abs, tl.shell.psi1 .- tc.shell.psi1))
@printf("frame max|Δ x_c| %.2e  |Δ dx_c| %.2e  dQ_F lean %.6f cpu %.6f\n", maximum(abs, tl.x_c .- tc.x_c), maximum(abs, tl.dx_c_dD .- tc.dx_c_dD), tl.criterion["dQ_F"], tc.criterion["dQ_F"])
zs = S.zs
worst = 0.0
for D in (tc.D[1], tc.D[5], 0.0213, 0.3, 1.0)
    ac, xcc, _, _ = ZL.table_eval(tc, D); al, _, _, _ = ZL.table_eval(tl, D)
    pts = zs.q[:, zs.idxN] .+ ZL.displacement(S.shapes, zs.idxN, D) .- xcc
    gN = D * sqrt(mean(sum(abs2, S.P[1][zs.idxN, :]; dims = 2)))
    dg = ZL.eval_accel(al, pts) .- ZL.eval_accel(ac, pts)
    e = maximum(sqrt.(sum(abs2, dg; dims = 1))) / gN
    global worst = max(worst, e)
    @printf("  D=%.4f  lean (auto M=%d) vs CPU mf=3: max|Δg|/rms g_N = %.2e\n", D, info.M, e)
end
