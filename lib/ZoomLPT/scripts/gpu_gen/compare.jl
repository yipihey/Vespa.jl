# GPU vs CPU generate_table.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu compare.jl <geom> <Np> [mesh=cpu|auto|M]
using CUDA, DiscoDJNative, Serialization, SHA
include(joinpath(@__DIR__, "common.jl"))
geom = Symbol(ARGS[1]); Np = parse(Int, ARGS[2]); meshs = length(ARGS) >= 3 ? ARGS[3] : "cpu"
mesh = meshs in ("cpu", "auto") ? Symbol(meshs) : parse(Int, meshs)
out = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpK"
ref = deserialize(joinpath(out, "cpu_$(geom)_$(Np)_mf3.jls")); tc = ref.tab
f, kw = geometry(geom, Np)
S = ZL.ZoomSetup(f; kw..., mesh_factor = 3)
nvfree() = (CUDA.reclaim(); CUDA.memory_status())
tg = ZL.generate_table(S; N_t = 16, device = :gpu, mesh)   # warm-up/compile
CUDA.reclaim()
t = CUDA.@elapsed (tg = ZL.generate_table(S; N_t = 16, device = :gpu, mesh)); t = @elapsed (tg = ZL.generate_table(S; N_t = 16, device = :gpu, mesh); CUDA.synchronize())
@printf("GPU generate_table (table part, excl. setup) %.2f s   [CPU %.1f s]  mesh=%s\n", t, ref.time, meshs)
rms(a) = sqrt(mean(abs2, a))
println("alm  max|Δa_lm|/|a_lm| per l (over all 16 D nodes, m) | also max|Δa|/max|a| per l")
for l in 0:S.l_max
    idx = (l^2+1):((l+1)^2)
    A = tg.alm[idx, :]; B = tc.alm[idx, :]
    sc = maximum(abs, B)
    rel = maximum(abs.(A .- B) ./ max.(abs.(B), 1e-3 * sc))
    @printf("  l=%2d  max rel %.2e   max|Δ|/max|a| %.2e\n", l, rel, maximum(abs.(A .- B)) / sc)
end
println("R_valid max|Δ|: ", maximum(abs.(tg.R_valid .- tc.R_valid)), "   x_c identical: ", tg.x_c == tc.x_c, "  frame_accel identical: ", tg.frame_accel == tc.frame_accel,
        "  shell identical: ", (tg.shell.q == tc.shell.q && tg.shell.V == tc.shell.V && tg.shell.psi1 == tc.shell.psi1))
# Δg at all zone-N points, units of rms(g_N)
zs = S.zs
Dn = tc.D
worst = 0.0; worstD = 0.0
for D in vcat(Dn[1], Dn[4], Dn[8], Dn[12], Dn[end], 0.0213, 0.3, 0.71)
    ac, xcc, _, _ = ZL.table_eval(tc, D)
    ag, _, _, _ = ZL.table_eval(tg, D)
    Ψ = ZL.displacement(S.shapes, zs.idxN, D)
    pts = zs.q[:, zs.idxN] .+ Ψ .- xcc
    gN = D * sqrt(mean(sum(abs2, S.P[1][zs.idxN, :]; dims = 2)))
    dg = ZL.eval_accel(ag, pts) .- ZL.eval_accel(ac, pts)
    en = vec(sqrt.(sum(abs2, dg; dims = 1)))
    gc = ZL.eval_accel(ac, pts)
    global worst = max(worst, maximum(en) / gN)
    @printf("  D=%.3f  zone-N points %d: max|Δg|/rms g_N = %.2e   rms %.2e   (rms |g_far|/g_N = %.2e)\n", D, length(en), maximum(en) / gN, rms(en) / gN, rms(sqrt.(sum(abs2, gc; dims = 1))) / gN)
end
@printf("WORST max|Δg|/rms g_N = %.2e\n", worst)
println("sha256 alm gpu: ", bytes2hex(sha256(reinterpret(UInt8, vec(tg.alm)))), "\nsha256 alm cpu: ", bytes2hex(sha256(reinterpret(UInt8, vec(tc.alm)))))
serialize(joinpath(out, "gpu_$(geom)_$(Np)_$(meshs).jls"), (; tab = tg, time = t))
