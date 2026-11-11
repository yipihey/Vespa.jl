# Diagnose the CPU-GPU force difference at the start state, component by component (T1b setup, N_p = 32; one force evaluation each, seconds).
using CUDA, ZoomLPT, Printf, Statistics, LinearAlgebra
include(joinpath(@__DIR__, "..", "t1", "t1bc_lib.jl"))
Np = 32; L = 32.0
δ = gaussian_delta(Np, 1.0, 0.04, 11; kfrac = 0.5)
c = t1_case(δ; Np, L, q_c = fill(L / 2, 3), R_N = 0.25L, w = 0.16L, nsteps = 160)
h = c.h; R_S = c.R_N + c.w; Nz = 2 * ceil(Int, (R_S + c.t / 2) / h) + 12
build() = ZL.ZoomRun(c.tab, (x = c.xs, p = c.ps, V = c.Vs, a = c.a0); mesh = (N = Nz, h = h), Ωm = c.Ωm, mode = :lpt, lmax_far = 24, taper_t = c.t, box = c.L,
                     oracle_source = c.rec, far_method = :mesh, R_out = 0.44c.L, t_out = 0.05c.L, kernel_Mfac = 4)
rms3(d) = sqrt(mean(sum(abs2, d; dims = 1)))
a0 = c.a0
zc = build(); zg = build()
gz = ZL.gpu_zoom(zg)
# CPU components
zc.sim.ball = nothing; ex = zc.sim.extra_accel!; zc.sim.extra_accel! = nothing
ZL.compute_accel!(zc.sim, a0); g_mesh = copy(zc.sim.acc)
zc.sim.ball = (center = (a -> zc.xc), R = zc.R_S, t = zc.taper_t)
ZL.compute_accel!(zc.sim, a0); g_mb = copy(zc.sim.acc)
zc.sim.extra_accel! = ex
ZL.compute_accel!(zc.sim, a0); g_all = copy(zc.sim.acc)
g_ball = g_mb .- g_mesh; g_far = g_all .- g_mb
@printf("rms: mesh %.3e ball %.3e far %.3e total %.3e\n", rms3(g_mesh), rms3(g_ball), rms3(g_far), rms3(g_all))
function gpu_eval(; ball, far, images = true)
    gz.flags[:ball] = ball; gz.flags[:far] = far; gz.flags[:images] = images
    ZL.gpu_compute_accel!(gz, a0); return ZL.gpu_accel(gz)
end
gg_mesh = gpu_eval(ball = false, far = false); gg_mb = gpu_eval(ball = true, far = false); gg_all = gpu_eval(ball = true, far = true)
rel(a, b, s) = @sprintf("max|d|/rms(total)=%.2e rms=%.2e", maximum(sqrt.(sum(abs2, a .- b; dims = 1))) / s, rms3(a .- b) / s)
s = rms3(g_all)
println("mesh only      : ", rel(gg_mesh, g_mesh, s))
println("ball increment : ", rel(gg_mb .- gg_mesh, g_ball, s))
println("far increment  : ", rel(gg_all .- gg_mb, g_far, s))
println("total          : ", rel(gg_all, g_all, s))
# alm: CPU table+images vs GPU
println("alm  max|d| / max|alm CPU| = ", maximum(abs, gz.alm_last .- zc.alm) / maximum(abs, zc.alm), "  (l=1: cpu ", zc.alm[2:4], " gpu ", gz.alm_last[2:4], ")")
a_ns_cpu = zc.diag[:a_ns]
gz.flags[:images] = false; ZL.gpu_compute_accel!(gz, a0); alm_noimg = copy(gz.alm_last); gz.flags[:images] = true
a_ns_gpu = (ZL.gpu_compute_accel!(gz, a0); gz.alm_last .- alm_noimg)
println("a_ns max|d|/max|a_ns| = ", maximum(abs, a_ns_gpu .- a_ns_cpu) / maximum(abs, a_ns_cpu), "   |a_ns|max ", maximum(abs, a_ns_cpu))
