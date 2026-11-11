# GPU run-to-run spread from non-deterministic Float32 atomics (T1b setup, N_p = 32, 160 steps; GPU only, seconds).
using CUDA, ZoomLPT, Printf, Statistics
include(joinpath(@__DIR__, "..", "t1", "t1bc_lib.jl"))
Np = 32; L = 32.0
c = t1_case(gaussian_delta(Np, 1.0, 0.04, 11; kfrac = 0.5); Np, L, q_c = fill(L / 2, 3), R_N = 0.25L, w = 0.16L, nsteps = 160)
h = c.h; Nz = 2 * ceil(Int, (c.R_N + c.w + c.t / 2) / h) + 12
build() = ZL.ZoomRun(c.tab, (x = c.xs, p = c.ps, V = c.Vs, a = c.a0); mesh = (N = Nz, h = h), Ωm = c.Ωm, mode = :lpt, lmax_far = 24, taper_t = c.t, box = c.L, kernel_Mfac = 4)
X = []
for r in 1:4
    gz = ZL.gpu_zoom(build()); ZL.gpu_compute_accel!(gz, c.a_list[1]); ZL.gpu_run!(gz, c.a_list[2:end]); push!(X, ZL.gpu_positions(gz; wrap = false))
end
for r in 2:4
    d = vec(sqrt.(sum(abs2, X[r] .- X[1]; dims = 1)))
    @printf("run %d vs run 1: max|dx| = %.3e h, rms = %.3e h\n", r, maximum(d) / h, sqrt(mean(abs2, d)) / h)
end
