# Np=256 T2a-like (lean path): auto remainder mesh vs the CPU-default mesh (M = 3Np = 768, 5.4 GB), same R_proj.
using CUDA, DiscoDJNative, Statistics, LinearAlgebra, Random
include(joinpath(@__DIR__, "common.jl"))
f, kw = geometry(:t2a, 256)
ta = ZL.generate_table(f; N_t = 16, device = :gpu, lean = true, mesh = :auto, kw...); ia = ZL.GPU_LAST[]
Rp = ta.criterion["R_proj_fixed"]
t0 = time(); tb = ZL.generate_table(f; N_t = 16, device = :gpu, lean = true, mesh = 768, R_proj = Rp, kw...); ib = ZL.GPU_LAST[]; t1 = time() - t0
@printf("auto M=%d (%.1f s) vs M=768 (%.1f s, remainder timers %s)\n", ia.M, ia.timers[:total], t1, join(("$k=$(round(v, digits=2))" for (k, v) in sort(collect(ib.timers); by = first) if k in (:dep_rem, :profile_rem, :fft_rem, :sample_rem)), " "))
rng = MersenneTwister(1); pts = zeros(3, 3000)
for i in 1:3000; v = randn(rng, 3); v ./= norm(v); pts[:, i] = v .* kw.R_N .* (i <= 750 ? 1.0 : rand(rng)^(1 / 3)); end
for k in (1, 5, 10, 16)
    ga = ZL.eval_accel(ta.alm[:, k], pts); gb = ZL.eval_accel(tb.alm[:, k], pts)
    sc = sqrt(mean(sum(abs2, gb; dims = 1))); e = vec(sqrt.(sum(abs2, ga .- gb; dims = 1)))
    @printf("  D=%.4f: max|Δg| %.2e  rms %.2e  of rms|g_far|=%.3e\n", ta.D[k], maximum(e) / sc, sqrt(mean(abs2, e)) / sc, sc)
end
