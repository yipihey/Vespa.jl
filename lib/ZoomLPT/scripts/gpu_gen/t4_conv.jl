# Np=512 T4-like self-consistency: auto remainder mesh vs finer meshes, direct-sum chunking.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen t4_conv.jl <Np>
using CUDA, DiscoDJNative, FFTW, Statistics, Printf, Random
using ZoomLPT
const ZL = ZoomLPT
Np = parse(Int, ARGS[1]); L = 1.0; h = L / Np; kNy = π * Np / L
function gpu_field(Np, L, pk; sigma, seed = 1)
    GC.gc(); CUDA.reclaim(); CUDA.seed!(seed)
    w = CUDA.randn(Float32, Np, Np, Np)
    kf = Float32(2π / L) .* Float32[i <= Np ÷ 2 ? i : i - Np for i in 0:Np-1]; kh = Float32(2π / L) .* Float32.(0:Np÷2)
    k = sqrt.(reshape(CuArray(kh), :, 1, 1) .^ 2 .+ reshape(CuArray(kf), 1, :, 1) .^ 2 .+ reshape(CuArray(kf), 1, 1, :) .^ 2)
    amp = ifelse.(k .== 0f0, 0f0, sqrt.(pk.(k) .* Float32((Np / L)^3)))
    δ = irfft(rfft(w) .* amp, Np); δ .*= Float32(sigma / std(δ))
    return Array{Float64}(δ)
end
kc32 = Float32(0.3 * kNy)
d = gpu_field(Np, L, let kc32 = kc32; k -> (k / 20f0)^(-2.2f0) * exp(-(k / kc32)^2f0); end; sigma = 6.0)
f = ZL.linear_field(d; L)
kw = (; q_c = [0.37, 0.52, 0.44], R_N = 0.08, w = 0.64 * 0.08, t = 4h, order = 3, l_max = 24, k_c = 0.3 * kNy, n = 6.0)
Dr = (0.005, 0.045)
gen(; kws...) = (t = @elapsed(tab = ZL.generate_table(f; N_t = 16, Drange = Dr, device = :gpu, lean = true, kw..., kws...)); (tab, ZL.GPU_LAST[], t))
ta, ia, _ = gen(mesh = :auto)
Rp = ta.criterion["R_proj_fixed"]
@printf("auto: M=%d R_proj=%.4f  nN=%d nS=%d ninner=%d\n", ia.M, Rp, ia.nN, ia.nS, ia.ninner)
rng = MersenneTwister(7)
function pts_in_ball(R, n)
    p = zeros(3, n)
    for i in 1:n
        v = randn(rng, 3); v ./= norm(v)
        p[:, i] = v .* (i <= n ÷ 4 ? R : R * rand(rng)^(1 / 3))
    end
    return p
end
using LinearAlgebra
pts = pts_in_ball(kw.R_N, 4000)
function cmp(tb, label)
    out = String[]
    for k in (1, 4, 8, 12, 16)
        ga = ZL.eval_accel(ta.alm[:, k], pts); gb = ZL.eval_accel(tb.alm[:, k], pts)
        sc = sqrt(mean(sum(abs2, ga; dims = 1)))
        e = vec(sqrt.(sum(abs2, ga .- gb; dims = 1)))
        push!(out, @sprintf("D=%.4f: max %.2e rms %.2e (rms g_far %.2e)", ta.D[k], maximum(e) / sc, sqrt(mean(abs2, e)) / sc, sc))
    end
    println(label, "\n   ", join(out, "\n   "))
end
for M in (160, 224)
    tb, ib, tt = gen(mesh = M, R_proj = Rp)
    cmp(tb, @sprintf("mesh M=%d (hm=%.2f h) vs auto M=%d (hm=%.2f h)  [relative to rms |g_far| at the zone-N points]", M, L / M / h, ia.M, L / ia.M / h))
end
ENV["GEN_CHUNK"] = "256"
tb, _, _ = gen(mesh = ia.M, R_proj = Rp); cmp(tb, "direct-sum chunk 256 vs 2048 (same mesh)")
