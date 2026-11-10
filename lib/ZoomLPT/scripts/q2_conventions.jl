# Q2: MUSIC2 generic fields vs DiscoDJNative nLPT conventions (unigrid 64^3, 100 Mpc/h, EAGLE descriptor).
#   ~/.juliaup/bin/julia -t 16 --project=scripts scripts/q2_conventions.jl
include(joinpath(@__DIR__, "common.jl"))
using ZoomLPT, DiscoDJNative, FFTW, Statistics, Printf, LinearAlgebra
FFTW.set_num_threads(16)
const DJ = DiscoDJNative
p1 = run_music("u6_1lpt"; levelmin=6); p2 = run_music("u6_2lpt"; levelmin=6, lpt2=true)
m1 = read_music_generic(p1; boxlength=BOX); m2 = read_music_generic(p2; boxlength=BOX)
l1 = music_level(m1, 6); l2 = music_level(m2, 6)
N = 64; L = BOX
Dz = 0.0251908   # MUSIC log: D+_start (D+_target = 1)
println("ΛCDM(m+Λ) growth ratio z=50: ", lcdm_growth_ratio(ZSTART; Om=0.3099), "   MUSIC log: ", Dz)
δ = l1.fields[:delta] ./ Dz
println("rho identical in 1LPT/2LPT runs: ", maximum(abs.(l1.fields[:delta] .- l2.fields[:delta])))
# fphi: DiscoDJ unnormalised rfft (half axis = dim 3) of φ with ∇²φ = δ
K = DJ.nlpt_kernels(N, L)
kf = DJ._kfull(N, L); kh = DJ._khalf(N, L)
k2 = [kf[i]^2 + kf[j]^2 + kh[l]^2 for i in 1:N, j in 1:N, l in 1:N÷2+1]
invk = @. ifelse(k2 == 0, 0.0, -1 / k2)
fphi = rfft(δ, [3, 1, 2]) .* invk
out = DJ.compute_core(fphi, K; n_order=2)
ψ1 = out["psi_1"]; ψ2 = out["psi_2"]
d1 = music_displacement(l1) .* (L / Dz)     # candidate music_psi1
d2 = (music_displacement(l2) .- music_displacement(l1)) .* (L / Dz^2)
function cmp(name, a, b)
    for c in 1:3
        x = vec(a[:, :, :, c]); y = vec(b[:, :, :, c])
        r = cor(x, y); s = dot(x, y) / dot(y, y); 
        @printf("  %-6s comp %d: corr=%.6f  slope(a on b)=%.5f  rms a=%.5f rms b=%.5f  rms ratio=%.5f\n", name, c, r, s, std(x), std(y), std(x)/std(y))
    end
end
println("(a) MUSIC 1LPT disp * L/D  vs  DiscoDJNative psi_1 (from MUSIC delta):"); cmp("psi1", d1, ψ1)
println("(b) (2LPT-1LPT) * L/D^2  vs  DiscoDJNative psi_2:"); cmp("psi2", d2, ψ2)
println("(b') same, with the unrelated-sign test (-psi2):"); cmp("-psi2", d2, -ψ2)
# divergence checks: spectral ∇·(MUSIC disp) vs -δ
div(a) = begin
    f = [rfft(a[:, :, :, c], [3, 1, 2]) for c in 1:3]
    irfft(K.d_dx .* f[1] .+ K.d_dy .* f[2] .+ K.d_dz .* f[3], N, [3, 1, 2])
end
dv = div(music_displacement(l1) .* (L / Dz))
println("div(music psi1) vs -delta(D=1): corr=", cor(vec(dv), vec(-δ)), " slope=", dot(vec(dv), vec(-δ)) / dot(vec(δ), vec(δ)))
# per-|k| band transfer of psi1 (MUSIC vs spectral), to separate FD-kernel from k-space effects
function band(a, b)
    fa = rfft(a, [3, 1, 2]); fb = rfft(b, [3, 1, 2]); kk = sqrt.(k2); kf0 = 2π / L
    edges = [0.5, 1.5, 2.5, 4.5, 8.5, 16.5, 24.5, 32.5]
    for i in 1:length(edges)-1
        msk = (kk ./ kf0 .>= edges[i]) .& (kk ./ kf0 .< edges[i+1])
        A = fa[msk]; B = fb[msk]
        @printf("    |k|/kf in [%4.1f,%4.1f): n=%6d  <Re(A B*)>/<|B|^2>=%.5f  corr(A,B)=%.5f\n", edges[i], edges[i+1], count(msk),
                real(sum(A .* conj.(B))) / sum(abs2, B), abs(sum(A .* conj.(B))) / sqrt(sum(abs2, A) * sum(abs2, B)))
    end
end
println("band transfer MUSIC psi1,x vs DiscoDJ psi1,x:"); band(d1[:, :, :, 1], ψ1[:, :, :, 1])
println("band transfer MUSIC psi2,x vs DiscoDJ psi2,x:"); band(d2[:, :, :, 1], ψ2[:, :, :, 1])

# FD-order dependence of MUSIC's 2LPT source (explains the high-k droop of psi2): grad_order 2,4 vs default 6
for go in (2, 4)
    pp = run_music("u6_1lpt_go$go"; levelmin=6, extra=Dict("grad_order" => go))
    pq = run_music("u6_2lpt_go$go"; levelmin=6, lpt2=true, extra=Dict("grad_order" => go))
    a1 = read_music_generic(pp; boxlength=BOX); a2 = read_music_generic(pq; boxlength=BOX)
    dd = (music_displacement(music_level(a2, 6)) .- music_displacement(music_level(a1, 6))) .* (L / Dz^2)
    println("grad_order=$go: band transfer of psi2,x"); band(dd[:, :, :, 1], ψ2[:, :, :, 1])
end
