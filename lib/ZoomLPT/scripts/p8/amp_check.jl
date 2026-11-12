# P8: amplitude check of the A_s-analytic sigma_8 against CLASS at k ~ 1 h/Mpc: MUSIC2-deep unigrid (level 8, 32 Mpc/h, MUSIC RNG) with the P8 camb_file.
#   julia --project=lib/ZoomLPT/scripts amp_check.jl [seed]
using ZoomLPT, HDF5, FFTW, DelimitedFiles, Printf
include(joinpath(@__DIR__, "common8.jl"))
seed = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 777
tf = joinpath(P8ROOT, "tf", "tf_cdm_z1000_m100_T30.txt"); sigA = parse(Float64, strip(read(joinpath(P8ROOT, "tf", "sigmaA_z1000.txt"), String)))
Dst = ZoomLPT.lcdm_growth_ratio(1000.0; Om=C8.Omega_m); s8 = sigA / Dst
wd = joinpath(P8ROOT, "ampcheck_s$seed")
out = run_music8(music_conf8(wd; levelmin=8, levelmax=8, tf, sigma8=s8, boxlength=32.0, rng=:music, seed); force=true)
Dlog = ZoomLPT.music_dplus_start(joinpath(wd, "music.conf_log.txt")); @printf("D+_start: analytic %.8f, MUSIC log %.8f\n", Dst, Dlog)
F = h5open(f -> permutedims(read(f["level_008_DM_rho"]), (3, 2, 1)), out)[5:end-4, 5:end-4, 5:end-4]
n = size(F, 1); L = 32.0; kf = 2π / L; kg = [i <= n ÷ 2 ? i : i - n for i in 0:n-1]; Fk = fft(F)
P = Dict{Int,Vector{Float64}}()
for c in CartesianIndices(F)
    kk = kf * sqrt(kg[c[1]]^2 + kg[c[2]]^2 + kg[c[3]]^2); kk == 0 && continue
    v = get!(P, round(Int, kk / kf), zeros(3)); v[1] += abs2(Fk[c]) * (L / n^2)^3; v[2] += 1; v[3] += kk
end
A = readdlm(tf; comments=true, comment_char='#'); k = A[:, 1]; T = A[:, 7] .* k .^ 2
ilog(kk) = (j = clamp(searchsortedlast(k, kk), 1, length(k) - 1); t = (log(kk) - log(k[j])) / (log(k[j+1]) - log(k[j])); exp(log(T[j]) * (1 - t) + log(T[j+1]) * t))
num = 0.0; den = 0.0; nm = 0
for s in sort(collect(keys(P)))
    s < 3 && continue; v = P[s]; km = v[3] / v[2]; km > 3 && continue
    pred = 2π^2 * Δ_R(km) * ilog(km)^2 / km^3
    @printf("shell %2d k=%.3f modes %5d  P/Ppred = %.4f\n", s, km, v[2], v[1] / v[2] / pred)
    global num += v[1]; global den += v[2] * pred; global nm += v[2]
end
@printf("sigma_8conf = %.6f ;  summed measured/CLASS(A_s) over k = 0.6..3 h/Mpc: %.4f +- %.4f (Gaussian scatter, %d modes)\n", s8, num / den, sqrt(2 / nm), nm)
