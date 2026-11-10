# Q3: filtered transfer function T·W keeps the PANPHASIA phases.   (unigrid 64³, 100 Mpc/h)
#   ~/.juliaup/bin/julia -t 16 --project=scripts scripts/q3_filter.jl
include(joinpath(@__DIR__, "common.jl")); include(joinpath(@__DIR__, "filtertable.jl"))
using ZoomLPT
FFTW.set_num_threads(16)
NS = 0.9667; N = 64; L = BOX
kNyq = π * N / L; kc = 0.5 * kNyq; nfil = 6
W(k) = supergauss(k, kc, nfil)
ks0, T0 = read_music_T(joinpath(SCRATCH, "u6_1lpt", "input_powerspec.txt"); nspec=NS)
ksel = exp.(range(log(2e-4), log(2e2), step=0.015)); Tk = loglog_interp(ks0, T0, ksel)
tabU = joinpath(SCRATCH, "tf_unfiltered.txt"); tabF = joinpath(SCRATCH, "tf_filtered.txt")
write_tf_table(tabU, ksel, Tk); write_tf_table(tabF, ksel, Tk; W=W)
Iu = sigma8_integral(ksel, Tk, k -> 1.0; nspec=NS); If = sigma8_integral(ksel, Tk, W; nspec=NS)
sig_u = 0.8159; sig_f0 = sig_u * sqrt(If / Iu)
@printf("k_Nyq=%.4f k_c=%.4f h/Mpc; σ8 integral ratio If/Iu=%.6f -> σ8_filtered(initial)=%.6f\n", kNyq, kc, If / Iu, sig_f0)

modes(m) = fft(music_level(m, 6).fields[:delta])
rd(name) = read_music_generic(joinpath(SCRATCH, name, "ic.hdf5"); boxlength=BOX)
function ratio_stats(num, den; label)
    kk = kgrid(N); F = num ./ den
    msk = (kk .> 0) .& (kk .< N ÷ 2)
    # restrict to well-determined modes
    r = Float64[]; w = Float64[]; ph = Float64[]
    kf = 2π / L
    idx = findall(msk .& (abs.(den) .> 1e-9))
    return kk[idx], F[idx]
end

# unfiltered through the table vs the EH plugin run
runU1 = run_music("u6_tab_1lpt"; levelmin=6, transfer="camb_file", transfer_file=tabU, sigma_8=sig_u)
mE = rd("u6_1lpt"); mU = rd("u6_tab_1lpt")
dE = music_level(mE, 6).fields[:delta]; dU = music_level(mU, 6).fields[:delta]
@printf("table(unfiltered, camb_file) vs eisenstein plugin: corr=%.6f  rms ratio=%.6f\n", cor(vec(dU), vec(dE)), std(dU) / std(dE))

# σ8 calibration of the filtered run: iterate so low-k amplitude ratio -> 1
sig_f = sig_f0
local mF
for it in 1:4
    global runF1 = run_music("u6_filt_1lpt"; levelmin=6, transfer="camb_file", transfer_file=tabF, sigma_8=sig_f, force=true)
    global mF = rd("u6_filt_1lpt")
    FU = fft(music_level(mF, 6).fields[:delta]) ./ fft(dU)
    kk = kgrid(N); lo = findall((kk .> 0.5) .& (kk .<= 3.5))      # |k| ≤ 3.5 k_f where W = 1 to 1e-40
    r = mean(abs.(FU[lo]))
    @printf("  iter %d: σ8_f=%.8f   mean |δ_f/δ_u| at |k|≤3.5 k_f = %.8f\n", it, sig_f, r)
    abs(r - 1) < 1e-6 && break
    global sig_f /= r
end
@printf("final σ8_filtered = %.8f  (σ8_unfiltered %.4f, ratio %.6f vs integral-prediction %.6f)\n", sig_f, sig_u, sig_f / sig_u, sqrt(If / Iu))

# per-|k| bin: |δ_f/δ_u| against W, and phase of the ratio
dF = music_level(mF, 6).fields[:delta]
FU = fft(dF) ./ fft(dU); kk = kgrid(N); kf = 2π / L
println("\nδ̂_f/δ̂_u per |k| bin (modes with |δ̂_u| > 1e-3 of its rms and |k| < N/2):")
@printf("%12s %8s %10s %12s %12s %12s %14s\n", "|k|/k_f", "n", "k[h/Mpc]", "W(k)", "<|ratio|>", "max|r/W-1|", "max|arg| [rad]")
du = fft(dU); thr = 1e-3 * sqrt(mean(abs2, du))
edges = [0.5, 1.5, 2.5, 4.5, 8.5, 12.5, 16.5, 20.5, 24.5, 28.5, 32.5]
for i in 1:length(edges)-1
    idx = findall((kk .>= edges[i]) .& (kk .< edges[i+1]) .& (abs.(du) .> thr))
    isempty(idx) && continue
    kmid = mean(kk[idx]) * kf; Ws = [W(kk[j] * kf) for j in idx]; r = FU[idx]
    good = Ws .> 1e-3
    @printf("%5.1f-%5.1f %8d %10.4f %12.5e %12.5e %12.3e %14.3e\n", edges[i], edges[i+1], length(idx), kmid, mean(Ws), mean(abs.(r)),
            any(good) ? maximum(abs.(r[good] ./ Ws[good] .- 1)) : NaN, any(good) ? maximum(abs.(angle.(r[good]))) : NaN)
end
# phase coherence: |Σ δ̂_f (W δ̂_u)*| / sqrt(Σ|δ̂_f|² Σ|W δ̂_u|²)  (=1 iff δ̂_f = c·W δ̂_u, c>0 real)
for thr in (1e-1, 1e-2, 1e-4)
    good = (W.(kk .* kf) .> thr) .& (kk .> 0); Wd = W.(kk .* kf) .* du
    cc = abs(sum(fft(dF)[good] .* conj.(Wd[good]))) / sqrt(sum(abs2, fft(dF)[good]) * sum(abs2, Wd[good]))
    @printf("phase coherence over modes with W>%g: 1-C = %.3e   (fraction of modes %.3f)\n", thr, 1 - cc, count(good) / length(good))
end

# ---- ψ1 / ψ2 of the filtered fields ---------------------------------------------------------------
using DiscoDJNative; const DJ = DiscoDJNative
Dz = 0.0251908
run_music("u6_filt_2lpt"; levelmin=6, lpt2=true, transfer="camb_file", transfer_file=tabF, sigma_8=sig_f)
run_music("u6_tab_2lpt"; levelmin=6, lpt2=true, transfer="camb_file", transfer_file=tabU, sigma_8=sig_u)
mF2 = rd("u6_filt_2lpt"); mU2 = rd("u6_tab_2lpt")
lF1, lF2, lU1, lU2 = music_level(mF, 6), music_level(mF2, 6), music_level(mU, 6), music_level(mU2, 6)
println("\nδ identical in filtered 1LPT/2LPT runs (θ_matter col == δ col): max|Δδ| = ", maximum(abs.(lF1.fields[:delta] .- lF2.fields[:delta])))
# ψ1: filtered/unfiltered per |k| (x component)
psiF = music_psi1(lF1, L, Dz); psiU = music_psi1(lU1, L, Dz)
rr = fft(psiF[:, :, :, 1]) ./ fft(psiU[:, :, :, 1]); sel = (kk .> 0) .& (kk .< N ÷ 2) .& (W.(kk .* kf) .> 1e-3) .& (abs.(fft(psiU[:, :, :, 1])) .> 1e-3 * sqrt(mean(abs2, fft(psiU[:, :, :, 1]))))
@printf("ψ1: max|ψ̂1_f/ψ̂1_u / W - 1| = %.3e (W>1e-3)\n", maximum(abs.(rr[sel] ./ W.(kk[sel] .* kf) .- 1)))
# ψ2 of filtered run vs DiscoDJNative ψ2 built from the filtered δ
Kn = DJ.nlpt_kernels(N, L); kfu = DJ._kfull(N, L); khu = DJ._khalf(N, L)
k2 = [kfu[i]^2 + kfu[j]^2 + khu[l]^2 for i in 1:N, j in 1:N, l in 1:N÷2+1]
fphi(δ) = rfft(δ ./ Dz, [3, 1, 2]) .* @.(ifelse(k2 == 0, 0.0, -1 / k2))
for (nm, l1, l2) in (("filtered", lF1, lF2), ("unfiltered table", lU1, lU2))
    out = DJ.compute_core(fphi(l1.fields[:delta]), Kn; n_order=2)
    ψ2m = music_psi2(l2, l1, L, Dz); ψ2d = out["psi_2"]
    println("ψ2 ($nm): MUSIC (2LPT-1LPT) vs DiscoDJNative psi_2:")
    for c in 1:3
        a = vec(ψ2m[:, :, :, c]); b = vec(ψ2d[:, :, :, c])
        @printf("   comp %d: corr=%.6f slope=%.5f rms ratio=%.5f\n", c, cor(a, b), dot(a, b) / dot(b, b), std(a) / std(b))
    end
    fa = fft(ψ2m[:, :, :, 1]); fb = fft(ψ2d[:, :, :, 1])
    for (lo, hi) in ((0.5, 4.5), (4.5, 8.5), (8.5, 12.5), (12.5, 16.5), (16.5, 24.5))
        m = (kk .>= lo) .& (kk .< hi); A = fa[m]; B = fb[m]
        @printf("     |k|/kf in [%4.1f,%4.1f): transfer=%.5f  corr=%.5f\n", lo, hi, real(sum(A .* conj.(B))) / sum(abs2, B), abs(sum(A .* conj.(B))) / sqrt(sum(abs2, A) * sum(abs2, B)))
    end
end
# ψ2 amplitude relative to unfiltered: filtering suppresses it to?
ψ2f = music_psi2(lF2, lF1, L, Dz); ψ2u = music_psi2(lU2, lU1, L, Dz)
@printf("rms ψ2: filtered %.4f  unfiltered %.4f  | rms ψ1: filtered %.4f unfiltered %.4f Mpc/h\n", std(ψ2f), std(ψ2u), std(psiF), std(psiU))
