# Q4: PANPHASIA phases across resolution (unigrid 6 vs 7) and across nested levels (zoom 6/7 vs unigrid 7).
#   ~/.juliaup/bin/julia -t 16 --project=scripts scripts/q4_phases.jl
include(joinpath(@__DIR__, "common.jl"))
using ZoomLPT
FFTW.set_num_threads(16)
rd(name) = read_music_generic(joinpath(SCRATCH, name, "ic.hdf5"); boxlength=BOX)
run_music("u6_1lpt"; levelmin=6); run_music("u7_1lpt"; levelmin=7)
run_music("z67_1lpt"; levelmin=6, levelmax=7, ref_extent=(0.25, 0.25, 0.25), ref_center=(0.3, 0.5, 0.6))
m6 = rd("u6_1lpt"); m7 = rd("u7_1lpt")
d6 = music_level(m6, 6).fields[:delta]; d7 = music_level(m7, 7).fields[:delta]
N6, N7 = 64, 128; L = BOX

println("=== Q4a: unigrid levelmin 6 vs 7, same descriptor, same (EH) transfer function ===")
# Fourier coefficients on the shared index range |k_i| ≤ 31 ; ĉ(k) = FFT/N³ (cell-centred samples -> phase factor below)
c6 = fft(d6) ./ N6^3; c7full = fft(d7) ./ N7^3
sel = vcat(0:31, 33:64)  # 1-based indices of k=0..31 and k=-31..-1 in the 64 grid
idx7(k) = k >= 0 ? k + 1 : N7 + k + 1
ki = kint(N6); keep = [i for i in 1:N6 if abs(ki[i]) <= 31]
c7 = [c7full[idx7(ki[i]), idx7(ki[j]), idx7(ki[l])] for i in keep, j in keep, l in keep]
c6s = c6[keep, keep, keep]; kv = ki[keep]
kk = [sqrt(kv[i]^2 + kv[j]^2 + kv[l]^2) for i in eachindex(kv), j in eachindex(kv), l in eachindex(kv)]
# cell-centre phase: sample at x=(i+1/2)h_lev  =>  FFT coefficient = e^{+i k·h/2}... apply corr e^{-i 2π k (1/2)/N_lev}
ph(k, N) = cis(-π * k / N)
function shifted(c, which)  # convert FFT coefficient of cell-centred samples into the true Fourier coefficient
    out = similar(c)
    for I in CartesianIndices(c)
        out[I] = c[I] * ph(kv[I[1]], which) * ph(kv[I[2]], which) * ph(kv[I[3]], which)
    end
    out
end
function binreport(a, b, label; edges=[0.5, 1.5, 2.5, 4.5, 8.5, 12.5, 16.5, 20.5, 24.5, 28.5, 32.5, 40.5, 54.5])
    println(label)
    @printf("  %-12s %8s %12s %12s %12s %14s\n", "|k|/k_f", "n", "|C|=|Σab*|/√", "<Re ab*>/<|a|²>", "<|b|/|a|>", "mean arg(b/a)")
    for i in 1:length(edges)-1
        m = findall((kk .>= edges[i]) .& (kk .< edges[i+1]) .& (kk .> 0))
        isempty(m) && continue
        A = a[m]; B = b[m]
        @printf("  %5.1f-%5.1f %8d %12.6f %12.6f %12.6f %14.3e\n", edges[i], edges[i+1], length(m), abs(sum(B .* conj.(A))) / sqrt(sum(abs2, A) * sum(abs2, B)),
                real(sum(B .* conj.(A))) / sum(abs2, A), mean(abs.(B)) / mean(abs.(A)), mean(angle.(B .* conj.(A))))
    end
end
binreport(c6s, c7, "raw (no cell-centre phase correction), a=level6 FFT coeffs, b=level7:")
binreport(shifted(c6s, N6), shifted(c7, N7), "with cell-centred phase correction e^{-iπ k/N} per axis:")
# overall
corr_all(a, b) = abs(sum(b .* conj.(a))) / sqrt(sum(abs2, a) * sum(abs2, b))
a6 = shifted(c6s, N6); a7 = shifted(c7, N7)
for kmax in (4, 8, 12, 16, 24, 31)
    m = (kk .> 0) .& (kk .<= kmax)
    @printf("  aggregated |k| ≤ %2d k_f: C=%.6f (1-C=%.2e)  amplitude ratio (7 on 6)=%.5f\n", kmax, corr_all(a6[m], a7[m]), 1 - corr_all(a6[m], a7[m]), real(sum(a7[m] .* conj.(a6[m]))) / sum(abs2, a6[m]))
end
# displacement ψ1 (what the outside actually uses): relative error of the shared modes between levels 6 and 7
for fld in (:dx, :dy, :dz)
    f6 = fft(music_level(m6, 6).fields[fld]) ./ N6^3; f7 = fft(music_level(m7, 7).fields[fld]) ./ N7^3
    A = shifted(f6[keep, keep, keep], N6); B = shifted([f7[idx7(ki[i]), idx7(ki[j]), idx7(ki[l])] for i in keep, j in keep, l in keep], N7)
    for kmax in (8, 16, 31)
        m = (kk .> 0) .& (kk .<= kmax)
        @printf("  ψ1 %s shared modes |k| ≤ %2d k_f: rms|ψ̂6-ψ̂7|/rms|ψ̂6| = %.4f  (C = %.6f)\n", fld, kmax, sqrt(sum(abs2, A[m] .- B[m]) / sum(abs2, A[m])), corr_all(A[m], B[m]))
    end
end
println("  real space: level 6 vs 2x2x2 block average of level 7 (includes the unresolved high-k content of level 7):")
d7b = [mean(d7[2i-1:2i, 2j-1:2j, 2l-1:2l]) for i in 1:N6, j in 1:N6, l in 1:N6]
@printf("  corr(level 6, block-avg level 7) = %.5f ; rms(diff)/rms(6) = %.4f\n", cor(vec(d6), vec(d7b)), std(d6 .- d7b) / std(d6))
# Predicted decorrelation if both levels sample the continuum white noise with top-hat cells (cell average):
# per axis c1(k)=Σ_m' s6 s7 /√(Σ_m s6² Σ_m' s7²), s_N(q)=sinc(q/N), aliases q=k+N m; the common part is q=k+128 m'.  3-D = product.
function c1(k; M=400)
    s6 = sum(sinc((k + 64m) / 64)^2 for m in -M:M); s7 = sum(sinc((k + 128m) / 128)^2 for m in -M:M)
    sc = sum(sinc((k + 128m) / 64) * sinc((k + 128m) / 128) for m in -M:M)
    sc / sqrt(s6 * s7)
end
C1 = Dict(k => c1(k) for k in -31:31)
Cpred = [C1[kv[i]] * C1[kv[j]] * C1[kv[l]] for i in eachindex(kv), j in eachindex(kv), l in eachindex(kv)]
println("\ntop-hat-cell aliasing prediction of the per-bin correlation (RULED OUT as the explanation: predicted decorrelation is ~100x larger than measured):")
for (lo, hi) in ((0.5, 4.5), (8.5, 12.5), (16.5, 20.5), (24.5, 28.5), (32.5, 40.5), (40.5, 54.5))
    m = (kk .>= lo) .& (kk .< hi)
    @printf("  |k|/kf in [%4.1f,%4.1f): predicted C ≈ %.5f\n", lo, hi, mean(Cpred[m]))
end

println("\n=== Q4b: 2-level zoom (levelmin 6, levelmax 7, ref_center=(0.3,0.5,0.6), ref_extent=0.25) vs unigrid 7 ===")
shift = music_domain_shift(joinpath(SCRATCH, "z67_1lpt", "music.conf_log.txt"))
mz = read_music_generic(joinpath(SCRATCH, "z67_1lpt", "ic.hdf5"); boxlength=BOX, shift=shift)
z6 = music_level(mz, 6); z7 = music_level(mz, 7)
ts7 = music_true_start(mz, 7)
@printf("domain shift (levelmin cells) = %s ; level-7 header offset (parent cells) = %s -> stored start %s -> TRUE start %s, size %s\n", shift, z7.offset, z7.start, ts7, z7.n)
@printf("level-7 patch spans box fraction [%.4f,%.4f]x[%.4f,%.4f]x[%.4f,%.4f]  (requested centre (0.3,0.5,0.6) half-extent 0.125)\n",
        (ts7[1])/128, (ts7[1]+z7.n[1])/128, ts7[2]/128, (ts7[2]+z7.n[2])/128, ts7[3]/128, (ts7[3]+z7.n[3])/128)
n = z7.n; rng(a) = ts7[a]+1:ts7[a]+n[a]
u7blk(A) = A[rng(1), rng(2), rng(3)]
zd = z7.fields[:delta]; ub = u7blk(d7)
@printf("level-7 δ in refined patch: corr(zoom, unigrid7) = %.6f  rms zoom=%.5f unigrid=%.5f  rms(diff)/rms(unigrid)=%.4f  slope=%.5f\n",
        cor(vec(zd), vec(ub)), std(zd), std(ub), std(zd .- ub) / std(ub), dot(vec(zd), vec(ub)) / dot(vec(ub), vec(ub)))
dist = [min(i - 1, n[1] - i, j - 1, n[2] - j, l - 1, n[3] - l) for i in 1:n[1], j in 1:n[2], l in 1:n[3]]
println("  by cell distance from the patch edge (level-7 cells):")
for (lo, hi) in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 17))
    m = (dist .>= lo) .& (dist .< hi)
    @printf("    d∈[%2d,%2d): n=%6d  rms(diff)/rms(unigrid7)=%.4f   corr=%.5f\n", lo, hi, count(m), std((zd.-ub)[m]) / std(ub[m]), cor(zd[m], ub[m]))
end
z6u = music_unshift(mz, 6, z6.fields[:delta])
@printf("zoom level-6 δ (whole box, unshifted) vs unigrid-6: corr=%.6f rms(diff)/rms=%.4f ; vs block-avg(unigrid-7): corr=%.6f rms(diff)/rms=%.4f\n",
        cor(vec(z6u), vec(d6)), std(z6u .- d6) / std(d6), cor(vec(z6u), vec(d7b)), std(z6u .- d7b) / std(d7b))
# what the coarse level looks like under the refined patch (level-6 cells inside the patch are covered by level 7)
for c in (:dx, :dy, :dz)
    a = z7.fields[c]; b = u7blk(music_level(m7, 7).fields[c])
    @printf("  ψ1 %s in patch: corr=%.5f rms(diff)/rms(unigrid)=%.4f slope=%.4f\n", c, cor(vec(a), vec(b)), std(a .- b) / std(b), dot(vec(a), vec(b)) / dot(vec(b), vec(b)))
end
# coarse-grain both patches in b³ blocks (no FFT edge leakage): at which scale do zoom and unigrid agree?
blk(A, b) = [mean(A[b*i-b+1:b*i, b*j-b+1:b*j, b*k-b+1:b*k]) for i in 1:size(A,1)÷b, j in 1:size(A,2)÷b, k in 1:size(A,3)÷b]
for b in (1, 2, 4, 8)
    A = blk(zd, b); B = blk(ub, b)
    @printf("  patch δ averaged in %d³ level-7 blocks (%.2f Mpc/h): corr=%.5f rms(diff)/rms=%.4f\n", b, b * BOX / 128, cor(vec(A), vec(B)), std(A .- B) / std(B))
end
# where does the level-6 field of the zoom equal the unigrid-6 field?  (distance in level-6 cells from the refined patch)
ts6 = ts7 .÷ 2
dist6 = fill(0.0, 64, 64, 64)
for I in CartesianIndices(dist6)
    d = 0
    for a in 1:3
        c = I[a] - 1; lo = ts6[a]; hi = ts6[a] + n[a] ÷ 2 - 1
        dd = (c >= lo && c <= hi) ? 0 : minimum((abs(c - hi), abs(c - lo), 64 - abs(c - hi), 64 - abs(c - lo)))
        d = max(d, dd)
    end
    dist6[I] = d
end
println("  zoom level-6 vs unigrid-6, by Chebyshev distance (level-6 cells) from the refined patch:")
for (lo, hi) in ((0, 1), (1, 3), (3, 6), (6, 64))
    m = (dist6 .>= lo) .& (dist6 .< hi)
    @printf("    [%2d,%2d): n=%6d  rms(diff)/rms=%.3e  corr=%.10f\n", lo, hi, count(m), std((z6u .- d6)[m]) / std(d6[m]), cor(z6u[m], d6[m]))
end

println("\n=== Q4c: 3-level zoom (6,7,8): offsets/start convention and nested-level consistency ===")
run_music("z678_1lpt"; levelmin=6, levelmax=8, ref_extent=(0.12, 0.12, 0.12), ref_center=(0.3, 0.5, 0.6))
sh3 = music_domain_shift(joinpath(SCRATCH, "z678_1lpt", "music.conf_log.txt"))
m3 = read_music_generic(joinpath(SCRATCH, "z678_1lpt", "ic.hdf5"); boxlength=BOX, shift=sh3)
for l in 6:8
    lv = music_level(m3, l); @printf("  level %d: header off=%s stored start=%s true start=%s n=%s\n", l, lv.offset, lv.start, music_true_start(m3, l), lv.n)
end
l8 = music_level(m3, 8); l7 = music_level(m3, 7)
# average level 8 over 2x2x2 and compare with level 7 of the same run in the overlapping cells
s8 = l8.start; s7 = l7.start
a8 = [mean(l8.fields[:delta][2i-1:2i, 2j-1:2j, 2k-1:2k]) for i in 1:l8.n[1]÷2, j in 1:l8.n[2]÷2, k in 1:l8.n[3]÷2]
i0 = s8 .÷ 2 .- s7                      # index (0-based) of the first averaged cell inside level-7
a7 = l7.fields[:delta][i0[1]+1:i0[1]+size(a8, 1), i0[2]+1:i0[2]+size(a8, 2), i0[3]+1:i0[3]+size(a8, 3)]
@printf("  level-8 block average vs level 7 (same run): corr=%.5f rms(diff)/rms=%.4f\n", cor(vec(a8), vec(a7)), std(a8 .- a7) / std(a7))
ts8 = music_true_start(m3, 8)
ts7_3 = music_true_start(m3, 7); u7b = d7[ts7_3[1]+1:ts7_3[1]+l7.n[1], ts7_3[2]+1:ts7_3[2]+l7.n[2], ts7_3[3]+1:ts7_3[3]+l7.n[3]]
@printf("  level 7 of the 3-level run vs unigrid 7: corr=%.5f rms(diff)/rms=%.4f\n", cor(vec(l7.fields[:delta]), vec(u7b)), std(l7.fields[:delta] .- u7b) / std(u7b))

println("\n=== Q4d: displacements ψ1, ψ2 on the coarse level of a zoom vs unigrid 6 (far from the patch) ===")
run_music("u6_2lpt"; levelmin=6, lpt2=true)
run_music("z67_2lpt"; levelmin=6, levelmax=7, lpt2=true, ref_extent=(0.25, 0.25, 0.25), ref_center=(0.3, 0.5, 0.6))
Dz = music_dplus_start(joinpath(SCRATCH, "u6_1lpt", "music.conf_log.txt"))
mz2 = read_music_generic(joinpath(SCRATCH, "z67_2lpt", "ic.hdf5"); boxlength=BOX, shift=music_domain_shift(joinpath(SCRATCH, "z67_2lpt", "music.conf_log.txt")))
mu2 = rd("u6_2lpt")
ψ1z = music_unshift(mz, 6, music_psi1(music_level(mz, 6), BOX, Dz)); ψ1u = music_psi1(music_level(m6, 6), BOX, Dz)
ψ2z = music_unshift(mz2, 6, music_psi2(music_level(mz2, 6), music_level(mz, 6), BOX, Dz)); ψ2u = music_psi2(music_level(mu2, 6), music_level(m6, 6), BOX, Dz)
for (nm, a, b) in (("ψ1", ψ1z, ψ1u), ("ψ2", ψ2z, ψ2u))
    for (lo, hi) in ((3, 6), (6, 64))
        m = repeat((dist6 .>= lo) .& (dist6 .< hi), 1, 1, 1, 3)
        @printf("  %s level 6, distance [%d,%d) cells from patch: rms(zoom-unigrid)/rms(unigrid)=%.3e  corr=%.8f\n", nm, lo, hi, std((a.-b)[m]) / std(b[m]), cor(a[m], b[m]))
    end
end
@printf("  rms ψ1 = %.3f, rms ψ2 = %.3f Mpc/h (unigrid 6, per component, D=1)\n", std(ψ1u), std(ψ2u))

println("\n=== Q4e: same, but with the FILTERED transfer function (k_c = 0.5 k_Nyq(64³), n = 6; tables+σ8 from q3_filter.jl) ===")
tabF = joinpath(SCRATCH, "tf_filtered.txt"); sigF = 0.81394481
zkw = (levelmin=6, levelmax=7, ref_extent=(0.25, 0.25, 0.25), ref_center=(0.3, 0.5, 0.6), transfer="camb_file", transfer_file=tabF, sigma_8=sigF)
run_music("u6_filt_1lpt"; levelmin=6, transfer="camb_file", transfer_file=tabF, sigma_8=sigF)
run_music("z67_filt_1lpt"; zkw...); run_music("z67_filt_2lpt"; zkw..., lpt2=true); run_music("u6_filt_2lpt"; levelmin=6, lpt2=true, transfer="camb_file", transfer_file=tabF, sigma_8=sigF)
shf(nm) = music_domain_shift(joinpath(SCRATCH, nm, "music.conf_log.txt"))
fz1 = read_music_generic(joinpath(SCRATCH, "z67_filt_1lpt", "ic.hdf5"); boxlength=BOX, shift=shf("z67_filt_1lpt"))
fz2 = read_music_generic(joinpath(SCRATCH, "z67_filt_2lpt", "ic.hdf5"); boxlength=BOX, shift=shf("z67_filt_2lpt"))
fu1 = rd("u6_filt_1lpt"); fu2 = rd("u6_filt_2lpt")
Fψ1z = music_unshift(fz1, 6, music_psi1(music_level(fz1, 6), BOX, Dz)); Fψ1u = music_psi1(music_level(fu1, 6), BOX, Dz)
Fψ2z = music_unshift(fz2, 6, music_psi2(music_level(fz2, 6), music_level(fz1, 6), BOX, Dz)); Fψ2u = music_psi2(music_level(fu2, 6), music_level(fu1, 6), BOX, Dz)
Fδz = music_unshift(fz1, 6, music_level(fz1, 6).fields[:delta]); Fδu = music_level(fu1, 6).fields[:delta]
mfar = repeat(dist6 .>= 3, 1, 1, 1, 3)
@printf("  filtered δ   level 6, far from patch: rms(diff)/rms = %.3e\n", std((Fδz .- Fδu)[dist6 .>= 3]) / std(Fδu[dist6 .>= 3]))
@printf("  filtered ψ1  nested (hybrid/multigrid FD) vs unigrid FFT, far from patch: rms(diff)/rms = %.3e corr=%.8f\n", std((Fψ1z .- Fψ1u)[mfar]) / std(Fψ1u[mfar]), cor(Fψ1z[mfar], Fψ1u[mfar]))
@printf("  filtered ψ2  nested vs unigrid, far from patch:                                rms(diff)/rms = %.3e corr=%.8f\n", std((Fψ2z .- Fψ2u)[mfar]) / std(Fψ2u[mfar]), cor(Fψ2z[mfar], Fψ2u[mfar]))
# the same, patch level 7 (filtered) vs the filtered unigrid-6 ψ1 interpolated? -> only compare level 7 fine patch against filtered unigrid-7
run_music("u7_filt_1lpt"; levelmin=7, transfer="camb_file", transfer_file=tabF, sigma_8=sigF)
fu7 = rd("u7_filt_1lpt"); fl7 = music_level(fz1, 7); ts = music_true_start(fz1, 7); n = fl7.n
sl(A) = A[ts[1]+1:ts[1]+n[1], ts[2]+1:ts[2]+n[2], ts[3]+1:ts[3]+n[3]]
a = fl7.fields[:delta]; b = sl(music_level(fu7, 7).fields[:delta])
@printf("  filtered level-7 patch δ vs filtered unigrid-7: corr=%.6f rms(diff)/rms=%.4f\n", cor(vec(a), vec(b)), std(a .- b) / std(b))
for c in (:dx, :dy, :dz)
    a = fl7.fields[c]; b = sl(music_level(fu7, 7).fields[c])
    @printf("  filtered ψ1 %s in patch vs unigrid-7: corr=%.6f rms(diff)/rms=%.4f slope=%.4f\n", c, cor(vec(a), vec(b)), std(a .- b) / std(b), dot(vec(a), vec(b)) / dot(vec(b), vec(b)))
end

println("\n=== Q4f: spectral location of the nested-patch vs unigrid-7 mismatch (filtered fields, level-7 patch, Hann-windowed 32³) ===")
let a = fl7.fields[:delta], b = sl(music_level(fu7, 7).fields[:delta])
    nn = size(a, 1); hann = [sin(π * (i - 0.5) / nn)^2 for i in 1:nn]
    w = [hann[i] * hann[j] * hann[l] for i in 1:nn, j in 1:nn, l in 1:nn]
    A = fft(w .* a); B = fft(w .* b); kp = kgrid(nn); kBoxf = 4.0   # patch fundamental = 4 box fundamentals
    @printf("  %-22s %6s %12s %12s\n", "|k| [box k_f]  (k/k_Nyq6)", "n", "P_diff/P_u7", "corr")
    for (lo, hi) in ((0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 6.5), (6.5, 9.5), (9.5, 16.5))
        m = (kp .>= lo) .& (kp .< hi); kb = mean(kp[m]) * kBoxf
        @printf("  %5.1f-%5.1f  (%.2f)    %6d %12.4f %12.5f\n", lo * kBoxf, hi * kBoxf, kb / 32, count(m), sum(abs2, (A.-B)[m]) / sum(abs2, B[m]), abs(sum(A[m] .* conj.(B[m]))) / sqrt(sum(abs2, A[m]) * sum(abs2, B[m])))
    end
end
