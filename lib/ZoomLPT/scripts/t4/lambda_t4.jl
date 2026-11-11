# WP-L step 5: filter scale Lambda(z=20) from the report-I rule  D(z) sigma_lin(k < Lambda) = 0.82  with THIS box's spectrum.
#   (a) realisation: sigma^2(<Lambda) = sum_{|k|<Lambda} |F_k|^2 / N^6 over the box's discrete modes (the MUSIC delta, D=1)
#   (b) expectation: CLASS P(k) from MUSIC's input_powerspec.txt, normalised to sigma_8 = 0.8102 (self-check against the realisation's binned P),
#       summed over the box's discrete modes and as a continuum integral.
using HDF5, FFTW, Printf, Statistics, ZoomLPT
include(joinpath(@__DIR__, "common.jl"))
FFTW.set_num_threads(4)
D20 = ZoomLPT.growth_D(1 / 21; Ωm = OMEGA_M); D30 = ZoomLPT.growth_D(1 / 31; Ωm = OMEGA_M); D25 = ZoomLPT.growth_D(1 / 26; Ωm = OMEGA_M)
δ = h5open(f -> read(f["delta"]), joinpath(WL, "delta_L1_N512.h5"), "r")
F = rfft(δ); N = NP; kf = 2π / L_BOX
kint = [i <= N ÷ 2 ? i : i - N for i in 0:N-1]
nmax = 3 * (N ÷ 2)^2
pw = zeros(nmax + 1); cnt = zeros(Int, nmax + 1)          # power and mode count per integer |n|^2 (full-FFT counting)
for l in 1:N, j in 1:N, i in 1:N÷2+1
    w = (i == 1 || i == N ÷ 2 + 1) ? 1 : 2
    n2 = (i - 1)^2 + kint[j]^2 + kint[l]^2
    pw[n2+1] += w * abs2(F[i, j, l]) / N^6; cnt[n2+1] += w
end
var_r = cumsum(pw)                                          # sigma^2(|n|^2 <= n2) of the realisation
@printf "D(z=20) = %.7f, D(25) = %.7f, D(30) = %.7f\n" D20 D25 D30
@printf "realisation: total rms delta(D=1) = %.5f  ->  D(20) sigma_total = %.4f (needs 0.82)\n" sqrt(var_r[end]) D20 * sqrt(var_r[end])
@printf "realisation: sigma(|k| <= k_Ny = %.0f h/Mpc, sphere) D20 = %.4f ; max over Lambda is the total above\n" kf * (N ÷ 2) D20 * sqrt(var_r[(N ÷ 2)^2+1])
# CLASS table
tab = filter(l -> !startswith(l, "#") && !isempty(strip(l)), readlines(joinpath(WL, MUSIC_NAME, "input_powerspec.txt")))
M = reduce(hcat, [parse.(Float64, split(l)) for l in tab])'
ktab = M[2:end, 1]
Wth(x) = 3 * (sin(x) - x * cos(x)) / x^3
function sigma8_of(P)       # TH sigma at R = 8 h^-1Mpc, ln k trapezoid
    lk = log.(ktab); f = ktab .^ 3 .* P[2:end] ./ (2π^2) .* Wth.(ktab .* 8) .^ 2
    return sqrt(sum(0.5 .* (f[1:end-1] .+ f[2:end]) .* diff(lk)))
end
for (col, nm) in ((2, "P_cdm"), (6, "P_total"))
    P = M[:, col]; A = SIGMA8^2 / sigma8_of(P)^2
    Pn = A .* P
    # compare with the realisation's binned estimate: P_est = L^3 |F|^2 / N^6 per mode, binned in 10 log bins of |n| in [2, 100]
    edges = exp.(range(log(2.0), log(100.0), length = 11)); ratios = Float64[]
    for b in 1:10
        sel_pw = sum(pw[n2+1] for n2 in 0:nmax if edges[b]^2 <= n2 < edges[b+1]^2); sel_c = sum(cnt[n2+1] for n2 in 0:nmax if edges[b]^2 <= n2 < edges[b+1]^2)
        kb = kf * sqrt(sum(n2 * cnt[n2+1] for n2 in 0:nmax if edges[b]^2 <= n2 < edges[b+1]^2) / sel_c)
        Pest = sel_pw / sel_c * L_BOX^3
        i = searchsortedlast(ktab, kb); fr = (log(kb) - log(ktab[i])) / (log(ktab[i+1]) - log(ktab[i]))
        Pth = exp(log(Pn[1+i]) + fr * (log(Pn[2+i]) - log(Pn[1+i])))
        push!(ratios, Pest / Pth)
    end
    @printf "%s: A = %.4e; realisation/expectation binned P(k) (|n| 2-100): %s  (median %.3f)\n" nm A join([@sprintf("%.2f", r) for r in ratios], " ") median(ratios)
    # expectation summed over the box's discrete modes and continuum
    kk = kf .* sqrt.(0:nmax); Pk = [n2 == 0 ? 0.0 : (k = kf * sqrt(n2); i = clamp(searchsortedlast(ktab, k), 1, length(ktab) - 1); exp(log(Pn[1+i]) + (log(k) - log(ktab[i])) / (log(ktab[i+1]) - log(ktab[i])) * (log(Pn[2+i]) - log(Pn[1+i])))) for n2 in 0:nmax]
    var_e = cumsum(Pk .* cnt) ./ L_BOX^3
    lk = log.(ktab); fcont = ktab .^ 3 .* Pn[2:end] ./ (2π^2)
    cum = [0.0; cumsum(0.5 .* (fcont[1:end-1] .+ fcont[2:end]) .* diff(lk))]
    @printf "   expectation, discrete box modes: D20 sigma_total = %.4f, D20 sigma(sphere k<k_Ny) = %.4f\n" D20 * sqrt(var_e[end]) D20 * sqrt(var_e[(N ÷ 2)^2+1])
    @printf "   expectation, continuum: D20 sigma(k<k_Ny=%.0f) = %.4f; D20 sigma(k<1e3) = %.4f; D20 sigma(all k in table, to %.0f) = %.4f  (sigma at z=30: %.4f, z=25: %.4f)\n" kf * N / 2 D20 * sqrt(cum[searchsortedlast(ktab, kf * N / 2)+1]) D20 * sqrt(cum[searchsortedlast(ktab, 1e3)+1]) ktab[end] D20 * sqrt(cum[end]) D30 * sqrt(cum[end]) D25 * sqrt(cum[end])
    i82 = findfirst(>=(0.82), D20 .* sqrt.(cum))
    println("   continuum Lambda with D20 sigma = 0.82: ", i82 === nothing ? "NONE (never reached)" : @sprintf("%.4g h/Mpc", ktab[i82]))
end
