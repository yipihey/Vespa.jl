# Step 4a: 3-D power check of the splice window on MUSIC's own stage dumps (cd_spliced_Lxx.f64, TF box incl. margin; cube).  A = splice_window meyer, B = cinf (same noise but the Nyquist plane).
#   julia --project=../p10 cmp_splice_band.jl <dump A> <dump B> [lo=10] [hi=18]
# bands in k / k_Nyq of the fine level; the Meyer transition band of a fine level (nc/4 = n/8 fundamental modes) is k/k_Nyq in [1/12, 1/6] = [0.083, 0.167].
using Printf, Statistics, FFTW
dA, dB = ARGS[1], ARGS[2]; lo = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 10; hi = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 18
edges = [0.02, 0.0833, 0.125, 0.1667, 0.25, 0.5, 1.01]
rd(f) = (v = Vector{Float64}(undef, filesize(f) ÷ 8); read!(f, v); n = round(Int, cbrt(length(v))); n^3 == length(v) || error("cube"); reshape(v, n, n, n))
hann(n) = [sin(π * (i - 0.5) / n)^2 for i in 1:n]
@printf("A=%s\nB=%s\nlevel n | rel rms(B-A)/rms(A) | band P_B/P_A: %s\n", dA, dB, join([@sprintf("%.3f-%.3f", edges[i], edges[i+1]) for i in 1:length(edges)-1], "  "))
for l in lo:hi
    A = rd(joinpath(dA, @sprintf("cd_spliced_L%02d.f64", l))); B = rd(joinpath(dB, @sprintf("cd_spliced_L%02d.f64", l))); n = size(A, 1)
    rr = sqrt(sum(abs2, B .- A) / sum(abs2, A))
    w = hann(n); W = reshape(w, :, 1, 1) .* reshape(w, 1, :, 1) .* reshape(w, 1, 1, :)
    fa = rfft((A .- mean(A)) .* W); fb = rfft((B .- mean(B)) .* W)
    PA = zeros(length(edges) - 1); PB = copy(PA)
    for i in 1:size(fa, 3), j in 1:size(fa, 2), k in 1:size(fa, 1)
        kx = (i - 1 > n ÷ 2 ? i - 1 - n : i - 1) / (n / 2); ky = (j - 1 > n ÷ 2 ? j - 1 - n : j - 1) / (n / 2); kz = (k - 1) / (n / 2)
        bi = searchsortedlast(edges, sqrt(kx^2 + ky^2 + kz^2)); (bi < 1 || bi > length(PA)) && continue
        PA[bi] += abs2(fa[k, j, i]); PB[bi] += abs2(fb[k, j, i])
    end
    @printf("L%2d %4d | %.3e | %s\n", l, n, rr, join([@sprintf("%.4f", PB[i] / PA[i]) for i in eachindex(PA)], " "))
end
