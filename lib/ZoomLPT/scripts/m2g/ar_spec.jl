# audit_restrict: band comparison of R f_l vs own f_{l-1} on the covered cube (A geometry): per |k| bin (in units of the coarse fundamental of the cube)
# P(R f)/P(own), cross-correlation r, and rel power of the difference.   julia -t 32 ar_spec.jl <dump> <f dir> [l=10]
using Printf, Statistics, FFTW; FFTW.set_num_threads(32)
include(joinpath(@__DIR__, "ar_common.jl"))
d, fd = ARGS[1:2]; l = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 10; m = meta(d)
fc = rd(fd, l - 1, m[l-1].p_n); ff = rd(fd, l, m[l].p_n); c = cov(m, l); a = fc[c...]; r = R(ff)
n = minimum(size(a)); a = a[1:n, 1:n, 1:n]; r = r[1:n, 1:n, 1:n]
# Hann taper to limit edge leakage (non-periodic cube)
w1 = [sin(pi * (i - 0.5) / n)^2 for i in 1:n]; W = [w1[i] * w1[j] * w1[k] for i in 1:n, j in 1:n, k in 1:n]
A = rfft((a .- mean(a)) .* W); Rk = rfft((r .- mean(r)) .* W)
nb = n ÷ 2; pa = zeros(nb + 1); pr = zeros(nb + 1); x = zeros(nb + 1); pd = zeros(nb + 1)
kf(i) = i - 1 <= n ÷ 2 ? i - 1 : i - 1 - n
for i in 1:n, j in 1:n, k in 1:n÷2+1
    kk = sqrt((k - 1)^2 + kf(j)^2 + kf(i)^2); b = min(nb, round(Int, kk)) + 1
    pa[b] += abs2(A[k, j, i]); pr[b] += abs2(Rk[k, j, i]); x[b] += real(A[k, j, i] * conj(Rk[k, j, i])); pd[b] += abs2(A[k, j, i] - Rk[k, j, i])
end
@printf("L%d own vs R f_%d on the covered cube n=%d (k in cube fundamentals; coarse Nyquist = %d)\n k    P_R/P_own   r      P_diff/P_own\n", l - 1, l, n, n ÷ 2)
for b in vcat(2:2:16, 20:8:nb+1)
    b > nb + 1 && break
    @printf("%4d  %.4f  %.5f  %.3e\n", b - 1, pr[b] / pa[b], x[b] / sqrt(pa[b] * pr[b]), pd[b] / pa[b])
end
