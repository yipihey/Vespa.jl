# Unit tests of DeepDisp: interpolation order, root solve vs DiscoDJNative (psi1, psi2), padding/edge error of the isolated solve.
#   julia --project=.. -t 8 deepdisp_tests.jl
include(joinpath(@__DIR__, "..", "..", "src", "deepdisp.jl")); using .DeepDisp, DiscoDJNative, FFTW, Statistics, Printf
const DJ = DiscoDJNative
println("== 1. Lagrange interpolation to fine cell centres (smooth test function, coarse k = 0.5 and 0.75 Nyquist)")
for order in (4, 8, 12, 16), frac in (0.25, 0.5, 0.75)
    nc = 48; k = π * frac           # per coarse cell
    fc(x) = sin(k * x + 0.3) # x in coarse cell units, value at cell centre x = j+0.5 (point sampling)
    cs = 100; fs = 2 * cs          # global starts
    c = DeepDisp.DLevel(5, (cs, cs, cs), (nc, 1, 1), zeros(nc, 1, 1)); f = DeepDisp.DLevel(6, (fs, fs, fs), (2nc - 16, 1, 1), zeros(2nc - 16, 1, 1))
    f = DeepDisp.DLevel(6, (fs + 8, fs, fs), (2nc - 16, 1, 1), zeros(2nc - 16, 1, 1))
    W = DeepDisp.interp_mat(f.n[1], nc, f.start[1], c.start[1], order)
    xc = [(cs + j + 0.5) for j in 0:nc-1]; vc = fc.(xc)
    xf = [(f.start[1] + i + 0.5) / 2 for i in 0:f.n[1]-1]
    err = maximum(abs.(W * vc .- fc.(xf))[8:end-8])
    @printf("  order %2d  k/kNyq,c=%.2f  max interior err = %.2e\n", order, frac, err)
end
println("== 2. root solve vs DiscoDJNative compute_core (band-limited delta, 64^3, L=100)")
N = 64; L = 100.0
δ = let r = randn(N, N, N); F = fft(r); kk = [min(i - 1, N - i + 1) for i in 1:N]
    for i in 1:N, j in 1:N, l in 1:N; q = sqrt(kk[i]^2 + kk[j]^2 + kk[l]^2); F[i, j, l] *= (q == 0 || q > N / 3 - 1) ? 0 : 0.2 * q^-1.5; end; real(ifft(F)) end
ψ, T, ψ2, S = DeepDisp.solve_periodic(δ, L)
K = DJ.nlpt_kernels(N, L); kf = DJ._kfull(N, L); kh = DJ._khalf(N, L)
k2 = [kf[i]^2 + kf[j]^2 + kh[l]^2 for i in 1:N, j in 1:N, l in 1:N÷2+1]
fphi = rfft(δ, [3, 1, 2]) .* @. ifelse(k2 == 0, 0.0, -1 / k2)
out = DJ.compute_core(fphi, K; n_order=2)
for (nm, a, b) in (("psi1", ψ, out["psi_1"]), ("psi2", ψ2, out["psi_2"]))
    e = maximum(abs.(a .- b)) / maximum(abs.(b)); @printf("  %s: max rel err vs DJ = %.2e (rms ratio %.8f)\n", nm, e, std(a) / std(b))
end
println("  (criterion: < 1e-9; DJ psi_2 is 'minus 3/7 inside' same as div psi_2 = -(3/14) S)")
println("== 3. edge error of the zero-padded Poisson solve for a compact source (rms of difference to pad = 2n, central/edge)")
n = 48; src = zeros(n, n, n); c0 = (n + 1) / 2
for i in 1:n, j in 1:n, l in 1:n; r2 = (i - c0)^2 + (j - c0)^2 + (l - c0)^2; src[i, j, l] = (1 - r2 / 80) * exp(-r2 / 80) + 0.3 * randn() * exp(-r2 / 400); end
src .-= mean(src)
ref = DeepDisp.poisson_all(src, 1.0; pad=2n, want=:psi)[1]
for pad in (0, 4, 8, 16, 24, 48), taper in (0, 6)
    a = DeepDisp.poisson_all(src, 1.0; pad, taper, want=:psi)[1]
    cen = (n÷4+1):(3n÷4); d = a .- ref
    @printf("  pad=%2d taper=%d: rel rms diff to pad=2n: central half %.2e   whole %.2e\n", pad, taper, sqrt(mean(d[cen, cen, cen, :] .^ 2)) / std(ref), sqrt(mean(d .^ 2)) / std(ref))
end
