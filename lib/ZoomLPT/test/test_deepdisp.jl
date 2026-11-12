# P1c/P1d (ADR-0008): nested displacement solver pieces.  No MUSIC, CPU, seconds.
using Test, LinearAlgebra, Statistics, Random, FFTW
import ZoomLPT
const DD = ZoomLPT.DeepDisp

@testset "deepdisp (P1c/P1d)" begin
    # --- Lagrange interpolation to fine cell centres
    nc = 48; k = π / 4; fc(x) = sin(k * x + 0.3); cs = 100
    W = DD.interp_mat(2nc - 16, nc, 2cs + 8, cs, 12)
    xc = [cs + j + 0.5 for j in 0:nc-1]; xf = [(2cs + 8 + i + 0.5) / 2 for i in 0:2nc-17]
    @test maximum(abs.(W * fc.(xc) .- fc.(xf))[8:end-8]) < 1e-5
    # --- periodic solve: div psi = -delta, trace T = delta
    N = 16; Random.seed!(1); δ = randn(N, N, N); F = fft(δ)
    for i in 1:N, j in 1:N, l in 1:N
        q = sqrt(min(i - 1, N - i + 1)^2 + min(j - 1, N - j + 1)^2 + min(l - 1, N - l + 1)^2); F[i, j, l] *= (q == 0 || q > N / 3 - 1) ? 0 : 1 / q
    end
    δ = real(ifft(F)); L = 10.0
    ψ, T, ψ2, S = DD.solve_periodic(δ, L)
    kk = [2π * (i <= N ÷ 2 + 1 ? i - 1 : i - 1 - N) / L for i in 1:N]
    div = real(ifft(im .* (reshape(kk, :, 1, 1) .* fft(ψ[:, :, :, 1]) .+ reshape(kk, 1, :, 1) .* fft(ψ[:, :, :, 2]) .+ reshape(kk, 1, 1, :) .* fft(ψ[:, :, :, 3]))))
    @test maximum(abs.(div .+ δ)) < 1e-12 && maximum(abs.(T[:, :, :, 1] .+ T[:, :, :, 2] .+ T[:, :, :, 3] .- δ)) < 1e-12
    # --- harmonic representation of the field of outside point sources (the P1d smooth part)
    n = 20; Random.seed!(3); srcs = Vector{Vector{Float64}}(); ms = Float64[]
    while length(srcs) < 80
        p = [(rand() * 4 - 1.5) * n for _ in 1:3]; all(0 .< p .< n) && continue
        push!(srcs, p); push!(ms, randn())
    end
    exactψ(x) = sum(-m / (4π) .* (x .- s) ./ norm(x .- s)^3 for (s, m) in zip(srcs, ms))
    Bpsi = [zeros(n, n, n) for _ in 1:3]; BT = [zeros(n, n, n) for _ in 1:6]
    function exactT(x)
        T = zeros(6)
        for (s, m) in zip(srcs, ms)
            r = x .- s; r2 = sum(abs2, r); T .+= -m / (4π) .* [3r[1]^2 - r2, 3r[2]^2 - r2, 3r[3]^2 - r2, 3r[1] * r[2], 3r[1] * r[3], 3r[2] * r[3]] ./ r2^2.5
        end
        T
    end
    for i in 1:n, j in 1:n, l in 1:n
        x = [i - 0.5, j - 0.5, l - 0.5]; ψx = exactψ(x); Tx = exactT(x)
        for d in 1:3; Bpsi[d][i, j, l] = ψx[d]; end
        for q in 1:6; BT[q][i, j, l] = Tx[q]; end
    end
    @test DD.harm_basis(11).nnull == 144                                 # (D+1)^2 harmonic polynomials of degree <= 11
    ψf, Tf = DD.harmfit_eval(Bpsi, BT, (n, n, n), (0, 0, 0), (0, 0, 0), (2n, 2n, 2n), 1.0; D=10)
    e = 0.0; v = 0.0; cen = n / 2
    for x in 1:3:2n, y in 1:3:2n, z in 1:3:2n
        pos = [(x - 0.5) / 2, (y - 0.5) / 2, (z - 0.5) / 2]; norm(pos .- cen) / cen < 0.6 || continue
        ψx = exactψ(pos); e += sum(abs2, [ψf[d][x, y, z] - ψx[d] for d in 1:3]); v += sum(abs2, ψx)
    end
    @test sqrt(e / v) < 5e-3
end
