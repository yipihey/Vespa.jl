# PM-HA checks: pair-force parity isolated-matched vs periodic, momentum conservation, growth-deficit spectrum.
using ZoomLPT, FFTW, Random, LinearAlgebra, Printf, Statistics
const ZL = ZoomLPT
h = 1.0; N = 16
rng = MersenneTwister(3)
function pairg(sep, op, Nbig)
    u = randn(rng, 3); u ./= norm(u)
    c = fill(N / 2, 3) .+ (rand(rng, 3) .- 0.5)
    x1 = c .- 0.5sep .* u; x2 = c .+ 0.5sep .* u
    X = hcat(x1, x2); P = zeros(3, 2); V = [1.0, 1.0]
    iso = ZL.PMSim(; mode = :isolated, N, h, Ωm = 0.3, x = copy(X), p = P, V, a = 0.5, kernel = :spectral_matched, operator = op, fft_flags = FFTW.ESTIMATE)
    gi = copy(ZL.compute_accel!(iso, 0.5))[:, 1]
    sh = fill(Nbig / 2 - N / 2, 3)
    per = ZL.PMSim(; mode = :periodic, N = Nbig, h, Ωm = 0.3, x = X .+ sh, p = P, V, a = 0.5, operator = op, fft_flags = FFTW.ESTIMATE)
    gp = copy(ZL.compute_accel!(per, 0.5))[:, 1]
    gp .-= V[2] .* (x1 .- x2) ./ (3 * Nbig^3)
    return norm(gi - gp) * 4π * max(sep, 1.0)^2, norm(gi) * 4π * max(sep, 1.0)^2
end
println("pair force (units 1/(4π max(s,1)^2)): iso :pcs_spectral matched vs periodic")
for Nbig in (8N, 192)
    @printf("periodic N=%d: ", Nbig)
    for s in (0.0, 0.1, 0.5, 1.0, 2.0, 3.0, 6.0)
        e = maximum(pairg(s, :pcs_spectral, Nbig)[1] for _ in 1:8)
        @printf("s=%.1f:%.1e ", s, e)
    end
    println()
end
@printf("pair force magnitude at s=3 (HA vs 1/(4πs²)): %.5f\n", pairg(3.0, :pcs_spectral, 4N)[2])
# momentum conservation, random particles
for mode in (:periodic, :isolated)
    n = 500; Nm = 24
    x = mode === :periodic ? rand(rng, 3, n) .* Nm : 6 .+ rand(rng, 3, n) .* 12
    sim = ZL.PMSim(; mode, N = Nm, h, Ωm = 0.31, x, p = zeros(3, n), V = 0.5 .+ rand(rng, n), a = 0.1, operator = :pcs_spectral, kernel = :spectral_matched, fft_flags = FFTW.ESTIMATE)
    ZL.compute_accel!(sim, 0.1)
    P0 = [sum(sim.V[j] * sim.acc[c, j] for j in 1:n) for c in 1:3]
    sc = sum(sim.V[j] * norm(sim.acc[:, j]) for j in 1:n)
    @printf("%s: |Σ V g|/Σ V|g| = %.2e\n", mode, norm(P0) / sc)
end
