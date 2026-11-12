# P7a task 5a: periodic 64^3 box, z_start -> 30 in the PM with θ-based ICs vs CLASS linear growth of the measured P(k).
#   MODE=smooth  : CDM only clusters (Poisson source ρ_c−ρ̄_c, baryons in E(a) only), L = 0.004 h^-1 Mpc, species :c
#   MODE=all     : all matter clusters, L = 32 h^-1 Mpc, species :m   (informational vs CLASS: baryon pressure/velocity effects are not in a one-fluid PM)
#   VEL=theta|eds: IC momentum from θ-transfer per mode (default) or the legacy growing-mode f=1
include(joinpath(@__DIR__, "load.jl"))
using ZoomLPT: PMSim, step!, lin_option, deposit!
using FFTW, Random, Statistics
mode = Symbol(get(ENV, "MODE", "smooth")); vel = Symbol(get(ENV, "VEL", "theta")); zstart = parse(Float64, get(ENV, "ZSTART", "1000"))
nsteps = parse(Int, get(ENV, "NSTEPS", "300")); op = Symbol(get(ENV, "OPERATOR", "cic_fd4"))
bg, lt = load_lin(; zstart)
N = 64; L = mode === :smooth ? 0.004 : 32.0; h = L / N; sp = mode === :smooth ? :c : :m
a0 = 1 / (1 + zstart); a1 = 1 / 31.0; outz = [100.0, 30.0]
kf = 2π / L
kk(i) = (i <= N ÷ 2 ? i - 1 : i - 1 - N) * kf
K = [(kk(i), kk(j), kk(l)) for i in 1:N, j in 1:N, l in 1:N]
kmag = [sqrt(a^2 + b^2 + c^2) for (a, b, c) in K]
Random.seed!(7)
w = fft(randn(N, N, N))                                   # white noise (unit variance per mode)
kcl = min.(max.(kmag, 1.05e-5), lin_kmax(lt, sp) * 0.999)
Tk = [kmag[i] == 0 ? 0.0 : lin_T(lt, sp, kcl[i], a0) for i in CartesianIndices(kmag)]
amp = [kmag[i] == 0 ? 0.0 : Tk[i] * kmag[i]^((0.9665 - 4) / 2) * sqrt(kf^3) for i in CartesianIndices(kmag)]
δk = w .* amp
# normalise: δ_rms at z=30 of 2e-2
g30 = [kmag[i] == 0 ? 0.0 : lin_T(lt, sp, kcl[i], a1) / Tk[i] for i in CartesianIndices(kmag)]
rms30 = sqrt(sum(abs2, δk .* g30) / N^6 * N^3 / N^3)
nrm = parse(Float64, get(ENV, "AMP", "2e-3")) / sqrt(sum(abs2, δk .* g30) / N^3 / N^3)
δk .*= nrm
ψk = [ (im .* K[i][d]) .* δk[i] / max(kmag[i]^2, 1e-300) for i in eachindex(kmag), d in 1:3]
ψ = [real(ifft(ψk[:, d] |> x -> reshape(x, N, N, N))) for d in 1:3]
f_k = vel === :theta ? [kmag[i] == 0 ? 0.0 : lin_dlnT(lt, sp, kcl[i], a0) for i in CartesianIndices(kmag)] : fill(1.0, length(kmag))
E0 = lin_E(bg, a0)
pf = [real(ifft(reshape(ψk[:, d] .* vec(f_k), N, N, N))) for d in 1:3]
n = N^3; q = zeros(3, n); x = zeros(3, n); p = zeros(3, n)
global e = 0
for l in 1:N, j in 1:N, i in 1:N
    global e += 1; q[:, e] .= ((i - .5) * h, (j - .5) * h, (l - .5) * h)
    for d in 1:3; x[d, e] = q[d, e] + ψ[d][i, j, l]; p[d, e] = a0^2 * E0 * pf[d][i, j, l]; end
end
@printf("mode=%s vel=%s zstart=%g L=%g  max|ψ(z0)|/h=%.2e  rms δ(z=30,linear)=AMP\n", mode, vel, zstart, L, maximum(abs, hcat(ψ...)) / h)
sim = PMSim(; mode=:periodic, N, h, Ωm=0.3, x, p, V=fill(h^3, n), a=a0, operator=op, fft_threads=1, lin=lin_option(bg, mode === :smooth ? :smooth_baryon : :all))
function measure(s)
    rho = deposit!(s, s.a)
    d = rho .- 1
    F = fft(d)
    win(i) = (t = π * (i <= N ÷ 2 ? i - 1 : i - 1 - N) / N; t == 0 ? 1.0 : sin(t) / t)
    W = [ (win(i) * win(j) * win(l))^2 for i in 1:N, j in 1:N, l in 1:N]     # CIC window
    return F ./ W
end
F0 = measure(sim)
lna = range(log(a0), log(a1); length=nsteps + 1)
snap = Dict{Float64,Array{ComplexF64,3}}()
t0 = time()
for j in 2:length(lna)
    step!(sim, exp(lna[j]))
    for z in outz
        abs(1 / sim.a - 1 - z) < 0.5 * (1 / sim.a - 1 - (1 / exp(lna[min(j + 1, end)]) - 1)) + 1e-9 && !haskey(snap, z) && abs((1 / sim.a - 1) - z) < 1.5 && (snap[z] = measure(sim))
    end
end
@printf("PM wall %.0f s\n", time() - t0)
snap[1/sim.a-1] = measure(sim)
kny = π / h
edges = exp.(range(log(1.5kf), log(0.25 * kny); length=7))
for (z, F) in sort(collect(snap); by=first, rev=true)
    a = 1 / (1 + z)
    print("z=", round(z, digits=1), "  ")
    for b in 1:length(edges)-1
        sel = findall(i -> edges[b] <= kmag[i] < edges[b+1], eachindex(kmag))
        isempty(sel) && continue
        # amplitude ratio per mode: |F|/|F0|, mean over modes in bin; CLASS g from the same modes
        r = mean(abs.(F[sel]) ./ abs.(F0[sel]))
        gc = mean([lin_T(lt, sp, kcl[i], a) / lin_T(lt, sp, kcl[i], a0) for i in sel])
        @printf("[k=%.3g n=%d  PM/CLASS-1=%+.1e] ", sqrt(edges[b] * edges[b+1]), length(sel), r / gc - 1)
    end
    println()
end
