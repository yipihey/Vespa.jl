# WP-B T0 gates for the reference PM (ADR-0007 D3).  Set ZOOMLPT_PM_REPORT=1 for verbose numbers.
using Test, Random, Statistics, LinearAlgebra, Printf, FFTW
import ZoomLPT
const PM = ZoomLPT
const _REPORT = get(ENV, "ZOOMLPT_PM_REPORT", "0") == "1"
_say(args...) = _REPORT && println(args...)

# direct-sum reduced acceleration g = Σ_j V_j (x_j − x_i)/(4π r³) at points xq from sources (xs, Vs)
function direct_g(xq, xs, Vs; eps = 0.0)
    g = zeros(3, size(xq, 2))
    for i in 1:size(xq, 2), j in eachindex(Vs)
        d = xs[:, j] .- xq[:, i]; r2 = sum(abs2, d) + eps^2
        r2 == 0 && continue
        g[:, i] .+= Vs[j] .* d ./ (4π * r2 * sqrt(r2))
    end
    return g
end

_quiet_sim(; kw...) = PM.PMSim(; fft_flags = FFTW.ESTIMATE, kw...)

@testset "PM" begin

@testset "growth" begin
    @test PM.growth_D(0.37; Ωm = 1.0) ≈ 0.37 rtol = 1e-9
    @test PM.growth_f(0.37; Ωm = 1.0) ≈ 1.0 rtol = 1e-9
    # exact flat-ΛCDM integral solution D ∝ E ∫₀^a da'/(a'E)³
    Ωm = 0.31
    Dex(a) = PM.pm_E(a, Ωm) * sum(PM._gl_integrate(s -> 1 / (s * PM.pm_E(s, Ωm))^3,
                  a * (i - 1) / 400 + (i == 1 ? 1e-12 : 0.0), a * i / 400) for i in 1:400)
    for a in (0.02, 0.1, 0.5, 1.0)
        @test PM.growth_D(a; Ωm) ≈ Dex(a) / Dex(1.0) rtol = 1e-6
    end
    a = 0.4; da = 1e-4
    fd = (log(PM.growth_D(a + da; Ωm)) - log(PM.growth_D(a - da; Ωm))) / (log(a + da) - log(a - da))
    @test PM.growth_f(a; Ωm) ≈ fd rtol = 1e-6
    # EdS: ∫a^-1.5 da = 2(a1^-½ − a2^-½);  ∫a^-0.5 da = 2(√a2 − √a1)
    @test PM.drift_factor(0.1, 0.2, 1.0) ≈ 2 * (1 / sqrt(0.1) - 1 / sqrt(0.2)) rtol = 1e-12
    @test PM.kick_factor(0.1, 0.2, 1.0) ≈ 2 * (sqrt(0.2) - sqrt(0.1)) rtol = 1e-12
end

@testset "T0(a) isolated Poisson vs direct sum" begin
    N = 32; h = 1.0
    # kernel constant
    @test PM.CUBE_MEAN_INV_R ≈ 2.3800 atol = 1e-3
    # (a1) pairs: relative error of the force of one particle on a tracer vs separation
    rng = MersenneTwister(11)
    seps = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
    errs = [Float64[] for _ in seps]
    for trial in 1:60
        xs = reshape(10 .+ 12 .* rand(rng, 3), 3, 1)
        dirs = [normalize(randn(rng, 3)) for _ in seps]
        xq = hcat([xs[:, 1] .+ s .* d for (s, d) in zip(seps, dirs)]...)
        sim = _quiet_sim(mode = :isolated, N = N, h = h, origin = (0.0, 0.0, 0.0), Ωm = 1.0,
                         x = hcat(xs, xq), p = zeros(3, 1 + length(seps)),
                         V = vcat([1.0], zeros(length(seps))), a = 0.1)
        PM.compute_accel!(sim)
        gd = direct_g(xq, xs, [1.0])
        for k in eachindex(seps)
            push!(errs[k], norm(sim.acc[:, 1+k] .- gd[:, k]) / norm(gd[:, k]))
        end
    end
    for k in eachindex(seps)
        _say(@sprintf("pair sep %4.1f cells: median %.4f  p99 %.4f  max %.4f", seps[k],
                      median(errs[k]), quantile(errs[k], 0.99), maximum(errs[k])))
    end
    ik(s) = findfirst(==(s), seps)
    # CIC–CIC pair force: ~2 % median at 4 cells (two CIC clouds of variance h²/3 per axis),
    # ≲1 % beyond ~6 cells.  Thresholds are measured values with ~1.5× margin.
    @test median(errs[ik(4.0)]) < 0.03
    @test median(errs[ik(6.0)]) < 0.012
    @test median(errs[ik(8.0)]) < 0.006
    @test quantile(errs[ik(8.0)], 0.99) < 0.015
    # (a2) 300 particles, 1/3 clustered; error binned by nearest-neighbour distance
    rng = MersenneTwister(5)
    xc = [8.0 20.0 14.0; 9.0 22.0 10.0; 12.0 8.0 21.0]
    xp = zeros(3, 300)
    for j in 1:100; xp[:, j] = xc[:, 1 + (j - 1) % 3] .+ 1.5 .* randn(rng, 3); end
    for j in 101:300; xp[:, j] = 4 .+ 24 .* rand(rng, 3); end
    xp = clamp.(xp, 2.0, 29.0)
    Vp = 0.5 .+ rand(rng, 300)
    sim = _quiet_sim(mode = :isolated, N = N, h = h, origin = (0.0, 0.0, 0.0), Ωm = 1.0,
                     x = xp, p = zeros(3, 300), V = Vp, a = 0.1)
    PM.compute_accel!(sim)
    gd = direct_g(xp, xp, Vp)
    rel = [norm(sim.acc[:, i] - gd[:, i]) / norm(gd[:, i]) for i in 1:300]
    # error vs the force-weighted dominant separation is ill-defined; bin by nearest neighbour
    nn = [minimum(norm(xp[:, i] - xp[:, j]) for j in 1:300 if j != i) for i in 1:300]
    for (lo, hi) in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 100))
        m = (nn .>= lo) .& (nn .< hi)
        any(m) && _say(@sprintf("300-particle, NN dist [%d,%d) cells: n=%3d  median %.4f  p99 %.4f", lo, hi,
                                 count(m), median(rel[m]), quantile(rel[m], 0.99)))
    end
    _say(@sprintf("300-particle overall: median %.4f  p99 %.4f", median(rel), quantile(rel, 0.99)))
    @test median(rel) < 0.05
    # (a3) no periodic image: single particle, tracers along the grid diagonal/axes to the edge
    xs = reshape([6.0, 16.0, 16.0], 3, 1)
    rs = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 17.0, 19.0, 20.0]
    xq = reduce(hcat, vcat([[6.0 + r, 16.0, 16.0] for r in rs[1:end-4]],
                           [[3.0, 16.0, 16.0], [6.0, 28.0, 16.0], [6.0, 16.0, 2.0], [28.0, 16.0, 16.0]]))
    simx = _quiet_sim(mode = :isolated, N = N, h = h, origin = (0.0, 0.0, 0.0), Ωm = 1.0,
                      x = hcat(xs, xq), p = zeros(3, 1 + size(xq, 2)),
                      V = vcat([1.0], zeros(size(xq, 2))), a = 0.1)
    PM.compute_accel!(simx)
    gd = direct_g(xq, xs, [1.0])
    for k in 1:size(xq, 2)
        r = norm(xq[:, k] - xs[:, 1])
        rl = norm(simx.acc[:, 1+k]) / norm(gd[:, k])
        _say(@sprintf("single particle: r = %5.1f cells  |g|·4πr² = %.4f", r, norm(simx.acc[:, 1+k]) * 4π * r^2))
        r >= 6 && @test rl ≈ 1 atol = 0.01
    end
    # a particle outside the grid margin is an error
    @test_throws ErrorException begin
        s2 = _quiet_sim(mode = :isolated, N = 16, h = 1.0, Ωm = 1.0, x = reshape([0.5, 8, 8.0], 3, 1),
                        p = zeros(3, 1), V = [1.0], a = 0.1)
        PM.compute_accel!(s2)
    end
end

# plane-wave Zel'dovich ICs on an nx×ny×ny lattice (h=1, periodic box (nx,ny,ny)); lattice sites
# sit at x = i + 1/2 (between mesh nodes; a node-aligned lattice makes the CIC deposit kink at
# every sign change of the displacement), A = D(1)·amplitude, ψ_x = (A/k) sin(kq).
function zeldovich_sim(nx, ny, Ωm, A, a0; off = 0.5, deconvolve = false)
    k = 2π / nx; n = nx * ny * ny
    q = zeros(3, n); idx = 0
    for kz in 0:ny-1, j in 0:ny-1, ix in 0:nx-1
        idx += 1; q[:, idx] = [ix + off, j, kz]
    end
    ψ = zeros(3, n); ψ[1, :] = (A / k) .* sin.(k .* q[1, :])
    D0 = PM.growth_D(a0; Ωm); dD = PM.growth_dDda(a0; Ωm)
    x = mod.(q .+ D0 .* ψ, [nx, ny, ny])
    p = (a0^3 * PM.pm_E(a0, Ωm) * dD) .* ψ
    sim = PM.PMSim(; mode = :periodic, N = (nx, ny, ny), h = 1.0, Ωm, x, p, V = ones(n), a = a0,
                   fft_flags = FFTW.ESTIMATE, deconvolve)
    return sim, q, ψ
end
function zeldovich_error(nx, ny, Ωm, A, a0, a1, nsteps; kw...)
    sim, q, ψ = zeldovich_sim(nx, ny, Ωm, A, a0; kw...)
    PM.run!(sim, exp.(range(log(a0), log(a1), length = nsteps + 1))[2:end])
    Dψ = PM.growth_D(a1; Ωm) .* ψ
    d = sim.x .- (q .+ Dψ); d .-= [nx, ny, ny] .* round.(d ./ [nx, ny, ny])
    return maximum(abs, d) / maximum(abs, Dψ)
end

@testset "T0(b) Zel'dovich pancake" begin
    # (b1) linear regime (|Dψ| ≪ 1 cell): validates growth D(a), the KDK factors and the
    # time integration; the CIC window error (1 − (kh)²/6 in force) is removed by deconvolve=true.
    for (name, Ωm) in (("EdS", 1.0), ("LCDM", 0.31))
        es = [zeldovich_error(64, 4, Ωm, 0.001, 0.02, 1.0, ns; deconvolve = true) for ns in (20, 40, 80, 160)]
        e0 = zeldovich_error(64, 4, Ωm, 0.001, 0.02, 1.0, 160)
        _say(@sprintf("Zel'dovich linear (64x4x4, D(1)A=1e-3) %-4s deconv: err(20,40,80,160 steps) = %s ;  plain CIC window, 160 steps: %.2e",
                      name, join([@sprintf("%.2e", e) for e in es], " "), e0))
        @test es[4] < 1e-3
        @test es[4] < es[1]          # converges with steps
        @test 1e-3 < e0 < 1e-2       # undeconvolved: window floor ≈ (kh)²-scale, documented
    end
    # (b2) nonlinear approach to shell crossing, D(1)A = 0.7 (crossing at 1): mesh-limited.
    for (name, Ωm) in (("EdS", 1.0), ("LCDM", 0.31))
        res = Dict{Any,Float64}()
        for ns in (20, 40, 80); res[(32, ns)] = zeldovich_error(32, 32, Ωm, 0.7, 0.02, 1.0, ns); end
        for nx in (64, 128);    res[(nx, 80)] = zeldovich_error(nx, 4, Ωm, 0.7, 0.02, 1.0, 80); end
        _say(@sprintf("Zel'dovich D(1)A=0.7 %-4s 32^3 steps 20/40/80: %.2e %.2e %.2e;  nx=64,128 (x4x4, 80 steps): %.2e %.2e",
                      name, res[(32, 20)], res[(32, 40)], res[(32, 80)], res[(64, 80)], res[(128, 80)]))
        @test res[(32, 40)] < 0.06              # spec asked ≲1e-3: NOT met, mesh-limited (see report)
        @test res[(64, 80)] < res[(32, 80)]     # error falls with resolution along the wave
        @test res[(128, 80)] < res[(64, 80)]
        @test abs(res[(32, 80)] - res[(32, 40)]) < 0.2 * res[(32, 80)]   # step count is not the limiter
    end
end

@testset "T0(c) uniform ball stays uniform" begin
    # sharp-edged lattice ball (t = 0) vs sharp analytic ball: limited by the staircase surface
    # taper cases: elements |q| < R+t/2 (half-cell-offset lattice, h_q = h) with V = h_q³ w(|q|),
    # plus the analytic profile δ = −w  ⇒  δ ≡ 0 in the continuum.
    function ball_run(R, t, hq; N = 2 * ceil(Int, R + t / 2 + 4))
        m = ceil(Int, (R + t / 2) / hq) + 1
        pts = Vector{Vector{Float64}}(); V = Float64[]
        for k in -m:m, j in -m:m, i in -m:m
            q = [i + 0.5, j + 0.5, k + 0.5] .* hq; s = norm(q); w = PM.ZoomLPT.taper_weight(s; R, t)
            (s < R + t / 2 && w > 0) && (push!(pts, q); push!(V, hq^3 * w))
        end
        q = reduce(hcat, pts); n = size(q, 2)
        sim = _quiet_sim(mode = :isolated, N = N, h = 1.0, origin = (-N / 2, -N / 2, -N / 2), Ωm = 0.31,
                         x = copy(q), p = zeros(3, n), V = V, a = 0.02, ball = (center = (0.0, 0.0, 0.0), R = R, t = t))
        PM.compute_accel!(sim)
        rr = [norm(q[:, j]) for j in 1:n]
        deep = rr .< R - t / 2 - 3
        g0 = maximum(norm.(eachcol(sim.acc[:, deep]))) / (R / 3)
        PM.run!(sim, exp.(range(log(0.02), 0.0, length = 41))[2:end])
        d = [norm(sim.x[:, j] - q[:, j]) for j in 1:n]
        lay = t == 0 ? rr .>= R - 1.5 : rr .>= R - t / 2
        _say(@sprintf("ball R=%g t/h=%g h_q=%g (n=%d): initial max|g|/(R/3) deep = %.2e; max disp deep (>3 cells inside R−t/2) = %.3e, layer = %.3e cells",
                      R, t, hq, n, g0, maximum(d[deep]), maximum(d[lay])))
        return g0, maximum(d[deep]), maximum(d[lay])
    end
    g0, dd, dl = ball_run(10.0, 0.0, 1.0)         # sharp: not tiny (documented failure of the sharp design)
    @test dd < 0.3 && dl < 2.0
    # recommended configuration: t = 4 h, h_q = h
    g0, dd, dl = ball_run(10.0, 4.0, 1.0)
    @test g0 < 1e-5
    @test dd < 5e-3                                # measured 2.4e-3
    @test dl < 1.6                                 # measured 1.24 (the lightly weighted outer taper elements)
end

@testset "T0(d) momentum conservation" begin
    rng = MersenneTwister(2)
    for mode in (:periodic, :isolated)
        N = 24; n = 500
        x = mode === :periodic ? 24 .* rand(rng, 3, n) : 5 .+ 14 .* rand(rng, 3, n)
        p = 0.01 .* randn(rng, 3, n); V = 0.5 .+ rand(rng, n)
        mode === :periodic && (V .*= N^3 / sum(V))
        sim = _quiet_sim(; mode, N, h = 1.0, Ωm = 0.31, x, p, V, a = 0.05)
        p0 = PM.total_momentum(sim)
        scale = sum(sim.V[j] * norm(sim.p[:, j]) for j in 1:n)
        PM.compute_accel!(sim)
        gsum = norm(vec(sum(sim.acc .* sim.V', dims = 2))) / sum(V .* [norm(sim.acc[:, j]) for j in 1:n])
        worst = 0.0
        for an in exp.(range(log(0.05), log(0.2), length = 9))[2:end]
            PM.step!(sim, an)
            worst = max(worst, norm(PM.total_momentum(sim) - p0) / scale)
        end
        _say(@sprintf("momentum %s: Σ V g / Σ V|g| = %.2e;  max |ΔΣVp|/Σ V|p0| over 8 steps = %.2e", mode, gsum, worst))
        @test gsum < 1e-12
        @test worst < 1e-12
    end
end

@testset "T0(e) hooks" begin
    # constant external acceleration on a uniform periodic box
    n = 16; Ωm = 0.31; g0 = [0.3, -0.2, 0.1]; a0 = 0.05; a1 = 0.5
    q = zeros(3, n^3); idx = 0
    for k in 0:n-1, j in 0:n-1, i in 0:n-1; idx += 1; q[:, idx] = [i, j, k]; end
    sim = _quiet_sim(mode = :periodic, N = n, h = 1.0, Ωm = Ωm, x = copy(q), p = zeros(3, n^3),
                     V = ones(n^3), a = a0,
                     extra_accel! = (acc, x, a) -> (acc .+= g0))
    as = exp.(range(log(a0), log(a1), length = 41))[2:end]
    PM.run!(sim, as)
    Kc(a) = PM.kick_factor(a0, a, Ωm)
    Dx = 1.5 * Ωm * sum(PM._gl_integrate(s -> Kc(s) / (s^3 * PM.pm_E(s, Ωm)),
                         a0 + (a1 - a0) * (i - 1) / 200, a0 + (a1 - a0) * i / 200) for i in 1:200)
    d = sim.x .- q; d .-= n .* round.(d ./ n)
    for c in 1:3
        @test maximum(abs, d[c, :] .- g0[c] * Dx) < 1e-3 * abs(g0[c] * Dx)
    end
    _say(@sprintf("const-accel hook: analytic shift (g=1) %.5f; PM x-shift/g0x = %.5f", Dx, d[1, 1] / g0[1]))
    @test maximum(abs, sim.p[1, :] .- 1.5 * Ωm * g0[1] * Kc(a1)) < 1e-3 * abs(1.5 * Ωm * g0[1] * Kc(a1))
    # extra_source! deposits like a particle: point mass at a node
    x1 = reshape([12.0, 12, 12], 3, 1); xt = reshape([17.0, 14.0, 11.0], 3, 1)
    sa = _quiet_sim(mode = :isolated, N = 24, h = 1.0, Ωm = 1.0, x = hcat(x1, xt), p = zeros(3, 2), V = [2.5, 0.0], a = 0.1)
    sb = _quiet_sim(mode = :isolated, N = 24, h = 1.0, Ωm = 1.0, x = xt, p = zeros(3, 1), V = [0.0], a = 0.1,
                    extra_source! = (rho, a) -> (rho[13, 13, 13] += 2.5))
    PM.compute_accel!(sa); PM.compute_accel!(sb)
    @test sa.acc[:, 2] ≈ sb.acc[:, 1] rtol = 1e-12
    # analytic ball: potential/force continuity and inside = +r/3
    acc = zeros(3, 3)
    PM.ball_hook_accel!(acc, [1.0 2.0 5.0; 0 0 0; 0 0 0], (0.0, 0.0, 0.0), 2.0, 0.0)
    @test acc[1, 1] ≈ 1 / 3 && acc[1, 2] ≈ 2 / 3 && acc[1, 3] ≈ 8 / (3 * 25)
end

@testset "kernel matching (spectral_matched isolated vs periodic)" begin
    # (a) the matched kernel is −1/(4π r) at r ≫ h (off-axis; on the lattice axes the spectral
    #     Laplacian rings, ≈ +0.11/n relative — a property of the periodic solver itself)
    h = 1.0; N = 16
    offerr(M, rlo, rhi) = maximum(abs(PM.matched_green_octant(h, M)[d1+1, d2+1, d3+1] * (-4π * sqrt(d1^2 + d2^2 + d3^2) * h) - 1)
                                  for d1 in 3:N, d2 in 3:N, d3 in 3:N if rlo <= sqrt(d1^2 + d2^2 + d3^2) < rhi)
    e4_half = offerr(4N, 4, N / 2); e4_full = offerr(4N, N / 2, N + 1)
    e16 = offerr(16N, 4, N + 1)
    onaxis = [abs(PM.matched_green_octant(h, 16N)[n+1, 1, 1] * (-4π * n * h) - 1) for n in (4, 8, 16)]
    _say(@sprintf("(a) matched kernel vs −1/(4πr), off-axis (all |d_i| ≥ 3): M=4N: r∈[4,N/2) %.1e, r∈[N/2,N] %.1e (cubic image field); M=16N: r∈[4,N] %.1e; on-axis n=4,8,16 (M=16N): %s",
                  e4_half, e4_full, e16, join((@sprintf("%.2e", e) for e in onaxis), ", ")))
    @test e4_half < 1e-4          # M = 4N: image-limited beyond r ≈ N/2
    @test e4_full < 5e-3
    @test e16 < 1e-4              # r ≲ N h needs M ≳ 8N to be < 1e-4
    @test all(onaxis .< 0.2 ./ (4, 8, 16))   # lattice-axis ringing ≈ +0.11/n (property of the periodic solver itself)
    # (b) pair force: isolated :spectral_matched vs periodic, same h, same sub-cell phases
    rng = MersenneTwister(7)
    function pairg(sep, rng, kernel, Nbig)
        u = randn(rng, 3); u ./= norm(u)
        c = fill(N / 2, 3) .+ (rand(rng, 3) .- 0.5)
        x1 = c .- 0.5sep .* u; x2 = c .+ 0.5sep .* u
        X = hcat(x1, x2); P = zeros(3, 2); V = [1.0, 1.0]
        iso = _quiet_sim(mode = :isolated, N = N, h = h, Ωm = 0.3, x = copy(X), p = P, V = V, a = 0.5, kernel = kernel)
        gi = copy(PM.compute_accel!(iso, 0.5))[:, 1]
        sh = fill(Nbig / 2 - N / 2, 3)
        per = _quiet_sim(mode = :periodic, N = Nbig, h = h, Ωm = 0.3, x = X .+ sh, p = P, V = V, a = 0.5)
        gp = copy(PM.compute_accel!(per, 0.5))[:, 1]
        gp .-= V[2] .* (x1 .- x2) ./ (3 * Nbig^3)       # periodic background: G_per = G_iso − r²/(6V_box) + c
        return norm(gi - gp) * 4π * max(sep, 1.0)^2, norm(gi) * 4π * max(sep, 1.0)^2
    end
    seps = (0.0, 0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    res = Dict{Tuple{Symbol,Int},Vector{Float64}}()
    for (kernel, Nbig) in ((:spectral_matched, 4N), (:spectral_matched, 96), (:sampled, 4N))
        res[(kernel, Nbig)] = [maximum(pairg(s, rng, kernel, Nbig)[1] for _ in 1:12) for s in seps]
        _say(@sprintf("(b) pair-force error (units 1/(4π max(s,1)²)), iso %s vs periodic N=%d, max of 12: %s",
                      kernel, Nbig, join((@sprintf("s=%.1f:%.1e", s, e) for (s, e) in zip(seps, res[(kernel, Nbig)])), "  ")))
    end
    @test all(res[(:spectral_matched, 4N)] .< 1e-9)       # same M ⇒ identical function
    @test all(res[(:spectral_matched, 96)] .< 5e-4)       # different box ⇒ only the (r/L)^5 image terms
    @test maximum(res[(:sampled, 4N)][2:7]) > 5e-3        # the unmatched kernel is off by percent at < 4 cells
end

@testset "PM-HA operator (PCS + spectral force)" begin
    h = 1.0; N = 16; M = 8N
    rng = MersenneTwister(11)
    function pair(sep, Nbig)
        u = randn(rng, 3); u ./= norm(u)
        c = fill(N / 2, 3) .+ (rand(rng, 3) .- 0.5)
        x1 = c .- 0.5sep .* u; x2 = c .+ 0.5sep .* u
        X = hcat(x1, x2); P = zeros(3, 2); V = [1.0, 1.0]
        iso = _quiet_sim(mode = :isolated, N = N, h = h, Ωm = 0.3, x = copy(X), p = P, V = V, a = 0.5, kernel = :spectral_matched, operator = :pcs_spectral)
        gi = copy(PM.compute_accel!(iso, 0.5))[:, 1]
        per = _quiet_sim(mode = :periodic, N = Nbig, h = h, Ωm = 0.3, x = X .+ (Nbig / 2 - N / 2), p = P, V = V, a = 0.5, operator = :pcs_spectral)
        gp = copy(PM.compute_accel!(per, 0.5))[:, 1] .- V[2] .* (x1 .- x2) ./ (3 * Nbig^3)
        return norm(gi - gp) * 4π * max(sep, 1.0)^2
    end
    e = [maximum(pair(s, M) for _ in 1:4) for s in (0.0, 0.5, 1.0, 3.0)]
    _say("PM-HA iso(matched force kernels) vs periodic (same M), pair force err: ", e)
    @test all(e .< 1e-9)
    # momentum conservation (symmetric PCS pairing + odd spectral force)
    for mode in (:periodic, :isolated)
        n = 200; Nm = 24
        x = mode === :periodic ? rand(rng, 3, n) .* Nm : 6 .+ rand(rng, 3, n) .* 12
        sim = _quiet_sim(mode = mode, N = Nm, h = h, Ωm = 0.31, x = x, p = zeros(3, n), V = 0.5 .+ rand(rng, n), a = 0.1, operator = :pcs_spectral, kernel = :spectral_matched)
        PM.compute_accel!(sim, 0.1)
        drift = norm([sum(sim.V[j] * sim.acc[c, j] for j in 1:n) for c in 1:3]) / sum(sim.V[j] * norm(sim.acc[:, j]) for j in 1:n)
        _say("PM-HA momentum drift ", mode, ": ", drift)
        @test drift < 1e-12
    end
    # linear growth of a long-wavelength mode: HA ≈ exact, CIC+FD4 low by (kh)^2-ish
    Nx = 32; a0 = 0.02; Ωm = 0.31; A = 5e-4
    q = [(i - 0.5) for i in 1:Nx, j in 1:4, k in 1:4]
    xs = Float64[]; ps = Float64[]
    D0 = PM.growth_D(a0; Ωm); dD0 = PM.growth_dDda(a0; Ωm)
    qx = Float64[]; qy = Float64[]; qz = Float64[]
    for k in 1:4, j in 1:4, i in 1:Nx; push!(qx, i - 0.5); push!(qy, j - 0.5); push!(qz, k - 0.5); end
    Q = vcat(qx', qy', qz')
    kx = 2π * 3 / Nx                                         # mode 3, k h = 0.59
    ψ = zeros(3, size(Q, 2)); ψ[1, :] .= -A / kx .* sin.(kx .* Q[1, :])
    function growth_ratio(op)
        sim = PM.PMSim(; mode = :periodic, N = (Nx, 4, 4), h = 1.0, Ωm, x = Q .+ D0 .* ψ, p = a0^3 * PM.pm_E(a0, Ωm) * dD0 .* ψ, V = ones(size(Q, 2)), a = a0, operator = op, fft_flags = FFTW.ESTIMATE)
        PM.run!(sim, exp.(range(log(a0), 0.0; length = 321))[2:end])
        d = sim.x[1, :] .- Q[1, :]
        return sum(d .* ψ[1, :]) / sum(ψ[1, :] .^ 2)               # exact: D(1) = 1
    end
    rc = growth_ratio(:cic_fd4); rh = growth_ratio(:pcs_spectral)
    _say(@sprintf("growth of a kh = 0.59 mode, ratio to exact: CIC+FD4 %.5f  PM-HA %.5f", rc, rh))
    @test abs(rh - 1) < 1e-3
    @test rc < 0.95
end

end # PM
