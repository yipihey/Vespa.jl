# T0 l_max measurement: far-zone interior-multipole reconstruction error vs R_N/d_min.
# usage: julia --project=lib/ZoomLPT/test -t 16 reports/zoomlpt/scripts/lmax_measure.jl
using ZoomLPT, Printf, LinearAlgebra, Random, Statistics
const Z = ZoomLPT
const OUT = joinpath(@__DIR__, "..")
Lmax = 80
tol = 1e-3
rhos = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]

# per-degree acceleration contributions at points P -> array (3, Lmax+1, np)
function per_l_accel(a, P, Lmax)
    np = size(P, 2); out = zeros(3, Lmax + 1, np)
    @sync for rg in Z._chunk_ranges(np; chunk=64)
        Threads.@spawn begin
            n = Z.nlm(Lmax); R = zeros(n); gx = zeros(n); gy = zeros(n); gz = zeros(n)
            for p in rg
                Z.regular_harmonics_grad!(R, gx, gy, gz, P[1, p], P[2, p], P[3, p], Lmax)
                for l in 1:Lmax
                    sx = sy = sz = 0.0
                    for i in Z.lm_index(l, -l):Z.lm_index(l, l)
                        sx += a[i] * gx[i]; sy += a[i] * gy[i]; sz += a[i] * gz[i]
                    end
                    out[1, l+1, p] = -sx; out[2, l+1, p] = -sy; out[3, l+1, p] = -sz
                end
            end
        end
    end
    return out
end

# eval points inside |x| <= r: surface (toward + random), plus random interior radii
function eval_points(r, dirs_special, rng; nsurf=1500, nint=1500)
    P = zeros(3, nsurf + nint + length(dirs_special))
    k = 0
    for d in dirs_special; k += 1; P[:, k] = r .* d ./ norm(d); end
    for _ in 1:nsurf; v = randn(rng, 3); k += 1; P[:, k] = r .* v ./ norm(v); end
    for _ in 1:nint; v = randn(rng, 3); k += 1; P[:, k] = r * cbrt(rand(rng)) .* v ./ norm(v); end
    return P
end

# error(L) = max_p | sum_{l<=L} g_l - g_direct | / (R_N/3)
function err_curve(a, X, V, RN, dirs_special, rng)
    P = eval_points(RN, dirs_special, rng)
    gd = Z.direct_accel(X, V, P)
    G = per_l_accel(a, P, Lmax)
    cum = cumsum(G; dims=2)
    gself = RN / 3
    err = zeros(Lmax + 1)
    for L in 0:Lmax
        e = 0.0
        for p in axes(P, 2)
            d2 = (cum[1, L+1, p] - gd[1, p])^2 + (cum[2, L+1, p] - gd[2, p])^2 + (cum[3, L+1, p] - gd[3, p])^2
            e = max(e, d2)
        end
        err[L+1] = sqrt(e) / gself
    end
    gmax = maximum(norm.(eachcol(gd))) / gself
    return err, gmax
end
needed(err) = (i = findfirst(e -> e <= tol, err); i === nothing ? missing : i - 1)

rng = MersenneTwister(2026)
res = Dict{String,Any}()
open(joinpath(OUT, "lmax_curves.csv"), "w") do io
    println(io, "case,rho,L,err")
end

# ---- (a) single point mass at d_min = 1 (V = volume of the d_min-ball), and 0.1x
function case_a(Vfac)
    X = reshape([0.0, 0.0, 1.0], 3, 1); V = [Vfac * 4π / 3]
    a = Z.interior_coeffs(X, V; lmax=Lmax)
    rows = []
    for ρ in rhos
        err, gmax = err_curve(a, X, V, ρ, [[0.0, 0.0, 1.0]], rng)
        push!(rows, (ρ, needed(err), gmax, err))
    end
    return rows
end
ra1 = case_a(1.0); ra01 = case_a(0.1)

# ---- (b) clumpy far zone: 1e5 elements in 1..4 R_S, lognormal weights, 4 clumps near the inner edge
function build_b(rng; n=100_000, σ=1.0, nclump=4, nper=250, Vc=0.05)
    X = zeros(3, n + nclump * nper); V = zeros(n + nclump * nper)
    Vbase = 4π / 3 * 63 / n
    for j in 1:n
        r = cbrt(1 + 63 * rand(rng)); v = randn(rng, 3); X[:, j] = r .* v ./ norm(v)
        V[j] = Vbase * exp(σ * randn(rng) - σ^2 / 2)
    end
    k = n
    for c in 1:nclump
        v = randn(rng, 3); ctr = 1.12 .* v ./ norm(v)
        for _ in 1:nper
            k += 1; X[:, k] = ctr .+ 0.04 .* randn(rng, 3); V[k] = Vc / nper
        end
    end
    return X, V
end
Xb, Vb = build_b(rng)
dminb = minimum(norm.(eachcol(Xb)))
ab = Z.interior_coeffs(Xb, Vb; lmax=Lmax)
# direction of the nearest element for the special point
jn = argmin(norm.(eachcol(Xb)))
rb = []
for ρ in rhos
    err, gmax = err_curve(ab, Xb, Vb, ρ * dminb, [Xb[:, jn]], rng)
    push!(rb, (ρ, needed(err), gmax, err))
end

# ---- (c) uniform jittered shell
function build_c(rng; h=0.16)
    pts = Float64[]
    nmax = ceil(Int, 4 / h)
    for k in -nmax:nmax, j in -nmax:nmax, i in -nmax:nmax
        q = h .* (i, j, k); r = norm(q)
        (r >= 1 && r < 4) && append!(pts, q .+ h .* (rand(rng, 3) .- 0.5))
    end
    X = reshape(pts, 3, :); return X, fill(h^3, size(X, 2))
end
Xc, Vc = build_c(rng)
dminc = minimum(norm.(eachcol(Xc)))
ac = Z.interior_coeffs(Xc, Vc; lmax=Lmax)
jc = argmin(norm.(eachcol(Xc)))
rc = []
for ρ in rhos
    err, gmax = err_curve(ac, Xc, Vc, ρ * dminc, [Xc[:, jc]], rng)
    push!(rc, (ρ, needed(err), gmax, err))
end

open(joinpath(OUT, "lmax_curves.csv"), "a") do io
    for (nm, rows) in (("a_pointmass_V1", ra1), ("a_pointmass_V0.1", ra01), ("b_clumpy", rb), ("c_jittered", rc))
        for (ρ, L, g, err) in rows, l in 0:Lmax
            @printf(io, "%s,%.3f,%d,%.6e\n", nm, ρ, l, err[l+1])
        end
    end
end

fmt(x) = x === missing ? ">$Lmax" : string(x)
println("tolerance: max|Δg| <= $tol * R_N/3; evaluation points: |x| <= R_N (surface + interior); Lmax scanned = $Lmax")
println("(b) N=$(length(Vb)) elements, d_min=$(round(dminb;digits=5)), total V=$(round(sum(Vb);digits=2)); (c) N=$(length(Vc)), d_min=$(round(dminc;digits=5)), V_each=$(Vc[1])")
println("| R_N/d_min | (a) point mass V=4πd³/3: l_max | (a') V x0.1 | (b) clumpy: l_max | (b) max g_direct/g_self | (c) jittered shell: l_max | (c) max g_direct/g_self |")
for i in eachindex(rhos)
    @printf("| %.2f | %s | %s | %s | %.2e | %s | %.2e |\n", rhos[i], fmt(ra1[i][2]), fmt(ra01[i][2]), fmt(rb[i][2]), rb[i][3], fmt(rc[i][2]), rc[i][3])
end
# geometric rate (a): err(L) ~ C rho^L ; fit log10 err vs L over L in [Lmax/4, Lmax/2] where err > 1e-12
println("\nGeometric rate check (a): fitted per-degree decay factor of the error vs rho")
for (ρ, _, _, err) in ra1
    ls = [l for l in 5:Lmax if err[l+1] > 1e-11 && err[l+1] < 1e-1]
    length(ls) < 4 && continue
    s = (log(err[ls[end]+1]) - log(err[ls[1]+1])) / (ls[end] - ls[1])
    @printf("rho=%.2f: fitted decay exp(slope)=%.4f  (rho=%.4f)\n", ρ, exp(s), ρ)
end
println("\nrule-of-thumb fit: l_max = ln(C/tol)/ln(1/rho) with C from least squares on (a), (b), (c)")
for (nm, rows) in (("a", ra1), ("a'", ra01), ("b", rb), ("c", rc))
    Cs = [exp(r[2] * log(1 / r[1])) * tol for r in rows if r[2] !== missing && r[2] > 0]
    @printf("%s: C = %.3g (median over rho), range %.3g..%.3g\n", nm, median(Cs), minimum(Cs), maximum(Cs))
end
