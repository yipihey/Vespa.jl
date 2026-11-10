# F-only decomposition at a_start: acceleration on zone-N particles from zone-F mass ONLY (weights 1-W_S, parent-IC positions,
# minus the uniform profile (1-W_S)) by (a) the parent periodic PM operator (CIC, FD4), (b) the generator table far field,
# (c) exact periodic Ewald sum (+ k-space sum of the analytic ball W_S).   Run: julia -t 32 --project=lib/ZoomLPT/test <this>
include(joinpath(@__DIR__, "t1bc_lib.jl"))
using SpecialFunctions
const OUT = joinpath(@__DIR__, "..", "..", "..", "..", "reports", "zoomlpt"); mkpath(OUT)

function ewald_accel(Xe::Matrix{Float64}, Q::Vector{Float64}, P::Matrix{Float64}, L::Float64; αL = 5.0, nmax = 8)
    α = αL / L
    ks = NTuple{3,Float64}[]
    for a in -nmax:nmax, b in -nmax:nmax, c in -nmax:nmax
        (a, b, c) == (0, 0, 0) && continue
        a * a + b * b + c * c > nmax^2 && continue
        push!(ks, (2π * a / L, 2π * b / L, 2π * c / L))
    end
    nk = length(ks); S = zeros(ComplexF64, nk)
    Threads.@threads for ik in 1:nk
        k = ks[ik]; s = 0.0im
        for e in axes(Xe, 2); s += Q[e] * cis(-(k[1] * Xe[1, e] + k[2] * Xe[2, e] + k[3] * Xe[3, e])); end
        S[ik] = s
    end
    g = zeros(3, size(P, 2))
    Threads.@threads for ip in axes(P, 2)
        gx = zeros(3)
        for ik in 1:nk
            k = ks[ik]; k2 = k[1]^2 + k[2]^2 + k[3]^2
            w = exp(-k2 / (4α^2)) / k2 * 4π / L^3
            ph = cis(k[1] * P[1, ip] + k[2] * P[2, ip] + k[3] * P[3, ip]) * S[ik]
            for c in 1:3; gx[c] += -w * k[c] * imag(ph); end
        end
        for e in axes(Xe, 2)
            d1 = P[1, ip] - Xe[1, e]; d2 = P[2, ip] - Xe[2, e]; d3 = P[3, ip] - Xe[3, e]
            d1 -= L * round(d1 / L); d2 -= L * round(d2 / L); d3 -= L * round(d3 / L)
            for n1 in -1:1, n2 in -1:1, n3 in -1:1
                r1 = d1 + n1 * L; r2 = d2 + n2 * L; r3 = d3 + n3 * L
                r = sqrt(r1^2 + r2^2 + r3^2); r < 1e-12 && continue
                dd = -erfc(α * r) / r^2 - 2α / sqrt(π) * exp(-α^2 * r^2) / r
                f = Q[e] * dd / r
                gx[1] += f * r1; gx[2] += f * r2; gx[3] += f * r3
            end
        end
        g[:, ip] = gx ./ (4π)
    end
    return g
end

"Acceleration of the periodic analytic ball density W_S(|x - xc|): iso ball + Q_b (Ewald point charge - iso point charge); exact because
the image balls (radius R_S + t/2 < L/2... seen from targets within R_N of the centre) are exterior and act as point charges (Newton)."
function ball_accel_k(P, xc, R, t, L; nmax = 8)
    prof = ZL.TaperProfile(R, t)
    x, w = ZL.gauss_legendre(400); rmax = R + t / 2
    Qb = 4π * sum(0.5rmax * w[i] * ZL.taper_weight(0.5rmax * (x[i] + 1); R, t) * (0.5rmax * (x[i] + 1))^2 for i in eachindex(x))
    gew = ewald_accel(reshape(Float64.(xc), 3, 1), [Qb], mod.(P, L), L; nmax)
    g = zeros(3, size(P, 2))
    for ip in axes(P, 2)
        d = P[:, ip] .- xc; d .-= L .* round.(d ./ L)         # min-image: target within R_N of xc
        r = norm(d)
        gb = .-collect(ZL.profile_accel(prof, d))                 # positive ball: attractive
        giso = -Qb .* d ./ (4π * r^3)
        g[:, ip] = gb .+ gew[:, ip] .- giso
    end
    return g
end

Np = 64; L = 64.0; h = 1.0
δ = gaussian_delta(Np, h, 0.04, 11)
c = t1_case(δ; Np, L, q_c = fill(L / 2, 3), R_N = 0.25L, w = 0.16L, nsteps = 1, verbose = false)
zs = c.zs; D0 = ZL.growth_D(c.a0; Ωm = c.Ωm)
alm_t, xc_t, _, _ = ZL.table_eval(c.tab, D0)
xF = mod.(c.ics[1][:, zs.idxF], L); QF = zs.V .* zs.wF
# targets: random subset of zone N (positions: parent ICs, unwrapped about q_c)
rng = MersenneTwister(5); sel = sort(randperm(rng, length(c.idx))[1:1500])
Pt = c.xs[:, sel]
gN_rms = sqrt(mean(sum(abs2, c.rec.G[1][:, c.idx]; dims = 1)))
println("rms g_N (full parent field) = ", gN_rms)

# (a) parent PM operator on F only
Nm = Np
rho, bad = ZL._zl_deposit_all(xF, QF, (0.0, 0.0, 0.0), h, (Nm, Nm, Nm), true, 0)
for k in 1:Nm, j in 1:Nm, i in 1:Nm
    r = sqrt(sum(abs2, ZL._zl_minimg.(([i - 1, j - 1, k - 1] .* h) .- xc_t, L)))
    rho[i, j, k] -= 1 - ZL.taper_weight(r; R = zs.R_S, t = zs.t)
end
pp = ZL.PeriodicPoisson((Nm, Nm, Nm), h, 0.0, FFTW.ESTIMATE, false)
Φg = zeros(Nm + 4, Nm + 4, Nm + 4); ZL.solve!(pp, Φg, rho)
g1 = zeros(Nm, Nm, Nm); g2 = zero(g1); g3 = zero(g1)
ZL._neg_grad!(g1, g2, g3, Φg, h, (Nm, Nm, Nm))
ga = zeros(3, size(Pt, 2))
ZL._cic_interp!(ga, g1, g2, g3, mod.(Pt, L), 1:size(Pt, 2), (0.0, 0.0, 0.0), 1 / h, (Nm, Nm, Nm), true, 0)
println("mean(rho) after profile subtraction = ", sum(rho) / length(rho))
# (b) table far field (l >= 1), about x_c(D0)
gb = ZL.eval_accel(alm_t, Pt .- xc_t; lmin = 1)
# (c) Ewald exact
t0 = time(); gew = ewald_accel(xF, QF, mod.(Pt, L), L; nmax = 8); gW = ball_accel_k(Pt, xc_t, zs.R_S, zs.t, L); println("ewald ", round(time() - t0; digits = 1), " s")
gc = gew .+ gW
sfit = dot(vec(ga .- gew), vec(gW)) / dot(vec(gW), vec(gW))
@printf("diagnostic: rms gew %.3f gW %.3f (units rms g_N); best scale s of gW to match (a): %.4f\n", sqrt(mean(sum(abs2, gew; dims = 1))) / gN_rms, sqrt(mean(sum(abs2, gW; dims = 1))) / gN_rms, sfit)
rep(nm, d) = @printf("%-10s max |Δ|/rms g_N = %.2e   rms |Δ|/rms g_N = %.2e\n", nm, maximum(sqrt.(sum(abs2, d; dims = 1))) / gN_rms, sqrt(mean(sum(abs2, d; dims = 1))) / gN_rms)
@printf("rms |g_F-only| (Ewald) / rms g_N = %.3f\n", sqrt(mean(sum(abs2, gc; dims = 1))) / gN_rms)
rep("(a)-(c)", ga .- gc); rep("(b)-(c)", gb .- gc); rep("(a)-(b)", ga .- gb)
# per-l breakdown of d = (a)-(c): least-squares fit of -∇ Σ b_lm R_lm, l = 1..lmax
lmx = 10; nb = (lmx + 1)^2
function fitl(d)
    X = Pt .- xc_t; cols = zeros(3 * size(Pt, 2), nb - 1)
    for i in 2:nb
        e = zeros(nb); e[i] = 1.0
        cols[:, i-1] = vec(ZL.eval_accel(e, X; lmin = 0))
    end
    b = cols \ vec(d)
    res = vec(d) .- cols * b
    return b, sqrt(sum(abs2, res) / length(res)), sqrt(sum(abs2, vec(d)) / length(d))
end
for (nm, d) in (("(a)-(c)", ga .- gc), ("(b)-(c)", gb .- gc))
    b, resid, tot = fitl(d)
    @printf("%s per-l force rms contribution at r = R_N (rms g_N units), residual beyond l<=%d: %.2e (total rms %.2e)\n", nm, lmx, resid / gN_rms, tot / gN_rms)
    Rn = zs.R_N
    for l in 1:lmx
        bl = b[l^2:(l+1)^2-1]    # indices for l: lm_index l^2+1..(l+1)^2 -> shifted by 1
        @printf("   l=%2d  |b_l| R_N^(l-1)·l / rms g = %.2e\n", l, l * norm(bl) * Rn^(l - 1) / gN_rms)
    end
end
