# P8 item 4: analysis of the P4b snapshots (CPU): centre (shrinking sphere), spherical-overdensity mass, density profile and local slope, two-body relaxation (Power et al. 2003) and resolution indicators.
#   julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen analyze_microhalo.jl <workdir>
using ZoomLPT, HDF5, TOML, Printf, Statistics, LinearAlgebra
const ZL = ZoomLPT
include(joinpath(@__DIR__, "common8.jl")); include(joinpath(@__DIR__, "load.jl"))
wd = ARGS[1]; cfg = TOML.parsefile(joinpath(wd, "run.toml")); RL = cfg["R_L"]; R_N = cfg["R_N"]; dxf = cfg["dx_fine"]; hmin = cfg["h_top"] / 2^cfg["amr_levels"]
bg, lt = load_lin(; zstart=1000.0, kmax_ext=1e5)
Ωc = bg.Ωc; ρc_bar = 2.77536627e11 * Ωc        # CDM comoving mean density [Msun/h / (Mpc/h)^3]
tab = ZL.read_table(cfg["table"]); LT = ZL.LawTime(tab.growth)
a0 = cfg["a_start"]
# cosmic time since z_start [1/H0] and in Myr (H0^-1 = 9.778/h Gyr)
function age(a)    # trapezoid in ln a
    la = range(log(a0), log(a), length=2000); f = [exp(l) * 0 + 1 / (exp(l) * lin_E(bg, exp(l))) for l in la]
    return sum(0.5 * (f[i] + f[i+1]) * (la[i+1] - la[i]) for i in 1:length(la)-1)
end
tMyr(a) = age(a) * 9.778e3 / C8.h
function shrink_centre(x, m, r0, nmin)
    c = vec(sum(x .* m'; dims=2)) ./ sum(m); r = r0
    for it in 1:200
        d = vec(sqrt.(sum((x .- c) .^ 2; dims=1))); sel = findall(<(r), d)
        length(sel) < nmin && break
        cn = vec(sum(x[:, sel] .* m[sel]'; dims=2)) ./ sum(m[sel]); c = cn; r *= 0.97
        length(sel) <= nmin && break
    end
    return c
end
function analyze(path)
    h = h5open(path); x = Float64.(read(h["xrel"])); lev = read(h["level"]); V = read(h["V"]); q = Float64.(read(h["qrel"])); a = read(h["a"]); z = read(h["z"]); close(h)
    m = V .* ρc_bar                                              # Msun/h
    fine = lev .== maximum(lev); qn = vec(sqrt.(sum(abs2, q; dims=1)))
    core = findall(fine .& (qn .< RL))
    c0 = vec(mean(x[:, core]; dims=2))
    sel = findall(fine)
    c = shrink_centre(x[:, sel], m[sel], 3RL, 64)
    d = vec(sqrt.(sum((x .- c) .^ 2; dims=1)))
    o = sortperm(d); ds = d[o]; ms = cumsum(m[o])
    # cumulative mean overdensity 1+delta(<r) relative to the comoving CDM mean
    ovd = ms ./ (4π / 3 .* ds .^ 3 .* ρc_bar)
    # outermost radius where 1+delta crosses 200 (from outside in, restricted to r > 2 dx)
    i200 = findlast(i -> ds[i] > 4dxf && ovd[i] >= 200, 1:length(ds))
    r200 = i200 === nothing ? NaN : ds[i200]; M200 = i200 === nothing ? NaN : ms[i200]
    # profile in log bins
    rb = exp.(range(log(2dxf), log(min(8R_N, maximum(ds))), length=40)); rho = zeros(39); N = zeros(Int, 39); rc = zeros(39)
    for k in 1:39
        ii = findall(i -> rb[k] <= ds[i] < rb[k+1], 1:length(ds)); N[k] = length(ii)
        rho[k] = sum(m[o[ii]]) / (4π / 3 * (rb[k+1]^3 - rb[k]^3) * ρc_bar); rc[k] = sqrt(rb[k] * rb[k+1])
    end
    Nenc = [searchsortedlast(ds, r) for r in rc]; Menc = [ms[max(1, n)] for n in Nenc]
    slope = [NaN; [(log(rho[k+1]) - log(rho[k-1])) / (log(rc[k+1]) - log(rc[k-1])) for k in 2:38]; NaN]
    # relaxation: t_relax(r) = N/(8 ln N) t_circ(r), t_circ = 2 pi sqrt(r_phys^3/(G M)); in 1/H0 units G rho_c,phys = 1.5 Omega_c a^-3 -> M/(4pi/3 r^3) physical density
    ρph = 1.5 * Ωc * a^-3 .* (Menc ./ (4π / 3 .* rc .^ 3 .* ρc_bar))      # G rho(<r) in H0^2 units
    tcirc = 2π ./ sqrt.((4π / 3) .* ρph)
    trel = [n > 3 ? n / (8 * log(n)) : 0.0 for n in Nenc] .* tcirc
    t0 = age(a)
    return (; z, a, c, c0, r200, M200, rc, rho, N, Nenc, Menc, slope, trel, t0, tcirc, ovd=ovd[end], ncore=length(core), n=length(V), cshift=norm(c - c0))
end
open(joinpath(wd, "analysis.txt"), "w") do io
    for f in sort(filter(f -> startswith(f, "snap_z") && endswith(f, ".h5"), readdir(wd)); rev=true)
        r = analyze(joinpath(wd, f))
        pr(s...) = (println(s...); println(io, s...))
        pr(@sprintf("== %s: z = %.2f (t - t_start = %.1f Myr); centre shift from the Lagrangian R_L core CoM %.3e h^-1Mpc = %.2f R_L", f, r.z, r.t0 * 9.778e3 / C8.h, r.cshift, r.cshift / RL))
        pr(@sprintf("   SO(200 rho_bar,m): r_200 = %.4e h^-1Mpc (%.2f R_L), M_200 = %.4e Msun/h = %.4e Msun (CDM); N_200 = %.0f particles-equivalent", r.r200, r.r200 / RL, r.M200, r.M200 / C8.h, r.M200 / (cfg["dx_fine"]^3 * ρc_bar)))
        pr("   r/R_L       1+delta(rho/rho_bar)   N_bin   N(<r)    dlnrho/dlnr   t_relax/age   N-converged(Power kappa>=0.6: t_relax>=0.6 age)")
        for k in 1:39
            r.N[k] > 0 || continue
            pr(@sprintf("   %9.4f  %12.4e  %8d %9d  %9.3f   %10.3f   %s", r.rc[k] / RL, r.rho[k], r.N[k], r.Nenc[k], r.slope[k], r.trel[k] / r.t0, r.trel[k] >= 0.6 * r.t0 ? "yes" : "no"))
        end
    end
end
println("wrote ", joinpath(wd, "analysis.txt"))
