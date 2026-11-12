# P7a task 2: PM plane-wave growth z_start -> 30 vs CLASS.  Criterion (fixed before the runs): max_a |g_PM/g_CLASS - 1| <= 1e-3 for the SMOOTH-BAYON mode at
# k in {1e3 (reported), 3e3, 1e4}; the all-clustering mode is checked against its own exact linear ODE (<= 1e-3) and, informationally, against CLASS δ_m.
include(joinpath(@__DIR__, "load.jl"))
using ZoomLPT: PMSim, step!, growth_ode, lin_option
zstart = parse(Float64, get(ENV, "ZSTART", "1000"))
bg, lt = load_lin(; zstart)
a0 = 1 / (1 + zstart); z_end = 30.0; a1 = 1 / (1 + z_end)
function run_pm(k, sp, mode; Nx=128, nsteps=400, operator=:cic_fd4, A=1e-6)
    L = 2π / k; h = L / Nx; Ny = 8
    q = zeros(3, Nx * Ny * Ny); e = 0
    for kk in 1:Ny, j in 1:Ny, i in 1:Nx; e += 1; q[:, e] .= ((i - .5) * h, (j - .5) * h, (kk - .5) * h); end
    f0 = lin_dlnT(lt, sp, k, a0); E0 = lin_E(bg, a0)
    ψ = -(A / k) .* sin.(k .* q[1, :])
    x = copy(q); x[1, :] .+= ψ
    p = zeros(3, size(q, 2)); p[1, :] = a0^2 * E0 * f0 .* ψ
    sim = PMSim(; mode=:periodic, N=(Nx, Ny, Ny), h, Ωm=0.3, x, p, V=fill(h^3, size(q, 2)), a=a0, operator, lin=lin_option(bg, mode))
    amp(s) = begin d = s.x[1, :] .- q[1, :]; d .-= L .* round.(d ./ L); -2 * sum(d .* sin.(k .* q[1, :])) / length(d) end
    lna = range(log(a0), log(a1); length=nsteps + 1)
    outs = Float64[]; as = Float64[]; A0 = amp(sim)
    for j in 2:length(lna); step!(sim, exp(lna[j])); push!(as, exp(lna[j])); push!(outs, amp(sim) / A0); end
    return as, outs
end
function ode_ref(k, sp, mode, as)
    Ω = src_omega(bg, mode)
    d0 = lin_T(lt, sp, k, a0); dd0 = lin_dlnT(lt, sp, k, a0) * d0
    lnas = [log(a0); log.(as)]
    y1, _ = growth_ode(bg, Ω, lnas, d0, dd0)
    return y1[2:end] ./ d0
end
class_g(k, sp, as) = [lin_T(lt, sp, k, a) / lin_T(lt, sp, k, a0) for a in as]
function report(label, k, sp, mode; kw...)
    as, g = run_pm(k, sp, mode; kw...)
    gc = class_g(k, sp, as); go = ode_ref(k, sp, mode, as)
    zs = 1 ./ as .- 1
    m(a, b) = maximum(abs.(a ./ b .- 1))
    iz(z) = argmin(abs.(zs .- z))
    @printf("%-30s k=%-8g  PM/CLASS max %.2e  (z=100: %+.2e, z=30: %+.2e) | PM/ODE max %.2e | ODE/CLASS max %.2e (z=30: %+.2e)\n", label, k, m(g, gc),
            g[iz(100)] / gc[iz(100)] - 1, g[end] / gc[end] - 1, m(g, go), m(go, gc), go[end] / gc[end] - 1)
end
println("# zstart=$zstart")
for k in (1e3, 3e3, 1e4)
    report("smooth-baryon cic_fd4 N128", k, :c, :smooth_baryon)
end
report("smooth-baryon cic_fd4 N256", 1e4, :c, :smooth_baryon; Nx=256)
report("smooth-baryon steps=800", 1e4, :c, :smooth_baryon; nsteps=800)
report("smooth-baryon pcs_spectral", 1e4, :c, :smooth_baryon; operator=:pcs_spectral)
for k in (0.5, 5.0, 50.0)
    report("all-clustering(:m) cic_fd4", k, :m, :all)
end
