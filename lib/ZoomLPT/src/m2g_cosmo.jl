# Faithful port of MUSIC2 cosmology::calculator growth + get_vfact (cosmology_calculator.hh:100-151, 311-349)
# Float64 CPU.  Growth ODE: Cash-Karp RK5 with MUSIC's rk_step_qs (ode_integrate.hh, incl. its retry quirk:
# the trial state is NOT reset on a rejected step), f(a) table -> natural cubic spline in log-log (GSL cspline).
module M2GCosmo
export vfact_music, growth_tables, MusicCosmo, omega_r_music

const C_SI = 299792458.0
# MUSIC's physical_constants.hh (as compiled) and cosmology_parameters.hh:180-192: Omega_r = Omega_gamma (1 + N_ur 7/8 (4/11)^(4/3)); ZeroRadiation = yes -> 0
function omega_r_music(; h, Tcmb=2.7255, N_ur=3.046, zero_radiation=false)
    zero_radiation && return 0.0
    kB = 1.38064852e-23; hbar = 1.054571800e-34; G = 6.6740800e-11; Mpc = 3.0857e22
    sigma = π^2 * kB^4 / 60 / hbar^3 / C_SI^2
    rhoc_h2 = 3e10 / (8π * G) / Mpc / Mpc
    Og = 4 * sigma / C_SI^3 * Tcmb^4 / rhoc_h2 / (h * h)
    return Og + N_ur * Og * 7 / 8 * (4 / 11)^(4 / 3)
end

struct MusicCosmo
    Omega_m::Float64; Omega_r::Float64; Omega_k::Float64; Omega_DE::Float64
    w0::Float64; wa::Float64; H0::Float64; h::Float64
end
# ZeroRadiation=yes (default true in MUSIC), flat: Omega_DE += 1 - Om - ODE - Or (cosmology_parameters.hh:190-202)
function MusicCosmo(; Omega_m, Omega_L, H0, w0=-1.0, wa=0.0, Omega_r=0.0)
    ode = Omega_L + (1.0 - Omega_m - Omega_L - Omega_r)
    MusicCosmo(Omega_m, Omega_r, 0.0, ode, w0, wa, H0, H0 / 100)
end
function H_of_a(c::MusicCosmo, a)
    hh2 = c.Omega_r / a^4 + c.Omega_m / a^3 + c.Omega_k / a^2 +
          c.Omega_DE * a^(-3.0 * (1.0 + c.w0 + c.wa)) * exp(-3.0 * (1.0 - a) * c.wa)
    return c.H0 * sqrt(hh2)
end

function ckrk5(h, t, y, f)
    a2 = 0.20; a3 = 0.30; a4 = 0.60; a5 = 1.0; a6 = 0.8750
    b21 = 0.20; b31 = 3 / 40; b32 = 9 / 40; b41 = 0.30; b42 = -0.90; b43 = 1.20
    b51 = -11 / 54; b52 = 2.50; b53 = -70 / 27; b54 = 35 / 27
    b61 = 1631 / 55296; b62 = 175 / 512; b63 = 575 / 13824; b64 = 44275 / 110592; b65 = 253 / 4096
    c1 = 37 / 378; c3 = 250 / 621; c4 = 125 / 594; c6 = 512 / 1771
    dc1 = c1 - 2825 / 27648; dc3 = c3 - 18575 / 48384; dc4 = c4 - 13525 / 55296; dc5 = -277 / 14336; dc6 = c6 - 0.25
    k1 = h * f(t, y)
    k2 = h * f(t + a2 * h, y + b21 * k1)
    k3 = h * f(t + a3 * h, y + b31 * k1 + b32 * k2)
    k4 = h * f(t + a4 * h, y + b41 * k1 + b42 * k2 + b43 * k3)
    k5 = h * f(t + a5 * h, y + b51 * k1 + b52 * k2 + b53 * k3 + b54 * k4)
    k6 = h * f(t + a6 * h, y + b61 * k1 + b62 * k2 + b63 * k3 + b64 * k4 + b65 * k5)
    ynew = y + c1 * k1 + c3 * k3 + c4 * k4 + c6 * k6
    err = dc1 * k1 + dc3 * k3 + dc4 * k4 + dc5 * k5 + dc6 * k6
    return ynew, err
end

function rk_step_qs(htry, t, y, yscale, f, eps)
    SAFETY = 0.9; PSHRNK = -0.25; PGROW = -0.2; ERRCON = 1.89e-4
    h = htry; ytemp = y
    while true
        ytemp, yerr = ckrk5(h, t, ytemp, f)     # MUSIC: ytemp accumulates across rejected trials
        errmax = maximum(abs.(yerr ./ yscale)) / eps
        if errmax > 1.0
            h *= max(0.1, SAFETY * errmax^PSHRNK)
            t + h == t && error("stepsize underflow")
        else
            hnext = errmax > ERRCON ? h * SAFETY * errmax^PGROW : 5h
            return ytemp, t + h, h, hnext
        end
    end
end

function growth_tables(c::MusicCosmo)
    a0 = 1e-10; D0 = a0
    Dp0 = 2.0 * D0 * H_of_a(c, a0) / C_SI^2
    t = 1.0 / (a0 * H_of_a(c, a0))
    y = [a0, D0, Dp0]
    dt = 1e-9; eps = 1e-10
    rhs = (t, y) -> begin
        a = y[1]; D = y[2]; Dp = y[3]
        [a * a * H_of_a(c, a), Dp, -a * H_of_a(c, a) * Dp + 1.5 * c.Omega_m * c.H0^2 * D / a]
    end
    ta = Float64[]; tD = Float64[]; tf = Float64[]
    while y[1] < 2.0
        yscale = abs.(y) .+ dt .* abs.(rhs(t, y))
        y, t, _, dtn = rk_step_qs(dt, t, y, yscale, rhs, eps)
        push!(ta, y[1]); push!(tD, y[2]); push!(tf, y[3])
        dt = dtn
    end
    for i in eachindex(ta); tf[i] = tf[i] / (ta[i] * H_of_a(c, ta[i]) * tD[i]); end
    return ta, tD, tf
end

# natural cubic spline (GSL gsl_interp_cspline)
struct Spline; x::Vector{Float64}; y::Vector{Float64}; c::Vector{Float64}; end
function Spline(x, y)
    n = length(x); c = zeros(n)
    if n > 2
        m = n - 2
        h = diff(x); dl = zeros(m); dd = zeros(m); du = zeros(m); rhs = zeros(m)
        for i in 1:m
            dd[i] = 2 * (h[i] + h[i+1])
            rhs[i] = 3 * ((y[i+2] - y[i+1]) / h[i+1] - (y[i+1] - y[i]) / h[i])
            i > 1 && (dl[i] = h[i]); i < m && (du[i] = h[i+1])
        end
        # Thomas
        for i in 2:m
            w = dl[i] / dd[i-1]; dd[i] -= w * du[i-1]; rhs[i] -= w * rhs[i-1]
        end
        z = zeros(m); z[m] = rhs[m] / dd[m]
        for i in m-1:-1:1; z[i] = (rhs[i] - du[i] * z[i+1]) / dd[i]; end
        c[2:n-1] .= z
    end
    Spline(collect(x), collect(y), c)
end
function (s::Spline)(xv)
    i = clamp(searchsortedlast(s.x, xv), 1, length(s.x) - 1)
    h = s.x[i+1] - s.x[i]
    b = (s.y[i+1] - s.y[i]) / h - h * (2 * s.c[i] + s.c[i+1]) / 3
    d = (s.c[i+1] - s.c[i]) / (3h)
    dx = xv - s.x[i]
    return s.y[i] + dx * (b + dx * (s.c[i] + dx * d))
end

# vfact = f(a) a H(a)/h, f interpolated log-log (interpolated_function_1d<true,true,false>)
function vfact_music(c::MusicCosmo, zstart)
    ta, tD, tf = growth_tables(c)
    sp = Spline(log.(ta), log.(tf))
    a = 1.0 / (1.0 + zstart)
    f = exp(sp(log(a)))
    return f * a * H_of_a(c, a) / c.h, f
end
end
