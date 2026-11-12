# Flat ΛCDM background, linear growth, KDK drift/kick factors.

"E(a) = H/H0 for flat ΛCDM (no radiation)."
pm_E(a, Ωm) = sqrt(Ωm / a^3 + (1 - Ωm))

# Integrate the growth ODE in ln a for y = (D, dD/dlna):
#   D'' + (2 + dlnE/dlna) D' − (3/2) Ωm(a) D = 0,  dlnE/dlna = −(3/2) Ωm(a),
#   Ωm(a) = Ωm a⁻³/E².   Start in matter domination (D = a, D' = a) at a0.
function _growth_raw(a, Ωm; a0 = 1e-6, nper = 200)
    function rhs(lna, D, Dp)
        aa = exp(lna)
        om = Ωm / aa^3 / pm_E(aa, Ωm)^2
        return Dp, 1.5 * om * D - (2 - 1.5 * om) * Dp
    end
    lna0 = log(a0); L = log(a) - lna0
    n = max(8, ceil(Int, nper * abs(L))); dl = L / n
    D, Dp = a0, a0; l = lna0
    for _ in 1:n
        k1 = rhs(l, D, Dp)
        k2 = rhs(l + dl / 2, D + dl / 2 * k1[1], Dp + dl / 2 * k1[2])
        k3 = rhs(l + dl / 2, D + dl / 2 * k2[1], Dp + dl / 2 * k2[2])
        k4 = rhs(l + dl, D + dl * k3[1], Dp + dl * k3[2])
        D += dl / 6 * (k1[1] + 2k2[1] + 2k3[1] + k4[1])
        Dp += dl / 6 * (k1[2] + 2k2[2] + 2k3[2] + k4[2])
        l += dl
    end
    return D, Dp
end

"""
    growth_D(a; Ωm) -> D(a)   (D(1) = 1);  growth_f(a; Ωm) -> dlnD/dlna.
Flat ΛCDM, by RK4 integration of the growth ODE in ln a from a = 1e-6.
"""
function growth_D(a; Ωm)
    D, _ = _growth_raw(a, Ωm); D1, _ = _growth_raw(1.0, Ωm)
    return D / D1
end
function growth_f(a; Ωm)
    D, Dp = _growth_raw(a, Ωm)
    return Dp / D
end
"dD/da = f D / a (normalised D)."
growth_dDda(a; Ωm) = growth_f(a; Ωm) * growth_D(a; Ωm) / a

# Gauss–Legendre nodes/weights on [-1,1] (Golub–Welsch)
function _gauss_legendre(n)
    β = [i / sqrt(4i^2 - 1) for i in 1:n-1]
    ev = eigen(SymTridiagonal(zeros(n), β))
    return ev.values, 2 .* ev.vectors[1, :] .^ 2
end
const _GLX, _GLW = _gauss_legendre(10)

function _gl_integrate(f, a1, a2)
    c = (a1 + a2) / 2; r = (a2 - a1) / 2
    s = 0.0
    for i in eachindex(_GLX)
        s += _GLW[i] * f(c + r * _GLX[i])
    end
    return r * s
end

"Drift factor ∫ da /(a³E) over [a1,a2] (10-pt Gauss–Legendre)."
drift_factor(a1, a2, Ωm) = _gl_integrate(a -> 1 / (a^3 * pm_E(a, Ωm)), a1, a2)
"Kick factor ∫ da /(a²E) over [a1,a2]."
kick_factor(a1, a2, Ωm) = _gl_integrate(a -> 1 / (a^2 * pm_E(a, Ωm)), a1, a2)

# P7a (ADR-0008) opt-in radiation-aware background: `lin = nothing` (legacy flat ΛCDM, bit-identical) or `lin = (bg = LinBackground, Ω = Ω_source)`.
# KDK coefficients: kick = (3/2) Ω_source ∫da/(a²E), drift = ∫da/(a³E); E from the CLASS table (lincosmo.jl) when `lin` is given.
_kdk_kick(::Nothing, Ωm, a1, a2) = (1.5 * Ωm) * kick_factor(a1, a2, Ωm)
_kdk_kick(lin, Ωm, a1, a2) = (1.5 * lin.Ω) * kick_factor(a1, a2, lin.bg)
_kdk_drift(::Nothing, Ωm, a1, a2) = drift_factor(a1, a2, Ωm)
_kdk_drift(lin, Ωm, a1, a2) = drift_factor(a1, a2, lin.bg)
"`lin` option from a background and a source mode (`:smooth_baryon` | `:all`)."
lin_option(bg, mode::Symbol=:smooth_baryon) = (; bg, Ω = src_omega(bg, mode), mode)
