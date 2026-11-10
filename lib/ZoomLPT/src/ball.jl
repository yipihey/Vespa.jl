# ball.jl — analytic field of the uniform "hole" ball (δ = -1), frame helpers.
# WP-A of ADR-0007.
#
# Background bookkeeping (ADR "Conventions"): Φ̂ = Φ̂_iso[N∪S elements] + Φ̂_ball(R_S, x_c) + Φ̂_F.
# Φ̂_ball is the reduced potential (∇²Φ̂ = δ) of a uniform ball of density contrast δ = -1 and
# radius R centred on c, with Φ̂ → 0 at infinity:
#     r ≤ R :  Φ̂ = R²/2 - r²/6          g = -∇Φ̂ = +(x-c)/3      (outward: the hole repels)
#     r ≥ R :  Φ̂ = R³/(3r) = V/(4πr)     g = +R³ (x-c)/(3 r³)   (outward)
# where V = 4πR³/3.  Check: ∇²(-r²/6) = -1; both Φ̂ and ∇Φ̂ = -r/3 are continuous at r = R.
# (Mass elements of δ=+1 inside the same ball cancel it exactly: -V/(4πr) + V/(4πr) = 0.)

"Potential of the δ=-1 ball of radius `R` centred at `c`, at point `x`."
function ball_potential(x::AbstractVector, R::Real; c=(0.0, 0.0, 0.0))
    dx = x[1] - c[1]; dy = x[2] - c[2]; dz = x[3] - c[3]
    r2 = dx * dx + dy * dy + dz * dz
    return r2 <= R * R ? R^2 / 2 - r2 / 6 : R^3 / (3 * sqrt(r2))
end

"Reduced acceleration g = -∇Φ̂ of the δ=-1 ball (NTuple{3})."
function ball_accel(x::AbstractVector, R::Real; c=(0.0, 0.0, 0.0))
    dx = x[1] - c[1]; dy = x[2] - c[2]; dz = x[3] - c[3]
    r2 = dx * dx + dy * dy + dz * dz
    f = r2 <= R * R ? 1 / 3 : R^3 / (3 * r2 * sqrt(r2))
    return (f * dx, f * dy, f * dz)
end

ball_potential(X::AbstractMatrix, R::Real; c=(0.0, 0.0, 0.0)) =
    [ball_potential(view(X, :, j), R; c) for j in axes(X, 2)]
function ball_accel(X::AbstractMatrix, R::Real; c=(0.0, 0.0, 0.0))
    out = zeros(3, size(X, 2))
    for j in axes(X, 2)
        out[:, j] .= ball_accel(view(X, :, j), R; c)
    end
    return out
end

# self-contained Gauss–Legendre (Golub–Welsch) so ball.jl does not depend on pm_cosmo.jl
function _bgl(n)
    ev = eigen(SymTridiagonal(zeros(n), [i / sqrt(4i^2 - 1) for i in 1:n-1]))
    return ev.values, 2 .* ev.vectors[1, :] .^ 2
end
const _BGL10 = _bgl(10)
const _BGL16 = _bgl(16)
function _bint(f, a1, a2, xw)
    x, w = xw
    cc = (a1 + a2) / 2; rr = (a2 - a1) / 2
    s = 0.0
    for i in eachindex(x); s += w[i] * f(cc + rr * x[i]); end
    return rr * s
end

# ---- smooth Lagrangian taper (zone-S/zone-F interface) ----
"C² smootherstep S(x) = 6x⁵ − 15x⁴ + 10x³ on [0,1] (0 below, 1 above)."
_smootherstep(x) = x <= 0 ? 0.0 : x >= 1 ? 1.0 : x^3 * (x * (6x - 15) + 10)

"""
    taper_weight(s; R, t) -> w

C²-smooth radial step: 1 for s ≤ R − t/2, 0 for s ≥ R + t/2, `1 − smootherstep` in between
(zone-S/N weight). The zone-F weight is the complement `1 − taper_weight`. `t = 0` is the sharp step.
"""
taper_weight(s::Real; R::Real, t::Real) =
    t <= 0 ? (s < R ? 1.0 : 0.0) : 1.0 - _smootherstep((s - (R - t / 2)) / t)

"""
    TaperProfile(R, t)

Spherically symmetric density contrast δ(r) = −taper_weight(r; R, t) (the hole that cancels
taper-weighted elements).  With M(r) = 4π∫₀ʳ δ r'² dr':  Φ̂'(r) = M/(4πr²),  g = −Φ̂' r̂,
Φ̂ → 0 at ∞.  Inside r_l = R−t/2:  Φ̂' = −r/3.  In the taper the integral ∫ w r² dr is a degree-7
polynomial, done *exactly* by 10-point Gauss–Legendre; outside r_u = R+t/2 Φ̂ = Q/r, Q = Mtot/(−4π).
The potential in the taper is a 1-D quadrature (composite 4×16-pt Gauss–Legendre, ≪1e-12 relative).
`t = 0` reduces to the sharp ball (`ball_potential`/`ball_accel`).
"""
struct TaperProfile
    R::Float64
    t::Float64
    rl::Float64
    ru::Float64
    Q::Float64        # = rl³/3 + ∫_{rl}^{ru} w r² dr   (Φ̂ = Q/r outside)
    Φu::Float64       # Φ̂(ru)
end
function TaperProfile(R::Real, t::Real)
    rl = R - t / 2; ru = R + t / 2
    if t <= 0
        return TaperProfile(R, 0.0, R, R, R^3 / 3, R^2 / 3 + 0.0 * R)
    end
    Q = rl^3 / 3 + _taper_I(R, t, ru)
    return TaperProfile(R, t, rl, ru, Q, Q / ru)
end
# I(s) = ∫_{rl}^{s} w(r) r² dr, exact (degree-7 integrand, 10-pt GL)
_taper_I(R, t, s) = s <= R - t / 2 ? 0.0 :
    _bint(r -> taper_weight(r; R, t) * r^2, R - t / 2, min(s, R + t / 2), _BGL10)

# Φ̂'(r) = −(rl³/3 + I(r))/r² for r>rl (t>0); −r/3 inside
function _dphi(p::TaperProfile, r)
    p.t <= 0 && return r < p.R ? -r / 3 : -p.R^3 / (3 * r^2)
    r <= p.rl && return -r / 3
    return -(p.rl^3 / 3 + _taper_I(p.R, p.t, r)) / r^2
end

"Potential of the taper profile at distance r from its centre."
function profile_potential(p::TaperProfile, r::Real)
    if p.t <= 0
        return r <= p.R ? p.R^2 / 2 - r^2 / 6 : p.R^3 / (3r)
    end
    r >= p.ru && return p.Q / r
    # Φ̂(r) = Φ̂(ru) + ∫_r^{ru} (−Φ̂') ds   (Φ̂' < 0)
    ra = min(r, p.rl)
    s = 0.0
    if r < p.rl
        s += (p.rl^2 - r^2) / 6            # ∫_r^{rl} s/3 ds
    end
    lo = max(r, p.rl); n = 4; dd = (p.ru - lo) / n
    for i in 0:n-1
        s += _bint(q -> -_dphi(p, q), lo + i * dd, lo + (i + 1) * dd, _BGL16)
    end
    return p.Φu + s
end
profile_potential(p::TaperProfile, x::AbstractVector; c=(0.0, 0.0, 0.0)) =
    profile_potential(p, sqrt((x[1] - c[1])^2 + (x[2] - c[2])^2 + (x[3] - c[3])^2))

"Reduced acceleration g = −∇Φ̂ of the taper profile (NTuple{3}); outward for the hole."
function profile_accel(p::TaperProfile, x::AbstractVector; c=(0.0, 0.0, 0.0))
    dx = x[1] - c[1]; dy = x[2] - c[2]; dz = x[3] - c[3]
    r = sqrt(dx * dx + dy * dy + dz * dz)
    r == 0 && return (0.0, 0.0, 0.0)
    f = -_dphi(p, r) / r
    return (f * dx, f * dy, f * dz)
end


"""
    lattice_ball(R, h) -> (X, V)

Cubic lattice points `h·(i,j,k)` with |q| < R (3×N matrix), each of volume `h^3`.
"""
function lattice_ball(R::Real, h::Real)
    nmax = floor(Int, R / h)
    pts = Float64[]
    for k in -nmax:nmax, j in -nmax:nmax, i in -nmax:nmax
        q2 = (i * h)^2 + (j * h)^2 + (k * h)^2
        q2 < R * R && append!(pts, (i * h, j * h, k * h))
    end
    X = reshape(pts, 3, :)
    return X, fill(Float64(h)^3, size(X, 2))
end

# ---- frame helpers (ADR "Frame": x' = x - x_c) ----
"x' = x - xc for a 3-vector or 3×n matrix."
to_frame(x::AbstractVector, xc::AbstractVector) = x .- xc
to_frame(X::AbstractMatrix, xc::AbstractVector) = X .- xc
"x = x' + xc."
from_frame(xp::AbstractVector, xc::AbstractVector) = xp .+ xc
from_frame(Xp::AbstractMatrix, xc::AbstractVector) = Xp .+ xc
