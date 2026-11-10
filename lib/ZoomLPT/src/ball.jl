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
