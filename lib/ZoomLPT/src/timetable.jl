# timetable.jl — tabulation of vector-valued smooth functions of the growth factor D.
# WP-A of ADR-0007.  All tables are over [Dmin, Dmax]; the interpolation variable u is
# either D or ln D (`var = :D | :lnD`).  Values/derivatives are always returned as
# functions of D (d/dD, chain rule applied).

abstract type TimeTable end

@inline _u_of(var::Symbol, D) = var === :D ? D : log(D)
@inline _dudD(var::Symbol, D) = var === :D ? one(D) : inv(D)
function _check_var(var)
    var === :D || var === :lnD || throw(ArgumentError("var must be :D or :lnD, got $var"))
    return var
end

"""
    table_nodes(Dmin, Dmax, N; kind=:cheb, var=:D) -> Vector (ascending D)

D values at which a table of `N` nodes needs its samples: Chebyshev–Gauss–Lobatto points in u
(`kind=:cheb`) or `N` uniformly spaced points in u (`kind=:uniform`).
"""
function table_nodes(Dmin::Real, Dmax::Real, N::Int; kind::Symbol=:cheb, var::Symbol=:D)
    _check_var(var); N >= 2 || throw(ArgumentError("need N ≥ 2"))
    u0 = _u_of(var, Dmin); u1 = _u_of(var, Dmax)
    u = kind === :cheb ? [(u0 + u1) / 2 - (u1 - u0) / 2 * cos(π * k / (N - 1)) for k in 0:N-1] :
        kind === :uniform ? collect(range(u0, u1; length=N)) : throw(ArgumentError("kind"))
    return var === :D ? u : exp.(u)
end

# ---------------------------------------------------------------------------
# Chebyshev
# ---------------------------------------------------------------------------
"""
    ChebTable(Y, Dmin, Dmax; var=:D)
    ChebTable(f, Dmin, Dmax, N; var=:D)

Chebyshev interpolant (degree N-1) through samples at Chebyshev–Gauss–Lobatto nodes in u.
`Y` is `ncomp × N` with column k the sample at `table_nodes(Dmin,Dmax,N;kind=:cheb,var)[k]`
(ascending D); `f(D)` returns a vector. Evaluate with `tbl(D)`, `eval!(out, tbl, D)`,
`deriv!(out, tbl, D)` (d/dD).
"""
struct ChebTable <: TimeTable
    var::Symbol
    Dmin::Float64
    Dmax::Float64
    N::Int
    ncomp::Int
    cT::Matrix{Float64}    # N × ncomp  Chebyshev coefficients in t ∈ [-1,1]
    dT::Matrix{Float64}    # N × ncomp  coefficients of dp/dt
end

function ChebTable(Y::AbstractMatrix, Dmin::Real, Dmax::Real; var::Symbol=:D)
    _check_var(var)
    nc, N = size(Y)
    N >= 2 || throw(ArgumentError("need N ≥ 2"))
    # ascending-u node k (0-based) has t = -cos(πk/(N-1)) = cos(π(N-1-k)/(N-1))
    cT = zeros(N, nc)
    for j in 0:N-1
        for c in 1:nc
            s = 0.0
            for k in 0:N-1
                w = (k == 0 || k == N - 1) ? 0.5 : 1.0
                s += w * Y[c, N - k] * cos(π * j * k / (N - 1))   # y at descending-index k ↔ ascending col N-k
            end
            cT[j+1, c] = 2s / (N - 1) * ((j == 0 || j == N - 1) ? 0.5 : 1.0)
        end
    end
    dT = zeros(N, nc)
    for c in 1:nc
        for k in N-1:-1:1       # d_{k-1} = d_{k+1} + 2k c_k  (coefficient indices 0-based)
            dkp1 = k + 1 <= N - 1 ? dT[k+2, c] : 0.0
            dT[k, c] = dkp1 + 2k * cT[k+1, c]
        end
        dT[1, c] *= 0.5
    end
    return ChebTable(var, Float64(Dmin), Float64(Dmax), N, nc, cT, dT)
end

function ChebTable(f, Dmin::Real, Dmax::Real, N::Int; var::Symbol=:D)
    nodes = table_nodes(Dmin, Dmax, N; kind=:cheb, var)
    y1 = f(nodes[1]); Y = zeros(length(y1), N); Y[:, 1] = y1
    for k in 2:N
        Y[:, k] = f(nodes[k])
    end
    return ChebTable(Y, Dmin, Dmax; var)
end

ncomp(t::TimeTable) = t.ncomp

function _check_D(t::TimeTable, D)
    tol = 1e-12 * (t.Dmax - t.Dmin)
    (D >= t.Dmin - tol && D <= t.Dmax + tol) ||
        throw(DomainError(D, "D outside table range [$(t.Dmin), $(t.Dmax)]"))
end

@inline function _clenshaw(c::AbstractMatrix, col::Int, t::Float64, N::Int)
    b1 = 0.0; b2 = 0.0
    @inbounds for k in N:-1:2
        b1, b2 = c[k, col] + 2t * b1 - b2, b1
    end
    return @inbounds c[1, col] + t * b1 - b2
end

function _t_of(t::ChebTable, D)
    u0 = _u_of(t.var, t.Dmin); u1 = _u_of(t.var, t.Dmax)
    u = _u_of(t.var, D)
    return clamp((2u - (u0 + u1)) / (u1 - u0), -1.0, 1.0), 2 / (u1 - u0) * _dudD(t.var, D)
end

function eval!(out::AbstractVector, t::ChebTable, D::Real)
    _check_D(t, D); τ, _ = _t_of(t, D)
    for c in 1:t.ncomp
        out[c] = _clenshaw(t.cT, c, τ, t.N)
    end
    return out
end
function deriv!(out::AbstractVector, t::ChebTable, D::Real)
    _check_D(t, D); τ, dτdD = _t_of(t, D)
    for c in 1:t.ncomp
        out[c] = dτdD * _clenshaw(t.dT, c, τ, t.N - 1)
    end
    return out
end

# ---------------------------------------------------------------------------
# Cubic spline, uniform in u
# ---------------------------------------------------------------------------
"""
    CubicTable(Y, Dmin, Dmax; var=:D, bc=:notaknot)
    CubicTable(f, Dmin, Dmax, N; var=:D, bc=:notaknot)

Cubic-spline interpolant (`bc = :natural | :notaknot`) through `N` samples uniform in u
(`table_nodes(...; kind=:uniform)`); same evaluation interface as `ChebTable`.
"""
struct CubicTable <: TimeTable
    var::Symbol
    bc::Symbol
    Dmin::Float64
    Dmax::Float64
    N::Int
    ncomp::Int
    h::Float64             # spacing in u
    y::Matrix{Float64}     # N × ncomp
    M::Matrix{Float64}     # N × ncomp second derivatives wrt u
end

function CubicTable(Y::AbstractMatrix, Dmin::Real, Dmax::Real; var::Symbol=:D, bc::Symbol=:notaknot)
    _check_var(var); bc in (:natural, :notaknot) || throw(ArgumentError("bc"))
    nc, N = size(Y); N >= 4 || throw(ArgumentError("need N ≥ 4"))
    u0 = _u_of(var, Dmin); u1 = _u_of(var, Dmax); h = (u1 - u0) / (N - 1)
    A = zeros(N, N); rhs = zeros(N, nc)
    for i in 2:N-1
        A[i, i-1] = 1; A[i, i] = 4; A[i, i+1] = 1
        for c in 1:nc
            rhs[i, c] = 6 * (Y[c, i-1] - 2Y[c, i] + Y[c, i+1]) / h^2
        end
    end
    if bc === :natural
        A[1, 1] = 1; A[N, N] = 1
    else
        A[1, 1] = 1; A[1, 2] = -2; A[1, 3] = 1
        A[N, N-2] = 1; A[N, N-1] = -2; A[N, N] = 1
    end
    M = A \ rhs
    return CubicTable(var, bc, Float64(Dmin), Float64(Dmax), N, nc, h, collect(Y'), M)
end

function CubicTable(f, Dmin::Real, Dmax::Real, N::Int; var::Symbol=:D, bc::Symbol=:notaknot)
    nodes = table_nodes(Dmin, Dmax, N; kind=:uniform, var)
    y1 = f(nodes[1]); Y = zeros(length(y1), N); Y[:, 1] = y1
    for k in 2:N
        Y[:, k] = f(nodes[k])
    end
    return CubicTable(Y, Dmin, Dmax; var, bc)
end

function _cubic_seg(t::CubicTable, D)
    u0 = _u_of(t.var, t.Dmin); u = _u_of(t.var, D)
    s = (u - u0) / t.h
    i = clamp(floor(Int, s) + 1, 1, t.N - 1)
    return i, (s - (i - 1))      # segment index, fractional position in [0,1]
end

function eval!(out::AbstractVector, t::CubicTable, D::Real)
    _check_D(t, D); i, x = _cubic_seg(t, D); h2 = t.h^2 / 6
    A = 1 - x; B = x
    for c in 1:t.ncomp
        out[c] = A * t.y[i, c] + B * t.y[i+1, c] +
                 ((A^3 - A) * t.M[i, c] + (B^3 - B) * t.M[i+1, c]) * h2
    end
    return out
end
function deriv!(out::AbstractVector, t::CubicTable, D::Real)
    _check_D(t, D); i, x = _cubic_seg(t, D); h = t.h
    A = 1 - x; B = x; dudD = _dudD(t.var, D)
    for c in 1:t.ncomp
        du = (t.y[i+1, c] - t.y[i, c]) / h - (3A^2 - 1) / 6 * h * t.M[i, c] + (3B^2 - 1) / 6 * h * t.M[i+1, c]
        out[c] = du * dudD
    end
    return out
end

(t::TimeTable)(D::Real) = eval!(zeros(t.ncomp), t, D)
"""
    value_and_deriv(tbl, D) -> (f, df/dD)
"""
value_and_deriv(t::TimeTable, D::Real) = (eval!(zeros(t.ncomp), t, D), deriv!(zeros(t.ncomp), t, D))

# ---------------------------------------------------------------------------
# Test problem: multipoles of an LPT-moving shell (used by tests and the T0 report)
# ---------------------------------------------------------------------------
"""
    LPTShellProblem(; RS=1.0, n=20000, nmodes=50, seed=1, disp1=0.3, ratio2=0.3, lmin_wave=3, lmax_wave=10)

Elements uniformly distributed (equal volume weight) in the Lagrangian shell RS ≤ |q| < 3RS,
moving as x(D) = q + D ψ1(q) + D² ψ2(q); ψ1, ψ2 are sums of `nmodes` random long-wavelength
(wavelength in [lmin_wave, lmax_wave]·RS) plane waves, ψ1 curl-free, normalised so that
max|ψ1| over the elements = `disp1`·RS and max|ψ2| = `ratio2`·max|ψ1|.
"""
struct LPTShellProblem
    RS::Float64
    q::Matrix{Float64}
    V::Vector{Float64}
    psi1::Matrix{Float64}
    psi2::Matrix{Float64}
end

function LPTShellProblem(; RS::Real=1.0, n::Int=20000, nmodes::Int=50, seed::Int=1,
                         disp1::Real=0.3, ratio2::Real=0.3, wave_min::Real=3.0, wave_max::Real=10.0)
    rng = MersenneTwister(seed)
    # uniform in shell RS..3RS
    q = zeros(3, n)
    for j in 1:n
        r = RS * cbrt(1 + 26 * rand(rng))
        c = 2rand(rng) - 1; φ = 2π * rand(rng); s = sqrt(1 - c^2)
        q[:, j] = [r * s * cos(φ), r * s * sin(φ), r * c]
    end
    V = fill(4π / 3 * 26 * RS^3 / n, n)
    function field(seed_off)
        rg = MersenneTwister(seed + seed_off)
        P = zeros(3, n)
        for _ in 1:nmodes
            k = randn(rg, 3); k ./= norm(k)
            lam = RS * (wave_min + (wave_max - wave_min) * rand(rg))
            kv = 2π / lam .* k
            ph = 2π * rand(rg); A = lam * randn(rg)
            e = seed_off == 1 ? k : normalize(randn(rg, 3))
            for j in 1:n
                P[:, j] .+= A .* e .* sin(kv[1] * q[1, j] + kv[2] * q[2, j] + kv[3] * q[3, j] + ph)
            end
        end
        return P
    end
    p1 = field(1); p2 = field(2)
    p1 .*= disp1 * RS / maximum(norm.(eachcol(p1)))
    p2 .*= ratio2 * disp1 * RS / maximum(norm.(eachcol(p2)))
    return LPTShellProblem(Float64(RS), q, V, p1, p2)
end

"Positions x(D) = q + Dψ1 + D²ψ2 (3×n)."
lpt_positions(p::LPTShellProblem, D::Real) = p.q .+ D .* p.psi1 .+ D^2 .* p.psi2

"Interior multipole coefficients (length (lmax+1)^2) of the shell at growth factor D."
lpt_shell_alm(p::LPTShellProblem, D::Real; lmax::Int) =
    interior_coeffs(lpt_positions(p, D), p.V; lmax)
