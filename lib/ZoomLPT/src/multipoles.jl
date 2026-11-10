# multipoles.jl — real solid harmonics (Racah normalisation), interior/exterior
# multipole expansions of 1/|x-x'| potentials, sphere projection.  WP-A of ADR-0007.
#
# ---------------------------------------------------------------------------
# Conventions
# ---------------------------------------------------------------------------
# Flat index  i = l^2 + l + m + 1,  m = -l..l  (`lm_index(l, m)`).  Coordinates are
# relative to the expansion centre.  With real spherical harmonics Y_lm
# (orthonormal on the sphere; m>0 ~ cos(mφ), m<0 ~ sin(|m|φ)):
#
#   R_lm(x) = sqrt(4π/(2l+1)) r^l     Y_lm(x̂)      regular   (∝ r^l)
#   I_lm(x) = sqrt(4π/(2l+1)) r^-(l+1) Y_lm(x̂)      irregular (∝ r^-(l+1))
#
# i.e. Racah / Schmidt semi-normalisation:  R_l0 = r^l P_l(cosθ),
# R_lm = sqrt(2 (l-m)!/(l+m)!) r^l P_l^m(cosθ) {cos mφ | sin |m|φ} (no Condon-Shortley phase),
# R_00 = 1, R_1,-1 = y, R_1,0 = z, R_1,1 = x.
#
# Addition theorem (all m = -l..l of the REAL basis, each exactly once, so the weight
# of every term is 1 — the factor 2 for m≠0 only appears if one sums m ≥ 0 only):
#
#   1/|x - x'| = Σ_{l=0}^∞ Σ_{m=-l}^{l} R_lm(x) I_lm(x')      for |x| < |x'|.
#
# (Equivalently = Σ_l (4π/(2l+1)) r^l/r'^(l+1) Σ_m Y_lm(x̂)Y_lm(x̂') = Σ_l r^l/r'^(l+1) P_l(cosγ).)
#
# Potential convention (ADR-0007): ∇²Φ̂ = δ, element j with volume weight V_j at x_j gives
# Φ̂_j(x) = -V_j / (4π|x-x_j|).  Hence
#   interior:  Φ̂(x) = Σ_i a_i R_i(x),  a_lm = -(1/4π) Σ_j V_j I_lm(x_j)   (|x| < min|x_j|)
#   exterior:  Φ̂(x) = Σ_i b_i I_i(x),  b_lm = -(1/4π) Σ_j V_j R_lm(x_j)   (|x| > max|x_j|)
# Acceleration (reduced) g = -∇Φ̂.
#
# Numerics: three-term recurrences in l at fixed m (Schmidt-normalised, no factorials);
# gradients through the exact identities
#   ∂z R_lm = sqrt((l+m)(l-m)) R_{l-1,m},  (∂x ± i∂y) on the complex pair (C_lm + i S_lm)
# and the analogous raising relations for I_lm (see the code); tested against finite
# differences.  r^l is not rescaled: for l_max ≳ 100 use lengths in units of the
# expansion radius to stay inside the floating-point range.

@inline lm_index(l::Integer, m::Integer) = l * l + l + m + 1
@inline nlm(lmax::Integer) = (lmax + 1)^2
@inline lmax_of(a::AbstractVector) = (n = isqrt(length(a)); n * n == length(a) ||
    throw(ArgumentError("coefficient length $(length(a)) is not (lmax+1)^2")); n - 1)

# ---------------------------------------------------------------------------
# recurrence tables (cached per lmax)
# ---------------------------------------------------------------------------
struct HarmTable
    lmax::Int
    ca::Vector{Float64}   # at lm_index(l,m), m ≥ 0:  (2l-1)/sqrt((l+m)(l-m))
    cb::Vector{Float64}   #                           sqrt((l+m-1)(l-m-1))/sqrt((l+m)(l-m))
    fm::Vector{Float64}   # [m+1]: sqrt((2m-1)/(2m))  (m ≥ 1)
    km::Vector{Float64}   # [m+1]: sqrt(2m+1)
end

function HarmTable(lmax::Int)
    n = nlm(lmax)
    ca = zeros(n); cb = zeros(n)
    for l in 2:lmax, m in 0:l-2
        d = sqrt(float((l + m) * (l - m)))
        ca[lm_index(l, m)] = (2l - 1) / d
        cb[lm_index(l, m)] = sqrt(float((l + m - 1) * (l - m - 1))) / d
    end
    fm = [m == 0 ? 0.0 : sqrt((2m - 1) / (2m)) for m in 0:lmax]
    km = [sqrt(2m + 1.0) for m in 0:lmax]
    HarmTable(lmax, ca, cb, fm, km)
end

const _TAB_CACHE = Dict{Int,HarmTable}()
const _TAB_LOCK = ReentrantLock()
harm_table(lmax::Int) = lock(() -> get!(() -> HarmTable(lmax), _TAB_CACHE, lmax), _TAB_LOCK)

# ---------------------------------------------------------------------------
# harmonics
# ---------------------------------------------------------------------------
"""
    regular_harmonics!(R, x, y, z, lmax)

Fill `R[l^2+l+m+1] = R_lm(x,y,z)` for `l ≤ lmax` (see file header for normalisation).
`R` must have length ≥ (lmax+1)^2.
"""
function regular_harmonics!(R::AbstractVector{Float64}, x::Real, y::Real, z::Real, lmax::Int,
                            tab::HarmTable=harm_table(lmax))
    r2 = x * x + y * y + z * z
    @inbounds begin
        R[1] = 1.0
        for m in 0:lmax
            if m > 0
                f = tab.fm[m+1]
                c0 = R[lm_index(m - 1, m - 1)]
                s0 = m > 1 ? R[lm_index(m - 1, -(m - 1))] : 0.0
                R[lm_index(m, m)] = f * (x * c0 - y * s0)
                R[lm_index(m, -m)] = f * (x * s0 + y * c0)
            end
            if m < lmax
                k = tab.km[m+1]
                R[lm_index(m + 1, m)] = k * z * R[lm_index(m, m)]
                m > 0 && (R[lm_index(m + 1, -m)] = k * z * R[lm_index(m, -m)])
            end
            for l in m+2:lmax
                i = lm_index(l, m); ca = tab.ca[i]; cb = tab.cb[i]
                R[i] = ca * z * R[lm_index(l - 1, m)] - cb * r2 * R[lm_index(l - 2, m)]
                if m > 0
                    j = lm_index(l, -m)
                    R[j] = ca * z * R[lm_index(l - 1, -m)] - cb * r2 * R[lm_index(l - 2, -m)]
                end
            end
        end
        s2 = sqrt(2.0)
        for l in 1:lmax, m in 1:l
            R[lm_index(l, m)] *= s2
            R[lm_index(l, -m)] *= s2
        end
    end
    return R
end

"""
    irregular_harmonics!(I, x, y, z, lmax)

Fill `I[l^2+l+m+1] = I_lm(x,y,z)` (∝ r^-(l+1)); requires `r > 0`.
"""
function irregular_harmonics!(I::AbstractVector{Float64}, x::Real, y::Real, z::Real, lmax::Int,
                              tab::HarmTable=harm_table(lmax))
    r2 = x * x + y * y + z * z
    s = 1 / r2
    @inbounds begin
        I[1] = sqrt(s)
        for m in 0:lmax
            if m > 0
                f = tab.fm[m+1] * s
                c0 = I[lm_index(m - 1, m - 1)]
                s0 = m > 1 ? I[lm_index(m - 1, -(m - 1))] : 0.0
                I[lm_index(m, m)] = f * (x * c0 - y * s0)
                I[lm_index(m, -m)] = f * (x * s0 + y * c0)
            end
            if m < lmax
                k = tab.km[m+1] * s
                I[lm_index(m + 1, m)] = k * z * I[lm_index(m, m)]
                m > 0 && (I[lm_index(m + 1, -m)] = k * z * I[lm_index(m, -m)])
            end
            for l in m+2:lmax
                i = lm_index(l, m); ca = tab.ca[i] * s; cb = tab.cb[i] * s
                I[i] = ca * z * I[lm_index(l - 1, m)] - cb * I[lm_index(l - 2, m)]
                if m > 0
                    j = lm_index(l, -m)
                    I[j] = ca * z * I[lm_index(l - 1, -m)] - cb * I[lm_index(l - 2, -m)]
                end
            end
        end
        s2 = sqrt(2.0)
        for l in 1:lmax, m in 1:l
            I[lm_index(l, m)] *= s2
            I[lm_index(l, -m)] *= s2
        end
    end
    return I
end

# complex pair G_lm = C_lm + i S_lm (unit Schmidt normalisation) from a scaled real array
@inline function _G(A, l, m)
    m == 0 && return complex(A[lm_index(l, 0)], 0.0)
    return complex(A[lm_index(l, m)], A[lm_index(l, -m)]) * (1 / sqrt(2.0))
end

"""
    regular_harmonics_grad!(R, gx, gy, gz, x, y, z, lmax)

`R_lm` and its Cartesian gradient (`gx[i] = ∂x R_i`, …), `l ≤ lmax`, all of length ≥ (lmax+1)^2.
Uses ∂z R_lm = sqrt((l+m)(l-m)) R_{l-1,m} and, for G = C+iS,
(∂x+i∂y)G_lm = -sqrt((l-m)(l-m-1)) G_{l-1,m+1}, (∂x-i∂y)G_lm = sqrt((l+m)(l+m-1)) G_{l-1,m-1}.
"""
function regular_harmonics_grad!(R, gx, gy, gz, x::Real, y::Real, z::Real, lmax::Int,
                                 tab::HarmTable=harm_table(lmax))
    regular_harmonics!(R, x, y, z, lmax, tab)
    gx[1] = 0.0; gy[1] = 0.0; gz[1] = 0.0
    s2 = sqrt(2.0)
    @inbounds for l in 1:lmax, m in 0:l
        κ = m < l ? sqrt(float((l + m) * (l - m))) : 0.0
        Gp = m + 1 <= l - 1 ? -sqrt(float((l - m) * (l - m - 1))) * _G(R, l - 1, m + 1) : 0.0im
        if m == 0
            i = lm_index(l, 0)
            gx[i] = real(Gp); gy[i] = imag(Gp); gz[i] = κ * R[lm_index(l - 1, 0)]
        else
            Gm = sqrt(float((l + m) * (l + m - 1))) * _G(R, l - 1, m - 1)
            dx = (Gp + Gm) / 2
            dy = (Gp - Gm) / (2im)
            ip = lm_index(l, m); im_ = lm_index(l, -m)
            gx[ip] = s2 * real(dx); gx[im_] = s2 * imag(dx)
            gy[ip] = s2 * real(dy); gy[im_] = s2 * imag(dy)
            if m < l
                gz[ip] = κ * R[lm_index(l - 1, m)]; gz[im_] = κ * R[lm_index(l - 1, -m)]
            else
                gz[ip] = 0.0; gz[im_] = 0.0
            end
        end
    end
    return R
end

"""
    irregular_harmonics_grad!(I, gx, gy, gz, x, y, z, lmax; buf)

`I_lm` and gradient for l ≤ lmax. Needs a scratch `buf` of length (lmax+2)^2 (allocated
if not given). ∂z I_lm = -sqrt((l+1+m)(l+1-m)) I_{l+1,m};
(∂x+i∂y)G_lm = -sqrt((l+m+1)(l+m+2)) G_{l+1,m+1}; (∂x-i∂y)G_lm = sqrt((l-m+1)(l-m+2)) G_{l+1,m-1}.
"""
function irregular_harmonics_grad!(I, gx, gy, gz, x::Real, y::Real, z::Real, lmax::Int;
                                   buf::AbstractVector{Float64}=zeros(nlm(lmax + 1)))
    irregular_harmonics!(buf, x, y, z, lmax + 1)
    s2 = sqrt(2.0)
    @inbounds for l in 0:lmax, m in 0:l
        κ = -sqrt(float((l + 1 + m) * (l + 1 - m)))
        Gp = -sqrt(float((l + m + 1) * (l + m + 2))) * _G(buf, l + 1, m + 1)
        if m == 0
            i = lm_index(l, 0)
            gx[i] = real(Gp); gy[i] = imag(Gp); gz[i] = κ * buf[lm_index(l + 1, 0)]
        else
            Gm = sqrt(float((l - m + 1) * (l - m + 2))) * _G(buf, l + 1, m - 1)
            dx = (Gp + Gm) / 2
            dy = (Gp - Gm) / (2im)
            ip = lm_index(l, m); im_ = lm_index(l, -m)
            gx[ip] = s2 * real(dx); gx[im_] = s2 * imag(dx)
            gy[ip] = s2 * real(dy); gy[im_] = s2 * imag(dy)
            gz[ip] = κ * buf[lm_index(l + 1, m)]; gz[im_] = κ * buf[lm_index(l + 1, -m)]
        end
    end
    @inbounds for i in 1:nlm(lmax)
        I[i] = buf[i]
    end
    return I
end

regular_harmonics(x, y, z, lmax) = regular_harmonics!(zeros(nlm(lmax)), x, y, z, lmax)
irregular_harmonics(x, y, z, lmax) = irregular_harmonics!(zeros(nlm(lmax)), x, y, z, lmax)
regular_harmonics(x::AbstractVector, lmax) = regular_harmonics(x[1], x[2], x[3], lmax)
irregular_harmonics(x::AbstractVector, lmax) = irregular_harmonics(x[1], x[2], x[3], lmax)

# ---------------------------------------------------------------------------
# threading helper: chunk layout depends on n only (deterministic reductions)
# ---------------------------------------------------------------------------
function _chunk_ranges(n::Int; chunk::Int=2048, maxchunks::Int=256)
    n <= 0 && return UnitRange{Int}[]
    nc = clamp(cld(n, chunk), 1, maxchunks)
    sz = cld(n, nc)
    return [((i - 1) * sz + 1):min(i * sz, n) for i in 1:nc if (i - 1) * sz + 1 <= n]
end

function _check_pos(X, n)
    size(X, 1) == 3 || throw(DimensionMismatch("positions must be 3×n"))
    size(X, 2) == n || throw(DimensionMismatch("positions have $(size(X,2)) columns, weights $n"))
end

# generic weighted sum  acc_i = Σ_j w_j H_i(x_j)   (H = regular or irregular)
function _weighted_harmonic_sum!(a, X, V, lmax, harm!)
    n = length(V); _check_pos(X, n)
    length(a) == nlm(lmax) || throw(DimensionMismatch("a must have length (lmax+1)^2"))
    tab = harm_table(lmax)
    ranges = _chunk_ranges(n)
    tasks = map(ranges) do rg
        Threads.@spawn begin
            acc = zeros(nlm(lmax)); H = zeros(nlm(lmax))
            for j in rg
                harm!(H, X[1, j], X[2, j], X[3, j], lmax, tab)
                v = V[j]
                @inbounds @simd for i in eachindex(acc)
                    acc[i] += v * H[i]
                end
            end
            acc
        end
    end
    fill!(a, 0.0)
    for t in tasks
        a .+= fetch(t)
    end
    a .*= -1 / (4π)
    return a
end

"""
    interior_coeffs!(a, X, V; lmax)  /  interior_coeffs(X, V; lmax)

Coefficients `a` (length (lmax+1)^2) with Φ̂_far(x) = Σ_i a_i R_i(x) for |x| < min_j|x_j|, where
elements of volume weight `V[j]` sit at columns `X[:, j]` (3×n, relative to the expansion centre):
`a_lm = -(1/4π) Σ_j V_j I_lm(x_j)`. Threaded over elements with per-chunk accumulators; the
result is independent of the number of threads.
"""
interior_coeffs!(a, X, V; lmax::Int=length(a) > 0 ? lmax_of(a) : 0) =
    _weighted_harmonic_sum!(a, X, V, lmax, irregular_harmonics!)
interior_coeffs(X, V; lmax::Int) = interior_coeffs!(zeros(nlm(lmax)), X, V; lmax)

"""
    exterior_coeffs!(b, X, V; lmax) / exterior_coeffs(X, V; lmax)

Outer expansion of a compact distribution: Φ̂(x) = Σ_i b_i I_i(x) for |x| > max_j|x_j|,
`b_lm = -(1/4π) Σ_j V_j R_lm(x_j)`.
"""
exterior_coeffs!(b, X, V; lmax::Int=length(b) > 0 ? lmax_of(b) : 0) =
    _weighted_harmonic_sum!(b, X, V, lmax, regular_harmonics!)
exterior_coeffs(X, V; lmax::Int) = exterior_coeffs!(zeros(nlm(lmax)), X, V; lmax)

# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
function _range_bounds(a, lmin, lmax)
    la = lmax_of(a)
    lm = lmax === nothing ? la : min(lmax, la)
    lmin >= 0 || throw(ArgumentError("lmin must be ≥ 0"))
    return lmin, lm
end

function _eval_pot_point(a, x, y, z, lmin, lm, harm!, R, tab)
    lm < lmin && return 0.0
    harm!(R, x, y, z, lm, tab)
    s = 0.0
    @inbounds for i in (lmin^2 + 1):nlm(lm)
        s += a[i] * R[i]
    end
    return s
end

function _eval_acc_point(a, x, y, z, lmin, lm, gradfun!, R, gx, gy, gz, tab)
    lm < lmin && return (0.0, 0.0, 0.0)
    gradfun!(R, gx, gy, gz, x, y, z, lm, tab)
    sx = sy = sz = 0.0
    @inbounds for i in (lmin^2 + 1):nlm(lm)
        sx += a[i] * gx[i]; sy += a[i] * gy[i]; sz += a[i] * gz[i]
    end
    return (-sx, -sy, -sz)   # g = -∇Φ̂
end

# irregular gradient has a different signature (scratch buffer) — wrap
_irr_grad_wrap(buf) = (I, gx, gy, gz, x, y, z, lm, tab) ->
    irregular_harmonics_grad!(I, gx, gy, gz, x, y, z, lm; buf=buf)

function _eval_batched_pot(a, X, lmin, lmax, harm!)
    lmin, lm = _range_bounds(a, lmin, lmax)
    size(X, 1) == 3 || throw(DimensionMismatch("X must be 3×n"))
    n = size(X, 2); out = zeros(n)
    tab = harm_table(max(lm, 0))
    @sync for rg in _chunk_ranges(n; chunk=512)
        Threads.@spawn begin
            R = zeros(nlm(lm))
            for j in rg
                out[j] = _eval_pot_point(a, X[1, j], X[2, j], X[3, j], lmin, lm, harm!, R, tab)
            end
        end
    end
    return out
end

function _eval_batched_acc(a, X, lmin, lmax, gradmaker)
    lmin, lm = _range_bounds(a, lmin, lmax)
    size(X, 1) == 3 || throw(DimensionMismatch("X must be 3×n"))
    n = size(X, 2); out = zeros(3, n)
    tab = harm_table(max(lm, 0))
    @sync for rg in _chunk_ranges(n; chunk=512)
        Threads.@spawn begin
            R = zeros(nlm(lm)); gx = zeros(nlm(lm)); gy = zeros(nlm(lm)); gz = zeros(nlm(lm))
            gf = gradmaker(lm)
            for j in rg
                g = _eval_acc_point(a, X[1, j], X[2, j], X[3, j], lmin, lm, gf, R, gx, gy, gz, tab)
                out[1, j] = g[1]; out[2, j] = g[2]; out[3, j] = g[3]
            end
        end
    end
    return out
end

_reg_gradmaker(lm) = regular_harmonics_grad!
_irr_gradmaker(lm) = _irr_grad_wrap(zeros(nlm(lm + 1)))

"""
    eval_potential(a, x; lmin=0, lmax=nothing)       # x: 3-vector → Float64
    eval_potential(a, X; lmin=0, lmax=nothing)       # X: 3×n matrix → Vector (threaded)
    eval_accel(a, x; ...)  → NTuple{3}   /   eval_accel(a, X; ...) → 3×n matrix

Interior series Σ_{l=lmin}^{lmax} Σ_m a_lm R_lm(x) and g = -∇ of it. Use `lmin=1` to drop the
monopole (the constant), `lmin=2` to also drop the explicitly-handled dipole (ADR "Frame").
`lmax` defaults to the order stored in `a`.
"""
function eval_potential(a, x::AbstractVector; lmin::Int=0, lmax=nothing)
    l0, lm = _range_bounds(a, lmin, lmax)
    R = zeros(nlm(max(lm, 0)))
    return _eval_pot_point(a, x[1], x[2], x[3], l0, lm, regular_harmonics!, R, harm_table(max(lm, 0)))
end
eval_potential(a, X::AbstractMatrix; lmin::Int=0, lmax=nothing) =
    _eval_batched_pot(a, X, lmin, lmax, regular_harmonics!)
function eval_accel(a, x::AbstractVector; lmin::Int=0, lmax=nothing)
    l0, lm = _range_bounds(a, lmin, lmax); n = nlm(max(lm, 0))
    _eval_acc_point(a, x[1], x[2], x[3], l0, lm, regular_harmonics_grad!, zeros(n), zeros(n), zeros(n),
                    zeros(n), harm_table(max(lm, 0)))
end
eval_accel(a, X::AbstractMatrix; lmin::Int=0, lmax=nothing) =
    _eval_batched_acc(a, X, lmin, lmax, _reg_gradmaker)

"""
    eval_exterior_potential(b, x|X; lmin=0, lmax=nothing),  eval_exterior_accel(b, x|X; ...)

Outer series Σ b_lm I_lm(x) (valid for |x| > max source radius) and g = -∇ of it.
"""
function eval_exterior_potential(b, x::AbstractVector; lmin::Int=0, lmax=nothing)
    l0, lm = _range_bounds(b, lmin, lmax)
    I = zeros(nlm(max(lm, 0)))
    return _eval_pot_point(b, x[1], x[2], x[3], l0, lm, irregular_harmonics!, I, harm_table(max(lm, 0)))
end
eval_exterior_potential(b, X::AbstractMatrix; lmin::Int=0, lmax=nothing) =
    _eval_batched_pot(b, X, lmin, lmax, irregular_harmonics!)
function eval_exterior_accel(b, x::AbstractVector; lmin::Int=0, lmax=nothing)
    l0, lm = _range_bounds(b, lmin, lmax); n = nlm(max(lm, 0))
    _eval_acc_point(b, x[1], x[2], x[3], l0, lm, _irr_gradmaker(lm), zeros(n), zeros(n), zeros(n),
                    zeros(n), harm_table(max(lm, 0)))
end
eval_exterior_accel(b, X::AbstractMatrix; lmin::Int=0, lmax=nothing) =
    _eval_batched_acc(b, X, lmin, lmax, _irr_gradmaker)

# ---------------------------------------------------------------------------
# direct sums (reference)
# ---------------------------------------------------------------------------
"""
    direct_potential(X, V, P) / direct_accel(X, V, P)

Reference direct sums of Φ̂_j = -V_j/(4π|x-x_j|) and g = -∇Φ̂ at the 3×m points `P`
(sources `X` 3×n, weights `V`). Threaded over evaluation points.
"""
function direct_potential(X, V, P)
    n = length(V); m = size(P, 2); out = zeros(m)
    @sync for rg in _chunk_ranges(m; chunk=64)
        Threads.@spawn for p in rg
            s = 0.0; px = P[1, p]; py = P[2, p]; pz = P[3, p]
            @inbounds for j in 1:n
                dx = px - X[1, j]; dy = py - X[2, j]; dz = pz - X[3, j]
                s += V[j] / sqrt(dx * dx + dy * dy + dz * dz)
            end
            out[p] = -s / (4π)
        end
    end
    return out
end

function direct_accel(X, V, P)
    n = length(V); m = size(P, 2); out = zeros(3, m)
    @sync for rg in _chunk_ranges(m; chunk=64)
        Threads.@spawn for p in rg
            sx = sy = sz = 0.0; px = P[1, p]; py = P[2, p]; pz = P[3, p]
            @inbounds for j in 1:n
                dx = X[1, j] - px; dy = X[2, j] - py; dz = X[3, j] - pz
                w = V[j] / (dx * dx + dy * dy + dz * dz)^1.5
                sx += w * dx; sy += w * dy; sz += w * dz
            end
            out[1, p] = sx / (4π); out[2, p] = sy / (4π); out[3, p] = sz / (4π)
        end
    end
    return out
end

# ---------------------------------------------------------------------------
# sphere projection
# ---------------------------------------------------------------------------
"""
    gauss_legendre(n) -> (nodes, weights)   # on [-1,1], ascending
"""
function gauss_legendre(n::Int)
    x = zeros(n); w = zeros(n)
    for i in 1:n
        z = cos(π * (i - 0.25) / (n + 0.5)); pp = 1.0
        for _ in 1:100
            p1 = 1.0; p2 = 0.0
            for j in 1:n
                p3 = p2; p2 = p1; p1 = ((2j - 1) * z * p2 - (j - 1) * p3) / j
            end
            pp = n * (z * p1 - p2) / (z * z - 1)
            dz = p1 / pp; z -= dz
            abs(dz) < 1e-15 && break
        end
        p1 = 1.0; p2 = 0.0
        for j in 1:n
            p3 = p2; p2 = p1; p1 = ((2j - 1) * z * p2 - (j - 1) * p3) / j
        end
        pp = n * (z * p1 - p2) / (z * z - 1)
        x[n+1-i] = z; w[n+1-i] = 2 / ((1 - z * z) * pp * pp)
    end
    return x, w
end

"""
    sphere_quadrature(R, nθ, nφ) -> (X, W)

Gauss–Legendre (in cosθ) × uniform-φ nodes on the sphere of radius `R`: `X` is 3×(nθ nφ), `W`
the solid-angle weights (Σ W = 4π). Linear node index = iθ + (iφ-1) nθ, i.e. a value matrix
`F[iθ, iφ]` flattened column-major (`vec(F)`) matches the columns of `X`.
"""
function sphere_quadrature(R::Real, nθ::Int, nφ::Int)
    μ, wμ = gauss_legendre(nθ)
    X = zeros(3, nθ * nφ); W = zeros(nθ * nφ)
    for iφ in 1:nφ, iθ in 1:nθ
        k = iθ + (iφ - 1) * nθ
        φ = 2π * (iφ - 1) / nφ; st = sqrt(1 - μ[iθ]^2)
        X[1, k] = R * st * cos(φ); X[2, k] = R * st * sin(φ); X[3, k] = R * μ[iθ]
        W[k] = wμ[iθ] * 2π / nφ
    end
    return X, W
end

"""
    project_sphere(vals, R; lmax, nθ, nφ) -> a
    project_sphere(f, R; lmax, nθ=2lmax+2, nφ=4lmax+4) -> a

Interior coefficients of a HARMONIC potential from its values on the sphere |x| = R:
Φ = Σ a_lm R_lm(x) ⇒ a_lm = (2l+1)/(4π R^{2l}) ∮ Φ R_lm dΩ, evaluated by Gauss–Legendre ×
uniform-φ quadrature. `vals` is an nθ×nφ matrix on `sphere_quadrature(R,nθ,nφ)` nodes, or `f(x,y,z)`
is called at the nodes. Quadrature is exact for band-limited Φ (degree ≤ L) when
2nθ-1 ≥ L+lmax and nφ > L+lmax; the defaults leave ample margin against aliasing of slowly
converging (r/d)^l tails.
"""
function project_sphere(vals::AbstractMatrix, R::Real; lmax::Int)
    nθ, nφ = size(vals)
    X, W = sphere_quadrature(R, nθ, nφ)
    return _project_vals(vec(collect(vals)), X, W, R, lmax)
end
function project_sphere(f, R::Real; lmax::Int, nθ::Int=2lmax + 2, nφ::Int=4lmax + 4)
    X, W = sphere_quadrature(R, nθ, nφ)
    vals = [f(X[1, k], X[2, k], X[3, k]) for k in axes(X, 2)]
    return _project_vals(vals, X, W, R, lmax)
end

function _project_vals(vals, X, W, R, lmax)
    N = length(W); tab = harm_table(lmax)
    tasks = map(_chunk_ranges(N; chunk=1024)) do rg
        Threads.@spawn begin
            acc = zeros(nlm(lmax)); H = zeros(nlm(lmax))
            for k in rg
                regular_harmonics!(H, X[1, k] / R, X[2, k] / R, X[3, k] / R, lmax, tab)
                w = W[k] * vals[k]
                @inbounds @simd for i in eachindex(acc)
                    acc[i] += w * H[i]
                end
            end
            acc
        end
    end
    a = zeros(nlm(lmax))
    for t in tasks
        a .+= fetch(t)
    end
    for l in 0:lmax, m in -l:l
        a[lm_index(l, m)] *= (2l + 1) / (4π * R^l)
    end
    return a
end
