# Mesh operations: CIC, FD gradient, periodic and isolated (Hockney) Poisson.
#
# Mesh nodes sit at  origin + (i-1)·h,  i = 1..N  (1-based array index).  CIC deposits to the
# two nodes bracketing a particle in each axis; the same kernel is used for interpolation
# (momentum-conserving pairing, no self-force).  `rho` on the mesh is ρ/ρ̄ (V_j/h³ weights).

_chunks(n, nc) = [(div((c - 1) * n, nc) + 1):div(c * n, nc) for c in 1:nc]
function _pfor(f, ranges)
    tasks = [Threads.@spawn(f(r)) for r in ranges]
    foreach(wait, tasks)
    return nothing
end
_nchunks(n) = max(1, min(Threads.nthreads(), 16, cld(n, 2000)))

# smallest 2^a 3^b 5^c ≥ m
function _good_size(m)
    n = m
    while true
        k = n
        for p in (2, 3, 5)
            while k % p == 0; k ÷= p; end
        end
        k == 1 && return n
        n += 1
    end
end

@inline function _cic_idx(u, N, periodic, margin)
    i = floor(Int, u); f = u - i
    if periodic
        i0 = mod(i, N) + 1; i1 = i0 == N ? 1 : i0 + 1
        return i0, i1, f, true
    else
        ok = (i >= margin) && (i + 1 <= N - 1 - margin)
        return i + 1, i + 2, f, ok
    end
end

function _cic_deposit!(buf, x, V, rng, o, invh, N, periodic, margin)  # N::NTuple{3,Int}
    bad = 0; w3 = invh^3
    @inbounds for j in rng
        ax, bx, fx, okx = _cic_idx((x[1, j] - o[1]) * invh, N[1], periodic, margin)
        ay, by, fy, oky = _cic_idx((x[2, j] - o[2]) * invh, N[2], periodic, margin)
        az, bz, fz, okz = _cic_idx((x[3, j] - o[3]) * invh, N[3], periodic, margin)
        if !(okx & oky & okz); bad += 1; continue; end
        w = V[j] * w3
        gx = 1 - fx; gy = 1 - fy; gz = 1 - fz
        buf[ax, ay, az] += w * gx * gy * gz; buf[bx, ay, az] += w * fx * gy * gz
        buf[ax, by, az] += w * gx * fy * gz; buf[bx, by, az] += w * fx * fy * gz
        buf[ax, ay, bz] += w * gx * gy * fz; buf[bx, ay, bz] += w * fx * gy * fz
        buf[ax, by, bz] += w * gx * fy * fz; buf[bx, by, bz] += w * fx * fy * fz
    end
    return bad
end

function _cic_interp!(acc, g1, g2, g3, x, rng, o, invh, N, periodic, margin)
    bad = 0
    @inbounds for j in rng
        ax, bx, fx, okx = _cic_idx((x[1, j] - o[1]) * invh, N[1], periodic, margin)
        ay, by, fy, oky = _cic_idx((x[2, j] - o[2]) * invh, N[2], periodic, margin)
        az, bz, fz, okz = _cic_idx((x[3, j] - o[3]) * invh, N[3], periodic, margin)
        if !(okx & oky & okz); bad += 1; continue; end
        gx = 1 - fx; gy = 1 - fy; gz = 1 - fz
        w000 = gx * gy * gz; w100 = fx * gy * gz; w010 = gx * fy * gz; w110 = fx * fy * gz
        w001 = gx * gy * fz; w101 = fx * gy * fz; w011 = gx * fy * fz; w111 = fx * fy * fz
        for (c, g) in ((1, g1), (2, g2), (3, g3))
            acc[c, j] = w000 * g[ax, ay, az] + w100 * g[bx, ay, az] + w010 * g[ax, by, az] +
                        w110 * g[bx, by, az] + w001 * g[ax, ay, bz] + w101 * g[bx, ay, bz] +
                        w011 * g[ax, by, bz] + w111 * g[bx, by, bz]
        end
    end
    return bad
end

"Fourth-order centred gradient of a ghosted potential (2 ghost layers): g = −∇Φ̂."
function _neg_grad!(g1, g2, g3, Φg, h, N)
    c = 1 / (12h)
    _pfor(_chunks(N[3], _nchunks(prod(N)))) do kr
        @inbounds for k in kr, j in 1:N[2], i in 1:N[1]
            I = i + 2; J = j + 2; K = k + 2
            g1[i, j, k] = -c * (8 * (Φg[I+1, J, K] - Φg[I-1, J, K]) - (Φg[I+2, J, K] - Φg[I-2, J, K]))
            g2[i, j, k] = -c * (8 * (Φg[I, J+1, K] - Φg[I, J-1, K]) - (Φg[I, J+2, K] - Φg[I, J-2, K]))
            g3[i, j, k] = -c * (8 * (Φg[I, J, K+1] - Φg[I, J, K-1]) - (Φg[I, J, K+2] - Φg[I, J, K-2]))
        end
    end
end

# CIC window: deposit and interpolation each multiply a mode by Π sinc²(k_i h/2), so the force
# on a smooth long-wavelength mode is reduced by W² = Π sinc⁴(k_i h/2) ≈ 1 − (kh)²/6 (a ~3 %
# growth error for λ = 32 cells over a = 0.02..1).  `deconvolve=true` divides Ĝ by W² (aliases
# ignored): exact for linear/lattice modes, but amplifies grid-scale modes (ringing of
# short-range pair forces), so it is OFF by default.
_sinc(x) = x == 0 ? 1.0 : sin(x) / x
_cic_window2(kxh, kyh, kzh) = (_sinc(kxh / 2) * _sinc(kyh / 2) * _sinc(kzh / 2))^4

# ---------------------------------------------------------------- periodic Poisson
struct PeriodicPoisson
    N::NTuple{3,Int}
    Ĝ::Array{Float64,3}              # −exp(−k²s²/2)/k² / N³ (unnormalised brfft compensated)
    pf::Any
    pb::Any
    ĉ::Array{ComplexF64,3}
    r::Array{Float64,3}
    φ::Array{Float64,3}
end
function PeriodicPoisson(N, h, soft, flags, deconv = false)
    nx, ny, nz = N
    Ĝ = zeros(nx ÷ 2 + 1, ny, nz)
    kk(n, m) = 2π / (m * h) * (n <= m ÷ 2 ? n : n - m)
    for kz in 0:nz-1, ky in 0:ny-1, kx in 0:nx÷2
        k2 = kk(kx, nx)^2 + kk(ky, ny)^2 + kk(kz, nz)^2
        Ĝ[kx+1, ky+1, kz+1] = k2 == 0 ? 0.0 : -exp(-0.5 * k2 * soft^2) / k2 / prod(N)
        deconv && (Ĝ[kx+1, ky+1, kz+1] /= _cic_window2(kk(kx, nx) * h, kk(ky, ny) * h, kk(kz, nz) * h))
    end
    r = zeros(nx, ny, nz); φ = zeros(nx, ny, nz); ĉ = zeros(ComplexF64, nx ÷ 2 + 1, ny, nz)
    pf = plan_rfft(r; flags)
    pb = plan_brfft(ĉ, nx; flags)
    return PeriodicPoisson(N, Ĝ, pf, pb, ĉ, r, φ)
end

"Solve ∇²Φ̂ = ρ − mean(ρ) and write the ghosted potential into Φg."
function solve!(s::PeriodicPoisson, Φg, rho)
    N = s.N
    s.r .= rho
    mul!(s.ĉ, s.pf, s.r)
    s.ĉ .*= s.Ĝ
    mul!(s.φ, s.pb, s.ĉ)
    @inbounds for K in 1:N[3]+4, J in 1:N[2]+4, I in 1:N[1]+4
        Φg[I, J, K] = s.φ[mod(I - 3, N[1])+1, mod(J - 3, N[2])+1, mod(K - 3, N[3])+1]
    end
    return Φg
end

# ---------------------------------------------------------------- isolated Poisson (Hockney)
# Source lives on N³ nodes, zero-padded to Np³ with Np ≥ 2N+4 (so the potential is exact on the
# node range −2..N+1 needed by the 4th-order gradient, i.e. including 2 ghost layers).
# Kernel: Φ_i = Σ_j G(r_ij) M_j,  M_j = ρ_j h³,  G(r) = −1/(4π r) sampled at node separations,
# G(0) = −c0/(4π h) with c0 = ⟨1/|x|⟩ over the unit cube = 3 ln(2+√3) − π/2 = 2.3801
# (potential at the centre of a uniformly filled cell; the "cell-averaged" value).
# Optional Plummer softening ε: G = −1/(4π sqrt(r²+ε²)).
const CUBE_MEAN_INV_R = 3log(2 + sqrt(3.0)) - π / 2

# --- spectrally matched free-space Green's function (ADR-0007 "Solver matching") -------------
# The periodic mode uses Ĝ(k) = −1/k² on the DFT grid.  The same function, inverse-FFT'ed on an
# M³ periodic grid (spacing h), is  G_M(d) = −1/(4π r) − r²/(6 V_M) + C + (images, ringing),
# V_M = (M h)³, C = ζ/(4π M h), ζ = 2.837297479 (cubic-lattice Madelung constant).  Removing the
# background term and the constant gives the free-space kernel that has the *same* short-range
# (sub-cell) behaviour as the periodic solver.  Note the lattice kernel inherits the zone-boundary
# ringing of the spectral Laplacian: on the lattice axes it deviates from −1/(4π r) by ≈ +0.11/n
# relative (n = distance in cells); off-axis it is < 1e-4 for n ≳ 4 (see test_pm.jl).
const MADELUNG_CUBIC = 2.837297479
const _MATCHED_LOCK = ReentrantLock()
const _MATCHED_CACHE = Dict{Tuple{Float64,Int,Bool},Array{Float64,3}}()

"""
    matched_green_octant(h, M) -> Array{Float64,3}  (size (M÷2+1)³, index [|di|+1,|dj|+1,|dk|+1])

Free-space spectrally matched kernel G(d) (per unit mass, i.e. Φ̂ = Σ_j G(x−x_j) V_j), cached.
"""
function matched_green_octant(h::Real, M::Int; deconv::Bool = false)
    key = (Float64(h), M, deconv)
    lock(_MATCHED_LOCK) do
        haskey(_MATCHED_CACHE, key) && return _MATCHED_CACHE[key]
        Ĝ = zeros(ComplexF64, M ÷ 2 + 1, M, M)
        kk(n) = 2π / (M * h) * (n <= M ÷ 2 ? n : n - M)
        for kz in 0:M-1, ky in 0:M-1, kx in 0:M÷2
            k2 = kk(kx)^2 + kk(ky)^2 + kk(kz)^2
            Ĝ[kx+1, ky+1, kz+1] = k2 == 0 ? 0.0 : -1 / k2 / (deconv ? _cic_window2(kk(kx) * h, kk(ky) * h, kk(kz) * h) : 1.0)
        end
        g = irfft(Ĝ, M) ./ h^3
        V = (M * h)^3; C = MADELUNG_CUBIC / (4π * M * h)
        K = M ÷ 2
        oct = zeros(K + 1, K + 1, K + 1)
        for k in 0:K, j in 0:K, i in 0:K
            r2 = (i^2 + j^2 + k^2) * h^2
            oct[i+1, j+1, k+1] = g[i+1, j+1, k+1] + r2 / (6V) - C
        end
        _MATCHED_CACHE[key] = oct
        return oct
    end
end

struct IsolatedPoisson
    N::Int; Np::Int; h::Float64
    Ĝ::Array{Float64,3}
    pf::Any
    pb::Any
    pad::Array{Float64,3}
    ĉ::Array{ComplexF64,3}
    kernel::Symbol
    M::Int
end
"""
    IsolatedPoisson(N, h, soft, flags, deconv=false; kernel=:sampled|:spectral_matched, kernel_M=0)

`kernel = :sampled` −1/(4π r) at node separations (cell-averaged r = 0).  `:spectral_matched` uses
`matched_green_octant(h, M)` with `M = kernel_M` (default `_good_size(4N)`, always ≥ 4N).
"""
function IsolatedPoisson(N, h, soft, flags, deconv = false; kernel::Symbol = :sampled, kernel_M::Int = 0)
    kernel in (:sampled, :spectral_matched) || error("kernel must be :sampled or :spectral_matched")
    Np = _good_size(2N + 4)
    ker = zeros(Np, Np, Np)
    md(m) = min(m, Np - m)
    M = 0
    if kernel === :spectral_matched
        soft > 0 && error("spectral_matched kernel does not support Plummer softening")
        M = kernel_M > 0 ? kernel_M : _good_size(4N)
        M >= 4N || error("kernel_M = $M must be ≥ 4N = $(4N)")
        oct = matched_green_octant(h, M; deconv)
        for k in 0:Np-1, j in 0:Np-1, i in 0:Np-1
            ker[i+1, j+1, k+1] = oct[md(i)+1, md(j)+1, md(k)+1]
        end
    else
        for k in 0:Np-1, j in 0:Np-1, i in 0:Np-1
            d2 = md(i)^2 + md(j)^2 + md(k)^2
            ker[i+1, j+1, k+1] = if soft > 0
                -1 / (4π * sqrt(d2 * h^2 + soft^2))
            elseif d2 == 0
                -CUBE_MEAN_INV_R / (4π * h)
            else
                -1 / (4π * h * sqrt(d2))
            end
        end
    end
    pad = zeros(Np, Np, Np)
    ĉ = zeros(ComplexF64, Np ÷ 2 + 1, Np, Np)
    pf = plan_rfft(pad; flags)
    pb = plan_brfft(ĉ, Np; flags)
    Ĝ = real.(rfft(ker)) .* (h^3 / Np^3)     # includes M = ρh³ and brfft normalisation
    if deconv && kernel !== :spectral_matched      # matched kernel is already built from the deconvolved operator
        kk(n) = 2π / Np * (n <= Np ÷ 2 ? n : n - Np)    # k·h
        for kz in 0:Np-1, ky in 0:Np-1, kx in 0:Np÷2
            Ĝ[kx+1, ky+1, kz+1] /= _cic_window2(kk(kx), kk(ky), kk(kz))
        end
    end
    return IsolatedPoisson(N, Np, h, Ĝ, pf, pb, pad, ĉ, kernel, M)
end

function solve!(s::IsolatedPoisson, Φg, rho)
    N = s.N; Np = s.Np
    fill!(s.pad, 0)
    @inbounds s.pad[1:N, 1:N, 1:N] .= rho
    mul!(s.ĉ, s.pf, s.pad)
    s.ĉ .*= s.Ĝ
    mul!(s.pad, s.pb, s.ĉ)
    @inbounds for K in 1:N+4, J in 1:N+4, I in 1:N+4
        Φg[I, J, K] = s.pad[mod(I - 3, Np)+1, mod(J - 3, Np)+1, mod(K - 3, Np)+1]
    end
    return Φg
end

# ================================================================================================
# PM-HA operator (ADR-0007 "T1b'"): PCS assignment/interpolation, Green's function deconvolved by W_PCS², spectral force
# ĝ_j(k) = i k_j W_PCS(k)^-2 ρ̂(k)/k²  (3 inverse FFTs, no finite difference).  W_PCS(k) = Π sinc⁴(k_i h/2);
# deposit and interpolation each contribute W, hence W².  Aliasing: none (no Hockney-Eastwood alias sum); the odd derivative is zero at the
# Nyquist planes.  Isolated mode: the three real-space force kernels are the inverse FFTs of the same ĝ_j/ρ̂ on a periodic M³ grid (M ≥ 8N) minus the
# linear background term +x_j/(3 V_M), Hockney-convolved.
# ================================================================================================
@inline function _pcs_idx(u, N, periodic, margin)
    i = floor(Int, u); f = u - i
    if periodic
        return mod(i - 1, N), f, true            # first node (0-based) of the 4-node stencil
    else
        ok = (i - 1 >= margin) && (i + 2 <= N - 1 - margin)
        return i - 1, f, ok
    end
end
@inline _pcs_w(f) = ((1 - f)^3 / 6, (4 - 6f^2 + 3f^3) / 6, (1 + 3f + 3f^2 - 3f^3) / 6, f^3 / 6)

function _pcs_deposit!(buf, x, V, rng, o, invh, N, periodic, margin)
    bad = 0; w3 = invh^3
    @inbounds for j in rng
        i1, f1, o1 = _pcs_idx((x[1, j] - o[1]) * invh, N[1], periodic, margin)
        i2, f2, o2 = _pcs_idx((x[2, j] - o[2]) * invh, N[2], periodic, margin)
        i3, f3, o3 = _pcs_idx((x[3, j] - o[3]) * invh, N[3], periodic, margin)
        if !(o1 & o2 & o3); bad += 1; continue; end
        wx = _pcs_w(f1); wy = _pcs_w(f2); wz = _pcs_w(f3); w = V[j] * w3
        for c in 1:4
            k = periodic ? mod(i3 + c - 1, N[3]) + 1 : i3 + c; wc = w * wz[c]
            for b in 1:4
                jj = periodic ? mod(i2 + b - 1, N[2]) + 1 : i2 + b; wb = wc * wy[b]
                for a in 1:4
                    ii = periodic ? mod(i1 + a - 1, N[1]) + 1 : i1 + a
                    buf[ii, jj, k] += wb * wx[a]
                end
            end
        end
    end
    return bad
end

function _pcs_interp!(acc, g1, g2, g3, x, rng, o, invh, N, periodic, margin)
    bad = 0
    @inbounds for j in rng
        i1, f1, o1 = _pcs_idx((x[1, j] - o[1]) * invh, N[1], periodic, margin)
        i2, f2, o2 = _pcs_idx((x[2, j] - o[2]) * invh, N[2], periodic, margin)
        i3, f3, o3 = _pcs_idx((x[3, j] - o[3]) * invh, N[3], periodic, margin)
        if !(o1 & o2 & o3); bad += 1; continue; end
        wx = _pcs_w(f1); wy = _pcs_w(f2); wz = _pcs_w(f3)
        s1 = 0.0; s2 = 0.0; s3 = 0.0
        for c in 1:4
            k = periodic ? mod(i3 + c - 1, N[3]) + 1 : i3 + c
            for b in 1:4
                jj = periodic ? mod(i2 + b - 1, N[2]) + 1 : i2 + b; wb = wy[b] * wz[c]
                for a in 1:4
                    ii = periodic ? mod(i1 + a - 1, N[1]) + 1 : i1 + a; w = wb * wx[a]
                    s1 += w * g1[ii, jj, k]; s2 += w * g2[ii, jj, k]; s3 += w * g3[ii, jj, k]
                end
            end
        end
        acc[1, j] = s1; acc[2, j] = s2; acc[3, j] = s3
    end
    return bad
end

# W_PCS(k)² = Π sinc⁸(k_i h/2)
_pcs_window2(kxh, kyh, kzh) = (_sinc(kxh / 2) * _sinc(kyh / 2) * _sinc(kzh / 2))^8

struct PeriodicSpectral
    N::NTuple{3,Int}
    M::NTuple{3,Array{ComplexF64,3}}     # i k_j W⁻²/k² / N³
    pf::Any
    pb::Any
    ĉ::Array{ComplexF64,3}
    t::Array{ComplexF64,3}
    r::Array{Float64,3}
end
function PeriodicSpectral(N, h, flags)
    nx, ny, nz = N
    Ms = ntuple(_ -> zeros(ComplexF64, nx ÷ 2 + 1, ny, nz), 3)
    kk(n, m) = 2π / (m * h) * (n <= m ÷ 2 ? n : n - m)
    for kz in 0:nz-1, ky in 0:ny-1, kx in 0:nx÷2
        kv = (kk(kx, nx), kk(ky, ny), kk(kz, nz)); k2 = sum(abs2, kv)
        k2 == 0 && continue
        w = 1 / (k2 * _pcs_window2(kv[1] * h, kv[2] * h, kv[3] * h) * prod(N))
        nyq = (kx == nx ÷ 2 && iseven(nx), ky == ny ÷ 2 && iseven(ny), kz == nz ÷ 2 && iseven(nz))
        for j in 1:3
            Ms[j][kx+1, ky+1, kz+1] = nyq[j] ? 0.0 : 1im * kv[j] * w
        end
    end
    r = zeros(nx, ny, nz); ĉ = zeros(ComplexF64, nx ÷ 2 + 1, ny, nz)
    return PeriodicSpectral(N, Ms, plan_rfft(r; flags), plan_brfft(ĉ, nx; flags), ĉ, similar(ĉ), r)
end
function solve_force!(s::PeriodicSpectral, gs, rho)
    s.r .= rho
    mul!(s.ĉ, s.pf, s.r)
    for j in 1:3
        s.t .= s.ĉ .* s.M[j]
        mul!(gs[j], s.pb, s.t)
    end
    return gs
end

const _SPEC_FORCE_CACHE = Dict{Tuple{Float64,Int},NTuple{3,Array{Float64,3}}}()
"First-octant arrays κ_j(|d|) (j = 1:3, index [|di|+1,|dj|+1,|dk|+1], the sign of d_j is applied by the caller) of the free-space matched force kernel (per unit mass)."
function matched_force_octants(h::Real, M::Int)
    key = (Float64(h), M)
    lock(_MATCHED_LOCK) do
        haskey(_SPEC_FORCE_CACHE, key) && return _SPEC_FORCE_CACHE[key]
        kk(n) = 2π / (M * h) * (n <= M ÷ 2 ? n : n - M)
        V = (M * h)^3; K = M ÷ 2
        octs = ntuple(3) do j
            Ĝ = zeros(ComplexF64, M ÷ 2 + 1, M, M)
            for kz in 0:M-1, ky in 0:M-1, kx in 0:M÷2
                kv = (kk(kx), kk(ky), kk(kz)); k2 = sum(abs2, kv)
                k2 == 0 && continue
                nyq = (kx == M ÷ 2, ky == M ÷ 2, kz == M ÷ 2)[j]
                Ĝ[kx+1, ky+1, kz+1] = nyq ? 0.0 : 1im * kv[j] / (k2 * _pcs_window2(kv[1] * h, kv[2] * h, kv[3] * h))
            end
            g = irfft(Ĝ, M) ./ h^3
            oct = zeros(K + 1, K + 1, K + 1)
            for k in 0:K, jj in 0:K, i in 0:K
                d = (i, jj, k)[j]
                oct[i+1, jj+1, k+1] = g[i+1, jj+1, k+1] - d * h / (3V)
            end
            oct
        end
        _SPEC_FORCE_CACHE[key] = octs
        return octs
    end
end

struct IsolatedSpectral
    N::Int; Np::Int; h::Float64; M::Int
    Ĝ::NTuple{3,Array{ComplexF64,3}}
    pf::Any
    pb::Any
    pad::Array{Float64,3}
    ĉ::Array{ComplexF64,3}
    t::Array{ComplexF64,3}
end
function IsolatedSpectral(N, h, flags; kernel_M::Int = 0)
    Np = _good_size(2N + 4)
    M = kernel_M > 0 ? kernel_M : _good_size(8N)
    M >= 4N || error("kernel_M too small")
    octs = matched_force_octants(h, M)
    sd(m) = m <= Np ÷ 2 ? m : m - Np
    pad = zeros(Np, Np, Np); ĉ = zeros(ComplexF64, Np ÷ 2 + 1, Np, Np)
    pf = plan_rfft(pad; flags); pb = plan_brfft(ĉ, Np; flags)
    Ĝs = ntuple(3) do j
        ker = zeros(Np, Np, Np)
        for k in 0:Np-1, jj in 0:Np-1, i in 0:Np-1
            d = (sd(i), sd(jj), sd(k)); ad = abs.(d)
            ker[i+1, jj+1, k+1] = sign(d[j]) * octs[j][ad[1]+1, ad[2]+1, ad[3]+1]
        end
        rfft(ker) .* (h^3 / Np^3)
    end
    return IsolatedSpectral(N, Np, h, M, Ĝs, pf, pb, pad, ĉ, similar(ĉ))
end
function solve_force!(s::IsolatedSpectral, gs, rho)
    N = s.N
    fill!(s.pad, 0); @inbounds s.pad[1:N, 1:N, 1:N] .= rho
    mul!(s.ĉ, s.pf, s.pad)
    for j in 1:3
        s.t .= s.ĉ .* s.Ĝ[j]
        mul!(s.pad, s.pb, s.t)
        @inbounds gs[j] .= view(s.pad, 1:N, 1:N, 1:N)
    end
    return gs
end
