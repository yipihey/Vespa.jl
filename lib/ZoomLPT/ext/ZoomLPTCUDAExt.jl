# ZoomLPTCUDAExt — Float32 CUDA port of the isolated zoom PM (ADR-0007, "T2a reduced and moved to the GPU").
#
# Entry points (stubs in zoom.jl):  gpu_zoom(zr; oracle=nothing), gpu_run!, gpu_compute_accel!, gpu_positions, gpu_momenta ...
# The host `ZoomRun` (built exactly as on the CPU) supplies the configuration: table, growth memo, Chebyshev frame/far tables,
# the Hockney Green's function Ĝ (precomputed on the CPU in Float64 from the matched kernel, uploaded as Float32), the zone-N
# state.  Per force evaluation the GPU does
#   zone-S element positions (analytic LPT, or uploaded oracle positions)      -> k_shell!
#   periodic images of N∪S (`ns_images`): PCS assignment on the 3L mesh, profile subtraction, two periodic CUFFT solves
#     (3L and L meshes), 6-point Lagrange sampling on the projection sphere   -> k_pcs_assign!, k_profile!, k_sphere!
#     (the l ≤ l_max projection of ≈ 5000 sphere values stays on the host, Float64)
#   CIC deposit of N + S (Float32 atomics)                                    -> k_deposit!
#   Hockney isolated solve (CUFFT R2C / C2R, Ĝ multiply)
#   FD4 gradient + CIC interpolation                                          -> k_grad!, k_interp!
#   analytic taper-profile acceleration                                       -> k_ball!
#   far-field Σ a_lm ∇R_lm (real solid harmonics, l ≤ 24)                     -> k_far!
#   KDK kicks/drifts (broadcasts).
# PRECISION.  Everything on the device is Float32.  Positions are stored relative to a fixed Float64 host reference `base`
# (the mesh origin at the start, a multiple of h); the mesh origin (moves in whole cells), x_c and the time-dependent LPT
# offsets are Float64 on the host and enter the kernels as Float32 numbers relative to `base`.  The far-field table is
# rescaled, ã_lm = a_lm ρ0^l, x̃ = (x−x_c)/ρ0, so the Float32 recurrences never over/underflow at l = 24.
# DETERMINISM.  The deposits use Float32 atomics: the summation order, hence the last bits of ρ, vary from run to run.
module ZoomLPTCUDAExt

using CUDA, LinearAlgebra
using ZoomLPT
const ZL = ZoomLPT
const FFTW = ZL.FFTW

const CuF3 = CuArray{Float32,3}

@inline li(l, m) = l * l + l + m + 1

# ================================================================================================
# kernels
# ================================================================================================
@inline _tid() = (blockIdx().x - 1) * blockDim().x + threadIdx().x
@inline _wrap(Np, a) = mod(a - 1, Np) + 1

function k_deposit!(rho, X, W, n, o1, o2, o3, invh, N, bad)
    j = _tid()
    j > n && return nothing
    @inbounds begin
        u1 = (X[1, j] - o1) * invh; u2 = (X[2, j] - o2) * invh; u3 = (X[3, j] - o3) * invh
        i1 = unsafe_trunc(Int, floor(u1)); i2 = unsafe_trunc(Int, floor(u2)); i3 = unsafe_trunc(Int, floor(u3))
        ok = (i1 >= 1) & (i1 <= N - 3) & (i2 >= 1) & (i2 <= N - 3) & (i3 >= 1) & (i3 <= N - 3)
        if !ok
            CUDA.@atomic bad[1] += Int32(1)
            return nothing
        end
        fx = u1 - i1; fy = u2 - i2; fz = u3 - i3
        gx = 1f0 - fx; gy = 1f0 - fy; gz = 1f0 - fz
        w = W[j]
        ax = i1 + 1; bx = i1 + 2; ay = i2 + 1; by = i2 + 2; az = i3 + 1; bz = i3 + 2
        CUDA.@atomic rho[ax, ay, az] += w * gx * gy * gz
        CUDA.@atomic rho[bx, ay, az] += w * fx * gy * gz
        CUDA.@atomic rho[ax, by, az] += w * gx * fy * gz
        CUDA.@atomic rho[bx, by, az] += w * fx * fy * gz
        CUDA.@atomic rho[ax, ay, bz] += w * gx * gy * fz
        CUDA.@atomic rho[bx, ay, bz] += w * fx * gy * fz
        CUDA.@atomic rho[ax, by, bz] += w * gx * fy * fz
        CUDA.@atomic rho[bx, by, bz] += w * fx * fy * fz
    end
    return nothing
end

function k_grad!(g1, g2, g3, pad, N, Np, c)
    idx = _tid()
    idx > N * N * N && return nothing
    @inbounds begin
        i = (idx - 1) % N + 1; j = ((idx - 1) ÷ N) % N + 1; k = (idx - 1) ÷ (N * N) + 1
        g1[i, j, k] = -c * (8f0 * (pad[_wrap(Np, i + 1), j, k] - pad[_wrap(Np, i - 1), j, k]) - (pad[_wrap(Np, i + 2), j, k] - pad[_wrap(Np, i - 2), j, k]))
        g2[i, j, k] = -c * (8f0 * (pad[i, _wrap(Np, j + 1), k] - pad[i, _wrap(Np, j - 1), k]) - (pad[i, _wrap(Np, j + 2), k] - pad[i, _wrap(Np, j - 2), k]))
        g3[i, j, k] = -c * (8f0 * (pad[i, j, _wrap(Np, k + 1)] - pad[i, j, _wrap(Np, k - 1)]) - (pad[i, j, _wrap(Np, k + 2)] - pad[i, j, _wrap(Np, k - 2)]))
    end
    return nothing
end

function k_interp!(acc, g1, g2, g3, X, n, o1, o2, o3, invh, N, bad)
    j = _tid()
    j > n && return nothing
    @inbounds begin
        u1 = (X[1, j] - o1) * invh; u2 = (X[2, j] - o2) * invh; u3 = (X[3, j] - o3) * invh
        i1 = unsafe_trunc(Int, floor(u1)); i2 = unsafe_trunc(Int, floor(u2)); i3 = unsafe_trunc(Int, floor(u3))
        ok = (i1 >= 1) & (i1 <= N - 3) & (i2 >= 1) & (i2 <= N - 3) & (i3 >= 1) & (i3 <= N - 3)
        if !ok
            CUDA.@atomic bad[1] += Int32(1)
            return nothing
        end
        fx = u1 - i1; fy = u2 - i2; fz = u3 - i3
        gx = 1f0 - fx; gy = 1f0 - fy; gz = 1f0 - fz
        ax = i1 + 1; bx = i1 + 2; ay = i2 + 1; by = i2 + 2; az = i3 + 1; bz = i3 + 2
        w000 = gx * gy * gz; w100 = fx * gy * gz; w010 = gx * fy * gz; w110 = fx * fy * gz
        w001 = gx * gy * fz; w101 = fx * gy * fz; w011 = gx * fy * fz; w111 = fx * fy * fz
        acc[1, j] = w000 * g1[ax, ay, az] + w100 * g1[bx, ay, az] + w010 * g1[ax, by, az] + w110 * g1[bx, by, az] +
                    w001 * g1[ax, ay, bz] + w101 * g1[bx, ay, bz] + w011 * g1[ax, by, bz] + w111 * g1[bx, by, bz]
        acc[2, j] = w000 * g2[ax, ay, az] + w100 * g2[bx, ay, az] + w010 * g2[ax, by, az] + w110 * g2[bx, by, az] +
                    w001 * g2[ax, ay, bz] + w101 * g2[bx, ay, bz] + w011 * g2[ax, by, bz] + w111 * g2[bx, by, bz]
        acc[3, j] = w000 * g3[ax, ay, az] + w100 * g3[bx, ay, az] + w010 * g3[ax, by, az] + w110 * g3[bx, by, az] +
                    w001 * g3[ax, ay, bz] + w101 * g3[bx, ay, bz] + w011 * g3[ax, by, bz] + w111 * g3[bx, by, bz]
    end
    return nothing
end

# zone-S positions  x_S = q_rel + Σ_n D^n ψ_n + off   (relative to `base`)
function k_shell!(xS, sq, spsi, nS, nord, pw1, pw2, pw3, pw4, off1, off2, off3)
    j = _tid()
    j > nS && return nothing
    @inbounds begin
        v1 = sq[1, j]; v2 = sq[2, j]; v3 = sq[3, j]
        for o in 1:nord
            pw = o == 1 ? pw1 : o == 2 ? pw2 : o == 3 ? pw3 : pw4
            v1 += pw * spsi[1, j, o]; v2 += pw * spsi[2, j, o]; v3 += pw * spsi[3, j, o]
        end
        xS[1, j] = v1 + off1; xS[2, j] = v2 + off2; xS[3, j] = v3 + off3
    end
    return nothing
end

# Taper-profile acceleration.  gcoef: polynomial coefficients e_0..e_8 with rl^3/3 + I(σ) = Σ e_k σ^k, σ = (r − rl)/t.
function k_ball!(acc, X, n, c1, c2, c3, rl, ru, t, Q, e0, e1, e2, e3, e4, e5, e6, e7, e8)
    j = _tid()
    j > n && return nothing
    @inbounds begin
        dx = X[1, j] - c1; dy = X[2, j] - c2; dz = X[3, j] - c3
        r = sqrt(dx * dx + dy * dy + dz * dz)
        if r > 0f0
            f = 0f0
            if r <= rl
                f = 1f0 / 3f0
            else
                m = 0f0
                if r >= ru
                    m = Q
                else
                    s = (r - rl) / t
                    m = e0 + s * (e1 + s * (e2 + s * (e3 + s * (e4 + s * (e5 + s * (e6 + s * (e7 + s * e8)))))))
                end
                f = m / (r * r * r)
            end
            acc[1, j] += f * dx; acc[2, j] += f * dy; acc[3, j] += f * dz
        end
    end
    return nothing
end

# Far field.  R: n × nlm scratch.  atil[i] = a_i ρ0^l.  Adds g = −Σ a_i ∇R_i(x̃)/ρ0 to acc (l from lmin).
function k_far!(acc, X, n, c1, c2, c3, invrho, atil, R, lmax, lmin, ca, cb, fm, km)
    j = _tid()
    j > n && return nothing
    @inbounds begin
        x = (X[1, j] - c1) * invrho; y = (X[2, j] - c2) * invrho; z = (X[3, j] - c3) * invrho
        r2 = x * x + y * y + z * z
        R[j, 1] = 1f0
        for m in 0:lmax
            if m > 0
                f = fm[m+1]
                c0 = R[j, li(m - 1, m - 1)]
                s0 = m > 1 ? R[j, li(m - 1, -(m - 1))] : 0f0
                R[j, li(m, m)] = f * (x * c0 - y * s0)
                R[j, li(m, -m)] = f * (x * s0 + y * c0)
            end
            if m < lmax
                k = km[m+1]
                R[j, li(m + 1, m)] = k * z * R[j, li(m, m)]
                if m > 0
                    R[j, li(m + 1, -m)] = k * z * R[j, li(m, -m)]
                end
            end
            for l in m+2:lmax
                i = li(l, m); a_ = ca[i]; b_ = cb[i]
                R[j, i] = a_ * z * R[j, li(l - 1, m)] - b_ * r2 * R[j, li(l - 2, m)]
                if m > 0
                    jj = li(l, -m)
                    R[j, jj] = a_ * z * R[j, li(l - 1, -m)] - b_ * r2 * R[j, li(l - 2, -m)]
                end
            end
        end
        s2 = sqrt(2f0)
        for l in 1:lmax, m in 1:l
            R[j, li(l, m)] *= s2
            R[j, li(l, -m)] *= s2
        end
        isq2 = 1f0 / s2
        sx = 0f0; sy = 0f0; sz = 0f0
        for l in max(lmin, 1):lmax
            for m in 0:l
                kap = m < l ? sqrt(Float32((l + m) * (l - m))) : 0f0
                # Gp = −sqrt((l−m)(l−m−1)) G_{l−1,m+1}
                gpr = 0f0; gpi = 0f0
                if m + 1 <= l - 1
                    cp = -sqrt(Float32((l - m) * (l - m - 1)))
                    gpr = cp * R[j, li(l - 1, m + 1)] * isq2
                    gpi = cp * R[j, li(l - 1, -(m + 1))] * isq2
                end
                if m == 0
                    a0 = atil[li(l, 0)]
                    sx += a0 * gpr; sy += a0 * gpi; sz += a0 * kap * R[j, li(l - 1, 0)]
                else
                    cm = sqrt(Float32((l + m) * (l + m - 1)))
                    gmr = 0f0; gmi = 0f0
                    if m - 1 == 0
                        gmr = cm * R[j, li(l - 1, 0)]
                    else
                        gmr = cm * R[j, li(l - 1, m - 1)] * isq2
                        gmi = cm * R[j, li(l - 1, -(m - 1))] * isq2
                    end
                    dxr = 0.5f0 * (gpr + gmr); dxi = 0.5f0 * (gpi + gmi)
                    # dy = (Gp − Gm)/(2i):  re = Im(Gp−Gm)/2, im = −Re(Gp−Gm)/2
                    dyr = 0.5f0 * (gpi - gmi); dyi = -0.5f0 * (gpr - gmr)
                    ap = atil[li(l, m)]; am = atil[li(l, -m)]
                    sx += s2 * (ap * dxr + am * dxi)
                    sy += s2 * (ap * dyr + am * dyi)
                    if m < l
                        sz += kap * (ap * R[j, li(l - 1, m)] + am * R[j, li(l - 1, -m)])
                    end
                end
            end
        end
        acc[1, j] -= sx * invrho; acc[2, j] -= sy * invrho; acc[3, j] -= sz * invrho
    end
    return nothing
end

# --- N∪S periodic images -----------------------------------------------------------------------
@inline function _pcs_stencil(u)
    i = unsafe_trunc(Int, floor(u)); f = u - i
    return i - 1, ((1f0 - f)^3 / 6f0, (4f0 - 6f0 * f * f + 3f0 * f^3) / 6f0, (1f0 + 3f0 * f + 3f0 * f * f - 3f0 * f^3) / 6f0, f^3 / 6f0)
end

# rho3 += w·fac·PCS(x_rel/hm + frac(c3/hm)),  node index = i0 + floor(·) − 1 + (a−1)  (mod M3);  x_rel is relative to xc
function k_pcs_assign!(rho, X, W, n, xc1, xc2, xc3, ihm, f01, f02, f03, i01, i02, i03, fac, M3)
    j = _tid()
    j > n && return nothing
    @inbounds begin
        ia, wa = _pcs_stencil((X[1, j] - xc1) * ihm + f01)
        ib, wb = _pcs_stencil((X[2, j] - xc2) * ihm + f02)
        ic, wc = _pcs_stencil((X[3, j] - xc3) * ihm + f03)
        ww = (W === nothing ? 1f0 : W[j]) * fac
        for c in 1:4
            k = mod(i03 + ic + c - 1, M3) + 1
            wk = ww * wc[c]
            for b in 1:4
                jj = mod(i02 + ib + b - 1, M3) + 1
                wjk = wk * wb[b]
                for a in 1:4
                    ii = mod(i01 + ia + a - 1, M3) + 1
                    CUDA.@atomic rho[ii, jj, k] += wjk * wa[a]
                end
            end
        end
    end
    return nothing
end

@inline function _taper_w(r, R, t)
    s = (r - (R - 0.5f0 * t)) / t
    s <= 0f0 && return 1f0
    s >= 1f0 && return 0f0
    return 1f0 - s * s * s * (s * (6f0 * s - 15f0) + 10f0)
end

# rho3 −= taper_weight(|(node − c3)|; R_S, t),  c3/hm = i0 + f0
function k_profile!(rho, M3, hm, f01, f02, f03, i01, i02, i03, R, t)
    idx = _tid()
    idx > M3 * M3 * M3 && return nothing
    @inbounds begin
        i = (idx - 1) % M3; j = ((idx - 1) ÷ M3) % M3; k = (idx - 1) ÷ (M3 * M3)
        dx = (Float32(i - i01) - f01) * hm; dy = (Float32(j - i02) - f02) * hm; dz = (Float32(k - i03) - f03) * hm
        r = sqrt(dx * dx + dy * dy + dz * dz)
        rho[i+1, j+1, k+1] -= _taper_w(r, R, t)
    end
    return nothing
end

@inline function _lag6(t)
    # nodes −2..3
    w1 = -(t + 1f0) * t * (t - 1f0) * (t - 2f0) * (t - 3f0) / 120f0
    w2 = (t + 2f0) * t * (t - 1f0) * (t - 2f0) * (t - 3f0) / 24f0
    w3 = -(t + 2f0) * (t + 1f0) * (t - 1f0) * (t - 2f0) * (t - 3f0) / 12f0
    w4 = (t + 2f0) * (t + 1f0) * t * (t - 2f0) * (t - 3f0) / 12f0
    w5 = -(t + 2f0) * (t + 1f0) * t * (t - 1f0) * (t - 3f0) / 24f0
    w6 = (t + 2f0) * (t + 1f0) * t * (t - 1f0) * (t - 2f0) / 120f0
    return (w1, w2, w3, w4, w5, w6)
end

# vals[s] = Φ_L(Xq) − Φ_3L(Xq + L),  Xq = Xs + xc;  xc/hm = ic + fc
function k_sphere!(vals, Phi3, PhiL, Xs, ns, ic1, ic2, ic3, fc1, fc2, fc3, ihm, M)
    s = _tid()
    s > ns && return nothing
    @inbounds begin
        u1 = Xs[1, s] * ihm + fc1; u2 = Xs[2, s] * ihm + fc2; u3 = Xs[3, s] * ihm + fc3
        f1i = unsafe_trunc(Int, floor(u1)); f2i = unsafe_trunc(Int, floor(u2)); f3i = unsafe_trunc(Int, floor(u3))
        wx = _lag6(u1 - f1i); wy = _lag6(u2 - f2i); wz = _lag6(u3 - f3i)
        b1 = ic1 + f1i; b2 = ic2 + f2i; b3 = ic3 + f3i
        M3 = 3M
        v3 = 0f0; vL = 0f0
        for c in 1:6
            k3 = mod(b3 + c - 3 + M, M3) + 1; kL = mod(b3 + c - 3, M) + 1
            for b in 1:6
                j3 = mod(b2 + b - 3 + M, M3) + 1; jL = mod(b2 + b - 3, M) + 1
                t3 = 0f0; tL = 0f0
                for a in 1:6
                    t3 += wx[a] * Phi3[mod(b1 + a - 3 + M, M3) + 1, j3, k3]
                    tL += wx[a] * PhiL[mod(b1 + a - 3, M) + 1, jL, kL]
                end
                v3 += wz[c] * wy[b] * t3; vL += wz[c] * wy[b] * tL
            end
        end
        vals[s] = vL - v3
    end
    return nothing
end

# ================================================================================================
# state
# ================================================================================================
mutable struct PeriodicSolver
    M::Int
    G::CuF3                       # −1/k² /M³, rfft layout (M/2+1, M, M)
    pf::Any; pb::Any
    ĉ::CuArray{ComplexF32,3}
end
function PeriodicSolver(M::Int, L::Float64)
    G = zeros(Float32, M ÷ 2 + 1, M, M)
    kk(n) = 2π / L * (n <= M ÷ 2 ? n : n - M)
    for kz in 0:M-1, ky in 0:M-1, kx in 0:M÷2
        k2 = kk(kx)^2 + kk(ky)^2 + kk(kz)^2
        G[kx+1, ky+1, kz+1] = k2 == 0 ? 0f0 : Float32(-1 / k2 / M^3)
    end
    r = CUDA.zeros(Float32, M, M, M)
    pf = FFTW.plan_rfft(r)
    ĉ = CUDA.zeros(ComplexF32, M ÷ 2 + 1, M, M)
    pb = FFTW.plan_brfft(ĉ, M)
    return PeriodicSolver(M, CuArray(G), pf, pb, ĉ)
end
function solve_periodic!(out::CuF3, s::PeriodicSolver, src::CuF3)
    mul!(s.ĉ, s.pf, src)
    s.ĉ .*= s.G
    mul!(out, s.pb, s.ĉ)
    return out
end

mutable struct GPUZoom
    zr::ZL.ZoomRun
    od::Any
    n::Int; N::Int; Np::Int; nS::Int; nord::Int
    h::Float64; L::Float64; Ωm::Float64
    base::NTuple{3,Float64}
    a::Float64
    acc_valid::Bool
    x::CuMatrix{Float32}; p::CuMatrix{Float32}; acc::CuMatrix{Float32}
    WN::CuVector{Float32}              # V/h³ of zone-N particles
    rho::CuF3; pad::CuF3; ĉ::CuArray{ComplexF32,3}; Ĝ::CuF3
    pf::Any; pb::Any
    g1::CuF3; g2::CuF3; g3::CuF3
    sq::CuMatrix{Float32}; spsi::CuArray{Float32,3}; WS::CuVector{Float32}; xS::CuMatrix{Float32}
    q_c::Vector{Float64}
    # far field
    lmax::Int; lmin::Int; rho0::Float64
    ca::CuVector{Float32}; cb::CuVector{Float32}; fm::CuVector{Float32}; km::CuVector{Float32}
    atil::CuVector{Float32}; Rbuf::CuMatrix{Float32}
    prof::ZL.TaperProfile; pcoef::NTuple{9,Float32}
    # images
    img::Any
    bad::CuVector{Int32}
    # host state of the last evaluation
    xc::Vector{Float64}; origin::NTuple{3,Float64}; D::Float64
    alm_last::Vector{Float64}
    timers::Dict{Symbol,Float64}
    flags::Dict{Symbol,Bool}           # diagnostics: :ball, :far, :images (default true)
end

# polynomial for rl³/3 + I(σ), σ = (r−rl)/t :  I = t ∫0^σ (1 − S(s)) (rl + t s)² ds
function _taper_poly(p::ZL.TaperProfile)
    rl = p.rl; t = p.t
    oms = [1.0, 0, 0, -10.0, 15.0, -6.0]                 # 1 − S(s), S = 6s⁵ − 15s⁴ + 10s³
    sq = [rl^2, 2rl * t, t^2]
    c = zeros(8)
    for (i, a) in enumerate(oms), (j, b) in enumerate(sq)
        c[i+j-1] += a * b
    end
    e = zeros(9); e[1] = rl^3 / 3
    for k in 1:8
        e[k+1] = t * c[k] / k
    end
    return Tuple(Float32.(e))
end

function _make_image_state(zr::ZL.ZoomRun)
    S = zr.gen_img; L = S.L; M = S.image_mesh
    S.assign_order == 4 || error("GPU ns_images: only the PCS (order 4) assignment is implemented")
    M3 = 3M; hm = L / M
    nθ = 2S.l_max + 2; nφ = 4S.l_max + 4
    return (; L, M, M3, hm, V = S.V, lmax = S.l_max, nθ, nφ,
            rho3 = CUDA.zeros(Float32, M3, M3, M3), Phi3 = CUDA.zeros(Float32, M3, M3, M3),
            rhoL = CUDA.zeros(Float32, M, M, M), PhiL = CUDA.zeros(Float32, M, M, M),
            s3 = PeriodicSolver(M3, 3L), sL = PeriodicSolver(M, L),
            vals = CUDA.zeros(Float32, nθ * nφ), Xs = CUDA.zeros(Float32, 3, nθ * nφ))
end

"""
    gpu_zoom(zr::ZoomRun; oracle = nothing, rho0 = zr.R_N) -> GPUZoom

Move the zone-N state of the (not yet advanced) CPU `ZoomRun` `zr` to the GPU.  `oracle = (S, Sw, alm, xc, a)` replaces the
LPT zone-S elements and the table far field by the parent-N-body data (`WG/oracle` layout: `S[3,nS,step]`, `Sw[nS]`,
`alm[nlm,step]`, `xc[3,step]`, `a[step]`).  Requires `zr.parent` (parent-coordinate mode), `ns_images`-style generator image
settings and the matched-kernel isolated solver of the host run.
"""
function ZL.gpu_zoom(zr::ZL.ZoomRun; oracle = nothing, rho0 = nothing)
    zr.parent || error("gpu_zoom: parent-coordinate mode only (frame_mode = :parent)")
    sim = zr.sim
    sim.solver isa ZL.IsolatedPoisson || error("gpu_zoom: needs the CIC+FD4 isolated solver")
    sim.operator === :cic_fd4 || error("gpu_zoom: operator must be :cic_fd4")
    h = sim.h; N = sim.N[1]; n = size(sim.x, 2); Np = sim.solver.Np
    L = zr.box === nothing ? error("gpu_zoom: box size unknown") : zr.box
    o0 = sim.origin
    base = (o0[1], o0[2], o0[3])
    od = oracle
    use_od = od !== nothing
    # --- device particle state, relative to base
    x = CuArray(Float32.(sim.x .- collect(base)))
    p = CuArray(Float32.(sim.p))
    acc = CUDA.zeros(Float32, 3, n)
    WN = CuArray(Float32.(sim.V ./ h^3))
    # --- Hockney
    rho = CUDA.zeros(Float32, N, N, N)
    pad = CUDA.zeros(Float32, Np, Np, Np)
    ĉ = CUDA.zeros(ComplexF32, Np ÷ 2 + 1, Np, Np)
    Ĝ = CuArray(Float32.(sim.solver.Ĝ))
    pf = FFTW.plan_rfft(pad); pb = FFTW.plan_brfft(ĉ, Np)
    g1 = CUDA.zeros(Float32, N, N, N); g2 = similar(g1); g3 = similar(g1)
    # --- shell
    q_c = zr.q_c
    if use_od
        nS = size(od.S, 2)
        sq = CUDA.zeros(Float32, 3, 0); spsi = CUDA.zeros(Float32, 3, 0, 0); nord = 0
        WS = CuArray(Float32.(od.Sw))
    else
        nS = length(zr.shell_V)
        nord = length(zr.shell_psi)
        nord <= 4 || error("gpu_zoom: at most 4 LPT orders")
        qrel = Matrix{Float64}(undef, 3, nS)
        for j in 1:nS, c in 1:3
            qrel[c, j] = ZL._zl_minimg(zr.shell_q[c, j] - q_c[c], L)
        end
        sq = CuArray(Float32.(qrel))
        spsi = CuArray(Float32.(cat((reshape(ps, 3, nS, 1) for ps in zr.shell_psi)...; dims = 3)))
        WS = CuArray(Float32.(zr.shell_V .* zr.shell_W ./ h^3))
    end
    xS = CUDA.zeros(Float32, 3, nS)
    # --- far field
    lmax = zr.lmax_far
    tab = ZL.harm_table(lmax)
    r0 = rho0 === nothing ? zr.R_N : Float64(rho0)
    prof = ZL.TaperProfile(zr.R_S, zr.taper_t)
    pcoef = _taper_poly(prof)
    # check the closed-form polynomial against the host quadrature at ru
    abs(sum(pcoef) - prof.Q) < 1e-5 * abs(prof.Q) || error("taper polynomial mismatch: $(sum(pcoef)) vs $(prof.Q)")
    img = zr.ns_images ? _make_image_state(zr) : nothing
    gz = GPUZoom(zr, od, n, N, Np, nS, nord, h, L, zr.Ωm, base, sim.a, false, x, p, acc, WN, rho, pad, ĉ, Ĝ, pf, pb, g1, g2, g3,
                 sq, spsi, WS, xS, copy(q_c), lmax, zr.lmin_far, r0,
                 CuArray(Float32.(tab.ca)), CuArray(Float32.(tab.cb)), CuArray(Float32.(tab.fm)), CuArray(Float32.(tab.km)),
                 CUDA.zeros(Float32, ZL.nlm(lmax)), CUDA.zeros(Float32, n, ZL.nlm(lmax)),
                 prof, pcoef, img, CUDA.zeros(Int32, 1), zeros(3), o0, 0.0, zeros(ZL.nlm(lmax)),
                 Dict{Symbol,Float64}(), Dict{Symbol,Bool}(:ball => true, :far => true, :images => true))
    return gz
end

_blocks(n) = cld(n, 128)

# ================================================================================================
# one force evaluation
# ================================================================================================
function _host_state(gz::GPUZoom, a)
    zr = gz.zr
    D, dDda, xc, dxc, ddxc = ZL._g_frame_state(zr, a)
    return D, xc
end

function ZL.gpu_compute_accel!(gz::GPUZoom, a = gz.a)
    zr = gz.zr; h = gz.h; N = gz.N; n = gz.n; L = gz.L
    tm(sym, t0) = (gz.timers[sym] = get(gz.timers, sym, 0.0) + (time() - t0))
    t0 = time()
    # ---- host: frame, mesh origin
    D, xc, od, kstep = gz.D, gz.xc, gz.od, 0
    if gz.od === nothing
        D, xc = _host_state(gz, a)
    else
        kstep = argmin(abs.(gz.od.a .- a)); abs(gz.od.a[kstep] - a) <= 1e-12 * a || error("oracle: no data at a = $a")
        D = ZL.growth_at(zr.growth, a)[1]; xc = Vector{Float64}(gz.od.xc[:, kstep])
    end
    org = ntuple(c -> round(Int, xc[c] / h - (N - 1) / 2) * h, 3)
    gz.xc = xc; gz.origin = org; gz.D = D
    base = gz.base
    orel = Float32.(org .- base); xcrel = Float32.(xc .- collect(base))
    # ---- zone-S positions (device)
    if od === nothing
        dq = ntuple(c -> ZL._zl_minimg(gz.q_c[c] - xc[c], L), 3)
        off = Float32.((xc .- collect(base)) .+ collect(dq))
        pw = ntuple(o -> Float32(D^o), 4)
        @cuda threads = 128 blocks = _blocks(gz.nS) k_shell!(gz.xS, gz.sq, gz.spsi, gz.nS, gz.nord, pw[1], pw[2], pw[3], pw[4], off[1], off[2], off[3])
    else
        xs = Matrix{Float64}(undef, 3, gz.nS)
        S = gz.od.S
        @inbounds for j in 1:gz.nS, c in 1:3
            xs[c, j] = xc[c] + ZL._zl_minimg(S[c, j, kstep] - xc[c], L) - base[c]
        end
        copyto!(gz.xS, Float32.(xs))
    end
    # ---- far-field coefficients: table (or oracle) + periodic images of N∪S
    lmax = gz.lmax
    if od === nothing
        av = zeros(size(zr.table.alm, 1)); ZL.eval!(av, zr.atab, D)
        alm = av[1:ZL.nlm(lmax)]
    else
        alm = Vector{Float64}(gz.od.alm[1:ZL.nlm(lmax), kstep])
    end
    if gz.img !== nothing && gz.flags[:images]
        alm = alm .+ _ns_images_gpu(gz, xc, xcrel)
    end
    gz.alm_last = alm
    at = Float64.(alm)
    for l in 0:lmax, m in -l:l
        at[ZL.lm_index(l, m)] *= gz.rho0^l
    end
    copyto!(gz.atil, Float32.(at))
    tm(:prep, t0)
    # ---- deposit
    t0 = time()
    fill!(gz.rho, 0f0); fill!(gz.bad, Int32(0))
    invh = Float32(1 / h)
    @cuda threads = 128 blocks = _blocks(n) k_deposit!(gz.rho, gz.x, gz.WN, n, orel[1], orel[2], orel[3], invh, N, gz.bad)
    @cuda threads = 128 blocks = _blocks(gz.nS) k_deposit!(gz.rho, gz.xS, gz.WS, gz.nS, orel[1], orel[2], orel[3], invh, N, gz.bad)
    if Array(gz.bad)[1] > 0
        error("GPUZoom: $(Array(gz.bad)[1]) particle/element(s) outside the open grid at a = $a")
    end
    # ---- Hockney solve
    fill!(gz.pad, 0f0)
    gz.pad[1:N, 1:N, 1:N] .= gz.rho
    mul!(gz.ĉ, gz.pf, gz.pad)
    gz.ĉ .*= gz.Ĝ
    mul!(gz.pad, gz.pb, gz.ĉ)
    @cuda threads = 128 blocks = cld(N^3, 128) k_grad!(gz.g1, gz.g2, gz.g3, gz.pad, N, gz.Np, Float32(1 / (12h)))
    fill!(gz.bad, Int32(0))
    @cuda threads = 128 blocks = _blocks(n) k_interp!(gz.acc, gz.g1, gz.g2, gz.g3, gz.x, n, orel[1], orel[2], orel[3], invh, N, gz.bad)
    # ---- analytic taper profile (hole) and far field
    pr = gz.prof; pc = gz.pcoef
    gz.flags[:ball] && @cuda threads = 128 blocks = _blocks(n) k_ball!(gz.acc, gz.x, n, xcrel[1], xcrel[2], xcrel[3], Float32(pr.rl), Float32(pr.ru), Float32(pr.t), Float32(pr.Q),
                                                    pc[1], pc[2], pc[3], pc[4], pc[5], pc[6], pc[7], pc[8], pc[9])
    if lmax >= gz.lmin && gz.flags[:far]
        tb = ZL.harm_table(lmax)
        @cuda threads = 128 blocks = _blocks(n) k_far!(gz.acc, gz.x, n, xcrel[1], xcrel[2], xcrel[3], Float32(1 / gz.rho0), gz.atil, gz.Rbuf, lmax, gz.lmin,
                                                       gz.ca, gz.cb, gz.fm, gz.km)
    end
    CUDA.synchronize()
    Array(gz.bad)[1] > 0 && error("GPUZoom: particle(s) outside the open grid during interpolation at a = $a")
    tm(:force, t0)
    gz.acc_valid = true
    return gz.acc
end

# periodic images of N∪S -> a_ns (host Float64, length (lmax+1)²)
function _ns_images_gpu(gz::GPUZoom, xc, xcrel)
    I = gz.img; L = I.L; M = I.M; M3 = I.M3; hm = I.hm; ihm = Float32(1 / hm)
    xcr = Float32.(xcrel)
    # Rp = max |x_N − xc| + h
    d = gz.x .- reshape(CuArray(xcr), 3, 1)
    rN = sqrt(Float64(maximum(sum(abs2, d; dims = 1))))
    Rp = rN + gz.h
    c3 = xc .+ L
    i0 = floor.(Int, c3 ./ hm); f0 = Float32.(c3 ./ hm .- i0)
    fill!(I.rho3, 0f0)
    fac = Float32(I.V / hm^3)
    @cuda threads = 128 blocks = _blocks(gz.n) k_pcs_assign!(I.rho3, gz.x, nothing, gz.n, xcr[1], xcr[2], xcr[3], ihm, f0[1], f0[2], f0[3], i0[1], i0[2], i0[3], fac, M3)
    @cuda threads = 128 blocks = _blocks(gz.nS) k_pcs_assign!(I.rho3, gz.xS, gz.WS, gz.nS, xcr[1], xcr[2], xcr[3], ihm, f0[1], f0[2], f0[3], i0[1], i0[2], i0[3], fac, M3)
    @cuda threads = 128 blocks = cld(M3^3, 128) k_profile!(I.rho3, M3, Float32(hm), f0[1], f0[2], f0[3], i0[1], i0[2], i0[3], Float32(gz.zr.R_S), Float32(gz.zr.taper_t))
    solve_periodic!(I.Phi3, I.s3, I.rho3)
    # fold the (rho − prof) source onto the L mesh
    I.rhoL .= dropdims(sum(reshape(I.rho3, M, 3, M, 3, M, 3); dims = (2, 4, 6)); dims = (2, 4, 6))
    solve_periodic!(I.PhiL, I.sL, I.rhoL)
    # sphere sampling
    Xs, _ = ZL.sphere_quadrature(Rp, I.nθ, I.nφ)
    copyto!(I.Xs, Float32.(Xs))
    ic = floor.(Int, xc ./ hm); fc = Float32.(xc ./ hm .- ic)
    ns = I.nθ * I.nφ
    @cuda threads = 128 blocks = cld(ns, 128) k_sphere!(I.vals, I.Phi3, I.PhiL, I.Xs, ns, ic[1], ic[2], ic[3], fc[1], fc[2], fc[3], ihm, M)
    vals = Array(I.vals)
    return ZL.project_sphere(reshape(Float64.(vals), I.nθ, I.nφ), Rp; lmax = I.lmax)
end

# ================================================================================================
# KDK
# ================================================================================================
function ZL.gpu_step!(gz::GPUZoom, a_next)
    a = gz.a
    a_next > a || error("gpu_step!: a_next must exceed a")
    gz.acc_valid || ZL.gpu_compute_accel!(gz, a)
    am = sqrt(a * a_next); Ωm = gz.Ωm; k = 1.5 * Ωm
    t0 = time()
    gz.p .+= Float32(k * ZL.kick_factor(a, am, Ωm)) .* gz.acc
    gz.x .+= Float32(ZL.drift_factor(a, a_next, Ωm)) .* gz.p
    gz.timers[:kdk] = get(gz.timers, :kdk, 0.0) + (time() - t0)
    ZL.gpu_compute_accel!(gz, a_next)
    gz.p .+= Float32(k * ZL.kick_factor(am, a_next, Ωm)) .* gz.acc
    gz.a = a_next
    return gz
end

function ZL.gpu_run!(gz::GPUZoom, a_list; callback = nothing)
    for (i, an) in enumerate(a_list)
        an <= gz.a && continue
        ZL.gpu_step!(gz, an)
        CUDA.synchronize()
        callback === nothing || callback(gz, i)
    end
    return gz
end

# ---- outputs (host Float64)
function ZL.gpu_positions(gz::GPUZoom; wrap::Bool = true)
    x = Float64.(Array(gz.x)) .+ collect(gz.base)
    wrap && (x .= mod.(x, gz.L))
    return x
end
ZL.gpu_momenta(gz::GPUZoom) = Float64.(Array(gz.p))
ZL.gpu_accel(gz::GPUZoom) = Float64.(Array(gz.acc))
"Positions relative to the current x_c (parent frame minus x_c)"
ZL.gpu_rel_positions(gz::GPUZoom) = ZL.gpu_positions(gz; wrap = false) .- gz.xc
"xc, S positions (host Float64, parent frame) of the last evaluation — for diagnostics"
ZL.gpu_shell_positions(gz::GPUZoom) = Float64.(Array(gz.xS)) .+ collect(gz.base)
ZL.gpu_weights_S(gz::GPUZoom) = Float64.(Array(gz.WS))
ZL.gpu_memory_bytes(gz::GPUZoom) = CUDA.total_memory() - CUDA.free_memory()

# ================================================================================================
# Periodic multi-mass PM (T3, WP-J): the same operator as the CPU `PMSim(mode = :periodic, operator = :cic_fd4)`:
# CIC deposit with per-particle weights W_j = V_j/h³, periodic −1/k² (CUFFT R2C/C2R, continuous kernel, k = 0 dropped),
# 4th-order FD gradient, CIC interpolation, KDK with the same Gauss-Legendre kick/drift factors.
# PRECISION.  Float32 throughout.  Positions are stored in MESH units u = x/h ∈ [0, N) as a Float32 pair (hi, lo): `hi` is the
# wrapped mesh-relative position and `lo` the compensated (two-sum) residual of every drift, so the position accumulates
# to ≈ 1e-9 cell instead of the 1.5e-5 cell spacing of Float32 near 256.  Momenta, accelerations, ρ and Φ are plain Float32.
# DETERMINISM.  Float32 atomics in the deposit => last-bit run-to-run differences.
# ================================================================================================
function k_pdeposit!(rho, Xh, Xl, W, n, N)
    j = _tid()
    j > n && return nothing
    @inbounds begin
        u1 = Xh[1, j]; u2 = Xh[2, j]; u3 = Xh[3, j]
        i1 = unsafe_trunc(Int, floor(u1)); i2 = unsafe_trunc(Int, floor(u2)); i3 = unsafe_trunc(Int, floor(u3))
        fx = (u1 - i1) + Xl[1, j]; fy = (u2 - i2) + Xl[2, j]; fz = (u3 - i3) + Xl[3, j]
        gx = 1f0 - fx; gy = 1f0 - fy; gz = 1f0 - fz
        ax = mod(i1, N) + 1; ay = mod(i2, N) + 1; az = mod(i3, N) + 1
        bx = ax == N ? 1 : ax + 1; by = ay == N ? 1 : ay + 1; bz = az == N ? 1 : az + 1
        w = W[j]
        CUDA.@atomic rho[ax, ay, az] += w * gx * gy * gz
        CUDA.@atomic rho[bx, ay, az] += w * fx * gy * gz
        CUDA.@atomic rho[ax, by, az] += w * gx * fy * gz
        CUDA.@atomic rho[bx, by, az] += w * fx * fy * gz
        CUDA.@atomic rho[ax, ay, bz] += w * gx * gy * fz
        CUDA.@atomic rho[bx, ay, bz] += w * fx * gy * fz
        CUDA.@atomic rho[ax, by, bz] += w * gx * fy * fz
        CUDA.@atomic rho[bx, by, bz] += w * fx * fy * fz
    end
    return nothing
end

function k_pinterp!(acc, g1, g2, g3, Xh, Xl, n, N)
    j = _tid()
    j > n && return nothing
    @inbounds begin
        u1 = Xh[1, j]; u2 = Xh[2, j]; u3 = Xh[3, j]
        i1 = unsafe_trunc(Int, floor(u1)); i2 = unsafe_trunc(Int, floor(u2)); i3 = unsafe_trunc(Int, floor(u3))
        fx = (u1 - i1) + Xl[1, j]; fy = (u2 - i2) + Xl[2, j]; fz = (u3 - i3) + Xl[3, j]
        gx = 1f0 - fx; gy = 1f0 - fy; gz = 1f0 - fz
        ax = mod(i1, N) + 1; ay = mod(i2, N) + 1; az = mod(i3, N) + 1
        bx = ax == N ? 1 : ax + 1; by = ay == N ? 1 : ay + 1; bz = az == N ? 1 : az + 1
        w000 = gx * gy * gz; w100 = fx * gy * gz; w010 = gx * fy * gz; w110 = fx * fy * gz
        w001 = gx * gy * fz; w101 = fx * gy * fz; w011 = gx * fy * fz; w111 = fx * fy * fz
        acc[1, j] = w000 * g1[ax, ay, az] + w100 * g1[bx, ay, az] + w010 * g1[ax, by, az] + w110 * g1[bx, by, az] +
                    w001 * g1[ax, ay, bz] + w101 * g1[bx, ay, bz] + w011 * g1[ax, by, bz] + w111 * g1[bx, by, bz]
        acc[2, j] = w000 * g2[ax, ay, az] + w100 * g2[bx, ay, az] + w010 * g2[ax, by, az] + w110 * g2[bx, by, az] +
                    w001 * g2[ax, ay, bz] + w101 * g2[bx, ay, bz] + w011 * g2[ax, by, bz] + w111 * g2[bx, by, bz]
        acc[3, j] = w000 * g3[ax, ay, az] + w100 * g3[bx, ay, az] + w010 * g3[ax, by, az] + w110 * g3[bx, by, az] +
                    w001 * g3[ax, ay, bz] + w101 * g3[bx, ay, bz] + w011 * g3[ax, by, bz] + w111 * g3[bx, by, bz]
    end
    return nothing
end

# compensated periodic drift  u += fac·p  (fac in mesh units per unit p)
function k_pdrift!(Xh, Xl, P, n, fac, Nf)
    j = _tid()
    j > n && return nothing
    @inbounds for c in 1:3
        t = fac * P[c, j] + Xl[c, j]
        xh = Xh[c, j]
        s = xh + t
        z = s - xh
        lo = t - z
        if s >= Nf
            s -= Nf
        elseif s < 0f0
            s += Nf
        end
        Xh[c, j] = s; Xl[c, j] = lo
    end
    return nothing
end

mutable struct GPUPeriodic
    n::Int; N::Int; h::Float64; L::Float64; Ωm::Float64; a::Float64
    Xh::CuMatrix{Float32}; Xl::CuMatrix{Float32}; p::CuMatrix{Float32}; acc::CuMatrix{Float32}
    W::CuVector{Float32}
    rho::CuF3; phi::CuF3; g1::CuF3; g2::CuF3; g3::CuF3
    solver::PeriodicSolver
    acc_valid::Bool
    timers::Dict{Symbol,Float64}
end

"""
    gpu_periodic(x, p, V; N, L, Ωm, a) -> GPUPeriodic

Periodic multi-mass PM on the GPU.  `x` (3×n, comoving h⁻¹Mpc, any wrapping), `p` (3×n, p = a²dx/dt with H0 = 1) and the volume
weights `V` (ΣV = L³ for a full box; ρ/ρ̄ = Σ V_j δ_D) as for `PMSim(mode = :periodic)`; mesh N³, h = L/N, mesh origin 0.
"""
function ZL.gpu_periodic(x::AbstractMatrix, p::AbstractMatrix, V::AbstractVector; N::Int, L::Real, Ωm::Real, a::Real)
    n = size(x, 2); h = L / N
    size(x, 1) == 3 && size(p) == size(x) && length(V) == n || error("x,p must be 3×n, V length n")
    u = mod.(Float64.(x) ./ h, N)
    uh = Float32.(u); ul = Float32.(u .- Float64.(uh))
    uh .= ifelse.(uh .>= Float32(N), uh .- Float32(N), uh)       # Float32 rounding can give exactly N
    solver = PeriodicSolver(N, Float64(L))
    GPUPeriodic(n, N, h, Float64(L), Float64(Ωm), Float64(a), CuArray(uh), CuArray(ul), CuArray(Float32.(p)), CUDA.zeros(Float32, 3, n),
                CuArray(Float32.(V ./ h^3)), CUDA.zeros(Float32, N, N, N), CUDA.zeros(Float32, N, N, N),
                CUDA.zeros(Float32, N, N, N), CUDA.zeros(Float32, N, N, N), CUDA.zeros(Float32, N, N, N),
                solver, false, Dict{Symbol,Float64}())
end

function ZL.gpu_compute_accel!(g::GPUPeriodic, a = g.a)
    N = g.N; n = g.n
    t0 = time()
    fill!(g.rho, 0f0)
    @cuda threads = 128 blocks = _blocks(n) k_pdeposit!(g.rho, g.Xh, g.Xl, g.W, n, N)
    solve_periodic!(g.phi, g.solver, g.rho)
    @cuda threads = 128 blocks = cld(N^3, 128) k_grad!(g.g1, g.g2, g.g3, g.phi, N, N, Float32(1 / (12g.h)))
    @cuda threads = 128 blocks = _blocks(n) k_pinterp!(g.acc, g.g1, g.g2, g.g3, g.Xh, g.Xl, n, N)
    CUDA.synchronize()
    g.timers[:force] = get(g.timers, :force, 0.0) + (time() - t0)
    g.acc_valid = true
    return g.acc
end

function ZL.gpu_periodic_step!(g::GPUPeriodic, a_next)
    a = g.a
    a_next > a || error("gpu_periodic_step!: a_next must exceed a")
    g.acc_valid || ZL.gpu_compute_accel!(g, a)
    am = sqrt(a * a_next); Ωm = g.Ωm; k = 1.5 * Ωm
    g.p .+= Float32(k * ZL.kick_factor(a, am, Ωm)) .* g.acc
    @cuda threads = 128 blocks = _blocks(g.n) k_pdrift!(g.Xh, g.Xl, g.p, g.n, Float32(ZL.drift_factor(a, a_next, Ωm) / g.h), Float32(g.N))
    ZL.gpu_compute_accel!(g, a_next)
    g.p .+= Float32(k * ZL.kick_factor(am, a_next, Ωm)) .* g.acc
    g.a = a_next
    return g
end

function ZL.gpu_periodic_run!(g::GPUPeriodic, a_list; callback = nothing)
    for (i, an) in enumerate(a_list)
        an <= g.a && continue
        ZL.gpu_periodic_step!(g, an)
        CUDA.synchronize()
        callback === nothing || callback(g, i)
    end
    return g
end

"Host Float64 positions in [0, L) (hi + lo)."
function ZL.gpu_periodic_positions(g::GPUPeriodic)
    u = Float64.(Array(g.Xh)) .+ Float64.(Array(g.Xl))
    return mod.(u, g.N) .* g.h
end
ZL.gpu_periodic_momenta(g::GPUPeriodic) = Float64.(Array(g.p))
ZL.gpu_periodic_accel(g::GPUPeriodic) = Float64.(Array(g.acc))

end # module
