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

# IC-fast 5: cuFFT work-area sizes of DeepDisp's resident solve plans (DeepDisp.CUFFT_WORK; see deepdisp_ka.jl _iso_card_ok), from cufftEstimateMany
# with the layouts CUDA.jl uses: pruned = 2-D R2C / C2R over dims (1, 2) of the (P1, P2, n3) data planes (batch n3) + the 1-D C2C along dim 3 of the
# (P1/2+1, P2, P3) half spectrum (stride (P1/2+1) P2, batch (P1/2+1) P2), forward and inverse; full = the 3-D R2C and C2R.  Cached per (T, P, n3, pruned).
const _WORK_CACHE = Dict{Any,Float64}()
function _cufft_est(rank, n::Vector{Cint}, istride, idist, ostride, odist, typ, batch)
    ws = Ref{Csize_t}(0)
    CUDA.CUFFT.cufftEstimateMany(Cint(rank), n, C_NULL, Cint(istride), Cint(idist), C_NULL, Cint(ostride), Cint(odist), typ, Cint(batch), ws)
    return Float64(ws[])
end
function cufft_work(T, P, n3, pruned)
    get!(_WORK_CACHE, (T, P, n3, pruned)) do
        C = CUDA.CUFFT
        r2c = T == Float32 ? C.CUFFT_R2C : C.CUFFT_D2Z; c2r = T == Float32 ? C.CUFFT_C2R : C.CUFFT_Z2D; c2c = T == Float32 ? C.CUFFT_C2C : C.CUFFT_Z2Z
        hP = P[1] ÷ 2 + 1
        if pruned
            n2 = Cint[P[2], P[1]]
            w = _cufft_est(2, n2, 1, P[1] * P[2], 1, hP * P[2], r2c, n3) + _cufft_est(2, n2, 1, hP * P[2], 1, P[1] * P[2], c2r, n3)
            n1 = Cint[P[3]]
            return w + 2 * _cufft_est(1, n1, hP * P[2], 1, hP * P[2], 1, c2c, hP * P[2])
        else
            n3d = Cint[P[3], P[2], P[1]]
            return _cufft_est(3, n3d, 1, 0, 1, 0, r2c, 1) + _cufft_est(3, n3d, 1, 0, 1, 0, c2r, 1)      # (batch 1: the dists are unused)
        end
    end
end
function __init__()
    ZL.DeepDisp.CUFFT_WORK[] = (T, P, n3, pruned) -> (CUDA.functional() ? cufft_work(T, Tuple(P), n3, pruned) : 0.0)
    ZL.DeepDisp.KA_CARD[] = () -> (CUDA.functional() ? Float64(CUDA.total_memory()) : Inf)
end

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
    a = ZL.project_sphere(reshape(Float64.(vals), I.nθ, I.nφ), Rp; lmax = I.lmax)
    if ZL.IMAGE_DIPOLE_FIX[]      # tin-foil dipole field of the 3L stand-in (generator.jl `_add_image_dipole!`)
        dN = Float64.(Array(d)); dS = Float64.(Array(gz.xS .- reshape(CuArray(xcr), 3, 1)))
        pdip = I.V .* (vec(sum(dN; dims = 2)) .+ dS * Float64.(Array(gz.WS)))
        ZL._add_image_dipole!(a, pdip, L)
    end
    return a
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
    lin::Any
end

"""
    gpu_periodic(x, p, V; N, L, Ωm, a) -> GPUPeriodic

Periodic multi-mass PM on the GPU.  `x` (3×n, comoving h⁻¹Mpc, any wrapping), `p` (3×n, p = a²dx/dt with H0 = 1) and the volume
weights `V` (ΣV = L³ for a full box; ρ/ρ̄ = Σ V_j δ_D) as for `PMSim(mode = :periodic)`; mesh N³, h = L/N, mesh origin 0.
"""
function ZL.gpu_periodic(x::AbstractMatrix, p::AbstractMatrix, V::AbstractVector; N::Int, L::Real, Ωm::Real, a::Real, lin = nothing)
    n = size(x, 2); h = L / N
    size(x, 1) == 3 && size(p) == size(x) && length(V) == n || error("x,p must be 3×n, V length n")
    u = mod.(Float64.(x) ./ h, N)
    uh = Float32.(u); ul = Float32.(u .- Float64.(uh))
    uh .= ifelse.(uh .>= Float32(N), uh .- Float32(N), uh)       # Float32 rounding can give exactly N
    solver = PeriodicSolver(N, Float64(L))
    GPUPeriodic(n, N, h, Float64(L), Float64(Ωm), Float64(a), CuArray(uh), CuArray(ul), CuArray(Float32.(p)), CUDA.zeros(Float32, 3, n),
                CuArray(Float32.(V ./ h^3)), CUDA.zeros(Float32, N, N, N), CUDA.zeros(Float32, N, N, N),
                CUDA.zeros(Float32, N, N, N), CUDA.zeros(Float32, N, N, N), CUDA.zeros(Float32, N, N, N),
                solver, false, Dict{Symbol,Float64}(), lin)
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
    am = sqrt(a * a_next); Ωm = g.Ωm; lin = g.lin
    g.p .+= Float32(ZL._kdk_kick(lin, Ωm, a, am)) .* g.acc
    @cuda threads = 128 blocks = _blocks(g.n) k_pdrift!(g.Xh, g.Xl, g.p, g.n, Float32(ZL._kdk_drift(lin, Ωm, a, a_next) / g.h), Float32(g.N))
    ZL.gpu_compute_accel!(g, a_next)
    g.p .+= Float32(ZL._kdk_kick(lin, Ωm, am, a_next)) .* g.acc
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


# ================================================================================================
# TABLE GENERATOR (WP-K, ADR-0007 "T0 generator GPU port"):  generate_table(...; device = :gpu)
# ================================================================================================
# The far field a_lm(D) of the zone-F elements, per D node, in Float32 on the device:
#   (i)  direct interior multipole sum of the inner elements (s < R_out): one warp per chunk, lane m = one azimuthal order,
#        irregular solid-harmonic recurrence in l, shared-memory accumulators, per-chunk partial sums reduced on the host in Float64
#        (x̃ = x/ρ0 scaling keeps r̃^-(l+1) in range at l = 24)                                        -> k_gen_direct!
#   (ii) periodic remainder: PCS deposit of (1−W_S)(1−T_out) on an M³ mesh, minus the B-spline-smoothed analytic profile,
#        CUFFT Poisson solve (in place), 6-point Lagrange sampling on the projection sphere        -> k_gen_dep_rem!, k_gen_profile!, k_sphere1!
#   (iii) image correction Φ_per,L − Φ_per,3L of the inner part (image_mesh = 48 → 144³ and 48³)    -> k_gen_dep_inner!, k_gen_profile!, k_sphere!
# Element positions are never stored: x_j − x_c = h(n_j + g) + Σ_n Dⁿ(ψ_n,j) − shift is rebuilt in every kernel from the lattice index
# (n_j an exact integer, g the fractional offset of q_c), the Float32 shapes (Np³×3 per order) and the host Float64 frame.
# Only the l ≤ l_max projection of the ≈ 5000 sphere values and the frame stay on the host in Float64.
struct GenP
    Np::Int
    hf::Float32
    Ic1::Int; Ic2::Int; Ic3::Int            # floor(q_c / h)
    g1::Float32; g2::Float32; g3::Float32   # offset/2 − frac(q_c/h)
    sh1::Float32; sh2::Float32; sh3::Float32  # x_c − q_c  (frame shift)
    d1::Float32; d2::Float32; d3::Float32   # Dⁿ for n = 1, 2, 3 (0 beyond the LPT order)
    S2hi::Float32; S2lo::Float32; Sc::Float32   # inner edge of the S/F taper, R_S − t/2, in cells: (·)² as hi + lo, and the value
    O2hi::Float32; O2lo::Float32; Oc::Float32   # inner edge of the T_out taper, R_out − t_out/2
end

# Taper weight from the signed distance d = r − (R − t/2) to the inner edge:  1 − smootherstep(d/t)
@inline function _taper_d(d, t)
    s = d / t
    s <= 0f0 && return 1f0
    s >= 1f0 && return 0f0
    return 1f0 - s * s * s * (s * (6f0 * s - 15f0) + 10f0)
end

# s and its signed distances to the two taper edges, from the exact integer lattice offsets (n) and the small fractional offsets (g):
#   s² = h²(N2 + c2),  N2 = n·n exact,  c2 = 2 n·g + g·g;   s − R_edge = h (N2 − R_c² + c2)/(s_c + R_c)  (difference of squares: no Float32
#   cancellation at |s| ~ 10²h).  Without this the taper weights carry δw ~ ULP(s)/t random errors that add up in the cancelling direct sum.
@inline function _gen_dist(n1::Int, n2::Int, n3::Int, a1, a2, a3, g1, g2, g3, p::GenP)
    N2 = Float32(n1 * n1 + n2 * n2 + n3 * n3)
    c2 = 2f0 * (Float32(n1) * g1 + Float32(n2) * g2 + Float32(n3) * g3) + g1 * g1 + g2 * g2 + g3 * g3
    sc = sqrt(N2 + c2)
    dS = p.hf * (((N2 - p.S2hi) - p.S2lo) + c2) / (sc + p.Sc)
    dO = p.hf * (((N2 - p.O2hi) - p.O2lo) + c2) / (sc + p.Oc)
    return p.hf * sc, dS, dO
end

# h(n + g) + (q − sh) with a single final rounding: n + g by two-sum, the product by fma
@inline function _comp_pos(n::Int, g, hf, q, sh)
    nf = Float32(n)
    s1 = nf + g
    bb = s1 - nf
    e1 = (nf - (s1 - bb)) + (g - bb)
    pp = hf * s1
    pe = fma(hf, s1, -pp)
    return pp + (pe + hf * e1 + (q - sh))
end

# (x_j − x_c, Lagrangian distance s_j) of lattice element e0 (0-based linear index, i fastest)
@inline function _gen_elem(e0::Int, p::GenP, P1, P2, P3)
    Np = p.Np
    i = e0 % Np; j = (e0 ÷ Np) % Np; k = e0 ÷ (Np * Np)
    n1 = i - p.Ic1; n1 -= Np * unsafe_trunc(Int, round((Float32(n1) + p.g1) / Np))
    n2 = j - p.Ic2; n2 -= Np * unsafe_trunc(Int, round((Float32(n2) + p.g2) / Np))
    n3 = k - p.Ic3; n3 -= Np * unsafe_trunc(Int, round((Float32(n3) + p.g3) / Np))
    a1 = Float32(n1) + p.g1; a2 = Float32(n2) + p.g2; a3 = Float32(n3) + p.g3
    s, dS, dO = _gen_dist(n1, n2, n3, a1, a2, a3, p.g1, p.g2, p.g3, p)
    @inbounds begin
        e = e0 + 1
        x = _comp_pos(n1, p.g1, p.hf, p.d1 * P1[e, 1] + p.d2 * P2[e, 1] + p.d3 * P3[e, 1], p.sh1)
        y = _comp_pos(n2, p.g2, p.hf, p.d1 * P1[e, 2] + p.d2 * P2[e, 2] + p.d3 * P3[e, 2], p.sh2)
        z = _comp_pos(n3, p.g3, p.hf, p.d1 * P1[e, 3] + p.d2 * P2[e, 3] + p.d3 * P3[e, 3], p.sh3)
    end
    return x, y, z, s, dS, dO
end

# same element, plus the mesh coordinates split into an exact integer part and a small fractional part (no Float32 rounding at |u| ~ 10²-10³):
#   u_c = (x_c)/hm + (i0 + f0) = [i0 + fld(n_c Mr, Np)] + [ (n_c Mr mod Np)/Np + g_c Mr/Np + ψ'_c/hm + f0 ],   hm = L/Mr·(Mr/Mr) , Mr/Np = h/hm
@inline function _gen_cells(e0::Int, p::GenP, P1, P2, P3, Mr::Int, ihm, i01, i02, i03, f01, f02, f03)
    Np = p.Np
    i = e0 % Np; j = (e0 ÷ Np) % Np; k = e0 ÷ (Np * Np)
    n1 = i - p.Ic1; n1 -= Np * unsafe_trunc(Int, round((Float32(n1) + p.g1) / Np))
    n2 = j - p.Ic2; n2 -= Np * unsafe_trunc(Int, round((Float32(n2) + p.g2) / Np))
    n3 = k - p.Ic3; n3 -= Np * unsafe_trunc(Int, round((Float32(n3) + p.g3) / Np))
    a1 = Float32(n1) + p.g1; a2 = Float32(n2) + p.g2; a3 = Float32(n3) + p.g3
    s, dS, dO = _gen_dist(n1, n2, n3, a1, a2, a3, p.g1, p.g2, p.g3, p)
    ratio = Float32(Mr) / Float32(Np)
    @inbounds begin
        e = e0 + 1
        q1 = (p.d1 * P1[e, 1] + p.d2 * P2[e, 1] + p.d3 * P3[e, 1]) - p.sh1
        q2 = (p.d1 * P1[e, 2] + p.d2 * P2[e, 2] + p.d3 * P3[e, 2]) - p.sh2
        q3 = (p.d1 * P1[e, 3] + p.d2 * P2[e, 3] + p.d3 * P3[e, 3]) - p.sh3
    end
    x = p.hf * a1 + q1; y = p.hf * a2 + q2; z = p.hf * a3 + q3
    m1 = n1 * Mr; b1 = fld(m1, Np); r1 = m1 - b1 * Np
    m2 = n2 * Mr; b2 = fld(m2, Np); r2 = m2 - b2 * Np
    m3 = n3 * Mr; b3 = fld(m3, Np); r3 = m3 - b3 * Np
    u1 = Float32(r1) / Np + p.g1 * ratio + q1 * ihm + f01
    u2 = Float32(r2) / Np + p.g2 * ratio + q2 * ihm + f02
    u3 = Float32(r3) / Np + p.g3 * ratio + q3 * ihm + f03
    return x, y, z, s, dS, dO, i01 + b1, i02 + b2, i03 + b3, u1, u2, u3
end

# list builder: flag = 1 for inner elements (W_F·T_out > 0), 2 for remainder-only
function k_gen_flags!(flag, n, p::GenP, t, to)
    e0 = _tid() - 1
    e0 >= n && return nothing
    Np = p.Np
    i = e0 % Np; j = (e0 ÷ Np) % Np; k = e0 ÷ (Np * Np)
    n1 = i - p.Ic1; n1 -= Np * unsafe_trunc(Int, round((Float32(n1) + p.g1) / Np))
    n2 = j - p.Ic2; n2 -= Np * unsafe_trunc(Int, round((Float32(n2) + p.g2) / Np))
    n3 = k - p.Ic3; n3 -= Np * unsafe_trunc(Int, round((Float32(n3) + p.g3) / Np))
    s, dS, dO = _gen_dist(n1, n2, n3, 0f0, 0f0, 0f0, p.g1, p.g2, p.g3, p)
    wF = 1f0 - _taper_d(dS, t)
    To = _taper_d(dO, to)
    @inbounds flag[e0+1] = (wF * To > 0f0) ? UInt8(1) : UInt8(0)
    return nothing
end

# Kahan-compensated accumulate: acc[i] += v with running compensation cmp[i]
@inline function _kahan!(acc, cmp, i, v)
    @inbounds begin
        y = v - cmp[i]
        tt = acc[i] + y
        cmp[i] = (tt - acc[i]) - y
        acc[i] = tt
    end
    return nothing
end

# ---- (i) direct interior sum -------------------------------------------------------------------------------------------------
# partial[li(l,±m), blk] = Σ_{j in chunk} w_j Ĩ_lm(x̃_j), unnormalised (no √2, no −V/4π, no ρ0 factors: applied on the host)
function k_gen_direct!(partial, lst, n, chunk, p::GenP, P1, P2, P3, RS, t, Ro, to, invrho, lmax, stride, ca, cb, fm, km)
    lane = threadIdx().x - 1                 # = m
    blk = blockIdx().x
    accC = CuStaticSharedArray(Float32, 33 * 32)
    accS = CuStaticSharedArray(Float32, 33 * 32)
    cmpC = CuStaticSharedArray(Float32, 33 * 32)     # Kahan compensation terms
    cmpS = CuStaticSharedArray(Float32, 33 * 32)
    sx = CuStaticSharedArray(Float32, 32); sy = CuStaticSharedArray(Float32, 32)
    sz = CuStaticSharedArray(Float32, 32); sw = CuStaticSharedArray(Float32, 32)
    base = lane * stride
    @inbounds for l in 0:lmax
        accC[base+l+1] = 0f0; accS[base+l+1] = 0f0; cmpC[base+l+1] = 0f0; cmpS[base+l+1] = 0f0
    end
    m = lane
    start = (blk - 1) * chunk
    stop = min(n, start + chunk)
    ntile = cld(max(stop - start, 0), 32)
    for tile in 0:ntile-1
        idx = start + tile * 32 + lane + 1
        @inbounds if idx <= stop
            e0 = Int(lst[idx]) - 1
            x, y, z, s, dS, dO = _gen_elem(e0, p, P1, P2, P3)
            w = (1f0 - _taper_d(dS, t)) * _taper_d(dO, to)
            sx[lane+1] = x * invrho; sy[lane+1] = y * invrho; sz[lane+1] = z * invrho; sw[lane+1] = w
        else
            sx[lane+1] = 1f0; sy[lane+1] = 0f0; sz[lane+1] = 0f0; sw[lane+1] = 0f0
        end
        sync_warp()
        if m <= lmax
            for q in 1:32
                @inbounds begin
                    w = sw[q]
                    w == 0f0 && continue
                    x = sx[q]; y = sy[q]; z = sz[q]
                    r2 = x * x + y * y + z * z
                    sinv = 1f0 / r2
                    # I_mm, I_m,-m by the ladder (cos/sin pair), starting from I_00 = 1/r
                    c = sqrt(sinv); sn = 0f0
                    for mm in 1:m
                        f = fm[mm+1] * sinv
                        c0 = c; s0 = sn
                        c = f * (x * c0 - y * s0)
                        sn = f * (x * s0 + y * c0)
                    end
                    _kahan!(accC, cmpC, base + m + 1, w * c)
                    m > 0 && _kahan!(accS, cmpS, base + m + 1, w * sn)
                    if m < lmax
                        k_ = km[m+1] * sinv * z
                        v1c = k_ * c; v1s = k_ * sn
                        _kahan!(accC, cmpC, base + m + 2, w * v1c)
                        m > 0 && _kahan!(accS, cmpS, base + m + 2, w * v1s)
                        pc2 = c; ps2 = sn; pc1 = v1c; ps1 = v1s
                        for l in m+2:lmax
                            i = li(l, m)
                            a_ = ca[i] * sinv; b_ = cb[i] * sinv
                            nc = a_ * z * pc1 - b_ * pc2
                            _kahan!(accC, cmpC, base + l + 1, w * nc)
                            pc2 = pc1; pc1 = nc
                            if m > 0
                                ns = a_ * z * ps1 - b_ * ps2
                                _kahan!(accS, cmpS, base + l + 1, w * ns)
                                ps2 = ps1; ps1 = ns
                            end
                        end
                    end
                end
            end
        end
        sync_warp()
    end
    if m <= lmax
        @inbounds for l in m:lmax
            partial[li(l, m), blk] = accC[base+l+1]
            m > 0 && (partial[li(l, -m), blk] = accS[base+l+1])
        end
    end
    return nothing
end

# ---- PCS deposits ------------------------------------------------------------------------------------------------------------
@inline function _pcs3!(rho, M, ii0, jj0, kk0, u1, u2, u3, ww)
    ia, wa = _pcs_stencil(u1); ib, wb = _pcs_stencil(u2); ic, wc = _pcs_stencil(u3)
    for c in 1:4
        k = mod(kk0 + ic + c - 1, M) + 1
        wk = ww * wc[c]
        for b in 1:4
            jj = mod(jj0 + ib + b - 1, M) + 1
            wjk = wk * wb[b]
            for a in 1:4
                ii = mod(ii0 + ia + a - 1, M) + 1
                CUDA.@atomic rho[ii, jj, k] += wjk * wa[a]
            end
        end
    end
    return nothing
end

# remainder: every lattice element, weight W_F (1 − T_out); also the min distance statistics R_valid (W_F > 1e-3) and rmin_rem
function k_gen_dep_rem!(rho, M, n, p::GenP, P1, P2, P3, RS, t, Ro, to, ihm, f01, f02, f03, i01, i02, i03, fac, stat)
    e0 = _tid() - 1
    e0 >= n && return nothing
    x, y, z, s, dS, dO, j1, j2, j3, u1, u2, u3 = _gen_cells(e0, p, P1, P2, P3, M, ihm, i01, i02, i03, f01, f02, f03)
    wF = 1f0 - _taper_d(dS, t)
    wF <= 0f0 && return nothing
    ww = wF * (1f0 - _taper_d(dO, to))
    r = sqrt(x * x + y * y + z * z)
    if wF > 1f-3 && r < reinterpret(Float32, stat[1])
        CUDA.@atomic stat[1] = min(stat[1], reinterpret(Int32, r))
    end
    ww <= 0f0 && return nothing
    if r < reinterpret(Float32, stat[2])
        CUDA.@atomic stat[2] = min(stat[2], reinterpret(Int32, r))
    end
    _pcs3!(rho, M, j1, j2, j3, u1, u2, u3, ww * fac)
    return nothing
end

# image: the inner list, weight W_F T_out, on the 3L mesh around c3 = x_c + L   (Mi = mesh nodes per L; M3 = 3 Mi)
function k_gen_dep_inner!(rho, M3, Mi, lst, n, p::GenP, P1, P2, P3, RS, t, Ro, to, ihm, f01, f02, f03, i01, i02, i03, fac)
    jx = _tid()
    jx > n && return nothing
    e0 = Int(@inbounds lst[jx]) - 1
    x, y, z, s, dS, dO, j1, j2, j3, u1, u2, u3 = _gen_cells(e0, p, P1, P2, P3, Mi, ihm, i01, i02, i03, f01, f02, f03)
    w = (1f0 - _taper_d(dS, t)) * _taper_d(dO, to)
    _pcs3!(rho, M3, j1, j2, j3, u1, u2, u3, w * fac)
    return nothing
end

@inline _bspl4(u) = (a = abs(u); a < 1f0 ? (4f0 - 6f0 * a * a + 3f0 * a * a * a) / 6f0 : a < 2f0 ? (2f0 - a)^3 / 6f0 : 0f0)
# profile value from the exact integer part N2 and the small correction c2 of r² (cells² of hm), edges e = (S2hi,S2lo,Sc,O2hi,O2lo,Oc)
@inline function _pf_c(mode, N2, c2, hm, e, t, to)
    sc = sqrt(N2 + c2)
    dS = hm * (((N2 - e[1]) - e[2]) + c2) / (sc + e[3])
    dO = hm * (((N2 - e[4]) - e[5]) + c2) / (sc + e[6])
    wS = _taper_d(dS, t); wo = _taper_d(dO, to)
    return mode == 1 ? (1f0 - wo) * (1f0 - wS) : wo * (1f0 - wS)
end
function _edges(hm::Float64, RS, t, Ro, to)
    function ed(R)
        c = R / hm; c2 = c * c; hi = Float32(c2)
        return hi, Float32(c2 - Float64(hi)), Float32(c)
    end
    a = ed(RS - t / 2); b = ed(Ro - to / 2)
    return (a[1], a[2], a[3], b[1], b[2], b[3])
end

# rho −= K_PCS * pf  (== ZL._profile_smooth: midpoint rule, sub = 2 samples per cell and axis, only within the taper layers)
# node (i,j,k) 0-based; centre c = (ic + fc)·hm; minimum image in the box of M cells.
function k_gen_profile!(rho, M, hm, ic1, ic2, ic3, fc1, fc2, fc3, mode, e, t, to)
    idx = _tid()
    idx > M * M * M && return nothing
    i = (idx - 1) % M; j = ((idx - 1) ÷ M) % M; k = (idx - 1) ÷ (M * M)
    @inbounds begin
        # minimum-image integer cell offsets n_c of the node from the centre cell; the centre sits at n_c + fc_c (cells)
        n1 = i - ic1; n1 -= M * unsafe_trunc(Int, round((Float32(n1) - fc1) / M))
        n2 = j - ic2; n2 -= M * unsafe_trunc(Int, round((Float32(n2) - fc2) / M))
        n3 = k - ic3; n3 -= M * unsafe_trunc(Int, round((Float32(n3) - fc3) / M))
        N2 = Float32(n1 * n1 + n2 * n2 + n3 * n3)          # exact
        # r² = Σ (n + w)²,  w = u − fc small:  N2 + c2,  c2 = 2 n·w + w·w   (no cancellation at |n| ~ 10²)
        c20 = -2f0 * (n1 * fc1 + n2 * fc2 + n3 * fc3) + fc1 * fc1 + fc2 * fc2 + fc3 * fc3
        r = hm * sqrt(N2 + c20)
        pad = 3.4641016f0 * hm       # √3 · (P/2) · hm,  P = 4
        near = (abs(hm * (((N2 - e[1]) - e[2]) + c20) / (sqrt(N2 + c20) + e[3]) - t / 2) < t / 2 + pad) |
               (abs(hm * (((N2 - e[4]) - e[5]) + c20) / (sqrt(N2 + c20) + e[6]) - to / 2) < to / 2 + pad)
        val = 0f0
        if !near
            val = _pf_c(mode, N2, c20, hm, e, t, to)
        else
            for c3 in 1:8
                u3 = -2f0 + (c3 - 0.5f0) / 2
                w3 = u3 - fc3; k3w = _bspl4(u3) / 2
                for c2_ in 1:8
                    u2 = -2f0 + (c2_ - 0.5f0) / 2
                    w2 = u2 - fc2; w23 = k3w * _bspl4(u2) / 2
                    for c1 in 1:8
                        u1 = -2f0 + (c1 - 0.5f0) / 2
                        w1 = u1 - fc1
                        cc = 2f0 * (n1 * w1 + n2 * w2 + n3 * w3) + w1 * w1 + w2 * w2 + w3 * w3
                        val += w23 * (_bspl4(u1) / 2) * _pf_c(mode, N2, cc, hm, e, t, to)
                    end
                end
            end
        end
        rho[idx] -= val
    end
    return nothing
end

# single-mesh 6-point Lagrange sampling, vals[s] = Φ(Xs + x_c);  x_c/hm = ic + fc
function k_sphere1!(vals, Phi, Xs, ns, ic1, ic2, ic3, fc1, fc2, fc3, ihm, M)
    s = _tid()
    s > ns && return nothing
    @inbounds begin
        u1 = Xs[1, s] * ihm + fc1; u2 = Xs[2, s] * ihm + fc2; u3 = Xs[3, s] * ihm + fc3
        f1i = unsafe_trunc(Int, floor(u1)); f2i = unsafe_trunc(Int, floor(u2)); f3i = unsafe_trunc(Int, floor(u3))
        wx = _lag6(u1 - f1i); wy = _lag6(u2 - f2i); wz = _lag6(u3 - f3i)
        b1 = ic1 + f1i; b2 = ic2 + f2i; b3 = ic3 + f3i
        v = 0f0
        for c in 1:6
            kL = mod(b3 + c - 3, M) + 1
            for b in 1:6
                jL = mod(b2 + b - 3, M) + 1
                tL = 0f0
                for a in 1:6
                    tL += wx[a] * Phi[mod(b1 + a - 3, M) + 1, jL, kL]
                end
                v += wz[c] * wy[b] * tL
            end
        end
        vals[s] = v
    end
    return nothing
end

# −1/k² /M³ in the rfft layout (M/2+1, M, M), built on the device
function k_gen_green!(G, M, kf)
    idx = _tid()
    nh = M ÷ 2 + 1
    idx > nh * M * M && return nothing
    i = (idx - 1) % nh; j = ((idx - 1) ÷ nh) % M; k = (idx - 1) ÷ (nh * M)
    kx = kf * Float32(i); ky = kf * Float32(j <= M ÷ 2 ? j : j - M); kz = kf * Float32(k <= M ÷ 2 ? k : k - M)
    k2 = kx * kx + ky * ky + kz * kz
    @inbounds G[idx] = k2 == 0f0 ? 0f0 : -1f0 / k2 / (Float32(M) * Float32(M) * Float32(M))
    return nothing
end

function _periodic_solver_dev(M::Int, L::Float64)
    nh = M ÷ 2 + 1
    G = CUDA.zeros(Float32, nh, M, M)
    kf = Float32(2π / L)
    @cuda threads = 256 blocks = cld(nh * M * M, 256) k_gen_green!(G, M, kf)
    r = CUDA.zeros(Float32, M, M, M)
    pf = FFTW.plan_rfft(r)
    ĉ = CUDA.zeros(ComplexF32, nh, M, M)
    pb = FFTW.plan_brfft(ĉ, M)
    return PeriodicSolver(M, G, pf, pb, ĉ)
end

# dipole Σ w_j (x_j − x_c) of the inner set (per-block partial sums, host Float64 reduction); used for the 3L tin-foil l = 1 fix (ZL.IMAGE_DIPOLE_FIX)
function k_gen_dipole!(part, lst, n, p::GenP, P1, P2, P3, t, to)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    sh = CuStaticSharedArray(Float32, 256 * 3)
    tid = threadIdx().x
    wx = 0f0; wy = 0f0; wz = 0f0
    if j <= n
        e0 = Int(@inbounds lst[j]) - 1
        x, y, z, s, dS, dO = _gen_elem(e0, p, P1, P2, P3)
        w = (1f0 - _taper_d(dS, t)) * _taper_d(dO, to)
        wx = w * x; wy = w * y; wz = w * z
    end
    @inbounds sh[tid] = wx; sh[256+tid] = wy; sh[512+tid] = wz
    sync_threads()
    stride = 128
    while stride >= 1
        if tid <= stride
            @inbounds begin
                sh[tid] += sh[tid+stride]; sh[256+tid] += sh[256+tid+stride]; sh[512+tid] += sh[512+tid+stride]
            end
        end
        sync_threads()
        stride >>= 1
    end
    if tid == 1
        @inbounds begin
            part[1, blockIdx().x] = sh[1]; part[2, blockIdx().x] = sh[257]; part[3, blockIdx().x] = sh[513]
        end
    end
    return nothing
end

# ---- engine -------------------------------------------------------------------------------------------------------------------
mutable struct GenGPU
    Np::Int; L::Float64; h::Float64; V::Float64; offset::Float64
    q_c::Vector{Float64}
    order::Int
    P::Vector{CuMatrix{Float32}}              # Np³×3 per order
    mean_psi::Matrix{Float64}                 # 3×order
    l_max::Int; R_S::Float64; t::Float64; R_out::Float64; t_out::Float64; R_proj::Float64
    image_mesh::Int
    lst::CuVector{Int32}                      # inner elements (W_F T_out > 0), 1-based linear indices
    ca::CuVector{Float32}; cb::CuVector{Float32}; fm::CuVector{Float32}; km::CuVector{Float32}
    stat::CuVector{Int32}
    solvers::Dict{Tuple{Int,Float64},Any}
    timers::Dict{Symbol,Float64}
end

function _gen_params(G::GenGPU, D::Float64)
    xs = G.q_c ./ G.h
    Ic = floor.(Int, xs); fc = xs .- Ic
    g = G.offset / 2 .- fc
    shift = zeros(3); dn = zeros(3)
    for n in 1:G.order
        dn[n] = D^n
        shift .+= G.mean_psi[:, n] .* D^n
    end
    xc = G.q_c .+ shift
    function edge(R)             # (R/h)² as hi + lo, and R/h
        c = R / G.h; c2 = c * c; hi = Float32(c2)
        return hi, Float32(c2 - Float64(hi)), Float32(c)
    end
    S2 = edge(G.R_S - G.t / 2); O2 = edge(G.R_out - G.t_out / 2)
    return GenP(G.Np, Float32(G.h), Ic[1], Ic[2], Ic[3], Float32(g[1]), Float32(g[2]), Float32(g[3]),
                Float32(shift[1]), Float32(shift[2]), Float32(shift[3]), Float32(dn[1]), Float32(dn[2]), Float32(dn[3]),
                S2[1], S2[2], S2[3], O2[1], O2[2], O2[3]), xc
end

function _gen_solver!(G::GenGPU, M::Int, Lbox::Float64)
    get!(G.solvers, (M, Lbox)) do
        # keep at most two solvers alive (memory): drop the other meshes
        _periodic_solver_dev(M, Lbox)
    end
end

function _gen_build_lists!(G::GenGPU)
    n = G.Np^3
    p, _ = _gen_params(G, 0.5)
    flag = CUDA.zeros(UInt8, n)
    P3 = G.order >= 3 ? G.P[3] : G.P[1]; P2 = G.order >= 2 ? G.P[2] : G.P[1]
    @cuda threads = 256 blocks = cld(n, 256) k_gen_flags!(flag, n, p, Float32(G.t), Float32(G.t_out))
    lst = findall(!iszero, flag)
    CUDA.unsafe_free!(flag)
    G.lst = CuVector{Int32}(lst)
    CUDA.unsafe_free!(lst)
    return G
end

function _gen_engine(; Np, L, offset, q_c, order, Pdev, mean_psi, l_max, R_S, t, R_out, t_out, R_proj, image_mesh)
    order <= 3 || error("GPU generator: LPT order ≤ 3 only")
    (offset == 0.0 || offset == 1.0) || error("GPU generator: lattice offset must be 0 or 1")
    l_max <= 31 || error("GPU generator: l_max ≤ 31")
    tab = ZL.harm_table(l_max)
    G = GenGPU(Np, Float64(L), L / Np, (L / Np)^3, Float64(offset), Float64.(q_c), order, Pdev, Float64.(mean_psi), l_max, Float64(R_S), Float64(t),
               Float64(R_out), Float64(t_out), Float64(R_proj), image_mesh, CuVector{Int32}(undef, 0),
               CuArray(Float32.(tab.ca)), CuArray(Float32.(tab.cb)), CuArray(Float32.(tab.fm)), CuArray(Float32.(tab.km)),
               CUDA.zeros(Int32, 2), Dict{Tuple{Int,Float64},Any}(), Dict{Symbol,Float64}())
    _gen_build_lists!(G)
    return G
end

function ZL.gpu_generator(S::ZL.ZoomSetup)
    S.assign_order == 4 || error("GPU generator: PCS (order 4) assignment only")
    S.deconv && error("GPU generator: deconv = true not implemented")
    zs = S.zs
    off = 2 * (zs.q[1, 1] - zs.L * zs.nshift[1, 1]) / zs.h
    Pdev = [CuArray(Float32.(S.P[n])) for n in 1:S.shapes.order]
    return _gen_engine(; Np = S.Np, L = S.L, offset = round(off), q_c = zs.q_c, order = S.shapes.order, Pdev, mean_psi = S.mean_psi,
                       l_max = S.l_max, R_S = zs.R_S, t = zs.t, R_out = S.R_out, t_out = S.t_out, R_proj = S.R_proj, image_mesh = S.image_mesh)
end

# smallest FFT-friendly size ≥ M (factors 2,3,5,7)
function _fft_friendly(M::Int; even = true)
    while true
        m = M; for p in (2, 3, 5, 7); while m % p == 0; m ÷= p; end; end
        (m == 1 && (!even || iseven(M))) && return M
        M += 1
    end
end

"""
    gpu_far_field!(G::GenGPU, D, M) -> (alm, R_valid, info)

One D node on the device with a remainder mesh of M³ nodes.
"""
function gpu_far_field!(G::GenGPU, D::Float64, M::Int; lattice::Bool = false)
    L = G.L; V = G.V; lmax = G.l_max; Np = G.Np; n = Np^3
    p, xc = _gen_params(G, D)
    if lattice          # P6b: unperturbed lattice at the SAME frame position: no displacement (D^n -> 0) and no frame shift in the element positions; xc (mesh alignment) kept
        p = GenP(p.Np, p.hf, p.Ic1, p.Ic2, p.Ic3, p.g1, p.g2, p.g3, 0f0, 0f0, 0f0, 0f0, 0f0, 0f0, p.S2hi, p.S2lo, p.Sc, p.O2hi, p.O2lo, p.Oc)
    end
    P1 = G.P[1]; P2 = G.order >= 2 ? G.P[2] : P1; P3 = G.order >= 3 ? G.P[3] : P1
    RS = Float32(G.R_S); t = Float32(G.t); Ro = Float32(G.R_out); to = Float32(G.t_out)
    tm(f, key) = (t0 = time(); r = f(); CUDA.synchronize(); G.timers[key] = get(G.timers, key, 0.0) + time() - t0; r)
    # (i) direct sum ----------------------------------------------------------------------------------------
    ninner = length(G.lst)
    a_dir = zeros(ZL.nlm(lmax))
    rho0 = exp2(floor(log2(G.R_S - G.t / 2)))     # power of two: the x̃ = x/ρ0 scaling is exact in Float32
    if ninner > 0
        chunk = parse(Int, get(ENV, "GEN_CHUNK", "2048")); nblk = cld(ninner, chunk)
        partial = CUDA.zeros(Float32, ZL.nlm(lmax), nblk)
        stride = iseven(lmax + 1) ? lmax + 2 : lmax + 1
        tm(:direct) do
            @cuda threads = 32 blocks = nblk k_gen_direct!(partial, G.lst, ninner, chunk, p, P1, P2, P3, RS, t, Ro, to, Float32(1 / rho0), lmax, stride,
                                                          G.ca, G.cb, G.fm, G.km)
        end
        raw = vec(sum(Float64.(Array(partial)); dims = 2))
        CUDA.unsafe_free!(partial)
        for l in 0:lmax, m in -l:l
            sc = (m == 0 ? 1.0 : sqrt(2.0)) * rho0^(-(l + 1))
            a_dir[ZL.lm_index(l, m)] = -V / (4π) * sc * raw[ZL.lm_index(l, m)]
        end
    end
    # (ii) remainder ----------------------------------------------------------------------------------------
    hm = L / M; ihm = Float32(1 / hm)
    ic = floor.(Int, xc ./ hm); fc = Float32.(xc ./ hm .- ic)
    nθ = 2lmax + 2; nφ = 4lmax + 4
    Xs, _ = ZL.sphere_quadrature(G.R_proj, nθ, nφ)
    Xs32 = CuArray(Float32.(Xs)); ns = nθ * nφ
    vals = CUDA.zeros(Float32, ns)
    sol = _gen_solver!(G, M, L)
    rho = CUDA.zeros(Float32, M, M, M)
    fill!(G.stat, reinterpret(Int32, Inf32))
    fac = Float32(V / hm^3)
    tm(:dep_rem) do
        @cuda threads = 256 blocks = cld(n, 256) k_gen_dep_rem!(rho, M, n, p, P1, P2, P3, RS, t, Ro, to, ihm, fc[1], fc[2], fc[3], ic[1], ic[2], ic[3], fac, G.stat)
    end
    stat = Array(G.stat)
    Rv = Float64(reinterpret(Float32, stat[1])); rmin = Float64(reinterpret(Float32, stat[2]))
    R_zero = min(G.R_out - G.t_out / 2, rmin) - sqrt(3.0) * 2 * hm
    G.R_proj < R_zero || error("R_proj = $(G.R_proj) must be < R_zero = $R_zero (remainder mesh M = $M too coarse for this R_proj)")
    tm(:profile_rem) do
        @cuda threads = 256 blocks = cld(M^3, 256) k_gen_profile!(rho, M, Float32(hm), ic[1], ic[2], ic[3], fc[1], fc[2], fc[3], 1, _edges(hm, G.R_S, G.t, G.R_out, G.t_out), t, to)
    end
    tm(:fft_rem) do
        solve_periodic!(rho, sol, rho)
    end
    tm(:sample_rem) do
        @cuda threads = 128 blocks = cld(ns, 128) k_sphere1!(vals, rho, Xs32, ns, ic[1], ic[2], ic[3], fc[1], fc[2], fc[3], ihm, M)
    end
    a_rem = ZL.project_sphere(reshape(Float64.(Array(vals)), nθ, nφ), G.R_proj; lmax)
    CUDA.unsafe_free!(rho)
    # (iii) image correction ----------------------------------------------------------------------------------
    a_img = zeros(ZL.nlm(lmax))
    if ninner > 0
        Mi = G.image_mesh; M3 = 3Mi; hmi = L / Mi; ihmi = Float32(1 / hmi)
        c3 = xc .+ L
        i3 = floor.(Int, c3 ./ hmi); f3 = Float32.(c3 ./ hmi .- i3)
        rho3 = CUDA.zeros(Float32, M3, M3, M3)
        facI = Float32(V / hmi^3)
        tm(:img) do
            @cuda threads = 256 blocks = cld(ninner, 256) k_gen_dep_inner!(rho3, M3, Mi, G.lst, ninner, p, P1, P2, P3, RS, t, Ro, to, ihmi, f3[1], f3[2], f3[3], i3[1], i3[2], i3[3], facI)
            @cuda threads = 256 blocks = cld(M3^3, 256) k_gen_profile!(rho3, M3, Float32(hmi), i3[1], i3[2], i3[3], f3[1], f3[2], f3[3], 2, _edges(hmi, G.R_S, G.t, G.R_out, G.t_out), t, to)
            s3 = _gen_solver!(G, M3, 3L); sL = _gen_solver!(G, Mi, L)
            rhoL = CUDA.zeros(Float32, Mi, Mi, Mi)
            rhoL .= dropdims(sum(reshape(rho3, Mi, 3, Mi, 3, Mi, 3); dims = (2, 4, 6)); dims = (2, 4, 6))
            solve_periodic!(rho3, s3, rho3)
            solve_periodic!(rhoL, sL, rhoL)
            icc = floor.(Int, xc ./ hmi); fcc = Float32.(xc ./ hmi .- icc)
            @cuda threads = 128 blocks = cld(ns, 128) k_sphere!(vals, rho3, rhoL, Xs32, ns, icc[1], icc[2], icc[3], fcc[1], fcc[2], fcc[3], ihmi, Mi)
            CUDA.unsafe_free!(rho3); CUDA.unsafe_free!(rhoL)
        end
        a_img = ZL.project_sphere(reshape(Float64.(Array(vals)), nθ, nφ), G.R_proj; lmax)
        if ZL.IMAGE_DIPOLE_FIX[]
            nb = cld(ninner, 256); part = CUDA.zeros(Float32, 3, nb)
            @cuda threads = 256 blocks = nb k_gen_dipole!(part, G.lst, ninner, p, P1, P2, P3, t, to)
            pdip = V .* vec(sum(Float64.(Array(part)); dims = 2)); CUDA.unsafe_free!(part)
            ZL._add_image_dipole!(a_img, pdip, L)
        end
    end
    CUDA.unsafe_free!(Xs32); CUDA.unsafe_free!(vals)
    return a_dir .+ a_rem .+ a_img, Rv, (; R_zero, R_proj = G.R_proj, a_direct = a_dir, a_rem, a_img, rmin_rem = rmin, M)
end

# ---- remainder-mesh rule --------------------------------------------------------------------------------------------------
# The mesh solves a periodic Poisson problem for (rem − profile) sources that start at r ≥ rmin (the nearest remainder element over
# the D range, rmin ≤ R_out − t_out/2); the PCS stencil reaches 2√3·hm further in, so the potential is harmonic inside
#       R_zero = rmin − 2√3 hm ,
# and is sampled on the sphere R_proj.  Measured (reports/zoomlpt/T0_generator_gpu.md): the mesh error against the mesh_factor-3 CPU result
# depends on the margin  (R_zero − R_proj)/hm  only (and not on M/Np, h or D beyond the Float32 floor ≈ 4e-7 rms ψ₁):
# 9e-6 → 6.7: 2.6e-5, 4.2: 4.8e-5, 2.9: 3.7e-5, 1.6: 5.5e-4 rms g_N at D = 0.04.  Rule:   (R_zero − R_proj)/hm ≥ MESH_K = 8.
const MESH_K = Ref(8.0)
const MESH_MIN = Ref(32)
function _next_mesh(M::Int)           # even, 7-smooth, > M
    M += 1
    while true
        m = M; for p in (2, 3, 5, 7); while m % p == 0; m ÷= p; end; end
        (m == 1 && iseven(M)) && return M
        M += 1
    end
end
_default_rproj(Rz, R_S, R_N) = min(0.5 * (R_S + Rz), Rz - 0.25 * (Rz - R_N))
# Elements sitting exactly on mesh nodes (cell-centred lattice, M/Np an even integer; node-centred lattice, M/Np an integer) put the whole
# assignment-kernel anisotropy in phase ("comb"): measured 2.4e-4 vs 6e-5 rms g_N at M = 4Np with an 8 hm margin.  Such M are skipped.
_node_aligned(M, Np, offset) = offset == 1.0 ? M % (2Np) == 0 : M % Np == 0

"""
    mesh_rule(rmin, R_proj, L; R_out, t_out, Np, offset) -> M

Smallest even, 7-smooth M ≥ MESH_MIN, not node-aligned with the lattice, with (rmin' − 2√3 hm − R_proj)/hm ≥ MESH_K, rmin' = min(rmin, R_out − t_out/2).
`R_proj` may be a number (fixed, from a ZoomSetup) or a function `Rz -> R_proj` (the default R_proj formula).
"""
function mesh_rule(rmin, R_proj, L; R_out, t_out, Np, offset = 1.0, Mmax = 4096, K = MESH_K[])
    rm = min(rmin, R_out - t_out / 2)
    M = MESH_MIN[]
    while M <= Mmax
        hm = L / M
        Rz = rm - 2 * sqrt(3.0) * hm
        Rp = R_proj isa Function ? R_proj(Rz) : R_proj
        Rp < Rz && (Rz - Rp) / hm >= K && !_node_aligned(M, Np, offset) && return M
        M = _next_mesh(M)
    end
    error("mesh_rule: no mesh up to M = $Mmax satisfies the margin rule (R_proj too close to the remainder sources)")
end

# Rv = min |x−x_c| over W_F > 1e-3 elements, rmin = min over remainder elements, at D (Float32 device pass, no deposit)
function k_gen_stat!(stat, n, p::GenP, P1, P2, P3, RS, t, Ro, to)
    e0 = _tid() - 1
    e0 >= n && return nothing
    x, y, z, s, dS, dO = _gen_elem(e0, p, P1, P2, P3)
    wF = 1f0 - _taper_d(dS, t)
    wF <= 0f0 && return nothing
    ww = wF * (1f0 - _taper_d(dO, to))
    r = sqrt(x * x + y * y + z * z)
    if wF > 1f-3 && r < reinterpret(Float32, stat[1])
        CUDA.@atomic stat[1] = min(stat[1], reinterpret(Int32, r))
    end
    if ww > 0f0 && r < reinterpret(Float32, stat[2])
        CUDA.@atomic stat[2] = min(stat[2], reinterpret(Int32, r))
    end
    return nothing
end

function _gen_stat(G::GenGPU, D::Float64)
    p, _ = _gen_params(G, D)
    P1 = G.P[1]; P2 = G.order >= 2 ? G.P[2] : P1; P3 = G.order >= 3 ? G.P[3] : P1
    fill!(G.stat, reinterpret(Int32, Inf32)); n = G.Np^3
    @cuda threads = 256 blocks = cld(n, 256) k_gen_stat!(G.stat, n, p, P1, P2, P3, Float32(G.R_S), Float32(G.t), Float32(G.R_out), Float32(G.t_out))
    st = Array(G.stat)
    return Float64(reinterpret(Float32, st[1])), Float64(reinterpret(Float32, st[2]))     # (R_valid, rmin_rem)
end

function _resolve_mesh(G::GenGPU, mesh, Dn)
    mesh isa Integer && return Int(mesh)
    rmin = minimum(_gen_stat(G, D)[2] for D in (minimum(Dn), maximum(Dn)))
    mesh === :auto && return mesh_rule(rmin, G.R_proj, G.L; G.R_out, G.t_out, G.Np, G.offset)
    error("mesh must be :auto, :cpu or an Int M")
end

function ZL.gpu_far_fields(S::ZL.ZoomSetup, Dn::Vector{Float64}; mesh = :auto, lattice::Bool = false)
    G = ZL.gpu_generator(S)
    M = mesh === :cpu ? round(Int, S.mesh_factor * S.Np) : _resolve_mesh(G, mesh, Dn)
    nD = length(Dn)
    alm = zeros(ZL.nlm(S.l_max), nD); Rv = zeros(nD); infos = Any[]
    alm_lat = lattice ? zeros(ZL.nlm(S.l_max), nD) : nothing
    for (k, D) in enumerate(Dn)
        a, r, info = gpu_far_field!(G, D, M)
        alm[:, k] = a; Rv[k] = r; push!(infos, info)
        lattice && (alm_lat[:, k] = gpu_far_field!(G, D, M; lattice = true)[1])
    end
    # raw alm returned; the caller (generate_table) subtracts `info.alm_lattice`
    return alm, Rv, (; M, timers = copy(G.timers), infos, alm_lattice = alm_lat)
end

# ---- device-resident table generator (no O(Np³) host arrays) -----------------------------------------------------------------
function k_gen_uflag!(flag, n, p::GenP, rcut)
    e0 = _tid() - 1
    e0 >= n && return nothing
    Np = p.Np
    i = e0 % Np; j = (e0 ÷ Np) % Np; k = e0 ÷ (Np * Np)
    n1 = i - p.Ic1; n1 -= Np * unsafe_trunc(Int, round((Float32(n1) + p.g1) / Np))
    n2 = j - p.Ic2; n2 -= Np * unsafe_trunc(Int, round((Float32(n2) + p.g2) / Np))
    n3 = k - p.Ic3; n3 -= Np * unsafe_trunc(Int, round((Float32(n3) + p.g3) / Np))
    a1 = Float32(n1) + p.g1; a2 = Float32(n2) + p.g2; a3 = Float32(n3) + p.g3
    @inbounds flag[e0+1] = (p.hf * sqrt(a1 * a1 + a2 * a2 + a3 * a3) < rcut) ? UInt8(1) : UInt8(0)
    return nothing
end

"""
    gpu_generate_table(f::LinearField; q_c, R_N, w|R_S, t=4h, order=3, k_c=Inf, n=4, l_max=24, R_out=0.4L, t_out=0.05L,
                       R_proj=0, image_mesh=48, mesh=:auto, shapes=nothing, N_t, Drange, Omega_m, store_inside, ...) -> ZoomTable

Whole table on the device (`generate_table(f; device = :gpu, lean = true, ...)`): LPT shapes (Float32, DiscoDJNative CUDA path unless
`shapes` supplies device matrices), zone split (a Float32 superset on the device, the exact Float64 classification on the superset on the
host), frame, far field.  Host memory stays O(zones N+S); the device holds the shapes (12 B/element/order·… = 36 B/element at order 3)
plus the remainder mesh.
"""
function ZL.gpu_generate_table(f::ZL.LinearField; N_t::Int = 16, Drange = (0.02, 1.0), Omega_m::Real = 0.31, store_inside::Bool = false,
                               cosmology = Dict{String,Any}(), provenance = Dict{String,Any}(), mesh = :auto,
                               q_c, R_N::Real, w = nothing, R_S = nothing, t = nothing, order::Int = 3, k_c::Real = Inf, n::Real = 4.0,
                               l_max::Int = 24, R_out = nothing, t_out = nothing, R_proj::Real = 0.0, image_mesh::Int = 48,
                               shapes = nothing, ext = nothing, assign::Symbol = :pcs, deconv::Bool = false, image_correction::Bool = true,
                               auto_shell_width::Bool = false, mesh_factor = nothing, nlpt_mode::Symbol = :auto, lattice_subtract::Bool = true)
    auto_shell_width && error("GPU lean path: auto_shell_width is not implemented (use the host ZoomSetup path)")
    assign === :pcs || error("GPU generator: PCS assignment only")
    deconv && error("GPU generator: deconv not implemented")
    image_correction || error("GPU generator: image_correction = false not implemented")
    Np = ZL.npart(f); L = f.L; h = L / Np
    RS = R_S === nothing ? (w === nothing ? throw(ArgumentError("give w or R_S")) : R_N + w) : Float64(R_S)
    tt = t === nothing ? 4h : Float64(t)
    Ro = R_out === nothing ? 0.4L : Float64(R_out)
    to = t_out === nothing ? 0.05L : Float64(t_out)
    RS + tt / 2 < Ro - to / 2 || @warn "R_out − t_out/2 ≤ R_S + t/2: the inner part is empty/thin" RS tt Ro to
    Ro + to / 2 < L / 2 || throw(ArgumentError("R_out + t_out/2 must be < L/2 (profile ball must fit the box)"))
    R_N <= RS - tt / 2 + 1e-12 || throw(ArgumentError("need R_N ≤ R_S − t/2 (sharp N/S edge inside the S/F taper)"))
    tm0 = time()
    # ---- shapes on the device
    Pdev = if shapes === nothing
        hasmethod(ZL.gpu_nlpt_shapes, Tuple{Array{Float64,3}}) || error("ZoomLPT.gpu_nlpt_shapes has no method: load DiscoDJNative together with CUDA")
        # DiscoDJNative's de-aliased nLPT (3/2 rule, ext = 3Np/2) needs ≳ 18 ext³ floats: it does not fit in 20 GiB at Np = 512.  Above Np = 320 use the
        # term-by-term engine on the Np³ grid (ext = Np: no padding).  That is accurate (≤ 3e-5 rms in ψ₃, measured) only for a band-limited field:
        # k_c ≤ 0.4 k_Nyquist (super-Gaussian filter n = 6), otherwise quadratic/cubic aliasing makes ψ₂, ψ₃ wrong at the 5–50 % level.
        mode_ = nlpt_mode === :auto ? (Np > 320 ? :lean : :fast) : nlpt_mode
        ext_ = ext === nothing ? (Np > 320 ? Np : 3Np ÷ 2) : ext
        if ext_ < 3Np ÷ 2 && !(k_c <= 0.4 * π * Np / L)
            @warn "GPU generator: reduced de-aliasing grid ext = $ext_ < 3Np/2 with an unfiltered/weakly filtered field (k_c = $k_c > 0.4 k_Nyquist = $(0.4π * Np / L)): ψ₂, ψ₃ carry aliasing errors"
        end
        ZL.gpu_nlpt_shapes(f.delta; L, order, k_c, n, ext = ext_, mode = mode_)
    else
        shapes
    end
    GC.gc(); CUDA.reclaim(); CUDA.synchronize(); t_shapes = time() - tm0
    G = _gen_engine(; Np, L, offset = f.offset, q_c, order, Pdev, mean_psi = zeros(3, order), l_max, R_S = RS, t = tt, R_out = Ro, t_out = to,
                    R_proj = 0.0, image_mesh)
    # ---- zone sets: Float32 superset on the device, exact classification on the host
    nel = Np^3
    p0, _ = _gen_params(G, 0.5)
    flag = CUDA.zeros(UInt8, nel)
    @cuda threads = 256 blocks = cld(nel, 256) k_gen_uflag!(flag, nel, p0, Float32(RS + tt / 2 + 1e-3 * h))
    Ulist = Array(findall(!iszero, flag))
    CUDA.unsafe_free!(flag)
    zsub = ZL.zone_split_subset(Np, L, Ulist; q_c, R_N, R_S = RS, t = tt, offset = f.offset)
    nN = length(zsub.idxN); nS = length(zsub.idxS)
    nN > 0 || error("zone N is empty")
    gather(idx, nth) = Float64.(Array(Pdev[nth][CuVector{Int}(idx), :]))        # m×3
    mean_psi = zeros(3, order)
    gN = [gather(zsub.idxN, nn) for nn in 1:order]
    for nn in 1:order, c in 1:3
        mean_psi[c, nn] = sum(@view gN[nn][:, c]) / nN
    end
    G.mean_psi = mean_psi
    # ---- dQ_F  (exact counting; the elements beyond R_S + t/2 have W_F = 1)
    Qb = 4π * ZL.TaperProfile(RS, tt).Q
    nbeyond = nel - nN - nS
    wFsum = nbeyond + sum((1 - zsub.wS[a] for a in eachindex(zsub.wS) if zsub.sS[a] > RS - tt / 2); init = 0.0)
    dQ_F = G.V * wFsum - (L^3 - Qb)
    # ---- R_proj and mesh: rmin = nearest remainder element over the D range; R_zero = rmin' − 2√3 hm
    Dn = ZL.table_nodes(Drange[1], Drange[2], N_t)
    rmin = minimum(_gen_stat(G, D)[2] for D in (Dn[1], Dn[cld(N_t, 2)], Dn[end]))
    Rzof(M) = min(Ro - to / 2, rmin) - 2 * sqrt(3.0) * (L / M)
    local Mmesh
    if mesh isa Integer || mesh === :cpu
        Mmesh = mesh === :cpu ? round(Int, (mesh_factor === nothing ? 3 : mesh_factor) * Np) : Int(mesh)
        G.R_proj = R_proj > 0 ? Float64(R_proj) : _default_rproj(Rzof(Mmesh), RS, R_N)
    elseif mesh === :auto
        Mmesh = mesh_rule(rmin, R_proj > 0 ? Float64(R_proj) : (Rz -> _default_rproj(Rz, RS, R_N)), L; R_out = Ro, t_out = to, Np, offset = f.offset)
        G.R_proj = R_proj > 0 ? Float64(R_proj) : _default_rproj(Rzof(Mmesh), RS, R_N)
    else
        error("mesh must be :auto or an Int")
    end
    # ---- far field + frame
    alm = zeros(ZL.nlm(l_max), N_t); Rv = zeros(N_t)
    xc = zeros(3, N_t); d1 = zeros(3, N_t); d2 = zeros(3, N_t); lna = zeros(N_t)
    for (k, D) in enumerate(Dn)
        a, r, _ = gpu_far_field!(G, D, Mmesh)
        alm[:, k] = a; Rv[k] = r
        xc[:, k], d1[:, k], d2[:, k] = ZL._frame_from_mean(q_c, mean_psi, D)
        lna[k] = ZL._lna_of_D(D, Omega_m)
    end
    alm_lat = nothing
    if lattice_subtract                       # P6b: far field of the unperturbed lattice (Ψ = 0) at the same frame position x_c(D), mesh and projection
        alm_lat = zeros(ZL.nlm(l_max), N_t)
        for (k, D) in enumerate(Dn)
            alm_lat[:, k] = gpu_far_field!(G, D, Mmesh; lattice = true)[1]
        end
        alm .-= alm_lat
    end
    # ---- shell data
    function shell(idx, q, V)
        P1 = gather(idx, 1)
        ZL.ShellData(q, V, collect(P1'), order >= 2 ? collect(gather(idx, 2)') : zeros(3, length(idx)),
                     [collect(gather(idx, nn)') for nn in 3:order])
    end
    sh = shell(zsub.idxS, zsub.qS, G.V .* zsub.wS)
    inside = store_inside ? shell(zsub.idxN, zsub.qN, fill(G.V, nN)) : nothing
    cosmo = Dict{String,Any}("Omega_m" => Float64(Omega_m), "boxsize" => L, "Np" => Np)
    merge!(cosmo, Dict{String,Any}(string(k) => v for (k, v) in cosmology))
    prov = Dict{String,Any}("generator" => "ZoomLPT.generate_table (WP-D) on the GPU (WP-K, Float32, device-resident)", "lpt" => "DiscoDJNative nLPT (CUDA, Float32), D-time")
    merge!(prov, Dict{String,Any}(string(k) => v for (k, v) in provenance))
    crit = Dict{String,Any}("dQ_F" => dQ_F, "R_out" => Ro, "t_out" => to, "l_max" => l_max, "mesh_factor" => Mmesh / Np, "mesh_M" => Mmesh,
                            "image_correction" => 1, "deconv" => 0, "assign_order" => 4, "R_proj_fixed" => G.R_proj, "device" => "gpu")
    tab = ZL.ZoomTable(; cosmology = cosmo, provenance = prov, q_c = Float64.(q_c), R_N = Float64(R_N), R_S = RS, criterion = crit,
                       taper_t = tt, filter_kind = "supergauss", filter_n = Float64(n), filter_kc = Float64(k_c),
                       lpt_order = order, level_offsets = [0], level_sizes = [nS], level_dx = [h],
                       D = Dn, lna = lna, interp = "chebyshev", time_var = "D", domain = [Drange[1], Drange[2]],
                       x_c = xc, dx_c_dD = d1, frame_accel = d2, alm = alm, alm_lattice = alm_lat, l_max = l_max, R_valid = Rv,
                       shell = sh, inside_lpt = inside)
    G.timers[:shapes] = t_shapes; G.timers[:total] = time() - tm0
    ZL.GPU_LAST[] = (; M = Mmesh, nN, nS, nU = length(Ulist), rmin, R_proj = G.R_proj, ninner = length(G.lst), timers = copy(G.timers))
    if shapes === nothing                       # the shapes were ours: release the device memory (the engine is not kept)
        for P in Pdev; CUDA.unsafe_free!(P); end
    end
    CUDA.unsafe_free!(G.lst); empty!(G.solvers)
    return tab
end

# ================================================================================================
# NESTED-SOURCE TABLE GENERATOR (P2, ADR-0008):  generate_table_nested(NS; device = :gpu)
# ================================================================================================
# Same far field as the lattice generator (direct interior sum, PCS remainder, image correction), but the sources are the own cells of MUSIC's nested levels,
# i.e. an explicit element list with per-element volume weights instead of a lattice rebuilt from indices.
#   host (Float64, exact):  tapers of the Lagrangian distance s  → weights  w_in = V (1−W_S) T_out,  w_rem = V (1−W_S)(1−T_out)  (V = dx_ℓ³ folded in),
#                            positions relative to the target qrel (exact lattice integers) and the displacements relative to the frame, ψ_n − m_n.
#   device (Float32):       per D node  x_e − x_c = (Qhi + (D A + D² B)) + Qlo,  Q = hi + lo split of the Float64 qrel (so the only rounding is the final one,
#                            relative 6e-8 of the DISTANCE to the target, which is what the multipole sum needs at every depth);
#                            direct sum → warp-per-chunk Kahan kernel (x̃ = x/ρ0);  PCS deposits of the remainder and of the inner set (image mesh) with atomics;
#                            analytic profile on the mesh, optionally NORMALISED to the discrete weight sum (device Float64 reductions of the Float32 meshes);
#                            CUFFT Poisson;  6-point Lagrange sphere sampling; the l ≤ l_max projection and the Chebyshev table stay on the host in Float64.
struct NestSet
    n::Int
    Qh::CuMatrix{Float32}; Ql::CuMatrix{Float32}; A::CuMatrix{Float32}; B::CuMatrix{Float32}   # n×3
    C::Vector{CuMatrix{Float32}}   # P7a: displacement fields of orders 3.. (growth components beyond two); empty in the legacy path
    W::CuVector{Float32}        # V·w (this set's weight)
    wF::CuVector{Float32}       # 1 − W_S (for R_valid)
    X::CuMatrix{Float32}        # scratch: positions at the current D
end

function _nest_set(NS::ZL.NestedSetup, ids::Vector{Int}, wvec::Vector{Float64}, wF::Vector{Float64})
    src = NS.src; n = length(ids)
    # IC-fast 3: the Float32 hi/lo split, A, B and W formed in the threaded loop (the same per-element conversions as Float32.(q), Float32.(q .- Float64.(Qh)), ...)
    Qh = Matrix{Float32}(undef, n, 3); Ql = similar(Qh); A32 = similar(Qh); B32 = zeros(Float32, n, 3); W = Vector{Float32}(undef, n)
    bm = src.bulk .- NS.mean_psi                  # P6b: the small difference (target bulk ψ − frame mean) is formed first, never (ψ + bulk) − mean
    Threads.@threads for a in 1:n          # IC-fast 2: threaded (1.6e8 inner + 1.0e8 remainder elements at level 27)
        e = ids[a]
        @inbounds for c in 1:3
            q = src.qrel[c, e]; qh = Float32(q)
            Qh[a, c] = qh; Ql[a, c] = Float32(q - Float64(qh))
            A32[a, c] = Float32(src.psi[1][c, e] + bm[c, 1])
            src.order >= 2 && (B32[a, c] = Float32(src.psi[2][c, e] + bm[c, 2]))
        end
        @inbounds W[a] = Float32(src.V[e] * wvec[a])
    end
    src.order <= 2 || NS.law !== nothing || error("nested GPU generator: LPT order ≤ 2 (MUSIC provides ψ₁, ψ₂); orders 3.. only with a growth law (P7a)")
    Cs = CuMatrix{Float32}[]
    for o in 3:src.order
        Co = zeros(n, 3)
        Threads.@threads for a in 1:n; e = ids[a]; @inbounds for c in 1:3; Co[a, c] = src.psi[o][c, e] + bm[c, o]; end; end
        push!(Cs, CuArray(Float32.(Co)))
    end
    return NestSet(n, CuArray(Qh), CuArray(Ql), CuArray(A32), CuArray(B32), Cs, CuArray(W), CuArray(Float32.(wF)), CUDA.zeros(Float32, n, 3))
end
_nest_free!(s::NestSet) = (for a in (s.Qh, s.Ql, s.A, s.B, s.W, s.wF, s.X, s.C...); CUDA.unsafe_free!(a); end)

function _nest_positions!(s::NestSet, w::AbstractVector{<:Real})      # w = order weights W_1, W_2 (legacy: D, D²; P7a: law components / 2LPT weight)
    s.n == 0 && return s
    d1 = Float32(w[1]); d2 = Float32(w[2])
    if isempty(s.C)
        s.X .= (s.Qh .+ (d1 .* s.A .+ d2 .* s.B)) .+ s.Ql
    else
        s.X .= (s.Qh .+ (d1 .* s.A .+ d2 .* s.B)) .+ s.Ql
        for (o, Co) in enumerate(s.C); s.X .+= Float32(w[2+o]) .* Co; end
    end
    return s
end

# (r_min over wF > 1e-3, r_min over all) for a positioned set
function _nest_rmins(s::NestSet)
    s.n == 0 && return Inf, Inf
    # IC-fast 3: fused reductions (the same Float32 r per element; min is order-independent) instead of five n-element temporaries per call (2 x 33 calls)
    x = view(s.X, :, 1); y = view(s.X, :, 2); z = view(s.X, :, 3)
    rv = mapreduce((a, b, c, w) -> w > 1f-3 ? sqrt(a ^ 2 + b ^ 2 + c ^ 2) : Inf32, min, x, y, z, s.wF)
    rm = mapreduce((a, b, c) -> sqrt(a ^ 2 + b ^ 2 + c ^ 2), min, x, y, z)
    return Float64(rv), Float64(rm)
end

# direct interior sum over an explicit element list (X: n×3 relative to x_c, W: volume-folded weights)
function k_nest_direct!(partial, n, chunk, X, W, invrho, lmax, stride, ca, cb, fm, km)
    lane = threadIdx().x - 1                 # = m
    blk = blockIdx().x
    accC = CuStaticSharedArray(Float32, 33 * 32)
    accS = CuStaticSharedArray(Float32, 33 * 32)
    cmpC = CuStaticSharedArray(Float32, 33 * 32)
    cmpS = CuStaticSharedArray(Float32, 33 * 32)
    sx = CuStaticSharedArray(Float32, 32); sy = CuStaticSharedArray(Float32, 32)
    sz = CuStaticSharedArray(Float32, 32); sw = CuStaticSharedArray(Float32, 32)
    base = lane * stride
    @inbounds for l in 0:lmax
        accC[base+l+1] = 0f0; accS[base+l+1] = 0f0; cmpC[base+l+1] = 0f0; cmpS[base+l+1] = 0f0
    end
    m = lane
    start = (blk - 1) * chunk
    stop = min(n, start + chunk)
    ntile = cld(max(stop - start, 0), 32)
    for tile in 0:ntile-1
        idx = start + tile * 32 + lane + 1
        @inbounds if idx <= stop
            sx[lane+1] = X[idx, 1] * invrho; sy[lane+1] = X[idx, 2] * invrho; sz[lane+1] = X[idx, 3] * invrho; sw[lane+1] = W[idx]
        else
            sx[lane+1] = 1f0; sy[lane+1] = 0f0; sz[lane+1] = 0f0; sw[lane+1] = 0f0
        end
        sync_warp()
        if m <= lmax
            for q in 1:32
                @inbounds begin
                    w = sw[q]
                    w == 0f0 && continue
                    x = sx[q]; y = sy[q]; z = sz[q]
                    r2 = x * x + y * y + z * z
                    sinv = 1f0 / r2
                    c = sqrt(sinv); sn = 0f0
                    for mm in 1:m
                        f = fm[mm+1] * sinv
                        c0 = c; s0 = sn
                        c = f * (x * c0 - y * s0)
                        sn = f * (x * s0 + y * c0)
                    end
                    _kahan!(accC, cmpC, base + m + 1, w * c)
                    m > 0 && _kahan!(accS, cmpS, base + m + 1, w * sn)
                    if m < lmax
                        k_ = km[m+1] * sinv * z
                        v1c = k_ * c; v1s = k_ * sn
                        _kahan!(accC, cmpC, base + m + 2, w * v1c)
                        m > 0 && _kahan!(accS, cmpS, base + m + 2, w * v1s)
                        pc2 = c; ps2 = sn; pc1 = v1c; ps1 = v1s
                        for l in m+2:lmax
                            i = li(l, m)
                            a_ = ca[i] * sinv; b_ = cb[i] * sinv
                            nc = a_ * z * pc1 - b_ * pc2
                            _kahan!(accC, cmpC, base + l + 1, w * nc)
                            pc2 = pc1; pc1 = nc
                            if m > 0
                                ns = a_ * z * ps1 - b_ * ps2
                                _kahan!(accS, cmpS, base + l + 1, w * ns)
                                ps2 = ps1; ps1 = ns
                            end
                        end
                    end
                end
            end
        end
        sync_warp()
    end
    if m <= lmax
        @inbounds for l in m:lmax
            partial[li(l, m), blk] = accC[base+l+1]
            m > 0 && (partial[li(l, -m), blk] = accS[base+l+1])
        end
    end
    return nothing
end

# IC-fast 3: the same direct sum with the Kahan accumulators in REGISTERS (l unrolled at compile time, one kernel per l_max) instead of 4 x 33 x 32
# shared arrays per warp: shared memory (17 KB per one-warp block) held the A6000 at ~5 warps per SM on a dependent recurrence chain.  NW warps per block,
# warp w of block b sums chunk (b - 1) NW + w exactly as `k_nest_direct!` sums its block's chunk (same chunk boundaries, same element order, same per-lane
# arithmetic: the l = m and l = m + 1 terms and the l >= m + 2 recurrence are evaluated branch-free and selected, inactive slots keep their value), so the
# per-chunk partials, and the host Float64 sum over chunks, are those of `k_nest_direct!`.
const NEST_DIRECT_REG = Ref{Union{Nothing,Bool}}(nothing)     # ZOOMLPT_NEST_DIRECT_REG=0: the round-2 shared-memory kernel
_directreg() = (NEST_DIRECT_REG[] === nothing && (NEST_DIRECT_REG[] = get(ENV, "ZOOMLPT_NEST_DIRECT_REG", "1") == "1"); NEST_DIRECT_REG[]::Bool)
const _NW_DIRECT = 4
for LM in 0:31
    accs = [Symbol("aC", l) for l in 0:LM]; cmpc = [Symbol("cC", l) for l in 0:LM]; accs2 = [Symbol("aS", l) for l in 0:LM]; cmps2 = [Symbol("cS", l) for l in 0:LM]
    init = Expr(:block, [:($(x) = 0f0) for x in vcat(accs, cmpc, accs2, cmps2)]...)
    body = Expr(:block)
    for l in 0:LM
        aC, cC, aS, cS = accs[l+1], cmpc[l+1], accs2[l+1], cmps2[l+1]
        push!(body.args, quote
            is0 = $l == m; is1 = $l == m + 1; is2 = $l >= m + 2
            ii_ = li($l, m)
            a_ = @inbounds(ca[ii_]) * sinv; b_ = @inbounds(cb[ii_]) * sinv
            nc = a_ * z * pc1 - b_ * pc2
            ns = a_ * z * ps1 - b_ * ps2
            vC = is0 ? w * c : is1 ? w * v1c : w * nc
            vS = is0 ? w * sn : is1 ? w * v1s : w * ns
            actC = is0 | is1 | is2; actS = actC & (m > 0)
            y = vC - $cC; tt = $aC + y; cn = (tt - $aC) - y
            $aC = actC ? tt : $aC; $cC = actC ? cn : $cC
            y = vS - $cS; tt = $aS + y; cn = (tt - $aS) - y
            $aS = actS ? tt : $aS; $cS = actS ? cn : $cS
            npc2 = is1 ? c : is2 ? pc1 : pc2; npc1 = is1 ? v1c : is2 ? nc : pc1
            nps2 = is1 ? sn : is2 ? ps1 : ps2; nps1 = is1 ? v1s : is2 ? ns : ps1
            pc2 = npc2; pc1 = npc1; ps2 = nps2; ps1 = nps1
        end)
    end
    outw = Expr(:block)
    for l in 0:LM
        push!(outw.args, quote
            if m <= $l
                @inbounds partial[li($l, m), ch] = $(accs[l+1])
                m > 0 && (@inbounds partial[li($l, -m), ch] = $(accs2[l+1]))
            end
        end)
    end
    @eval function k_nest_direct_reg!(::Val{$LM}, partial, n, chunk, nchunk, X, W, invrho, ca, cb, fm, km)
        lane = (threadIdx().x - 1) % 32; wid = (threadIdx().x - 1) ÷ 32
        ch = (blockIdx().x - 1) * $_NW_DIRECT + wid + 1
        sx = CuStaticSharedArray(Float32, 32 * $_NW_DIRECT); sy = CuStaticSharedArray(Float32, 32 * $_NW_DIRECT)
        sz = CuStaticSharedArray(Float32, 32 * $_NW_DIRECT); sw = CuStaticSharedArray(Float32, 32 * $_NW_DIRECT)
        sb = wid * 32
        m = lane
        $init
        start = (ch - 1) * chunk
        stop = ch <= nchunk ? min(n, start + chunk) : start
        ntile = cld(max(stop - start, 0), 32)
        for tile in 0:ntile-1
            idx = start + tile * 32 + lane + 1
            @inbounds if idx <= stop
                sx[sb+lane+1] = X[idx, 1] * invrho; sy[sb+lane+1] = X[idx, 2] * invrho; sz[sb+lane+1] = X[idx, 3] * invrho; sw[sb+lane+1] = W[idx]
            else
                sx[sb+lane+1] = 1f0; sy[sb+lane+1] = 0f0; sz[sb+lane+1] = 0f0; sw[sb+lane+1] = 0f0
            end
            sync_warp()
            if m <= $LM
                for q in 1:32
                    @inbounds begin
                        w = sw[sb+q]
                        w == 0f0 && continue
                        x = sx[sb+q]; y0 = sy[sb+q]; z = sz[sb+q]
                    end
                    r2 = x * x + y0 * y0 + z * z
                    sinv = 1f0 / r2
                    c = sqrt(sinv); sn = 0f0
                    for mm in 1:m
                        f = @inbounds(fm[mm+1]) * sinv
                        c0 = c; s0 = sn
                        c = f * (x * c0 - y0 * s0)
                        sn = f * (x * s0 + y0 * c0)
                    end
                    k_ = m < $LM ? @inbounds(km[m+1]) * sinv * z : 0f0
                    v1c = k_ * c; v1s = k_ * sn
                    pc2 = 0f0; pc1 = 0f0; ps2 = 0f0; ps1 = 0f0
                    $body
                end
            end
            sync_warp()
        end
        if ch <= nchunk
            $outw
        end
        return nothing
    end
end

# PCS deposit of an explicit element list; mesh coordinate of element j = (i0 + u), u = X ihm + f0   (x_c/hm = i0 + f0)
function k_nest_dep!(rho, M, n, X, W, ihm, f01, f02, f03, i01, i02, i03, fac)
    j = _tid()
    j > n && return nothing
    @inbounds begin
        u1 = X[j, 1] * ihm + f01; u2 = X[j, 2] * ihm + f02; u3 = X[j, 3] * ihm + f03
        _pcs3!(rho, M, i01, i02, i03, u1, u2, u3, W[j] * fac)
    end
    return nothing
end

# IC-fast 2: the same PCS deposit with WARP-AGGREGATED atomics.  Consecutive elements of a nested level are spatially compact, so all 32 lanes of a warp
# usually share the base mesh cell (the finest ~12 levels of the inner set fall into a few cells of the 48^3/144^3 image mesh): the 64 weights are then
# summed across the warp (shuffles) and one lane does the 64 atomics instead of 32 x 64 contended ones.  Otherwise per-lane atomics as `k_nest_dep!`.
# Same per-element products; only the Float32 summation order of the mesh values changes (the atomics' order is already run-dependent).
const NEST_DEP_WARP = Ref{Union{Nothing,Bool}}(nothing)     # read at run time (ZOOMLPT_NEST_DEP_WARP=0: the per-element atomics)
_depwarp() = (NEST_DEP_WARP[] === nothing && (NEST_DEP_WARP[] = get(ENV, "ZOOMLPT_NEST_DEP_WARP", "1") == "1"); NEST_DEP_WARP[]::Bool)
function k_nest_dep_warp!(rho, M, n, X, W, ihm, f01, f02, f03, i01, i02, i03, fac)
    j = _tid()
    valid = j <= n
    jj_ = valid ? j : 1
    @inbounds begin
        u1 = X[jj_, 1] * ihm + f01; u2 = X[jj_, 2] * ihm + f02; u3 = X[jj_, 3] * ihm + f03
        ww = valid ? W[jj_] * fac : 0f0
    end
    ia, wa = _pcs_stencil(u1); ib, wb = _pcs_stencil(u2); ic, wc = _pcs_stencil(u3)
    a0 = CUDA.shfl_sync(0xffffffff, ia, 1); b0 = CUDA.shfl_sync(0xffffffff, ib, 1); c0 = CUDA.shfl_sync(0xffffffff, ic, 1)
    lane = (threadIdx().x - 1) % 32
    uniform = CUDA.vote_all_sync(0xffffffff, !valid | ((ia == a0) & (ib == b0) & (ic == c0)))
    if uniform
        for c in 1:4
            k = mod(i03 + c0 + c - 1, M) + 1
            wk = ww * wc[c]
            for b in 1:4
                jm = mod(i02 + b0 + b - 1, M) + 1
                wjk = wk * wb[b]
                for a in 1:4
                    v = wjk * wa[a]
                    v += CUDA.shfl_down_sync(0xffffffff, v, 16)
                    v += CUDA.shfl_down_sync(0xffffffff, v, 8)
                    v += CUDA.shfl_down_sync(0xffffffff, v, 4)
                    v += CUDA.shfl_down_sync(0xffffffff, v, 2)
                    v += CUDA.shfl_down_sync(0xffffffff, v, 1)
                    if lane == 0
                        ii = mod(i01 + a0 + a - 1, M) + 1
                        @inbounds CUDA.@atomic rho[ii, jm, k] += v
                    end
                end
            end
        end
    elseif valid
        @inbounds _pcs3!(rho, M, i01, i02, i03, u1, u2, u3, ww)
    end
    return nothing
end
# IC-fast 3: SEGMENTED warp aggregation.  Lanes with the same base cell form runs (consecutive elements of a level row); each run is reduced with the
# descending-offset shuffle tree restricted to the run (lane + off <= run end) and its head lane does the 64 atomics.  A warp that is one run reproduces
# `k_nest_dep_warp!` bit for bit (lane 0's tree is unchanged); a warp spanning a few base cells (the coarse levels of the remainder and of the image mesh,
# ~10 elements per mesh cell) does a few x 64 atomics instead of 32 x 64 contended ones.
const NEST_DEP_SEG = Ref{Union{Nothing,Bool}}(nothing)     # ZOOMLPT_NEST_DEP_SEG=0: the round-2 kernel (uniform warps only)
_depseg() = (NEST_DEP_SEG[] === nothing && (NEST_DEP_SEG[] = get(ENV, "ZOOMLPT_NEST_DEP_SEG", "1") == "1"); NEST_DEP_SEG[]::Bool)
function k_nest_dep_seg!(rho, M, n, X, W, ihm, f01, f02, f03, i01, i02, i03, fac)
    j = _tid()
    valid = j <= n
    jj_ = valid ? j : 1
    @inbounds begin
        u1 = X[jj_, 1] * ihm + f01; u2 = X[jj_, 2] * ihm + f02; u3 = X[jj_, 3] * ihm + f03
        ww = valid ? W[jj_] * fac : 0f0
    end
    ia, wa = _pcs_stencil(u1); ib, wb = _pcs_stencil(u2); ic, wc = _pcs_stencil(u3)
    lane = (threadIdx().x - 1) % 32
    pa = CUDA.shfl_up_sync(0xffffffff, ia, 1); pb = CUDA.shfl_up_sync(0xffffffff, ib, 1); pc = CUDA.shfl_up_sync(0xffffffff, ic, 1)
    pv = CUDA.shfl_up_sync(0xffffffff, valid, 1)
    head = valid & ((lane == 0) | !pv | (ia != pa) | (ib != pb) | (ic != pc))
    heads = CUDA.vote_ballot_sync(0xffffffff, head)
    after = heads & ~((UInt32(2) << lane) - UInt32(1))                # heads strictly after this lane
    segend = after == 0 ? 31 : trailing_zeros(after) - 1
    for c in 1:4
        k = mod(i03 + ic + c - 1, M) + 1
        wk = ww * wc[c]
        for b in 1:4
            jm = mod(i02 + ib + b - 1, M) + 1
            wjk = wk * wb[b]
            for a in 1:4
                v = wjk * wa[a]
                t = CUDA.shfl_down_sync(0xffffffff, v, 16); lane + 16 <= segend && (v += t)
                t = CUDA.shfl_down_sync(0xffffffff, v, 8); lane + 8 <= segend && (v += t)
                t = CUDA.shfl_down_sync(0xffffffff, v, 4); lane + 4 <= segend && (v += t)
                t = CUDA.shfl_down_sync(0xffffffff, v, 2); lane + 2 <= segend && (v += t)
                t = CUDA.shfl_down_sync(0xffffffff, v, 1); lane + 1 <= segend && (v += t)
                if head
                    ii = mod(i01 + ia + a - 1, M) + 1
                    @inbounds CUDA.@atomic rho[ii, jm, k] += v
                end
            end
        end
    end
    return nothing
end
function _nest_dep!(rho, M, n, X, W, ihm, f01, f02, f03, i01, i02, i03, fac)
    n > 0 || return nothing
    if _depwarp() && _depseg()
        @cuda threads = 256 blocks = cld(n, 256) k_nest_dep_seg!(rho, M, n, X, W, ihm, f01, f02, f03, i01, i02, i03, fac)
    elseif _depwarp()
        @cuda threads = 256 blocks = cld(n, 256) k_nest_dep_warp!(rho, M, n, X, W, ihm, f01, f02, f03, i01, i02, i03, fac)
    else
        @cuda threads = 256 blocks = cld(n, 256) k_nest_dep!(rho, M, n, X, W, ihm, f01, f02, f03, i01, i02, i03, fac)
    end
    return nothing
end

_sum64(a) = Float64(mapreduce(Float64, +, a))

# rho .+= c·(−profile) with c = Σρ/Σprofile  (profile normalised to the discrete weight sum) or c = 1
function _nest_profile!(rho, M, hm, ic, fc, mode, edges, t, to, normalize::Bool)
    pf = CUDA.zeros(Float32, M, M, M)
    @cuda threads = 256 blocks = cld(M^3, 256) k_gen_profile!(pf, M, Float32(hm), ic[1], ic[2], ic[3], fc[1], fc[2], fc[3], mode, edges, t, to)
    c = 1.0
    if normalize
        sp = -_sum64(pf); c = sp > 0 ? _sum64(rho) / sp : 1.0
    end
    rho .+= Float32(c) .* pf
    CUDA.unsafe_free!(pf)
    return c
end

"""
    gpu_far_fields_nested(NS::NestedSetup, Dn; mesh = :auto) -> (alm, R_valid, info)

Float32 device far field of nested sources at the D nodes `Dn` (see the section header).  `mesh` = `:auto` (the margin rule of the lattice generator, ≥ 8 cells
between R_proj and the nearest remainder element, root level node-alignment avoided) or an Int M.
"""
function ZL.gpu_far_fields_nested(NS::ZL.NestedSetup, Dn::Vector{Float64}; mesh = :auto, lattice::Bool = false)
    src = NS.src; L = NS.L; lmax = NS.l_max; V1 = 1.0
    lmax <= 31 || error("GPU generator: l_max ≤ 31")
    idF = NS.idxF
    ii = NS.inner_idx; ir = NS.rem_idx
    # IC-fast 4: element sets beyond the device budget are streamed in chunks (_far_fields_nested_stream); resident below it (unchanged, bit for bit)
    (_nest_stream_force() || _nest_bytes(length(ii) + length(ir), src.order) > _nest_resident_budget()) && return _far_fields_nested_stream(NS, Dn; mesh, lattice)
    tm0 = time()
    SI = _nest_set(NS, idF[ii], NS.inner_w, NS.wF[ii])
    SR = _nest_set(NS, idF[ir], NS.rem_w, NS.wF[ir])
    timers = Dict{Symbol,Float64}(:upload => time() - tm0)
    tm(f, key) = (t0 = time(); r = f(); CUDA.synchronize(); timers[key] = get(timers, key, 0.0) + time() - t0; r)
    # ---- mesh and projection radius (Float64 host statistics of the remainder over the D range)
    rmin, _ = tm(:rmin_host) do
        r_ = ZL._nested_rmin(NS, (minimum(Dn), Dn[cld(length(Dn), 2)], maximum(Dn)))
        lattice && (r_ = min(r_, ZL._nested_rmin(NS, (0.0,))))
        (r_, nothing)
    end
    Np0 = 2^src.levelmin
    Rpfun = NS.R_proj > 0 ? NS.R_proj : (Rz -> ZL._default_rproj_nested(Rz, NS.R_S, NS.R_N))
    M = mesh === :auto ? mesh_rule(rmin, Rpfun, L; R_out = NS.R_out, t_out = NS.t_out, Np = Np0, offset = 1.0) : Int(mesh)
    hm = L / M
    Rz0 = min(NS.R_out - NS.t_out / 2, rmin) - 2 * sqrt(3.0) * hm
    R_proj = NS.R_proj > 0 ? NS.R_proj : ZL._default_rproj_nested(Rz0, NS.R_S, NS.R_N)
    tab = ZL.harm_table(lmax)
    ca = CuArray(Float32.(tab.ca)); cb = CuArray(Float32.(tab.cb)); fm = CuArray(Float32.(tab.fm)); km = CuArray(Float32.(tab.km))
    nθ = 2lmax + 2; nφ = 4lmax + 4
    Xs, _ = ZL.sphere_quadrature(R_proj, nθ, nφ)
    Xs32 = CuArray(Float32.(Xs)); ns = nθ * nφ
    vals = CUDA.zeros(Float32, ns)
    solvers = Dict{Tuple{Int,Float64},Any}()
    getsolver(M_, Lb) = get!(() -> _periodic_solver_dev(M_, Lb), solvers, (M_, Lb))
    nD = length(Dn)
    alm = zeros(ZL.nlm(lmax), nD); Rv = zeros(nD); infos = Any[]
    rho0 = exp2(floor(log2(NS.R_S - NS.t / 2)))
    edgesM = _edges(hm, NS.R_S, NS.t, NS.R_out, NS.t_out)
    t32 = Float32(NS.t); to32 = Float32(NS.t_out)
    alm_lat = lattice ? zeros(ZL.nlm(lmax), nD) : nothing
    # one node: far field of the sources currently positioned in SI/SR (X relative to the frame) with the frame at xc
    function node_alm(xc; a_dir_given = nothing)
        rvI, rvR, rminR = tm(:rmins) do; rvI, _ = _nest_rmins(SI); rvR, rminR = _nest_rmins(SR); (rvI, rvR, rminR); end
        R_zero = min(NS.R_out - NS.t_out / 2, rminR) - 2 * sqrt(3.0) * hm
        R_proj < R_zero || error("R_proj = $R_proj must be < R_zero = $R_zero (remainder mesh M = $M too coarse)")
        # (i) direct sum (IC-fast 2: the lattice reference X = qrel does not depend on D, nor does its direct sum (relative to the frame): computed once)
        a_dir = a_dir_given === nothing ? zeros(ZL.nlm(lmax)) : copy(a_dir_given)
        if SI.n > 0 && a_dir_given === nothing
            chunk = 2048; nblk = cld(SI.n, chunk)
            partial = CUDA.zeros(Float32, ZL.nlm(lmax), nblk)
            stride = iseven(lmax + 1) ? lmax + 2 : lmax + 1
            tm(:direct) do
                if _directreg()
                    @cuda threads = 32 * _NW_DIRECT blocks = cld(nblk, _NW_DIRECT) k_nest_direct_reg!(Val(lmax), partial, SI.n, chunk, nblk, SI.X, SI.W, Float32(1 / rho0), ca, cb, fm, km)
                else
                    @cuda threads = 32 blocks = nblk k_nest_direct!(partial, SI.n, chunk, SI.X, SI.W, Float32(1 / rho0), lmax, stride, ca, cb, fm, km)
                end
            end
            raw = vec(sum(Float64.(Array(partial)); dims = 2)); CUDA.unsafe_free!(partial)
            for l in 0:lmax, m in -l:l
                sc = (m == 0 ? 1.0 : sqrt(2.0)) * rho0^(-(l + 1))
                a_dir[ZL.lm_index(l, m)] = -V1 / (4π) * sc * raw[ZL.lm_index(l, m)]
            end
        end
        # (ii) remainder
        ic = floor.(Int, xc ./ hm); fc = Float32.(xc ./ hm .- ic)
        ihm = Float32(1 / hm)
        rho = CUDA.zeros(Float32, M, M, M)
        tm(:dep_rem) do
            _nest_dep!(rho, M, SR.n, SR.X, SR.W, ihm, fc[1], fc[2], fc[3], ic[1], ic[2], ic[3], Float32(1 / hm^3))
        end
        tm(:profile_rem) do
            _nest_profile!(rho, M, hm, ic, fc, 1, edgesM, t32, to32, NS.normalize_profile)
        end
        sol = getsolver(M, L)
        tm(:fft_rem) do; solve_periodic!(rho, sol, rho); end
        tm(:sample_rem) do
            @cuda threads = 128 blocks = cld(ns, 128) k_sphere1!(vals, rho, Xs32, ns, ic[1], ic[2], ic[3], fc[1], fc[2], fc[3], ihm, M)
        end
        a_rem = tm(:project) do; ZL.project_sphere(reshape(Float64.(Array(vals)), nθ, nφ), R_proj; lmax); end
        CUDA.unsafe_free!(rho)
        # (iii) image correction of the inner part
        a_img = zeros(ZL.nlm(lmax))
        if SI.n > 0
            Mi = NS.image_mesh; M3 = 3Mi; hmi = L / Mi; ihmi = Float32(1 / hmi)
            c3 = xc .+ L
            i3 = floor.(Int, c3 ./ hmi); f3 = Float32.(c3 ./ hmi .- i3)
            rho3 = CUDA.zeros(Float32, M3, M3, M3)
            tm(:img) do
                _nest_dep!(rho3, M3, SI.n, SI.X, SI.W, ihmi, f3[1], f3[2], f3[3], i3[1], i3[2], i3[3], Float32(1 / hmi^3))
                _nest_profile!(rho3, M3, hmi, i3, f3, 2, _edges(hmi, NS.R_S, NS.t, NS.R_out, NS.t_out), t32, to32, NS.normalize_profile)
                s3 = getsolver(M3, 3L); sL = getsolver(Mi, L)
                rhoL = CUDA.zeros(Float32, Mi, Mi, Mi)
                rhoL .= dropdims(sum(reshape(rho3, Mi, 3, Mi, 3, Mi, 3); dims = (2, 4, 6)); dims = (2, 4, 6))
                solve_periodic!(rho3, s3, rho3)
                solve_periodic!(rhoL, sL, rhoL)
                icc = floor.(Int, xc ./ hmi); fcc = Float32.(xc ./ hmi .- icc)
                @cuda threads = 128 blocks = cld(ns, 128) k_sphere!(vals, rho3, rhoL, Xs32, ns, icc[1], icc[2], icc[3], fcc[1], fcc[2], fcc[3], ihmi, Mi)
                CUDA.unsafe_free!(rho3); CUDA.unsafe_free!(rhoL)
            end
            a_img = tm(:project) do; ZL.project_sphere(reshape(Float64.(Array(vals)), nθ, nφ), R_proj; lmax); end
            if ZL.IMAGE_DIPOLE_FIX[]
                pdip = tm(:dipole) do; [Float64(mapreduce((w, x) -> Float64(w) * Float64(x), +, SI.W, @view(SI.X[:, c]))) for c in 1:3]; end
                ZL._add_image_dipole!(a_img, pdip, L)
            end
        end
        alm_k = a_dir .+ a_rem .+ a_img
        return alm_k, min(rvI, rvR), (; a_direct = a_dir, a_rem, a_img, R_zero)
    end
    lat_dir = Ref{Any}(nothing)
    for (kD, D) in enumerate(Dn)
        xc = ZL.nested_frame(NS, D)[1]                  # absolute, Float64: only enters through its fractional mesh coordinate
        wD = ZL.order_weights(NS.law, D, max(2, NS.src.order)); tm(:positions) do; _nest_positions!(SI, wD); _nest_positions!(SR, wD); end
        a_k, rv_k, inf_k = node_alm(xc)
        alm[:, kD] = a_k; Rv[kD] = rv_k; push!(infos, inf_k)
        if lattice            # P6b: the unperturbed lattice (Ψ = 0: X = qrel) at the SAME frame position, mesh and projection
            _nest_positions!(SI, zeros(max(2, NS.src.order))); _nest_positions!(SR, zeros(max(2, NS.src.order)))
            a_l, _, inf_l = node_alm(xc; a_dir_given = lat_dir[])
            lat_dir[] === nothing && (lat_dir[] = inf_l.a_direct)
            alm_lat[:, kD] = a_l
        end
    end
    CUDA.unsafe_free!(Xs32); CUDA.unsafe_free!(vals)
    _nest_free!(SI); _nest_free!(SR); empty!(solvers)
    timers[:total] = time() - tm0
    return alm, Rv, (; M, R_proj, rmin, timers, infos, ninner = SI.n, nrem = SR.n, alm_lattice = alm_lat)
end

# ================================================================================================
# IC-fast 4: the nested far field with the element sets STREAMED (level 28: ~1.3e9 inner + remainder elements, ~80 B each on the device)
# ================================================================================================
# The resident generator positions both sets per D node and runs the direct sum, the remainder / image deposits and the dipole sum on them.  Streamed:
# the sets are built on the host in chunks (pinned, chunk = a multiple of the 2048-element direct-sum chunk, the same per-element conversions as
# _nest_set), each chunk is uploaded ONCE and all D nodes are processed on it (positions, r_min partials, direct-sum partials, deposits into per-node
# meshes, dipole partials; the lattice pass likewise); then per node the profiles, solves, sphere samples and projections as in node_alm.
# Same arithmetic per element and per mesh; the direct-sum partials are accumulated column by column in chunk order (= the resident
# sum(Float64.(partial); dims = 2), checked in the unit test), the deposits are Float32 atomics (order-dependent in the resident path too), the dipole and
# the r_min reductions are exact / order-free up to Float64 round-off.
const NEST_RES = Ref{Union{Nothing,Float64}}(nothing)
_nest_resident_budget() = (NEST_RES[] === nothing && (NEST_RES[] = parse(Float64, get(ENV, "ZOOMLPT_NEST_RESIDENT_GIB", "30")) * 2^30); NEST_RES[]::Float64)
const NEST_STREAM_FORCE = Ref(false)
_nest_stream_force() = NEST_STREAM_FORCE[] || get(ENV, "ZOOMLPT_NEST_STREAM", "0") == "1"
"device bytes of a resident NestSet pair: Qh, Ql, A, B, X (+ one n x 3 per growth component beyond two) Float32 and W, wF"
_nest_bytes(n, order) = Float64(n) * (12 * (5 + max(0, order - 2)) + 8)
"host chunks (pinned) of a nested set: the per-element conversions of `_nest_set`"
function _nest_host_chunks(NS::ZL.NestedSetup, ids::Vector{Int}, wvec::Vector{Float64}, wF::Vector{Float64}, nc::Int)
    src = NS.src; n = length(ids); nch = cld(n, nc); no = max(0, src.order - 2)
    src.order <= 2 || NS.law !== nothing || error("nested GPU generator: LPT order ≤ 2 (MUSIC provides ψ₁, ψ₂); orders 3.. only with a growth law (P7a)")
    bm = src.bulk .- NS.mean_psi
    chunks = map(1:nch) do q
        m = min(nc, n - (q - 1) * nc)
        (; n = m, Qh = Matrix{Float32}(undef, m, 3), Ql = Matrix{Float32}(undef, m, 3), A = Matrix{Float32}(undef, m, 3), B = zeros(Float32, m, 3),
           C = [Matrix{Float32}(undef, m, 3) for _ in 1:no], W = Vector{Float32}(undef, m), wF = Vector{Float32}(undef, m))
    end
    Threads.@threads for a in 1:n
        q = (a - 1) ÷ nc + 1; i = a - (q - 1) * nc; ch = chunks[q]; e = ids[a]
        @inbounds for c in 1:3
            x = src.qrel[c, e]; qh = Float32(x)
            ch.Qh[i, c] = qh; ch.Ql[i, c] = Float32(x - Float64(qh))
            ch.A[i, c] = Float32(src.psi[1][c, e] + bm[c, 1])
            src.order >= 2 && (ch.B[i, c] = Float32(src.psi[2][c, e] + bm[c, 2]))
            for o in 1:no; ch.C[o][i, c] = Float32(src.psi[2+o][c, e] + bm[c, 2+o]); end
        end
        @inbounds ch.W[i] = Float32(src.V[e] * wvec[a]); @inbounds ch.wF[i] = Float32(wF[a])
    end
    for ch in chunks, a in (ch.Qh, ch.Ql, ch.A, ch.B, ch.W, ch.wF, ch.C...); CUDA.pin(a); ZL.PINNED_EXTRA[] += sizeof(a); end
    ZL.DeepDisp.ledger!("table set chunks (Qh, Ql, A, B, C, W, wF Float32)", Float64(sum(sum(sizeof, (ch.Qh, ch.Ql, ch.A, ch.B, ch.W, ch.wF, ch.C...)) for ch in chunks; init=0)); where="pinned")
    return chunks
end
_nest_dev(ch) = NestSet(ch.n, CuArray(ch.Qh), CuArray(ch.Ql), CuArray(ch.A), CuArray(ch.B), [CuArray(c) for c in ch.C], CuArray(ch.W), CuArray(ch.wF), CuArray{Float32}(undef, ch.n, 3))

function _far_fields_nested_stream(NS::ZL.NestedSetup, Dn::Vector{Float64}; mesh = :auto, lattice::Bool = false)
    src = NS.src; L = NS.L; lmax = NS.l_max; V1 = 1.0
    idF = NS.idxF; ii = NS.inner_idx; ir = NS.rem_idx
    tm0 = time()
    nc = 2048 * max(1, parse(Int, get(ENV, "ZOOMLPT_NEST_CHUNK", string(1 << 26))) ÷ 2048)       # elements per chunk (64 Mi: ~5 GB on the device)
    HI = _nest_host_chunks(NS, idF[ii], NS.inner_w, NS.wF[ii], nc)
    HR = _nest_host_chunks(NS, idF[ir], NS.rem_w, NS.wF[ir], nc)
    nI = length(ii); nR = length(ir)
    timers = Dict{Symbol,Float64}(:host_sets => time() - tm0)
    tm(f, key) = (t0 = time(); r = f(); CUDA.synchronize(); timers[key] = get(timers, key, 0.0) + time() - t0; r)
    rmin, _ = tm(:rmin_host) do
        r_ = ZL._nested_rmin(NS, (minimum(Dn), Dn[cld(length(Dn), 2)], maximum(Dn)))
        lattice && (r_ = min(r_, ZL._nested_rmin(NS, (0.0,))))
        (r_, nothing)
    end
    Np0 = 2^src.levelmin
    Rpfun = NS.R_proj > 0 ? NS.R_proj : (Rz -> ZL._default_rproj_nested(Rz, NS.R_S, NS.R_N))
    M = mesh === :auto ? mesh_rule(rmin, Rpfun, L; R_out = NS.R_out, t_out = NS.t_out, Np = Np0, offset = 1.0) : Int(mesh)
    hm = L / M
    Rz0 = min(NS.R_out - NS.t_out / 2, rmin) - 2 * sqrt(3.0) * hm
    R_proj = NS.R_proj > 0 ? NS.R_proj : ZL._default_rproj_nested(Rz0, NS.R_S, NS.R_N)
    tab = ZL.harm_table(lmax)
    ca = CuArray(Float32.(tab.ca)); cb = CuArray(Float32.(tab.cb)); fm = CuArray(Float32.(tab.fm)); km = CuArray(Float32.(tab.km))
    nθ = 2lmax + 2; nφ = 4lmax + 4
    Xs, _ = ZL.sphere_quadrature(R_proj, nθ, nφ)
    Xs32 = CuArray(Float32.(Xs)); ns = nθ * nφ
    vals = CUDA.zeros(Float32, ns)
    nD = length(Dn); nlm = ZL.nlm(lmax)
    rho0 = exp2(floor(log2(NS.R_S - NS.t / 2)))
    t32 = Float32(NS.t); to32 = Float32(NS.t_out); ihm = Float32(1 / hm)
    Mi = NS.image_mesh; M3 = 3Mi; hmi = L / Mi; ihmi = Float32(1 / hmi)
    # per pass (actual D nodes, and the lattice X = qrel at the same frames): frames, weights, mesh offsets, accumulators
    passes = lattice ? (false, true) : (false,)
    xcs = [ZL.nested_frame(NS, D)[1] for D in Dn]
    wDs = [ZL.order_weights(NS.law, D, max(2, NS.src.order)) for D in Dn]
    icr = [floor.(Int, xc ./ hm) for xc in xcs]; fcr = [Float32.(xc ./ hm .- icr[k]) for (k, xc) in enumerate(xcs)]
    i3s = [floor.(Int, (xc .+ L) ./ hmi) for xc in xcs]; f3s = [Float32.((xc .+ L) ./ hmi .- i3s[k]) for (k, xc) in enumerate(xcs)]
    acc = Dict{Bool,Any}()
    for lat in passes
        acc[lat] = (; rho = [CUDA.zeros(Float32, M, M, M) for _ in 1:nD], rho3 = [nI > 0 ? CUDA.zeros(Float32, M3, M3, M3) : nothing for _ in 1:nD],
                    raw = [zeros(nlm) for _ in 1:(lat ? 1 : nD)], rvI = fill(Inf, nD), rvR = fill(Inf, nD), rminR = fill(Inf, nD), pdip = [zeros(3) for _ in 1:nD])
    end
    stride = iseven(lmax + 1) ? lmax + 2 : lmax + 1
    function direct!(raw, S)
        S.n > 0 || return
        chunk = 2048; nblk = cld(S.n, chunk)
        partial = CUDA.zeros(Float32, nlm, nblk)
        tm(:direct) do
            if _directreg()
                @cuda threads = 32 * _NW_DIRECT blocks = cld(nblk, _NW_DIRECT) k_nest_direct_reg!(Val(lmax), partial, S.n, chunk, nblk, S.X, S.W, Float32(1 / rho0), ca, cb, fm, km)
            else
                @cuda threads = 32 blocks = nblk k_nest_direct!(partial, S.n, chunk, S.X, S.W, Float32(1 / rho0), lmax, stride, ca, cb, fm, km)
            end
        end
        P = Array(partial); CUDA.unsafe_free!(partial)
        @inbounds for j in 1:nblk, i in 1:nlm; raw[i] += Float64(P[i, j]); end          # (column order = the resident sum over dims = 2)
    end
    # ---- the sweep over the chunks: each uploaded once
    for (inner, H) in ((true, HI), (false, HR)), ch in H
        S = tm(:upload) do; _nest_dev(ch); end
        for lat in passes, kD in 1:nD
            a = acc[lat]
            tm(:positions) do; _nest_positions!(S, lat ? zeros(max(2, NS.src.order)) : wDs[kD]); end
            rv, rm = tm(:rmins) do; _nest_rmins(S); end
            if inner
                a.rvI[kD] = min(a.rvI[kD], rv)
                (!lat || kD == 1) && direct!(a.raw[lat ? 1 : kD], S)               # (the lattice direct sum does not depend on the frame: once)
                tm(:img) do; _nest_dep!(a.rho3[kD], M3, S.n, S.X, S.W, ihmi, f3s[kD][1], f3s[kD][2], f3s[kD][3], i3s[kD][1], i3s[kD][2], i3s[kD][3], Float32(1 / hmi^3)); end
                ZL.IMAGE_DIPOLE_FIX[] && tm(:dipole) do; for c in 1:3; a.pdip[kD][c] += Float64(mapreduce((w, x) -> Float64(w) * Float64(x), +, S.W, @view(S.X[:, c]))); end; end
            else
                a.rvR[kD] = min(a.rvR[kD], rv); a.rminR[kD] = min(a.rminR[kD], rm)
                tm(:dep_rem) do; _nest_dep!(a.rho[kD], M, S.n, S.X, S.W, ihm, fcr[kD][1], fcr[kD][2], fcr[kD][3], icr[kD][1], icr[kD][2], icr[kD][3], Float32(1 / hm^3)); end
            end
        end
        _nest_free!(S)
    end
    ZL.PINNED_EXTRA[] -= sum(sum(sizeof, (ch.Qh, ch.Ql, ch.A, ch.B, ch.W, ch.wF, ch.C...)) for ch in vcat(HI, HR); init=0)
    HI = nothing; HR = nothing; GC.gc(true)
    # ---- per node: the remainder and image meshes as node_alm
    solvers = Dict{Tuple{Int,Float64},Any}()
    getsolver(M_, Lb) = get!(() -> _periodic_solver_dev(M_, Lb), solvers, (M_, Lb))
    edgesM = _edges(hm, NS.R_S, NS.t, NS.R_out, NS.t_out); edges3 = _edges(hmi, NS.R_S, NS.t, NS.R_out, NS.t_out)
    function node(lat, kD)
        a = acc[lat]; xc = xcs[kD]
        R_zero = min(NS.R_out - NS.t_out / 2, nR > 0 ? a.rminR[kD] : Inf) - 2 * sqrt(3.0) * hm
        R_proj < R_zero || error("R_proj = $R_proj must be < R_zero = $R_zero (remainder mesh M = $M too coarse)")
        a_dir = zeros(nlm); raw = a.raw[lat ? 1 : kD]
        if nI > 0
            for l in 0:lmax, m in -l:l
                sc = (m == 0 ? 1.0 : sqrt(2.0)) * rho0^(-(l + 1))
                a_dir[ZL.lm_index(l, m)] = -V1 / (4π) * sc * raw[ZL.lm_index(l, m)]
            end
        end
        rho = a.rho[kD]
        tm(:profile_rem) do; _nest_profile!(rho, M, hm, icr[kD], fcr[kD], 1, edgesM, t32, to32, NS.normalize_profile); end
        sol = getsolver(M, L)
        tm(:fft_rem) do; solve_periodic!(rho, sol, rho); end
        tm(:sample_rem) do
            @cuda threads = 128 blocks = cld(ns, 128) k_sphere1!(vals, rho, Xs32, ns, icr[kD][1], icr[kD][2], icr[kD][3], fcr[kD][1], fcr[kD][2], fcr[kD][3], ihm, M)
        end
        a_rem = tm(:project) do; ZL.project_sphere(reshape(Float64.(Array(vals)), nθ, nφ), R_proj; lmax); end
        CUDA.unsafe_free!(rho)
        a_img = zeros(nlm)
        if nI > 0
            rho3 = a.rho3[kD]
            tm(:img) do
                _nest_profile!(rho3, M3, hmi, i3s[kD], f3s[kD], 2, edges3, t32, to32, NS.normalize_profile)
                s3 = getsolver(M3, 3L); sL = getsolver(Mi, L)
                rhoL = CUDA.zeros(Float32, Mi, Mi, Mi)
                rhoL .= dropdims(sum(reshape(rho3, Mi, 3, Mi, 3, Mi, 3); dims = (2, 4, 6)); dims = (2, 4, 6))
                solve_periodic!(rho3, s3, rho3)
                solve_periodic!(rhoL, sL, rhoL)
                icc = floor.(Int, xc ./ hmi); fcc = Float32.(xc ./ hmi .- icc)
                @cuda threads = 128 blocks = cld(ns, 128) k_sphere!(vals, rho3, rhoL, Xs32, ns, icc[1], icc[2], icc[3], fcc[1], fcc[2], fcc[3], ihmi, Mi)
                CUDA.unsafe_free!(rho3); CUDA.unsafe_free!(rhoL)
            end
            a_img = tm(:project) do; ZL.project_sphere(reshape(Float64.(Array(vals)), nθ, nφ), R_proj; lmax); end
            ZL.IMAGE_DIPOLE_FIX[] && ZL._add_image_dipole!(a_img, a.pdip[kD], L)
        end
        return a_dir .+ a_rem .+ a_img, min(a.rvI[kD], a.rvR[kD]), (; a_direct = a_dir, a_rem, a_img, R_zero)
    end
    alm = zeros(nlm, nD); Rv = zeros(nD); infos = Any[]; alm_lat = lattice ? zeros(nlm, nD) : nothing
    for kD in 1:nD
        a_k, rv_k, inf_k = node(false, kD); alm[:, kD] = a_k; Rv[kD] = rv_k; push!(infos, inf_k)
        lattice && (alm_lat[:, kD] = node(true, kD)[1])
    end
    CUDA.unsafe_free!(Xs32); CUDA.unsafe_free!(vals); empty!(solvers)
    timers[:total] = time() - tm0
    return alm, Rv, (; M, R_proj, rmin, timers, infos, ninner = nI, nrem = nR, alm_lattice = alm_lat, streamed = true, chunk = nc)
end

# ================================================================================================
# IC-fast 3: nested_r2_extrema on the device (nested_valid_range at level 27: 3.7e8 elements x 120 D on the 8 host cores, 20 s)
# ================================================================================================
# Element data (q, ψ_o + bulk_o − m_o; Float64, gathered on the host with threads in chunks) streamed to the device; block = up to 128 D values (thread k
# = D index), each block sweeps a tile of elements (staged in shared memory, read by all threads), keeps op over its tile per D and writes one partial;
# op (max/min) of the partials is order-independent, and the per-element arithmetic is that of `nested_r2_extrema` (no FMA contraction), so the result
# is bit-identical to the CPU.
function k_r2ext!(part, q, dp, n, order, W, nD, ismax, tile, legacy, Dsf)
    k = threadIdx().x; blk = blockIdx().x
    sq = CuStaticSharedArray(Float64, (3, 64)); sd = CuStaticSharedArray(Float64, (3, 4, 64))
    acc = ismax ? -Inf : Inf
    lo = (blk - 1) * tile
    hi = min(n, lo + tile)
    e0 = lo
    while e0 < hi
        m = min(64, hi - e0)
        t = threadIdx().x
        while t <= 3 * m
            e = (t - 1) ÷ 3 + 1; c = (t - 1) % 3 + 1
            @inbounds sq[c, e] = q[c, e0+e]
            for o in 1:order; @inbounds sd[c, o, e] = dp[c, o, e0+e]; end
            t += blockDim().x
        end
        sync_threads()
        if k <= nD
            for e in 1:m
                @inbounds begin
                    v1 = sq[1, e]; v2 = sq[2, e]; v3 = sq[3, e]
                    if legacy
                        Dn = 1.0; D = Dsf[k]
                        for o in 1:order
                            Dn *= D
                            v1 += Dn * sd[1, o, e]; v2 += Dn * sd[2, o, e]; v3 += Dn * sd[3, o, e]
                        end
                    else
                        for o in 1:order
                            w = W[o, k]
                            v1 += w * sd[1, o, e]; v2 += w * sd[2, o, e]; v3 += w * sd[3, o, e]
                        end
                    end
                    r2 = v1 * v1 + v2 * v2 + v3 * v3
                    acc = ismax ? max(acc, r2) : min(acc, r2)
                end
            end
        end
        sync_threads()
        e0 += m
    end
    k <= nD && (@inbounds part[k, blk] = acc)
    return nothing
end
function ZL.gpu_r2_extrema(NS::ZL.NestedSetup, idx::AbstractVector{Int}, Ds::AbstractVector{<:Real}, op::F) where {F}
    src = NS.src; order = src.order; nD = length(Ds)
    (order <= 4 && nD <= 1024) || return ZL.nested_r2_extrema(NS, idx, Ds, op)
    ismax = op === max; init = ismax ? -Inf : Inf
    isempty(idx) && return fill(init, nD)
    legacy = NS.law === nothing
    W = legacy ? zeros(order, nD) : reduce(hcat, [Float64.(ZL.order_weights(NS.law, D, order)) for D in Ds])
    bm = [src.bulk[c, o] - NS.mean_psi[c, o] for c in 1:3, o in 1:order]
    dW = CuArray(W); dD = CuArray(Float64.(Ds))
    res = fill(init, nD); CH = 1 << 24; tile = 4096; nthr = max(32, 32 * cld(nD, 32))
    qh = Matrix{Float64}(undef, 3, min(CH, length(idx))); dh = Array{Float64}(undef, 3, order, min(CH, length(idx)))
    for c0 in 1:CH:length(idx)
        c1 = min(length(idx), c0 + CH - 1); m = c1 - c0 + 1
        Threads.@threads for a in 1:m
            e = idx[c0+a-1]
            @inbounds for c in 1:3
                qh[c, a] = src.qrel[c, e]
                for o in 1:order; dh[c, o, a] = src.psi[o][c, e] + bm[c, o]; end
            end
        end
        dq = CuArray(view(qh, :, 1:m)); ddp = CuArray(view(dh, :, :, 1:m))
        nb = cld(m, tile); part = CUDA.fill(init, nD, nb)
        @cuda threads = nthr blocks = nb k_r2ext!(part, dq, ddp, m, order, dW, nD, ismax, tile, legacy, dD)
        r = Array(ismax ? maximum(part; dims = 2) : minimum(part; dims = 2))
        for k in 1:nD; res[k] = op(res[k], r[k]); end
        CUDA.unsafe_free!(dq); CUDA.unsafe_free!(ddp); CUDA.unsafe_free!(part)
    end
    CUDA.unsafe_free!(dW); CUDA.unsafe_free!(dD)
    return res
end

include("pm_stream.jl")
include("peakpatch_gpu.jl")

end # module
