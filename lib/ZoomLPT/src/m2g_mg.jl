# MUSIC2 -> GPU faithful port, step P2: the FAS multigrid Poisson solve (mg_solver.hh, mg_interp.hh (interp_O7_fluxcorr),
# mg_operators.hh (mg_straight, mg_cubic), fd_schemes.hh (stencil_19P, Laplace_flux_O6), poisson.cc:61-154).
# Reference: ~/Projects/music branch music2-deep, instrumented copy music2-deep-gpuref @7c672d2; step map §3.
#
# Storage: every level is an array (nz+2NB, ny+2NB, nx+2NB) (Julia column-major == MUSIC's C order [x][y][z] with ghosts, NB = 4).
# Logical cell (i,j,k) (x,y,z) lives at a[k+NB+1, j+NB+1, i+NB+1].  Element type T (Float32 production; Float64 for parity tests).
#
# The ONE deliberate deviation from MUSIC: the Gauss-Seidel smoother.  MUSIC's red-black colouring (ix+iy+iz)%2 races for the 19-point
# (+-3) stencil, and a GPU sweep cannot be bit-identical to the serial lexicographic order, so the sweep is done with the race-free
# colouring (i+j+k) mod 4 (four sub-sweeps colour 0..3; same per-cell update formula).  Everything else is a line-by-line port,
# including the order-dependent corner cells of the interp_O7_fluxcorr serial fill (phased block kernels, see `interp_cf!`).
module M2GMG

using KernelAbstractions, Printf
include(joinpath(@__DIR__, "m2g_store.jl"))
using .M2GStore
import .M2GStore: host_get!, host_fill!, ro, scoped, discard!, prefetch!, zero_levels!, elt

export mixed_cycle!, solve_mixed!, M2GStore, host_fill!, SMOOTHER, Geo, MG, make_mg, set_f!, solve!, interp_cf!, residual_stats, twogrid!, apply_laplace!, host_level, load_level!

const NB = 4
const SMOOTHER = Ref(Symbol(get(ENV, "M2G_SMOOTHER", "blk")))   # :wave (exact serial red-black order, diagonal planes), :blk (same order, blocked wavefront, bit-identical), :mod4 (race-free (i+j+k) mod 4 colouring)

@inline ld(a, i, j, k) = @inbounds a[k+NB+1, j+NB+1, i+NB+1]
@inline st!(a, i, j, k, v) = @inbounds a[k+NB+1, j+NB+1, i+NB+1] = v
# normal-axis d, normal index n, transverse (a, b): d=1: (n,a,b)=(x,y,z); d=2: (a,n,b)=(x,z); d=3: (a,b,n)=(x,y)
@inline ld3(arr, d, n, a, b) = d == 1 ? ld(arr, n, a, b) : (d == 2 ? ld(arr, a, n, b) : ld(arr, a, b, n))
@inline st3!(arr, d, n, a, b, v) = d == 1 ? st!(arr, n, a, b, v) : (d == 2 ? st!(arr, a, n, b, v) : st!(arr, a, b, n, v))

# ------------------------------------------------------------------------------------------------------------------------------
# 19-point 6th-order Laplacian (fd_schemes.hh:287-342).  S = arithmetic type (Float64 for the residual norms)
@inline function lap_apply(S, u, i, j, k)
    # Algebraically identical to (2*s3 - 27*s2 + 270*s1 - 1470*c)/180 (the stencil weights sum to zero), evaluated on the
    # differences (u_m - c) so that Float32 does not cancel catastrophically on smooth potentials (error eps*|differences|, not eps*|u|).
    c = S(ld(u, i, j, k))
    s3 = (S(ld(u, i - 3, j, k)) - c) + (S(ld(u, i + 3, j, k)) - c) + (S(ld(u, i, j - 3, k)) - c) + (S(ld(u, i, j + 3, k)) - c) + (S(ld(u, i, j, k - 3)) - c) + (S(ld(u, i, j, k + 3)) - c)
    s2 = (S(ld(u, i - 2, j, k)) - c) + (S(ld(u, i + 2, j, k)) - c) + (S(ld(u, i, j - 2, k)) - c) + (S(ld(u, i, j + 2, k)) - c) + (S(ld(u, i, j, k - 2)) - c) + (S(ld(u, i, j, k + 2)) - c)
    s1 = (S(ld(u, i - 1, j, k)) - c) + (S(ld(u, i + 1, j, k)) - c) + (S(ld(u, i, j - 1, k)) - c) + (S(ld(u, i, j + 1, k)) - c) + (S(ld(u, i, j, k - 1)) - c) + (S(ld(u, i, j, k + 1)) - c)
    return (S(2) * s3 - S(27) * s2 + S(270) * s1) / S(180)
end
@inline function lap_rhs(S, u, i, j, k)
    s3 = S(ld(u, i - 3, j, k)) + S(ld(u, i + 3, j, k)) + S(ld(u, i, j - 3, k)) + S(ld(u, i, j + 3, k)) + S(ld(u, i, j, k - 3)) + S(ld(u, i, j, k + 3))
    s2 = S(ld(u, i - 2, j, k)) + S(ld(u, i + 2, j, k)) + S(ld(u, i, j - 2, k)) + S(ld(u, i, j + 2, k)) + S(ld(u, i, j, k - 2)) + S(ld(u, i, j, k + 2))
    s1 = S(ld(u, i - 1, j, k)) + S(ld(u, i + 1, j, k)) + S(ld(u, i, j - 1, k)) + S(ld(u, i, j + 1, k)) + S(ld(u, i, j, k - 1)) + S(ld(u, i, j, k + 1))
    return (S(2) * s3 - S(27) * s2 + S(270) * s1) / S(180)
end
# Laplace_flux_O6 (fd_schemes.hh:398-447) along axis d at normal index i, transverse (a,b)
@inline function lflux(d, idir, c, i, a, b)
    T = eltype(c)
    fac = -T(idir) / T(180)
    return fac * (T(2) * ld3(c, d, i - 3, a, b) - T(25) * ld3(c, d, i - 2, a, b) + T(245) * ld3(c, d, i - 1, a, b) - T(245) * ld3(c, d, i, a, b) +
                  T(25) * ld3(c, d, i + 1, a, b) - T(2) * ld3(c, d, i + 2, a, b))
end

# ------------------------------------------------------------------------------------------------------------------------------
# smoother: race-free (i+j+k) mod 4 colouring, same update u = (rhs(u) + h2 f) * c0, c0 = -1/ccoeff
@kernel function k_gs!(u, @Const(f), h2, c0, color, nx, ny, nz)
    m, j, i = @index(Global, NTuple)
    i0 = i - 1
    j0 = j - 1
    k = 4 * (m - 1) + mod(color - i0 - j0, 4)
    if k < nz
        T = eltype(u)
        # (rhs + h2 f)*c0 with c0*(-ccoeff)=1  ==  c + c0*(apply + h2 f)   (same update, difference form)
        st!(u, i0, j0, k, ld(u, i0, j0, k) + c0 * (lap_apply(T, u, i0, j0, k) + h2 * ld(f, i0, j0, k)))
    end
end

# EXACT serial-order red-black GS by wavefronts.  In MUSIC's sweep (colour (i+j+k)%2, lexicographic order inside a colour) a cell only
# reads same-colour cells at axis distance 2 (all other stencil reads are the other colour, frozen during the colour pass); the
# lexicographically earlier ones are the (-2) neighbours, the later ones the (+2) neighbours.  Processing the diagonal planes
# p = i+j+k = colour, colour+2, ... in order therefore reproduces the serial sweep exactly (cells within a plane are independent).
@kernel function k_gs_wave!(u, @Const(f), h2, c0, p, nx, ny, nz)
    j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1
    k = p - i0 - j0
    if k >= 0 && k < nz
        T = eltype(u)
        # (rhs + h2 f)*c0 with c0*(-ccoeff)=1  ==  c + c0*(apply + h2 f)   (same update, difference form)
        st!(u, i0, j0, k, ld(u, i0, j0, k) + c0 * (lap_apply(T, u, i0, j0, k) + h2 * ld(f, i0, j0, k)))
    end
end

# Blocked wavefront (bit-identical to k_gs_wave!, same dependency DAG): a thread owns (i, j) and walks m consecutive same-colour cells along k (q = 0.., k = 2q + parity) serially
# (the (k-2) dependency lives inside the thread, its loads hit the same cache lines), waves t = floor(i/2) + floor(j/2) + Q with Q = q-block: the (i-2, j) and (i, j-2) dependencies are
# wave t-1, (i, j, k-2m) is t-1 as well.  Fewer sectors per cell than the diagonal planes (one thread = one cache-line column instead of one cell per line).
@kernel function k_gs_blk!(u, @Const(f), h2, c0, color, t, m, nq, nz)
    j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1
    Q = t - (i0 >> 1) - (j0 >> 1)
    if Q >= 0 && Q * m < nq
        T = eltype(u)
        par = mod(color - i0 - j0, 2)
        for q in Q*m:min(Q * m + m, nq)-1
            k = 2q + par
            if k < nz
                st!(u, i0, j0, k, ld(u, i0, j0, k) + c0 * (lap_apply(T, u, i0, j0, k) + h2 * ld(f, i0, j0, k)))
            end
        end
    end
end
const GS_M = Ref(parse(Int, get(ENV, "M2G_GSB", "32")))

# mg_straight::restrict: 8-cell mean of the fine cells onto the covered coarse cells (offset o in coarse indices)
@kernel function k_restrict!(V, @Const(v), ox, oy, oz)
    k, j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1; k0 = k - 1
    i2 = 2 * i0; j2 = 2 * j0; k2 = 2 * k0
    T = eltype(V)
    st!(V, i0 + ox, j0 + oy, k0 + oz, T(0.125) * (ld(v, i2 + 1, j2, k2) + ld(v, i2, j2 + 1, k2) + ld(v, i2, j2, k2 + 1) + ld(v, i2 + 1, j2 + 1, k2) +
                                                  ld(v, i2 + 1, j2, k2 + 1) + ld(v, i2 + 1, j2 + 1, k2 + 1) + ld(v, i2, j2 + 1, k2 + 1) + ld(v, i2, j2, k2)))
end

# tLu(coarse covered) = 1/8 sum_{8 children} apply(uf)/h2   (mg_solver.hh:289-297)
@kernel function k_tlu!(tLu, @Const(uf), ox, oy, oz, h2)
    k, j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1; k0 = k - 1
    ii = 2 * i0; jj = 2 * j0; kk = 2 * k0
    T = eltype(tLu)
    s = lap_apply(T, uf, ii, jj, kk) + lap_apply(T, uf, ii, jj, kk + 1) + lap_apply(T, uf, ii, jj + 1, kk) + lap_apply(T, uf, ii, jj + 1, kk + 1) +
        lap_apply(T, uf, ii + 1, jj, kk) + lap_apply(T, uf, ii + 1, jj, kk + 1) + lap_apply(T, uf, ii + 1, jj + 1, kk) + lap_apply(T, uf, ii + 1, jj + 1, kk + 1)
    st!(tLu, i0 + ox, j0 + oy, k0 + oz, T(0.125) * s / h2)
end

# fc(covered) += tLu - apply(uc)/(4 h2)   (mg_solver.hh:300-313)
@kernel function k_fcupd!(fc, @Const(tLu), @Const(uc), ox, oy, oz, h2)
    k, j, i = @index(Global, NTuple)
    ix = i - 1 + ox; iy = j - 1 + oy; iz = k - 1 + oz
    T = eltype(fc)
    st!(fc, ix, iy, iz, ld(fc, ix, iy, iz) + (ld(tLu, ix, iy, iz) - lap_apply(T, uc, ix, iy, iz) / (T(4) * h2)))
end

# prolong_add of the correction cc = uc - ucsave (piecewise constant), fused: uf(child) += uc(p) - ucsave(p)
@kernel function k_prolong_add!(uf, @Const(uc), @Const(ucsave), ox, oy, oz, nx2, ny2, nz2)
    k, j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1; k0 = k - 1
    if i0 < nx2 && j0 < ny2 && k0 < nz2     # nx2 = 2*(nx/2): cells of an odd edge are not touched (as MUSIC)
        p = (i0 >> 1) + ox; q = (j0 >> 1) + oy; r = (k0 >> 1) + oz
        st!(uf, i0, j0, k0, ld(uf, i0, j0, k0) + (ld(uc, p, q, r) - ld(ucsave, p, q, r)))
    end
end

# make_periodic for n >= NB in all axes: every ghost cell == the wrapped interior cell (the x/y/z phases of MUSIC read only
# interior cells, so the sequential triple loop equals a pure wrap).  ndrange = padded array
@kernel function k_periodic!(u, nx, ny, nz)
    k, j, i = @index(Global, NTuple)
    i0 = i - 1 - NB; j0 = j - 1 - NB; k0 = k - 1 - NB
    if i0 < 0 || i0 >= nx || j0 < 0 || j0 >= ny || k0 < 0 || k0 >= nz
        st!(u, i0, j0, k0, ld(u, mod(i0, nx), mod(j0, ny), mod(k0, nz)))
    end
end
# tiny levels (n < NB): literal serial port of make_periodic (mg_solver.hh:599-646), C remainder semantics, one thread
@kernel function k_periodic_serial!(u, nx, ny, nz)
    t = @index(Global)
    if t == 1
        nb = NB
        for iy in -nb:ny+nb-1, iz in -nb:nz+nb-1
            iiy = rem(iy + ny, ny); iiz = rem(iz + nz, nz)
            for i in -nb:-1
                st!(u, i, iy, iz, ld(u, nx + i, iiy, iiz))
                st!(u, nx - 1 - i, iy, iz, ld(u, -1 - i, iiy, iiz))
            end
        end
        for ix in -nb:nx+nb-1, iz in -nb:nz+nb-1
            iix = rem(ix + nx, nx); iiz = rem(iz + nz, nz)
            for i in -nb:-1
                st!(u, ix, i, iz, ld(u, iix, ny + i, iiz))
                st!(u, ix, ny - 1 - i, iz, ld(u, iix, -1 - i, iiz))
            end
        end
        for ix in -nb:nx+nb-1, iy in -nb:ny+nb-1
            iix = rem(ix + nx, nx); iiy = rem(iy + ny, ny)
            for i in -nb:-1
                st!(u, ix, iy, i, ld(u, iix, iiy, nz + i))
                st!(u, ix, iy, nz - 1 - i, ld(u, iix, iiy, -1 - i))
            end
        end
    end
end

# ------------------------------------------------------------------------------------------------------------------------------
# mg_cubic::prolong_bnd: tricubic (Catmull-Rom-like [-1.5,14.5,55.5,-4.5]/64) values for ALL 4 fine ghost layers incl. edges/corners.
# One thread per fine ghost cell (shell enumerated as three slabs: x-ghost, y-ghost, z-ghost).
@inline function cubw(s, m)       # weight m (0..3) for child parity s (1: right child, 0: left child); exact in Float32
    if s == 1
        return m == 0 ? -4.5 / 64 : (m == 1 ? 55.5 / 64 : (m == 2 ? 14.5 / 64 : -1.5 / 64))
    else
        return m == 0 ? -1.5 / 64 : (m == 1 ? 14.5 / 64 : (m == 2 ? 55.5 / 64 : -4.5 / 64))
    end
end
@inline function interp_cubic(V, x, y, z, sx, sy, sz)
    T = eltype(V)
    vox = zero(T)
    for kk in 0:3
        q = zero(T)
        for jj in 0:3
            r = zero(T)
            for ii in 0:3
                r += T(cubw(sz, ii)) * ld(V, x + kk - 2 + sx, y + jj - 2 + sy, z + ii - 2 + sz)
            end
            q += T(cubw(sy, jj)) * r
        end
        vox += T(cubw(sx, kk)) * q
    end
    return vox
end
@kernel function k_cubic_shell!(u, @Const(V), nx, ny, nz, ox, oy, oz)
    t = @index(Global) - 1
    Px = nx + 2 * NB; Py = ny + 2 * NB; Pz = nz + 2 * NB
    nA = 8 * Py * Pz; nBB = nx * 8 * Pz; nC = nx * ny * 8
    ok = true
    i = 0; j = 0; k = 0
    if t < nA
        a = t ÷ (Py * Pz); r = t - a * Py * Pz; j = r ÷ Pz; k = r - j * Pz
        i = a < NB ? a - NB : nx + (a - NB); j -= NB; k -= NB
    elseif t < nA + nBB
        t2 = t - nA
        i = t2 ÷ (8 * Pz); r = t2 - i * 8 * Pz; b = r ÷ Pz; k = r - b * Pz - NB
        j = b < NB ? b - NB : ny + (b - NB)
    elseif t < nA + nBB + nC
        t2 = t - nA - nBB
        i = t2 ÷ (ny * 8); r = t2 - i * ny * 8; j = r ÷ 8; c = r - j * 8
        k = c < NB ? c - NB : nz + (c - NB)
    else
        ok = false
    end
    if ok
        sx = i & 1; sy = j & 1; sz = k & 1
        st!(u, i, j, k, interp_cubic(V, (i >> 1) + ox, (j >> 1) + oy, (k >> 1) + oz, sx, sy, sz))
    end
end

# interp6 evaluated at +-0.25 as Lagrange weights on the nodes -3..3 (== the poly of mg_interp.hh:175-193; linear in f, better conditioned)
function lagrange7(x)
    w = zeros(Float64, 7)
    for t in -3:3
        p = 1.0
        for s in -3:3
            s == t && continue
            p *= (x - s) / (t - s)
        end
        w[t+4] = p
    end
    return Tuple(w)
end
const W6M = lagrange7(-0.25)    # j (or k) = 0 :  fac*(0-0.5)
const W6P = lagrange7(0.25)     # j (or k) = 1
# optimized one-sided 6th order weights (mg_interp.hh:195-211)
const WL1 = (4 / 2431, -24 / 1001, 4 / 7, 60 / 77, -6 / 13, 12 / 77, -5 / 221)
const WL2 = (-12 / 2431, 40 / 429, 4 / 3, -10 / 11, 28 / 39, -3 / 11, 28 / 663)
const WL3 = (-36 / 2431, 600 / 1001, 20 / 21, -100 / 77, 15 / 13, -36 / 77, 50 / 663)
@inline dot7(w, f0, f1, f2, f3, f4, f5, f6) = w[1] * f0 + w[2] * f1 + w[3] * f2 + w[4] * f3 + w[5] * f4 + w[6] * f5 + w[7] * f6

@inline function uhat_pl(utop, d, plane, at, bt, Wj, Wk)
    T = eltype(utop)
    acc = zero(T)
    for q in -3:3
        s = zero(T)
        for t in 1:7
            s += T(Wj[t]) * ld3(utop, d, plane, at + t - 4, bt + q)
        end
        acc += T(Wk[q+4]) * s
    end
    return acc
end

# One thread = one 2x2 transverse block of one face (the body of the `if (ix==-1 && iy%2==0 && iz%2==0)` branches of
# interp_O7_fluxcorr).  d = normal axis, side = -1 (left/low) or +1 (right/high); A,B = the two transverse axes in increasing order.
# ia/ib are block indices (a0 = 2*ia, b0 = 2*ib) counted from a_lo/b_lo.
@kernel function k_flux!(u, @Const(utop), d, side, nN, offN, offA, offB, a_lo, b_lo, ffac)
    ib, ia = @index(Global, NTuple)
    T = eltype(u)
    a0 = 2 * (a_lo + ia - 1); b0 = 2 * (b_lo + ib - 1)
    at = (a0 >> 1) + offA; bt = (b0 >> 1) + offB
    ntop = side < 0 ? offN - 1 : (nN >> 1) + offN
    for j in 0:1, k in 0:1
        Wj = j == 0 ? W6M : W6P
        Wk = k == 0 ? W6M : W6P
        h0 = uhat_pl(utop, d, side < 0 ? ntop - 2 : ntop, at, bt, Wj, Wk)
        h1 = uhat_pl(utop, d, side < 0 ? ntop - 1 : ntop + 1, at, bt, Wj, Wk)
        h2 = uhat_pl(utop, d, side < 0 ? ntop : ntop + 2, at, bt, Wj, Wk)
        a = a0 + j; b = b0 + k
        if side < 0
            f3 = ld3(u, d, 0, a, b); f4 = ld3(u, d, 1, a, b); f5 = ld3(u, d, 2, a, b); f6 = ld3(u, d, 3, a, b)
            st3!(u, d, -1, a, b, dot7(WL1, h0, h1, h2, f3, f4, f5, f6) |> T)
            st3!(u, d, -2, a, b, dot7(WL2, h0, h1, h2, f3, f4, f5, f6) |> T)
            st3!(u, d, -3, a, b, dot7(WL3, h0, h1, h2, f3, f4, f5, f6) |> T)
        else
            g0 = ld3(u, d, nN - 4, a, b); g1 = ld3(u, d, nN - 3, a, b); g2 = ld3(u, d, nN - 2, a, b); g3 = ld3(u, d, nN - 1, a, b)
            # interp6right(f0..f6) = interp6left(f6..f0)
            st3!(u, d, nN, a, b, dot7(WL1, h2, h1, h0, g3, g2, g1, g0) |> T)
            st3!(u, d, nN + 1, a, b, dot7(WL2, h2, h1, h0, g3, g2, g1, g0) |> T)
            st3!(u, d, nN + 2, a, b, dot7(WL3, h2, h1, h0, g3, g2, g1, g0) |> T)
        end
    end
    fine = zero(T)
    for j in 0:1, k in 0:1
        fine += side < 0 ? lflux(d, -1, u, 0, a0 + j, b0 + k) : lflux(d, +1, u, nN, a0 + j, b0 + k)
    end
    fine /= T(4)
    coarse = side < 0 ? lflux(d, -1, utop, ntop + 1, at, bt) / T(2) : lflux(d, +1, utop, ntop, at, bt) / T(2)
    dflux = coarse - fine
    for j in 0:1, k in 0:1
        a = a0 + j; b = b0 + k
        if side < 0
            for l in 1:3
                st3!(u, d, -l, a, b, ld3(u, d, -l, a, b) + ffac * dflux)
            end
        else
            for l in 0:2
                st3!(u, d, nN + l, a, b, ld3(u, d, nN + l, a, b) + ffac * dflux)
            end
        end
    end
end

# ------------------------------------------------------------------------------------------------------------------------------
# convergence norms in Float64 (compute_error, mg_solver.hh:403-448): per-column partial sums
@kernel function k_resid!(sres, serr, scnt, @Const(u), @Const(f), h2, nz)
    j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1
    r = 0.0; e = 0.0; c = 0.0
    for k in 0:nz-1
        res = lap_apply(Float64, u, i0, j0, k) + h2 * Float64(ld(f, i0, j0, k))
        val = Float64(ld(u, i0, j0, k))
        if abs(val) > 0.0
            e += abs(res / val); r += abs(res); c += 1.0
        end
    end
    sres[j, i] = r; serr[j, i] = e; scnt[j, i] = c
end
@kernel function k_resid2!(sr2, sf2, @Const(u), @Const(f), h2, nz)   # sum res^2, sum f^2 (convergence diagnostic)
    j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1
    r = 0.0; q = 0.0
    for k in 0:nz-1
        fv = Float64(ld(f, i0, j0, k))
        res = lap_apply(Float64, u, i0, j0, k) + h2 * fv
        r += res * res; q += (h2 * fv)^2
    end
    sr2[j, i] = r; sf2[j, i] = q
end
@kernel function k_applyfield!(out, @Const(u), @Const(f), h2, nx, ny, nz)   # out = apply(u)/h2 + f  (field, for parity tests)
    k, j, i = @index(Global, NTuple)
    T = eltype(out)
    i0 = i - 1; j0 = j - 1; k0 = k - 1
    out[k, j, i] = lap_apply(T, u, i0, j0, k0) / h2 + ld(f, i0, j0, k0)
end

# ------------------------------------------------------------------------------------------------------------------------------
struct Geo
    n::NTuple{3,Int}      # (nx, ny, nz) interior size
    off::NTuple{3,Int}    # offset in parent-level cells
end

mutable struct MG{U,B}
    backend::B
    lmin::Int
    lmax::Int
    geo::Vector{Geo}      # index L+1, L = 0..lmax
    u::U
    f::U
    usave::U      # copy of u (level L-1 slot used during twoGrid(L)); allocated per level
    tLu::U
    uprev::U      # u after the previous V-cycle (psi stopping rule)
    npre::Int
    npost::Int
    scr::NTuple{3,Any}    # Float64 scratch for residual sums, per level
    ffac::Float32
end

dims(g::Geo) = (g.n[3] + 2NB, g.n[2] + 2NB, g.n[1] + 2NB)

function make_mg(backend, ::Type{T}, lmin, lmax, geos::Dict{Int,Geo}; npre=3, npost=3, store=nothing) where {T}
    geo = Geo[]
    for L in 0:lmax
        if L < lmin
            n = 1 << L
            push!(geo, Geo((n, n, n), (0, 0, 0)))
        else
            push!(geo, geos[L])
        end
    end
    if store === nothing
        mk(g) = KernelAbstractions.zeros(backend, T, dims(g)...)
        u = [mk(g) for g in geo]; f = [mk(g) for g in geo]
        us = [mk(g) for g in geo]; tl = [mk(g) for g in geo]; up = [mk(g) for g in geo]
    else   # level streaming: every level is a slot of the budgeted device cache (m2g_store.jl)
        dv = NTuple{3,Int}[dims(g) for g in geo]
        u, f, us, tl, up = (LevelVec(store, nm, T, dv) for nm in (:u, :f, :usave, :tLu, :uprev))
    end
    return MG{typeof(u),typeof(backend)}(backend, lmin, lmax, geo, u, f, us, tl, up, npre, npost, (nothing, nothing, nothing), Float32(180 / 222))
end

zero_all!(mg::MG) = zero_levels!(mg.u)
scoped(f, mg::MG) = scoped(f, mg.u)

# host <-> device (interior-only or full padded)
function load_level!(dev, host)   # host padded array (nz+2NB, ny+2NB, nx+2NB) or matching device array
    copyto!(dev, eltype(dev).(host))
end
host_level(a) = Array(a)

# ------------------------------------------------------------------------------------------------------------------------------
# kernel launch helpers
launch(k, backend, nd, args...) = k(backend, 64)(args...; ndrange=nd)

function make_periodic!(mg::MG, u, g::Geo)
    nx, ny, nz = g.n
    if min(nx, ny, nz) < NB
        launch(k_periodic_serial!, mg.backend, 1, u, nx, ny, nz)
    else
        launch(k_periodic!, mg.backend, size(u), u, nx, ny, nz)
    end
end

# coarse -> fine Dirichlet ghosts: cubic for all 4 layers, then the flux-corrected 6th order override (3 layers)
function interp_cf!(mg::MG, L::Int; stages::Bool=true)
    gf = mg.geo[L+1]; gc = mg.geo[L]
    uf = mg.u[L+1]; uc = ro(mg.u, L)
    nx, ny, nz = gf.n; ox, oy, oz = gf.off
    nshell = 8 * (ny + 2NB) * (nz + 2NB) + nx * 8 * (nz + 2NB) + nx * ny * 8
    launch(k_cubic_shell!, mg.backend, nshell, uf, uc, nx, ny, nz, ox, oy, oz)
    (ox == 0 && oy == 0 && oz == 0) && return
    stages || return
    @assert iseven(nx) && iseven(ny) && iseven(nz)
    nbx = nx ÷ 2; nby = ny ÷ 2; nbz = nz ÷ 2        # block-index maxima: 0..nbx etc. (index nbx = the ghost block)
    ffac = mg.ffac
    be = mg.backend
    # face (d, side) with transverse A,B; block ranges ia in [alo,ahi], ib in [blo,bhi]
    function faces(d, side, alo, ahi, blo, bhi)
        (ahi < alo || bhi < blo) && return
        A, B = d == 1 ? (2, 3) : (d == 2 ? (1, 3) : (1, 2))
        launch(k_flux!, be, (bhi - blo + 1, ahi - alo + 1), uf, uc, d, side, gf.n[d], gf.off[d], gf.off[A], gf.off[B], alo, blo, ffac)
    end
    # serial lexicographic (ix,iy,iz) order of the MUSIC loop, reproduced by phases (see step map §3.3 and the port notes):
    faces(1, -1, 0, nby, 0, nbz)                      # S1  ix=-1 : x-left (all blocks)
    faces(2, -1, 0, nbx, 0, nbz)                      # S2  y-bottom, all x columns incl. the x-ghost column ix=nx
    faces(3, -1, 0, nbx, 0, nby)                      # S3  z-front (all columns)
    faces(3, +1, 0, nbx - 1, 0, nby - 1)              #     z-back, interior columns, iy<ny
    faces(2, +1, 0, nbx - 1, 0, nbz)                  # S4  y-top, interior columns
    faces(3, +1, 0, nbx - 1, nby, nby)                # S5  z-back at iy=ny, interior columns
    faces(1, +1, 0, nby, 0, nbz)                      # S6  x-right (ix=nx), reads y/z ghosts written by S3-S5
    faces(3, +1, nbx, nbx, 0, nby - 1)                # S7  z-back, ix=nx column, iy<ny (after x-right at the same iy)
    faces(2, +1, nbx, nbx, 0, nbz)                    # S8  y-top, ix=nx column
    faces(3, +1, nbx, nbx, nby, nby)                  # S9  z-back, ix=nx column, iy=ny
end

# ------------------------------------------------------------------------------------------------------------------------------
function gauss_seidel!(mg::MG, L::Int)
    g = mg.geo[L+1]; u = mg.u[L+1]; f = ro(mg.f, L+1)
    T = eltype(u)
    h2 = T(exp2(-2.0 * L)); c0 = T(180 / 1470)
    nx, ny, nz = g.n
    if SMOOTHER[] === :blk
        m = GS_M[]; nq = (nz + 1) >> 1; nQ = cld(nq, m)
        for color in 0:1, t in 0:((nx - 1) >> 1) + ((ny - 1) >> 1) + nQ - 1
            launch(k_gs_blk!, mg.backend, (ny, nx), u, f, h2, c0, color, t, m, nq, nz)
        end
    elseif SMOOTHER[] === :wave
        for color in 0:1, p in color:2:nx+ny+nz-3
            launch(k_gs_wave!, mg.backend, (ny, nx), u, f, h2, c0, p, nx, ny, nz)
        end
    else
        for color in 0:3
            launch(k_gs!, mg.backend, (cld(nz, 4), ny, nx), u, f, h2, c0, color, nx, ny, nz)
        end
    end
end

function smooth!(mg::MG, L::Int, nsweep::Int)
    g = mg.geo[L+1]
    scoped(mg) do
        for _ in 1:nsweep
            L > mg.lmin && interp_cf!(mg, L)
            gauss_seidel!(mg, L)
            L <= mg.lmin && make_periodic!(mg, mg.u[L+1], g)
        end
    end
end

function restrict!(mg::MG, v, V, gv::Geo)      # v fine (geometry gv), V coarse
    nx, ny, nz = gv.n; ox, oy, oz = gv.off
    launch(k_restrict!, mg.backend, (nz ÷ 2, ny ÷ 2, nx ÷ 2), V, v, ox, oy, oz)
end

# FAS V-cycle (mg_solver.hh:211-367); ilevel>=1.  Two scoped phases (before / after the recursion) so that a streamed hierarchy does not keep the
# arrays of every level pinned across the recursion; with plain Vectors `scoped` is a no-op and this is the original sequence of kernels.
function twogrid!(mg::MG, L::Int)
    gf = mg.geo[L+1]
    T = elt(mg.u)
    h2 = T(exp2(-2.0 * L))
    nx, ny, nz = gf.n; ox, oy, oz = gf.off
    per = L <= mg.lmin
    prefetch!(mg.u, L); prefetch!(mg.f, L); prefetch!(mg.usave, L)
    scoped(mg) do
        uf = mg.u[L+1]; ff = ro(mg.f, L+1); uc = mg.u[L]; fc = mg.f[L]
        per && make_periodic!(mg, uf, gf)
        smooth!(mg, L, mg.npre)
        restrict!(mg, uf, uc, gf)
        if per
            make_periodic!(mg, uc, mg.geo[L])
        else
            interp_cf!(mg, L)
        end
        tLu = mg.tLu[L]
        launch(k_tlu!, mg.backend, (nz ÷ 2, ny ÷ 2, nx ÷ 2), tLu, uf, ox, oy, oz, h2)
        restrict!(mg, ff, fc, gf)
        launch(k_fcupd!, mg.backend, (nz ÷ 2, ny ÷ 2, nx ÷ 2), fc, tLu, uc, ox, oy, oz, h2)
        discard!(mg.tLu, L)
        usave = mg.usave[L]
        copyto!(usave, uc)
        if L == 1
            # periodic top: (*uc)(0,0,0) = 0
            launch(k_set0!, mg.backend, 1, uc)
        end
    end
    L == 1 || twogrid!(mg, L - 1)
    scoped(mg) do
        if L < mg.lmax
            prefetch!(mg.u, L + 2); prefetch!(mg.f, L + 2); prefetch!(mg.usave, L + 1)   # the parent frame's phase 2 needs these next
        end
        uf = mg.u[L+1]; uc = ro(mg.u, L); usave = mg.usave[L]
        launch(k_prolong_add!, mg.backend, (nz, ny, nx), uf, uc, usave, ox, oy, oz, 2 * (nx ÷ 2), 2 * (ny ÷ 2), 2 * (nz ÷ 2))
        per && make_periodic!(mg, uf, gf)
        discard!(mg.usave, L)
        smooth!(mg, L, mg.npost)
    end
    return nothing
end
@kernel function k_set0!(u)
    t = @index(Global)
    t == 1 && st!(u, 0, 0, 0, zero(eltype(u)))
end

# Float64 mean|res| and mean|res/u| of one level, from the Float32 (or Float64) device state
function residual_stats(mg::MG, L::Int)
    g = mg.geo[L+1]; nx, ny, nz = g.n
    h2 = exp2(-2.0 * L)
    be = mg.backend
    sr = KernelAbstractions.zeros(be, Float64, ny, nx); se = similar(sr); sc = similar(sr)
    scoped(mg) do
        launch(k_resid!, be, (ny, nx), sr, se, sc, ro(mg.u, L + 1), ro(mg.f, L + 1), h2, nz)
    end
    return sr, se, sc
end
function reduce_stats(st)
    sr, se, sc = st
    r = sum(sr); e = sum(se); c = sum(sc)
    return c == 0 ? (0.0, 0.0) : (r / c, e / c)
end

function compute_error(mg::MG)
    sts = [(prefetch!(mg.u, L + 2); prefetch!(mg.f, L + 2); residual_stats(mg, L)) for L in mg.lmin:mg.lmax]
    out = Tuple{Float64,Float64}[]
    for s in sts
        push!(out, reduce_stats(s))
    end
    return out     # per level (mean|res|, mean|res/u|)
end


# ---------------------------------------------------------------------------------------------------------------- psi stopping rule
# per level, over LEAF cells (not covered by the next finer level, box c*): sum |grad u_n - grad u_{n-1}|^2, sum |grad u_n|^2 (6th-order FD gradient,
# 3 components, Float64), sum ((L u / h2 + f))^2, sum f^2.  One partial per (j,i) column, summed on the host in fixed order.
@inline g6d(u, i, j, k, di, dj, dk) = (-Float64(ld(u, i - 3di, j - 3dj, k - 3dk)) + 9.0 * Float64(ld(u, i - 2di, j - 2dj, k - 2dk)) - 45.0 * Float64(ld(u, i - di, j - dj, k - dk)) +
                                        45.0 * Float64(ld(u, i + di, j + dj, k + dk)) - 9.0 * Float64(ld(u, i + 2di, j + 2dj, k + 2dk)) + Float64(ld(u, i + 3di, j + 3dj, k + 3dk))) / 60.0
# thread = one (k, j) column (k = the fastest memory index: coalesced loads), loop over i
@kernel function k_psi!(sd, su, sr, sf, @Const(u), @Const(up), @Const(f), h2, nx, cx0, cx1, cy0, cy1, cz0, cz1)
    k, j = @index(Global, NTuple)
    j0 = j - 1; k0 = k - 1
    d = 0.0; q = 0.0; r = 0.0; w = 0.0
    for i0 in 0:nx-1
        (i0 >= cx0 && i0 < cx1 && j0 >= cy0 && j0 < cy1 && k0 >= cz0 && k0 < cz1) && continue
        for (di, dj, dk) in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
            gn = g6d(u, i0, j0, k0, di, dj, dk); go = g6d(up, i0, j0, k0, di, dj, dk)
            d += (gn - go)^2; q += gn^2
        end
        fv = Float64(ld(f, i0, j0, k0))
        res = (lap_apply(Float64, u, i0, j0, k0) + h2 * fv) / h2
        r += res * res; w += fv * fv
    end
    sd[k, j] = d; su[k, j] = q; sr[k, j] = r; sf[k, j] = w
end
fsum_(A) = (s = 0.0; for x in Array(A); s += x; end; s)
"returns per level (dpsi_L, sum res^2, sum f^2) for L = lmin:lmax"
function psi_stats(mg::MG)
    out = Tuple{Float64,Float64,Float64}[]
    be = mg.backend
    for L in mg.lmin:mg.lmax
        g = mg.geo[L+1]; nx, ny, nz = g.n; h2 = exp2(-2.0 * L)
        box = L < mg.lmax ? (gf = mg.geo[L+2]; (gf.off[1], gf.off[1] + gf.n[1] ÷ 2, gf.off[2], gf.off[2] + gf.n[2] ÷ 2, gf.off[3], gf.off[3] + gf.n[3] ÷ 2)) : (0, 0, 0, 0, 0, 0)
        sd = KernelAbstractions.zeros(be, Float64, nz, ny); su = similar(sd); sr = similar(sd); sf = similar(sd)
        prefetch!(mg.u, L + 2); prefetch!(mg.f, L + 2)
        scoped(mg) do
            launch(k_psi!, be, (nz, ny), sd, su, sr, sf, ro(mg.u, L + 1), ro(mg.uprev, L + 1), ro(mg.f, L + 1), h2, nx, box...)
        end
        Sd = fsum_(sd); Su = fsum_(su)
        push!(out, (Su > 0 ? sqrt(Sd / Su) : 0.0, fsum_(sr), fsum_(sf)))
    end
    return out
end

# spin on the stream instead of KA.synchronize (reference_cuda_sync_latency); generic backends fall back to synchronize
sync_spin(be) = KernelAbstractions.synchronize(be)

"""
    solve!(mg; acc=1e-5, hist=nothing, syncf=sync_spin)

MUSIC's `solve`: V-cycles until `niter > 1 && (err < acc || niter > 20)`.  u starts from zero (main.cc:960).  Returns (niter, err);
`hist` receives per-cycle vectors of per-level (mean|res|, rel_err).  At the end f is re-restricted from lmax down to level 1
(strips the FAS corrections).
"""
const FORCE_CALLS = Ref(0)

# ---------------------------------------------------------------------------------------------------------------- convergence diagnostic (M2G_CONV=N, default off)
# per level: rms(res)/rms(h2 f) and the rel rms change of u (and of its central-difference gradient |grad u|, the proxy for x) vs the previous cycle.
function host_u(mg::MG, L::Int)
    mg.u isa LevelVec ? host_get!(mg.u, L + 1) : Array(mg.u[L+1])
end
function conv_rms(mg::MG, L::Int)
    g = mg.geo[L+1]; nx, ny, nz = g.n; h2 = exp2(-2.0 * L); be = mg.backend
    sr = KernelAbstractions.zeros(be, Float64, ny, nx); sq = similar(sr)
    scoped(mg) do
        launch(k_resid2!, be, (ny, nx), sr, sq, ro(mg.u, L + 1), ro(mg.f, L + 1), h2, nz)
    end
    q = sum(sq); return q == 0 ? 0.0 : sqrt(sum(sr) / q)
end
function conv_change(unew, uold, nz, ny, nx)      # interior (offset NB); returns (rel rms du, rel rms d(grad u)) -- grad: 2nd-order central diffs
    a = zeros(nx); b = zeros(nx); c = zeros(nx); d = zeros(nx)
    Threads.@threads for i in 1:nx
        s1 = 0.0; s2 = 0.0; g1 = 0.0; g2 = 0.0
        ii = i + NB
        @inbounds for j in 1:ny, k in 1:nz
            kk = k + NB; jj = j + NB
            x = Float64(unew[kk, jj, ii]); y = Float64(uold[kk, jj, ii])
            s1 += (x - y)^2; s2 += x^2
            if 1 < i < nx && 1 < j < ny && 1 < k < nz
                for (dk, dj, di) in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
                    gx = Float64(unew[kk+dk, jj+dj, ii+di]) - Float64(unew[kk-dk, jj-dj, ii-di])
                    gy = Float64(uold[kk+dk, jj+dj, ii+di]) - Float64(uold[kk-dk, jj-dj, ii-di])
                    g1 += (gx - gy)^2; g2 += gx^2
                end
            end
        end
        a[i] = s1; b[i] = s2; c[i] = g1; d[i] = g2
    end
    return sqrt(sum(a) / sum(b)), sqrt(sum(c) / sum(d))
end
const CONV_LOG = Any[]
function conv_cycle!(mg::MG, niter, st, prev, tcyc)
    row = Any[]
    for L in mg.lmin:mg.lmax
        g = mg.geo[L+1]; nx, ny, nz = g.n
        un = host_u(mg, L)
        du = (NaN, NaN)
        if haskey(prev, L)
            du = conv_change(un, prev[L], nz, ny, nx)
        end
        prev[L] = copy(un)
        push!(row, (L, st[L-mg.lmin+1][2], conv_rms(mg, L), du[1], du[2]))
    end
    push!(CONV_LOG, (niter, tcyc, row))
    fin = row[end]
    mx(f) = maximum(r -> (x = f(r); isnan(x) ? 0.0 : x), row)
    @printf("[conv] solve %d cycle %2d wall %7.2f s | MUSIC err max %.3e (L%d) | rms(res)/rms(f) max %.3e finest %.3e | du/u finest %.3e max %.3e | d|grad u| finest %.3e max %.3e\n",
            FORCE_CALLS[], niter, tcyc, mx(r -> r[2]), argmax(map(r -> r[2], row)) + mg.lmin - 1, mx(r -> r[3]), fin[3], fin[4], mx(r -> r[4]), fin[5], mx(r -> r[5]))
    for r in row
        @printf("[convL] solve %d cycle %2d L%02d musicerr %.3e rmsratio %.3e du %.3e dgrad %.3e\n", FORCE_CALLS[], niter, r[1], r[2], r[3], r[4], r[5])
    end
end
function solve!(mg::MG; acc=1e-5, hist=nothing, syncf=sync_spin, cycle=nothing)
    # diagnostic: M2G_FORCE="5,4" fixes the cycle count of the 1st, 2nd, ... solve (the stopping rule's L9 rel. error is round-off chaotic)
    FORCE_CALLS[] += 1
    fl = get(ENV, "M2G_FORCE", ""); force = isempty(fl) ? 0 : (v = parse.(Int, split(fl, ",")); FORCE_CALLS[] <= length(v) ? v[FORCE_CALLS[]] : 0)
    zero_all!(mg)
    stop = get(ENV, "M2G_STOP", "psi"); stop in ("psi", "legacy") || error("M2G_STOP must be psi or legacy")
    psi = stop == "psi"; ptol = parse(Float64, get(ENV, "M2G_PSI_TOL", "1e-6"))
    psi && zero_levels!(mg.uprev)                       # u_0 = 0
    niter = 0; err = 0.0
    conv = parse(Int, get(ENV, "M2G_CONV", "0"))      # diagnostic: run exactly `conv` cycles and log convergence per cycle (default off)
    conv > 0 && (force = conv)
    prev = Dict{Int,Any}(); music_stop = 0
    res_prev = Inf; maxd_prev = 0.0; nbad = 0
    while true
        tc = time()
        cycle === nothing ? twogrid!(mg, mg.lmax) : cycle()
        syncf(mg.backend)
        tc = time() - tc
        stl = (!psi || conv > 0 || get(ENV, "M2G_LOGLEGACY", "0") == "1") ? compute_error(mg) : nothing   # legacy criterion (psi mode: only when logging)
        st = stl; lerr = stl === nothing ? NaN : maximum(s -> s[2], stl)
        niter += 1
        stopnow = false
        if psi
            ps = psi_stats(mg)
            dps = [p[1] for p in ps]; maxd = maximum(dps)
            res = sqrt(sum(p -> p[2], ps) / sum(p -> p[3], ps))
            rho = niter > 1 && maxd_prev > 0 ? maxd / maxd_prev : 0.0
            @printf("[psi] solve %d cycle %2d max dpsi %.4e (L%d) res %.4e rho %.3f legacy-err %.3e  cycle wall %.2f s\n", FORCE_CALLS[], niter, maxd, argmax(dps) + mg.lmin - 1, res, rho, lerr, tc)
            @printf("[psiL] solve %d cycle %2d dpsi %s\n", FORCE_CALLS[], niter, join([@sprintf("L%d %.3e", L, d) for (L, d) in zip(mg.lmin:mg.lmax, dps)], " "))
            st = [(sqrt(p[2] / max(p[3], eps())), p[1]) for p in ps]     # hist: (rms res/f, dpsi) per level
            err = maxd
            if niter > 1
                nbad = res >= res_prev ? nbad + 1 : 0
                nbad >= 2 && error("Poisson stagnation (psi rule): composite residual did not decrease for two cycles (res=$res)")
            end
            res_prev = res; maxd_prev = maxd
            if force > 0 ? niter >= force : (niter >= 2 && maxd < ptol)
                stopnow = true
            elseif force == 0 && niter >= 15
                error("Poisson solver did not converge in 15 cycles (max dpsi $maxd)")
            end
            if !stopnow
                for L in mg.lmin:mg.lmax
                    scoped(mg) do
                        copyto!(mg.uprev[L+1], ro(mg.u, L + 1))
                    end
                end
            end
        else
            err = lerr
            stopnow = force > 0 ? niter >= force : (niter > 1 && (err < acc || niter > 20))
        end
        hist === nothing || push!(hist, st)
        if conv > 0
            music_stop == 0 && niter > 1 && lerr < acc && (music_stop = niter)
            conv_cycle!(mg, niter, stl, prev, tc)
        end
        stopnow && break
    end
    conv > 0 && @printf("[conv] solve %d: MUSIC legacy rule would stop at cycle %d (after %d cycles)\n", FORCE_CALLS[], music_stop, niter)
    for L in mg.lmax:-1:1
        scoped(mg) do
            restrict!(mg, ro(mg.f, L + 1), mg.f[L], mg.geo[L+1])
        end
    end
    return niter, err
end


# ---------------------------------------------------------------------------------------------------------------- mixed precision (iterative refinement)
# u (and the residual) stay Float64 in `mg`; the V-cycle itself runs in Float32 on the CORRECTION e:  lap(e)/h2 + r = 0, r = f + lap(u)/h2 (composite residual of the Float64 iterate,
# interface ghosts from the Float64 coarse levels), e = 0 initially, then u += e.  For the linear problem the FAS V-cycle IS the correction scheme, so in exact arithmetic the iterates are
# those of the Float64 FAS cycle (the covered coarse cells are first made slaves, u_c = restrict(u_f), exactly the state a FAS cycle starts from).  Float32 only limits e (|e| shrinks ~10x per cycle).
@kernel function k_resfield!(r, @Const(u), @Const(f), h2)
    k, j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1; k0 = k - 1
    st!(r, i0, j0, k0, eltype(r)(Float64(ld(f, i0, j0, k0)) + lap_apply(Float64, u, i0, j0, k0) / h2))
end
@kernel function k_addcorr!(u, @Const(e))
    k, j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1; k0 = k - 1
    st!(u, i0, j0, k0, Float64(ld(u, i0, j0, k0)) + Float64(ld(e, i0, j0, k0)))
end
function mixed_cycle!(mg::MG, m32::MG)
    be = mg.backend; lmin = mg.lmin; lmax = mg.lmax
    for L in lmax:-1:lmin+1       # slave consistency u_c(covered) = restrict(u_f)
        scoped(mg) do; restrict!(mg, ro(mg.u, L + 1), mg.u[L], mg.geo[L+1]); end
    end
    zero_levels!(m32.u)
    for L in lmin:lmax
        g = mg.geo[L+1]; nx, ny, nz = g.n; h2 = exp2(-2.0 * L)
        scoped(mg) do
            u = mg.u[L+1]
            L > lmin ? interp_cf!(mg, L) : make_periodic!(mg, u, g)
            r = m32.f[L+1]; fill!(r, 0)
            launch(k_resfield!, be, (nz, ny, nx), r, u, ro(mg.f, L + 1), h2)
        end
    end
    twogrid!(m32, lmax)
    for L in lmin:lmax
        g = mg.geo[L+1]; nx, ny, nz = g.n
        scoped(mg) do
            u = mg.u[L+1]
            launch(k_addcorr!, be, (nz, ny, nx), u, ro(m32.u, L + 1))
        end
    end
    for L in lmin:lmax       # interface / periodic ghosts consistent with the updated u (residual statistics, gradients of the stop rule)
        scoped(mg) do
            L > lmin ? interp_cf!(mg, L) : make_periodic!(mg, mg.u[L+1], mg.geo[L+1])
        end
    end
    return nothing
end
"""
    solve_mixed!(mg64, mg32; kw...) -> (niter, err)

`solve!` (same stopping rule, same bookkeeping on the Float64 `mg`) with the V-cycle replaced by the Float32 correction cycle of `mixed_cycle!`.  `mg32` must be built on the same geometry and store.
"""
solve_mixed!(mg::MG, m32::MG; kw...) = solve!(mg; cycle=() -> mixed_cycle!(mg, m32), kw...)

function set_f!(mg::MG, L::Int, fint)   # fint: interior array (nz,ny,nx) host
    g = mg.geo[L+1]; nx, ny, nz = g.n
    @assert size(fint) == (nz, ny, nx)
    if mg.f isa LevelVec     # streamed: build the padded level directly in the pinned host slot
        host_fill!(mg.f, L + 1) do H
            fill!(H, 0); H[NB+1:NB+nz, NB+1:NB+ny, NB+1:NB+nx] .= fint
        end
        return
    end
    tmp = zeros(eltype(mg.f[L+1]), dims(g)...)
    tmp[NB+1:NB+nz, NB+1:NB+ny, NB+1:NB+nx] .= fint
    copyto!(mg.f[L+1], tmp)
end

end # module
