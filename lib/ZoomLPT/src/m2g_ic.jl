# MUSIC2 -> GPU faithful port, steps P3 (6th-order FD gradient + finest-level FFT hybrid correction) and P4 (2LPT source, second solve,
# velocity / displacement combinations, coarsen_density) and the end-to-end driver f -> (x, v).
# Reference: ~/Projects/music branch music2-deep, instrumented copy music2-deep-gpuref; step map §1.6-1.8, §4.2, §4.4.
#   poisson.cc:384-420 gradient_add_O6, :756-790 poisson_hybrid_kernel<6>, :800-943 do_poisson_hybrid/poisson_hybrid,
#   perturbation_theory.cc:316-406 compute_2LPT_source, main.cc:970-1075 (velocity) and :1196-1280 (displacement), densities.cc:495-570.
#
# Precision (measured, see the P3 report): the potentials u1, u2 (and everything derived from them: Hessians, FD gradients) are kept
# Float64.  A Float32 u cannot give a gradient: the per-cell increments of u are ~3e-5 of |u| at L16, so the Float32 rounding of u alone
# (6e-8 |u|) makes the FD gradient 8.5e-4 wrong.  The P2 solve is launch-latency bound (Float64 1.58 s vs Float32 1.39 s wall), so this costs
# nothing.  Fields f, the hybrid FFT and the outputs x, v are Float32.
module M2GIC

using KernelAbstractions, FFTW, LinearAlgebra
include(joinpath(@__DIR__, "m2g_mg.jl"))
using .M2GMG
import .M2GMG: ld, st!, launch, NB, Geo, dims

export run_ic_stream!, M2GMG, Hybrid, make_hybrid, hybrid!, fd6!, src2_levels!, restrict_covered!, run_ic!, stage_table, run_pass!, lla_levels!, run_psi_stream!

# ------------------------------------------------------------------------------------------------------------------------------
# gradient_add_O6: out(interior) = (out + FD6(u)*2^L/60) * scale
@inline g6(u, i, j, k, di, dj, dk, m) = Float64(ld(u, i + m * di, j + m * dj, k + m * dk))
@kernel function k_fd6!(out, @Const(u), dir, hh, scale)
    k, j, i = @index(Global, NTuple)
    i0 = i - 1; j0 = j - 1; k0 = k - 1
    di = dir == 0 ? 1 : 0; dj = dir == 1 ? 1 : 0; dk = dir == 2 ? 1 : 0
    s = (-g6(u, i0, j0, k0, di, dj, dk, -3) + 9.0 * g6(u, i0, j0, k0, di, dj, dk, -2) - 45.0 * g6(u, i0, j0, k0, di, dj, dk, -1) +
         45.0 * g6(u, i0, j0, k0, di, dj, dk, 1) - 9.0 * g6(u, i0, j0, k0, di, dj, dk, 2) + g6(u, i0, j0, k0, di, dj, dk, 3)) * hh
    st!(out, i0, j0, k0, eltype(out)((Float64(ld(out, i0, j0, k0)) + s) * scale))
end
"""
    fd6!(out, u, g::Geo, L, dir; scale=1.0)

out(interior) = (out + FD6_dir(u) 2^L/60) * scale, dir = 0,1,2 (x,y,z).  u carries ghosts (padded layout), out is padded.
"""
function fd6!(backend, out, u, g::Geo, L::Int, dir::Int; scale::Float64=1.0)
    nx, ny, nz = g.n
    hh = 2.0^L / 60.0
    launch(k_fd6!, backend, (nz, ny, nx), out, u, dir, hh, scale)
end

# ------------------------------------------------------------------------------------------------------------------------------
# compute_2LPT_source (order 4/6 branch, perturbation_theory.cc:352-367), per level, interior only (ghosts stay zero as fnew.zero())
@inline a8(u, i, j, k) = Float64(ld(u, i, j, k))
@kernel function k_src2!(f, @Const(u), h2_144)
    k, j, i = @index(Global, NTuple)
    ix = i - 1; iy = j - 1; iz = k - 1
    c = a8(u, ix, iy, iz)
    D00 = ((a8(u, ix - 4, iy, iz) + a8(u, ix + 4, iy, iz)) - 16.0 * (a8(u, ix - 3, iy, iz) + a8(u, ix + 3, iy, iz)) + 64.0 * (a8(u, ix - 2, iy, iz) + a8(u, ix + 2, iy, iz)) + 16.0 * (a8(u, ix - 1, iy, iz) + a8(u, ix + 1, iy, iz)) - 130.0 * c) * h2_144
    D11 = ((a8(u, ix, iy - 4, iz) + a8(u, ix, iy + 4, iz)) - 16.0 * (a8(u, ix, iy - 3, iz) + a8(u, ix, iy + 3, iz)) + 64.0 * (a8(u, ix, iy - 2, iz) + a8(u, ix, iy + 2, iz)) + 16.0 * (a8(u, ix, iy - 1, iz) + a8(u, ix, iy + 1, iz)) - 130.0 * c) * h2_144
    D22 = ((a8(u, ix, iy, iz - 4) + a8(u, ix, iy, iz + 4)) - 16.0 * (a8(u, ix, iy, iz - 3) + a8(u, ix, iy, iz + 3)) + 64.0 * (a8(u, ix, iy, iz - 2) + a8(u, ix, iy, iz + 2)) + 16.0 * (a8(u, ix, iy, iz - 1) + a8(u, ix, iy, iz + 1)) - 130.0 * c) * h2_144
    D01 = (64.0 * (a8(u, ix - 1, iy - 1, iz) - a8(u, ix - 1, iy + 1, iz) - a8(u, ix + 1, iy - 1, iz) + a8(u, ix + 1, iy + 1, iz)) -
           8.0 * (a8(u, ix - 2, iy - 1, iz) - a8(u, ix + 2, iy - 1, iz) - a8(u, ix - 2, iy + 1, iz) + a8(u, ix + 2, iy + 1, iz) + a8(u, ix - 1, iy - 2, iz) - a8(u, ix - 1, iy + 2, iz) - a8(u, ix + 1, iy - 2, iz) + a8(u, ix + 1, iy + 2, iz)) +
           1.0 * (a8(u, ix - 2, iy - 2, iz) - a8(u, ix - 2, iy + 2, iz) - a8(u, ix + 2, iy - 2, iz) + a8(u, ix + 2, iy + 2, iz))) * h2_144
    D02 = (64.0 * (a8(u, ix - 1, iy, iz - 1) - a8(u, ix - 1, iy, iz + 1) - a8(u, ix + 1, iy, iz - 1) + a8(u, ix + 1, iy, iz + 1)) -
           8.0 * (a8(u, ix - 2, iy, iz - 1) - a8(u, ix + 2, iy, iz - 1) - a8(u, ix - 2, iy, iz + 1) + a8(u, ix + 2, iy, iz + 1) + a8(u, ix - 1, iy, iz - 2) - a8(u, ix - 1, iy, iz + 2) - a8(u, ix + 1, iy, iz - 2) + a8(u, ix + 1, iy, iz + 2)) +
           1.0 * (a8(u, ix - 2, iy, iz - 2) - a8(u, ix - 2, iy, iz + 2) - a8(u, ix + 2, iy, iz - 2) + a8(u, ix + 2, iy, iz + 2))) * h2_144
    D12 = (64.0 * (a8(u, ix, iy - 1, iz - 1) - a8(u, ix, iy - 1, iz + 1) - a8(u, ix, iy + 1, iz - 1) + a8(u, ix, iy + 1, iz + 1)) -
           8.0 * (a8(u, ix, iy - 2, iz - 1) - a8(u, ix, iy + 2, iz - 1) - a8(u, ix, iy - 2, iz + 1) + a8(u, ix, iy + 2, iz + 1) + a8(u, ix, iy - 1, iz - 2) - a8(u, ix, iy - 1, iz + 2) - a8(u, ix, iy + 1, iz - 2) + a8(u, ix, iy + 1, iz + 2)) +
           1.0 * (a8(u, ix, iy - 2, iz - 2) - a8(u, ix, iy - 2, iz + 2) - a8(u, ix, iy + 2, iz - 2) + a8(u, ix, iy + 2, iz + 2))) * h2_144
    st!(f, ix, iy, iz, eltype(f)(D00 * D11 - D01 * D01 + D00 * D22 - D02 * D02 + D11 * D22 - D12 * D12))
end
@kernel function k_subc!(a, c, nx, ny)
    k, j, i = @index(Global, NTuple)
    st!(a, i - 1, j - 1, k - 1, ld(a, i - 1, j - 1, k - 1) - eltype(a)(c))
end
interior(a, g::Geo) = view(a, NB+1:NB+g.n[3], NB+1:NB+g.n[2], NB+1:NB+g.n[1])
level_mean(a, g::Geo) = sum(Float64, interior(a, g)) / (g.n[1] * g.n[2] * g.n[3])
subtract_const!(backend, a, g::Geo, c) = launch(k_subc!, backend, (g.n[3], g.n[2], g.n[1]), a, c, g.n[1], g.n[2])
# mg_straight::restrict of the fine level onto the covered cells of the coarse level
function restrict_covered!(backend, V, v, gv::Geo)
    nx, ny, nz = gv.n; ox, oy, oz = gv.off
    launch(M2GMG.k_restrict!, backend, (nz ÷ 2, ny ÷ 2, nx ÷ 2), V, v, ox, oy, oz)
end

"""
    src2_levels!(backend, f2, u1, geo, lmin, lmax)

compute_2LPT_source(u1, f2, order 6): f2[L] (padded, Float64) per level from u1[L] (padded with ghosts), then restriction of the sources lmax -> lmin+1 and
removal of the levelmin mean from every level (mean over the levelmin interior, Float64).  Arrays are indexed by level L (Dict).
"""
function src2_levels!(backend, f2, u1, geo, lmin, lmax)
    for L in lmin:lmax
        g = geo[L]; nx, ny, nz = g.n
        fill!(f2[L], 0)
        h = 2.0^L
        launch(k_src2!, backend, (nz, ny, nx), f2[L], u1[L], h * h / 144.0)
    end
    for L in lmax:-1:lmin+1
        restrict_covered!(backend, f2[L-1], f2[L], geo[L])
    end
    m = level_mean(f2[lmin], geo[lmin])
    for L in lmin:lmax
        subtract_const!(backend, f2[L], geo[L], m)
    end
    return m
end

# ------------------------------------------------------------------------------------------------------------------------------
# poisson_hybrid (order 6, non-periodic: zero padding 32 on each side of the cube nmax+64)
mutable struct Hybrid{B,A,C,P1,P2}
    backend::B
    N::Int
    cube::A
    Fc::C
    pf::P1
    pb::P2
    kv::NTuple{3,Any}
    Lv::NTuple{3,Any}
    gv::NTuple{3,Any}
end
const HYB_BOUNDARY = 32
function make_hybrid(backend, ::Type{T}, nmax::Int) where {T}
    N = nmax + 2 * HYB_BOUNDARY
    cube = KernelAbstractions.zeros(backend, T, N, N, N)
    pf = plan_rfft(cube)
    Fc = KernelAbstractions.zeros(backend, Complex{T}, N ÷ 2 + 1, N, N)
    pb = plan_brfft(Fc, N)
    n = N ÷ 2
    sg(m) = m > n ? m - N : m
    # per-axis tables in Float64 (poisson_hybrid_kernel<6>): ki = pi*i/n, signed for the two full axes, 0..N/2 for z
    mk(idx) = [π * Float64(i) / Float64(n) for i in idx]
    ks = (mk(sg.(0:N-1)), mk(sg.(0:N-1)), mk(0:N÷2))
    Ls = map(k -> [(-2.0 * cos(3.0 * x) + 27.0 * cos(2.0 * x) - 270.0 * cos(x) + 245.0) for x in k], ks)
    gs = map(k -> [0.0333333333333 * (sin(3.0 * x) - 9.0 * sin(2.0 * x) + 45.0 * sin(x)) for x in k], ks)
    dev(v) = (a = KernelAbstractions.allocate(backend, Float64, length(v)); copyto!(a, v); a)
    return Hybrid(backend, N, cube, Fc, pf, pb, map(dev, ks), map(dev, Ls), map(dev, gs))
end
@kernel function k_embed!(cube, @Const(f), nx, ny, nz, bnd)
    k, j, i = @index(Global, NTuple)
    cube[k+bnd, j+bnd, i+bnd] = eltype(cube)(ld(f, i - 1, j - 1, k - 1))
end
@kernel function k_extract!(out, @Const(cube), bnd)
    k, j, i = @index(Global, NTuple)
    st!(out, i - 1, j - 1, k - 1, eltype(out)(cube[k+bnd, j+bnd, i+bnd]))
end
@kernel function k_hybmul!(Fc, @Const(kx), @Const(ky), @Const(kz), @Const(Lx), @Const(Ly), @Const(Lz), @Const(gtab), dir, N, fnorm)
    a, b, c = @index(Global, NTuple)       # (kz+1, jy+1, ix+1)
    kzi = a - 1; jy = b - 1; ix = c - 1
    kxf = kx[c]; kyf = ky[b]; kzf = kz[a]
    dk = 0.0
    if !(ix == 0 && jy == 0 && kzi == 0)
        kr = sqrt(kxf * kxf + kyf * kyf + kzf * kzf)
        kgrad = dir == 0 ? kxf : (dir == 1 ? kyf : kzf)
        grad = gtab[dir == 0 ? c : (dir == 1 ? b : a)]
        laplace = 0.01111111111111 * (Lx[c] + Ly[b] + Lz[a])
        dk = kgrad / kr / kr - grad / laplace
    end
    z = Fc[a, b, c]
    re = Float64(real(z)); im = Float64(imag(z))
    nre = -im * dk * fnorm; nim = re * dk * fnorm
    nyq = (dir == 0 && ix == N ÷ 2) || (dir == 1 && jy == N ÷ 2) || (dir == 2 && kzi == N ÷ 2) || (ix == 0 && jy == 0 && kzi == 0)
    if nyq
        nre = 0.0; nim = 0.0
    end
    T = real(eltype(Fc))
    Fc[a, b, c] = Complex{T}(T(nre), T(nim))
end
"""
    hybrid!(hy, out, f, g::Geo, dir)

out(interior) = FFT-spectral gradient (kernel kgrad/k^2 - grad_FD6/laplace_FD6) of the zero-padded source f (the finest level); dir = 0,1,2.
The caller divides by 2^lmax: this routine returns what poisson_hybrid leaves in the grid; the `/= 2^lmax` is `scale` of the next fd6! call or `hyb_scale`.
"""
function hybrid!(hy::Hybrid, out, f, g::Geo, dir::Int)
    nx, ny, nz = g.n
    @assert max(nx, ny, nz) + 2 * HYB_BOUNDARY == hy.N
    fill!(hy.cube, 0)
    launch(k_embed!, hy.backend, (nz, ny, nx), hy.cube, f, nx, ny, nz, HYB_BOUNDARY)
    mul!(hy.Fc, hy.pf, hy.cube)
    N = hy.N
    launch(k_hybmul!, hy.backend, size(hy.Fc), hy.Fc, hy.kv..., hy.Lv..., hy.gv[dir+1], dir, N, 1.0 / (Float64(N) * Float64(N) * Float64(N)))
    mul!(hy.cube, hy.pb, hy.Fc)
    launch(k_extract!, hy.backend, (nz, ny, nx), out, hy.cube, HYB_BOUNDARY)
end

# ------------------------------------------------------------------------------------------------------------------------------
# normalize_levelmin_density: subtract the levelmin interior mean from the levelmin grid
function coarsen_output!(backend, out, geo, lmin, lmax)
    restrict_covered!(backend, out[lmax-1], out[lmax], geo[lmax])
    m = level_mean(out[lmin], geo[lmin])
    subtract_const!(backend, out[lmin], geo[lmin], m)
end

# ------------------------------------------------------------------------------------------------------------------------------
"""
    stage_table

Stage wall (seconds) recorded by `run_ic!`.
"""
const stage_table = Vector{Tuple{String,Float64}}()
function stage(f, name, backend)
    spin() = KernelAbstractions.synchronize(backend)
    spin()
    t0 = time()
    r = f()
    spin()
    push!(stage_table, (name, time() - t0))
    return r
end

"""
    run_ic!(mg, geo, hy, vfact; outx, outv, keep=nothing)

End to end (main.cc 2LPT dm-only branch): f is already loaded in mg (set_f!, T=Float64 mg).  Solves u1, forms the 2LPT source, solves u2, builds
u1v = u1 + 6/7 u2, fv = f + 6/7 src2 (finest), then per component hybrid + FD6 -> v = vfact*(...), and the displacement potential
u1d = u1v - 3/7 u2, fd = fv - 3/7 src2 -> x, then coarsen_density on both.  Output arrays outx[c][L], outv[c][L] (c = 1..3, padded, Float32).
`keep` (a Dict) receives host-visible intermediates: :u1 :u2 :f2 :f1fin :fvfin etc. (device arrays) for the gates.
"""
function run_ic!(mg, geo, hy, vfact, outx, outv; keep=nothing, solve_kw=(;), tm=stage)
    be = mg.backend; lmin = mg.lmin; lmax = mg.lmax
    Ls = lmin:lmax
    T = eltype(mg.u[lmin+1])
    empty!(stage_table)
    # 1LPT
    n1 = tm("P2 solve u1", be) do
        M2GMG.solve!(mg; solve_kw...)
    end
    u1 = Dict(L => similar(mg.u[L+1]) for L in Ls)
    f1fin = similar(mg.f[lmax+1])
    tm("copy u1,f", be) do
        for L in Ls; copyto!(u1[L], mg.u[L+1]); end
        copyto!(f1fin, mg.f[lmax+1])
    end
    f2 = Dict(L => KernelAbstractions.zeros(be, T, size(mg.f[L+1])...) for L in Ls)
    tm("P4 src2", be) do
        src2_levels!(be, f2, u1, geo, lmin, lmax)
    end
    tm("load src2", be) do
        for L in Ls; copyto!(mg.f[L+1], f2[L]); end
    end
    n2 = tm("P2 solve u2", be) do
        M2GMG.solve!(mg; solve_kw...)
    end
    u2 = Dict(L => mg.u[L+1] for L in Ls)
    f2fin = f2[lmax]
    # combinations (whole padded arrays, ghosts included, as the grid_hierarchy operators)
    u2s = Dict(L => similar(u2[L]) for L in Ls)
    f2s = similar(f2fin); fvfin = similar(f2fin)
    tm("P4 combine v", be) do
        for L in Ls
            @. u2s[L] = u2[L] * (6.0 / 7.0)
            @. u1[L] = u1[L] + u2s[L]           # u1 := u1v
        end
        @. f2s = f2fin * (6.0 / 7.0)
        @. fvfin = f1fin + f2s
    end
    keep === nothing || (keep[:u1v] = Dict(L => copy(u1[L]) for L in Ls); keep[:fvfin] = copy(fvfin); keep[:f1fin] = f1fin; keep[:f2] = f2; keep[:u2] = u2)
    gfin = geo[lmax]
    tm("P3 hybrid+FD velocity", be) do
        for c in 0:2
            hybrid!(hy, outv[c+1][lmax], fvfin, gfin, c)
            # data /= 2^lmax  (hybrid output) then FD add, then *vfact: fold the /2^lmax into the out scale by pre-scaling
            hyb_scale!(be, outv[c+1][lmax], gfin, lmax)
            for L in Ls
                L == lmax || fill!(outv[c+1][L], 0)
                fd6!(be, outv[c+1][L], u1[L], geo[L], L, c; scale=vfact)
            end
            # NB: the finest level was filled with hyb/2^lmax above and gets (hyb/2^lmax + FD)*vfact here
        end
    end
    tm("P4 coarsen v", be) do
        for c in 1:3; coarsen_output!(be, outv[c], geo, lmin, lmax); end
    end
    tm("P4 combine d", be) do
        for L in Ls
            @. u2s[L] = u2s[L] * 0.5
            @. u1[L] = u1[L] - u2s[L]           # u1 := u1d
        end
        @. f2s = f2s * 0.5
        @. fvfin = fvfin - f2s                    # fd
    end
    keep === nothing || (keep[:u1d] = u1; keep[:fdfin] = fvfin)
    tm("P3 hybrid+FD displacement", be) do
        for c in 0:2
            hybrid!(hy, outx[c+1][lmax], fvfin, gfin, c)
            hyb_scale!(be, outx[c+1][lmax], gfin, lmax)
            for L in Ls
                L == lmax || fill!(outx[c+1][L], 0)
                fd6!(be, outx[c+1][L], u1[L], geo[L], L, c)
            end
        end
    end
    tm("P4 coarsen d", be) do
        for c in 1:3; coarsen_output!(be, outx[c], geo, lmin, lmax); end
    end
    return (n1, n2)
end
# ------------------------------------------------------------------------------------------------------------------------------
# P5 (baryons): compute_LLA_density (perturbation_theory.cc:26-118), order 6 branch: out(interior) = 1/det(I + D2u) - 1 with the FD Hessian of the 6th-order
# 7-point diagonal [2,-27,270,-490,270,-27,2]/180 h^2 and the 25-point mixed stencil (64/-8/1)/36 h^2/4; the determinant is written exactly as in MUSIC.
@kernel function k_lla6!(out, @Const(u), h2_180, h2_4_36)
    k, j, i = @index(Global, NTuple)
    ix = i - 1; iy = j - 1; iz = k - 1
    c = a8(u, ix, iy, iz)
    D00 = (2.0 * a8(u, ix - 3, iy, iz) - 27.0 * a8(u, ix - 2, iy, iz) + 270.0 * a8(u, ix - 1, iy, iz) - 490.0 * c + 270.0 * a8(u, ix + 1, iy, iz) - 27.0 * a8(u, ix + 2, iy, iz) + 2.0 * a8(u, ix + 3, iy, iz)) * h2_180
    D11 = (2.0 * a8(u, ix, iy - 3, iz) - 27.0 * a8(u, ix, iy - 2, iz) + 270.0 * a8(u, ix, iy - 1, iz) - 490.0 * c + 270.0 * a8(u, ix, iy + 1, iz) - 27.0 * a8(u, ix, iy + 2, iz) + 2.0 * a8(u, ix, iy + 3, iz)) * h2_180
    D22 = (2.0 * a8(u, ix, iy, iz - 3) - 27.0 * a8(u, ix, iy, iz - 2) + 270.0 * a8(u, ix, iy, iz - 1) - 490.0 * c + 270.0 * a8(u, ix, iy, iz + 1) - 27.0 * a8(u, ix, iy, iz + 2) + 2.0 * a8(u, ix, iy, iz + 3)) * h2_180
    D01 = (64.0 * (a8(u, ix - 1, iy - 1, iz) - a8(u, ix - 1, iy + 1, iz) - a8(u, ix + 1, iy - 1, iz) + a8(u, ix + 1, iy + 1, iz)) -
           8.0 * (a8(u, ix - 2, iy - 1, iz) - a8(u, ix + 2, iy - 1, iz) - a8(u, ix - 2, iy + 1, iz) + a8(u, ix + 2, iy + 1, iz) + a8(u, ix - 1, iy - 2, iz) - a8(u, ix - 1, iy + 2, iz) - a8(u, ix + 1, iy - 2, iz) + a8(u, ix + 1, iy + 2, iz)) +
           1.0 * (a8(u, ix - 2, iy - 2, iz) - a8(u, ix - 2, iy + 2, iz) - a8(u, ix + 2, iy - 2, iz) + a8(u, ix + 2, iy + 2, iz))) * h2_4_36
    D02 = (64.0 * (a8(u, ix - 1, iy, iz - 1) - a8(u, ix - 1, iy, iz + 1) - a8(u, ix + 1, iy, iz - 1) + a8(u, ix + 1, iy, iz + 1)) -
           8.0 * (a8(u, ix - 2, iy, iz - 1) - a8(u, ix + 2, iy, iz - 1) - a8(u, ix - 2, iy, iz + 1) + a8(u, ix + 2, iy, iz + 1) + a8(u, ix - 1, iy, iz - 2) - a8(u, ix - 1, iy, iz + 2) - a8(u, ix + 1, iy, iz - 2) + a8(u, ix + 1, iy, iz + 2)) +
           1.0 * (a8(u, ix - 2, iy, iz - 2) - a8(u, ix - 2, iy, iz + 2) - a8(u, ix + 2, iy, iz - 2) + a8(u, ix + 2, iy, iz + 2))) * h2_4_36
    D12 = (64.0 * (a8(u, ix, iy - 1, iz - 1) - a8(u, ix, iy - 1, iz + 1) - a8(u, ix, iy + 1, iz - 1) + a8(u, ix, iy + 1, iz + 1)) -
           8.0 * (a8(u, ix, iy - 2, iz - 1) - a8(u, ix, iy + 2, iz - 1) - a8(u, ix, iy - 2, iz + 1) + a8(u, ix, iy + 2, iz + 1) + a8(u, ix, iy - 1, iz - 2) - a8(u, ix, iy - 1, iz + 2) - a8(u, ix, iy + 1, iz - 2) + a8(u, ix, iy + 1, iz + 2)) +
           1.0 * (a8(u, ix, iy - 2, iz - 2) - a8(u, ix, iy - 2, iz + 2) - a8(u, ix, iy + 2, iz - 2) + a8(u, ix, iy + 2, iz + 2))) * h2_4_36
    E00 = D00 + 1.0; E11 = D11 + 1.0; E22 = D22 + 1.0
    det = E00 * E11 * E22 - E00 * D12 * D12 - D01 * D01 * E22 + D01 * D02 * D12 + D02 * D01 * D12 - D02 * D02 * E11
    st!(out, ix, iy, iz, eltype(out)(1.0 / det - 1.0))
end
"""
    lla_levels!(backend, out, u, geo, lmin, lmax)

compute_LLA_density(u, f, grad_order = 6) per level (interior), then normalize_density: the levelmin interior mean (Float64 sum; MUSIC: long double) is removed from the
interior of every level.  `out`, `u`: Dict L -> padded array.  Returns the removed mean.
"""
function lla_levels!(backend, out, u, geo, lmin, lmax)
    for L in lmin:lmax
        g = geo[L]; h = 2.0^L; h2 = h * h
        launch(k_lla6!, backend, (g.n[3], g.n[2], g.n[1]), out[L], u[L], h2 / 180.0, (0.25 * h2) / 36.0)
    end
    m = level_mean(out[lmin], geo[lmin])
    for L in lmin:lmax; subtract_const!(backend, out[L], geo[L], m); end
    return m
end

"""
    run_pass!(mg, geo, hy, mode, out; vfact=1.0, keep=nothing, solve_kw=(;), tm=stage)

One output pass of MUSIC's 2LPT-with-baryons branch (main.cc:928-1350) on the resident hierarchy whose source f is already loaded in `mg` (set_f!):
  :vel   u1v = u1 + 6/7 u2, fv = f + 6/7 src2 ; per axis  v = vfact (hybrid(fv)/2^lmax + FD6(u1v)) ; coarsen_density         (CDM velocities from theta_cdm, baryon velocities from theta_baryon)
  :disp  u1d = u1 + 3/7 u2, fd = f + 3/7 src2 ; per axis  x =       hybrid(fd)/2^lmax + FD6(u1d)  ; coarsen_density         (CDM displacements from delta_cdm)
  :lla   u1d = u1 + 3/7 u2 ; out[1][L] = LLA density 1/det(I + D2 u1d) - 1 of the baryons, then normalize_density             (baryon density, use_LLA = yes)
  :lpt1  u1 only ; per axis psi = hybrid(f)/2^lmax + FD6(u1) ; coarsen_density  (the first-order species displacements / velocity potentials of Part B)
`out` = [Dict L -> padded array] x3 (x, y, z; for :lla only out[1] is used).
"""
function run_pass!(mg, geo, hy, mode::Symbol, out; vfact=1.0, keep=nothing, solve_kw=(;), tm=stage)
    mode in (:vel, :disp, :lla, :lpt1) || error("run_pass!: mode $mode")
    be = mg.backend; lmin = mg.lmin; lmax = mg.lmax; Ls = lmin:lmax
    T = eltype(mg.u[lmin+1]); empty!(stage_table)
    n1 = tm("P2 solve u1", be) do; M2GMG.solve!(mg; solve_kw...); end
    u1 = Dict(L => similar(mg.u[L+1]) for L in Ls); f1fin = similar(mg.f[lmax+1])
    tm("copy u1,f", be) do
        for L in Ls; copyto!(u1[L], mg.u[L+1]); end
        copyto!(f1fin, mg.f[lmax+1])
    end
    n2 = (NaN, NaN); ffin = f1fin
    if mode != :lpt1
        f2 = Dict(L => KernelAbstractions.zeros(be, T, size(mg.f[L+1])...) for L in Ls)
        tm("P4 src2", be) do; src2_levels!(be, f2, u1, geo, lmin, lmax); end
        tm("load src2", be) do; for L in Ls; copyto!(mg.f[L+1], f2[L]); end; end
        n2 = tm("P2 solve u2", be) do; M2GMG.solve!(mg; solve_kw...); end
        c2 = mode == :vel ? 6.0 / 7.0 : 3.0 / 7.0
        tm("combine", be) do
            for L in Ls
                @. u1[L] = u1[L] + mg.u[L+1] * c2
            end
            ffin = similar(f1fin); @. ffin = f1fin + f2[lmax] * c2
        end
        keep === nothing || (keep[:f2] = f2; keep[:u2] = Dict(L => mg.u[L+1] for L in Ls))
    end
    keep === nothing || (keep[:u1c] = u1; keep[:ffin] = ffin)
    if mode == :lla
        m = tm("LLA density", be) do; lla_levels!(be, out[1], u1, geo, lmin, lmax); end
        keep === nothing || (keep[:lla_mean] = m)
        return (n1, n2)
    end
    gfin = geo[lmax]; sc = mode == :vel ? vfact : 1.0
    tm("hybrid+FD", be) do
        for c in 0:2
            hybrid!(hy, out[c+1][lmax], ffin, gfin, c)
            hyb_scale!(be, out[c+1][lmax], gfin, lmax)
            for L in Ls
                L == lmax || fill!(out[c+1][L], 0)
                fd6!(be, out[c+1][L], u1[L], geo[L], L, c; scale=sc)
            end
        end
    end
    tm("coarsen", be) do; for c in 1:3; coarsen_output!(be, out[c], geo, lmin, lmax); end; end
    return (n1, n2)
end

"""
    psi_bufs(mg, geo, store)

Level-streamed output buffers of `run_psi_stream!`, allocated once and reused for every species (a `LevelVec` slot stays pinned in host memory for the life of the cache).
"""
function psi_bufs(mg, geo, store; out=nothing)
    M = M2GMG.M2GStore; lmax = mg.lmax
    dv = NTuple{3,Int}[M2GMG.dims(mg.geo[L+1]) for L in 0:lmax]; dvL = dv[2:end]; T = M.elt(mg.u)
    return (; u1=M.LevelVec(store, :psi_u1, T, dvL), f1fin=M.LevelVec(store, :psi_f1fin, T, NTuple{3,Int}[dv[lmax+1]]),
            out=out === nothing ? [M.LevelVec(store, Symbol(:psi_out, c), Float32, dvL) for c in 1:3] : out)
end
"""
    run_psi_stream!(mg, geo, store, mkhybrid, bufs; solve_kw, tm, freehybrid) -> (cycles, out)

First-order species field of Part B (the f of `mg` is already loaded): MG solve u1 (stop rule as for the DM), then per axis psi = hybrid(f)/2^lmax + FD6(u1) with the finest-level hybrid
correction, and MUSIC's coarsen_density (lmax -> lmax-1 restriction, levelmin mean removed).  Identical kernels and order as the u1 / "hybrid+FD d" parts of `run_ic_stream!`, no 2LPT, no
vfact.  psi = + grad u, lap u = -f in box units (displacement / box length).  `out[c]` (a `LevelVec` of `bufs`) holds psi_c on every level (padded).
"""
function run_psi_stream!(mg, geo, store, mkhybrid, bufs; solve_kw=(;), tm=stage, freehybrid=identity, solver=M2GMG.solve!, fine_to::Int=0, psi::Bool=true)
    M = M2GMG.M2GStore; be = mg.backend; lmin = mg.lmin; lmax = mg.lmax; Ls = lmin:lmax
    sc(f) = M.scoped(f, store); empty!(stage_table)
    n1 = tm("MG u1", be) do; solver(mg; solve_kw...); end
    u1 = bufs.u1; f1fin = bufs.f1fin; out = bufs.out
    tm("copy u1,f", be) do
        for L in Ls; sc() do; copyto!(u1[L], M.ro(mg.u, L + 1)); end; end
        sc() do; copyto!(f1fin[1], M.ro(mg.f, lmax + 1)); end
    end
    psi || return n1, out          # u1 only (auxiliary DM kernels): no psi / hybrid output
    gfin = geo[lmax]; hy = nothing
    tm("hybrid+FD", be) do
        hy = mkhybrid()
        for c in 0:2
            sc() do
                o = out[c+1][lmax]
                hybrid!(hy, o, M.ro(f1fin, 1), gfin, c); hyb_scale!(be, o, gfin, lmax)
                fd6!(be, o, M.ro(u1, lmax), geo[lmax], lmax, c)
            end
            for L in lmin:lmax-1
                sc() do; o = out[c+1][L]; fill!(o, 0); fd6!(be, o, M.ro(u1, L), geo[L], L, c); end
            end
        end
        freehybrid(hy); hy = nothing
    end
    tm("coarsen", be) do
        for c in 1:3
            sc() do; restrict_covered!(be, out[c][lmax-1], M.ro(out[c], lmax), geo[lmax]); end
            m = sc() do; level_mean(M.ro(out[c], lmin), geo[lmin]); end
            sc() do; subtract_const!(be, out[c][lmin], geo[lmin], m); end
            fine_chain!(be, out[c], geo, lmax, fine_to, sc)
        end
    end
    tm("flush", be) do; M.flush_all!(store); end
    return n1, out
end

"""
    fine_chain!(be, vec, geo, lmax, fine_to, sc)

M2G_COVERED = fine on the device: every covered cell of level L (all 8 children inside the level L+1 box) = 8-mean of its (already treated) children, for L = lmax-2 down to `fine_to`
(level lmax-1 is MUSIC's own coarsen_density step).  Identical to the host recursion of ics_write.jl / species_post.jl (cmode = "fine"); dumps then need cmode "mg" (as written).
"""
function fine_chain!(be, vec, geo, lmax, fine_to, sc)
    fine_to > 0 || return
    M = M2GMG.M2GStore
    for L in lmax-2:-1:fine_to
        sc() do; restrict_covered!(be, vec[L], M.ro(vec, L + 1), geo[L+1]); end
    end
end

@kernel function k_scale!(a, s)
    k, j, i = @index(Global, NTuple)
    a[k, j, i] = eltype(a)(Float64(a[k, j, i]) * s)
end
function hyb_scale!(be, a, g::Geo, lmax)       # data /= 2^lmax over the whole padded array
    launch(k_scale!, be, size(a), a, 1.0 / (2.0^lmax))
end

# ------------------------------------------------------------------------------------------------------------------------------
# P6b: the SAME sequence of kernels as `run_ic!`, with every hierarchy a streamed `LevelVec` (device cache over pinned host memory; src/m2g_store.jl).
# Differences from run_ic! are only (i) containers, (ii) `scoped` blocks bounding which levels are pinned, (iii) the hybrid FFT cube is created for the
# hybrid stages and released after them, (iv) read-only acquisitions (`ro`).  Arithmetic and kernel order are unchanged (bitwise gate A).
function run_ic_stream!(mg, geo, store, mkhybrid, vfact; keep_cb=nothing, solve_kw=(;), tm=stage, freehybrid=identity, precoarsen_cb=nothing, solver=M2GMG.solve!, u1in=nothing, f1in=nothing, u1v=nothing, f1v=nothing, fine_to::Int=0, v2lpt::Bool=true)
    M = M2GMG.M2GStore
    be = mg.backend; lmin = mg.lmin; lmax = mg.lmax
    Ls = lmin:lmax
    T = M.elt(mg.u)
    empty!(stage_table)
    dv = NTuple{3,Int}[M2GMG.dims(mg.geo[L+1]) for L in 0:lmax]      # indexed by L+1 like mg
    dvL = dv[2:end]                                               # indexed by L (L = 1..lmax)
    mkv(name, TT) = M.LevelVec(store, name, TT, dvL)
    one_(name, TT) = M.LevelVec(store, name, TT, NTuple{3,Int}[dv[lmax+1]])
    sc(f) = M.scoped(f, store)
    # u1v/f1v (optional, with u1in/f1in): SEPARATE first-order potential for the velocity (velocity transfer theta); u1in/f1in is then the displacement potential (density transfer delta) and the source of the 2LPT term:
    #   x = grad(u1in + 3/7 u2'), v = vfact grad(u1v + 6/7 u2')  (MUSIC's baryon branch likewise takes displacement from delta and velocity from theta)
    # u1in/f1in: first-order potential (all levels, LevelVec on dvL) and its finest-level f supplied by the caller (linear combination of species solutions); u1 is overwritten (combined with u2)
    n1 = (0, 0.0)
    if u1in === nothing
        n1 = tm("MG u1", be) do
            solver(mg; solve_kw...)
        end
    end
    u1 = u1in === nothing ? mkv(:u1, T) : u1in; f1fin = f1in === nothing ? one_(:f1fin, T) : f1in
    if u1in === nothing
        tm("copy u1,f", be) do
            for L in Ls; sc() do; copyto!(u1[L], M.ro(mg.u, L + 1)); end; end
            sc() do; copyto!(f1fin[1], M.ro(mg.f, lmax + 1)); end
        end
    end
    keep_cb === nothing || keep_cb(:u1, u1, f1fin)
    f2 = mkv(:f2, T)
    # 2LPT source of the first-order potential `uin` -> mg.f (restrict, mean-subtract), then the u2 solve (u from zero, as MUSIC's u2LPT = f; zero())
    function lpt2!(uin, tag)
        tm("src2 $tag", be) do
            for L in Ls
                g = geo[L]
                sc() do
                    a = f2[L]; fill!(a, 0)
                    M2GMG.launch(k_src2!, be, (g.n[3], g.n[2], g.n[1]), a, M.ro(uin, L), (2.0^L)^2 / 144.0)
                end
            end
            for L in lmax:-1:lmin+1
                sc() do; restrict_covered!(be, f2[L-1], M.ro(f2, L), geo[L]); end
            end
            m = sc() do; level_mean(M.ro(f2, lmin), geo[lmin]); end
            for L in Ls
                sc() do; subtract_const!(be, f2[L], geo[L], m); end
            end
        end
        tm("load src2 $tag", be) do
            for L in Ls; sc() do; copyto!(mg.f[L+1], M.ro(f2, L)); end; end
        end
        return tm("MG u2 $tag", be) do
            solver(mg; solve_kw...)
        end
    end
    sep = u1v !== nothing && v2lpt      # MUSIC x_from_delta: the velocity potential has its OWN 2LPT term (source from the theta first-order potential, first pass), x the delta one (second pass)
    n2 = nothing; n2v = nothing
    u2s = mkv(:u2s, T); f2s = one_(:f2s, T); fvfin = one_(:fvfin, T)
    if sep
        n2v = lpt2!(u1v, "v")
    else
        n2 = lpt2!(u1, "")
    end
    tm("combine v", be) do
        for L in Ls
            sc() do
                a = M.ro(mg.u, L + 1); b = u2s[L]
                @. b = a * (6.0 / 7.0)
                c = u1v === nothing ? u1[L] : u1v[L]
                @. c = c + b
            end
        end
        sc() do
            a = f2s[1]; x2 = M.ro(f2, lmax); @. a = x2 * (6.0 / 7.0)
            b = fvfin[1]; x1 = u1v === nothing ? M.ro(f1fin, 1) : M.ro(f1v, 1); @. b = x1 + a
        end
    end
    outv = [mkv(Symbol(:outv, c), Float32) for c in 1:3]
    outx = [mkv(Symbol(:outx, c), Float32) for c in 1:3]
    hy = nothing
    gfin = geo[lmax]
    tm("hybrid+FD v", be) do
        hy = mkhybrid()
        for c in 0:2
            sc() do
                o = outv[c+1][lmax]
                hybrid!(hy, o, M.ro(fvfin, 1), gfin, c)
                hyb_scale!(be, o, gfin, lmax)
                fd6!(be, o, M.ro(u1v === nothing ? u1 : u1v, lmax), geo[lmax], lmax, c; scale=vfact)
            end
            for L in lmin:lmax-1
                sc() do
                    o = outv[c+1][L]; fill!(o, 0)
                    fd6!(be, o, M.ro(u1v === nothing ? u1 : u1v, L), geo[L], L, c; scale=vfact)
                end
            end
        end
        freehybrid(hy); hy = nothing
    end
    precoarsen_cb === nothing || precoarsen_cb(:v, outv)      # diagnostic: level lmax-1 x,v before MUSIC's coarsen_density (pre-restriction)
    tm("coarsen v", be) do
        for c in 1:3
            sc() do; restrict_covered!(be, outv[c][lmax-1], M.ro(outv[c], lmax), geo[lmax]); end
            m = sc() do; level_mean(M.ro(outv[c], lmin), geo[lmin]); end
            sc() do; subtract_const!(be, outv[c][lmin], geo[lmin], m); end
            fine_chain!(be, outv[c], geo, lmax, fine_to, sc)
        end
    end
    if sep
        n2 = lpt2!(u1, "x")
        tm("u2 x scale", be) do
            for L in Ls; sc() do; a = M.ro(mg.u, L + 1); b = u2s[L]; @. b = a * (6.0 / 7.0); end; end      # (combine d takes 1/2 of this = 3/7 u2x)
            sc() do; a = f2s[1]; x2 = M.ro(f2, lmax); @. a = x2 * (6.0 / 7.0); end
        end
    end
    tm("combine d", be) do
        for L in Ls
            sc() do
                b = u2s[L]; @. b = b * 0.5
                c = u1[L]; u1v === nothing ? (@. c = c - b) : (@. c = c + b)
            end
        end
        sc() do
            a = f2s[1]; @. a = a * 0.5
            b = fvfin[1]; if u1v === nothing; @. b = b - a; else; x1 = M.ro(f1fin, 1); @. b = x1 + a; end
        end
    end
    tm("hybrid+FD d", be) do
        hy = mkhybrid()
        for c in 0:2
            sc() do
                o = outx[c+1][lmax]
                hybrid!(hy, o, M.ro(fvfin, 1), gfin, c)
                hyb_scale!(be, o, gfin, lmax)
                fd6!(be, o, M.ro(u1, lmax), geo[lmax], lmax, c)
            end
            for L in lmin:lmax-1
                sc() do
                    o = outx[c+1][L]; fill!(o, 0)
                    fd6!(be, o, M.ro(u1, L), geo[L], L, c)
                end
            end
        end
        freehybrid(hy); hy = nothing
    end
    precoarsen_cb === nothing || precoarsen_cb(:x, outx)
    tm("coarsen d", be) do
        for c in 1:3
            sc() do; restrict_covered!(be, outx[c][lmax-1], M.ro(outx[c], lmax), geo[lmax]); end
            m = sc() do; level_mean(M.ro(outx[c], lmin), geo[lmin]); end
            sc() do; subtract_const!(be, outx[c][lmin], geo[lmin], m); end
            fine_chain!(be, outx[c], geo, lmax, fine_to, sc)
        end
    end
    tm("flush", be) do
        M.flush_all!(store)
    end
    return (n1, n2, n2v), outx, outv, (; u1, f2, u2=mg.u)
end

end # module
