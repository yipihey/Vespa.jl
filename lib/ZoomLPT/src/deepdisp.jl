# DeepDisp: nested displacement solver for MUSIC2-deep generic output (P1c/P1d, ADR-0008; report docs/zoomlpt/reports/P1_deep_ics.md).
#
# MUSIC2's own displacement is differentiated from the absolute potential and is roundoff beyond level ~27 (P1b); only delta per level is taken from MUSIC
# (exact to level 48), psi1, psi2 and the tidal tensor T_ij are built level by level:
#   root (periodic FFT, 3/2 rule for S):   psi1_k = i k delta_k/k^2,  T_ij,k = k_i k_j delta_k/k^2,  div psi2 = -(3/14) S,  S = (tr T)^2 - tr T^2
#   level l > lmin:   psi_l = iso_l(delta_l) + H_l,   H_l = harmonic representation of the field of all sources OUTSIDE the footprint of the patch:
#                     H_l = Fit_harm[ psi_{l-1} - iso_{l-1}(delta_{l-1} 1_fp) + Q_c ] - Q_f   (same for T, and for psi2 with the tapered source S)
#                     iso = zero-padded spectral solve on physically identical padded domains (images / k=0 background cancel; Q = uniform-background field)
#                     Fit_harm = least-squares fit of ONE harmonic polynomial Phi (psi = grad Phi, T = -grad grad Phi, degree hdeg+1, exact nullspace basis) to psi AND T
#                     on the ball |u| < rfit of the inscribed sphere, blended beyond r1..r2 into the order-4 interpolation of the data itself (patch-edge cells).
# Frame-relative storage psi' = psi - V_l with V_l = psi_l at the cell containing the target (Float64, accumulated).  Lengths Mpc/h, delta at the level's D.
module DeepDisp
using HDF5, FFTW, LinearAlgebra, Statistics, Printf
const Mmap = Base.require(Base.PkgId(Base.UUID("a63ad114-7e13-5084-954f-fe012c677804"), "Mmap"))      # stdlib, loaded without a [deps] entry (the run environments' manifests stay untouched)
using StreamFFT
export deepdisp_provider_ka, prolong_provider, use_engine!, with_engine, harmfit_eval, harm_basis, DLevel, DRes, read_deep, solve_deep, solve_periodic, interp_mats, apply3, deepdisp_provider, deep_root, deep_step

# ---- GPU / out-of-core FFT backend (StreamFFT).  `ENGINE[] === nothing` = the original FFTW reference path (unchanged).
const ENGINE = Ref{Any}(nothing)
"Nyquist convention of the solves: :zero (default, odd k-factors vanish on Nyquist planes; independent of the FFT half-axis, identical on CPU and GPU) or :legacy (original FFTW kx=+N/2 convention, CPU only)."
const NYQUIST = Ref(:zero)
"Route every FFT of the solver through a `StreamFFT.Engine` (or back to FFTW with `nothing`)."
use_engine!(e) = (ENGINE[] = e; e)
const PROF = Dict{String,Float64}()
"Accumulate wall time of `expr` under `name` in `DeepDisp.PROF` (reset with `empty!(DeepDisp.PROF)`)."
macro prof(name, ex)
    quote
        local t0 = time_ns(); local r = $(esc(ex)); PROF[$(esc(name))] = get(PROF, $(esc(name)), 0.0) + (time_ns() - t0) * 1e-9; r
    end
end
function with_engine(f, e)
    old = ENGINE[]; ENGINE[] = e
    try; return f(); finally; ENGINE[] = old; end
end

function _poisson_stream(eng, s, n, pad, h, want, scale, filter)
    N = n .+ 2pad; off = (pad, pad, pad)
    ψ = zeros(n..., 3)
    outs = Any[StreamFFT.Out(view(ψ, :, :, :, a); mult=StreamFFT.Mult(:grad, a; coef=scale, zeronyq=NYQUIST[] === :zero), off) for a in 1:3]
    T = nothing
    if want != :psi
        T = zeros(n..., 6)
        for (q, (a, b)) in enumerate(((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3)))
            push!(outs, StreamFFT.Out(view(T, :, :, :, q); mult=StreamFFT.Mult(:tide, a, b; zeronyq=NYQUIST[] === :zero), off))
        end
    end
    StreamFFT.spectral_apply!(eng, s, outs; P=N, off, h, filter)
    return want == :psi ? (ψ,) : (ψ, T)
end

struct DLevel
    l::Int; start::NTuple{3,Int64}; n::NTuple{3,Int}; δ::Array{Float64,3}
end
struct DRes
    l::Int; start::NTuple{3,Int64}; n::NTuple{3,Int}
    ψ::Array{Float64,4}; V::Vector{Float64}          # frame-relative psi_1 (n,3) and uniform part
    T::Array{Float64,4}                              # (n,6): 11 22 33 12 13 23
    ψ2::Array{Float64,4}; V2::Vector{Float64}
    S::Array{Float64,3}
end

"Read MUSIC2 generic output: delta of levels lmin..lmax with TRUE (un-shifted) start indices. nb ghost layers stripped."
function read_deep(h5path, shift, lmin; nb=4)
    h5open(h5path) do f
        lmax = Int(read_attribute(f["header"], "levelmax"))
        offs = [Int64.(read(f["header/grid_off_$d"])) for d in "xyz"]
        lens = [Int64.(read(f["header/grid_len_$d"])) for d in "xyz"]
        out = DLevel[]; cur = zeros(Int64, 3)
        for (ii, l) in enumerate(lmin:lmax)
            for d in 1:3; cur[d] = l == lmin ? 0 : 2 * (cur[d] + offs[d][ii]); end
            a = permutedims(read(f[@sprintf("level_%03d_DM_rho", l)]), (3, 2, 1))
            a = a[nb+1:end-nb, nb+1:end-nb, nb+1:end-nb]
            if l == lmin   # root: stored = true + shift  =>  true[t] = stored[t+shift]
                N = size(a, 1); a = circshift(a, (-shift[1], -shift[2], -shift[3])); st = (0, 0, 0)
            else
                st = Tuple(mod(cur[d] - shift[d] * Int64(2)^(l - lmin), Int64(2)^l) for d in 1:3)
            end
            push!(out, DLevel(l, st, size(a), Array{Float64,3}(a)))
        end
        return out
    end
end

# ---------------------------------------------------------------- interpolation (fine cell centres at +-1/4 coarse cell)
"1-D Lagrange matrix (nf x nc): value at the centre of fine cell (global index fstart+i) from coarse cell values (global start cstart)."
function interp_mat(nf, nc, fstart, cstart, m)
    W = zeros(nf, nc)
    for i in 0:nf-1
        g = fstart + i; J = fld(g, 2); t = iseven(g) ? -0.25 : 0.25
        jc = Int(J - cstart)
        lo = t < 0 ? jc - m ÷ 2 : jc - m ÷ 2 + 1
        lo = clamp(lo, 0, nc - m)                       # one-sided near the patch edge
        xs = jc + t
        for a in 0:m-1
            w = 1.0
            for b in 0:m-1
                b == a && continue
                w *= (xs - (lo + b)) / (a - b)
            end
            W[i+1, lo+a+1] = w
        end
    end
    return W
end
interp_mats(fine, coarse, m) = ntuple(d -> interp_mat(fine.n[d], coarse.n[d], fine.start[d], coarse.start[d], m), 3)
"Threaded, banded application of the three 1-D interpolation matrices (each row of W has m nonzeros): identical to the dense `apply3_dense` up to round-off, O(m) instead of O(nc) per output."
function apply3(W, F)
    FASTFIT[] || return apply3_dense(W, F)
    function band(M)
        nf = size(M, 1); lo = zeros(Int, nf); hi = zeros(Int, nf)
        for i in 1:nf; nz = findall(!iszero, view(M, i, :)); lo[i] = first(nz); hi[i] = last(nz); end
        return (lo, maximum(hi .- lo) + 1)
    end
    (l1, m1), (l2, m2), (l3, m3) = band(W[1]), band(W[2]), band(W[3])
    nc1, nc2, nc3 = size(F); nf1, nf2, nf3 = size(W[1], 1), size(W[2], 1), size(W[3], 1)
    A = Array{Float64}(undef, nf1, nc2, nc3)
    Threads.@threads for k in 1:nc3
        @inbounds for j in 1:nc2, i in 1:nf1
            s = 0.0; for a in 0:m1-1; l = l1[i] + a; l <= nc1 && (s += W[1][i, l] * F[l, j, k]); end
            A[i, j, k] = s
        end
    end
    B = Array{Float64}(undef, nf1, nf2, nc3)
    Threads.@threads for k in 1:nc3
        @inbounds for j in 1:nf2
            for i in 1:nf1; B[i, j, k] = 0.0; end
            for a in 0:m2-1; l = l2[j] + a; l <= nc2 || continue; w = W[2][j, l]; @simd for i in 1:nf1; B[i, j, k] += w * A[i, l, k]; end; end
        end
    end
    C = Array{Float64}(undef, nf1, nf2, nf3)
    Threads.@threads for k in 1:nf3
        Ck = view(C, :, :, k); fill!(Ck, 0.0)
        @inbounds for a in 0:m3-1; l = l3[k] + a; l <= nc3 || continue; w = W[3][k, l]; @simd for q in 1:nf1*nf2; C[q + (k-1)*nf1*nf2] += w * B[q + (l-1)*nf1*nf2]; end; end
    end
    return C
end
function apply3_dense(W, F)
    nc1, nc2, nc3 = size(F); nf1, nf2, nf3 = size(W[1], 1), size(W[2], 1), size(W[3], 1)
    A = reshape(W[1] * reshape(F, nc1, :), nf1, nc2, nc3)
    B = permutedims(A, (2, 1, 3)); B = reshape(W[2] * reshape(B, nc2, :), nf2, nf1, nc3)
    C = permutedims(B, (3, 2, 1)); C = reshape(W[3] * reshape(C, nc3, :), nf3, nf1, nf2)
    return permutedims(C, (2, 3, 1))
end

# ---------------------------------------------------------------- Poisson (padded FFT); lengths in Mpc/h
"""
    poisson_all(src, h; pad, taper, want=:psiT|:psi)
Zero-padded (isolated-like) spectral solve of lap phi = src on a patch with cell size h; returns
(psi (n,3), T (n,6)) for :psiT or (psi,) for :psi, where psi_k = i k src_k/k^2, T_ij,k = k_i k_j src_k/k^2.
pad=0 with a periodic full box is the root solve.  `filter` (P7a) = function k -> B(k) multiplying the solution in Fourier space (scale-dependent growth components); nothing = unchanged.
"""
poisson_all(args...; kw...) = @prof "fft_poisson" _poisson_all(args...; kw...)
function _poisson_all(src, h; pad=0, taper=0, want=:psiT, scale=1.0, filter=nothing)
    n = size(src); N = n .+ 2pad
    s = copy(src)
    if taper > 0
        for d in 1:3
            w = ones(n[d]); for i in 1:taper
                v = sin(π / 2 * (i - 0.5) / taper)^2; w[i] = v; w[n[d]-i+1] = v
            end
            s .*= reshape(w, ntuple(k -> k == d ? n[d] : 1, 3))
        end
    end
    ENGINE[] === nothing || return _poisson_stream(ENGINE[], s, n, pad, h, want, scale, filter)
    P = zeros(N...); P[pad+1:pad+n[1], pad+1:pad+n[2], pad+1:pad+n[3]] .= s
    F = rfft(P, [3, 1, 2])
    kx = 2π .* [i <= N[1] ÷ 2 + 1 ? i - 1 : i - 1 - N[1] for i in 1:N[1]] ./ (N[1] * h)
    ky = 2π .* [i <= N[2] ÷ 2 + 1 ? i - 1 : i - 1 - N[2] for i in 1:N[2]] ./ (N[2] * h)
    kz = 2π .* (0:N[3]÷2) ./ (N[3] * h)
    crop(X) = X[pad+1:pad+n[1], pad+1:pad+n[2], pad+1:pad+n[3]]
    KX = reshape(kx, :, 1, 1); KY = reshape(ky, 1, :, 1); KZ = reshape(kz, 1, 1, :)
    K2 = KX .^ 2 .+ KY .^ 2 .+ KZ .^ 2
    zq(k, Nd) = (v = copy(k); NYQUIST[] === :zero && iseven(Nd) && (v[Nd÷2+1] = 0.0); v)       # odd factors vanish on Nyquist planes (see NYQUIST)
    KXo = reshape(zq(kx, N[1]), :, 1, 1); KYo = reshape(zq(ky, N[2]), 1, :, 1); KZo = reshape(zq(collect(kz), N[3]), 1, 1, :)
    G0 = F ./ ifelse.(K2 .== 0, Inf, K2)                       # F/k^2 with the k=0 mode removed
    filter === nothing || (G0 = G0 .* filter.(sqrt.(K2)))      # P7a: multiply by the growth-component filter B_i(k) (k = 0 is already removed)
    back(G) = crop(irfft(G, N[3], [3, 1, 2]))
    ψ = zeros(n..., 3)
    ψ[:, :, :, 1] .= scale .* back(im .* KXo .* G0); ψ[:, :, :, 2] .= scale .* back(im .* KYo .* G0); ψ[:, :, :, 3] .= scale .* back(im .* KZo .* G0)
    want == :psi && return (ψ,)
    T = zeros(n..., 6)
    T[:, :, :, 1] .= back(KX .* KX .* G0); T[:, :, :, 2] .= back(KY .* KY .* G0); T[:, :, :, 3] .= back(KZ .* KZ .* G0)
    T[:, :, :, 4] .= back(KXo .* KYo .* G0); T[:, :, :, 5] .= back(KXo .* KZo .* G0); T[:, :, :, 6] .= back(KYo .* KZo .* G0)
    return (ψ, T)
end

function edgewin(n, ring)
    w = ones(n...); ring <= 0 && return w
    for d in 1:3
        v = [sin(π / 2 * min(1.0, (min(i, n[d] - 1 - i) + 0.5) / ring))^2 for i in 0:n[d]-1]
        w .*= reshape(v, ntuple(k -> k == d ? n[d] : 1, 3))
    end
    return w
end
blockavg(A) = (A[1:2:end, 1:2:end, 1:2:end] .+ A[2:2:end, 1:2:end, 1:2:end] .+ A[1:2:end, 2:2:end, 1:2:end] .+ A[1:2:end, 1:2:end, 2:2:end] .+
                A[2:2:end, 2:2:end, 1:2:end] .+ A[2:2:end, 1:2:end, 2:2:end] .+ A[1:2:end, 2:2:end, 2:2:end] .+ A[2:2:end, 2:2:end, 2:2:end]) ./ 8
trT(T) = T[:, :, :, 1] .+ T[:, :, :, 2] .+ T[:, :, :, 3]
Sfun(T) = (t = trT(T); t .^ 2 .- (T[:, :, :, 1] .^ 2 .+ T[:, :, :, 2] .^ 2 .+ T[:, :, :, 3] .^ 2 .+ 2 .* (T[:, :, :, 4] .^ 2 .+ T[:, :, :, 5] .^ 2 .+ T[:, :, :, 6] .^ 2)))

"""
S = (tr T)^2 - tr T^2 on a periodic grid with the 3/2 rule (exact product of band-limited fields; matches DiscoDJNative).
"""
S_dealiased(T) = @prof "fft_S32" _S_dealiased(T)
function _S_dealiased(T)
    N = size(T, 1); M = 3N ÷ 2
    if ENGINE[] !== nothing
        eng = ENGINE[]; ET = typeof(eng).parameters[1]; Mg = (M, M, M)
        U = [Array{ET}(undef, M, M, M) for _ in 1:6]
        for q in 1:6
            StreamFFT.spectral_apply!(eng, T[:, :, :, q], [StreamFFT.Out(U[q]; Q=Mg)]; P=(N, N, N))
        end
        S = similar(U[1])
        Threads.@threads for k in 1:M
            @inbounds for j in 1:M, i in 1:M
                t = U[1][i, j, k] + U[2][i, j, k] + U[3][i, j, k]
                S[i, j, k] = t * t - (U[1][i, j, k]^2 + U[2][i, j, k]^2 + U[3][i, j, k]^2 + 2 * (U[4][i, j, k]^2 + U[5][i, j, k]^2 + U[6][i, j, k]^2))
            end
        end
        U = nothing
        out = zeros(N, N, N)
        StreamFFT.spectral_apply!(eng, S, [StreamFFT.Out(out; Q=(N, N, N))]; P=Mg)
        return out
    end
    function up(A)                                   # real N^3 -> real M^3 by spectral zero padding
        F = fft(A); G = zeros(ComplexF64, M, M, M)
        idx = [i <= N ÷ 2 ? i : M - (N - i)  for i in 1:N]    # positive freqs 0..N/2-1 first, negatives after
        for k in 1:N, j in 1:N, i in 1:N
            (i == N ÷ 2 + 1 || j == N ÷ 2 + 1 || k == N ÷ 2 + 1) && continue     # drop Nyquist planes
            G[idx[i], idx[j], idx[k]] = F[i, j, k]
        end
        return real(ifft(G)) .* (M / N)^3
    end
    U = [up(T[:, :, :, q]) for q in 1:6]
    tr = U[1] .+ U[2] .+ U[3]
    S = tr .^ 2 .- (U[1] .^ 2 .+ U[2] .^ 2 .+ U[3] .^ 2 .+ 2 .* (U[4] .^ 2 .+ U[5] .^ 2 .+ U[6] .^ 2))
    G = fft(S) ./ M^3 .* N^3; out = zeros(ComplexF64, N, N, N)
    idx = [i <= N ÷ 2 ? i : M - (N - i)  for i in 1:N]
    for k in 1:N, j in 1:N, i in 1:N
        (i == N ÷ 2 + 1 || j == N ÷ 2 + 1 || k == N ÷ 2 + 1) && continue
        out[i, j, k] = G[idx[i], idx[j], idx[k]]
    end
    return real(ifft(out))
end

"Periodic root solve: psi_1, T, psi_2 (3/2-rule product) from delta on a full periodic box of side L."
function solve_periodic(δ, L; filter=nothing)
    N = size(δ, 1); h = L / N
    ψ, T = poisson_all(δ, h; pad=0, filter)
    S = S_dealiased(T)
    ψ2 = poisson_all(S, h; pad=0, scale=3 / 14)[1]
    return ψ, T, ψ2, S
end


# ---------------------------------------------------------------- smooth (harmonic-like) outside-source field: Legendre polynomial fit
legmat(u, N) = (P = zeros(length(u), N + 1); P[:, 1] .= 1; N >= 1 && (P[:, 2] .= u); for m in 2:N; P[:, m+1] .= ((2m - 1) .* u .* P[:, m] .- (m - 1) .* P[:, m-1]) ./ m; end; P)
# ---------------------------------------------------------------- harmonic representation of the outside-source field (P1d)
# The field of all sources outside a footprint is harmonic inside it.  Phi (psi = grad Phi, T = -grad grad Phi) is represented as a harmonic polynomial of total
# degree <= D in the orthonormal-Legendre tensor basis (isotropic coordinates u = x / sigma, unit ball = inscribed sphere); the harmonic subspace (dimension (D+1)^2)
# is the exact nullspace of the Laplacian in that basis, computed once per D.
const _HARM = Dict{Int,Any}()
function _legderiv(D)                                    # d/du of orthonormal Legendre phi_n = sum_k M[k,n] phi_k
    M = zeros(D + 1, D + 1)
    for n in 0:D, k in n-1:-2:0; M[k+1, n+1] = sqrt((2k + 1) * (2n + 1)); end
    return M
end
function harm_basis(D)
    haskey(_HARM, D) && return _HARM[D]
    M = _legderiv(D); idx = [(a, b, c) for a in 0:D for b in 0:D-a for c in 0:D-a-b]; m = length(idx)
    pos = Dict(t => i for (i, t) in enumerate(idx))
    function dmat(ax)                                    # derivative operator on the coefficient vector (total degree stays <= D)
        A = zeros(m, m)
        for (j, t) in enumerate(idx)
            n = t[ax]
            for k in n-1:-2:0
                u = ntuple(d -> d == ax ? k : t[d], 3); A[pos[u], j] += M[k+1, n+1]
            end
        end
        return A
    end
    Dx, Dy, Dz = dmat(1), dmat(2), dmat(3)
    Lap = Dx * Dx .+ Dy * Dy .+ Dz * Dz
    F = svd(Lap; full=true)
    nnull = count(<(1e-9 * F.S[1]), F.S) + (m - length(F.S))
    Z = F.V[:, m-nnull+1:m]                              # orthonormal harmonic coefficient basis
    out = (; idx, pos, Dx, Dy, Dz, Z, nnull, D)
    _HARM[D] = out; return out
end
phimat(u, D) = (P = legmat(u, D); P .* sqrt.((2 .* (0:D) .+ 1) ./ 2)')       # orthonormal Legendre values (n_points x D+1)

function tperm(A::Array{Float64,3}, perm)
    FASTFIT[] || return permutedims(A, perm)
    sz = size(A); dsz = (sz[perm[1]], sz[perm[2]], sz[perm[3]]); out = Array{Float64}(undef, dsz...)
    st = (1, sz[1], sz[1] * sz[2]); sp = (st[perm[1]], st[perm[2]], st[perm[3]])
    Threads.@threads for k in 1:dsz[3]
        @inbounds for j in 1:dsz[2]
            base = (k - 1) * sp[3] + (j - 1) * sp[2]; o = (k - 1) * dsz[1] * dsz[2] + (j - 1) * dsz[1]
            for i in 1:dsz[1]; out[o + i] = A[base + (i - 1) * sp[1] + 1]; end
        end
    end
    return out
end
function _evalcoef(C::AbstractArray{Float64,3}, Fx, Fy, Fz)                  # separable evaluation of a coefficient tensor on a grid
    D1 = size(C, 1)
    A = reshape(Fx * reshape(C, D1, :), size(Fx, 1), D1, D1)
    A = tperm(A, (2, 1, 3)); A = reshape(Fy * reshape(A, D1, :), size(Fy, 1), size(Fx, 1), D1); A = tperm(A, (3, 2, 1))
    A = reshape(Fz * reshape(A, D1, :), size(Fz, 1), size(Fx, 1), size(Fy, 1))
    return tperm(A, (2, 3, 1))
end
function _tensor(hb, c::AbstractVector)
    D = hb.D; C = zeros(D + 1, D + 1, D + 1)
    for (j, t) in enumerate(hb.idx); C[t[1]+1, t[2]+1, t[3]+1] = c[j]; end
    return C
end

function _blend(wb, a, b)
    out = similar(a); n = length(a); nt = Threads.nthreads(); ch = cld(n, 4nt)
    Threads.@threads for c in 1:cld(n, ch)
        @inbounds @simd for i in (c-1)*ch+1:min(n, c*ch); out[i] = wb[i] * a[i] + (1 - wb[i]) * b[i]; end
    end
    return out
end
"Use the batched design evaluation + cached design blocks + TSQR least squares (identical formulation, round-off differences only); false = the original per-column loop and pivoted QR."
const FASTFIT = Ref(true)
const DEBUG_FIT = Ref{Any}(nothing)
const _DESIGN_CACHE = Dict{Any,Matrix{Float64}}()
const _QR_CACHE = Dict{Any,Any}()
"Evaluate, for every column k of the operator matrix Dm0 (coefficients in hb.idx order), the polynomial on the tensor grid Fg; returns (ngrid x nz), grid order x fastest."
function _design_grid(hb, Dm0, Fg)
    D1 = hb.D + 1; nz = size(Dm0, 2); nx, ny, nzz = size(Fg[1], 1), size(Fg[2], 1), size(Fg[3], 1)
    C = zeros(D1, D1, D1, nz)
    for (j, t) in enumerate(hb.idx); @views C[t[1]+1, t[2]+1, t[3]+1, :] .= Dm0[j, :]; end
    X = reshape(Fg[1] * reshape(C, D1, :), nx, D1, D1, nz); C = nothing
    X = permutedims(X, (2, 1, 3, 4)); X = reshape(Fg[2] * reshape(X, D1, :), ny, nx, D1, nz)
    X = permutedims(X, (3, 2, 1, 4)); X = reshape(Fg[3] * reshape(X, D1, :), nzz, nx, ny, nz)
    return reshape(permutedims(X, (2, 3, 1, 4)), nx * ny * nzz, nz)
end
"""
Least squares for the harmonic fit.  Tall systems: unpivoted blocked Householder QR of [A y] (BLAS-3, multithreaded), then the column-pivoted, rank-revealing QR on the small n x n R factor only.
Orthogonal transformations preserve all column norms and inner products, so this is the same pivoted-QR solution as qr(A, ColumnNorm()) \\ y (same pivot order and rank decision, to round-off) but ~10x faster.
Normal equations (A'A + Cholesky) were rejected: cond(A) of the Legendre harmonic design is large and would be squared.
"""
function _lsq(A, y)
    m, n = size(A)
    (FASTFIT[] && m >= 2n) || return qr(A, ColumnNorm()) \ y
    R = qr!(hcat(A, y)).R
    return qr(R[1:n, 1:n], ColumnNorm()) \ R[1:n, n+1]
end
"""
    harmfit_eval(Bpsi, BT, fpn, cstart, fstart, fn; D, rfit, r1, r2, nfit)
Fit one harmonic Phi to the outside-field data on the footprint grid (`Bpsi` 3 arrays, `BT` 6 arrays (T11 T22 T33 T12 T13 T23) or `nothing`), restricted to the ball
|u| < rfit (u in units of the inscribed radius), and evaluate psi (3 arrays) and T (6) at the fine cell centres. Beyond |u| = r2 the fine values are the order-4 Lagrange
interpolation of the data themselves (the near-edge field is rough at the coarse scale but real); between r1 and r2 they are blended (cos^2).
"""
function harmfit_eval(Bpsi, BT, fpn, cstart, fstart, fn, hc; D=16, rfit=0.9, r1=0.7, r2=0.9, nfit=28, ac=0.0, af=0.0)
    hb = harm_basis(D + 1)
    cen = ntuple(d -> fpn[d] / 2, 3); s = minimum(fpn) / 2                        # coarse cell units, inscribed radius
    sigma = s * hc                                                                # length of the unit coordinate
    st = ntuple(d -> max(1, round(Int, fpn[d] / nfit)), 3)
    cells = ntuple(d -> collect(1:st[d]:fpn[d]), 3)
    ug = ntuple(d -> [((j - 0.5) - cen[d]) / s for j in cells[d]], 3)
    Fg = ntuple(d -> phimat(ug[d], D + 1), 3)
    mask = [sqrt(ug[1][i]^2 + ug[2][j]^2 + ug[3][k]^2) < rfit for i in eachindex(ug[1]), j in eachindex(ug[2]), k in eachindex(ug[3])]
    Bpsi0, BT0 = Bpsi, BT
    Z = hb.Z; nz = size(Z, 2)
    # The iso solves remove the k=0 mode, i.e. add a uniform neutralising background whose field Q = a (x - x0) (a = scale*sbar/3, div Q = +3a) is NOT harmonic.
    # B_data = F_out - Q_c carries it; the fine iso_f carries +Q_f. Fit the harmonic part B_data + Q_c, evaluate, and remove Q_f afterwards.
    if ac != 0.0
        Bpsi = [Bpsi[d] .+ ac * hc .* reshape([(j - 0.5 - cen[d]) for j in 1:fpn[d]], ntuple(k -> k == d ? fpn[d] : 1, 3)) for d in 1:3]
        if BT !== nothing
            BT = copy(BT); for q in 1:3; BT[q] = BT[q] .- ac; end            # T_Q,c = -a delta_ij
        end
    end
    ops(i, j) = i == 1 ? hb.Dx : i == 2 ? hb.Dy : hb.Dz
    # design blocks: for every harmonic basis vector evaluate the derivative tensors on the fit grid (masked)
    blocks = Vector{Matrix{Float64}}()
    comps = [(:psi, 1), (:psi, 2), (:psi, 3)]; BT === nothing || append!(comps, [(:T, q) for q in 1:6])
    tpairs = ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))
    npt = count(mask); data = Vector{Vector{Float64}}()
    wpsi = 1 / (sqrt(mean(sum(abs2, B[cells...][mask]) for B in Bpsi)) + 1e-300)
    wT = BT === nothing ? 0.0 : 1 / (sqrt(mean(sum(abs2, B[cells...][mask]) for B in BT)) + 1e-300)
    ckey = (D, fpn, st)
    midx = findall(vec(mask))
    c = if FASTFIT[] && 3 * npt >= nz
        # The design matrix (hence its QR factorisation) depends only on (D, fit grid, mask), NOT on the level's data or scale: the unit-scaled psi block G1 and T block G2 are factorised once and cached
        # (most levels share one footprint size).  LSQ of [w1 G1; w2 G2] c = [w1 y1; w2 y2] with w1 = wpsi/sigma, w2 = wT/sigma^2 reduces to the (2n x n) system [w1 R1; w2 R2] c = [wpsi Q1'y1; wT Q2'y2] (the data weights carry no 1/sigma)
        # (exact: the dropped components of Q'y do not depend on c), solved by the pivoted rank-revealing QR as before.
        ent = get!(_QR_CACHE, (ckey, rfit, BT === nothing)) do
            @prof "fit_design" begin
                blk(kind, q) = begin
                    Gf = get!(_DESIGN_CACHE, (ckey, kind, q)) do
                        Dm0 = kind == :psi ? ops(q, 0) * Z : -(ops(tpairs[q][1], 0) * ops(tpairs[q][2], 0) * Z)
                        _design_grid(hb, Dm0, Fg)
                    end
                    Gf[midx, :]
                end
                F1 = qr!(vcat([blk(:psi, q) for q in 1:3]...))
                F2 = BT === nothing ? nothing : qr!(vcat([blk(:T, q) for q in 1:6]...))
                empty!(_DESIGN_CACHE)
                (; F1, R1 = F1.R, F2, R2 = F2 === nothing ? nothing : F2.R)
            end
        end
        length(_QR_CACHE) > 40 && (empty!(_QR_CACHE))
        @prof "fit_lsq" begin
            n = nz
            y1 = vcat([vec(Bpsi[q][cells...][mask]) for q in 1:3]...)
            z1 = (lmul!(ent.F1.Q', y1); y1[1:n])
            w1 = wpsi / sigma
            if BT === nothing
                qr(w1 .* ent.R1, ColumnNorm()) \ (wpsi .* z1)
            else
                y2 = vcat([vec(BT[q][cells...][mask]) for q in 1:6]...)
                z2 = (lmul!(ent.F2.Q', y2); y2[1:n])
                w2 = wT / sigma^2
                qr(vcat(w1 .* ent.R1, w2 .* ent.R2), ColumnNorm()) \ vcat(wpsi .* z1, wT .* z2)
            end
        end
    else
        @prof "fit_design" for (kind, q) in comps
            Dm = kind == :psi ? ops(q, 0) * Z ./ sigma : -(ops(tpairs[q][1], 0) * ops(tpairs[q][2], 0) * Z) ./ sigma^2
            w = kind == :psi ? wpsi : wT
            Gl = Matrix{Float64}(undef, npt, nz)
            for k in 1:nz
                V = _evalcoef(_tensor(hb, view(Dm, :, k)), Fg[1], Fg[2], Fg[3])
                Gl[:, k] = V[mask] .* w
            end
            push!(blocks, Gl)
            push!(data, vec((kind == :psi ? Bpsi[q] : BT[q])[cells...][mask]) .* w)
        end
        A = vcat(blocks...); y = vcat(data...)
        DEBUG_FIT[] === nothing || (DEBUG_FIT[] = (A, y))
        @prof "fit_lsq" _lsq(A, y)
    end
    q = Z * c
    # evaluate on the fine grid
    PROF_t = time_ns()
    uf = ntuple(d -> [(((fstart[d] + i + 0.5) / 2 - cstart[d]) - cen[d]) / s for i in 0:fn[d]-1], 3)
    Ff = ntuple(d -> phimat(uf[d], D + 1), 3)
    rr = [sqrt(uf[1][i]^2 + uf[2][j]^2 + uf[3][k]^2) for i in 1:fn[1], j in 1:fn[2], k in 1:fn[3]]
    wb = [r <= r1 ? 1.0 : r >= r2 ? 0.0 : cos(π / 2 * (r - r1) / (r2 - r1))^2 for r in rr]
    psiH = [_evalcoef(_tensor(hb, hb.Dx * q ./ sigma), Ff...) , _evalcoef(_tensor(hb, hb.Dy * q ./ sigma), Ff...), _evalcoef(_tensor(hb, hb.Dz * q ./ sigma), Ff...)]
    TH = BT === nothing ? nothing : [_evalcoef(_tensor(hb, -(ops(tpairs[qq][1], 0) * ops(tpairs[qq][2], 0) * q) ./ sigma^2), Ff...) for qq in 1:6]
    PROF["fit_evalfine"] = get(PROF, "fit_evalfine", 0.0) + (time_ns() - PROF_t) * 1e-9; PROF_t = time_ns()
    # data interpolation (order 4) of the footprint arrays for the outer cells
    fpl = DLevel(0, ntuple(d -> cstart[d], 3), fpn, zeros(fpn...)); fl = DLevel(0, fstart, fn, zeros(fn...))
    W = interp_mats(fl, fpl, 4)
    psiI = [apply3(W, B) for B in Bpsi0]; TI = BT0 === nothing ? nothing : [apply3(W, B) for B in BT0]
    if af != 0.0
        for d in 1:3; psiH[d] = psiH[d] .- af * hc .* reshape([(((fstart[d] + i + 0.5) / 2 - cstart[d]) - cen[d]) for i in 0:fn[d]-1], ntuple(k -> k == d ? fn[d] : 1, 3)); end
        TH === nothing || for q in 1:3; TH[q] = TH[q] .+ af; end
    end
    PROF["fit_interp"] = get(PROF, "fit_interp", 0.0) + (time_ns() - PROF_t) * 1e-9
    psi = [_blend(wb, psiH[j], psiI[j]) for j in 1:3]
    T = BT === nothing ? nothing : [_blend(wb, TH[j], TI[j]) for j in 1:6]
    return psi, T
end

"""
Nested solution, domain-decomposition form with a HARMONIC outside field (P1d):

    psi_l   = iso_l(delta_l) + H_l,   H_l = Fit_harm[ psi_{l-1} - iso_{l-1}(delta_{l-1} 1_fp) + Q_c ] - Q_f       (1_fp = footprint of the level-l patch on level l-1)
    T_l     likewise (the same harmonic Phi gives psi = grad Phi and T = -grad grad Phi);  psi2_l = iso_l(S_l w) + H2_l  with S_l from the FULL T_l, w an edge taper.

iso = zero-padded spectral solve on physically identical padded domains; Q = field of the uniform neutralising background that the k=0 removal adds
(a = scale * mean(source over the padded domain) / 3, Q = a (x - x0), NOT harmonic: it must be removed before and restored after the harmonic fit, else the tide
is off by ~3 % per level).  Fit_harm = `harmfit_eval`.  Measured alternatives (report P1c.1): the literal correction form I[psi]+iso(delta - I[delta]) gives 1-C ~ 1e-2
in the shells above 0.5 coarse Nyquist; Legendre polynomials instead of the harmonic fit: smooth part 3-8 % off.
"""
function deep_root(r::DLevel, L, c; filter=nothing)
    ψ, T, ψ2, S = solve_periodic(r.δ, L; filter)
    V = [ψ[c..., d] for d in 1:3]; V2 = [ψ2[c..., d] for d in 1:3]
    for d in 1:3; ψ[:, :, :, d] .-= V[d]; ψ2[:, :, :, d] .-= V2[d]; end
    return DRes(r.l, r.start, r.n, ψ, V, T, ψ2, V2, S)
end

deep_step(pr::DRes, args...; kw...) = @prof "deep_step_total" _deep_step(pr, args...; kw...)
function _deep_step(pr::DRes, plv::DLevel, lv::DLevel, L, c; pad=nothing, taper=0, hdeg=16, rfit=0.9, r1=0.7, r2=0.9, sring_max=12, padfrac=0.5, filter=nothing, filter_B0=1.0)  # iso pad = padfrac*n
    h = L / 2.0^lv.l; p = pad === nothing ? round(Int, padfrac * maximum(lv.n)) : pad
    lo = ntuple(d -> Int(lv.start[d] ÷ 2 - plv.start[d]), 3); hi = ntuple(d -> lo[d] + lv.n[d] ÷ 2, 3)
    (all(lo .>= 0) && all(hi .<= plv.n) && all(iseven.(lv.start)) && all(iseven.(lv.n))) || error("level $(lv.l): footprint outside parent or odd start/size")
    fp = ntuple(d -> lo[d]+1:hi[d], 3); fpn = ntuple(d -> lv.n[d] ÷ 2, 3); cs = ntuple(d -> lv.start[d] ÷ 2, 3)
    p2 = 2 * (p ÷ 2)
    hc = 2h
    ψc, Tc = poisson_all(plv.δ[fp...], hc; pad=p2 ÷ 2, filter)
    ψi, Ti = poisson_all(lv.δ, h; pad=p2, taper, filter)
    Bpsi, BT = @prof "host_B" (Array{Float64,3}[pr.ψ[fp..., d] .- ψc[:, :, :, d] for d in 1:3], Array{Float64,3}[pr.T[fp..., q] .- Tc[:, :, :, q] for q in 1:6])
    sring = clamp(round(Int, minimum(lv.n) / 8), 2, sring_max)
    Ndc = prod(fpn .+ p2); Ndf = prod(lv.n .+ 2p2)          # padded-domain cell counts (coarse: fp + 2 (p2/2); fine: n + 2 p2)
    ac = filter_B0 * sum(plv.δ[fp...]) / Ndc / 3; af = filter_B0 * sum(lv.δ) / Ndf / 3     # filter_B0 = B(k→0): the removed k=0 mode of the filtered source (P7a)
    EψH, ETH = @prof "harmfit1" harmfit_eval(Bpsi, BT, fpn, cs, lv.start, lv.n, hc; D=hdeg, rfit, r1, r2, ac, af)
    Ev = vcat(ETH, EψH)               # 6 T comps then 3 psi comps
    Tf = similar(Ti); ψn = similar(ψi)
    @prof "host_TfS" begin
    for q in 1:6; Tf[:, :, :, q] .= Ti[:, :, :, q] .+ Ev[q]; end
    S = Sfun(Tf)
    end
    # 2LPT: the source is tapered over `sring` fine cells at the patch edge (T_f is unreliable there and the footprint integral of S is a boundary term);
    # the coarse level is subtracted with the identically tapered (block-averaged) window
    wf, wc = @prof "host_win" (w_ = edgewin(lv.n, sring); (w_, blockavg(w_)))
    ψ2i = poisson_all(S .* wf, h; pad=p2, taper, want=:psi, scale=3 / 14)[1]
    ψ2c = poisson_all(pr.S[fp...] .* wc, hc; pad=p2 ÷ 2, want=:psi, scale=3 / 14)[1]
    B2 = @prof "host_B" Array{Float64,3}[pr.ψ2[fp..., d] .- ψ2c[:, :, :, d] for d in 1:3]
    smin = minimum(fpn) / 2; rfit2 = min(rfit, 1 - sring / (2 * smin) - 0.05)
    ac2 = (3 / 14) * sum(pr.S[fp...] .* wc) / Ndc / 3; af2 = (3 / 14) * sum(S .* wf) / Ndf / 3
    Ev2 = @prof "harmfit2" harmfit_eval(B2, nothing, fpn, cs, lv.start, lv.n, hc; D=hdeg, rfit=rfit2, r1=min(r1, rfit2 - 0.15), r2=rfit2, ac=ac2, af=af2)[1]
    ψ2n = similar(ψ2i)
    @prof "host_combine" for d in 1:3
        ψn[:, :, :, d] .= ψi[:, :, :, d] .+ Ev[6+d]
        ψ2n[:, :, :, d] .= ψ2i[:, :, :, d] .+ Ev2[d]
    end
    all(1 .<= c .<= lv.n) || error("reference cell outside level $(lv.l)")
    Vn = [ψn[c..., d] for d in 1:3]; V2n = [ψ2n[c..., d] for d in 1:3]
    for d in 1:3; ψn[:, :, :, d] .-= Vn[d]; ψ2n[:, :, :, d] .-= V2n[d]; end
    return DRes(lv.l, lv.start, lv.n, ψn, pr.V .+ Vn, Tf, ψ2n, pr.V2 .+ V2n, S)
end

"xstar: Int64 triple = lattice index of the reference cell at the FINEST level. Returns Vector{DRes}; root level must have start (0,0,0) (see read_deep)."
function solve_deep(levels::Vector{DLevel}, L, xstar; verbose=false, kw...)
    lmax = levels[end].l
    cidx(lv) = Tuple(Int((xstar[d] >> (lmax - lv.l)) - lv.start[d]) + 1 for d in 1:3)
    res = DRes[deep_root(levels[1], L, cidx(levels[1]))]
    for k in 2:length(levels)
        push!(res, deep_step(res[k-1], levels[k-1], levels[k], L, cidx(levels[k]); kw...))
        verbose && @printf("  level %2d n=%s rms(psi')=%.3e rms(psi2')=%.3e\n", levels[k].l, levels[k].n, std(res[k].ψ), std(res[k].ψ2))
    end
    return res
end

"""
    deepdisp_provider(; order=2, kw...) -> f
Stateful displacement provider for `ZoomLPT.nested_sources(m1, m2; q_ref, D, provider = f)` (P5 interface): `f(ld) -> (psi1, psi2, V1, V2)` is called once per level in
increasing order. `ld.delta` (linear delta at D=1, in MUSIC's stored layout; the root array is rolled to the true frame internally and rolled back) drives the solver;
psi1, psi2 (nx,ny,nz,3), Mpc/h at D=1, frame-relative with psi_abs = psi + V, V = level value at the cell containing `ld.q_ref`. psi2 = nothing for order 1.
kw are passed to `deep_step` (hdeg, rfit, r1, r2, padfrac, sring_max, taper).
`filter` (P7a, default nothing = unchanged) = k -> B_i(k): every solve multiplies by B_i, i.e. the provider returns the displacement of the scale-dependent growth component ψ^(i) (δ̂ B_i); use with `order=1`.
"""
function deepdisp_provider(; order=2, filter=nothing, engine=nothing, capture=nothing, kw...)
    state = Ref{Any}(nothing); lmin = Ref(0)
    return function (ld)
      with_engine(engine === nothing ? ENGINE[] : engine) do
        # P6b: the solver works in MUSIC's STORED (domain-shifted) frame, in which every nested patch is contiguous (no wrap at the periodic boundary of the true frame, which a target within
        # a few tens of h^-1Mpc of the box edge does cross at the coarse levels).  stored start = true start + shift * 2^(level - levelmin) (mod 2^level); the root is already stored-layout with start 0
        # (the box is periodic and the root solve is translation invariant), so the results need no rolling back.
        ld.first && (lmin[] = ld.level)
        nl = Int64(2)^ld.level; f = Int64(2)^(ld.level - lmin[])
        st = ld.first ? (0, 0, 0) : ntuple(d -> Int64(mod(Int64(ld.start[d]) + Int64(ld.shift[d]) * f, nl)), 3)
        lv = DLevel(ld.level, st, ld.n, Array{Float64,3}(ld.delta))
        gt = ntuple(d -> mod(Int64(floor(ld.q_ref[d] / ld.dx)), nl), 3)           # lattice cell containing q_ref (true frame)
        gs = ntuple(d -> mod(gt[d] + Int64(ld.shift[d]) * f, nl), 3)               # ... in the stored frame
        c = ntuple(d -> Int(mod(gs[d] - st[d], nl)) + 1, 3)
        if ld.first
            res = deep_root(lv, ld.boxlength, c; filter)
        else
            plv, pr = state[]
            res = deep_step(pr, plv, lv, ld.boxlength, c; filter, filter_B0=(filter === nothing ? 1.0 : Float64(filter(0.0))), kw...)
        end
        state[] = (lv, res)
        capture === nothing || capture(ld.level, lv, res)         # R7: the block-local ICs export the dense base level (default nothing: unchanged)
        return (res.ψ, order >= 2 ? res.ψ2 : nothing, copy(res.V), copy(res.V2))
      end
    end
end
include("deepdisp_ka.jl")
include("deepdisp_ooc.jl")
include("musicconv.jl")
end # module
