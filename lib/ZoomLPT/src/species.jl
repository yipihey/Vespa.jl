# Species-resolved deep-zoom ICs (docs/zoomlpt/reports/gas_smoke.md "Species-resolved ICs"; ADR-0008 P7b follow-up).
#
# ONE PANPHASIA noise field is convolved (DeepDisp.music_conv, `tabs = ...`, on the device) with the CLASS species transfers at z_start, in the N-body gauge of
# `lin_T` / `lin_theta` (sync-gauge densities; velocity divergence theta_c = -calH dd_c/dlna, theta_b = theta_b(sync, relative to the CDM) + theta_c):
#     dc, db, dm = f_c dc + f_b db      (density contrasts, positive-growing sign)
#     Gc, Gb, Gm = -theta_x             (velocity potentials: v = (c/h) psi[G],  div psi[G] = -G;  1/Mpc)
# Kernel normalisation: T_X(k) = (2 pi)^(-3/2) sqrt(2 pi^2 / k^3 * A_s (k h / k_piv)^(n_s - 1)) X(k)   [k in h/Mpc; X = the CLASS transfer normalised to R = 1], i.e. directly
# from CLASS' A_s.  This reproduces MUSIC's `tf1.bin` of the P13 delta_m route to 1e-6 (checked, scripts/species/probe_tf.jl), so the species fields share the amplitude of the
# outside table / frame (total matter) exactly: f_c dc + f_b db = dm to the interpolation error of the tables.
module Species
using ..ZoomLPT: lin_T, lin_theta
using FFTW, Statistics, Printf, LinearAlgebra
export BlockArr, block_mask_from_region, to_blockarr, bmap, brms, inv_jacobian_delta_blocks, sample_levels, sample_levels_lag, inv_jacobian_delta, SPECIES, species_amplitude, kernel_table, kernel_tables, music_file_kernel, ratio_spectrum, class_ratio, cubic_sample!, cubic_sample, KERNEL_U0, KERNEL_U1

const SPECIES = (:dc, :db, :dm, :Gc, :Gb, :Gm)
const KERNEL_U0 = -8.559330641989835           # ln k range of MUSIC's tf1.bin (Nyquist of the level-25 patches x sqrt 3 is 1.1e4 h/Mpc)
const KERNEL_U1 = 9.32860534719602

"CLASS transfer of the species `s` in {dc, db, dm, Gc, Gb, Gm} at k [h/Mpc], scale factor a (R = 1 normalisation, growing-density sign)."
function species_amplitude(lt, s::Symbol, k::Real, a::Real)
    s === :dc && return lin_T(lt, :c, k, a)
    s === :db && return lin_T(lt, :b, k, a)
    s === :dm && return lin_T(lt, :m, k, a)
    s === :Gc && return -lin_theta(lt, :c, k, a)
    s === :Gb && return -lin_theta(lt, :b, k, a)
    s === :Gm && return -lin_theta(lt, :m, k, a)
    error("species_amplitude: unknown species $s")
end
"ratio of two species transfers at (k, a), e.g. `class_ratio(lt, :db, :dc, k, a)`"
class_ratio(lt, s1::Symbol, s2::Symbol, k, a) = species_amplitude(lt, s1, k, a) / species_amplitude(lt, s2, k, a)

"""
    kernel_table(lt, s, a0; As, ns, h, kpiv = 0.05, n = 65536, u0, u1) -> (; u0, du, lt, n)

MUSIC-style convolution kernel table (uniform in ln k, ln T; the format of `DeepDisp.read_tf_table`) of the species `s`.  `A_s` normalisation (see the module header).
"""
function kernel_table(lt, s::Symbol, a0::Real; As=2.1064e-9, ns=0.96822, h=0.67742, kpiv=0.05, n::Int=65536, u0=KERNEL_U0, u1=KERNEL_U1, ref=nothing, floor_ratio::Real=1e-6)
    lnT = Vector{Float64}(undef, n)
    kmaxc = exp(minimum(lt.lnk[x][end] for x in (:c, :b, :m))) * (1 - 1e-9)            # the CLASS table ends here
    amp(k) = (2π)^-1.5 * sqrt(2π^2 / k^3 * As * (k * h / kpiv)^(ns - 1)) * species_amplitude(lt, s, k, a0)
    # ic-l29: beyond the CLASS table (k > 2.6e4 h/Mpc, levels >= 26) the species kernel continues as the species' value at the edge times the run's total-matter kernel
    # shape `ref` (= MUSIC's tf1.bin: u0, du, lt, n), i.e. the same extrapolation the prep convolution uses for delta_m; without `ref` the table must end inside CLASS' range
    Tedge = (ref !== nothing && u1 > log(kmaxc)) ? amp(kmaxc) : NaN
    function refT(k)
        u = (log(k) - ref.u0) / ref.du; u <= 0 && return exp(ref.lt[1]); u >= ref.n - 1 && return exp(ref.lt[ref.n]); i0 = floor(Int, u); t = u - i0
        return exp((1 - t) * ref.lt[i0+1] + t * ref.lt[i0+2])
    end
    for i in 1:n
        k = exp(u0 + (u1 - u0) * (i - 1) / (n - 1))
        T = (ref !== nothing && k > kmaxc) ? Tedge * refT(k) / refT(kmaxc) : amp(k)
        # the baryon velocity potential changes sign at k ~ 2e4 h/Mpc (|G_b| / G_c < 1e-6 there): the log-interpolated table keeps it positive and negligible (`floor_ratio` x |T|)
        isfinite(T) && T <= 0 && s in (:Gb, :Gc, :Gm, :db) && (T = floor_ratio * abs(T))
        (isfinite(T) && T > 0) || error("kernel_table($s): non-positive kernel T = $T at k = $k h/Mpc (the log-interpolated table needs a sign-definite species)")
        lnT[i] = log(T)
    end
    return (; u0=Float64(u0), du=(u1 - u0) / (n - 1), lt=lnT, n)
end

# natural cubic spline (GSL gsl_interp_cspline) of y(x): second derivatives by the tridiagonal system, evaluation as gsl_spline_eval
function _natural_spline(x::Vector{Float64}, y::Vector{Float64})
    n = length(x); c = zeros(n); b = zeros(n); d = zeros(n)
    if n > 2
        h = diff(x); m = n - 2
        diag = [2 * (h[i] + h[i+1]) for i in 1:m]; off = h[2:m]; rhs = [3 * ((y[i+2] - y[i+1]) / h[i+1] - (y[i+1] - y[i]) / h[i]) for i in 1:m]
        # Thomas algorithm (symmetric tridiagonal: sub = super = h[2:m])
        cp = zeros(m); dp = zeros(m); cp[1] = (m > 1 ? off[1] : 0.0) / diag[1]; dp[1] = rhs[1] / diag[1]
        for i in 2:m
            den = diag[i] - off[i-1] * cp[i-1]; cp[i] = i < m ? off[i] / den : 0.0; dp[i] = (rhs[i] - off[i-1] * dp[i-1]) / den
        end
        z = zeros(m); z[m] = dp[m]; for i in m-1:-1:1; z[i] = dp[i] - cp[i] * z[i+1]; end
        c[2:n-1] .= z
    end
    for i in 1:n-1
        h = x[i+1] - x[i]; b[i] = (y[i+1] - y[i]) / h - h * (c[i+1] + 2c[i]) / 3; d[i] = (c[i+1] - c[i]) / (3h)
    end
    return (; x, y, b, c, d)
end
function _spl_eval(s, xv::Float64)
    i = clamp(searchsortedlast(s.x, xv), 1, length(s.x) - 1); dx = xv - s.x[i]
    return s.y[i] + dx * (s.b[i] + dx * (s.c[i] + dx * s.d[i]))
end

"""
    music_file_kernel(file, which; Omega_m, Omega_b, n, u0, u1, As, ns, h, kpiv) -> (; u0, du, lt, n)

The convolution kernel MUSIC2's `camb_file` plugin evaluates for the total-matter transfer types, as a log-lin kernel table of the `kernel_table` format: `which = :delta_matter` (file column 7) or
`:theta_matter` (columns 11, 12: ((Om - Ob) Tv_c + Ob Tv_b) / Om, as transfer_camb.cc read_table), interpolated exactly as MUSIC does (GSL natural cubic spline of log10 T vs log10 k on the file knots,
constant below the first knot, log-log linear extrapolation from the last two knots above the last one) times sqrt(pnorm) k^(ns/2) (transfer_function.hh TransferFunction_k::compute),
pnorm = As (h/kpiv)^(ns-1) / (4 pi) ([cosmology] normalisation = A_s).
"""
function music_file_kernel(file::AbstractString, which::Symbol; Omega_m=0.3099, Omega_b=0.048891054, n::Int=1 << 20, u0, u1, As=2.1064e-9, ns=0.96822, h=0.67742, kpiv=0.05)
    rows = [parse.(Float64, split(l)) for l in eachline(file) if !isempty(strip(l)) && !occursin('#', l)]
    lk = [log10(r[1]) for r in rows]
    T = which === :delta_matter ? [r[7] for r in rows] : which === :theta_matter ? [((Omega_m - Omega_b) * r[11] + Omega_b * r[12]) / Omega_m for r in rows] : error("music_file_kernel: $which")
    ly = log10.(T); sp = _natural_spline(lk, ly); N = length(lk)
    Tk(k) = (l = log10(k); l < lk[1] ? 10.0^ly[1] : l > lk[N] ? 10.0^((ly[N] - ly[N-1]) / (lk[N] - lk[N-1]) * (l - lk[N]) + ly[N]) : 10.0^_spl_eval(sp, l))
    sqrtpnorm = sqrt(As * (h / kpiv)^(ns - 1) / (4π))
    lnT = [(k = exp(u0 + (u1 - u0) * (i - 1) / (n - 1)); log(sqrtpnorm * k^(ns / 2) * Tk(k))) for i in 1:n]
    return (; u0=Float64(u0), du=(u1 - u0) / (n - 1), lt=lnT, n)
end
kernel_tables(lt, a0; names=SPECIES, kw...) = Dict(s => kernel_table(lt, s, a0; kw...) for s in names)

"""
    ratio_spectrum(a, b; dx, nbins = 20, kmin_cells = 4, kmax_frac = 0.5) -> (; k, ratio, cnt)

Mode-matched estimate of the transfer ratio b(k)/a(k) of two fields made from the SAME noise: sum Re(B A*) / sum |A|^2 per |k| shell of the Hann-windowed cubes (k = 2 pi |n| / (N dx),
shells log-spaced between `kmin_cells` fundamentals and `kmax_frac` x Nyquist).  `expect(k)` = the CLASS ratio: `expected` is its |A|^2-weighted average over each shell, the exact comparator of `ratio` (removes the shell-width bias where the ratio varies steeply within a bin).  Exact (up to the shell width of the ratio) for a periodic box, ~1 % for a nested patch interior.
"""
function ratio_spectrum(a::AbstractArray{<:Real,3}, b::AbstractArray{<:Real,3}; dx::Real, nbins::Int=20, kmin_cells::Real=4, kmax_frac::Real=0.5, expect=nothing)
    n = size(a); size(b) == n || error("ratio_spectrum: size mismatch")
    hann(m) = [sin(π * (i - 0.5) / m)^2 for i in 1:m]
    w = hann(n[1]) .* reshape(hann(n[2]), 1, :) .* reshape(hann(n[3]), 1, 1, :)
    A = rfft(Float64.(a) .* w); B = rfft(Float64.(b) .* w)
    kf = 2π / (maximum(n) * dx); knyq = π / dx
    edges = exp.(range(log(kmin_cells * kf), log(kmax_frac * knyq); length=nbins + 1))
    num = zeros(nbins); den = zeros(nbins); cnt = zeros(Int, nbins); ksum = zeros(nbins); pred = zeros(nbins)
    fx(i, N) = i - 1 > N ÷ 2 ? i - 1 - N : i - 1
    for k3 in 1:n[3], k2 in 1:n[2], k1 in 1:size(A, 1)
        kk = 2π / dx * sqrt((fx(k1, n[1]) / n[1])^2 + (fx(k2, n[2]) / n[2])^2 + (fx(k3, n[3]) / n[3])^2)
        (kk >= edges[1] && kk < edges[end]) || continue
        j = clamp(searchsortedlast(edges, kk), 1, nbins)
        wgt = (k1 == 1 || (iseven(n[1]) && k1 == size(A, 1))) ? 1.0 : 2.0          # r2c half spectrum
        num[j] += wgt * real(B[k1, k2, k3] * conj(A[k1, k2, k3])); den[j] += wgt * abs2(A[k1, k2, k3]); cnt[j] += 1; ksum[j] += wgt * kk
        expect === nothing || (pred[j] += wgt * abs2(A[k1, k2, k3]) * expect(kk))
    end

    kc = [sqrt(edges[j] * edges[j+1]) for j in 1:nbins]
    return (; k=kc, ratio=[den[j] > 0 ? num[j] / den[j] : NaN for j in 1:nbins], cnt, expected=[den[j] > 0 ? pred[j] / den[j] : NaN for j in 1:nbins])
end

# ---- cubic (4-point Lagrange) interpolation of a cell-centred field at fractional 1-based index coordinates ----------------------------------------------------------------
@inline function _lag4(t)          # weights for the nodes -1, 0, 1, 2 at fractional position t in [0, 1)
    return (-t * (t - 1) * (t - 2) / 6, (t + 1) * (t - 1) * (t - 2) / 2, -(t + 1) * t * (t - 2) / 2, (t + 1) * t * (t - 1) / 6)
end
"""
    cubic_sample(A, x, y, z) -> Float64   (x, y, z: 1-based continuous indices, cell centres at the integers; 4-point Lagrange per axis, indices clamped to the array)
`cubic_sample!(out, A, X, Y, Z)` threaded over the points.  Returns NaN outside [1, n] (the caller falls back to a coarser level).  Third-order accurate: the response at the
cell Nyquist/2 is 0.92 (linear interpolation: 0.64), which is why it is used for the per-level gas fields instead of a trilinear sample.
"""
@inline function cubic_sample(A::AbstractArray{<:Real,3}, x::Real, y::Real, z::Real)
    n1, n2, n3 = size(A)
    (x >= 2 && y >= 2 && z >= 2 && x <= n1 - 1 && y <= n2 - 1 && z <= n3 - 1) || return NaN
    i = floor(Int, x); j = floor(Int, y); k = floor(Int, z)
    wx = _lag4(x - i); wy = _lag4(y - j); wz = _lag4(z - k)
    s = 0.0
    @inbounds for c in 1:4, b in 1:4
        t = 0.0
        for a in 1:4; t += wx[a] * A[i+a-2, j+b-2, k+c-2]; end
        s += wy[b] * wz[c] * t
    end
    return s
end
function cubic_sample!(out::AbstractVector, A::AbstractArray{<:Real,3}, X, Y, Z)
    Threads.@threads for p in eachindex(out)
        @inbounds out[p] = cubic_sample(A, X[p], Y[p], Z[p])
    end
    return out
end

"""
    sample_levels(levels, lamr0, l, q; dkey = :db, vkey = :vb) -> (D, V1, V2, V3)

Per-level species gas fields: `levels[lamr0 + lv]` (lv = AMR level 0..) carries the crop of the MUSIC level lamr0 + lv with `first` (rel-target position of its first cell centre), `dx`,
`n` and the arrays `levels[..][dkey]` (n^3), `levels[..][vkey]` (n^3 x 3).  `q` = 3 vectors of the Lagrangian positions rel. target.  Each point takes the finest level <= `l` whose crop
holds it (4-point Lagrange); NaN where no level does.
"""
function sample_levels(levels, lamr0::Int, l::Int, q; dkey::Symbol=:db, vkey::Symbol=:vb)
    n = length(q[1]); D = fill(NaN, n); V = [fill(NaN, n) for _ in 1:3]
    for lv in l:-1:0
        cr = levels[lamr0+lv]
        fx = ntuple(a -> (q[a] .- cr.first[a]) ./ cr.dx .+ 1, 3)
        dl = getproperty(cr, dkey); vl = getproperty(cr, vkey)
        tD = cubic_sample!(zeros(n), dl, fx...); tV = [cubic_sample!(zeros(n), view(vl, :, :, :, a), fx...) for a in 1:3]
        for p in 1:n
            if isnan(D[p]) && isfinite(tD[p]); D[p] = tD[p]; for a in 1:3; V[a][p] = tV[a][p]; end; end
        end
    end
    return D, V[1], V[2], V[3]
end

"""
    inv_jacobian_delta(psi, dx) -> Array{Float32,3}

Zel'dovich Eulerian density contrast 1/det(I + d psi/dq) - 1 of a displacement crop `psi` (n1 x n2 x n3 x 3, cell size `dx`), 4th-order central differences (the 2 outermost cells copy
their neighbour).  At first order 1/J - 1 = delta_L = -div psi; the second-order part is what makes the Eulerian gas density equal the displaced-particle (CDM) one at the peaks.
"""
function inv_jacobian_delta(psi::AbstractArray{<:Real,4}, dx::Real)
    n = size(psi)[1:3]; out = zeros(Float32, n)
    c = (1 / 12, -2 / 3, 0.0, 2 / 3, -1 / 12)
    Threads.@threads for k in 3:n[3]-2                       # ic-l29: allocation-free (the 3x3 Jacobian in scalars, explicit determinant): was zeros(3,3) + det per cell (GC-bound)
        @inbounds for j in 3:n[2]-2, i in 3:n[1]-2
            J11 = 0.0; J12 = 0.0; J13 = 0.0; J21 = 0.0; J22 = 0.0; J23 = 0.0; J31 = 0.0; J32 = 0.0; J33 = 0.0
            for (t, w) in enumerate(c)
                w == 0.0 && continue
                o = t - 3
                J11 += w * psi[i+o, j, k, 1]; J12 += w * psi[i, j+o, k, 1]; J13 += w * psi[i, j, k+o, 1]
                J21 += w * psi[i+o, j, k, 2]; J22 += w * psi[i, j+o, k, 2]; J23 += w * psi[i, j, k+o, 2]
                J31 += w * psi[i+o, j, k, 3]; J32 += w * psi[i, j+o, k, 3]; J33 += w * psi[i, j, k+o, 3]
            end
            idx = 1 / dx
            a11 = J11 * idx + 1; a12 = J12 * idx; a13 = J13 * idx; a21 = J21 * idx; a22 = J22 * idx + 1; a23 = J23 * idx; a31 = J31 * idx; a32 = J32 * idx; a33 = J33 * idx + 1
            dt = a11 * (a22 * a33 - a23 * a32) - a12 * (a21 * a33 - a23 * a31) + a13 * (a21 * a32 - a22 * a31)
            out[i, j, k] = Float32(1 / dt - 1)
        end
    end
    for k in 1:n[3], j in 1:n[2], i in 1:n[1]
        (i <= 2 || j <= 2 || k <= 2 || i > n[1] - 2 || j > n[2] - 2 || k > n[3] - 2) || continue
        out[i, j, k] = out[clamp(i, 3, n[1] - 2), clamp(j, 3, n[2] - 2), clamp(k, 3, n[3] - 2)]
    end
    return out
end

"""
    sample_levels_lag(levels, lamr0, l, x; skey, dkey, vkey, niter = 4) -> (D, V1, V2, V3)

Eulerian values at the positions `x` (3 vectors, rel. to the species' frame centre) from the Lagrangian crops: the Lagrangian point q solves  x = q + s(q)  (fixed-point iteration on the
displacement crop `levels[..][skey]`, n^3 x 3), then D = `levels[..][dkey]`(q) (the Zel'dovich 1/J - 1 of `inv_jacobian_delta`) and V = `levels[..][vkey]`(q) (the velocity stays with the
element).  Finest level <= `l` whose crop holds q (and x), else the coarser ones; NaN where none.  This removes the O(psi'/R) mismatch of sampling a Lagrangian field at Eulerian
positions: at a 3 sigma peak the displacement is 0.1-0.2 of the core scale already at z = 200.
"""
function sample_levels_lag(levels, lamr0::Int, l::Int, x; skey::Symbol=:sb, dkey::Symbol=:rb, vkey::Symbol=:vb, niter::Int=4, q0=(0.0, 0.0, 0.0))
    n = length(x[1]); D = fill(NaN, n); V = [fill(NaN, n) for _ in 1:3]
    for lv in l:-1:0
        cr = levels[lamr0+lv]; sl = getproperty(cr, skey)
        q = [x[a] .- q0[a] for a in 1:3]; ok = trues(n)             # q0 = the baryon offset d_b: start the fixed point where the block-sparse crops live
        for it in 1:niter
            fx = ntuple(a -> (q[a] .- cr.first[a]) ./ cr.dx .+ 1, 3)
            for a in 1:3
                sa = cubic_sample!(zeros(n), view(sl, :, :, :, a), fx...)
                for p in 1:n; isfinite(sa[p]) ? (q[a][p] = x[a][p] - sa[p]) : (ok[p] = false); end
            end
        end
        fx = ntuple(a -> (q[a] .- cr.first[a]) ./ cr.dx .+ 1, 3)
        dl = getproperty(cr, dkey); vl = getproperty(cr, vkey)
        tD = cubic_sample!(zeros(n), dl, fx...); tV = [cubic_sample!(zeros(n), view(vl, :, :, :, a), fx...) for a in 1:3]
        for p in 1:n
            if ok[p] && isnan(D[p]) && isfinite(tD[p]); D[p] = tD[p]; for a in 1:3; V[a][p] = tV[a][p]; end; end
        end
    end
    return D, V[1], V[2], V[3]
end


# ---- block-sparse crops (ic-l29): mask levels keep only the cubes of B^3 cells that overlap the mask tier region (+ the baryon-shifted copy, + a pad) ------------------------------------
"""
    BlockArr{T,N}

A virtual dense array of size `sz` (N = 3 or 4; the 4th dimension, size 3, is stored whole) of which only the B^3 blocks listed in `grid` exist; elements of missing blocks read as NaN,
which is exactly the "not covered by this level" convention of `cubic_sample` / `sample_levels(_lag)` (the finer level's NaN falls back to the coarser level).  getindex only, no setindex.
"""
struct BlockArr{T,N} <: AbstractArray{T,N}
    sz::NTuple{N,Int}
    B::Int
    grid::Array{Union{Nothing,Array{T,N}},3}
end
Base.size(A::BlockArr) = A.sz
Base.IndexStyle(::Type{<:BlockArr}) = IndexCartesian()
@inline function Base.getindex(A::BlockArr{T,3}, i::Int, j::Int, k::Int) where {T}
    B = A.B; b = A.grid[(i - 1) ÷ B + 1, (j - 1) ÷ B + 1, (k - 1) ÷ B + 1]
    b === nothing && return T(NaN)
    return @inbounds b[(i - 1) % B + 1, (j - 1) % B + 1, (k - 1) % B + 1]
end
@inline function Base.getindex(A::BlockArr{T,4}, i::Int, j::Int, k::Int, c::Int) where {T}
    B = A.B; b = A.grid[(i - 1) ÷ B + 1, (j - 1) ÷ B + 1, (k - 1) ÷ B + 1]
    b === nothing && return T(NaN)
    return @inbounds b[(i - 1) % B + 1, (j - 1) % B + 1, (k - 1) % B + 1, c]
end
"number of stored cells (x components)"
nstored(A::BlockArr) = sum(b === nothing ? 0 : length(b) for b in A.grid)
"rms over the stored FINITE cells (padding beyond the array and the Jacobian cells without a full stencil are NaN)"
brms(A::BlockArr) = (s = 0.0; n = 0; for b in A.grid; b === nothing && continue; for x in b; isfinite(x) && (s += Float64(x)^2; n += 1); end; end; sqrt(s / max(n, 1)))
"copy of the stored blocks of a dense array `A` (n1 x n2 x n3 [x 3]); `keep[bi,bj,bk]` selects the blocks; edge blocks are zero-padded beyond the array"
function to_blockarr(A::AbstractArray{T,N}, B::Int, keep::AbstractArray{Bool,3}) where {T,N}
    sz = size(A); nb = cld.(sz[1:3], B); size(keep) == nb || error("to_blockarr: keep $(size(keep)) != $nb")
    grid = Array{Union{Nothing,Array{T,N}},3}(nothing, nb...)
    todo = findall(keep)                                              # ic-l29: threaded over the stored blocks (the serial copy was ~100 s at L28)
    Threads.@threads for t in eachindex(todo)
        bi, bj, bk = Tuple(todo[t])
        r = ntuple(a -> ((a == 1 ? bi : a == 2 ? bj : bk) - 1) * B + 1:min(sz[a], (a == 1 ? bi : a == 2 ? bj : bk) * B), 3)
        blk = fill(T(NaN), B, B, B, (N == 4 ? (sz[4],) : ())...)
        N == 4 ? (blk[1:length(r[1]), 1:length(r[2]), 1:length(r[3]), :] .= view(A, r..., :)) : (blk[1:length(r[1]), 1:length(r[2]), 1:length(r[3])] .= view(A, r...))
        grid[bi, bj, bk] = blk
    end
    return BlockArr{T,N}(sz, B, grid)
end
"new BlockArr with `f` applied to every stored block (f: block -> block of the same size / eltype)"
function bmap(f, A::BlockArr{T,N}) where {T,N}
    out = Array{Union{Nothing,Array{T,N}},3}(nothing, size(A.grid)...)
    todo = findall(b -> b !== nothing, A.grid)
    Threads.@threads for t in eachindex(todo)                  # threaded over the stored blocks (f is pure)
        I = todo[t]; out[I] = f(A.grid[I])
    end
    return BlockArr{T,N}(A.sz, A.B, out)
end
"""
    block_mask_from_region(inside, lo, first_cell, n, B, ratio, pad_cells) -> Array{Bool,3}

Blocks (edge B fine cells) of a crop of n cells whose first cell has global fine index `first_cell` that overlap the coarse-cell set `inside` (array with global coarse index of its
[1,1,1] = `lo`, `ratio` = fine cells per coarse cell), dilated by `pad_cells` fine cells.
"""
function block_mask_from_region(inside::AbstractArray{Bool,3}, lo, first_cell, n, B::Int, ratio::Int, pad_cells::Int)
    nb = cld.(n, B); keep = falses(nb...); pc = cld(pad_cells, ratio)
    for I in findall(inside)
        g = ntuple(a -> (lo[a] + I[a] - 1) * ratio, 3)                  # global fine index of the coarse cell's first fine cell
        lo_b = ntuple(a -> max(1, cld(g[a] - pad_cells - first_cell[a] + 1 + 0, B)) , 3)
        hi_b = ntuple(a -> min(nb[a], fld(g[a] + ratio - 1 + pad_cells - first_cell[a], B) + 1), 3)
        all(a -> lo_b[a] <= hi_b[a], 1:3) || continue
        keep[lo_b[1]:hi_b[1], lo_b[2]:hi_b[2], lo_b[3]:hi_b[3]] .= true
    end
    return keep
end
"""
    inv_jacobian_delta_blocks(psi::BlockArr{T,4}, dx) -> BlockArr{Float32,3}

`inv_jacobian_delta` per stored block of the displacement (with a 3-cell halo read through the neighbours; where a neighbour block is missing the halo is NaN and the cell
near the edge of the stored set is NaN, which the padded block set keeps outside the region of interest).
"""
function inv_jacobian_delta_blocks(psi::BlockArr{T,4}, dx::Real) where {T}
    B = psi.B; h = 3; nb = size(psi.grid); out = Array{Union{Nothing,Array{Float32,3}},3}(nothing, nb...)
    todo = findall(b -> b !== nothing, psi.grid)
    Threads.@threads for t in eachindex(todo)                  # threaded over all stored blocks (was: over block layers bk only)
        bi, bj, bk = Tuple(todo[t])
        begin
            buf = Array{Float32,4}(undef, B + 2h, B + 2h, B + 2h, 3)
            for c in 1:3, k in 1:B+2h, j in 1:B+2h, i in 1:B+2h
                I = (bi - 1) * B + i - h; J = (bj - 1) * B + j - h; K = (bk - 1) * B + k - h
                buf[i, j, k, c] = (1 <= I <= psi.sz[1] && 1 <= J <= psi.sz[2] && 1 <= K <= psi.sz[3]) ? Float32(psi[I, J, K, c]) : Float32(NaN)
            end
            d = inv_jacobian_delta(buf, dx)
            out[bi, bj, bk] = Float32.(d[h+1:h+B, h+1:h+B, h+1:h+B])
        end
    end
    return BlockArr{Float32,3}(psi.sz[1:3], B, out)
end

end # module Species
