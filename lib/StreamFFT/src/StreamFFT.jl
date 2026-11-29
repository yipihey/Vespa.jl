# StreamFFT: 3D real/complex FFTs (and fused spectral operators) of arrays that may exceed GPU memory.
#
# Two execution paths, chosen automatically from the free device memory and an explicit budget:
#   Path A (in-core)     whole padded transform + work buffers fit in the budget: upload once, CUFFT 3D, all outputs from the resident spectrum.
#   Path B (out-of-core) data stays in (pinned) host memory; the 3D transform is   2D slab pass (dims 1,2)  ->  1D pencil pass (dim 3, with the k-space
#                        operator fused: multiply, resize, inverse dim 3)  ->  2D slab pass (inverse dims 2,1).  Chunks stream through >= 2 CUDA streams
#                        with double-buffered pinned staging.  The intermediate spectrum is held in a BLOCKED host layout (c, N2, N3, nb) in which every pencil
#                        chunk of pass 2 is one contiguous range of memory, so the "transpose" between the passes is done on the device while the slab is resident
#                        (no host transposes, no strided PCIe copies).
#   Path :cpu            FFTW reference with identical semantics (no CUDA needed).
#   Path :cpumt          the same on the CPU with the multithreaded slab/pencil FFT of cpu_mt.jl (per-thread single-threaded FFTW plans, no FFTW.jl threading).
#
# The one workhorse is `spectral_apply!`:   dest_o = crop_o( IFFT_{Q_o}( resize_{P->Q_o}( M_o(k) * FFT_P( embed(src) ) ) ) )   for a list of outputs o,
# which covers the zero-padded isolated Poisson solve (psi = i k/k^2, T_ab = k_a k_b/k^2), the 3/2-rule resampling and plain forward / inverse transforms.
# See `Out`, `Mult`, `rfft3`, `irfft3`, `fft3`, `ifft3`.
module StreamFFT
using FFTW, LinearAlgebra, Printf
export spectral_apply_fill!, fill_rows, mt_rfft, mt_brfft, mt_fft, mt_bfft, release!, Blocked, fft3_blocked, ifft3_blocked, is_pinned, Engine, Mult, Out, spectral_apply!, rfft3, irfft3, fft3, ifft3, estimate_bytes, choose_path, last_path, reset_stats!, report, pinned_array, kept_pairs, gpu_available

"""
    Mult(kind, a=0, b=0; coef=1.0)

k-space multiplier on the forward grid P (cell size `h`; q_i = f_i / P_i with the signed integer frequency f_i, Nyquist counted positive):
  :id    1
  :grad  coef * i (h/2pi) q_a / |q|^2        (= coef * i k_a / k^2 , the Poisson displacement; k = 0 mode -> 0)
  :tide  coef * q_a q_b / |q|^2             (= coef * k_a k_b / k^2 , the tidal tensor)
With `zeronyq` (default) the odd factors vanish on Nyquist planes of their axes (psi_a at |q_a| = 1/2, T_ab for a != b at |q_a| = 1/2 or |q_b| = 1/2): the result is then independent of
which axis is the r2c half axis and of the Hermitian completion (the standard treatment of a first derivative at Nyquist).
The forward transform is normalised by 1/prod(P) in every case (so :id with P == Q reproduces the input).
"""
struct Mult
    kind::Symbol; a::Int; b::Int; coef::Float64; zeronyq::Bool; win::Float64
end
Mult(kind::Symbol, a::Int, b::Int, coef::Float64, zeronyq::Bool) = Mult(kind, a, b, coef, zeronyq, 0.0)
"`win` (keyword, P13a): additionally multiply by the spherical top-hat window W(k win), k = 2 pi |q| / h physical (win = 0: none).  Supported on Path A and the CPU path only."
Mult(kind::Symbol=:id, a::Int=0, b::Int=0; coef::Real=1.0, zeronyq::Bool=true, win::Real=0.0) = Mult(kind, a, b, Float64(coef), zeronyq, Float64(win))

"""
    Out(dest; mult=Mult(), Q=nothing, off=(0,0,0))

One requested output: `dest` is a host real (or complex, for c2c) array of size m; the result is the crop `[off+1 : off+m]` (per axis) of the inverse transform on the grid
`Q` (default: the forward grid P) of the multiplied, possibly resized spectrum.  Resizing (Q != P) zero-pads / truncates the spectrum, dropping the Nyquist plane of the smaller grid
(the 3/2-rule convention of DeepDisp.S_dealiased).
"""
struct Out{A<:AbstractArray}
    dest::A; mult::Mult; Q::Union{Nothing,NTuple{3,Int}}; off::NTuple{3,Int}
end
Out(dest; mult::Mult=Mult(), Q=nothing, off=(0, 0, 0)) = Out{typeof(dest)}(dest, mult, Q === nothing ? nothing : NTuple{3,Int}(Q), NTuple{3,Int}(off))

"""
    Engine(T=Float32; budget, host_budget, path=:auto, nslots=2, chunk=0, prune=true, threads=Threads.nthreads())

`T` = device FFT precision (Float32 -> complex64, Float64 -> complex128).  `budget` = device bytes StreamFFT may use (default: 90 % of the free device memory, capped by
`JULIA_CUDA_HARD_MEMORY_LIMIT` if set); `host_budget` = host bytes for intermediates (default 60 % of free host RAM).  `path` in (:auto, :A, :B, :cpu).
`chunk` = forced pencil-block width / slab thickness (0 = from the budget).  `prune` = skip zero planes of padded input / unneeded output planes.
"""
mutable struct Engine{T<:AbstractFloat}
    budget::Int; host_budget::Int; path::Symbol; nslots::Int; chunk::Int; prune::Bool; threads::Int; verbose::Bool
    stats::Dict{String,Float64}; last::Symbol; backend::Any; pool::Dict{Any,Any}
    group::Int                    # IC-fast 5: at most this many outputs per Path B output group (0: as many as the host budget admits)
end
const GPU_BACKEND = Ref{Any}(nothing)      # set by StreamFFTCUDAExt.__init__
gpu_available() = GPU_BACKEND[] !== nothing && GPU_BACKEND[].functional()

function Engine(::Type{T}=Float32; budget=nothing, host_budget=nothing, path::Symbol=:auto, nslots::Int=3, chunk::Int=0, prune::Bool=true,
                threads::Int=Threads.nthreads(), verbose::Bool=false, group::Int=0) where {T<:AbstractFloat}
    gpu = gpu_available()
    b = budget === nothing ? (gpu ? GPU_BACKEND[].default_budget() : 0) : Int(budget)
    hb = host_budget === nothing ? floor(Int, 0.6 * Sys.free_memory()) : Int(host_budget)
    path in (:auto, :A, :B, :cpu, :cpumt) || error("path must be :auto, :A, :B, :cpu or :cpumt")
    (!gpu && !(path in (:cpu, :cpumt))) && (path = :cpu)
    return Engine{T}(b, hb, path, nslots, chunk, prune, threads, verbose, Dict{String,Float64}(), :none, gpu ? GPU_BACKEND[] : nothing, Dict{Any,Any}(), group)
end
Engine(T::Type, budget; kw...) = Engine(T; budget, kw...)
last_path(e::Engine) = e.last
"Drop the engine's cached pinned host buffers (they are otherwise kept and reused by every call)."
release!(e::Engine) = (empty!(e.pool); GC.gc(); e)
reset_stats!(e::Engine) = (empty!(e.stats); e)
addstat!(e::Engine, k, v) = (e.stats[k] = get(e.stats, k, 0.0) + v)
function report(e::Engine; io=stdout)
    for k in sort!(collect(keys(e.stats))); @printf(io, "  %-28s %12.4f\n", k, e.stats[k]); end
end

"""
    kept_pairs(P, Q, half)

Index-range pairs (source in the P spectrum, destination in the Q spectrum) along one axis for the spectral resize P -> Q (identity if P == Q); `half` = r2c half axis.
"""
function kept_pairs(P::Int, Q::Int, half::Bool)
    if P == Q
        return half ? [(1:P÷2+1, 1:P÷2+1)] : [(1:P, 1:P)]
    end
    K = (min(P, Q) - 1) ÷ 2
    half && return [(1:K+1, 1:K+1)]
    return K == 0 ? [(1:1, 1:1)] : [(1:K+1, 1:K+1), (P-K+1:P, Q-K+1:Q)]
end

"signed frequency / P (cycles per sample), Nyquist positive, matching DeepDisp's k tables"
qtab(P::Int, half::Bool) = half ? [i / P for i in 0:P÷2] : [(i <= P ÷ 2 ? i : i - P) / P for i in 0:P-1]

@inline function mulfac(::Type{T}, kind::Int, a::Int, b::Int, coef::T, q1::T, q2::T, q3::T, zn::Bool=false) where {T}
    kind == 0 && return complex(coef)
    rho = q1 * q1 + q2 * q2 + q3 * q3
    inv = ifelse(rho == 0, zero(T), one(T) / rho)
    qa = a == 1 ? q1 : a == 2 ? q2 : q3
    if kind == 1                          # gradient: coef = scale*h/2pi folded in by the caller
        zn && abs(qa) == T(0.5) && return complex(zero(T))
        return complex(zero(T), coef * qa * inv)
    else
        qb = b == 1 ? q1 : b == 2 ? q2 : q3
        zn && a != b && (abs(qa) == T(0.5) || abs(qb) == T(0.5)) && return complex(zero(T))
        return complex(coef * qa * qb * inv)
    end
end

"spherical top-hat window W(x) = 3 (sin x - x cos x) / x^3 at x = 2 pi |q| win / h (series for small x); q in cycles/sample"
@inline function tophat(::Type{T}, win::T, h::T, q1::T, q2::T, q3::T) where {T}
    win == 0 && return one(T)
    x = T(2π) * sqrt(q1 * q1 + q2 * q2 + q3 * q3) * win / h
    x < T(0.05) && return one(T) - x * x / 10
    return 3 * (sin(x) - x * cos(x)) / (x * x * x)
end
multcode(m::Mult) = m.kind === :id ? 0 : m.kind === :grad ? 1 : m.kind === :tide ? 2 : error("unknown Mult kind $(m.kind)")
"multiplier coefficient incl. the 1/prod(P) forward normalisation and h/2pi for the gradient"
multcoef(m::Mult, P, h) = (m.kind === :id ? 1.0 : m.kind === :grad ? m.coef * h / (2π) : m.coef) / prod(P)

# ------------------------------------------------------------------------------------------ memory model
"""
    estimate_bytes(eng, P, n, nout; Q=P, m=n, real=true) -> NamedTuple

Estimated device bytes for Path A, device bytes per slot and host bytes for Path B (spectrum + one output), for a forward grid P, input size n, `nout` outputs.
"""
function estimate_bytes(::Type{T}, P, n, nout; Q=P, m=n, real::Bool=true, prune::Bool=true) where {T}
    V = prod(Int128.(max.(P, Q))); s = sizeof(T)
    devA = Int(round(4.5 * V * s)) + 2 * prod(Int128.(n)) * s
    P1h = real ? P[1] ÷ 2 + 1 : P[1]
    hostH = Int(P1h * P[2] * (prune ? n[3] : P[3])) * 2s
    hostO = Int((Q[1] ÷ 2 + 1) * Q[2] * (prune ? m[3] : Q[3])) * 2s
    return (; devA, hostH, hostO, host_one_out = hostH + hostO)
end
estimate_bytes(e::Engine{T}, args...; kw...) where {T} = estimate_bytes(T, args...; prune=e.prune, kw...)

function choose_path(e::Engine{T}, P, n, nout; Q=P, m=n, real=true) where {T}
    e.path != :auto && return e.path
    est = estimate_bytes(e, P, n, nout; Q, m, real)
    return est.devA <= e.budget ? :A : :B
end

"threaded elementwise copy with conversion, flat vectors"
function copyconv!(dst::AbstractArray, src::AbstractArray; threads::Int=Threads.nthreads())
    n = length(dst); @assert length(src) == n
    if threads <= 1 || n < 1 << 18
        @inbounds for i in 1:n; dst[i] = src[i]; end
        return dst
    end
    nt = min(threads, Threads.nthreads()); chunk = cld(n, nt * 4); nch = cld(n, chunk)
    Threads.@threads for ic in 1:nch
        lo = (ic - 1) * chunk + 1; hi = min(n, ic * chunk)
        @inbounds @simd for i in lo:hi; dst[i] = src[i]; end
    end
    return dst
end

"Allocate a host array whose pages are page-locked when CUDA is available (fast, truly asynchronous PCIe transfers)."
function pinned_array(::Type{T}, dims...) where {T}
    a = Array{T}(undef, dims...)
    gpu_available() && GPU_BACKEND[].pin(a)
    return a
end
"Is the host array page-locked by StreamFFT (then it is DMA'd directly, without staging)?"
is_pinned(a::AbstractArray) = gpu_available() && GPU_BACKEND[].is_pinned(a)

# ------------------------------------------------------------------------------------------ public entry
"""
    spectral_apply!(eng, src, outs; P=size(src), off=(0,0,0), h=1.0, filter=nothing, kmul=nothing)

`src` (host array, real or complex of size n) is zero-embedded in the forward grid `P` at offset `off`, transformed, and every `Out` is produced (see `Out`).
`filter` = optional k -> B(|k|) (physical k = 2 pi |q| / h) applied to the spectrum (host-evaluated per chunk) before the multipliers.
`kmul` (IC-fast 4, Path B only, Q = P): a DEVICE callback `kmul(io, y, x, i0, c)` that REPLACES the multiplier of output `io`: `x` is the forward spectrum
of the pencil block (c, P2, P3) whose dim-1 rows are the global half-axis indices i0+1 .. i0+c (rows > P1h are padding), `y` (same shape) receives the
spectrum to be inverted UNNORMALISED (the callback carries any 1/prod(P)); it runs on the block's CUDA stream (task-local: KernelAbstractions launches
inside it are ordered with the copies).  The user's own kernels make the out-of-core result use exactly the in-core multiplier arithmetic.
"""
function spectral_apply!(e::Engine{T}, src::AbstractArray{<:Union{Real,Complex},3}, outs::AbstractVector; P=size(src), off=(0, 0, 0), h::Real=1.0, filter=nothing, kmul=nothing) where {T}
    P = NTuple{3,Int}(P); off = NTuple{3,Int}(off); n = size(src)
    all(off .>= 0) && all(off .+ n .<= P) || error("StreamFFT: input of size $n at offset $off does not fit in the forward grid $P")
    for o in outs
        Q = o.Q === nothing ? P : o.Q
        all(o.off .>= 0) && all(o.off .+ size(o.dest) .<= Q) || error("StreamFFT: output crop $(o.off)+$(size(o.dest)) outside the inverse grid $Q")
    end
    real_in = eltype(src) <: Real
    path = choose_path(e, P, n, length(outs); Q=maximum_grid(outs, P), m=maxsize(outs), real=real_in)
    path == :B && any(o.mult.win != 0 for o in outs) && error("StreamFFT: Mult(win=...) is not supported on Path B")
    if kmul !== nothing
        path == :B || error("StreamFFT: `kmul` (device spectrum callback) needs Path B (Engine(path = :B))")
        filter === nothing || error("StreamFFT: `kmul` and `filter` are exclusive")
        all(o -> o.Q === nothing || o.Q == P, outs) || error("StreamFFT: `kmul` needs Q == P for every output")
    end
    e.last = path
    if path == :cpu || path == :cpumt
        return cpu_apply!(e, src, outs, P, off, h, filter)
    end
    est = estimate_bytes(e, P, n, length(outs); Q=maximum_grid(outs, P), m=maxsize(outs), real=real_in)
    if path == :B && est.host_one_out > e.host_budget
        error(@sprintf("StreamFFT: out-of-core transform of grid %s needs ~%.1f GB of host memory for the spectrum plus one output (%.1f GB), but the host budget is %.1f GB",
                       string(P), est.host_one_out / 2^30, (est.hostH) / 2^30, e.host_budget / 2^30))
    end
    if path == :A && est.devA > e.budget && e.path == :A
        error(@sprintf("StreamFFT: Path A forced but needs ~%.1f GB of device memory > budget %.1f GB", est.devA / 2^30, e.budget / 2^30))
    end
    kmul === nothing && return e.backend.apply!(e, path, src, outs, P, off, Float64(h), filter, est)
    return e.backend.apply_kmul!(e, src, outs, P, off, Float64(h), est, kmul)
end
"""
    spectral_apply_fill!(eng, src_fill, outs; P, c, kmul, store = nothing, Ts = T)

IC-fast 5 (the spectrum hand-off, docs/zoomlpt/reports/IC_fast5.md): Path B without an input array.  The forward spectrum of the real grid `P` (r2c half
axis = dim 1) is PRODUCED block by block on the device by `src_fill(xp, i0, c, slot)` (xp: Complex{T} (c, P2, P3), rows i0+1 .. i0+c of the half axis,
rows > P1h zero; `slot` = the stream slot 1..nslots, for per-slot work buffers), `kmul(io, y, x, i0, c)` maps it to each output's spectrum (as in
`spectral_apply!`), and every `Out` (Q == P) is inverted.  `store`: host vectors (page-locked, length >= nb c P2 P3, any complex eltype) holding the output
spectra in the unpruned blocked layout (c, P2, P3, nb), e.g. the producer's own storage when it is laid out the same way and `src_fill` reads only its block
(a block is written only after its own fill on the same stream).  Default: pooled buffers of eltype Complex{Ts}.  One output group (the producer runs once).
"""
function spectral_apply_fill!(e::Engine{T}, src_fill, outs::AbstractVector; P, c::Int, kmul, store=nothing, Ts::Type=T) where {T}
    P = NTuple{3,Int}(P)
    gpu_available() && e.path != :cpu && e.path != :cpumt || error("StreamFFT.spectral_apply_fill!: needs the CUDA Path B engine")
    all(o -> o.Q === nothing || o.Q == P, outs) || error("StreamFFT.spectral_apply_fill!: needs Q == P for every output")
    for o in outs
        all(o.off .>= 0) && all(o.off .+ size(o.dest) .<= P) || error("StreamFFT: output crop $(o.off)+$(size(o.dest)) outside the grid $P")
    end
    store === nothing || length(store) == length(outs) || error("StreamFFT.spectral_apply_fill!: one store per output")
    e.last = :B
    return e.backend.apply_fill!(e, src_fill, outs, P, c, kmul, store, Ts)
end
"rows per pencil block of Path B for a grid P with `nbuf` (c, P2, P3) Complex{T} device buffers per slot (the producer's included)"
fill_rows(e::Engine{T}, P; nbuf::Real=6) where {T} = clamp(floor(Int, e.budget / e.nslots * 0.6 / (nbuf * P[2] * P[3] * 2 * sizeof(T) * 1.15)), 1, P[1] ÷ 2 + 1)
maximum_grid(outs, P) = ntuple(d -> maximum(o.Q === nothing ? P[d] : o.Q[d] for o in outs), 3)
maxsize(outs) = ntuple(d -> maximum(size(o.dest, d) for o in outs), 3)

# ------------------------------------------------------------------------------------------ CPU reference (also the semantic definition)
function cpu_apply!(e::Engine{T}, src, outs, P, off, h, filter) where {T}
    real_in = eltype(src) <: Real
    t0 = time_ns()
    n = size(src)
    A = zeros(real_in ? T : Complex{T}, P...)
    A[off[1]+1:off[1]+n[1], off[2]+1:off[2]+n[2], off[3]+1:off[3]+n[3]] .= src
    F = real_in ? _rfft3(e, A) : _fft3(e, A)
    q = (qtab(P[1], real_in), qtab(P[2], false), qtab(P[3], false))
    if filter !== nothing
        B = [T(filter(2π * sqrt(q[1][i]^2 + q[2][j]^2 + q[3][k]^2) / h)) for i in eachindex(q[1]), j in eachindex(q[2]), k in eachindex(q[3])]
        F = F .* B
    end
    for o in outs
        Q = o.Q === nothing ? P : o.Q; m = o.mult
        coef = T(multcoef(m, P, h)); code = multcode(m)
        G = [mulfac(T, code, m.a, m.b, coef, T(q[1][i]), T(q[2][j]), T(q[3][k]), m.zeronyq) * tophat(T, T(m.win), T(h), T(q[1][i]), T(q[2][j]), T(q[3][k])) for i in eachindex(q[1]), j in eachindex(q[2]), k in eachindex(q[3])]
        Y = F .* G
        pr = (kept_pairs(P[1], Q[1], real_in), kept_pairs(P[2], Q[2], false), kept_pairs(P[3], Q[3], false))
        Z = zeros(Complex{T}, real_in ? Q[1] ÷ 2 + 1 : Q[1], Q[2], Q[3])
        for (a1, b1) in pr[1], (a2, b2) in pr[2], (a3, b3) in pr[3]
            Z[b1, b2, b3] .= Y[a1, a2, a3]
        end
        R = real_in ? _brfft3(e, Z, Q[1]) : _bfft3(e, Z)
        mm = size(o.dest)
        o.dest .= R[o.off[1]+1:o.off[1]+mm[1], o.off[2]+1:o.off[2]+mm[2], o.off[3]+1:o.off[3]+mm[3]]
    end
    addstat!(e, "cpu_total_s", (time_ns() - t0) * 1e-9)
    return nothing
end

# ------------------------------------------------------------------------------------------ blocked spectra (no host reorganisation on the hot path)
"""
    Blocked

Spectrum in the internal blocked host layout (c, N2, N3, nb): dim 1 split in `nb` blocks of `c` rows, each block contiguous.  Produced by `fft3_blocked` (c2c) and consumed
by `ifft3_blocked`; pointwise k-space work and the second transform pass read it directly, so no host transpose is needed between the forward and inverse transform.
`data` lives in the engine's pinned pool under `tag` (overwritten by the next call with the same tag).
"""
struct Blocked{T}
    data::Vector{Complex{T}}; dims::NTuple{3,Int}; c::Int; nb::Int; real::Bool
end
fft3_blocked(e::Engine, A; tag=:spec) = e.backend.fft_blocked(e, A, tag)
ifft3_blocked(e::Engine, B::Blocked, out) = e.backend.ifft_blocked(e, B, out)

# ------------------------------------------------------------------------------------------ plain transforms
"Forward real-to-complex 3D FFT (unnormalised, FFTW convention, half axis = dim 1).  Returns Array{Complex{T}} of size (n1/2+1, n2, n3)."
function rfft3(e::Engine{T}, A::AbstractArray{<:Real,3}) where {T}
    n = size(A)
    X = Array{Complex{T}}(undef, n[1] ÷ 2 + 1, n[2], n[3])
    spectral_fwd!(e, A, X, n, true)
    return X
end
function fft3(e::Engine{T}, A::AbstractArray{<:Complex,3}) where {T}
    X = Array{Complex{T}}(undef, size(A)...)
    spectral_fwd!(e, A, X, size(A), false)
    return X
end
"Inverse (c2r) with FFTW's `irfft` normalisation (divides by prod(n))."
function irfft3(e::Engine{T}, X::AbstractArray{<:Complex,3}, n1::Int) where {T}
    n = (n1, size(X, 2), size(X, 3)); out = Array{T}(undef, n...)
    spectral_inv!(e, X, out, n, true)
    return out
end
function ifft3(e::Engine{T}, X::AbstractArray{<:Complex,3}) where {T}
    out = Array{Complex{T}}(undef, size(X)...)
    spectral_inv!(e, X, out, size(X), false)
    return out
end

function spectral_fwd!(e::Engine{T}, A, X, n, real_in) where {T}
    path = choose_path(e, n, n, 1; real=real_in)
    path = (e.path == :auto && path == :B) ? :B : path
    e.last = path
    if path == :cpu || path == :cpumt
        X .= real_in ? _rfft3(e, Array{T}(A)) : _fft3(e, Array{Complex{T}}(A)); return X
    end
    e.backend.transform!(e, path, :fwd, A, X, n, real_in)
end
function spectral_inv!(e::Engine{T}, X, out, n, real_in) where {T}
    path = choose_path(e, n, n, 1; real=real_in)
    e.last = path
    if path == :cpu || path == :cpumt
        if _mt(e)
            out .= (real_in ? mt_brfft(Array{Complex{T}}(X), n[1]) : mt_bfft(Array{Complex{T}}(X))) .* (one(T) / prod(n)); return out
        end
        out .= (real_in ? irfft(Array{Complex{T}}(X), n[1], [1, 2, 3]) : ifft(Array{Complex{T}}(X))); return out
    end
    e.backend.transform!(e, path, :inv, X, out, n, real_in)
end
include("cpu_mt.jl")
_mt(e) = e.path == :cpumt
_rfft3(e, A) = _mt(e) ? mt_rfft(A) : rfft(A, [1, 2, 3])
_fft3(e, A) = _mt(e) ? mt_fft(A) : fft(A)
_brfft3(e, Z, n1) = _mt(e) ? mt_brfft(Z, n1) : brfft(Z, n1)
_bfft3(e, Z) = _mt(e) ? mt_bfft(Z) : bfft(Z)
end # module
