# deepdisp_ka.jl — IC-fast (docs/zoomlpt/reports/IC_fast.md): the DeepDisp level step (`_deep_step`, P1d) with every per-cell operation in
# KernelAbstractions kernels and the level chain resident on the device.  Included inside `module DeepDisp`.
#
# One source, two backends: `backend = KA.CPU()` with Float64 arrays is the parity oracle against the original `_deep_step` (same formulation,
# round-off only); with CUDA (CuArray, `CUDABackend()`) the fields are Float32 on the device (A6000: FP64 = 1/64 of FP32) and the FFTs are CUFFT
# Float32 as in the StreamFFT path.  Float64 is kept where it matters: the harmonic least squares (host, unchanged, from a strided subsample of
# the data), the harmonic evaluation (the separable contraction is done on the host to an (n1, n2, D+2) slab in Float64, the last axis and the
# blend are a Float64 kernel), all sums (ac, af, Float64 accumulation), and the frame V (host Float64).
#
# What the chain keeps between levels: only the CHILD FOOTPRINT block of ψ, T, ψ2, S and δ of the parent (1/8 of the child volume), so the
# device holds one level at a time; the level's own ψ (and ψ2) are copied to the host as the provider's output.
#
# Order-1 chains (the filtered growth components) skip ψ2/S entirely (nothing uses them), and the last level of an order-1 chain skips T.

using KernelAbstractions
const KA = KernelAbstractions

# ------------------------------------------------------------------------------------------------- kernels
@kernel function _embed_k!(xp, @Const(src), o1::Int, o2::Int, o3::Int, @Const(wx), @Const(wy), @Const(wz))
    i, j, k = @index(Global, NTuple)
    @inbounds xp[i+o1, j+o2, k+o3] = src[i, j, k] * (wx[i] * wy[j] * wz[k])
end

# filter table: B(k) tabulated at u = log k on a uniform grid (u0, du, nt); linear interpolation (B smooth in log k: error ~ du^2 |B''|/8 ~ 1e-10 for nt = 2^20)
@inline function _ftab(ft, u0, du, nt, k)
    u = (log(k) - u0) / du
    u <= 0 && return @inbounds Float64(ft[1])
    u >= nt - 1 && return @inbounds Float64(ft[nt])
    i0 = unsafe_trunc(Int, u); t = u - i0
    return @inbounds (1 - t) * Float64(ft[i0+1]) + t * Float64(ft[i0+2])
end
# IC-fast 3: the same table lookup without Float64 transcendentals (log k in Float64 per mode was ~70 % of the filtered chains' _kmul_k! on the A6000).
# A Float32 log only picks the node i0 (its absolute error ~1e-6 in u is a small fraction of du); the fraction is then t = log1p(k / k_i0 - 1) / du, with
# |k / k_i0 - 1| <~ 2 du ~ 6e-5, from a two-term series (third term ~1e-13), so t carries the Float32 error of k itself (6e-8 relative), not of log k.
# fk = Float32 (2, nt): row 1 the filter values, row 2 the node wave numbers exp(u0 + (i - 1) du).
@inline function _ftab32(fk, u0, du, nt, kk::Float32)
    k = sqrt(kk)
    ua = (log(k) - Float32(u0)) / Float32(du)
    ua <= 0f0 && return @inbounds fk[1, 1]
    ua >= Float32(nt - 1) && return @inbounds fk[1, nt]
    i0 = unsafe_trunc(Int, ua)
    x = @inbounds k / fk[2, i0+1] - 1f0
    t = (x - 0.5f0 * x * x) / Float32(du)
    if t >= 1f0
        i0 += 1; i0 >= nt - 1 && return @inbounds fk[1, nt]
        x = @inbounds k / fk[2, i0+1] - 1f0; t = (x - 0.5f0 * x * x) / Float32(du)
    elseif t < 0f0
        i0 -= 1; i0 < 0 && return @inbounds fk[1, 1]
        x = @inbounds k / fk[2, i0+1] - 1f0; t = (x - 0.5f0 * x * x) / Float32(du)
    end
    t = clamp(t, 0f0, 1f0)
    return @inbounds (1f0 - t) * fk[1, i0+1] + t * fk[1, i0+2]
end
const KA_F32FILT = Ref{Union{Nothing,Bool}}(nothing)     # DEEPDISP_KA_F64FILT=1: the round-2 Float64 log/interpolation lookup on the device
_f32filt() = (KA_F32FILT[] === nothing && (KA_F32FILT[] = get(ENV, "DEEPDISP_KA_F64FILT", "0") != "1"); KA_F32FILT[]::Bool)
@inline _sfreq(i, N) = (f = i - 1; f <= N ÷ 2 ? f : f - N)          # signed frequency, Nyquist counted positive
@inline _isnyq(f, N) = iseven(N) && f == N ÷ 2

# IC-fast 2: the Poisson multiplier in the FIELD precision RT (Float32 on the device: FP64 division per mode was the cost of _kmul_k! on the A6000;
# Float64 on the CPU oracle, unchanged arithmetic there).  The filter table lookup (log k) stays Float64.
@inline function _mfac(::Type{RT}, f1, f2, f3, P1, P2, P3, h, kind, a, b, coef, usef, ft, u0, du, nt, fk=nothing) where {RT}
    k1 = RT(2π) * RT(f1) / (RT(P1) * RT(h)); k2 = RT(2π) * RT(f2) / (RT(P2) * RT(h)); k3 = RT(2π) * RT(f3) / (RT(P3) * RT(h))     # (Float64: the round-1 expressions)
    kk = k1 * k1 + k2 * k2 + k3 * k3
    kk > 0 || return zero(RT)
    g = RT(coef) / (kk * (RT(P1) * RT(P2) * RT(P3)))
    if usef
        if RT === Float32 && fk !== nothing
            g *= _ftab32(fk, u0, du, nt, kk)
        else
            g *= RT(_ftab(ft, u0, du, nt, sqrt(Float64(kk))))
        end
    end
    ka = a == 1 ? k1 : a == 2 ? k2 : k3
    fa = a == 1 ? f1 : a == 2 ? f2 : f3; Pa = a == 1 ? P1 : a == 2 ? P2 : P3
    if kind == 1
        return _isnyq(fa, Pa) ? zero(RT) : g * ka
    end
    kb = b == 1 ? k1 : b == 2 ? k2 : k3
    fb = b == 1 ? f1 : b == 2 ? f2 : f3; Pb = b == 1 ? P1 : b == 2 ? P2 : P3
    return (a != b && (_isnyq(fa, Pa) || _isnyq(fb, Pb))) ? zero(RT) : g * ka * kb
end
# env switches read at RUN time (a Ref initialised from ENV at top level is frozen into the precompiled image)
const KA_F32MULT = Ref{Union{Nothing,Bool}}(nothing)     # DEEPDISP_KA_F64MULT=1: the round-1 Float64 multiplier on the device too
_f32mult() = (KA_F32MULT[] === nothing && (KA_F32MULT[] = get(ENV, "DEEPDISP_KA_F64MULT", "0") != "1"); KA_F32MULT[]::Bool)

# Y = X * M(k) / prod(P) ; kind 1 = grad_a (coef i k_a / k^2), 2 = tide_ab (coef k_a k_b / k^2); zeronyq: odd factors vanish on Nyquist planes
@kernel function _kmul_k!(Y, @Const(X), P1::Int, P2::Int, P3::Int, kind::Int, a::Int, b::Int, coef::Float64, h::Float64,
                          usef::Bool, @Const(ft), u0::Float64, du::Float64, nt::Int, lowp::Bool, @Const(fk), f32f::Bool)
    i, j, k = @index(Global, NTuple)
    f1 = i - 1; f2 = _sfreq(j, P2); f3 = _sfreq(k, P3)
    @inbounds x = X[i, j, k]
    TT = typeof(real(x))
    fac = TT(lowp ? (f32f ? _mfac(TT, f1, f2, f3, P1, P2, P3, h, kind, a, b, coef, usef, ft, u0, du, nt, fk) : _mfac(TT, f1, f2, f3, P1, P2, P3, h, kind, a, b, coef, usef, ft, u0, du, nt)) :
                 _mfac(Float64, f1, f2, f3, P1, P2, P3, h, kind, a, b, coef, usef, ft, u0, du, nt))
    @inbounds Y[i, j, k] = kind == 1 ? Complex(-imag(x) * fac, real(x) * fac) : x * fac      # i * fac * x for grad
end

@kernel function _crop_k!(dest, @Const(r), o1::Int, o2::Int, o3::Int, alpha::Float64, acc::Bool)
    i, j, k = @index(Global, NTuple)
    TT = eltype(dest)
    @inbounds v = TT(alpha) * r[i+o1, j+o2, k+o3]
    @inbounds dest[i, j, k] = acc ? dest[i, j, k] + v : v
end

# fine evaluation of the fitted harmonic field + order-4 interpolation of the footprint data, blended: dest += wb (H + af-term) + (1 - wb) I
@kernel function _fine_eval_k!(dest, @Const(A2), @Const(Fz), D1::Int, @Const(ux), @Const(uy), @Const(uz), r1::Float64, r2::Float64,
                               afs::Float64, afc::Float64, ad::Int, @Const(xc1), @Const(xc2), @Const(xc3),
                               @Const(B), @Const(lx), @Const(ly), @Const(lz), @Const(wx), @Const(wy), @Const(wz))
    i, j, k = @index(Global, NTuple)
    r = sqrt(Float64(ux[i])^2 + Float64(uy[j])^2 + Float64(uz[k])^2)
    wb = r <= r1 ? 1.0 : r >= r2 ? 0.0 : cos(π / 2 * (r - r1) / (r2 - r1))^2
    v = 0.0
    if wb > 0
        H = 0.0
        for c in 1:D1
            @inbounds H += A2[i, j, c] * Fz[k, c]
        end
        xa = ad == 1 ? xc1[i] : ad == 2 ? xc2[j] : ad == 3 ? xc3[k] : 0.0
        v += wb * (H + afs + afc * xa)
    end
    TT = eltype(dest)
    if wb < 1
        s = 0.0          # (Float64: Float32 taps tripled the chain error, 6e-7 -> 1.7e-6, in test_ka_gpu.jl)
        @inbounds bx = lx[i]; by = ly[j]; bz = lz[k]
        for c in 0:3
            @inbounds wzc = wz[c+1, k]
            for bb in 0:3
                @inbounds wyz = wy[bb+1, j] * wzc
                for aa in 0:3
                    @inbounds s += wx[aa+1, i] * wyz * Float64(B[bx+aa, by+bb, bz+c])
                end
            end
        end
        v += (1 - wb) * s
    end
    @inbounds dest[i, j, k] += TT(v)
end

# IC-fast 3: the fine evaluation without host slabs and with SEPARABLE footprint interpolation (fit_eval was ~40 % of the level step at every level):
#   the (n1, n2, D+2) slab A2 = Fx C Fy^T is formed on the device from A1 = Fx C (host, n1 x (D+1)^2, small), and the order-4 interpolation of the footprint
#   data is applied axis by axis (x: n1 x fpn2 x fpn3, y: n1 x n2 x fpn3, z in the blend kernel), 3 x 4 Float64 taps per cell instead of 64 (FP64 is 1/64 rate
#   on the A6000).  Same weights and blend; only the Float64 summation order differs (the Float32 results agree to the last bit almost everywhere).
@kernel function _slab_k!(A2, @Const(A1), @Const(Fy), D1::Int)
    i, j, c = @index(Global, NTuple)
    s = 0.0
    for b in 1:D1
        @inbounds s += A1[i, b, c] * Fy[j, b]
    end
    @inbounds A2[i, j, c] = s
end
@kernel function _sepx_k!(T1, @Const(B), @Const(lx), @Const(wx))
    i, J, K = @index(Global, NTuple)
    @inbounds bx = lx[i]
    s = 0.0
    for aa in 0:3
        @inbounds s += wx[aa+1, i] * Float64(B[bx+aa, J, K])
    end
    @inbounds T1[i, J, K] = s
end
@kernel function _sepy_k!(T2, @Const(T1), @Const(ly), @Const(wy))
    i, j, K = @index(Global, NTuple)
    @inbounds by = ly[j]
    s = 0.0
    for bb in 0:3
        @inbounds s += wy[bb+1, j] * T1[i, by+bb, K]
    end
    @inbounds T2[i, j, K] = s
end
@kernel function _fine_eval3_k!(dest, @Const(A2), @Const(Fz), D1::Int, @Const(ux), @Const(uy), @Const(uz), r1::Float64, r2::Float64,
                                afs::Float64, afc::Float64, ad::Int, @Const(xc1), @Const(xc2), @Const(xc3), @Const(T2), @Const(lz), @Const(wz))
    i, j, k = @index(Global, NTuple)
    r = sqrt(Float64(ux[i])^2 + Float64(uy[j])^2 + Float64(uz[k])^2)
    wb = r <= r1 ? 1.0 : r >= r2 ? 0.0 : cos(π / 2 * (r - r1) / (r2 - r1))^2
    v = 0.0
    if wb > 0
        H = 0.0
        for c in 1:D1
            @inbounds H += A2[i, j, c] * Fz[k, c]
        end
        xa = ad == 1 ? xc1[i] : ad == 2 ? xc2[j] : ad == 3 ? xc3[k] : 0.0
        v += wb * (H + afs + afc * xa)
    end
    TT = eltype(dest)
    if wb < 1
        @inbounds bz = lz[k]
        s = 0.0
        for c in 0:3
            @inbounds s += wz[c+1, k] * T2[i, j, bz+c]
        end
        v += (1 - wb) * s
    end
    @inbounds dest[i, j, k] += TT(v)
end
const KA_FE3 = Ref{Union{Nothing,Bool}}(nothing)     # DEEPDISP_KA_FE3=0: the round-2 evaluation (host slabs, 64-tap Float64 interpolation per cell)
const FE3_CPU = Ref(false)
_fe3() = (KA_FE3[] === nothing && (KA_FE3[] = get(ENV, "DEEPDISP_KA_FE3", "1") == "1"); KA_FE3[]::Bool)

# S = (tr T)^2 - tr T^2 (Float64 arithmetic) and the edge-windowed source Sw = S * wx wy wz
@kernel function _S_k!(S, Sw, @Const(T1), @Const(T2), @Const(T3), @Const(T4), @Const(T5), @Const(T6), @Const(wx), @Const(wy), @Const(wz))
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        t1 = Float64(T1[i, j, k]); t2 = Float64(T2[i, j, k]); t3 = Float64(T3[i, j, k]); t4 = Float64(T4[i, j, k]); t5 = Float64(T5[i, j, k]); t6 = Float64(T6[i, j, k])
        t = t1 + t2 + t3
        s = t * t - (t1 * t1 + t2 * t2 + t3 * t3 + 2 * (t4 * t4 + t5 * t5 + t6 * t6))
        TT = eltype(S)
        S[i, j, k] = TT(s); Sw[i, j, k] = TT(s * (Float64(wx[i]) * wy[j] * wz[k]))
    end
end
@kernel function _win_k!(out, @Const(A), @Const(wx), @Const(wy), @Const(wz))
    i, j, k = @index(Global, NTuple)
    @inbounds out[i, j, k] = A[i, j, k] * (wx[i] * wy[j] * wz[k])
end

_launch!(kern, be, ndr, args...) = (kern(be, 256)(args...; ndrange=ndr); nothing)
# IC-fast 4: GATHER32 = gathered blocks in the field precision (Float32 on the device; the Float64 conversion happens in the assembly, values identical); prepare17 sets it
const GATHER32 = Ref(false)
# IC-fast 2: gather the selected cells (linear indices `sel` into the n^3 grid) of a (n..., 3) field into a 3 x ne block, so only the tier cells leave the device
@kernel function _gather3_k!(out, @Const(A), @Const(sel), N::Int)
    e = @index(Global, Linear)
    @inbounds begin
        q = sel[e]
        out[1, e] = A[q]; out[2, e] = A[q+N]; out[3, e] = A[q+2N]
    end
end
"host Float64 3 x length(sel) of the field A (n..., 3) at the linear cell indices `sel` (device vector); = Float64.(Array(A))[sel, :]' exactly"
function _gather_host(w, A, sel)
    ne = length(sel); out = KA.allocate(w.backend, eltype(A), 3, ne)
    ne > 0 && _launch!(_gather3_k!, w.backend, ne, out, A, sel, prod(size(A)[1:3]))
    h = GATHER32[] ? Array(out) : Array{Float64}(Array(out)); _free!(out); return h     # (IC-fast 4: GATHER32 keeps the field precision: the same values, half the bytes)
end
_download(w, A, sel) = sel === nothing ? Array{Float64}(Array(A)) : _gather_host(w, A, sel)

# ------------------------------------------------------------------------------------------------- workspace: FFT plans + buffers per padded grid P
mutable struct KAWork
    backend::Any; T::DataType
    cache::Dict{Any,Any}           # P => (; xp, X, Y, pf, pb)
    prof::Dict{String,Float64}
end
KAWork(backend, ::Type{T}) where {T} = KAWork(backend, T, Dict{Any,Any}(), Dict{String,Float64}())
_dev(w::KAWork, A::AbstractArray) = (B = KA.allocate(w.backend, eltype(A), size(A)...); copyto!(B, A); B)
# IC-fast 3: the host conversion to the field precision threaded over the last axis (the same per-element conversion as w.T.(A); levels of 410^3-792^3 cells)
function _devT(w::KAWork, A::AbstractArray)
    eltype(A) === w.T && return _dev(w, A)
    (ndims(A) == 3 && !(w.backend isa KA.CPU) && length(A) >= 1 << 20) || return _dev(w, w.T.(A))
    return _dev(w, _tconvert(w.T, A))
end
function _tconvert(::Type{T}, A) where {T}           # (function barrier: w.T is a runtime DataType field)
    B = Array{T}(undef, size(A)); nk = size(A, 3)
    Threads.@threads for k in 1:nk
        @inbounds for j in axes(A, 2), i in axes(A, 1); B[i, j, k] = T(A[i, j, k]); end
    end
    return B
end
function _work(w::KAWork, P::NTuple{3,Int})
    haskey(w.cache, P) && return w.cache[P]
    length(w.cache) >= 2 && _ka_release!(w)          # at most two grids (coarse P/2 and fine P of one level) resident
    T = w.T; be = w.backend
    xp = KA.zeros(be, T, P...); X = KA.allocate(be, Complex{T}, P[1] ÷ 2 + 1, P[2], P[3]); Y = similar(X)
    pf = plan_rfft(xp); pb = plan_brfft(Y, P[1])
    ent = (; xp, X, Y, pf, pb); w.cache[P] = ent
    return ent
end
_free!(a) = (a === nothing || finalize(a); nothing)          # CuArray: frees now (its finalizer is unsafe_free!); Array: no-op
function _ka_release!(w::KAWork)
    for (_, e) in w.cache
        for a in values(e); a isa AbstractArray && _free!(a); end
    end
    empty!(w.cache); GC.gc(false)
    return w
end
macro kprof(w, name, ex)
    quote
        local _w = $(esc(w)); KA.synchronize(_w.backend); local t0 = time_ns(); local r = $(esc(ex)); KA.synchronize(_w.backend)
        _w.prof[$(esc(name))] = get(_w.prof, $(esc(name)), 0.0) + (time_ns() - t0) * 1e-9; r
    end
end

"filter table on the device: u = log k from the box fundamental of the smallest h to the largest |k| (sqrt(3) pi / h_min); `nothing` -> no filter"
function _filter_table(w::KAWork, filter, kmin, kmax; nt=1 << 20)
    filter === nothing && return (false, KA.zeros(w.backend, Float64, 2), 0.0, 1.0, 2, nothing, KA.zeros(w.backend, Float32, 2, 2))
    u0 = log(kmin) - 1e-6; u1 = log(kmax) + 1e-6; du = (u1 - u0) / (nt - 1)
    ft = Vector{Float64}(undef, nt); Threads.@threads for i in 1:nt; @inbounds ft[i] = Float64(filter(exp(u0 + (i - 1) * du))); end      # threaded: 2^20 filter evaluations per call were half of the dense chain's wall (profile, L9..L22)
    fk = Float32.(vcat(ft', [exp(u0 + (i - 1) * du) for i in 1:nt]'))        # IC-fast 3: the Float32 lookup (_ftab32)
    return (true, _dev(w, ft), u0, du, nt, filter, _dev(w, fk))
end
_fk(ftab) = length(ftab) >= 7 ? ftab[7] : nothing

# _iso_ka!(w, outs, src, pad, h; win = nothing, ftab)
# Zero-padded spectral solve of lap phi = src (device array, size n) on the grid P = n + 2 pad, cell size h.  `outs` = vector of (dest, kind, a, b, coef, alpha, acc):
# dest (device n-array view) = (acc ? dest : 0) + alpha * IFFT[ M_kind,a,b,coef(k) FFT(src) ].  `win` = per-axis weight vectors multiplying src (taper / edge window).
"device bytes of a resident padded solve on grid P (real buffer + two half spectra + CUFFT work area)"
_iso_bytes(T, P) = (sizeof(T) * prod(P) + 3 * 2 * sizeof(T) * (P[1] ÷ 2 + 1) * P[2] * P[3])
"device byte budget for one resident padded solve (env DEEPDISP_KA_FFT_GIB, default 24); larger grids go through the StreamFFT engine (out-of-core Path B)"
const KA_FFT_BUDGET = Ref{Float64}(parse(Float64, get(ENV, "DEEPDISP_KA_FFT_GIB", "24")) * 2^30)
# P18 fix: the initializer above runs at PRECOMPILE time, so `DEEPDISP_KA_FFT_GIB` set for a run was silently ignored (the budget baked into the cache);
# re-read it when the module is loaded.  (Found when the 8-tier level-28 layout's level-27 coarse-footprint solve, 20.96 GiB at P = 1120, stayed on the
# resident pruned path and its cuFFT plans' work areas — outside the pool — no longer fit the card: CUFFT_INTERNAL_ERROR at plan creation.)
__init__() = (KA_FFT_BUDGET[] = parse(Float64, get(ENV, "DEEPDISP_KA_FFT_GIB", "24")) * 2^30; nothing)
# IC-fast 4: the resident (pruned) solve also has to fit NEXT TO the level's fields: KA_FIELDS[] (set by ka_level!) + its buffers <= DEEPDISP_KA_DEV_GIB (28; room for the waiting chains' states and CUFFT work areas);
# otherwise the parity path (3 Q^3 complex).  Level 28's 578^3 coarse levels: 13 GB of fields + 25 GB of pruned buffers (an OOM at levelmin 10); levels
# 26/27 route exactly as in round 3 (their largest resident case, 504^3 at level 27: 9 + 16 GB).
const KA_FIELDS = Ref(0.0)
# P18 (the IC-fast "warm-up race"): the chain steps read process-global routing state (KA_FFT_BUDGET, KA_HOST_N, KA_DEVTOT, the lazily-read env switches)
# and ka_level! WRITES KA_FIELDS (the routing of the level's own solves); the P17 warm-up also flips KA_FFT_BUDGET / KA_HOST_N from its task.  Two tasks
# stepping DeepDisp chains at the same time would therefore route each other's solves (resident vs parity vs host path: different round-off, or an OOM).
# Enforced: a chain step on a task while ANOTHER live task owns the sweep is an error.  The owner passes to a new task once the old one has finished
# (the warm-up task is fetched before the main sweep); `ka_release_owner!()` hands it over explicitly.
const KA_TASK = Ref{Union{Nothing,Task}}(nothing)
const KA_TASK_LOCK = ReentrantLock()
function _ka_owner!()
    t = current_task()
    lock(KA_TASK_LOCK) do
        o = KA_TASK[]
        (o === nothing || o === t || istaskdone(o)) && (KA_TASK[] = t; return nothing)
        error("DeepDisp KA: a chain step on task $(objectid(t)) while task $(objectid(o)) (not finished) owns the sweep: concurrent DeepDisp sweeps share " *
              "process-global routing state (KA_FIELDS, KA_FFT_BUDGET, KA_HOST_N) and are not supported; finish (fetch) the other task or call DeepDisp.ka_release_owner!()")
    end
end
ka_release_owner!() = lock(() -> (KA_TASK[] = nothing; nothing), KA_TASK_LOCK)
const KA_DEVTOT = Ref{Union{Nothing,Float64}}(nothing)
_devtot() = (KA_DEVTOT[] === nothing && (KA_DEVTOT[] = parse(Float64, get(ENV, "DEEPDISP_KA_DEV_GIB", "28")) * 2^30); KA_DEVTOT[]::Float64)
# IC-fast 5 (P18's CUFFT_INTERNAL_ERROR at plan creation, level 28 with 8 tiers): cuFFT allocates its plans' work areas OUTSIDE the CUDA.jl pool (~15 GB
# for the level-27 coarse-footprint solve, P ~ 1160, resident 23.3 GiB), so a resident solve that fits the pool budgets can still exceed the card.
# The resident path is taken only if  pool bytes (solve + the level's fields) + the cuFFT work of its plans + a reserve  <= the card's memory;
# CUFFT_WORK[](T, P, n3, pruned) = the work-area bytes of the solve's plans (CUDA ext: cufftEstimateMany per plan, summed; 0 elsewhere),
# KA_CARD[]() = the card's bytes (CUDA ext: total memory), DEEPDISP_KA_CARD_RESERVE_GIB (default 4: context, the handle cache's idle work areas, slack).
const CUFFT_WORK = Ref{Any}((T, P, n3, pruned) -> 0.0)
const KA_CARD = Ref{Any}(() -> Inf)
const KA_RESERVE = Ref{Union{Nothing,Float64}}(nothing)
_card_reserve() = (KA_RESERVE[] === nothing && (KA_RESERVE[] = parse(Float64, get(ENV, "DEEPDISP_KA_CARD_RESERVE_GIB", "4")) * 2^30); KA_RESERVE[]::Float64)
"does a resident (pruned if `pruned`) solve on grid P (n3 data planes) fit the card next to the level's fields, cuFFT work areas included?"
const CARD_REROUTED = Set{Any}()
function _iso_card_ok(T, P, n3, pruned)
    wk = Float64(CUFFT_WORK[](T, P, n3, pruned)); ok = _iso_bytes(T, P) + KA_FIELDS[] + wk + _card_reserve() <= KA_CARD[]()
    if !ok && !((T, P, n3) in CARD_REROUTED)          # logged once per grid (the routes of levels 26/27 are unchanged: check the log)
        push!(CARD_REROUTED, (T, P, n3))
        @info @sprintf("DeepDisp: resident solve P = %s rerouted (pool %.1f GiB + fields %.1f GiB + cuFFT work %.1f GiB + reserve > card %.1f GiB)",
                       string(P), _iso_bytes(T, P) / 2^30, KA_FIELDS[] / 2^30, wk / 2^30, KA_CARD[]() / 2^30)
    end
    return ok
end
function _iso_ka!(w::KAWork, outs, src, pad::Int, h::Float64; win=nothing, ftab)
    be = w.backend; n = size(src); P = n .+ 2pad
    if !(be isa KA.CPU) && (_iso_bytes(w.T, P) > KA_FFT_BUDGET[] || _iso_bytes(w.T, P) + KA_FIELDS[] > _devtot() ||
                            !_iso_card_ok(w.T, P, n[3], pad > 0 && _prune()))
        _parity() && all(iseven, P) && return @kprof w "iso_par" _iso_par!(w, outs, src, pad, h; win, ftab)
        return @kprof w "iso_host" _iso_host!(w, outs, src, pad, h; win, filter=ftab[6])
    end
    pad > 0 && _prune() && (!(be isa KA.CPU) || PRUNE_CPU[]) && return _iso_pruned!(w, outs, src, pad, h; win, ftab)
    ws = _work(w, P)
    @kprof w "ka_embed" begin
        fill!(ws.xp, zero(w.T))
        wx, wy, wz = win === nothing ? (_ones(w, n[1]), _ones(w, n[2]), _ones(w, n[3])) : win
        _launch!(_embed_k!, be, n, ws.xp, src, pad, pad, pad, wx, wy, wz)
    end
    @kprof w "ka_fft" mul!(ws.X, ws.pf, ws.xp)
    usef, ft, u0, du, nt = ftab[1:5]
    for (dest, kind, a, b, coef, alpha, acc) in outs
        @kprof w "ka_kmul" _launch!(_kmul_k!, be, size(ws.X), ws.Y, ws.X, P[1], P[2], P[3], kind, a, b, Float64(coef), h, usef, ft, u0, du, nt, _f32mult(), _fk(ftab), _f32filt())
        @kprof w "ka_fft" mul!(ws.xp, ws.pb, ws.Y)
        @kprof w "ka_crop" _launch!(_crop_k!, be, n, dest, ws.xp, pad, pad, pad, Float64(alpha), acc)
    end
    return nothing
end
# ------------------------------------------------------------------------------------------------- IC-fast 3: zero-padding-pruned resident solve
# The padded source is zero outside n per axis and only the n^3 data region of each output is kept, so the 3-D R2C/C2R transforms of the P^3 grid are
# split: forward = 2-D R2C over (x, y) of the n3 data planes only, then the 1-D C2C along z of the full half spectrum; inverse = 1-D C2C along z, then the
# 2-D C2R of the n3 kept planes only.  Same multiplier and spectrum (the same DFT; round-off of a different factorisation).  L27 benchmarks (A6000, Float32):
# P = 818: R2C 75.6 -> 55.5 ms, C2R 83.7 -> 59.4 ms; P = 409: 10.0 -> 5.9, 11.0 -> 6.4 ms; P = 832: 35 -> 23, 43 -> 27 ms.
const KA_PRUNE = Ref{Union{Nothing,Bool}}(nothing)     # DEEPDISP_KA_PRUNE=0: the round-2 full 3-D transforms
_prune() = (KA_PRUNE[] === nothing && (KA_PRUNE[] = get(ENV, "DEEPDISP_KA_PRUNE", "1") == "1"); KA_PRUNE[]::Bool)
const PRUNE_CPU = Ref(false)                           # (the CPU oracle keeps the full transforms unless set: tests)
function _work_pruned(w::KAWork, P::NTuple{3,Int}, n3::Int)
    key = (:pruned, P, n3)
    haskey(w.cache, key) && return w.cache[key]
    length(w.cache) >= 2 && _ka_release!(w)
    T = w.T; be = w.backend; hP = P[1] ÷ 2 + 1
    xs = KA.zeros(be, T, P[1], P[2], n3); Xs = KA.allocate(be, Complex{T}, hP, P[2], n3)
    X = KA.allocate(be, Complex{T}, hP, P[2], P[3]); Y = similar(X)
    p2f = plan_rfft(xs, (1, 2)); p2b = plan_brfft(Xs, P[1], (1, 2)); pz = plan_fft!(X, 3); pzb = plan_bfft!(Y, 3)
    ent = (; xp=xs, X, Y, Xs, p2f, p2b, pz, pzb); w.cache[key] = ent       # (xp, X, Y: freed by _ka_release!)
    return ent
end
function _iso_pruned!(w::KAWork, outs, src, pad::Int, h::Float64; win=nothing, ftab)
    be = w.backend; n = size(src); P = n .+ 2pad; n3 = n[3]
    ws = _work_pruned(w, P, n3)
    zr = pad+1:pad+n3
    @kprof w "ka_embed" begin
        fill!(ws.xp, zero(w.T))
        wx, wy, wz = win === nothing ? (_ones(w, n[1]), _ones(w, n[2]), _ones(w, n[3])) : win
        _launch!(_embed_k!, be, n, ws.xp, src, pad, pad, 0, wx, wy, wz)
    end
    @kprof w "ka_fft" begin
        mul!(ws.Xs, ws.p2f, ws.xp)
        fill!(view(ws.X, :, :, 1:pad), zero(eltype(ws.X))); fill!(view(ws.X, :, :, pad+n3+1:P[3]), zero(eltype(ws.X)))
        copyto!(view(ws.X, :, :, zr), ws.Xs)
        ws.pz * ws.X
    end
    usef, ft, u0, du, nt = ftab[1:5]
    for (dest, kind, a, b, coef, alpha, acc) in outs
        @kprof w "ka_kmul" _launch!(_kmul_k!, be, size(ws.X), ws.Y, ws.X, P[1], P[2], P[3], kind, a, b, Float64(coef), h, usef, ft, u0, du, nt, _f32mult(), _fk(ftab), _f32filt())
        @kprof w "ka_fft" begin
            ws.pzb * ws.Y
            copyto!(ws.Xs, view(ws.Y, :, :, zr))
            mul!(ws.xp, ws.p2b, ws.Xs)
        end
        @kprof w "ka_crop" _launch!(_crop_k!, be, n, dest, ws.xp, pad, pad, 0, Float64(alpha), acc)
    end
    return nothing
end

# ------------------------------------------------------------------------------------------------- IC-fast 2: parity-decomposed padded solve on the device
# For P = 2Q per axis the P-point DFT splits into the 2^3 parity classes k = 2m + p (p in {0,1}^3): X(2m+p) = DFT_Q[ fold_p(x) ](m), fold_p(x)_r = w_P^(r.p) sum_s (-1)^(p.s) x_(r+sQ),
# and the inverse y_j = sum_p w_P^(-j.p) IDFT_Q[Y_p](j mod Q).  So the zero-padded solve on P^3 needs only Q^3 complex buffers (C2C): per class one forward FFT and
# one inverse per output, all on the device.  Same multiplier (the _kmul_k! conventions on the P grid); round-off differs from the R2C P^3 transform.
# Level 27 (n = 792, P = 1584): 2 x 4 GB complex buffers instead of the 64 GB resident R2C solve, which went out of core through the host StreamFFT engine.
@kernel function _fold_k!(Z, @Const(src), pad::Int, n1::Int, n2::Int, n3::Int, Q1::Int, Q2::Int, Q3::Int, p1::Int, p2::Int, p3::Int,
                          @Const(wx), @Const(wy), @Const(wz), @Const(t1), @Const(t2), @Const(t3))
    r1, r2, r3 = @index(Global, NTuple)                 # 1-based, r - 1 in 0..Q-1
    TT = eltype(t1)
    v = zero(TT)
    for s3 in 0:1
        j3 = r3 - 1 + s3 * Q3 - pad
        (0 <= j3 < n3) || continue
        for s2 in 0:1
            j2 = r2 - 1 + s2 * Q2 - pad
            (0 <= j2 < n2) || continue
            for s1 in 0:1
                j1 = r1 - 1 + s1 * Q1 - pad
                (0 <= j1 < n1) || continue
                x = @inbounds TT(src[j1+1, j2+1, j3+1]) * (TT(wx[j1+1]) * TT(wy[j2+1]) * TT(wz[j3+1]))
                v = isodd(p1 * s1 + p2 * s2 + p3 * s3) ? v - x : v + x
            end
        end
    end
    @inbounds c = Complex(t1[1, r1], t1[2, r1]) * Complex(t2[1, r2], t2[2, r2]) * Complex(t3[1, r3], t3[2, r3])     # w_P^(r.p), tables per axis
    @inbounds Z[r1, r2, r3] = v * c
end
@kernel function _kmulp_k!(Y, @Const(X), P1::Int, P2::Int, P3::Int, p1::Int, p2::Int, p3::Int, kind::Int, a::Int, b::Int, coef::Float64, h::Float64,
                           usef::Bool, @Const(ft), u0::Float64, du::Float64, nt::Int, lowp::Bool, @Const(fk), f32f::Bool)
    i, j, k = @index(Global, NTuple)
    f1 = _sfreq(2 * (i - 1) + p1 + 1, P1); f2 = _sfreq(2 * (j - 1) + p2 + 1, P2); f3 = _sfreq(2 * (k - 1) + p3 + 1, P3)
    @inbounds x = X[i, j, k]
    TT = typeof(real(x))
    fac = TT(lowp ? (f32f ? _mfac(TT, f1, f2, f3, P1, P2, P3, h, kind, a, b, coef, usef, ft, u0, du, nt, fk) : _mfac(TT, f1, f2, f3, P1, P2, P3, h, kind, a, b, coef, usef, ft, u0, du, nt)) :
                 _mfac(Float64, f1, f2, f3, P1, P2, P3, h, kind, a, b, coef, usef, ft, u0, du, nt))
    @inbounds Y[i, j, k] = kind == 1 ? Complex(-imag(x) * fac, real(x) * fac) : x * fac
end
@kernel function _unfold_k!(dest, @Const(Y), pad::Int, Q1::Int, Q2::Int, Q3::Int, alpha::Float64, init::Bool, @Const(t1), @Const(t2), @Const(t3))
    i, j, k = @index(Global, NTuple)                    # output cell (data region), P-grid index j_P = i - 1 + pad; t = w_P^(-j.p) tables over the data region
    a1 = i - 1 + pad; a2 = j - 1 + pad; a3 = k - 1 + pad
    TT = eltype(t1)
    @inbounds y = Y[a1 % Q1 + 1, a2 % Q2 + 1, a3 % Q3 + 1]
    @inbounds c = Complex(t1[1, i], t1[2, i]) * Complex(t2[1, j], t2[2, j]) * Complex(t3[1, k], t3[2, k])
    v = TT(alpha) * (TT(real(y)) * real(c) - TT(imag(y)) * imag(c))
    @inbounds dest[i, j, k] = init ? eltype(dest)(v) : dest[i, j, k] + eltype(dest)(v)
end
"per-axis twiddle table (2, m): cos, sin of sign * 2 pi p (j + j0) / P for j = 0..m-1 (exact cospi/sinpi, Float64)"
function _twid(w::KAWork, m, j0, p, P, sign)
    t = zeros(Float64, 2, m)
    for j in 0:m-1
        x = sign * 2 * p * (j + j0) / P; t[1, j+1] = cospi(x); t[2, j+1] = sinpi(x)
    end
    return _dev(w, t)              # Float64 tables: the fold/unfold arithmetic is Float64 (Float32 twiddles cost a factor 3 in the psi2 error)
end
"device bytes of the parity solve on grid P (two Q^3 complex buffers + the CUFFT work area ~ one buffer)"
_par_bytes(T, P) = 3 * 2 * sizeof(T) * prod(P .÷ 2)
const KA_PARITY = Ref{Union{Nothing,Bool}}(nothing)     # DEEPDISP_KA_PARITY=0: grids beyond the budget go out of core through StreamFFT (round 1)
_parity() = (KA_PARITY[] === nothing && (KA_PARITY[] = get(ENV, "DEEPDISP_KA_PARITY", "1") == "1"); KA_PARITY[]::Bool)
function _iso_par!(w::KAWork, outs, src, pad::Int, h::Float64; win=nothing, ftab)
    be = w.backend; n = size(src); P = n .+ 2pad
    all(iseven, P) || error("_iso_par!: odd padded grid $P")
    Q = P .÷ 2; TT = w.T
    _ka_release!(w)
    Z = KA.allocate(be, Complex{TT}, Q...); Y = similar(Z)
    pf = plan_fft!(Z); pb = plan_bfft!(Y)
    wx, wy, wz = win === nothing ? (_ones(w, n[1]), _ones(w, n[2]), _ones(w, n[3])) : win
    usef, ft, u0, du, nt = ftab[1:5]
    first = true
    for p3 in 0:1, p2 in 0:1, p1 in 0:1
        pp = (p1, p2, p3)
        tf = ntuple(d -> _twid(w, Q[d], 0, pp[d], P[d], -1), 3); tb = ntuple(d -> _twid(w, n[d], pad, pp[d], P[d], 1), 3)
        @kprof w "par_fold" _launch!(_fold_k!, be, Q, Z, src, pad, n..., Q..., p1, p2, p3, wx, wy, wz, tf...)
        @kprof w "par_fft" (pf * Z)
        for (dest, kind, a, b, coef, alpha, acc) in outs
            @kprof w "par_kmul" _launch!(_kmulp_k!, be, Q, Y, Z, P..., p1, p2, p3, kind, a, b, Float64(coef), h, usef, ft, u0, du, nt, _f32mult(), _fk(ftab), _f32filt())
            @kprof w "par_fft" (pb * Y)
            @kprof w "par_unfold" _launch!(_unfold_k!, be, n, dest, Y, pad, Q..., Float64(alpha), first && !acc, tb...)
        end
        foreach(_free!, tf); foreach(_free!, tb)
        first = false
    end
    _free!(Z); _free!(Y)
    return nothing
end

"the same solve through the active StreamFFT engine (`use_engine!`) with host Float64 arrays: for padded grids beyond the device budget (level 27: 1584^3)"
function _iso_host!(w::KAWork, outs, src, pad::Int, h::Float64; win=nothing, filter=nothing)
    eng = ENGINE[]; eng === nothing && error("_iso_host!: no StreamFFT engine (DeepDisp.use_engine!)")
    _ka_release!(w)
    n = size(src); P = n .+ 2pad
    sh = Array{Float64}(Array(src))
    if win !== nothing
        wh = map(v -> Array{Float64}(Array(v)), win)
        sh .*= reshape(wh[1], :, 1, 1) .* reshape(wh[2], 1, :, 1) .* reshape(wh[3], 1, 1, :)
    end
    for grp in Iterators.partition(outs, 3)                        # host outputs in groups of three (Float64 n^3 each)
        hd = [zeros(n...) for _ in grp]
        hout = [StreamFFT.Out(hd[i]; mult=(o[2] == 1 ? StreamFFT.Mult(:grad, o[3]; coef=o[5], zeronyq=true) : StreamFFT.Mult(:tide, o[3], o[4]; coef=o[5], zeronyq=true)), off=(pad, pad, pad))
                for (i, o) in enumerate(grp)]
        StreamFFT.spectral_apply!(eng, sh, hout; P, off=(pad, pad, pad), h, filter)
        for (i, (dest, kind, a, b, coef, alpha, acc)) in enumerate(grp)
            d = _devT(w, hd[i]); TT = w.T
            acc ? (dest .+= TT(alpha) .* d) : (dest .= TT(alpha) .* d)
            _free!(d)
        end
    end
    return nothing
end
const _ONES = Dict{Any,Any}()
_ones(w::KAWork, m) = get!(() -> KA.ones(w.backend, Float64, m), _ONES, (w.backend, m))

const _TPAIRS = ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))
_psi_outs(dest, coef, alpha, acc) = [(view(dest, :, :, :, d), 1, d, 0, coef, alpha, acc) for d in 1:3]
_T_outs(dest, alpha, acc) = [(view(dest, :, :, :, q), 2, _TPAIRS[q][1], _TPAIRS[q][2], 1.0, alpha, acc) for q in 1:6]

# ------------------------------------------------------------------------------------------------- harmonic fit, host part (mirrors the FASTFIT branch of `harmfit_eval`)
# IC-fast 3: the QR factorizations of the harmonic designs (1.3-1.6 s for every new footprint layout, ~18 s per level-27 sweep) can be built AHEAD on a host
# task (`prefetch_fits`) while the device runs the earlier levels; `_qr_entry` takes a finished entry, waits for a pending one, or builds it inline.
# Same arithmetic as the round-2 inline build (a private design cache per build instead of the shared _DESIGN_CACHE).
const _QR_LOCK = ReentrantLock()
const _QR_PENDING = Dict{Any,Task}()
function _qr_build(D, fpn, st, rfit, noT)
    hb = harm_basis(D + 1)
    cen = ntuple(d -> fpn[d] / 2, 3); s = minimum(fpn) / 2
    cells = ntuple(d -> collect(1:st[d]:fpn[d]), 3)
    ug = ntuple(d -> [((j - 0.5) - cen[d]) / s for j in cells[d]], 3)
    Fg = ntuple(d -> phimat(ug[d], D + 1), 3)
    mask = [sqrt(ug[1][i]^2 + ug[2][j]^2 + ug[3][k]^2) < rfit for i in eachindex(ug[1]), j in eachindex(ug[2]), k in eachindex(ug[3])]
    Z = hb.Z; ops(i) = i == 1 ? hb.Dx : i == 2 ? hb.Dy : hb.Dz
    midx = findall(vec(mask))
    blk(kind, q) = (Dm0 = kind == :psi ? ops(q) * Z : -(ops(_TPAIRS[q][1]) * ops(_TPAIRS[q][2]) * Z); _design_grid(hb, Dm0, Fg)[midx, :])
    F1 = qr!(vcat([blk(:psi, q) for q in 1:3]...))
    F2 = noT ? nothing : qr!(vcat([blk(:T, q) for q in 1:6]...))
    return (; F1, R1=F1.R, F2, R2=F2 === nothing ? nothing : F2.R)
end
function _qr_entry(D, fpn, st, rfit, noT)
    key = ((D, fpn, st), rfit, noT)
    t = lock(_QR_LOCK) do
        haskey(_QR_CACHE, key) && return _QR_CACHE[key]
        get(_QR_PENDING, key, nothing)
    end
    t isa Task && (fetch(t); t = lock(() -> _QR_CACHE[key], _QR_LOCK))
    t === nothing || return t
    ent = _qr_build(D, fpn, st, rfit, noT)
    lock(_QR_LOCK) do
        length(_QR_CACHE) > 80 && isempty(_QR_PENDING) && empty!(_QR_CACHE)
        _QR_CACHE[key] = ent
    end
    return ent
end
"""
    prefetch_fits(levels_layout; hdeg = 16, rfit = 0.9, nfit = 28, sring_max = 12, order2 = true) -> Task
Build, on ONE host task and in level order, the QR entries `ka_level!` will ask for (the ψ/T fit of every non-root level and, for order 2, the ψ2 fit).
"""
function prefetch_fits(levels_layout; hdeg=16, rfit=0.9, nfit=28, sring_max=12, order2=true)
    keys = Any[]
    for (k, (l, st_, n)) in enumerate(levels_layout)
        k == 1 && continue
        fpn = ntuple(d -> n[d] ÷ 2, 3); st = ntuple(d -> max(1, round(Int, fpn[d] / nfit)), 3)
        push!(keys, (hdeg, fpn, st, rfit, false))
        if order2
            sring = clamp(round(Int, minimum(n) / 8), 2, sring_max); smin = minimum(fpn) / 2; rfit2 = min(rfit, 1 - sring / (2 * smin) - 0.05)
            push!(keys, (hdeg, fpn, st, rfit2, true))
        end
    end
    unique!(keys)
    prev = Ref{Any}(nothing); tasks = Task[]
    lock(_QR_LOCK) do
        for kk in keys
            key = ((kk[1], kk[2], kk[3]), kk[4], kk[5])
            (haskey(_QR_CACHE, key) || haskey(_QR_PENDING, key)) && continue
            p = prev[]
            t = Threads.@spawn begin
                p === nothing || wait(p)
                ent = _qr_build(kk...)
                lock(_QR_LOCK) do; _QR_CACHE[key] = ent; delete!(_QR_PENDING, key); end
                nothing
            end
            _QR_PENDING[key] = t; prev[] = t; push!(tasks, t)
        end
    end
    return isempty(tasks) ? nothing : tasks[end]
end

"""
    _harm_coefs(Bs, BTs, fpn, hc; D, rfit, nfit, ac) -> (; q, hb, sigma, cen, s)
`Bs` (3) / `BTs` (6 or nothing) = the footprint data SUBSAMPLED on the fit grid `cells = 1:st:fpn` (Float64 host arrays); same least squares as `harmfit_eval`.
"""
function _harm_coefs(Bs, BTs, fpn, hc; D=16, rfit=0.9, nfit=28, ac=0.0)
    hb = harm_basis(D + 1)
    cen = ntuple(d -> fpn[d] / 2, 3); s = minimum(fpn) / 2; sigma = s * hc
    st = ntuple(d -> max(1, round(Int, fpn[d] / nfit)), 3)
    cells = ntuple(d -> collect(1:st[d]:fpn[d]), 3)
    ug = ntuple(d -> [((j - 0.5) - cen[d]) / s for j in cells[d]], 3)
    Fg = ntuple(d -> phimat(ug[d], D + 1), 3)
    mask = [sqrt(ug[1][i]^2 + ug[2][j]^2 + ug[3][k]^2) < rfit for i in eachindex(ug[1]), j in eachindex(ug[2]), k in eachindex(ug[3])]
    if ac != 0.0
        Bs = [Bs[d] .+ ac * hc .* reshape([(j - 0.5 - cen[d]) for j in cells[d]], ntuple(k -> k == d ? length(cells[d]) : 1, 3)) for d in 1:3]
        BTs === nothing || (BTs = copy(BTs); for q in 1:3; BTs[q] = BTs[q] .- ac; end)
    end
    Z = hb.Z; nz = size(Z, 2); ops(i) = i == 1 ? hb.Dx : i == 2 ? hb.Dy : hb.Dz
    npt = count(mask); 3 * npt >= nz || error("_harm_coefs: fit grid too small")
    wpsi = 1 / (sqrt(mean(sum(abs2, B[mask]) for B in Bs)) + 1e-300)
    wT = BTs === nothing ? 0.0 : 1 / (sqrt(mean(sum(abs2, B[mask]) for B in BTs)) + 1e-300)
    ent = _qr_entry(D, fpn, st, rfit, BTs === nothing)
    y1 = vcat([vec(Bs[q][mask]) for q in 1:3]...); z1 = (lmul!(ent.F1.Q', y1); y1[1:nz]); w1 = wpsi / sigma
    c = if BTs === nothing
        qr(w1 .* ent.R1, ColumnNorm()) \ (wpsi .* z1)
    else
        y2 = vcat([vec(BTs[q][mask]) for q in 1:6]...); z2 = (lmul!(ent.F2.Q', y2); y2[1:nz]); w2 = wT / sigma^2
        qr(vcat(w1 .* ent.R1, w2 .* ent.R2), ColumnNorm()) \ vcat(wpsi .* z1, wT .* z2)
    end
    return (; q=Z * c, hb, sigma, cen, s, cells)
end

"host: (n1, n2, D1) slab A2[i,j,c] = sum_ab Fx[i,a] Fy[j,b] C[a,b,c] of the coefficient tensor C (the separable evaluation without its last axis)"
function _slab(C::Array{Float64,3}, Fx, Fy)
    D1 = size(C, 1); n1 = size(Fx, 1); n2 = size(Fy, 1)
    A1 = reshape(Fx * reshape(C, D1, D1 * D1), n1, D1, D1)          # [i, b, c]
    A2 = Array{Float64}(undef, n1, n2, D1)
    Threads.@threads for c in 1:D1
        @views mul!(A2[:, :, c], A1[:, :, c], transpose(Fy))
    end
    return A2
end

"interpolation of `interp_mat` in banded form: (lo (1-based), w (4 x nf))"
function _band4(W)
    nf = size(W, 1); lo = zeros(Int, nf); wt = zeros(4, nf)
    for i in 1:nf
        l = findfirst(!iszero, view(W, i, :)); lo[i] = l
        for a in 0:3; l + a <= size(W, 2) && (wt[a+1, i] = W[i, l+a]); end
    end
    return lo, wt
end

"""
    _fit_eval_ka!(w, dests, B, BTk, fpn, cstart, fstart, fn, hc; comps, D, rfit, r1, r2, nfit, ac, af)
Device version of `harmfit_eval` + the `Ev` addition: `B` (fpn..., 3) and `BT` (fpn..., 6 or nothing) device footprint data; `dests[c]` (device n-arrays) get
`+= blend(H_c - af-terms, I_c)` for the components `comps` (indices into 1..9 = psi 1..3, T 1..6).
"""
function _fit_eval_ka!(w::KAWork, dpsi, dT, B, BT, fpn, cstart, fstart, fn, hc; D=16, rfit=0.9, r1=0.7, r2=0.9, nfit=28, ac=0.0, af=0.0)
    be = w.backend
    st = ntuple(d -> max(1, round(Int, fpn[d] / nfit)), 3); cells = ntuple(d -> 1:st[d]:fpn[d], 3)
    Bs, BTs = @kprof w "fit_sample" begin
        Bh = Array{Float64}(Array(B[cells..., :])); BTh = BT === nothing ? nothing : Array{Float64}(Array(BT[cells..., :]))
        ([Bh[:, :, :, d] for d in 1:3], BTh === nothing ? nothing : [BTh[:, :, :, q] for q in 1:6])
    end
    hf = @kprof w "fit_lsq" _harm_coefs(Bs, BTs, fpn, hc; D, rfit, nfit, ac)
    hb = hf.hb; q = hf.q; sigma = hf.sigma; cen = hf.cen; s = hf.s; ops(i) = i == 1 ? hb.Dx : i == 2 ? hb.Dy : hb.Dz
    @kprof w "fit_eval" begin
        uf = ntuple(d -> [(((fstart[d] + i + 0.5) / 2 - cstart[d]) - cen[d]) / s for i in 0:fn[d]-1], 3)
        xc = ntuple(d -> [(((fstart[d] + i + 0.5) / 2 - cstart[d]) - cen[d]) for i in 0:fn[d]-1], 3)
        Ff = ntuple(d -> phimat(uf[d], D + 1), 3)
        fpl = DLevel(0, ntuple(d -> cstart[d], 3), fpn, zeros(0, 0, 0)); fl = DLevel(0, fstart, fn, zeros(0, 0, 0))
        Wm = interp_mats(fl, fpl, 4); bands = map(_band4, Wm)
        dux, duy, duz = _dev(w, uf[1]), _dev(w, uf[2]), _dev(w, uf[3]); dxc = map(v -> _dev(w, v), xc); dFz = _dev(w, Ff[3])
        dl = map(b -> _dev(w, b[1]), bands); dw = map(b -> _dev(w, b[2]), bands)
        fe3 = _fe3() && (!(be isa KA.CPU) || FE3_CPU[])          # (the CPU Float64 oracle keeps the round-2 evaluation unless FE3_CPU[] is set: tests)
        if fe3
            dFy = _dev(w, Ff[2]); D1 = hb.D + 1
            A2 = KA.allocate(be, Float64, fn[1], fn[2], D1)
            T1 = KA.allocate(be, Float64, fn[1], fpn[2], fpn[3]); T2 = KA.allocate(be, Float64, fn[1], fn[2], fpn[3])
        end
        jobs = Any[]
        dpsi === nothing || for d in 1:3
            push!(jobs, (view(dpsi, :, :, :, d), ops(d) * q ./ sigma, -af * hc, d, view(B, :, :, :, d)))      # psi: H - af hc x_d
        end
        dT === nothing || for qq in 1:6
            a, b = _TPAIRS[qq]
            push!(jobs, (view(dT, :, :, :, qq), -(ops(a) * ops(b) * q) ./ sigma^2, qq <= 3 ? af : 0.0, 0, view(BT, :, :, :, qq)))   # T: H + af delta_ab
        end
        for (dst, coef, afv, ad, src) in jobs
            afs, afc = ad == 0 ? (afv, 0.0) : (0.0, afv)
            if fe3
                @kprof w "fe_slab" begin
                    C = _tensor(hb, coef); A1 = reshape(Ff[1] * reshape(C, D1, D1 * D1), fn[1], D1, D1)
                    dA1 = _dev(w, A1); _launch!(_slab_k!, be, (fn[1], fn[2], D1), A2, dA1, dFy, D1); KA.synchronize(be); _free!(dA1)
                end
                @kprof w "fe_kern" begin
                    _launch!(_sepx_k!, be, (fn[1], fpn[2], fpn[3]), T1, src, dl[1], dw[1])
                    _launch!(_sepy_k!, be, (fn[1], fn[2], fpn[3]), T2, T1, dl[2], dw[2])
                    _launch!(_fine_eval3_k!, be, fn, dst, A2, dFz, D1, dux, duy, duz, r1, r2, afs, afc, ad, dxc[1], dxc[2], dxc[3], T2, dl[3], dw[3])
                end
                KA.synchronize(be)
            else
                A2 = @kprof w "fe_slab" _dev(w, _slab(_tensor(hb, coef), Ff[1], Ff[2]))
                @kprof w "fe_kern" _launch!(_fine_eval_k!, be, fn, dst, A2, dFz, hb.D + 1, dux, duy, duz, r1, r2, afs, afc, ad, dxc[1], dxc[2], dxc[3],
                         src, dl[1], dl[2], dl[3], dw[1], dw[2], dw[3])
                KA.synchronize(be); _free!(A2)
            end
        end
        fe3 && (_free!(A2); _free!(T1); _free!(T2); _free!(dFy))
    end
    return nothing
end

# ------------------------------------------------------------------------------------------------- one level
"device state carried to the child: footprint blocks (fpn..., k) of the parent fields and the parent delta, + frame"
struct KAState
    l::Int; start::NTuple{3,Int64}; n::NTuple{3,Int}
    fpψ::Any; fpT::Any; fpψ2::Any; fpS::Any; fpδ::Any     # child footprint blocks (device) or nothing at the last level
    sumδfp::Float64                                       # Float64 sum of the parent delta over the child footprint (host, exact)
    V::Vector{Float64}; V2::Vector{Float64}
end

"copy the footprint blocks of a KAState with `mv` (Array: to the host; A -> _dev(w, A): back), freeing the source device arrays"
function _state_move(s::KAState, mv)
    f(A) = A === nothing ? nothing : (B = mv(A); _free!(A); B)
    return KAState(s.l, s.start, s.n, f(s.fpψ), f(s.fpT), f(s.fpψ2), f(s.fpS), f(s.fpδ), s.sumδfp, s.V, s.V2)
end

function _fpblocks(w, lv_n, lv_start, child, ψ, T, ψ2, S, δhost)
    child === nothing && return (nothing, nothing, nothing, nothing, nothing, 0.0)
    lo = ntuple(d -> Int(child.start[d] ÷ 2 - lv_start[d]), 3); hi = ntuple(d -> lo[d] + child.n[d] ÷ 2, 3)
    (all(lo .>= 0) && all(hi .<= lv_n) && all(iseven.(child.start)) && all(iseven.(child.n))) || error("level $(child.l): footprint outside parent or odd start/size")
    fp = ntuple(d -> lo[d]+1:hi[d], 3)
    cp(A) = A === nothing ? nothing : copy(view(A, fp..., :))
    δfp = view(δhost, fp...)
    return (cp(ψ), cp(T), cp(ψ2), cp(S), _devT(w, δfp), sum(δfp))
end

# IC-fast 4 (opt-in, DEEPDISP_KA_SMOOTHPAD=1): FFT-friendly padded grids.  The rule p = n/2 per side gives P = 2n, e.g. 818 = 2 x 409 or 1016 = 8 x 127 at the
# level-27/28 coarse levels: CUFFT's Bluestein path, ~120 s of the level-27 DeepDisp.  The padding is enlarged to the smallest P' >= P with
# P' and P'/2 7-smooth and P' - n divisible by 4 (the coarse-footprint solve uses half the padding, P'/2), for cubic levels (at most +25 %).  More zero padding: a different
# (larger) periodic image box, i.e. a change of the result within the padding rule's tolerance, not round-off (measured in IC_fast4.md §5).
const KA_SMOOTHPAD = Ref{Union{Nothing,Bool}}(nothing)
_smoothpad() = (KA_SMOOTHPAD[] === nothing && (KA_SMOOTHPAD[] = get(ENV, "DEEPDISP_KA_SMOOTHPAD", "0") == "1"); KA_SMOOTHPAD[]::Bool)
_is7smooth(x::Integer) = (x > 0 || return false; for q in (2, 3, 5, 7); while x % q == 0; x ÷= q; end; end; x == 1)
"the fine padding of a level (even; the rule's p2, or with DEEPDISP_KA_SMOOTHPAD the smallest FFT-friendly enlargement)"
function _pad2(n, p2::Int)
    (_smoothpad() && all(==(n[1]), n)) || return p2
    m = n[1]; P = m + 2p2
    for Pn in P:(P + P ÷ 4)
        (Pn - m) % 4 == 0 && _is7smooth(Pn) && _is7smooth(Pn ÷ 2) && return (Pn - m) ÷ 2
    end
    return p2
end

"""
    ka_level!(w, pr, lv, child, L, c; order, filter, ftab, last, hdeg, rfit, r1, r2, sring_max, padfrac, filter_B0) -> (state, ψ_host, ψ2_host)
One `_deep_step` on the device.  `pr` = the parent's KAState (footprint blocks), `lv` = DLevel (host Float64 delta, stored frame), `child` = the next DLevel (layout only) or nothing.
"""
function ka_level!(w::KAWork, pr::KAState, lv::DLevel, child, L, c; order=2, ftab, hdeg=16, rfit=0.9, r1=0.7, r2=0.9, sring_max=12, padfrac=0.5, filter_B0=1.0, out_psi1=true, sel=nothing, export_full=nothing)
    w.backend isa KA.CPU || _ka_owner!()
    be = w.backend; T = w.T
    h = L / 2.0^lv.l; p = round(Int, padfrac * maximum(lv.n)); p2 = _pad2(lv.n, 2 * (p ÷ 2)); hc = 2h
    fpn = ntuple(d -> lv.n[d] ÷ 2, 3); cs = ntuple(d -> lv.start[d] ÷ 2, 3)
    needT = order >= 2 || child !== nothing
    n = lv.n
    KA_FIELDS[] = ka_level_bytes(n, order, child !== nothing; T) - 6 * sizeof(T) * prod(Float64.(n))      # (the estimate without its solve buffers)
    δ = @kprof w "upload" _devT(w, lv.δ)
    sumδ = sum(lv.δ)
    # iso solves: coarse (footprint data -> B = parent - iso_c) and fine (written straight into the level fields)
    B = pr.fpψ; BT = pr.fpT
    @kprof w "iso" begin
        _iso_ka!(w, vcat(_psi_outs(B, 1.0, -1.0, true), _T_outs(BT, -1.0, true)), pr.fpδ, p2 ÷ 2, hc; ftab)
    end
    ψ = KA.allocate(be, T, n..., 3); Tf = needT ? KA.allocate(be, T, n..., 6) : nothing
    @kprof w "iso" _iso_ka!(w, vcat(_psi_outs(ψ, 1.0, 1.0, false), needT ? _T_outs(Tf, 1.0, false) : Any[]), δ, p2, h; ftab)
    Ndc = prod(fpn .+ p2); Ndf = prod(n .+ 2p2)
    ac = filter_B0 * pr.sumδfp / Ndc / 3; af = filter_B0 * sumδ / Ndf / 3
    _fit_eval_ka!(w, ψ, Tf, B, BT, fpn, cs, lv.start, n, hc; D=hdeg, rfit, r1, r2, ac, af)
    _free!(δ); _free!(B); _free!(BT)
    ψ2 = nothing; S = nothing; V2n = zeros(3)
    if order >= 2
        sring = clamp(round(Int, minimum(n) / 8), 2, sring_max)
        w1 = ntuple(d -> [sin(π / 2 * min(1.0, (min(i, n[d] - 1 - i) + 0.5) / sring))^2 for i in 0:n[d]-1], 3)
        wc1 = ntuple(d -> (v = w1[d]; [(v[2i-1] + v[2i]) / 2 for i in 1:n[d]÷2]), 3)
        dw = map(v -> _dev(w, v), w1); dwc = map(v -> _dev(w, v), wc1)
        S = KA.allocate(be, T, n..., 1); Sw = KA.allocate(be, T, n...)
        @kprof w "S" _launch!(_S_k!, be, n, view(S, :, :, :, 1), Sw, ntuple(q -> view(Tf, :, :, :, q), 6)..., dw...)
        child === nothing && (KA.synchronize(be); _free!(Tf); Tf = nothing)          # finest level: T is not needed beyond S (device memory at level 27)
        Swc = similar(pr.fpS, fpn...)
        _launch!(_win_k!, be, fpn, Swc, view(pr.fpS, :, :, :, 1), dwc...)
        sumSw = @kprof w "sums" mapreduce(Float64, +, Sw); sumSwc = mapreduce(Float64, +, Swc)
        ψ2 = KA.allocate(be, T, n..., 3)
        B2 = pr.fpψ2
        @kprof w "iso" begin
            _iso_ka!(w, _psi_outs(ψ2, 3 / 14, 1.0, false), Sw, p2, h; ftab=_NOFILT(w))
            _iso_ka!(w, _psi_outs(B2, 3 / 14, -1.0, true), Swc, p2 ÷ 2, hc; ftab=_NOFILT(w))
        end
        _free!(Sw); _free!(Swc)
        smin = minimum(fpn) / 2; rfit2 = min(rfit, 1 - sring / (2 * smin) - 0.05)
        ac2 = (3 / 14) * sumSwc / Ndc / 3; af2 = (3 / 14) * sumSw / Ndf / 3
        _fit_eval_ka!(w, ψ2, nothing, B2, nothing, fpn, cs, lv.start, n, hc; D=hdeg, rfit=rfit2, r1=min(r1, rfit2 - 0.15), r2=rfit2, ac=ac2, af=af2)
        _free!(B2)
        V2n = Float64.(Array(ψ2[c..., :]))
        for d in 1:3; view(ψ2, :, :, :, d) .-= T(V2n[d]); end
    end
    all(1 .<= c .<= n) || error("reference cell outside level $(lv.l)")
    Vn = Float64.(Array(ψ[c..., :]))
    for d in 1:3; view(ψ, :, :, :, d) .-= T(Vn[d]); end
    _free!(pr.fpS); _free!(pr.fpδ)
    export_full === nothing || export_full(lv, ψ, Tf, ψ2, pr.V .+ Vn, pr.V2 .+ V2n)        # R7 (opt-in): the block-local ICs read the dense base level in full
    blk = @kprof w "fpblocks" _fpblocks(w, n, lv.start, child, ψ, Tf, ψ2, S, lv.δ)
    ψh, ψ2h = @kprof w "download" (out_psi1 ? _download(w, ψ, sel) : nothing, ψ2 === nothing ? nothing : _download(w, ψ2, sel))
    for a in (ψ, Tf, ψ2, S); _free!(a); end
    st = KAState(lv.l, lv.start, n, blk[1:5]..., blk[6], pr.V .+ Vn, pr.V2 .+ V2n)
    KA_FIELDS[] = 0.0
    return st, ψh, ψ2h
end
const _NOFILT_C = Dict{Any,Any}()
_NOFILT(w::KAWork) = get!(() -> _filter_table(w, nothing, 1.0, 2.0), _NOFILT_C, w.backend)

# 3/2-rule spectral resize between the half spectra of N^3 (small) and M^3 (big): kept modes = |f| < N/2 on every axis (Nyquist planes of N dropped), DeepDisp.S_dealiased convention
@kernel function _resize_k!(Ybig, Xsmall, N::Int, M::Int, up::Bool, scale::Float64)
    i, j, k = @index(Global, NTuple)                 # index in the SMALL half spectrum (N/2+1, N, N)
    nyq = (i == N ÷ 2 + 1) || (j == N ÷ 2 + 1) || (k == N ÷ 2 + 1)
    mj = j <= N ÷ 2 ? j : M - (N - j); mk = k <= N ÷ 2 ? k : M - (N - k)
    TT = typeof(real(Xsmall[1]))
    if up
        nyq || (@inbounds Ybig[i, mj, mk] = Xsmall[i, j, k] * TT(scale))
    else
        @inbounds Xsmall[i, j, k] = nyq ? zero(eltype(Xsmall)) : Ybig[i, mj, mk] * TT(scale)
    end
end
@kernel function _S6_k!(S, @Const(U1), @Const(U2), @Const(U3), @Const(U4), @Const(U5), @Const(U6))
    i = @index(Global, Linear)
    @inbounds begin
        t1 = Float64(U1[i]); t2 = Float64(U2[i]); t3 = Float64(U3[i]); t4 = Float64(U4[i]); t5 = Float64(U5[i]); t6 = Float64(U6[i])
        t = t1 + t2 + t3
        S[i] = eltype(S)(t * t - (t1 * t1 + t2 * t2 + t3 * t3 + 2 * (t4 * t4 + t5 * t5 + t6 * t6)))
    end
end
"device S = (tr T)^2 - tr T^2 of a periodic N^3 tide with the 3/2 rule (exact product of band-limited fields; = S_dealiased)"
function _S_dealiased_ka(w::KAWork, T6)
    be = w.backend; TT = w.T; N = size(T6, 1); M = 3N ÷ 2
    xs = KA.allocate(be, TT, N, N, N); Xs = KA.allocate(be, Complex{TT}, N ÷ 2 + 1, N, N); pfN = plan_rfft(xs); pbN = plan_brfft(Xs, N)
    U = [KA.allocate(be, TT, M, M, M) for _ in 1:6]
    Yb = KA.zeros(be, Complex{TT}, M ÷ 2 + 1, M, M); pbM = plan_brfft(Yb, M)
    for q in 1:6
        copyto!(xs, view(T6, :, :, :, q)); mul!(Xs, pfN, xs)
        fill!(Yb, zero(Complex{TT}))
        _launch!(_resize_k!, be, size(Xs), Yb, Xs, N, M, true, 1.0 / N^3)
        mul!(U[q], pbM, Yb)
    end
    SM = KA.allocate(be, TT, M, M, M)
    _launch!(_S6_k!, be, length(SM), SM, U...)
    for u in U; _free!(u); end
    pfM = plan_rfft(SM); mul!(Yb, pfM, SM); _free!(SM)
    _launch!(_resize_k!, be, size(Xs), Yb, Xs, N, M, false, 1.0 / M^3)
    S = KA.allocate(be, TT, N, N, N, 1); mul!(view(S, :, :, :, 1), pbN, Xs)
    _free!(Yb); _free!(Xs); _free!(xs)
    return S
end

"root (periodic full box): psi, T (filtered), and for order 2 the 3/2-rule S and psi2, all on the device; then the child footprint blocks.  `host = true`: the original `deep_root` through StreamFFT."
function ka_root!(w::KAWork, r::DLevel, child, L, c; order=2, filter=nothing, ftab=nothing, host=false, sel=nothing)
    w.backend isa KA.CPU || _ka_owner!()
    if host || ftab === nothing
        sel === nothing || error("ka_root!: the host root path has no cell selection")
        return _ka_root_host!(w, r, child, L, c; order, filter)
    end
    be = w.backend; T = w.T; n = r.n; h = L / n[1]
    δ = _devT(w, r.δ)
    ψ = KA.allocate(be, T, n..., 3); Tt = KA.allocate(be, T, n..., 6)
    @kprof w "root_iso" _iso_ka!(w, vcat(_psi_outs(ψ, 1.0, 1.0, false), _T_outs(Tt, 1.0, false)), δ, 0, h; ftab)
    _free!(δ); _ka_release!(w)
    ψ2 = nothing; S = nothing; V2 = zeros(3)
    if order >= 2
        S = @kprof w "root_S32" _S_dealiased_ka(w, Tt)
        ψ2 = KA.allocate(be, T, n..., 3)
        @kprof w "root_iso" _iso_ka!(w, _psi_outs(ψ2, 3 / 14, 1.0, false), view(S, :, :, :, 1), 0, h; ftab=_NOFILT(w))
        _ka_release!(w)
        V2 = Float64.(Array(ψ2[c..., :])); for d in 1:3; view(ψ2, :, :, :, d) .-= T(V2[d]); end
    end
    V = Float64.(Array(ψ[c..., :])); for d in 1:3; view(ψ, :, :, :, d) .-= T(V[d]); end
    blk = _fpblocks(w, n, r.start, child, ψ, Tt, ψ2, S, r.δ)
    ψh = _download(w, ψ, sel); ψ2h = ψ2 === nothing ? nothing : _download(w, ψ2, sel)
    for a in (ψ, Tt, ψ2, S); _free!(a); end
    return KAState(r.l, r.start, r.n, blk[1:5]..., blk[6], V, Float64.(V2)), ψh, ψ2h
end
function _ka_root_host!(w::KAWork, r::DLevel, child, L, c; order=2, filter=nothing)
    if order >= 2
        res = deep_root(r, L, c; filter)
        ψ, T, ψ2, S, V, V2 = res.ψ, res.T, res.ψ2, reshape(res.S, size(res.S)..., 1), res.V, res.V2
    else
        h = L / size(r.δ, 1); ψ, T = poisson_all(r.δ, h; pad=0, filter)
        V = [ψ[c..., d] for d in 1:3]; for d in 1:3; ψ[:, :, :, d] .-= V[d]; end
        ψ2 = nothing; S = nothing; V2 = zeros(3)
    end
    lo = child === nothing ? nothing : ntuple(d -> Int(child.start[d] ÷ 2 - r.start[d]), 3)
    blk = if child === nothing
        (nothing, nothing, nothing, nothing, nothing, 0.0)
    else
        fp = ntuple(d -> lo[d]+1:lo[d]+child.n[d]÷2, 3)
        dv(A) = A === nothing ? nothing : _devT(w, A[fp..., :])
        (dv(ψ), dv(T), dv(ψ2), dv(S), _devT(w, r.δ[fp...]), sum(view(r.δ, fp...)))
    end
    st = KAState(r.l, r.start, r.n, blk[1:5]..., blk[6], Float64.(V), Float64.(V2))
    return st, ψ, ψ2
end

"""
    deepdisp_provider_ka(levels_layout; order = 2, filter = nothing, backend, T = Float32, kw...) -> f
Device-resident counterpart of `deepdisp_provider` (same call interface `f(ld) -> (psi1, psi2, V1, V2)` for `nested_sources` / `tiered_sources`).  `levels_layout` =
vector of (level, start_true, n) of ALL levels of the hierarchy (from the MusicFields), needed to keep only the child footprint on the device.
`order = 1` skips ψ2/S; `out_psi1 = false` (order 2) does not return ψ1 (zeros are returned) when only ψ2 is wanted.
"""
function deepdisp_provider_ka(levels_layout; order=2, filter=nothing, backend, T=Float32, work=nothing, export_level::Int=0, export_cb=nothing, kw...)
    w = work === nothing ? KAWork(backend, T) : work
    state = Ref{Any}(nothing); lmin = Ref(0); ftab = Ref{Any}(nothing)
    lays = collect(levels_layout)
    return function (ld)
        # IC-fast 3 (single pass over the levels for several chains): `:offload` moves the carried footprint state to host memory, `:reload` back, so that only
        # the chain being stepped holds device memory at the finest level
        ld === :offload && (state[] isa KAState && (state[] = _state_move(state[], Array)); return nothing)
        ld === :reload && (state[] isa KAState && (state[] = _state_move(state[], A -> _dev(w, A))); return nothing)
        ld === :release && ((state[] isa KAState && _state_move(state[], Array)); state[] = nothing; _ka_release!(w); return nothing)      # block-local handoff: the dense chain is finished, free its footprint blocks and plan buffers
        ld.first && (lmin[] = ld.level)
        nl = Int64(2)^ld.level; f = Int64(2)^(ld.level - lmin[])
        st = ld.first ? (0, 0, 0) : ntuple(d -> Int64(mod(Int64(ld.start[d]) + Int64(ld.shift[d]) * f, nl)), 3)
        il = findfirst(x -> x[1] == ld.level, lays)
        child = nothing
        if il < length(lays)
            cl, cst, cn = lays[il+1]; ncl = Int64(2)^cl; fc = Int64(2)^(cl - lmin[])
            child = DLevel(cl, ntuple(d -> Int64(mod(Int64(cst[d]) + Int64(ld.shift[d]) * fc, ncl)), 3), Tuple(cn), zeros(0, 0, 0))
        end
        lv = DLevel(ld.level, st, ld.n, ld.delta isa Array{Float64,3} ? ld.delta : Array{Float64,3}(ld.delta))     # (IC-fast 3: no copy; the chain only reads it)
        gt = ntuple(d -> mod(Int64(floor(ld.q_ref[d] / ld.dx)), nl), 3)
        gs = ntuple(d -> mod(gt[d] + Int64(ld.shift[d]) * f, nl), 3)
        c = ntuple(d -> Int(mod(gs[d] - st[d], nl)) + 1, 3)
        hostlev = ld.first ? _host_root(ld.n, order, w.backend) : _host_level(ld.n, order, child !== nothing, w.backend)      # IC-fast 4: the level's fields host-resident (deepdisp_ooc.jl)
        sel = haskey(ld, :sel) && ld.sel !== nothing ? (hostlev ? Vector{Int64}(ld.sel) : _dev(w, Vector{Int64}(ld.sel))) : nothing     # IC-fast 2: gather only these cells (3 x ne results)
        if hostlev && ld.first
            hmin = ld.boxlength / 2.0^lays[end][1]
            ftab[] = _filter_table(w, filter, 2π / ld.boxlength * 0.5, sqrt(3.0) * π / hmin * 1.01)
            s, ψh, ψ2h = ka_root_host!(w, lv, child, ld.boxlength, c; order, ftab=ftab[], sel)
            w.prof["host_levels"] = get(w.prof, "host_levels", 0.0) + 1
        elseif hostlev
            s, ψh, ψ2h = ka_level_host!(w, state[], lv, child, ld.boxlength, c; order, ftab=ftab[], filter_B0=(filter === nothing ? 1.0 : Float64(filter(0.0))), sel, kw...)
            w.prof["host_levels"] = get(w.prof, "host_levels", 0.0) + 1
        elseif ld.first
            hmin = ld.boxlength / 2.0^lays[end][1]
            ftab[] = _filter_table(w, filter, 2π / ld.boxlength * 0.5, sqrt(3.0) * π / hmin * 1.01)
            s, ψh, ψ2h = ka_root!(w, lv, child, ld.boxlength, c; order, filter, ftab=ftab[], sel)
        else
            s, ψh, ψ2h = ka_level!(w, state[], lv, child, ld.boxlength, c; order, ftab=ftab[], filter_B0=(filter === nothing ? 1.0 : Float64(filter(0.0))), sel, export_full=(export_cb !== nothing && ld.level == export_level ? export_cb : nothing), kw...)
        end
        sel isa Array || _free!(sel)
        state[] = s
        child === nothing && _ka_release!(w)
        ψout = ψh === nothing ? (haskey(ld, :sel) && ld.sel !== nothing ? zeros(3, length(ld.sel)) : zeros(ld.n..., 3)) : ψh
        return (ψout, order >= 2 ? ψ2h : nothing, copy(s.V), copy(s.V2))
    end
end

# ------------------------------------------------------------------------------------------------- prolongation of a resolved (band-limited) field to finer levels
@kernel function _interp_k!(dest, @Const(src), m::Int, @Const(lx), @Const(ly), @Const(lz), @Const(wx), @Const(wy), @Const(wz))
    i, j, k = @index(Global, NTuple)
    s = 0.0
    @inbounds bx = lx[i]; by = ly[j]; bz = lz[k]
    for c in 0:m-1
        @inbounds wzc = wz[c+1, k]
        for bb in 0:m-1
            @inbounds wyz = wy[bb+1, j] * wzc
            for aa in 0:m-1
                @inbounds s += wx[aa+1, i] * wyz * Float64(src[bx+aa, by+bb, bz+c])
            end
        end
    end
    @inbounds dest[i, j, k] = eltype(dest)(s)
end
function _bandm(W, m)
    nf = size(W, 1); lo = zeros(Int, nf); wt = zeros(m, nf)
    for i in 1:nf
        l = findfirst(!iszero, view(W, i, :)); lo[i] = l
        for a in 0:m-1; l + a <= size(W, 2) && (wt[a+1, i] = W[i, l+a]); end
    end
    return lo, wt
end
function _block_extents(cells, B)             # lattice block key -> (min corner, max corner) of the cells (cells: 3 x ne)
    ext = Dict{NTuple{3,Int},Tuple{NTuple{3,Int},NTuple{3,Int}}}()
    for e in 1:size(cells, 2)
        x, y, z = cells[1, e], cells[2, e], cells[3, e]; k = (fld(x, B), fld(y, B), fld(z, B)); o = get(ext, k, nothing)
        ext[k] = o === nothing ? ((x, y, z), (x, y, z)) : (min.(o[1], (x, y, z)), max.(o[2], (x, y, z)))
    end
    ext
end
"""
    group_blocks(cells, B) -> (gl, ext)
Threaded, stable grouping of the 3 x ne lattice cells by block key (fld(x,B), fld(y,B), fld(z,B)): `gl` = [key => cell indices (ascending)] in (z,y,x) key order, `ext` = key -> (min corner, max corner) of its cells.
Same result as the single-threaded Dict loop (1 us/cell: 20 s per 20 M cells): a bucket table over the key bounding box, per-chunk counts, a stable scatter.  Falls back to the Dict path for a very sparse key box.
"""
function group_blocks(cells::Matrix{Int64}, B::Int)
    ne = size(cells, 2)
    ne == 0 && return (Pair{NTuple{3,Int},Vector{Int}}[], Dict{NTuple{3,Int},Tuple{NTuple{3,Int},NTuple{3,Int}}}())
    nch = max(1, min(Threads.nthreads(), cld(ne, 1 << 16))); rng(ch) = (1 + div((ch - 1) * ne, nch)):div(ch * ne, nch)
    mn = fill(typemax(Int), 3, nch); mx = fill(typemin(Int), 3, nch)
    @sync for ch in 1:nch; Threads.@spawn begin
        for e in rng(ch), d in 1:3; @inbounds (b = fld(cells[d, e], B); mn[d, ch] = min(mn[d, ch], b); mx[d, ch] = max(mx[d, ch], b)); end
    end; end
    k0 = ntuple(d -> minimum(mn[d, :]), 3); dm = ntuple(d -> maximum(mx[d, :]) - k0[d] + 1, 3); nb = dm[1] * dm[2] * dm[3]
    if nb > 200_000
        key = [(fld(cells[1, e], B), fld(cells[2, e], B), fld(cells[3, e], B)) for e in 1:ne]; groups = Dict{NTuple{3,Int},Vector{Int}}()
        for (e, k) in enumerate(key); push!(get!(groups, k, Int[]), e); end
        return sort!(collect(groups); by = kv -> (kv[1][3], kv[1][2], kv[1][1])), _block_extents(cells, B)
    end
    cnt = zeros(Int, nb, nch); emn = fill(typemax(Int), 3, nb, nch); emx = fill(typemin(Int), 3, nb, nch)
    bid(e) = ((fld(cells[3, e], B) - k0[3]) * dm[2] + (fld(cells[2, e], B) - k0[2])) * dm[1] + (fld(cells[1, e], B) - k0[1]) + 1
    @sync for ch in 1:nch; Threads.@spawn begin
        for e in rng(ch)
            @inbounds begin
                b = bid(e); cnt[b, ch] += 1
                for d in 1:3; x = cells[d, e]; x < emn[d, b, ch] && (emn[d, b, ch] = x); x > emx[d, b, ch] && (emx[d, b, ch] = x); end
            end
        end
    end; end
    tot = vec(sum(cnt; dims=2)); start = zeros(Int, nb + 1); for b in 1:nb; start[b+1] = start[b] + tot[b]; end
    pos = zeros(Int, nb, nch)                          # slots of chunk ch in bucket b (chunks in order = stable)
    for b in 1:nb; o = start[b]; for ch in 1:nch; pos[b, ch] = o; o += cnt[b, ch]; end; end
    perm = Vector{Int}(undef, ne)
    @sync for ch in 1:nch; Threads.@spawn begin
        for e in rng(ch); @inbounds (b = bid(e); perm[pos[b, ch] += 1] = e); end
    end; end
    gl = Pair{NTuple{3,Int},Vector{Int}}[]; ext = Dict{NTuple{3,Int},Tuple{NTuple{3,Int},NTuple{3,Int}}}()
    for b in 1:nb
        tot[b] == 0 && continue
        i = (b - 1) % dm[1]; j = ((b - 1) ÷ dm[1]) % dm[2]; k = (b - 1) ÷ (dm[1] * dm[2]); key = (k0[1] + i, k0[2] + j, k0[3] + k)
        push!(gl, key => perm[start[b]+1:start[b+1]])
        ext[key] = (ntuple(d -> minimum(emn[d, b, :]), 3), ntuple(d -> maximum(emx[d, b, :]), 3))
    end
    (gl, ext)
end
"""
    prolong_ka(w, A, coarse::DLevel, fine::DLevel; m = 8) -> device (fine.n..., k)
Order-`m` Lagrange interpolation (`interp_mat`, one-sided at the patch edges) of the device field `A` (coarse.n..., k) to the fine cell centres.
For a field resolved on the coarse grid (the outside run's exp(-(k/k_c)^6) field beyond the level where it is resolved) this replaces the nested solve.
"""
function prolong_ka(w::KAWork, A, coarse::DLevel, fine::DLevel; m::Int=8)
    Wm = interp_mats(fine, coarse, m); bands = map(W -> _bandm(W, m), Wm)
    dl = map(b -> _dev(w, b[1]), bands); dw = map(b -> _dev(w, b[2]), bands)
    out = KA.allocate(w.backend, w.T, fine.n..., size(A, 4))
    for q in 1:size(A, 4)
        _launch!(_interp_k!, w.backend, fine.n, view(out, :, :, :, q), view(A, :, :, :, q), m, dl..., dw...)
    end
    KA.synchronize(w.backend)
    return out
end

"""
    prolong_chain_window(w, A0, bands, lcut, L, rng; m = 8) -> device (length.(rng)..., k)
The composition of the order-`m` prolongations lcut -> lcut+1 -> ... -> L (`bands[l]` = `_bandm` bands of `interp_mats(level l, level l-1)`) of the device field `A0` (level lcut, n.., k), evaluated on the index window `rng`
(three UnitRanges, level-L cell indices) ONLY: every level needs just the band support of the next one (about m/2 cells beyond a halved window), so a block of the finest level costs a block, not the full level.  Same
interpolation weights as `prolong_ka` applied level by level; each row of W is a partition of unity (constants pass unchanged), so the frame subtraction telescopes: psi'_L = comp_L(x) - comp_L(c_L).
"""
function prolong_chain_window(w::KAWork, A0, bands::AbstractDict, lcut::Int, L::Int, rng; m::Int=8)
    nl = L - lcut; R = Vector{NTuple{3,UnitRange{Int}}}(undef, nl + 1); R[nl + 1] = (rng[1], rng[2], rng[3])
    for l in L:-1:lcut+1
        bl = bands[l]; r = R[l - lcut + 1]
        R[l - lcut] = ntuple(d -> (mn = minimum(view(bl[d][1], r[d])); mn:(maximum(view(bl[d][1], r[d])) + m - 1)), 3)
    end
    A = copy(view(A0, R[1][1], R[1][2], R[1][3], :))
    for l in lcut+1:L
        r = R[l - lcut + 1]; rs = R[l - lcut]; bl = bands[l]
        dl = ntuple(d -> _dev(w, Int.(view(bl[d][1], r[d]) .- first(rs[d]) .+ 1)), 3); dw = ntuple(d -> _dev(w, bl[d][2][:, r[d]]), 3)
        out = KA.allocate(w.backend, w.T, length.(r)..., size(A, 4))
        for q in 1:size(A, 4); _launch!(_interp_k!, w.backend, length.(r), view(out, :, :, :, q), view(A, :, :, :, q), m, dl..., dw...); end
        KA.synchronize(w.backend); _free!(A); A = out
    end
    return A
end

const PROLONG_PROF = Ref(get(ENV, "DEEPDISP_PROLONG_PROF", "1") == "1")
"""
    prolong_provider(inner, lcut, levels_layout; backend, T = Float32, m = 8) -> f
Provider for a hierarchy whose fields are RESOLVED at level `lcut` (the filtered outside run): levels <= lcut come from `inner` (a DeepDisp provider); every finer level
is the order-`m` interpolation of the previous one (frame-relative ψ' = I[ψ'_parent] - I[ψ'_parent](c), V = V_parent + I[ψ'_parent](c)), same call interface.
`levels_layout` = (level, start_true, n) of all levels (the inside layout above lcut).
"""
function prolong_provider(inner, lcut::Int, levels_layout; backend, T=Float32, m::Int=8)
    w = KAWork(backend, T); lays = collect(levels_layout); lmin = Ref(0)
    lvs = Dict{Int,Any}(); bands = Dict{Int,Any}()                  # per level: DLevel and the interpolation bands of level -> level-1 (block-wise path)
    cur = Ref{Any}(nothing)                    # (DLevel layout (stored frame), device ψ (n,3), device ψ2 or nothing, V, V2)
    return function (ld)
        ld.first && (lmin[] = ld.level)
        nl = Int64(2)^ld.level; f = Int64(2)^(ld.level - lmin[])
        st = ld.first ? (0, 0, 0) : ntuple(d -> Int64(mod(Int64(ld.start[d]) + Int64(ld.shift[d]) * f, nl)), 3)
        lv = DLevel(ld.level, st, ld.n, zeros(0, 0, 0))
        sel = haskey(ld, :sel) && ld.sel !== nothing ? ld.sel : nothing                 # tiered_sources_geo asks for 3 x ne gathered blocks (ld.sel); the prolongation needs the full level at lcut
        selg(A) = A === nothing ? nothing : (M = reshape(A, :, size(A, ndims(A))); permutedims(M[sel, :]))
        if ld.level < lcut || (ld.level == lcut && sel === nothing)
            r = inner(ld)
            if ld.level == lcut
                cur[] = (lv, _devT(w, r[1]), r[2] === nothing ? nothing : _devT(w, r[2]), Float64.(r[3]), Float64.(r[4]))
            end
            return r
        elseif ld.level == lcut                                                              # selection requested: full fields for the prolongation, gathered blocks returned
            rf = inner(merge(ld, (; sel=nothing)))
            cur[] = (lv, _devT(w, rf[1]), rf[2] === nothing ? nothing : _devT(w, rf[2]), Float64.(rf[3]), Float64.(rf[4]))
            return (selg(rf[1]), selg(rf[2]), rf[3], rf[4])
        end
        if sel !== nothing && cur[] !== nothing                                   # selected cells of a level above lcut: block-wise composition from the lcut field (no full fine levels)
            lvs[ld.level] = lv; plv0, pψ0, pψ20, V0, V20 = cur[]; lvs[lcut] = plv0
            haskey(lvs, ld.level - 1) || error("prolong_provider: levels must come in order")
            bands[ld.level] = map(W -> _bandm(W, m), interp_mats(lv, lvs[ld.level - 1], m))
            gt = ntuple(d -> mod(Int64(floor(ld.q_ref[d] / ld.dx)), nl), 3); gs = ntuple(d -> mod(gt[d] + Int64(ld.shift[d]) * f, nl), 3)
            c = ntuple(d -> Int(mod(gs[d] - st[d], nl)) + 1, 3)
            t_a = time(); ne = length(sel); out1 = zeros(3, ne); out2 = pψ20 === nothing ? nothing : zeros(3, ne)
            cells = Matrix{Int64}(undef, 3, ne); n1 = Int(ld.n[1]); n2 = Int(ld.n[2])                       # 0-based cell indices of the selection (threaded)
            Threads.@threads for e in 1:ne; @inbounds (s0 = sel[e] - 1; cells[1, e] = s0 % n1; cells[2, e] = (s0 ÷ n1) % n2; cells[3, e] = s0 ÷ (n1 * n2)); end
            Bk = parse(Int, get(ENV, "DEEPDISP_PROLONG_B", "128")); gl, ext = group_blocks(cells, Bk); t_b = time()
            ref(A0) = Float64.(Array(prolong_chain_window(w, A0, bands, lcut, ld.level, (c[1]:c[1], c[2]:c[2], c[3]:c[3]); m))[1, 1, 1, :])
            vr = ref(pψ0); vr2 = pψ20 === nothing ? nothing : ref(pψ20); t_c = time(); t_gpu = 0.0; t_sc = 0.0
            for (key, idx) in gl
                mn, mx = ext[key]; rng = (mn[1]+1:mx[1]+1, mn[2]+1:mx[2]+1, mn[3]+1:mx[3]+1)
                for (A0, dst, v) in ((pψ0, out1, vr), (pψ20, out2, vr2))
                    A0 === nothing && continue
                    t_0 = time(); Ab = Array(prolong_chain_window(w, A0, bands, lcut, ld.level, rng; m)); t_1 = time()
                    r1 = first(rng[1]); r2 = first(rng[2]); r3 = first(rng[3])
                    Threads.@threads for q in eachindex(idx)
                        e = idx[q]; i = cells[1, e] + 2 - r1; j = cells[2, e] + 2 - r2; k = cells[3, e] + 2 - r3
                        @inbounds for d in 1:3; dst[d, e] = Float64(Ab[i, j, k, d]) - v[d]; end
                    end
                    t_gpu += t_1 - t_0; t_sc += time() - t_1
                end
            end
            PROLONG_PROF[] && println(Libc.strftime("%H:%M:%S", time()), " [prolong] level ", ld.level, ": ", ne, " cells in ", length(gl), " groups: setup+cells+grouping ", round(t_b - t_a; digits=1), " s, frame ", round(t_c - t_b; digits=1), " s, windows (GPU+D2H) ", round(t_gpu; digits=1), " s, scatter ", round(t_sc; digits=1), " s")
            ld.level == lays[end][1] && (_free!(pψ0); _free!(pψ20); cur[] = nothing)
            return (out1, out2, V0 .+ vr, pψ20 === nothing ? V20 : V20 .+ vr2)
        end
        plv, pψ, pψ2, V, V2 = cur[]
        plv.l == ld.level - 1 || error("prolong_provider: levels must come in order (have $(plv.l), got $(ld.level))")
        gt = ntuple(d -> mod(Int64(floor(ld.q_ref[d] / ld.dx)), nl), 3)
        gs = ntuple(d -> mod(gt[d] + Int64(ld.shift[d]) * f, nl), 3)
        c = ntuple(d -> Int(mod(gs[d] - st[d], nl)) + 1, 3)
        ψ = prolong_ka(w, pψ, plv, lv; m); ψ2 = pψ2 === nothing ? nothing : prolong_ka(w, pψ2, plv, lv; m)
        Vn = Float64.(Array(ψ[c..., :])); for d in 1:3; view(ψ, :, :, :, d) .-= T(Vn[d]); end
        V2n = zeros(3)
        if ψ2 !== nothing
            V2n = Float64.(Array(ψ2[c..., :])); for d in 1:3; view(ψ2, :, :, :, d) .-= T(V2n[d]); end
        end
        _free!(pψ); _free!(pψ2)
        cur[] = (lv, ψ, ψ2, V .+ Vn, V2 .+ V2n)
        out = (Array{Float64}(Array(ψ)), ψ2 === nothing ? nothing : Array{Float64}(Array(ψ2)), V .+ Vn, V2 .+ V2n)
        sel === nothing || (out = (selg(out[1]), selg(out[2]), out[3], out[4]))
        ld.level == lays[end][1] && (_free!(ψ); _free!(ψ2); cur[] = nothing)
        return out
    end
end
