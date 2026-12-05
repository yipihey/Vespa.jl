# R7: KernelAbstractions (CPU / CUDA) implementation of the block-local recursion (psi1, T, psi2, restricted LEV-1): same algorithm and conventions as blocklocal.jl, arrays on the backend of `c.dev.w`
# (Float32 per-cell data, Float64 per-mode scalar math).  Included inside module BlockLocal.  Activated by `bl_context(...; dev = KAWork(backend, Float32))`.  Validated against the host version in test_bl_dev.jl.
using KernelAbstractions: @kernel, @index, @Const
using LinearAlgebra: mul!
const KAm = KernelAbstractions
_kv(::Val{K}) where {K} = K
# optional stage profiler (device-synchronised): BL_PROF[] = Dict{String,Float64}() enables it; _tm(name, backend, f) times f() between syncs
# Concurrency: block tasks (BL_BLOCKTHREADS) share the BLDev caches.  Every cache access goes through DEVLOCK (reentrant); cuFFT plans are kept per task (a plan's stream/workspace is not safe to run concurrently);
# evicted arrays are dropped to the GC (never freed explicitly while another task may still be reading them); explicit frees happen only in dev_release! (no block task running).
const DEVLOCK = ReentrantLock()
# cuFFT plans allocate a private work area each (0.06-1 GiB per plan at these sizes, outside the CUDA.jl pool: about 10-30 GiB over the plans of a run).  Executions are serialised by FFTLOCK + a sync, so one shared work area
# suffices: the driver hook PLAN_HOOK[] points every new plan at it (cufftSetWorkArea frees the plan's own).
# CUDA.jl plans carry a buffer the size of their output/input (for ldiv!, unused here) on top of the cuFFT work area: at 648^3 that is 1 GiB + 1 GiB + 1 GiB per plan, 10-20 GiB over the plans of a run.  The driver installs
# buffer-free constructors (PLAN_RFFT / PLAN_BRFFT); the default is the stock plan_rfft / plan_brfft.
const GC_STAGES = Ref(get(ENV, "BL_GC_STAGES", "0") == "1")      # diagnostic: young-generation GC at stage boundaries (finds device arrays that are garbage but not freed explicitly)
gcs() = (GC_STAGES[] && GC.gc(false); nothing)
gm(label) = (_gc_each(label); nothing)       # diagnostic marker (BL_GC_EACH=1): garbage released here was created since the previous marker/stage
const PLAN_RFFT = Ref{Any}(nothing); const PLAN_BRFFT = Ref{Any}(nothing)
const PLAN_EXEC = Ref{Any}(nothing); const PLAN_EXECM = Ref{Any}(nothing)      # buffer-free plans: inverse real-output executions overwrite their input (no protective copy)
_pmul(p, X) = PLAN_EXEC[] === nothing ? p * X : PLAN_EXEC[](p, X)
_pmul!(Y, p, X) = PLAN_EXECM[] === nothing ? mul!(Y, p, X) : PLAN_EXECM[](Y, p, X)
prfft(x) = PLAN_RFFT[] === nothing ? plan_rfft(x) : PLAN_RFFT[](x)
pbrfft(X, n) = PLAN_BRFFT[] === nothing ? plan_brfft(X, n) : PLAN_BRFFT[](X, n)
const PLAN_HOOK = Ref{Any}(nothing)
_newplan(f) = (r = f(); PLAN_HOOK[] === nothing || PLAN_HOOK[](r); r)
cached(f, d, key) = tlock(() -> get!(() -> _newplan(f), d.ker, key), DEVLOCK, "DEVLOCK (plans, kernels)")
tkey() = objectid(current_task())
# cuFFT plans: ONE shared plan per (size, type) -- a plan's workspace is device memory, so per-task plans multiply it by the number of block tasks (CUFFT_INTERNAL_ERROR = out of device memory in cufftMakePlan).
# Executions are serialised by FFTLOCK and stream-synchronised before the lock is released (plan stream/workspace are not safe to run concurrently); FFTs are ~10 % of the block time.
const FFTLOCK = ReentrantLock()
const BL_MEMLOG = Ref{Function}(tag -> nothing)         # driver hook: logs device free/used memory
const BL_FREEMEM = Ref{Function}(() -> typemax(Int))    # driver hook: reclaim + free device bytes
# Device synchronisation.  KernelAbstractions/CUDA.jl `synchronize` wakes the waiting task through the Julia scheduler: with many Julia threads that costs 25-100 ms per call (measured: micro_sync2.jl, -t 32, A6000, 256^3 rfft + sync:
# 26 ms for one task, 88 ms with three, against 0.83 ms for a spin on the stream).  The driver installs a spin-wait on the task's own stream (BL.DEV_SYNC); the default is KernelAbstractions.synchronize.
const DEV_SYNC = Ref{Any}(nothing)
dsync(be) = (f = DEV_SYNC[]; f === nothing ? KernelAbstractions.synchronize(be) : f(be))
function fftx(d, key, mk, X)
    tlock(FFTLOCK, "FFTLOCK") do
        p = lock(DEVLOCK) do; get!(() -> (BL_MEMLOG[]("plan " * string(key[1:2])); _newplan(mk)), d.ker, key); end
        r = _pmul(p, X); dsync(d.w.backend); r
    end
end
dev_rfft(d, A) = fftx(d, (:prfft, size(A, 1), d.w.T, typeof(A)), () -> prfft(A), A)
function dev_irfft(d, X, n)                                    # inverse of dev_rfft on a cubic box (c2r plans destroy their input)
    Y = fftx(d, (:pbrfft1, n, d.w.T, typeof(X)), () -> pbrfft(X, n), X); Y .*= d.w.T(1 / Float64(n)^3); Y
end
const BL_PROF = Ref{Union{Nothing,Dict{String,Float64}}}(nothing)
const PROFLOCK = ReentrantLock()
prof_add!(name, dt) = (p = BL_PROF[]; p === nothing || lock(PROFLOCK) do; p[name] = get(p, name, 0.0) + dt; p["#" * name] = get(p, "#" * name, 0.0) + 1; end; nothing)
const CURSTAGE = Ref("")            # innermost stage label (probe diagnostics: which stage the device-memory peak is in; meaningful for the single probe task)
const PROBE_WARM = Ref(get(ENV, "BL_PROBE_WARM", "1") == "1")
const PROBE_GC = Ref(get(ENV, "BL_PROBE_GC", "0") == "1")
const GC_EACH = Ref(get(ENV, "BL_GC_EACH", "0") == "1"); const GARB = Dict{String,Float64}()      # diagnostic (single task): garbage (unreachable, not freed explicitly) released by a young GC after each stage
function _gc_each(name)
    GC_EACH[] || return; u1 = BL_USED_HOOK[]() ; GC.gc(false); u2 = BL_USED_HOOK[](); GARB[name] = get(GARB, name, 0.0) + max(0.0, Float64(u1 - u2))
end
function _tm(f, name, be)           # device-synced stage time (sum over the block tasks; nested names are inclusive)
    prev = CURSTAGE[]; CURSTAGE[] = name
    GC_EACH[] && return (r = (BL_PROF[] === nothing ? f() : (dsync(be); t0 = time(); r_ = f(); dsync(be); prof_add!(name, time() - t0); r_)); CURSTAGE[] = prev; _gc_each(name); r)
    BL_PROF[] === nothing && (r = f(); CURSTAGE[] = prev; return r)
    dsync(be); t0 = time(); r = f(); dsync(be); prof_add!(name, time() - t0); CURSTAGE[] = prev; r
end
function wt(f, name)                # un-synced wall time of a region, summed over the block tasks (inclusive)
    prev = CURSTAGE[]; CURSTAGE[] = name
    BL_PROF[] === nothing && (r = f(); CURSTAGE[] = prev; return r)
    t0 = time(); r = f(); prof_add!(name, time() - t0); CURSTAGE[] = prev; r
end
function tlock(f, l, name)           # lock with the wait time recorded
    BL_PROF[] === nothing && return lock(f, l)
    t0 = time(); lock(l); try; prof_add!("wait: " * name, time() - t0); return f(); finally; unlock(l); end
end
const HPLOG = Ref(get(ENV, "BL_HPLOG", "0") == "1"); const HPLOG_N = Ref(0)
const NOISE32 = Ref(get(ENV, "BL_NOISE32", "1") == "1")      # PANPHASIA noise on the device in Float32 (cells stay Float64), no host round trip
const FFTCACHE = Ref(get(ENV, "BL_FFTCACHE", "1") == "1")      # cached cuFFT plans per (size, type), 6 T components in one batched brfft
_dl(be, ndr, kern, args...) = (kern(be, 256)(args...; ndrange=ndr); nothing)
@kernel function _hpd_k!(O, @Const(X), n::Int, kindv::Val, dx::Float64, fn::Float64, km::Float64, @Const(lt), u0::Float64, du::Float64, ntab::Int, @Const(flt), fu0::Float64, fdu::Float64, nfl::Int, hasf::Bool)
    a, b, cc = @index(Global, NTuple)                         # X: (n/2+1, n, n) half spectrum, axes (z, y, x)
    kind = _kv(kindv)                                         # compile-time kind: dead branches (O[4:6] on a 3-tuple) are eliminated
    ma = a - 1; mb = b - 1 > n ÷ 2 ? b - 1 - n : b - 1; mc = cc - 1 > n ÷ 2 ? cc - 1 - n : cc - 1
    f = 2π / (n * dx); kz = f * ma; ky = f * mb; kx = f * mc; kq2 = kz * kz + ky * ky + kx * kx
    TT = typeof(real(X[1]))
    if kq2 == 0
        for d in 1:length(O); @inbounds O[d][a, b, cc] = zero(eltype(O[d])); end
    else
        kq = sqrt(kq2); w = X[a, b, cc] * TT(DD._tk_interp(lt, u0, du, ntab, kq) * fn * (1 - DD._meyer(kz, km) * DD._meyer(ky, km) * DD._meyer(kx, km)))
        if kind == 1                                           # psi (x, y, z) ; the filter multiplies
            wf = hasf ? w * TT(DD._tk_interp(flt, fu0, fdu, nfl, kq)) : w
            m1 = (mc == n ÷ 2) ? zero(TT) : TT(kx / kq2); m2 = (mb == n ÷ 2) ? zero(TT) : TT(ky / kq2); m3 = (ma == n ÷ 2) ? zero(TT) : TT(kz / kq2)
            @inbounds O[1][a, b, cc] = im * m1 * wf; O[2][a, b, cc] = im * m2 * wf; O[3][a, b, cc] = im * m3 * wf
        elseif kind == 2                                       # T: 11 22 33 12 13 23 with (x, y, z) = (1, 2, 3)
            @inbounds begin
                O[1][a, b, cc] = TT(kx * kx / kq2) * w; O[2][a, b, cc] = TT(ky * ky / kq2) * w; O[3][a, b, cc] = TT(kz * kz / kq2) * w
                xo = mc == n ÷ 2 ? 0.0 : kx; yo = mb == n ÷ 2 ? 0.0 : ky; zo = ma == n ÷ 2 ? 0.0 : kz                  # DeepDisp's :zero convention on the Nyquist planes
                O[4][a, b, cc] = TT(xo * yo / kq2) * w; O[5][a, b, cc] = TT(xo * zo / kq2) * w; O[6][a, b, cc] = TT(yo * zo / kq2) * w
            end
        else
            @inbounds O[1][a, b, cc] = w
        end
    end
end
@kernel function _opd_k!(O, @Const(X), n::Int, dx::Float64, @Const(flt), fu0::Float64, fdu::Float64, nfl::Int, hasf::Bool, scale::Float64)      # psi = scale i k/k^2 [filter] X  (periodic box, Nyquist planes zero)
    a, b, cc = @index(Global, NTuple)
    ma = a - 1; mb = b - 1 > n ÷ 2 ? b - 1 - n : b - 1; mc = cc - 1 > n ÷ 2 ? cc - 1 - n : cc - 1
    f = 2π / (n * dx); kz = f * ma; ky = f * mb; kx = f * mc; kq2 = kz * kz + ky * ky + kx * kx; TT = typeof(real(X[1]))
    if kq2 == 0
        @inbounds O[1][a, b, cc] = zero(eltype(O[1])); O[2][a, b, cc] = zero(eltype(O[1])); O[3][a, b, cc] = zero(eltype(O[1]))
    else
        w = X[a, b, cc] * TT(scale * (hasf ? DD._tk_interp(flt, fu0, fdu, nfl, sqrt(kq2)) : 1.0))
        m1 = (mc == n ÷ 2) ? zero(TT) : TT(kx / kq2); m2 = (mb == n ÷ 2) ? zero(TT) : TT(ky / kq2); m3 = (ma == n ÷ 2) ? zero(TT) : TT(kz / kq2)
        @inbounds O[1][a, b, cc] = im * m1 * w; O[2][a, b, cc] = im * m2 * w; O[3][a, b, cc] = im * m3 * w
    end
end
@kernel function _bhp_k!(X, n::Int, dx::Float64, km::Float64, keep_hp::Bool)       # X *= (1 - b) or b on the half spectrum of a periodic box
    a, b, cc = @index(Global, NTuple)
    ma = a - 1; mb = b - 1 > n ÷ 2 ? b - 1 - n : b - 1; mc = cc - 1 > n ÷ 2 ? cc - 1 - n : cc - 1
    f = 2π / (n * dx); bw = DD._meyer(f * ma, km) * DD._meyer(f * mb, km) * DD._meyer(f * mc, km); TT = typeof(real(X[1]))
    @inbounds X[a, b, cc] *= TT(keep_hp ? 1 - bw : bw)
end
@kernel function _conv1d_k!(out, @Const(A), @Const(ker), ax::Int, S2::Int)
    i, j, k = @index(Global, NTuple)
    s = zero(eltype(out))
    @inbounds for t in 1:S2+1
        o = t - 1; s += ker[t] * A[ax == 1 ? i + o : i, ax == 2 ? j + o : j, ax == 3 ? k + o : k]
    end
    @inbounds out[i, j, k] = s
end
@kernel function _interp_d_k!(out, @Const(C), @Const(W), c1::Int, c2::Int, c3::Int, f1::Int, f2::Int, f3::Int, tlo::Int, taps::Int)     # out(z,y,x) at fine lattice (f1,f2,f3) + (x,y,z) offsets; C coarse (z,y,x) with first element = coarse lattice (c1,c2,c3)
    kz, ky, kx = @index(Global, NTuple)
    fx = f1 + kx - 1; fy = f2 + ky - 1; fz = f3 + kz - 1
    jx = fld(fx, 2) - c1 + 1; jy = fld(fy, 2) - c2 + 1; jz = fld(fz, 2) - c3 + 1; px = mod(fx, 2) + 1; py = mod(fy, 2) + 1; pz = mod(fz, 2) + 1
    s = zero(eltype(out))
    @inbounds for c in 1:taps, b in 1:taps, a in 1:taps
        s += eltype(out)(W[px, a] * W[py, b] * W[pz, c]) * C[jz + c - tlo - 1, jy + b - tlo - 1, jx + a - tlo - 1]
    end
    @inbounds out[kz, ky, kx] = s
end
@kernel function _interp1_k!(out, @Const(C), @Const(W), ax::Int, c1::Int, f1::Int, tlo::Int, taps::Int)      # separable 1-D prolongation along array axis ax (3 = x, 2 = y, 1 = z): out(fine idx) = sum_a W[parity, a] C[coarse idx + a - tlo - 1]
    i, j, k = @index(Global, NTuple)
    idx = ax == 1 ? i : ax == 2 ? j : k
    fx = f1 + idx - 1; jx = fld(fx, 2) - c1 + 1; px = mod(fx, 2) + 1
    s = zero(eltype(out))
    @inbounds for a in 1:taps
        o = jx + a - tlo - 1
        s += eltype(out)(W[px, a]) * C[ax == 1 ? o : i, ax == 2 ? o : j, ax == 3 ? o : k]
    end
    @inbounds out[i, j, k] = s
end
const INTERP_SEP = Ref(get(ENV, "BL_INTERP_SEP", "1") == "1")      # separable 3 x 8-tap prolongation (about 14 vs 512 MACs per fine cell)
@kernel function _scale_win_k!(A, @Const(w1), @Const(w2), @Const(w3))
    i, j, k = @index(Global, NTuple); @inbounds A[i, j, k] *= eltype(A)(w1[i] * w2[j] * w3[k])
end

struct BLDev; w::Any; eng::Any; ker::Dict{Any,Any}; lt::Any; flt::Any; fu0::Float64; fdu::Float64; nfl::Int; W::Any; end
function bl_dev(c::BLCtx, w; eng=c.e)
    be = w.backend; T = w.T; ltd = DD._dev(w, Float64.(c.tf.lt)); Wd = DD._dev(w, W8)
    if c.filt === nothing; fl = DD._dev(w, [0.0, 0.0]); fu0 = 0.0; fdu = 1.0; nfl = 2
    else; lk = collect(range(log(1e-3), log(1e5); length=4096)); fu0 = lk[1]; fdu = lk[2] - lk[1]; nfl = length(lk); fl = DD._dev(w, [log(max(c.filt(exp(x)), 1e-300)) for x in lk]); end
    BLDev(w, eng, Dict{Any,Any}(), ltd, fl, fu0, fdu, nfl, Wd)
end
dev_up(d::BLDev, A) = _tm("h2d copy", d.w.backend) do; B = KAm.allocate(d.w.backend, d.w.T, size(A)...); copyto!(B, A); B; end
dev_down(A) = Array(A)
function dev_hp(c::BLCtx, d::BLDev, Rb, l, kinds)      # Rb: device real (n,n,n) noise (z,y,x); returns Dict kind -> device arrays
    n = size(Rb, 1); be = d.w.backend; T = d.w.T; dx = dxl(c, l); km = kmaxl(c, l); fn = HPSCALE[] * (2π)^1.5 / ((n * dx)^1.5 * n^1.5)
    X = _tm(() -> FFTCACHE[] ? fftx(d, (:prfft, n, T, typeof(Rb)), () -> prfft(Rb), Rb) : rfft(Rb), "fft (rfft incl. plan)", be); res = Dict{Symbol,Any}(); nz = n ÷ 2 + 1
    for k in kinds
        no = k == :T ? 6 : k == :delta ? 1 : 3; kind = k == :psi ? 1 : k == :T ? 2 : 3
        Os = ntuple(q -> KAm.zeros(be, Complex{T}, nz, n, n), no)          # separate half-spectra: each is freed right after its brfft (peak no+1 units, not 2no)
        _tm(() -> _dl(be, size(X), _hpd_k!, Os, X, n, Val(kind), dx, fn, km, d.lt, c.tf.u0, c.tf.du, c.tf.n, d.flt, d.fu0, d.fdu, d.nfl, c.filt !== nothing), "kernel hpd", be)
        res[k] = _tm("fft (brfft incl. plan)", be) do
            out = Any[]
            for o in Os
                push!(out, FFTCACHE[] ? fftx(d, (:pbrfft1, n, T, typeof(o)), () -> pbrfft(o, n), o) : brfft(o, n)); KAm.unsafe_free!(o)
            end
            out
        end
    end
    KAm.unsafe_free!(X)
    res
end
const CONV_SPEC = Ref(get(ENV, "BL_CONV_SPEC", "1") == "1")      # spectral multiply (circular conv on the block, wrapped cells cropped) instead of three 97-tap direct passes
@kernel function _kmul3_k!(X, @Const(kz), @Const(ky), @Const(kx))
    i, j, k = @index(Global, NTuple); @inbounds X[i, j, k] *= kz[i] * ky[j] * kx[k]
end
function dev_conv3_spec(d::BLDev, A, ker_h)      # valid conv = circular correlation on the zero-padded cubic block (even kernel: = convolution), the S2 wrapped cells at the far end cropped (returned as a view of the FFT output)
    be = d.w.backend; T = d.w.T; n = size(A, 1); K = length(ker_h); S2 = K - 1; np = fftsize(n)          # padded to a 7-smooth size: parent regions have arbitrary sizes (Bluestein / prime factors 37, 43 cost 2-5x)
    ks = cached(d, (:kspec, objectid(ker_h), K, np)) do
        kp = zeros(np); kp[1:K] .= ker_h; kf = conj.(fft(kp)); (DD._dev(d.w, Complex{T}.(kf[1:np÷2+1] ./ Float64(np)^3)), DD._dev(d.w, Complex{T}.(kf)), DD._dev(d.w, Complex{T}.(kf)))
    end
    Ap = A; if np != n; Ap = KAm.zeros(be, T, np, np, np); view(Ap, 1:n, 1:n, 1:n) .= A; end
    X = _tm(() -> fftx(d, (:prfft, np, T, typeof(Ap)), () -> prfft(Ap), Ap), "fft (rfft incl. plan)", be); np != n && KAm.unsafe_free!(Ap)
    _tm(() -> _dl(be, size(X), _kmul3_k!, X, ks[1], ks[2], ks[3]), "kernel conv", be)
    Y = _tm(() -> fftx(d, (:pbrfft1, np, T, typeof(X)), () -> pbrfft(X, np), X), "fft (brfft incl. plan)", be); KAm.unsafe_free!(X)
    view(Y, 1:n-S2, 1:n-S2, 1:n-S2)
end
dfree(a) = (a isa SubArray ? KAm.unsafe_free!(parent(a)) : KAm.unsafe_free!(a); nothing)
function dev_conv3(d::BLDev, A, ker_h)      # separable valid convolution on the three axes
    CONV_SPEC[] && size(A, 1) == size(A, 2) == size(A, 3) && size(A, 1) > 2 * length(ker_h) && return dev_conv3_spec(d, A, ker_h)
    be = d.w.backend; S2 = length(ker_h) - 1; key = (:ker, objectid(ker_h), length(ker_h)); kd = cached(() -> DD._dev(d.w, ker_h), d, key)
    for ax in 1:3
        sz = size(A); osz = ntuple(a -> a == ax ? sz[a] - S2 : sz[a], 3); O = KAm.allocate(be, d.w.T, osz...)
        _tm(() -> _dl(be, osz, _conv1d_k!, O, A, kd, ax, S2), "kernel conv", be); A = O
    end
    A
end
function dev_interp(c::BLCtx, d::BLDev, Cc, clo, flo, n)
    be = d.w.backend
    if INTERP_SEP[]
        return _tm("kernel interp", be) do
            cz, cy, cx = size(Cc); T1 = KAm.allocate(be, d.w.T, cz, cy, n[1]); _dl(be, size(T1), _interp1_k!, T1, Cc, d.W, 3, Int(clo[1]), Int(flo[1]), TLO, TAPS)
            T2 = KAm.allocate(be, d.w.T, cz, n[2], n[1]); _dl(be, size(T2), _interp1_k!, T2, T1, d.W, 2, Int(clo[2]), Int(flo[2]), TLO, TAPS)
            O = KAm.allocate(be, d.w.T, n[3], n[2], n[1]); _dl(be, size(O), _interp1_k!, O, T2, d.W, 1, Int(clo[3]), Int(flo[3]), TLO, TAPS); KAm.unsafe_free!(T1); KAm.unsafe_free!(T2); O
        end
    end
    O = KAm.allocate(be, d.w.T, n[3], n[2], n[1])
    _tm(() -> _dl(be, size(O), _interp_d_k!, O, Cc, d.W, Int(clo[1]), Int(clo[2]), Int(clo[3]), Int(flo[1]), Int(flo[2]), Int(flo[3]), TLO, TAPS), "kernel interp", be); O
end
kernh(c, l) = lock(() -> get!(() -> kern1(c, l), KERN_CACHE, (objectid(c), l)), DEVLOCK)
const KERN_CACHE = Dict{Any,Vector{Float64}}()
function dev_lowpass(c::BLCtx, d::BLDev, ps, l, lo, n)
    ker = kernh(c, l); plo = ntuple(a -> fld(lo[a], 2) - TLO - Seff(c), 3)
    [(Cc = dev_conv3(d, a, ker); gm("lowpass: after conv3"); r = dev_interp(c, d, Cc, ntuple(a -> plo[a] + c.S, 3), lo, n); dfree(Cc); r) for a in ps]
end
const BASE_DEV = Ref(get(ENV, "BL_BASE_DEV", "1") == "1")      # base-level fields uploaded once per provider call (device Float32) instead of per block
function dev_base(c::BLCtx, d::BLDev, l, lo, hi, kinds)
    BASE_DEV[] || return Dict(k => [dev_up(d, a) for a in base_slice(c, l, lo, hi, k)] for k in kinds)
    b = c.base[l]; n = hi .- lo .+ 1; ix = ntuple(a -> lo[a] - b.lo[a] + 1, 3)
    Dict(k => [begin
        key = (:base, l, k, i); full = lock(DEVLOCK) do; get!(() -> _tm(() -> dev_up(d, getfield(b, k)[i]), "h2d copy", d.w.backend), d.ker, key); end
        sz = size(full); all(1 .<= ix) && all(ix .+ n .- 1 .<= (sz[3], sz[2], sz[1])) || error("BlockLocal: region outside the dense base patch at L$l")
        copy(view(full, ix[3]:ix[3]+n[3]-1, ix[2]:ix[2]+n[2]-1, ix[1]:ix[1]+n[1]-1))
    end for i in 1:length(getfield(b, k))] for k in kinds)
end
# --- PANPHASIA cell-field cache: the nine cell fields (random access, deterministic) of 64^3 level-l tiles, evaluated once in Float64 and stored in Float32 on the device (9 x 64^3 x 4 B = 9.4 MB per tile),
# LRU-evicted (BL_CELLTILES tiles, default 384 = 3.6 GB).  The noise blocks of neighbouring blocks overlap heavily on the coarse levels (stride 8-32 cells, region ~190^3); every cell is evaluated once instead of once per block.
const BL_RECLAIM = Ref{Function}(() -> nothing)     # set by the driver to (GC.gc(); CUDA.reclaim()): full, only at provider boundaries
const LAST_SOFT = Ref(0.0)
soft_reclaim!() = (time() - LAST_SOFT[] > 20.0 && (LAST_SOFT[] = time(); BL_RECLAIM[]()); nothing)       # at most one full GC per 20 s
function dev_release!(d::BLDev)
    lock(DEVLOCK) do; for (k, v) in collect(d.ker)
        k isa Tuple || continue
        if k[1] === :ctiles; foreach(t -> foreach(x -> KAm.unsafe_free!(x), t), values(v.tiles)); delete!(d.ker, k)
        elseif k[1] === :dtile; foreach(x -> KAm.unsafe_free!(x), values(v)); delete!(d.ker, k)
        elseif k[1] === :base; KAm.unsafe_free!(v); delete!(d.ker, k)
        elseif k[1] in (:dtile_order, :prfft, :pbrfft, :pbrfft1, :kspec, :pS); delete!(d.ker, k); end
    end; end
    BL_RECLAIM[](); nothing
end
const NTILE_MISS = Ref(0)
dev_cache_bytes(d::BLDev) = lock(DEVLOCK) do; ntile = sum(length(v.tiles) for (k, v) in d.ker if k isa Tuple && k[1] === :ctiles; init=0); base = sum(sizeof(v) for (k, v) in d.ker if k isa Tuple && k[1] === :base; init=0); Int(ntile) * 9 * CTILE^3 * 4 + base; end
function dev_cache_report(d::BLDev)      # device bytes held by this context's caches (for the memory log)
    ntile = sum(length(v.tiles) for (k, v) in d.ker if k isa Tuple && k[1] === :ctiles; init=0)
    base = sum(sizeof(v) for (k, v) in d.ker if k isa Tuple && k[1] === :base; init=0)
    string("caches: ", ntile, " cell tiles (", round(ntile * 9 * CTILE^3 * 4 / 2^30; digits=2), " GiB), base fields ", round(base / 2^30; digits=2), " GiB")
end
function dev_trim!(d::BLDev, need::Real)           # evict LRU cell tiles (then one full GC) until `need` bytes of device memory are free: called at gather start, before the block tasks allocate
    BL_FREEMEM[]() >= need && return nothing
    ent = [(sv, k, tk_) for (k, v) in d.ker if k isa Tuple && k[1] === :ctiles for (tk_, sv) in v.stamp]
    sort!(ent; by=x -> x[1]); nd = min(length(ent), ceil(Int, (need - BL_FREEMEM[]()) / (9 * CTILE^3 * 4)) + 16)
    for (_, k, tk_) in ent[1:nd]; v = d.ker[k]; delete!(v.tiles, tk_); delete!(v.stamp, tk_); end
    BL_RECLAIM[](); nothing
end
const CELL_CACHE = Ref(get(ENV, "BL_CELLCACHE", "1") == "1")
const CTILE = 64
const CELL_TILES_MAX = Ref(parse(Int, get(ENV, "BL_CELLTILES", "1500")))          # device tiles (LRU, further bounded by free memory)
# Host backing store (pageable Float32, shared by all contexts/tiers of a run): a tile is evaluated once; a device miss costs one 9.4 MB upload (about 1 ms) instead of 13 ms of Float64 octree evaluation.
# The psi2 and restricted working sets are 600-2600 tiles per block (6-25 GB), more than the device cache holds.  BL_HOST_TILES = 12000 tiles = 113 GB.
const HOST_TILES = Dict{Any,Any}(); const HOST_STAMP = Dict{Any,Int}(); const HOST_CTR = Ref(0)
const HOST_TILES_MAX = Ref(parse(Int, get(ENV, "BL_HOST_TILES", "12000")))
hostkey(c, l, key) = ((c.mt.levelmax, Tuple(c.mt.lev[c.mt.levelmax].p_abs), c.L), l, key)
function host_put!(hk, ht)
    HOST_TILES[hk] = ht; HOST_STAMP[hk] = (HOST_CTR[] += 1)
    if length(HOST_TILES) > HOST_TILES_MAX[]
        ks = sort!(collect(keys(HOST_STAMP)); by=k -> HOST_STAMP[k]); for k in ks[1:max(1, length(ks) ÷ 20)]; delete!(HOST_TILES, k); delete!(HOST_STAMP, k); end
    end
end
const CELL_RESERVE = Ref(parse(Float64, get(ENV, "BL_RESERVE_GIB", "8")) * 2^30)       # keep this much device memory free (cuFFT workspaces, dense chain): tiles are evicted below it
dev_cell_tile(c::BLCtx, d::BLDev, l, key) = tlock(() -> _dev_cell_tile(c, d, l, key), DEVLOCK, "DEVLOCK (cell tiles)")
function _dev_cell_tile(c::BLCtx, d::BLDev, l, key)
    st = get!(() -> (; tiles=Dict{NTuple{3,Int},Any}(), stamp=Dict{NTuple{3,Int},Int}(), ctr=Ref(0)), d.ker, (:ctiles, l)); st.ctr[] += 1
    t = get(st.tiles, key, nothing)
    if t === nothing
        let fm = BL_FREEMEM[]()                                           # cheap query (driver free + pool cache); NO GC here (a full GC of the 40 GB host heap per tile miss starved the GPU)
            if fm < CELL_RESERVE[]                                         # device memory short: drop the least recently used tiles in ONE pass, then a throttled GC
                ent = [(sv, k, tk_) for (k, v) in d.ker if k isa Tuple && k[1] === :ctiles for (tk_, sv) in v.stamp]
                if !isempty(ent)
                    sort!(ent; by=x -> x[1]); nd = min(length(ent), max(16, ceil(Int, (CELL_RESERVE[] - fm) / (9 * CTILE^3 * 4)) + 16))
                    for (_, k, tk_) in ent[1:nd]; v = d.ker[k]; delete!(v.tiles, tk_); delete!(v.stamp, tk_); end
                    soft_reclaim!()
                end
            end
        end
        total = sum(length(v.tiles) for (k, v) in d.ker if k isa Tuple && k[1] === :ctiles; init=0)
        if total >= CELL_TILES_MAX[]                                    # evict the least recently used tile of any level
            bk = nothing; bs_ = typemax(Int)
            for (k, v) in d.ker; (k isa Tuple && k[1] === :ctiles) || continue; for (tk, sv) in v.stamp; sv < bs_ && (bs_ = sv; bk = (k, tk)); end; end
            if bk !== nothing; v = d.ker[bk[1]]; delete!(v.tiles, bk[2]); delete!(v.stamp, bk[2]); end
        end
        be = d.w.backend; gl = P.level_geom(c.pm, l); bs = base_idx(c, l); tlo = key .* CTILE
        gt = P.LevelGeom(gl.level, gl.level_p, (CTILE, CTILE, CTILE), ntuple(a -> gl.rel[a] + (tlo[a] - bs[a]), 3), gl.abs0, gl.per)
        hk = hostkey(c, l, key); ht = get(HOST_TILES, hk, nothing)
        if ht !== nothing
            t = _tm("cell tiles uploaded (host cache)", be) do; HOST_STAMP[hk] = (HOST_CTR[] += 1); Tuple(begin A = KAm.allocate(be, Float32, CTILE, CTILE, CTILE); copyto!(A, h); A end for h in ht); end
        else
            t = _tm("cell tiles evaluated (cache misses)", be) do
                F = [KAm.allocate(be, Float64, CTILE, CTILE, CTILE) for _ in 1:9]; P.cell_fields!(F, d.eng, gt, 0, CTILE); NTILE_MISS[] += 1
                Tuple(begin A = KAm.allocate(be, Float32, CTILE, CTILE, CTILE); A .= f; KAm.unsafe_free!(f); A end for f in F)
            end
            host_put!(hk, Tuple(Array(a) for a in t))
        end; st.tiles[key] = t
    end
    st.stamp[key] = st.ctr[]; t
end
function dev_cells_provider(c::BLCtx, d::BLDev, l, cen, nb)       # (F, x0, s): fill the nine (nb, nb, s) arrays with the cached cells of block-local x in [x0, x0+s)
    # all tiles of the block are fetched under ONE DEVLOCK acquisition (list kept for the slab calls of pass 1); each slab copies only the tiles that intersect it (one copy per tile and field)
    TL = Ref{Any}(nothing)
    (F, x0, s) -> begin
        hi = cen .+ (nb - 1)
        if TL[] === nothing
            keys = [(tx, ty, tz) for tz in fld(cen[3], CTILE):fld(hi[3], CTILE), ty in fld(cen[2], CTILE):fld(hi[2], CTILE), tx in fld(cen[1], CTILE):fld(hi[1], CTILE)]
            TL[] = (keys, tlock(() -> [_dev_cell_tile(c, d, l, k) for k in keys], DEVLOCK, "DEVLOCK (cell tiles)"))
        end
        ax = cen[1] + x0; bx = ax + s - 1
        for (k, t) in zip(TL[]...)
            tlo = k .* CTILE; (tlo[1] > bx || tlo[1] + CTILE - 1 < ax) && continue
            a = max.(tlo, (ax, cen[2], cen[3])); b = min.(tlo .+ (CTILE - 1), (bx, hi[2], hi[3]))
            for f in 1:9
                view(F[f], a[3]-cen[3]+1:b[3]-cen[3]+1, a[2]-cen[2]+1:b[2]-cen[2]+1, a[1]-ax+1:b[1]-ax+1) .= view(t[f], a[3]-tlo[3]+1:b[3]-tlo[3]+1, a[2]-tlo[2]+1:b[2]-tlo[2]+1, a[1]-tlo[1]+1:b[1]-tlo[1]+1)
            end
        end
    end
end
# --- host noise store (BL_NOISE_STORE=1, default): the white noise of every level over the bounding box of ALL the noise blocks of a gather is generated ONCE on the CPU (bit-exact FP64 PANPHASIA cells, Float32 Legendre/FFT pipeline,
# same numerics as the device path) and kept as one host Float32 array per level; a block takes its nb^3 sub-cube with one host-to-device copy.  No per-tile evaluation, tile cache or lock on the GPU path.  Blocks (or levels) not
# covered by a store fall back to the device path.  The stores outlive the gather (both chains and the restricted level share them) and are freed by dev_release!/noise_store_free!.
const PLAN_SMAX = Ref(0)                       # plan_all!: plan with the largest halo S of any chain of the run (the filtered chain uses S=64, the unfiltered 48), so one store serves both
Seff(c) = max(c.S, PLAN_SMAX[])
const NOISE_GPU = Ref(get(ENV, "BL_NOISE_GPU", "1") == "1")
const NOISE_BM32 = Ref(get(ENV, "BL_NOISE_BM32", "1") == "1")      # store builds use the Float32 Box-Muller (3.5e-7 rms from the FP64-exact path = the Float32 FFT floor; 2.4x faster); BL_NOISE_BM32=0: exact Gaussians
_store_engine(e) = (NOISE_BM32[] && !e.bm32) ? P.Engine(e.backend, e.levst, e.jump, e.sj, e.root, e.tr, e.S, true) : e
const NOISE_STORE = Ref(get(ENV, "BL_NOISE_STORE", "1") == "1")
struct NStore; lo::NTuple{3,Int}; n::Int; R::Array{Float32,3}; end            # lo: lattice corner (x,y,z) of R[1,1,1]; R in Julia order (z, y, x)
const NOISE_COPY3D = Ref{Any}(nothing); const NOISE_PIN = Ref{Any}(nothing)      # set by the driver (CUDA): (B, R, ix, nb) -> async 3D copy of R[ix .. ix+nb-1] into B; R -> pinned
const NSTORES = Dict{Any,NStore}(); const NSTORE_GIB = parse(Float64, get(ENV, "BL_NOISE_STORE_GIB", "600"))
nskey(c, l) = (c.mt.levelmax, Tuple(c.mt.lev[c.mt.levelmax].p_abs), c.L, l)      # content key: both chains / tiers of one hierarchy share the stores
noise_geom(c, l, lo, n) = (nb = fftsize(maximum(n) + 2c.hH); (nb, ntuple(a -> lo[a] - (nb - n[a]) ÷ 2, 3)))
# the noise boxes (level -> (min corner, max corner), inclusive) requested by one block: the exact recursion geometry of dev_fields_region / dev_psi2 / dev_restricted
function _nreq!(acc, c, l, lo, hi)                                              # dev_fields_region
    l <= c.l_base && return
    n = hi .- lo .+ 1; nb, cen = noise_geom(c, l, lo, n); _nacc!(acc, l, cen, cen .+ (nb - 1))
    plo = ntuple(a -> fld(lo[a], 2) - TLO - Seff(c), 3); phi = ntuple(a -> fld(hi[a], 2) + THI + Seff(c), 3); plo, phi = cubify(plo, phi); _nreq!(acc, c, l - 1, plo, phi)
end
function _nreq2!(acc, c, l, lo, hi)                                             # dev_psi2
    l <= c.l_base && return
    plo = ntuple(a -> fld(lo[a], 2) - TLO - Seff(c), 3); phi = ntuple(a -> fld(hi[a], 2) + THI + Seff(c), 3); plo, phi = cubify(plo, phi); _nreq2!(acc, c, l - 1, plo, phi)
    h1, h2 = h2geom(c, maximum(hi .- lo .+ 1)); _nreq!(acc, c, l, lo .- h1, hi .+ h2)
end
function _nreqr!(acc, c, l, lo, hi)                                             # dev_restricted
    S = max(c.Sr, PLAN_SMAX[]); glo, ghi = rgeom(c, maximum(hi .- lo .+ 1)); elo = lo .- (glo + S); ehi = hi .+ (ghi + S); flo = 2 .* elo; fhi = 2 .* ehi .+ 1; flo, fhi = cubify(flo, fhi); _nreq!(acc, c, l + 1, flo, fhi)
    plo = ntuple(a -> fld(lo[a], 2) - TLO - Seff(c), 3); phi = ntuple(a -> fld(hi[a], 2) + THI + Seff(c), 3); plo, phi = cubify(plo, phi); _nreq!(acc, c, l - 1, plo, phi)
end
_nacc!(acc, l, mn, mx) = (o = get(acc, l, nothing); acc[l] = o === nothing ? (mn, mx) : (min.(o[1], mn), max.(o[2], mx)); nothing)
function noise_plan(c::BLCtx, l, regions, restricted)                          # regions: (lo, hi) of every block of the gather
    acc = Dict{Int,Tuple{NTuple{3,Int},NTuple{3,Int}}}()
    for (lo, hi) in regions
        restricted ? _nreqr!(acc, c, l, lo, hi) : _nreq!(acc, c, l, lo, hi); c.order >= 2 && _nreq2!(acc, c, l, lo, hi)
    end
    acc
end
# The GPU stage runs bound to NUMA node 6 (8 cores); the noise generation may use other cores: BL_NOISE_CPUS="0-47,64-111" widens the affinity of every Julia thread for the duration of the build (and restores it afterwards).
function _affinity_all!(spec::AbstractString)
    mask = zeros(UInt8, 128)
    for part in split(spec, ','); r = split(part, '-'); a = parse(Int, r[1]); z = length(r) > 1 ? parse(Int, r[2]) : a; for cpu in a:z; mask[cpu ÷ 8 + 1] |= UInt8(1) << (cpu % 8); end; end
    old = Vector{Vector{UInt8}}(undef, Threads.nthreads())
    Threads.@threads :static for t in 1:Threads.nthreads()
        o = zeros(UInt8, 128); ccall(:sched_getaffinity, Cint, (Cint, Csize_t, Ptr{UInt8}), 0, 128, o); old[t] = o
        ccall(:sched_setaffinity, Cint, (Cint, Csize_t, Ptr{UInt8}), 0, 128, mask)
    end
    old
end
function _affinity_restore!(old)
    Threads.@threads :static for t in 1:Threads.nthreads(); ccall(:sched_setaffinity, Cint, (Cint, Csize_t, Ptr{UInt8}), 0, 128, old[t]); end
end
const LEVELS_DONE = Ref(0)      # highest level whose planned store the background builder has finished (levels are built in ascending order)
const ENSURE_LOCK = ReentrantLock()      # one store build at a time: the background planner and the main thread's gather both call noise_store_ensure! (L29: the same 2500^3 level built twice concurrently, 39 min of CPU)
const NOISE_CHILD = Ref(get(ENV, "BL_NOISE_CHILD", "1") == "1")
const CHILD_FILES = Dict{Int,String}(); const HANDOFF_DONE = Ref(false); const CHILD_MIN = Ref(parse(Float64, get(ENV, "BL_CHILD_MIN_CELLS", "4e9")))
# GPU store builds of the first-build levels in ONE fresh child process (see bl_store_child.jl); the files are read by the loop below
function _child_prebuild!(c::BLCtx, acc)
    jobs = Tuple{Int,Any}[]
    for (lv, (mn, mx)) in sort!(collect(acc); by=first)
        get(NSTORES, nskey(c, lv), nothing) === nothing || continue
        nh = nicefft(maximum(mx .- mn .+ 1)); gl = P.level_geom(c.pm, lv); bs = base_idx(c, lv)
        push!(jobs, (lv, P.LevelGeom(gl.level, gl.level_p, (nh, nh, nh), ntuple(a -> gl.rel[a] + (mn[a] - bs[a]), 3), gl.abs0, gl.per)))
    end
    isempty(jobs) && return
    tot = sum(Float64(g.n[1])^3 for (_, g) in jobs)
    if tot < CHILD_MIN[]; println("[BL noise] ", length(jobs), " stores, ", round(tot / 1e9; digits=2), " Gcells < ", CHILD_MIN[] / 1e9, ": built on the CPU in the background (overlaps the dense chain)"); flush(stdout); return; end
    while !HANDOFF_DONE[]; sleep(0.5); end            # the child needs the device the dense chain holds: wait for the dense -> block-local handoff (state released)
    BL_RECLAIM[](); dir = mktempdir(get(ENV, "BL_NOISE_TMP", "/zpool/nvme/data/tabel_scratch/icspeed/stores")); jf = joinpath(dir, "jobs.jls"); Serialization.serialize(jf, jobs)
    cmd = `$(Base.julia_cmd()) -t 8 --project=$(Base.active_project()) $(joinpath(@__DIR__, "bl_store_child.jl")) $jf $dir`
    t0 = time(); ok = try; run(setenv(cmd, merge(ENV, Dict("JULIA_CUDA_HARD_MEMORY_LIMIT" => "44GiB"))); wait=true); true; catch e; println("[BL noise] store child failed: ", first(sprint(showerror, e), 120)); false; end
    println(Libc.strftime("%H:%M:%S", time()), " [BL noise] child process built ", length(jobs), " stores in ", round(time() - t0; digits=1), " s (ok=", ok, ")"); flush(stdout)
    for (lv, _) in jobs; f = joinpath(dir, @sprintf("store_L%02d.f32", lv)); isfile(f) && (CHILD_FILES[lv] = f); end
end
function noise_store_ensure!(c::BLCtx, acc)
    NOISE_GPU[] && NOISE_CHILD[] && c.dev !== nothing && !(c.dev.eng.backend isa KernelAbstractions.CPU) && lock(ENSURE_LOCK) do; _child_prebuild!(c, acc); end
    for (lv, (mn, mx)) in sort!(collect(acc); by=first)
      lock(ENSURE_LOCK) do
        key = nskey(c, lv); old = get(NSTORES, key, nothing)
        if old !== nothing && all(old.lo .<= mn) && all(mx .<= old.lo .+ (old.n - 1)); LEVELS_DONE[] = max(LEVELS_DONE[], lv); return; end
        old === nothing && println(Libc.strftime("%H:%M:%S", time()), " [BL noise] level ", lv, ": first build, requested ", mn, "..", mx, " (caller ", Threads.threadid() == 1 ? "main" : "task", ")")
        old === nothing || (println("[BL noise] level ", lv, ": store REBUILD, requested ", mn, "..", mx, " not inside the stored ", old.lo, "..", old.lo .+ (old.n - 1)); mn = min.(mn, old.lo); mx = max.(mx, old.lo .+ (old.n - 1)))
        nh = nicefft(maximum(mx .- mn .+ 1)); gl = P.level_geom(c.pm, lv); bs = base_idx(c, lv)
        gb = P.LevelGeom(gl.level, gl.level_p, (nh, nh, nh), ntuple(a -> gl.rel[a] + (mn[a] - bs[a]), 3), gl.abs0, gl.per)
        cpus = get(ENV, "BL_NOISE_CPUS", ""); oldaff = isempty(cpus) ? nothing : _affinity_all!(cpus)
        fth = FFTW.get_num_threads(); FFTW.set_num_threads(min(Threads.nthreads(), parse(Int, get(ENV, "BL_NOISE_FFTW", "32"))))          # the CPU FFT passes of the noise pipeline (cuFFT is unaffected)
        gpu_n = NOISE_GPU[] && get(ENV, "BL_NOISE_GPU_INPROC", "1") == "1" && c.dev !== nothing && !(c.dev.eng.backend isa KernelAbstractions.CPU)      # BL_NOISE_GPU=1: build the store on the device engine (same bit-exact cells, Float32 pipeline; CPU path stays the reference)
        t0 = time(); R = nothing
        if haskey(CHILD_FILES, lv) && old === nothing
            f = pop!(CHILD_FILES, lv); R = Array{Float32,3}(undef, nh, nh, nh); read!(f, R); rm(f; force=true); gpu_n = false
        end
        if gpu_n && R === nothing
            for attempt in 1:parse(Int, get(ENV, "BL_NOISE_GPU_TRIES", "8"))      # the main thread's dense chain / blocks hold device memory at times: wait and retry before the CPU fallback
                try
                    dev_trim!(c.dev, parse(Float64, get(ENV, "BL_NOISE_GPU_NEED", "10")) * 2.0^30)            # the tile caches may hold the whole pool: evict first
                    BL_RECLAIM[]()          # return the pool's cached (freed) blocks: the hard limit counts reserved, not used, memory (reserved 40 GiB vs used 4 GiB)
                    small = attempt >= 2          # the main thread's chain holds the pool: retry with small slabs / chunks (the engine's default working set is ~4-7 GiB)
                    sxk = small ? max(2, 2 * (Int(floor(5e8 / (nh^2 * 112))) ÷ 2)) : 0; nbk = small ? 8 : 0; sc0 = P.SPLIT_CELLS[]; small && (P.SPLIT_CELLS[] = 1 << 18)
                    try; R = P.level_noise(_store_engine(c.dev.eng), gb; Ts=Float32, Tw=Float32, sx=sxk, nb=nbk, device_gib=parse(Float64, get(ENV, "BL_NOISE_GPU_GIB", "8"))); finally; P.SPLIT_CELLS[] = sc0; end
                    break
                catch e
                    BL_MEMLOG_HOOK[] === nothing || BL_MEMLOG_HOOK[]("noise GPU failure (attempt $attempt): " * dev_cache_report(c.dev))
                    println("[BL noise] level ", lv, ": GPU store build attempt ", attempt, " failed (", first(sprint(showerror, e), 60), ")"); attempt == 1 && println(join(first([string(f) for f in stacktrace(catch_backtrace()) if occursin("Panphasia", string(f))], 8), "\n")); flush(stdout); GC.gc(); BL_RECLAIM[](); sleep(10)
                end
            end
            R === nothing && (gpu_n = false; println("[BL noise] level ", lv, ": falling back to the CPU engine"); flush(stdout))
        end
        R === nothing && (R = P.level_noise(c.e, gb; Ts=Float32, Tw=Float32)); dt = time() - t0; FFTW.set_num_threads(fth); oldaff === nothing || _affinity_restore!(oldaff)
        R isa Array{Float32,3} || (R = Array{Float32,3}(R))
        NOISE_PIN[] === nothing || gpu_n || NOISE_PIN[](R)
        lock(DEVLOCK) do; NSTORES[key] = NStore(mn, nh, R); while sum(sizeof(v.R) for v in values(NSTORES)) > NSTORE_GIB * 2.0^30 && length(NSTORES) > 1; delete!(NSTORES, first(k for k in keys(NSTORES) if k != key)); end; end
        LEVELS_DONE[] = max(LEVELS_DONE[], lv)
        println(Libc.strftime("%H:%M:%S", time()), " [BL noise] level ", lv, ": store ", nh, "^3 = ", round(nh^3 * 4 / 2^30; digits=2), " GiB, generated in ", round(dt; digits=1), " s (", round(nh^3 / dt / 1e6; digits=1), " Mcells/s, ", gpu_n ? "GPU" : string(Threads.nthreads(), " CPU threads"), ")"); flush(stdout)
      end
    end
    nothing
end
noise_store_free!(c::BLCtx) = lock(DEVLOCK) do; for k in collect(keys(NSTORES)); k[1:3] == nskey(c, 0)[1:3] && delete!(NSTORES, k); end; nothing; end
function noise_block(c::BLCtx, d::BLDev, l, cen, nb)                            # the (nb, nb, nb) Float32 noise sub-cube on the device, or nothing (not covered)
    (NOISE_STORE[] && NOISE32[] && d.w.T == Float32) || return nothing
    st = get(NSTORES, nskey(c, l), nothing); st === nothing && return nothing
    ix = cen .- st.lo .+ 1; (all(ix .>= 1) && all(ix .+ (nb - 1) .<= st.n)) || return nothing
    be = d.w.backend; B = KAm.allocate(be, Float32, nb, nb, nb)
    if NOISE_COPY3D[] !== nothing                                               # driver hook: one pinned 3D copy straight from the registered store (about 25 GB/s) instead of host staging
        _tm("noise store -> device", be) do; NOISE_COPY3D[](B, st.R, ix, nb); dsync(be); end
        return B
    end
    _tm("noise store -> device", be) do
        stg = Array{Float32,3}(undef, nb, nb, 16); Bs = KAm.allocate(be, Float32, nb, nb, 16)             # x-slabs of 16 planes: host staging (contiguous) -> device slab -> device sub-range
        for x0 in 0:16:nb-1; s = min(16, nb - x0)
            s == 16 || (stg = Array{Float32,3}(undef, nb, nb, s); KAm.unsafe_free!(Bs); Bs = KAm.allocate(be, Float32, nb, nb, s))
            Threads.@threads for q in 1:s; copyto!(view(stg, :, :, q), view(st.R, ix[3]:ix[3]+nb-1, ix[2]:ix[2]+nb-1, ix[1]+x0+q-1)); end      # strided host gather, one plane per thread
            copyto!(Bs, stg); view(B, :, :, x0+1:x0+s) .= Bs
        end
        KAm.unsafe_free!(Bs)
    end
    B
end
function dev_fields_region(c::BLCtx, d::BLDev, l, lo, hi, kinds)
    n = hi .- lo .+ 1
    l == c.l_base && return dev_base(c, d, l, lo, hi, kinds)
    plo = ntuple(a -> fld(lo[a], 2) - TLO - Seff(c), 3); phi = ntuple(a -> fld(hi[a], 2) + THI + Seff(c), 3); plo, phi = cubify(plo, phi)
    pf = dev_fields_region(c, d, l - 1, plo, phi, kinds)
    nb, cen = noise_geom(c, l, lo, n); gl = P.level_geom(c.pm, l); bs = base_idx(c, l)
    gb = P.LevelGeom(gl.level, gl.level_p, (nb, nb, nb), ntuple(a -> gl.rel[a] + (cen[a] - bs[a]), 3), gl.abs0, gl.per)
    Rb = noise_block(c, d, l, cen, nb)
    Rb !== nothing || (Rb = _tm(() -> (NOISE32[] && d.w.T == Float32 ? P.level_noise(d.eng, gb; Ts=Float32, Tw=Float32, device_out=true, cells=(CELL_CACHE[] ? dev_cells_provider(c, d, l, cen, nb) : nothing)) : P.level_noise(d.eng, gb)), "PANPHASIA noise (cells+FFT)", d.w.backend))
    Rb = Rb isa Array && !(d.w.backend isa KernelAbstractions.CPU) ? dev_up(d, Rb) : (eltype(Rb) == d.w.T ? Rb : _tm(() -> d.w.T.(Rb), "h2d copy", d.w.backend))
    gm("fr: before hp"); hb = dev_hp(c, d, Rb, l, kinds); gm("fr: after hp"); o = ntuple(a -> lo[a] - cen[a], 3)
    if HPLOG[] && HPLOG_N[] < 40                                  # diagnostics (BL_HPLOG=1): rms of the noise block and of the HP contribution of this block, per level
        lock(DEVLOCK) do; HPLOG_N[] += 1; end
        k1_ = first(kinds); hh = hb[k1_][1]; rn = sqrt(sum(abs2, Float64.(Array(Rb))) / length(Rb)); rh = sqrt(sum(abs2, Float64.(Array(hh))) / length(hh))
        println("[BL hp] level ", l, " block lo=", lo, ": noise block rms ", rn, " (n=", size(Rb, 1), "), HP comp1 rms ", rh, ", noise32=", NOISE32[], " cells=", CELL_CACHE[]); flush(stdout)
    end
    KAm.unsafe_free!(Rb); gm("fr: after Rb free")
    lps = Dict(k => dev_lowpass(c, d, pf[k], l, lo, n) for k in kinds); gm("fr: after lowpass"); for k in kinds; foreach(KAm.unsafe_free!, pf[k]); end; gm("fr: after pf free")
    lps0 = HPLOG[] ? Dict(k => [copy(x) for x in lps[k]] for k in kinds) : lps          # diagnostics keep the pure lowpass (the assembly adds in place)
    res = _tm("assembly (lp + hp add)", d.w.backend) do; Dict(k => [(lp .+= view(h, o[3]+1:o[3]+n[3], o[2]+1:o[2]+n[2], o[1]+1:o[1]+n[1]); KAm.unsafe_free!(h); lp) for (lp, h) in zip(lps[k], hb[k])] for k in kinds); end
    gcs()
    if HPLOG[] && HPLOG_N[] <= 40 && l >= c.l_base + 1
        k1_ = first(kinds); a1_ = Float64.(Array(res[k1_][1])); l1_ = Float64.(Array(lps0[k1_][1])); r_ = x -> sqrt(sum(abs2, x .- sum(x) / length(x)) / length(x))
        println("[BL asm] level ", l, " ", string(k1_), " comp1 block ", lo, ": rms(out) ", r_(a1_), ", rms(lowpass) ", r_(l1_), ", rms(out - lowpass) ", sqrt(sum(abs2, a1_ .- l1_) / length(a1_)), ", ; Laplacian-rms of (out-lowpass) = ", (D_ = a1_ .- l1_; sqrt(sum(abs2, D_[1:end-2, 2:end-1, 2:end-1] .+ D_[3:end, 2:end-1, 2:end-1] .+ D_[2:end-1, 1:end-2, 2:end-1] .+ D_[2:end-1, 3:end, 2:end-1] .+ D_[2:end-1, 2:end-1, 1:end-2] .+ D_[2:end-1, 2:end-1, 3:end] .- 6 .* D_[2:end-1, 2:end-1, 2:end-1]) / ((size(D_, 1) - 2) * (size(D_, 2) - 2) * (size(D_, 3) - 2)))), " (n=", n, ")"); flush(stdout)
    end
    res
end
function dev_S_dealiased(d::BLDev, T6)            # DD._S_dealiased_ka with per-task cached plans and timed
    w = d.w; be = w.backend; TT = w.T; N = size(T6[1], 1); M = 3N ÷ 2; tk = tkey()
    xs = KAm.allocate(be, TT, N, N, N); Xs = KAm.allocate(be, Complex{TT}, N ÷ 2 + 1, N, N)
    pfN = cached(() -> prfft(xs), d, (:pS, :fN, N, TT)); pbN = cached(() -> pbrfft(Xs, N), d, (:pS, :bN, N, TT))
    U = KAm.allocate(be, TT, M, M, M); Yb = KAm.zeros(be, Complex{TT}, M ÷ 2 + 1, M, M); pbM = cached(() -> pbrfft(Yb, M), d, (:pS, :bM, M, TT))
    _tm("S dealiased (3/2 pad, 12 FFTs)", be) do; lock(FFTLOCK) do
        # one padded field at a time: SM = t^2 - q, t = u1+u2+u3, q = u1^2+u2^2+u3^2 + 2(u4^2+u5^2+u6^2)  (== DD._S6_k!, 3 M^3 instead of 7)
        SM = KAm.zeros(be, TT, M, M, M); Q = KAm.zeros(be, TT, M, M, M)
        for q in 1:6
            copyto!(xs, T6[q]); KAm.unsafe_free!(T6[q]); mul!(Xs, pfN, xs); fill!(Yb, zero(Complex{TT}))
            DD._launch!(DD._resize_k!, be, size(Xs), Yb, Xs, N, M, true, 1.0 / N^3); _pmul!(U, pbM, Yb)
            if q <= 3; SM .+= U; Q .+= U .* U; else Q .+= TT(2) .* U .* U; end
        end
        KAm.unsafe_free!(U); SM .= SM .* SM .- Q; KAm.unsafe_free!(Q)
        pfM = cached(() -> prfft(SM), d, (:pS, :fM, M, TT)); mul!(Yb, pfM, SM); KAm.unsafe_free!(SM)
        DD._launch!(DD._resize_k!, be, size(Xs), Yb, Xs, N, M, false, 1.0 / M^3)
        S = KAm.allocate(be, TT, N, N, N); _pmul!(S, pbN, Xs); dsync(be); KAm.unsafe_free!(Yb); KAm.unsafe_free!(Xs); KAm.unsafe_free!(xs); S
    end; end
end
function dev_psi2(c::BLCtx, d::BLDev, l, lo, hi)
    n = hi .- lo .+ 1; be = d.w.backend; T = d.w.T
    l == c.l_base && return [dev_up(d, a) for a in base_slice(c, l, lo, hi, :psi2)]
    plo = ntuple(a -> fld(lo[a], 2) - TLO - Seff(c), 3); phi = ntuple(a -> fld(hi[a], 2) + THI + Seff(c), 3); plo, phi = cubify(plo, phi)
    lp = wt("psi2: parent psi2 recursion + lowpass (inclusive)") do; pp = dev_psi2(c, d, l - 1, plo, phi); r = dev_lowpass(c, d, pp, l, lo, n); foreach(KAm.unsafe_free!, pp); r; end
    h1, h2 = h2geom(c, maximum(n)); elo = lo .- h1; ehi = hi .+ h2; E = n[1] + h1 + h2
    T6 = wt("psi2: T chain dev_fields_region(:T) (inclusive)") do; dev_fields_region(c, d, l, elo, ehi, [:T])[:T]; end
    Dx = dev_S_dealiased(d, T6); gcs()                            # consumes (frees) the six T fields one at a time
    X = _tm(() -> dev_rfft(d, Dx), "fft (rfft incl. plan)", be); KAm.unsafe_free!(Dx); _tm(() -> _dl(be, size(X), _bhp_k!, X, E, dxl(c, l), kmaxl(c, l), true), "kernel psi2 (bhp/win/opd)", be); Dh = _tm(() -> dev_irfft(d, X, E), "fft (brfft incl. plan)", be); KAm.unsafe_free!(X)
    w1 = dev_up(d, win1(E)); _tm(() -> _dl(be, size(Dh), _scale_win_k!, Dh, w1, w1, w1), "kernel psi2 (bhp/win/opd)", be)
    Xs = _tm(() -> dev_rfft(d, Dh), "fft (rfft incl. plan)", be); KAm.unsafe_free!(Dh); nz = E ÷ 2 + 1; O = ntuple(_ -> KAm.zeros(be, Complex{T}, nz, E, E), 3)
    _tm(() -> _dl(be, size(Xs), _opd_k!, O, Xs, E, dxl(c, l), d.flt, 0.0, 1.0, 2, false, 3 / 14), "kernel psi2 (bhp/win/opd)", be); KAm.unsafe_free!(Xs)
    for dd in 1:3                                                 # comps along array axes (z, y, x) -> (x, y, z); one output field at a time
        p = _tm(() -> dev_irfft(d, O[dd], E), "fft (brfft incl. plan)", be); KAm.unsafe_free!(O[dd])
        lp[dd] .+= view(p, h1+1:h1+n[3], h1+1:h1+n[2], h1+1:h1+n[1]); KAm.unsafe_free!(p)
    end
    lp
end
win1(E) = [(u = abs(i - (E + 1) / 2) / (E / 2); u <= 0.5 ? 1.0 : stp((u - 0.5) / 0.5)) for i in 1:E]
kernsp_h(c, l, spacing) = lock(() -> get!(() -> kern_sp(c, l, spacing, c.Sr), KERN_CACHE, (objectid(c), -l, spacing, c.Sr)), DEVLOCK)
# --- delta_LEV tile cache for the restricted LEV-1: tiles of TILE^3 fine cells (each evaluated with its own h=32 noise halo), FIFO-evicted (z-slab ordered gather => a slab at a time)
const TILE = 128
const DELTA_TILES = Ref(get(ENV, "BL_DELTA_TILES", "0") == "1")
const TILE_MAX = Ref(parse(Int, get(ENV, "BL_TILEMAX", "96")))
dev_delta_tiled(c::BLCtx, d::BLDev, l, flo, fhi) = lock(() -> _dev_delta_tiled(c, d, l, flo, fhi), DEVLOCK)
function _dev_delta_tiled(c::BLCtx, d::BLDev, l, flo, fhi)        # delta at level l on the cubic box [flo, fhi] (x,y,z), array (z,y,x)
    n = fhi .- flo .+ 1; be = d.w.backend; out = KAm.zeros(be, d.w.T, n[3], n[2], n[1])
    cache = get!(() -> Dict{NTuple{3,Int},Any}(), d.ker, (:dtile, l)); order = get!(() -> NTuple{3,Int}[], d.ker, (:dtile_order, l))
    for tz in fld(flo[3], TILE):fld(fhi[3], TILE), ty in fld(flo[2], TILE):fld(fhi[2], TILE), tx in fld(flo[1], TILE):fld(fhi[1], TILE)
        key = (tx, ty, tz); t = get(cache, key, nothing)
        if t === nothing
            tlo = (tx * TILE, ty * TILE, tz * TILE); t = dev_fields_region(c, d, l, tlo, tlo .+ (TILE - 1), [:delta])[:delta][1]; cache[key] = t; push!(order, key)
        end
        lo_ = (tx * TILE, ty * TILE, tz * TILE); a = max.(lo_, flo); b = min.(lo_ .+ (TILE - 1), fhi)
        copyto!(view(out, a[3]-flo[3]+1:b[3]-flo[3]+1, a[2]-flo[2]+1:b[2]-flo[2]+1, a[1]-flo[1]+1:b[1]-flo[1]+1), view(t, a[3]-lo_[3]+1:b[3]-lo_[3]+1, a[2]-lo_[2]+1:b[2]-lo_[2]+1, a[1]-lo_[1]+1:b[1]-lo_[1]+1))
    end
    while length(order) > TILE_MAX[]; delete!(cache, popfirst!(order)); end
    out
end
# The (1-b) delta_LEV block of the restricted level does not depend on the growth filter: both chains (unfiltered and B_2) need the same 448^3 noise-to-delta work per block.  The windowed (1-b)D box is cached on the host
# (about 45 MB per block, FIFO) under a key that covers everything it depends on, so the second chain skips the dominant cost (23 s per block of the first chain's 27).
const RESTR_SHARE = Ref(get(ENV, "BL_RESTR_SHARE", "1") == "1"); const RESTR_CACHE = Dict{Any,Any}(); const RESTR_ORDER = Any[]; const RESTR_MAX = Ref(parse(Int, get(ENV, "BL_RESTR_MAX", "400")))
function dev_restricted(c::BLCtx, d::BLDev, l, lo, hi)      # device version of restricted_psi_region
    n = hi .- lo .+ 1; g = c.gr; S = c.Sr; be = d.w.backend; T = d.w.T
    glo, ghi = rgeom(c, maximum(n)); elo = lo .- (glo + S); ehi = hi .+ (ghi + S)
    key = (c.mt.levelmax, Tuple(c.mt.lev[c.mt.levelmax].p_abs), c.L, l, lo, hi, S, g, HPSCALE[], NORMK[], T, NOISE32[], (c.tf.u0, c.tf.n, c.tf.lt[1], c.tf.lt[c.tf.n ÷ 2], c.tf.lt[c.tf.n - 100]))      # the kernel table is part of the key (block-local species chains share one process)
    hit = RESTR_SHARE[] ? lock(() -> get(RESTR_CACHE, key, nothing), DEVLOCK) : nothing
    if hit !== nothing
        Dh = wt("restricted: shared (1-b)D box (host -> device)") do; dev_up(d, hit); end; m0 = size(Dh, 1)
    else
        flo = 2 .* elo; fhi = 2 .* ehi .+ 1; flo, fhi = cubify(flo, fhi)
        dL = _tm("restricted: delta_LEV block (inclusive)", d.w.backend) do; DELTA_TILES[] ? dev_delta_tiled(c, d, l + 1, flo, fhi) : dev_fields_region(c, d, l + 1, flo, fhi, [:delta])[:delta][1]; end; nf = size(dL, 1); h = nf ÷ 2
        Dres = KAm.zeros(be, T, h, h, h)
        _tm("restricted: 2x2x2 box mean", be) do; for dz in 0:1, dy in 0:1, dx in 0:1; Dres .+= view(dL, 1+dz:2:nf, 1+dy:2:nf, 1+dx:2:nf); end; Dres ./= 8; end; KAm.unsafe_free!(dL)
        Dlp = dev_conv3(d, Dres, kernsp_h(c, l, dxl(c, l))); m0 = size(Dlp, 1)
        Dh = view(Dres, S+1:S+m0, S+1:S+m0, S+1:S+m0) .- Dlp; dfree(Dlp); KAm.unsafe_free!(Dres)
        w1 = dev_up(d, win1(m0)); _dl(be, size(Dh), _scale_win_k!, Dh, w1, w1, w1)
        if RESTR_SHARE[]
            hostDh = Array(Dh); lock(DEVLOCK) do; RESTR_CACHE[key] = hostDh; push!(RESTR_ORDER, key); while length(RESTR_ORDER) > RESTR_MAX[]; delete!(RESTR_CACHE, popfirst!(RESTR_ORDER)); end; end
        end
    end
    Xs = _tm(() -> dev_rfft(d, Dh), "fft (rfft incl. plan)", be); KAm.unsafe_free!(Dh); O = ntuple(_ -> KAm.zeros(be, Complex{T}, m0 ÷ 2 + 1, m0, m0), 3)
    _tm(() -> _dl(be, size(Xs), _opd_k!, O, Xs, m0, dxl(c, l), d.flt, d.fu0, d.fdu, d.nfl, c.filt !== nothing, 1.0), "kernel restricted (op)", be); KAm.unsafe_free!(Xs)
    hp = _tm(() -> [(r = dev_irfft(d, o, m0); KAm.unsafe_free!(o); r) for o in O], "fft (brfft incl. plan)", be); o0 = ntuple(a -> lo[a] - (elo[a] + S), 3)
    plo = ntuple(a -> fld(lo[a], 2) - TLO - Seff(c), 3); phi = ntuple(a -> fld(hi[a], 2) + THI + Seff(c), 3); plo, phi = cubify(plo, phi)
    pp = dev_fields_region(c, d, l - 1, plo, phi, [:psi])[:psi]; lp = dev_lowpass(c, d, pp, l, lo, n); foreach(KAm.unsafe_free!, pp)
    [(lp[dd] .+= view(hp[dd], o0[3]+1:o0[3]+n[3], o0[2]+1:o0[2]+n[2], o0[1]+1:o0[1]+n[1]); KAm.unsafe_free!(hp[dd]); lp[dd]) for dd in 1:3]
end

# ---- fold-in: ONE block pass for several contexts (species) that differ only in the kernel table (c.tf / d.lt) and the dense base fields.  One noise sub-cube and ONE forward FFT per block and level;
# per species: the hpd kernel with its own table + inverse FFTs, its own low-pass of its own parent field.  (the noise stores are keyed by the hierarchy, not by the kernel table.)
function dev_hp_multi(cs, Rb, l, kinds)         # Vector (per context) of Dict kind -> device arrays; one rfft of Rb for all
    d1 = cs[1].dev; n = size(Rb, 1); be = d1.w.backend; T = d1.w.T
    X = _tm(() -> FFTCACHE[] ? fftx(d1, (:prfft, n, T, typeof(Rb)), () -> prfft(Rb), Rb) : rfft(Rb), "fft (rfft incl. plan)", be); nz = n ÷ 2 + 1
    out = Vector{Any}(undef, length(cs))
    for (si, c) in enumerate(cs)
        d = c.dev; dx = dxl(c, l); km = kmaxl(c, l); fn = HPSCALE[] * (2π)^1.5 / ((n * dx)^1.5 * n^1.5); res = Dict{Symbol,Any}()
        for k in kinds
            no = k == :T ? 6 : k == :delta ? 1 : 3; kind = k == :psi ? 1 : k == :T ? 2 : 3
            Os = ntuple(q -> KAm.zeros(be, Complex{T}, nz, n, n), no)
            _tm(() -> _dl(be, size(X), _hpd_k!, Os, X, n, Val(kind), dx, fn, km, d.lt, c.tf.u0, c.tf.du, c.tf.n, d.flt, d.fu0, d.fdu, d.nfl, c.filt !== nothing), "kernel hpd", be)
            res[k] = _tm("fft (brfft incl. plan)", be) do
                out_ = Any[]
                for o in Os; push!(out_, FFTCACHE[] ? fftx(d1, (:pbrfft1, n, T, typeof(o)), () -> pbrfft(o, n), o) : brfft(o, n)); KAm.unsafe_free!(o); end
                out_
            end
        end
        out[si] = res
    end
    KAm.unsafe_free!(X)
    out
end
function dev_fields_region_multi(cs, l, lo, hi, kinds)      # Vector (per context) of Dict kind -> arrays, same values as dev_fields_region of each context alone
    c = cs[1]; d = c.dev; n = hi .- lo .+ 1
    l == c.l_base && return [dev_base(cc, cc.dev, l, lo, hi, kinds) for cc in cs]
    plo = ntuple(a -> fld(lo[a], 2) - TLO - Seff(c), 3); phi = ntuple(a -> fld(hi[a], 2) + THI + Seff(c), 3); plo, phi = cubify(plo, phi)
    pfs = dev_fields_region_multi(cs, l - 1, plo, phi, kinds)
    nb, cen = noise_geom(c, l, lo, n); gl = P.level_geom(c.pm, l); bs = base_idx(c, l)
    gb = P.LevelGeom(gl.level, gl.level_p, (nb, nb, nb), ntuple(a -> gl.rel[a] + (cen[a] - bs[a]), 3), gl.abs0, gl.per)
    Rb = noise_block(c, d, l, cen, nb)
    Rb !== nothing || (Rb = _tm(() -> P.level_noise(d.eng, gb; Ts=Float32, Tw=Float32, device_out=true), "PANPHASIA noise (cells+FFT)", d.w.backend))
    Rb = Rb isa Array && !(d.w.backend isa KernelAbstractions.CPU) ? dev_up(d, Rb) : (eltype(Rb) == d.w.T ? Rb : d.w.T.(Rb))
    hbs = dev_hp_multi(cs, Rb, l, kinds); o = ntuple(a -> lo[a] - cen[a], 3); KAm.unsafe_free!(Rb)
    res = Vector{Any}(undef, length(cs))
    for (si, cc) in enumerate(cs)
        dd = cc.dev; pf = pfs[si]; hb = hbs[si]
        lps = Dict(k => dev_lowpass(cc, dd, pf[k], l, lo, n) for k in kinds); for k in kinds; foreach(KAm.unsafe_free!, pf[k]); end
        res[si] = _tm("assembly (lp + hp add)", dd.w.backend) do; Dict(k => [(lp .+= view(h, o[3]+1:o[3]+n[3], o[2]+1:o[2]+n[2], o[1]+1:o[1]+n[1]); KAm.unsafe_free!(h); lp) for (lp, h) in zip(lps[k], hb[k])] for k in kinds); end
    end
    gcs()
    res
end
function dev_restricted_multi(cs, l, lo, hi)      # Vector (per context) of the 3 psi1 arrays of the restricted level
    c = cs[1]; d = c.dev; n = hi .- lo .+ 1; S = c.Sr; be = d.w.backend; T = d.w.T
    glo, ghi = rgeom(c, maximum(n)); elo = lo .- (glo + S); ehi = hi .+ (ghi + S)
    flo = 2 .* elo; fhi = 2 .* ehi .+ 1; flo, fhi = cubify(flo, fhi)
    dLs = _tm("restricted: delta_LEV block (inclusive)", be) do; dev_fields_region_multi(cs, l + 1, flo, fhi, [:delta]); end
    plo = ntuple(a -> fld(lo[a], 2) - TLO - Seff(c), 3); phi = ntuple(a -> fld(hi[a], 2) + THI + Seff(c), 3); plo, phi = cubify(plo, phi)
    pps = dev_fields_region_multi(cs, l - 1, plo, phi, [:psi])
    out = Vector{Any}(undef, length(cs))
    for (si, cc) in enumerate(cs)
        dd = cc.dev; dL = dLs[si][:delta][1]; nf = size(dL, 1); h = nf ÷ 2
        Dres = KAm.zeros(be, T, h, h, h)
        for dz in 0:1, dy in 0:1, dx in 0:1; Dres .+= view(dL, 1+dz:2:nf, 1+dy:2:nf, 1+dx:2:nf); end; Dres ./= 8; KAm.unsafe_free!(dL)
        Dlp = dev_conv3(dd, Dres, kernsp_h(cc, l, dxl(cc, l))); m0 = size(Dlp, 1)
        Dh = view(Dres, S+1:S+m0, S+1:S+m0, S+1:S+m0) .- Dlp; dfree(Dlp); KAm.unsafe_free!(Dres)
        w1 = dev_up(dd, win1(m0)); _dl(be, size(Dh), _scale_win_k!, Dh, w1, w1, w1)
        Xs = dev_rfft(dd, Dh); KAm.unsafe_free!(Dh); O = ntuple(_ -> KAm.zeros(be, Complex{T}, m0 ÷ 2 + 1, m0, m0), 3)
        _dl(be, size(Xs), _opd_k!, O, Xs, m0, dxl(cc, l), dd.flt, dd.fu0, dd.fdu, dd.nfl, cc.filt !== nothing, 1.0); KAm.unsafe_free!(Xs)
        hp = [(r = dev_irfft(dd, o, m0); KAm.unsafe_free!(o); r) for o in O]; o0 = ntuple(a -> lo[a] - (elo[a] + S), 3)
        pp = pps[si][:psi]; lp = dev_lowpass(cc, dd, pp, l, lo, n); foreach(KAm.unsafe_free!, pp)
        out[si] = [(lp[q] .+= view(hp[q], o0[3]+1:o0[3]+n[3], o0[2]+1:o0[2]+n[2], o0[1]+1:o0[1]+n[1]); KAm.unsafe_free!(hp[q]); lp[q]) for q in 1:3]
    end
    out
end
