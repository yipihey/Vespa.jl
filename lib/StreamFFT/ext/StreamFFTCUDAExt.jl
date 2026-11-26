# StreamFFTCUDAExt: CUFFT in-core path (A) and the streamed pencil/slab out-of-core path (B).  See ../src/StreamFFT.jl for the design.
#
# Path B data flow (all host buffers are page-locked, all copies are contiguous):
#   pass 1  slabs of s planes along dim 3:   H2D  src[:, :, k0:k1] (staged, converted to T)  ->  embed (zero pad)  ->  CUFFT 2D (dims 1,2; r2c or c2c)
#           ->  device re-blocking  (P1h, P2, s) -> (c, P2, s, nb)   ->  D2H per block into  H(c, P2, n3e, nb)
#   pass 2  one block (c pencils-wide) at a time:  H2D H[:,:,:,b] (one contiguous copy)  ->  zero-embed in dim 3  ->  CUFFT 1D along dim 3
#           ->  for every output: multiply (fused) + resize dims 2,3  ->  CUFFT 1D inverse along dim 3  ->  D2H only the needed planes into Hout_o(c, Q2, m3e, nb_o)
#   pass 3  slabs of s planes of Hout_o:  H2D blocks -> re-assemble rows (resize dim 1) -> CUFFT 2D inverse (c2r) -> crop -> D2H (staged) -> dest
# At least `nslots` CUDA streams run concurrently; the CPU only fills / drains the pinned staging of the slot that is idle.
module StreamFFTCUDAExt
using CUDA, StreamFFT, LinearAlgebra, Printf
using CUDA.CUFFT
import StreamFFT: tophat, Blocked, Engine, Mult, Out, kept_pairs, qtab, mulfac, multcode, multcoef, copyconv!, addstat!, pinned_array
const SF = StreamFFT

# ---------------------------------------------------------------------------------------- CUFFT handle release ordering (the IC-fast "warm-up race")
# CUDA.jl caches cuFFT handles process-wide (CUFFT.idle_handles, keyed by (context, types, dims, region)); a plan's finalizer / unsafe_free! pushes
# its handle back WITHOUT ordering against the plan's stream, and the next plan of the same key — on ANY task / stream — pops it and executes while
# the previous execution may still be running: both use the handle's one internal (auto-allocated) work area.  Reproduced with concurrent tasks
# (scripts/icfast/race_repro.jl, mode fft: the level-26 convolution corrupted at up to 1.9 relative on 2e8 elements; bit-identical with this fix).
# Fix: the release synchronizes the context before the handle becomes reusable.  cuCtxSynchronize is a blocking driver call (no task switch: safe
# inside finalizers).  This is a NEW method (more specific than CUDA.jl's generic HandleCache push!, which it then invokes), not an overwrite.
# STREAMFFT_CUFFT_SAFE_RELEASE=0 restores CUDA.jl's behaviour (tests only).
const CUFFT_SAFE_RELEASE = Ref(true)
const CUFFT_RELEASES = Threads.Atomic{Int}(0)
const _HC = CUDA.APIUtils.HandleCache
_init_safe_release() = (CUFFT_SAFE_RELEASE[] = get(ENV, "STREAMFFT_CUFFT_SAFE_RELEASE", "1") != "0")
function Base.push!(cache::_HC{CUFFT.cufftHandleCacheKey,CUFFT.cufftHandle}, handle::CUFFT.cufftHandle)
    if CUFFT_SAFE_RELEASE[]
        CUDA.cuCtxSynchronize()                       # every stream that may still run an execution of this handle is drained
        Threads.atomic_add!(CUFFT_RELEASES, 1)
    end
    return invoke(push!, Tuple{_HC{K,V},V} where {K,V}, cache, handle)
end

# ---------------------------------------------------------------------------------------- memory helpers
function parse_bytes(s::AbstractString, total)
    m = match(r"^\s*([0-9.]+)\s*(%|[KMGT]i?B?)?\s*$"i, s); m === nothing && return nothing
    v = parse(Float64, m.captures[1]); u = uppercase(something(m.captures[2], ""))
    u == "%" && return floor(Int, v / 100 * total)
    mult = startswith(u, "K") ? 2.0^10 : startswith(u, "M") ? 2.0^20 : startswith(u, "G") ? 2.0^30 : startswith(u, "T") ? 2.0^40 : 1.0
    return floor(Int, v * mult)
end
function default_budget()
    tot = CUDA.total_memory(); avail = CUDA.available_memory()
    hl = get(ENV, "JULIA_CUDA_HARD_MEMORY_LIMIT", ""); lim = isempty(hl) ? tot : something(parse_bytes(hl, tot), tot)
    used = tot - avail
    return max(0, floor(Int, 0.88 * min(avail, lim)))
end
const PINNED = Vector{Tuple{UInt,UInt}}()
function pin(a::AbstractArray)
    CUDA.pin(a); push!(PINNED, (UInt(pointer(a)), UInt(pointer(a)) + UInt(sizeof(a)))); return a
end
function is_pinned(a::AbstractArray)
    p = UInt(pointer(a)); q = p + UInt(sizeof(a))
    filter!(r -> r[2] > r[1], PINNED)
    return any(r -> r[1] <= p && q <= r[2], PINNED)
end
"Pinned host buffer cached in the engine pool (allocated, first-touched in parallel and page-locked ONCE; reused while large enough)."
function acq(e::Engine, tag, ::Type{E}, len::Integer) where {E}
    old = get(e.pool, tag, nothing)
    if old !== nothing && eltype(old) === E && length(old) >= len; return old; end
    old === nothing || (delete!(e.pool, tag); filter!(r -> r[2] > r[1], PINNED))
    t0 = time_ns()
    a = Vector{E}(undef, len)
    nt = max(1, min(e.threads, Threads.nthreads())); ch = cld(len, nt)
    Threads.@threads for t in 1:nt
        lo = (t - 1) * ch + 1; hi = min(len, t * ch); lo <= hi && fill!(view(a, lo:hi), zero(E))
    end
    pin(a); e.pool[tag] = a
    addstat!(e, "pin_alloc_s", (time_ns() - t0) * 1e-9)
    return a
end
sync_all(slots) = foreach(s -> CUDA.synchronize(s.stream), slots)
@inline dptr(a::CuArray, i=1) = pointer(a, i)
h2d!(dst::CuArray, di, src::Array, si, n) = unsafe_copyto!(pointer(dst, di), pointer(src, si), n; async=true)
d2h!(dst::Array, di, src::CuArray, si, n) = unsafe_copyto!(pointer(dst, di), pointer(src, si), n; async=true)

mutable struct Slot
    stream::CuStream
    bufs::Dict{Any,Any}
    pend::Any
end
Slot() = Slot(CuStream(), Dict{Any,Any}(), nothing)
function freeslots!(slots; gc=true)
    for s in slots
        CUDA.synchronize(s.stream)
        for (_, b) in s.bufs, v in values(b); v isa CuArray && CUDA.unsafe_free!(v); end
        empty!(s.bufs)
    end
    gc && (CUDA.reclaim())
end
gpu_cplx(::Type{T}) where {T} = Complex{T}

# ---------------------------------------------------------------------------------------- k tables
dev_q(::Type{T}, P, half) where {T} = CuArray(T.(qtab(P, half)))

# ---------------------------------------------------------------------------------------- output descriptors for pass 2/3
struct OD
    Q::NTuple{3,Int}; code::Int; a::Int; b::Int; coef::Float64
    pairs2::Vector{UnitRange{Int}}; pairs2d::Vector{UnitRange{Int}}
    pairs3::Vector{UnitRange{Int}}; pairs3d::Vector{UnitRange{Int}}
    K1cnt::Int; nbo::Int; o3e::Int; m3e::Int; identity::Bool; zn::Bool
end

function make_od(::Type{T}, o::Out, P, h, real_in, c, prune, plain::Symbol) where {T}
    Q = o.Q === nothing ? P : o.Q
    m = size(o.dest)
    pr1 = kept_pairs(P[1], Q[1], real_in); pr2 = kept_pairs(P[2], Q[2], false); pr3 = kept_pairs(P[3], Q[3], false)
    (!real_in && P[1] != Q[1]) && error("StreamFFT: complex transforms cannot be resized along axis 1")
    K1 = length(pr1[1][1])
    ident = (P == Q) && o.mult.kind === :id && true
    code = multcode(o.mult)
    coef = plain === :fwd ? 1.0 : plain === :inv ? 1.0 / prod(P) : multcoef(o.mult, P, h)
    if plain === :fwd; code = 0; end
    return OD(Q, code, o.mult.a, o.mult.b, coef, [r[1] for r in pr2], [r[2] for r in pr2], [r[1] for r in pr3], [r[2] for r in pr3],
              K1, cld(K1, c), prune ? o.off[3] : 0, prune ? m[3] : Q[3], ident && coef == 1.0 && plain !== :none, o.mult.zeronyq)
end

# ---------------------------------------------------------------------------------------- Path A
function apply_A!(e::Engine{T}, src, outs, P, off, h, filter) where {T}
    t0 = time_ns()
    real_in = eltype(src) <: Real; Ein = real_in ? T : Complex{T}
    n = size(src)
    x = n == P ? CuArray{Ein}(src) : (z = CUDA.zeros(Ein, P...); copyto!(view(z, off[1]+1:off[1]+n[1], off[2]+1:off[2]+n[2], off[3]+1:off[3]+n[3]), CuArray{Ein}(src)); z)
    CUDA.synchronize(); t1 = time_ns()
    Xh = real_in ? (plan_rfft(x) * x) : (plan_fft(x) * x)
    CUDA.unsafe_free!(x)
    q1 = dev_q(T, P[1], real_in); q2 = dev_q(T, P[2], false); q3 = dev_q(T, P[3], false)
    if filter !== nothing
        qs = (qtab(P[1], real_in), qtab(P[2], false), qtab(P[3], false))
        B = Array{T}(undef, length.(qs)...)
        Threads.@threads for k in eachindex(qs[3]); for j in eachindex(qs[2]), i in eachindex(qs[1])
            @inbounds B[i, j, k] = filter(2π * sqrt(qs[1][i]^2 + qs[2][j]^2 + qs[3][k]^2) / h)
        end; end
        Xh .*= CuArray(B)
    end
    CUDA.synchronize(); t2 = time_ns()
    for o in outs
        Q = o.Q === nothing ? P : o.Q; m = o.mult; coef = T(multcoef(m, P, h)); code = multcode(m); ma = m.a; mb = m.b; zn = m.zeronyq; wn = T(m.win); hT = T(h)
        f = (x, a, b, c) -> x * mulfac(T, code, ma, mb, coef, a, b, c, zn) * tophat(T, wn, hT, a, b, c)
        Q1h = real_in ? Q[1] ÷ 2 + 1 : Q[1]
        pr = (kept_pairs(P[1], Q[1], real_in), kept_pairs(P[2], Q[2], false), kept_pairs(P[3], Q[3], false))
        y = (P == Q) ? nothing : CUDA.zeros(Complex{T}, Q1h, Q[2], Q[3])
        if P == Q
            y = f.(Xh, reshape(q1, :, 1, 1), reshape(q2, 1, :, 1), reshape(q3, 1, 1, :))
        else
            for (a1, b1) in pr[1], (a2, b2) in pr[2], (a3, b3) in pr[3]
                view(y, b1, b2, b3) .= f.(view(Xh, a1, a2, a3), reshape(view(q1, a1), :, 1, 1), reshape(view(q2, a2), 1, :, 1), reshape(view(q3, a3), 1, 1, :))
            end
        end
        r = real_in ? (plan_brfft(y, Q[1]) * y) : (plan_bfft!(y) * y)
        mm = size(o.dest)
        cr = r[o.off[1]+1:o.off[1]+mm[1], o.off[2]+1:o.off[2]+mm[2], o.off[3]+1:o.off[3]+mm[3]]
        copyconv!(o.dest, Array(cr); threads=e.threads)
        CUDA.unsafe_free!(y); r === y || CUDA.unsafe_free!(r); CUDA.unsafe_free!(cr)
    end
    CUDA.unsafe_free!(Xh); CUDA.synchronize()
    t3 = time_ns()
    addstat!(e, "A_upload_s", (t1 - t0) * 1e-9); addstat!(e, "A_forward_s", (t2 - t1) * 1e-9); addstat!(e, "A_outputs_s", (t3 - t2) * 1e-9)
    return nothing
end

# ---------------------------------------------------------------------------------------- blocked layout helpers (host)
function block!(H::Vector{Complex{T}}, X::AbstractArray{<:Complex,3}, c, nb) where {T}
    n1, n2, n3 = size(X)
    Threads.@threads for k in 1:n3
        @inbounds for j in 1:n2, b in 1:nb
            i0 = (b - 1) * c; w = min(c, n1 - i0); o = (b - 1) * c * n2 * n3 + (k - 1) * c * n2 + (j - 1) * c
            for i in 1:w; H[o+i] = X[i0+i, j, k]; end
            for i in w+1:c; H[o+i] = zero(Complex{T}); end
        end
    end
end
function deblock!(X::AbstractArray{<:Complex,3}, H::Vector{Complex{T}}, c, nb) where {T}
    n1, n2, n3 = size(X)
    Threads.@threads for k in 1:n3
        @inbounds for j in 1:n2, b in 1:nb
            i0 = (b - 1) * c; w = min(c, n1 - i0); o = (b - 1) * c * n2 * n3 + (k - 1) * c * n2 + (j - 1) * c
            for i in 1:w; X[i0+i, j, k] = H[o+i]; end
        end
    end
end

function k_relayout!(cb, cr, c, P1h, nj, sz, nb)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    n = c * nj * sz * nb
    if idx <= n
        i = (idx - 1) % c + 1; r = (idx - 1) ÷ c
        j = r % nj + 1; r = r ÷ nj; k = r % sz + 1; b = r ÷ sz + 1
        ii = (b - 1) * c + i
        @inbounds cb[idx] = ii <= P1h ? cr[ii + (j - 1) * P1h + (k - 1) * P1h * nj] : zero(eltype(cb))
    end
    return nothing
end
relayout!(cb, cr, c, P1h, nj, sz, nb) = (n = c * nj * sz * nb; @cuda threads=256 blocks=cld(n, 256) k_relayout!(cb, cr, c, P1h, nj, sz, nb))

function k_mul!(y, x, q1, q1off, q2, q3, c, n2, n3, so2, do2, so3, do3, P2, Q2, code, a, b, coef, zn)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= c * n2 * n3
        i = (idx - 1) % c + 1; r = (idx - 1) ÷ c; jj = r % n2; kk = r ÷ n2
        sj = so2 + jj; sk = so3 + kk; dj = do2 + jj; dk = do3 + kk
        T = real(eltype(y))
        @inbounds begin
            v = x[i + sj * c + sk * c * P2]
            f = mulfac(T, code, a, b, coef, q1[q1off + i], q2[sj + 1], q3[sk + 1], zn)
            y[i + dj * c + dk * c * Q2] = v * f
        end
    end
    return nothing
end
function mulresize!(y, x, q1, q1off, q2, q3, c, p2, d2, p3, d3, P2, Q2, code, a, b, coef, zn)
    n2 = length(p2); n3 = length(p3); n = c * n2 * n3
    n == 0 && return
    @cuda threads=256 blocks=cld(n, 256) k_mul!(y, x, q1, q1off, q2, q3, c, n2, n3, first(p2) - 1, first(d2) - 1, first(p3) - 1, first(d3) - 1, P2, Q2, code, a, b, coef, zn)
end

function k_unlayout!(z, cb, c, Q1h, nj, sz, K1)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= Q1h * nj * sz
        ii = (idx - 1) % Q1h + 1; r = (idx - 1) ÷ Q1h; j = r % nj + 1; k = r ÷ nj + 1
        b = (ii - 1) ÷ c; i = (ii - 1) % c + 1
        @inbounds z[idx] = ii <= K1 ? cb[i + (j - 1) * c + (k - 1) * c * nj + b * c * nj * sz] : zero(eltype(z))
    end
    return nothing
end
unlayout!(z, cb, c, Q1h, nj, sz, K1) = (n = Q1h * nj * sz; @cuda threads=256 blocks=cld(n, 256) k_unlayout!(z, cb, c, Q1h, nj, sz, K1))

# ---------------------------------------------------------------------------------------- sizing
function sizing(e::Engine{T}, P, n, ods, real_in) where {T}
    s = sizeof(T); P1h = real_in ? P[1] ÷ 2 + 1 : P[1]
    slotb = e.budget / e.nslots * 0.6
    Qm2 = maximum(od.Q[2] for od in ods); Qm3 = maximum(od.Q[3] for od in ods)
    c = e.chunk > 0 ? min(e.chunk, P1h) : clamp(floor(Int, slotb / (((P[2] * P[3]) + (Qm2 * Qm3)) * 2s * 1.15)), 1, P1h)
    nb = cld(P1h, c)
    return (; c, nb, P1h)
end

# ---------------------------------------------------------------------------------------- pass 1 (forward slabs)
function pass1_fwd!(e::Engine{T}, src, H, P, n, off, real_in, c, nb, P1h, n3e, slots) where {T}
    Ein = real_in ? T : Complex{T}
    planeb = (n[1] * n[2] + P[1] * P[2]) * sizeof(Ein) + (P1h * P[2] + c * nb * P[2]) * 2 * sizeof(T)
    s = e.chunk > 0 ? e.chunk : clamp(floor(Int, e.budget / e.nslots * 0.5 / planeb), 1, n3e)
    padded = n[1] != P[1] || n[2] != P[2]
    off3 = e.prune ? 0 : off[3]                       # src plane k (1..n3) lives at plane off3_eff + k of the stored range
    pl0 = e.prune ? 0 : off[3]
    direct = SF.is_pinned(src) && eltype(src) === Ein && (e.prune || n[3] == P[3])
    stages = direct ? [nothing for _ in slots] : [acq(e, (:stage1, i), Ein, n[1] * n[2] * s) for i in eachindex(slots)]
    nch = cld(n3e, s); ns = length(slots)
    srcv = src
    for ich in 1:nch
        k0 = (ich - 1) * s + 1; k1 = min(n3e, ich * s); sz = k1 - k0 + 1
        slot = slots[mod1(ich, ns)]; stage = stages[mod1(ich, ns)]
        tw = time_ns(); CUDA.synchronize(slot.stream); addstat!(e, "p1_wait_s", (time_ns() - tw) * 1e-9); tw = time_ns()
        # fill stage: planes k0..k1 of the stored range; source plane = k - pl0
        direct || let nxy = n[1] * n[2]
            for kk in 0:sz-1
                ks = k0 + kk - pl0
                dst = view(vec(stage), kk*nxy+1:(kk+1)*nxy)
                if 1 <= ks <= n[3]
                    copyconv!(dst, view(vec(srcv), (ks-1)*nxy+1:ks*nxy); threads=e.threads)
                else
                    fill!(dst, zero(Ein))
                end
            end
        end
        addstat!(e, "p1_fill_s", (time_ns() - tw) * 1e-9)
        CUDA.stream!(slot.stream) do
            B = get!(slot.bufs, sz) do
                din = CuArray{Ein}(undef, n[1], n[2], sz)
                sp = padded ? CUDA.zeros(Ein, P[1], P[2], sz) : din
                cr = CuArray{Complex{T}}(undef, P1h, P[2], sz)
                cb = CUDA.zeros(Complex{T}, c, P[2], sz, nb)
                pl = real_in ? plan_rfft(sp, (1, 2)) : plan_fft(sp, (1, 2))
                (; din, sp, cr, cb, pl)
            end
            direct ? h2d!(B.din, 1, src, (k0 - 1 - pl0) * n[1] * n[2] + 1, n[1] * n[2] * sz) : h2d!(B.din, 1, stage, 1, n[1] * n[2] * sz)
            padded && copyto!(view(B.sp, off[1]+1:off[1]+n[1], off[2]+1:off[2]+n[2], :), B.din)
            mul!(B.cr, B.pl, B.sp)
            relayout!(B.cb, B.cr, c, P1h, P[2], sz, nb)
            for b in 1:nb
                d2h!(H, (b - 1) * c * P[2] * n3e + (k0 - 1) * c * P[2] + 1, B.cb, (b - 1) * c * P[2] * sz + 1, c * P[2] * sz)
            end
        end
    end
    sync_all(slots)
    return nothing
end

# ---------------------------------------------------------------------------------------- pass 2 (pencil blocks along dim 3)
function pass2!(e::Engine{T}, H, Houts, ods, P, c, nb, P1h, n3e, off3e, do_fwd, do_inv, real_in, filter, h, slots; kmul=nothing, ios=1:length(ods), src_fill=nothing) where {T}
    P2, P3 = P[2], P[3]
    q1all = CuArray(T.([i <= length(qtab(P[1], real_in)) ? qtab(P[1], real_in)[i] : 0.0 for i in 1:c*nb]))
    q2 = dev_q(T, P2, false); q3 = dev_q(T, P3, false)
    Qm = ntuple(d -> maximum(od.Q[d] for od in ods), 3)
    padded3 = n3e < P3
    ns = length(slots)
    # acq may return a LARGER pooled buffer from an earlier call: wrap exactly its first c*P2*P3 elements (the pool keeps the parent alive)
    fstage = filter === nothing ? nothing : [unsafe_wrap(Array, pointer(acq(e, (:fstage, i), T, c * P2 * P3)), (c, P2, P3)) for i in eachindex(slots)]
    qh = (qtab(P[1], real_in), qtab(P2, false), qtab(P3, false))
    fwdplan = nothing; bplans = Dict{Any,Any}()
    for b in 1:nb
        slot = slots[mod1(b, ns)]
        if fstage !== nothing
            CUDA.synchronize(slot.stream); fs = fstage[mod1(b, ns)]; i0 = (b - 1) * c
            Threads.@threads for k in 1:P3
                for j in 1:P2, i in 1:c
                    ii = i0 + i
                    @inbounds fs[i, j, k] = ii <= length(qh[1]) ? T(filter(2π * sqrt(qh[1][ii]^2 + qh[2][j]^2 + qh[3][k]^2) / h)) : zero(T)
                end
            end
        end
        CUDA.stream!(slot.stream) do
            B = get!(slot.bufs, :p2) do
                xp = CUDA.zeros(Complex{T}, c, P2, P3)
                yb = CUDA.zeros(Complex{T}, c * Qm[2] * Qm[3])
                (; xp, yb, bp = Dict{Any,Any}(), fb = filter === nothing ? nothing : CuArray{T}(undef, c, P2, P3),
                   fplan = do_fwd ? plan_fft!(xp, (3,)) : nothing)
            end
            if src_fill !== nothing                              # IC-fast 5: the caller produces the (fully transformed) pencil block on this stream
                src_fill(B.xp, (b - 1) * c, c, mod1(b, ns))
            else
                padded3 && do_fwd && fill!(B.xp, 0)
                h2d!(B.xp, off3e * c * P2 + 1, H, (b - 1) * c * P2 * n3e + 1, c * P2 * n3e)
            end
            do_fwd && (B.fplan * B.xp)
            if filter !== nothing
                h2d!(B.fb, 1, fstage[mod1(b, ns)], 1, c * P2 * P3); B.xp .*= B.fb
            end
            q1v = reshape(view(q1all, (b-1)*c+1:b*c), :, 1, 1)
            for (io, od) in enumerate(ods)
                b <= od.nbo || continue
                Q2, Q3 = od.Q[2], od.Q[3]
                code, ma, mb = od.code, od.a, od.b; coef = T(od.coef); zn = od.zn
                trivial = Q2 == P2 && Q3 == P3 && length(od.pairs2) == 1 && length(od.pairs3) == 1 && length(od.pairs2[1]) == P2 && length(od.pairs3[1]) == P3
                if kmul !== nothing                                  # IC-fast 4: the caller's device multiplier (Q == P)
                    y = reshape(view(B.yb, 1:c*P2*P3), c, P2, P3)
                    kmul(ios[io], y, B.xp, (b - 1) * c, c)
                elseif code == 0 && trivial && length(ods) == 1
                    y = B.xp; coef != 1 && (B.xp .*= coef)          # identity operator: scale in place, no copy
                else
                    y = reshape(view(B.yb, 1:c*Q2*Q3), c, Q2, Q3)
                    trivial || fill!(y, 0)
                    for (a2, b2) in zip(od.pairs2, od.pairs2d), (a3, b3) in zip(od.pairs3, od.pairs3d)
                        mulresize!(y, B.xp, q1all, (b - 1) * c, q2, q3, c, a2, b2, a3, b3, P2, Q2, code, ma, mb, coef, zn)
                    end
                end
                if do_inv
                    p = get!(B.bp, (Q2, Q3)) do; plan_bfft!(y, (3,)); end
                    p * y
                end
                if eltype(Houts[io]) === Complex{T}
                    d2h!(Houts[io], (b - 1) * c * Q2 * od.m3e + 1, y, od.o3e * c * Q2 + 1, c * Q2 * od.m3e)
                else                                                 # IC-fast 5: output spectra stored in another precision (converted on the device)
                    yc = get!(slot.bufs, (:yc, eltype(Houts[io]))) do; (; a = CuArray{eltype(Houts[io])}(undef, length(B.yb))); end.a
                    ycv = view(yc, 1:length(y)); ycv .= vec(y)
                    d2h!(Houts[io], (b - 1) * c * Q2 * od.m3e + 1, yc, od.o3e * c * Q2 + 1, c * Q2 * od.m3e)
                end
            end
        end
    end
    sync_all(slots)
    return nothing
end

# ---------------------------------------------------------------------------------------- pass 3 (inverse slabs)
function pass3_inv!(e::Engine{T}, Hout, od::OD, dest, o::Out, c, real_out_ok, slots) where {T}
    Q = od.Q; Q1h = real_out_ok ? Q[1] ÷ 2 + 1 : Q[1]
    m = size(dest); Eout = real_out_ok ? T : Complex{T}
    planeb = (c * od.nbo * Q[2] + Q1h * Q[2]) * 2 * sizeof(T) + (Q[1] * Q[2]) * sizeof(Eout) + m[1] * m[2] * sizeof(Eout)
    s = e.chunk > 0 ? e.chunk : clamp(floor(Int, e.budget / e.nslots * 0.5 / planeb), 1, od.m3e)
    direct3 = SF.is_pinned(dest) && eltype(dest) === Eout && m[1] == Q[1] && m[2] == Q[2] && o.off[3] == od.o3e && dest isa Array
    stages = direct3 ? [nothing for _ in slots] : [acq(e, (:stage3, i), Eout, m[1] * m[2] * s) for i in eachindex(slots)]
    ns = length(slots); nch = cld(od.m3e, s)
    function finish(slot, stage)
        slot.pend === nothing && return
        direct3 && (CUDA.synchronize(slot.stream); slot.pend = nothing; return)
        CUDA.synchronize(slot.stream)
        k0, sz = slot.pend
        # planes of Hout window k -> Q3 plane o3e+k -> dest plane (o3e + k - o.off[3])
        lo = max(k0, o.off[3] - od.o3e + 1); hi = min(k0 + sz - 1, o.off[3] - od.o3e + m[3])
        if hi >= lo
            nxy = m[1] * m[2]
            copyconv!(view(vec(dest), (od.o3e + lo - o.off[3] - 1) * nxy + 1:(od.o3e + hi - o.off[3]) * nxy), view(vec(stage), (lo - k0) * nxy + 1:(hi - k0 + 1) * nxy); threads=e.threads)
        end
        slot.pend = nothing
    end
    for ich in 1:nch
        k0 = (ich - 1) * s + 1; k1 = min(od.m3e, ich * s); sz = k1 - k0 + 1
        slot = slots[mod1(ich, ns)]; stage = stages[mod1(ich, ns)]
        finish(slot, stage)
        CUDA.stream!(slot.stream) do
            B = get!(slot.bufs, (:p3, sz, od.Q, od.nbo, m)) do
                cb = CuArray{Complex{T}}(undef, c, Q[2], sz, od.nbo)
                z = CUDA.zeros(Complex{T}, Q1h, Q[2], sz)
                r = real_out_ok ? CuArray{T}(undef, Q[1], Q[2], sz) : z
                pl = real_out_ok ? plan_brfft(z, Q[1], (1, 2)) : plan_bfft!(z, (1, 2))
                rc = CuArray{Eout}(undef, m[1], m[2], sz)
                (; cb, z, r, pl, rc)
            end
            conv = eltype(Hout) !== Complex{T}
            cbs = conv ? get!(slot.bufs, (:p3s, sz, od.Q, od.nbo, eltype(Hout))) do; (; a = CuArray{eltype(Hout)}(undef, size(B.cb))); end.a : B.cb
            for b in 1:od.nbo
                h2d!(cbs, (b - 1) * c * Q[2] * sz + 1, Hout, (b - 1) * c * Q[2] * od.m3e + (k0 - 1) * c * Q[2] + 1, c * Q[2] * sz)
            end
            conv && (B.cb .= cbs)
            unlayout!(B.z, B.cb, c, Q1h, Q[2], sz, od.K1cnt)
            if real_out_ok
                mul!(B.r, B.pl, B.z)
            else
                B.pl * B.z
            end
            if direct3
                d2h!(dest, (k0 - 1) * m[1] * m[2] + 1, B.r, 1, m[1] * m[2] * sz)
            else
                copyto!(B.rc, view(B.r, o.off[1]+1:o.off[1]+m[1], o.off[2]+1:o.off[2]+m[2], :))
                d2h!(stage, 1, B.rc, 1, m[1] * m[2] * sz)
            end
        end
        slot.pend = (k0, sz)
    end
    for (i, slot) in enumerate(slots); finish(slot, stages[i]); end
    return nothing
end

# ---------------------------------------------------------------------------------------- Path B driver
function apply_B!(e::Engine{T}, src, outs, P, off, h, filter, est) where {T}
    real_in = eltype(src) <: Real; n = size(src)
    ods0 = [make_od(T, o, P, h, real_in, 1, e.prune, :mult) for o in outs]
    sz = sizing(e, P, n, ods0, real_in); c, nb, P1h = sz.c, sz.nb, sz.P1h
    ods = [make_od(T, o, P, h, real_in, c, e.prune, :mult) for o in outs]
    n3e = e.prune ? n[3] : P[3]; off3e = e.prune ? off[3] : 0
    slots = [Slot() for _ in 1:e.nslots]
    e.verbose && @printf("StreamFFT B: P=%s n=%s c=%d nb=%d  budget %.2f GB\n", string(P), string(n), c, nb, e.budget / 2^30)
    t0 = time_ns()
    H = acq(e, :H, Complex{T}, c * P[2] * n3e * nb)
    t1 = time_ns()
    pass1_fwd!(e, src, H, P, n, off, real_in, c, nb, P1h, n3e, slots); freeslots!(slots)
    t2 = time_ns()
    addstat!(e, "B_alloc_pin_s", (t1 - t0) * 1e-9); addstat!(e, "B_pass1_s", (t2 - t1) * 1e-9)
    # output groups bounded by host budget
    hostO = [od.nbo * c * od.Q[2] * od.m3e * 2 * sizeof(T) for od in ods]
    avail = e.host_budget
    ig = 1
    while ig <= length(ods)
        grp = Int[]; tot = 0
        while ig <= length(ods) && (isempty(grp) || (tot + hostO[ig] <= avail && (e.group == 0 || length(grp) < e.group))); push!(grp, ig); tot += hostO[ig]; ig += 1; end
        Houts = [acq(e, (:O, gi), Complex{T}, hostO[i] ÷ (2 * sizeof(T))) for (gi, i) in enumerate(grp)]
        addstat!(e, "B_groups", 1)
        ta = time_ns()
        pass2!(e, H, Houts, ods[grp], P, c, nb, P1h, n3e, off3e, true, true, real_in, filter, h, slots); freeslots!(slots)
        tb = time_ns()
        for (gi, i) in enumerate(grp)
            pass3_inv!(e, Houts[gi], ods[i], outs[i].dest, outs[i], c, real_in, slots); freeslots!(slots)
        end
        tc = time_ns()
        addstat!(e, "B_pass2_s", (tb - ta) * 1e-9); addstat!(e, "B_pass3_s", (tc - tb) * 1e-9)
    end
    freeslots!(slots)
    return nothing
end

"IC-fast 4: Path B with the caller's device multiplier `kmul` (see StreamFFT.spectral_apply!); outputs in groups bounded by the host budget"
function apply_kmul!(e::Engine{T}, src, outs, P, off, h, est, kmul) where {T}
    real_in = eltype(src) <: Real; n = size(src)
    ods0 = [make_od(T, o, P, h, real_in, 1, e.prune, :mult) for o in outs]
    sz = sizing(e, P, n, ods0, real_in); c, nb, P1h = sz.c, sz.nb, sz.P1h
    ods = [make_od(T, o, P, h, real_in, c, e.prune, :mult) for o in outs]
    n3e = e.prune ? n[3] : P[3]; off3e = e.prune ? off[3] : 0
    slots = [Slot() for _ in 1:e.nslots]
    t0 = time_ns()
    H = acq(e, :H, Complex{T}, c * P[2] * n3e * nb)
    t1 = time_ns()
    pass1_fwd!(e, src, H, P, n, off, real_in, c, nb, P1h, n3e, slots); freeslots!(slots; gc=false)
    t2 = time_ns()
    addstat!(e, "B_alloc_pin_s", (t1 - t0) * 1e-9); addstat!(e, "B_pass1_s", (t2 - t1) * 1e-9)
    hostO = [od.nbo * c * od.Q[2] * od.m3e * 2 * sizeof(T) for od in ods]
    ig = 1
    while ig <= length(ods)
        grp = Int[]; tot = 0
        while ig <= length(ods) && (isempty(grp) || (tot + hostO[ig] <= e.host_budget && (e.group == 0 || length(grp) < e.group))); push!(grp, ig); tot += hostO[ig]; ig += 1; end
        Houts = [acq(e, (:O, gi), Complex{T}, hostO[i] ÷ (2 * sizeof(T))) for (gi, i) in enumerate(grp)]
        addstat!(e, "B_groups", 1)
        ta = time_ns()
        pass2!(e, H, Houts, ods[grp], P, c, nb, P1h, n3e, off3e, true, true, real_in, nothing, h, slots; kmul, ios=grp); freeslots!(slots; gc=false)
        tb = time_ns()
        for (gi, i) in enumerate(grp)
            pass3_inv!(e, Houts[gi], ods[i], outs[i].dest, outs[i], c, real_in, slots); freeslots!(slots; gc=false)
        end
        tc = time_ns()
        addstat!(e, "B_pass2_s", (tb - ta) * 1e-9); addstat!(e, "B_pass3_s", (tc - tb) * 1e-9)
    end
    freeslots!(slots)
    return nothing
end

"""IC-fast 5: Path B from a producer of the forward spectrum (no input array, no pass 1): `src_fill(xp, i0, c, slot)` fills each pencil block,
`kmul` maps it per output, the outputs are inverted (pass 2 over dim 3, pass 3 slabs); output spectra in `store` (caller's host vectors, may alias the
producer's storage block for block) or pooled (eltype Complex{Ts}).  Unpruned output layout (c, P2, P3, nb), one output group."""
function apply_fill!(e::Engine{T}, src_fill, outs, P, c, kmul, store, Ts) where {T}
    ods = [make_od(T, o, P, 1.0, true, c, false, :mult) for o in outs]
    P1h = P[1] ÷ 2 + 1; nb = cld(P1h, c)
    slots = [Slot() for _ in 1:e.nslots]
    len = nb * c * P[2] * P[3]
    Houts = store === nothing ? [acq(e, (:O, i), Complex{Ts}, len) for i in eachindex(ods)] : store
    all(length(H) >= len for H in Houts) || error("StreamFFT.spectral_apply_fill!: output store shorter than nb c P2 P3 = $len")
    # (the store should be page-locked for overlap -- StreamFFT.pinned_array or CUDA.pin, e.g. Panphasia's blocked spectra; StreamFFT's registry only knows
    # its own pins, so this is not checked: pageable memory is still correct, cudaMemcpyAsync then stages synchronously)
    t0 = time_ns()
    pass2!(e, nothing, Houts, ods, P, c, nb, P1h, P[3], 0, false, true, true, nothing, 1.0, slots; kmul, ios=1:length(ods), src_fill); freeslots!(slots; gc=false)
    t1 = time_ns()
    for i in eachindex(ods)
        pass3_inv!(e, Houts[i], ods[i], outs[i].dest, outs[i], c, true, slots); freeslots!(slots; gc=false)
    end
    t2 = time_ns()
    addstat!(e, "F_pass2_s", (t1 - t0) * 1e-9); addstat!(e, "F_pass3_s", (t2 - t1) * 1e-9)
    freeslots!(slots)
    return nothing
end

# ---------------------------------------------------------------------------------------- plain transforms
function transform!(e::Engine{T}, path, dir, A, X, n, real_in) where {T}
    dir === :inv && ((A, X) = (X, A))      # inverse is called as (spectrum, out): below A = real/complex field, X = spectrum
    if path == :A
        t0 = time_ns()
        if dir === :fwd
            x = CuArray{real_in ? T : Complex{T}}(A); y = real_in ? plan_rfft(x) * x : plan_fft(x) * x
            copyto!(X, Array(y)); CUDA.unsafe_free!(x); CUDA.unsafe_free!(y)
        else
            y = CuArray{Complex{T}}(X)
            r = real_in ? (plan_brfft(y, n[1]) * y) : (plan_bfft!(y) * y)
            copyto!(A, Array(r) ./ T(prod(n)))
            CUDA.unsafe_free!(y); r === y || CUDA.unsafe_free!(r)
        end
        CUDA.synchronize(); addstat!(e, "A_transform_s", (time_ns() - t0) * 1e-9)
        return nothing
    end
    if dir === :fwd
        B = fft_blocked(e, A, :spec_tmp)
        deblock!(X, B.data, B.c, B.nb)
    else
        P = NTuple{3,Int}(n)
        c, nb = blocking(e, P, real_in)
        Hin = acq(e, :Hin, Complex{T}, c * P[2] * P[3] * nb)
        t0 = time_ns(); block!(Hin, X, c, nb); addstat!(e, "block_s", (time_ns() - t0) * 1e-9)
        ifft_blocked(e, Blocked{T}(Hin, P, c, nb, real_in), A)
    end
    return nothing
end

noprune(e::Engine{T}) where {T} = Engine{T}(e.budget, e.host_budget, :B, e.nslots, e.chunk, false, e.threads, e.verbose, e.stats, :B, e.backend, e.pool, e.group)
function full_od(P, c, nb, P1h, coef, ::Type{T}) where {T}
    OD(P, 0, 0, 0, coef, [1:P[2]], [1:P[2]], [1:P[3]], [1:P[3]], P1h, nb, 0, P[3], coef == 1.0, false)
end
function blocking(e::Engine{T}, P, real_in) where {T}
    P1h = real_in ? P[1] ÷ 2 + 1 : P[1]
    sz = sizing(e, P, P, [full_od(P, 1, 1, P1h, 1.0, T)], real_in)
    return sz.c, sz.nb
end
"Forward transform to the blocked spectrum (pinned, pooled under `tag`): pass 1 (contiguous slabs, 2-D FFT, on-device re-blocking) + pass 2 (contiguous pencil blocks, 1-D FFT)."
function fft_blocked(e::Engine{T}, A, tag) where {T}
    real_in = eltype(A) <: Real; P = NTuple{3,Int}(size(A)); P1h = real_in ? P[1] ÷ 2 + 1 : P[1]
    e.last = :B
    c, nb = blocking(e, P, real_in); eP = noprune(e); slots = [Slot() for _ in 1:e.nslots]
    H = acq(e, :H, Complex{T}, c * P[2] * P[3] * nb); Ho = acq(e, tag, Complex{T}, c * P[2] * P[3] * nb)
    t1 = time_ns()
    pass1_fwd!(eP, A, H, P, P, (0, 0, 0), real_in, c, nb, P1h, P[3], slots); freeslots!(slots); t2 = time_ns()
    pass2!(eP, H, [Ho], [full_od(P, c, nb, P1h, 1.0, T)], P, c, nb, P1h, P[3], 0, true, false, real_in, nothing, 1.0, slots); freeslots!(slots); t3 = time_ns()
    addstat!(e, "fwd_pass1_s", (t2 - t1) * 1e-9); addstat!(e, "fwd_pass2_s", (t3 - t2) * 1e-9)
    return Blocked{T}(Ho, P, c, nb, real_in)
end
"Inverse from a blocked spectrum into `out` (normalised by 1/prod(N)): pass 2 (1-D inverse, contiguous blocks) + pass 3 (contiguous slabs, 2-D inverse)."
function ifft_blocked(e::Engine{T}, B::Blocked, out) where {T}
    P = B.dims; real_in = B.real; c, nb = B.c, B.nb; P1h = real_in ? P[1] ÷ 2 + 1 : P[1]
    e.last = :B; eP = noprune(e); slots = [Slot() for _ in 1:e.nslots]
    Ho = acq(e, :H, Complex{T}, c * P[2] * P[3] * nb)
    od = full_od(P, c, nb, P1h, 1.0 / prod(P), T)
    t1 = time_ns()
    pass2!(eP, B.data, [Ho], [od], P, c, nb, P1h, P[3], 0, false, true, real_in, nothing, 1.0, slots); freeslots!(slots); t2 = time_ns()
    pass3_inv!(eP, Ho, od, out, Out(out), c, real_in, slots); freeslots!(slots); t3 = time_ns()
    addstat!(e, "inv_pass2_s", (t2 - t1) * 1e-9); addstat!(e, "inv_pass3_s", (t3 - t2) * 1e-9)
    return out
end

function __init__()
    _init_safe_release()
    SF.GPU_BACKEND[] = (; functional = () -> CUDA.functional(), default_budget, pin, apply! = (e, path, src, outs, P, off, h, filter, est) ->
        path == :A ? apply_A!(e, src, outs, P, off, h, filter) : apply_B!(e, src, outs, P, off, h, filter, est), apply_kmul! = apply_kmul!, apply_fill! = apply_fill!, transform!, fft_blocked = (e, A, tag) -> fft_blocked(e, A, tag), ifft_blocked = (e, B, out) -> ifft_blocked(e, B, out), is_pinned)
end
end # module
