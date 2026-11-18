# cpu_mt.jl — IC-fast 2: a multithreaded CPU 3D FFT that does NOT use FFTW.jl's internal threading (FFTW.jl #236: its Julia task callback crashes or stalls
# above 64 threads on the 128-core EPYC box).  Every thread owns single-threaded FFTW plans (planned with FFTW.set_num_threads(1)); the 3D transform is
#   pass 1: 2D (axes 1, 2) transforms of the z-planes, planes distributed over the threads (static schedule: plane k is always touched by the same thread,
#           so a fresh output is first-touched in that thread's NUMA domain);
#   pass 2: 1D transforms along axis 3, per y-row: the (n1h, n3) row block is copied (the transpose) into a per-thread contiguous buffer, transformed
#           along its second axis, and copied back.
# Same results as FFTW's single-threaded 3D plans up to round-off (a different decomposition of the same DFT).

"per-thread plan cache keyed by (kind, size)"
const _MT_PLANS = Dict{Any,Any}()
const _MT_LOCK = ReentrantLock()
function _mt_plans(key, mk)
    lock(_MT_LOCK) do
        get!(_MT_PLANS, key) do
            old = FFTW.get_num_threads(); FFTW.set_num_threads(1)
            try
                [mk() for _ in 1:Threads.maxthreadid()]
            finally
                FFTW.set_num_threads(old)
            end
        end
    end
end

"split 1:n into `nt` contiguous ranges (static: the same range per thread id every call)"
_ranges(n, nt) = [div((t - 1) * n, nt)+1:div(t * n, nt) for t in 1:nt]

function _pass_z!(X::AbstractArray{Complex{T},3}, fwd::Bool) where {T}
    n1, n2, n3 = size(X); nt = Threads.nthreads()
    bufs = _mt_plans((:zbuf, T, n1, n3), () -> Matrix{Complex{T}}(undef, n1, n3))
    pls = _mt_plans((fwd ? :zf : :zb, T, n1, n3), () -> (B = Matrix{Complex{T}}(undef, n1, n3); fwd ? plan_fft!(B, 2; flags=FFTW.ESTIMATE) : plan_bfft!(B, 2; flags=FFTW.ESTIMATE)))
    rs = _ranges(n2, nt)
    Threads.@threads :static for t in 1:nt
        tid = Threads.threadid(); B = bufs[tid]; p = pls[tid]
        for j in rs[t]
            @inbounds for k in 1:n3, i in 1:n1; B[i, k] = X[i, j, k]; end
            p * B
            @inbounds for k in 1:n3, i in 1:n1; X[i, j, k] = B[i, k]; end
        end
    end
    return X
end

"multithreaded r2c 3D FFT (unnormalised, = rfft(A, 1:3)) into a new array"
function mt_rfft(A::AbstractArray{T,3}) where {T<:Union{Float32,Float64}}
    n1, n2, n3 = size(A); h = n1 ÷ 2 + 1; nt = Threads.nthreads()
    X = Array{Complex{T},3}(undef, h, n2, n3)
    src = _mt_plans((:xyr, T, n1, n2), () -> Matrix{T}(undef, n1, n2))
    dst = _mt_plans((:xyrc, T, n1, n2), () -> Matrix{Complex{T}}(undef, h, n2))
    pls = _mt_plans((:xyrp, T, n1, n2), () -> plan_rfft(Matrix{T}(undef, n1, n2); flags=FFTW.ESTIMATE))
    rs = _ranges(n3, nt)
    Threads.@threads :static for t in 1:nt
        tid = Threads.threadid(); a = src[tid]; b = dst[tid]; p = pls[tid]
        for k in rs[t]
            @inbounds for j in 1:n2, i in 1:n1; a[i, j] = A[i, j, k]; end
            mul!(b, p, a)
            @inbounds for j in 1:n2, i in 1:h; X[i, j, k] = b[i, j]; end
        end
    end
    return _pass_z!(X, true)
end
"multithreaded c2r 3D (unnormalised, = brfft(X, n1, 1:3)); X is not modified"
function mt_brfft(X::AbstractArray{Complex{T},3}, n1::Int) where {T<:Union{Float32,Float64}}
    h, n2, n3 = size(X); nt = Threads.nthreads()
    Y = similar(X)                                            # threaded copy (a serial copy was the c2r floor at 32-64 threads)
    Threads.@threads :static for k in 1:n3; @inbounds for j in 1:n2, i in 1:h; Y[i, j, k] = X[i, j, k]; end; end
    _pass_z!(Y, false)
    out = Array{T,3}(undef, n1, n2, n3)
    src = _mt_plans((:xyc, T, n1, n2), () -> Matrix{Complex{T}}(undef, h, n2))
    dst = _mt_plans((:xyr, T, n1, n2), () -> Matrix{T}(undef, n1, n2))
    pls = _mt_plans((:xybp, T, n1, n2), () -> plan_brfft(Matrix{Complex{T}}(undef, h, n2), n1; flags=FFTW.ESTIMATE))
    rs = _ranges(n3, nt)
    Threads.@threads :static for t in 1:nt
        tid = Threads.threadid(); a = src[tid]; b = dst[tid]; p = pls[tid]
        for k in rs[t]
            @inbounds for j in 1:n2, i in 1:h; a[i, j] = Y[i, j, k]; end
            mul!(b, p, a)                                     # (c2r destroys a: it is refilled per plane)
            @inbounds for j in 1:n2, i in 1:n1; out[i, j, k] = b[i, j]; end
        end
    end
    return out
end
"multithreaded c2c 3D (unnormalised): fwd = fft(A, 1:3), else bfft"
function mt_fft(A::AbstractArray{Complex{T},3}; fwd::Bool=true) where {T<:Union{Float32,Float64}}
    n1, n2, n3 = size(A); nt = Threads.nthreads()
    X = Array{Complex{T},3}(undef, n1, n2, n3)
    buf = _mt_plans((:xyc2, T, n1, n2), () -> Matrix{Complex{T}}(undef, n1, n2))
    pls = _mt_plans((fwd ? :xyf : :xyb, T, n1, n2), () -> (B = Matrix{Complex{T}}(undef, n1, n2); fwd ? plan_fft!(B; flags=FFTW.ESTIMATE) : plan_bfft!(B; flags=FFTW.ESTIMATE)))
    rs = _ranges(n3, nt)
    Threads.@threads :static for t in 1:nt
        tid = Threads.threadid(); B = buf[tid]; p = pls[tid]
        for k in rs[t]
            @inbounds for j in 1:n2, i in 1:n1; B[i, j] = A[i, j, k]; end
            p * B
            @inbounds for j in 1:n2, i in 1:n1; X[i, j, k] = B[i, j]; end
        end
    end
    return _pass_z!(X, fwd)
end
mt_bfft(A) = mt_fft(A; fwd=false)
