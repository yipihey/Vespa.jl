# build.jl — RNG_panphasia::fill_grid's spectral build (MUSIC2-deep random_panphasia.cc) streamed in x-slabs, on any KA backend.
#
# MUSIC holds the nine cell-property fields of the whole padded patch in five Float64 arrays (two passes of the cell evaluation), forward-FFTs
# them, and forms  N(k) = sum_f K_f(k) F_f(k)  with  K_{ox,oy,oz} = prod_a (sqrt3 g_a)^{o_a} f_a^{1-o_a}  (f = sinc, g = i (a cos a - sin a)/a^2,
# a = pi k_a / n) and  K_indep = sqrt(1 - |prod_a (f_a + sqrt3 g_a)|^2);  Nyquist modes (any |k_a| = n/2) keep the p000 field's raw FFT;
# then noise = IFFT(N) / n^3.  The kernels are separable but for the independent field, so here
#   pass 1 (x-slabs):  the nine fields of the slab (cells evaluated ONCE), 2-D FFTs over (z, y), combined into
#                      A0 = sum_{ox=0} h_y h_z F_o,  A1 = sum_{ox=1} h_y h_z F_o,  G = F_indep  (kz, ky spectral; x real), plus the kx = n/2
#                      plane of F_p000 (sum_x (-1)^x);  Nyquist (ky or kz) rows carry F_p000 raw in A0;
#   pass 2 (ky-blocks): 1-D FFTs over x, N = f_x A0 + sqrt3 g_x A1 + K_indep G (kx = n/2: the p000 plane), inverse 1-D FFT over x;
#   pass 3 (x-slabs):  inverse 2-D FFT over (z, y), times 1/n^3.
# The three spectra live on the device when they fit (`storage = :device`), else in host memory (`:host`, ky-blocks/x-slabs staged through
# the device).  Arithmetic: Float64 throughout; differs from MUSIC only by FFT factorisation / summation order (round-off).

"1-D kernel factors of an axis of length n: f[i+1] = sin(a)/a, gi[i+1] = (a cos a - sin a)/a^2 (g = i gi), a = pi k / n, k the signed index of i"
function axis_factors(n::Int, len::Int=n)
    f = ones(Float64, len); gi = zeros(Float64, len)
    for i in 0:len-1
        k = i > n ÷ 2 ? i - n : i
        if k != 0
            a = π * k / n
            f[i+1] = sin(a) / a
            gi[i+1] = (a * cos(a) - sin(a)) / (a * a)
        end
    end
    return f, gi
end

const SQ3 = sqrt(3.0)

@kernel function _acc_k!(A0, A1, G, @Const(W), f::Int, @Const(fz), @Const(gz), @Const(fy), @Const(gy), n::Int)
    kz, ky, xs = @index(Global, NTuple)
    @inbounds begin
        nyq = (kz - 1 == n ÷ 2) | (ky - 1 == n ÷ 2)
        w = W[kz, ky, xs]
        if f == 9
            G[kz, ky, xs] = nyq ? zero(w) : w
        else
            j = f - 1
            ox = j >> 2; oy = (j >> 1) & 1; oz = j & 1
            if nyq
                if f == 1
                    A0[kz, ky, xs] = w; A1[kz, ky, xs] = zero(w)
                end
            else
                hy = oy == 0 ? ComplexF64(fy[ky], 0.0) : ComplexF64(0.0, SQ3 * gy[ky])
                hz = oz == 0 ? ComplexF64(fz[kz], 0.0) : ComplexF64(0.0, SQ3 * gz[kz])
                v = (hy * hz) * w
                if ox == 0
                    A0[kz, ky, xs] = f == 1 ? v : A0[kz, ky, xs] + v
                else
                    A1[kz, ky, xs] = f == 5 ? v : A1[kz, ky, xs] + v
                end
            end
        end
    end
end
@kernel function _pny_k!(Pny, @Const(W), x0::Int, sx::Int)
    kz, ky = @index(Global, NTuple)
    @inbounds begin
        s = zero(eltype(Pny))
        for xs in 1:sx
            s = isodd(x0 + xs - 1) ? s - W[kz, ky, xs] : s + W[kz, ky, xs]
        end
        Pny[kz, ky] += s
    end
end
@kernel function _comb_k!(B0, @Const(B1), @Const(BG), @Const(Pny), j0::Int, @Const(fz), @Const(gz), @Const(fy), @Const(gy), @Const(fx), @Const(gx), n::Int)
    kz, kyl, kx = @index(Global, NTuple)
    ky = j0 + kyl
    @inbounds begin
        if !((kz - 1 == n ÷ 2) | (ky - 1 == n ÷ 2))
            if kx - 1 == n ÷ 2
                B0[kz, kyl, kx] = Pny[kz, ky]
            else
                tx = ComplexF64(fx[kx], SQ3 * gx[kx]); ty = ComplexF64(fy[ky], SQ3 * gy[ky]); tz = ComplexF64(fz[kz], SQ3 * gz[kz])
                tc = tx * ty * tz
                mag = sqrt(1.0 - abs2(tc))
                B0[kz, kyl, kx] = fx[kx] * B0[kz, kyl, kx] + ComplexF64(0.0, SQ3 * gx[kx]) * B1[kz, kyl, kx] + mag * BG[kz, kyl, kx]
            end
        end
    end
end
@kernel function _gather_k!(B, @Const(A), j0::Int)
    kz, kyl, x = @index(Global, NTuple)
    @inbounds B[kz, kyl, x] = A[kz, j0+kyl, x]
end
@kernel function _scatter_k!(A, @Const(B), j0::Int)
    kz, kyl, x = @index(Global, NTuple)
    @inbounds A[kz, j0+kyl, x] = B[kz, kyl, x]
end
@kernel function _scale_k!(Y, s::Float64)
    i = @index(Global, Linear)
    @inbounds Y[i] *= s
end

"pin a host staging buffer (CUDA: page-locked; no-op elsewhere)"
pin!(backend, a) = a

_hostbytes(n) = 3 * (n ÷ 2 + 1) * Float64(n) * n * 16

"""
    level_noise(e::Engine, g::LevelGeom; storage=:auto, sx=0, nb=0, device_gib=30, out=nothing, timer=nothing) -> Array{Float64,3}

The PANPHASIA white noise of one MUSIC level (fill_grid output R, Julia order (z, y, x), no r2c padding) on the backend of `e`.
`storage = :device | :host | :auto` (three spectra on the device if <= `device_gib`); `sx` slab thickness, `nb` ky-block (0: chosen by size).
"""
function level_noise(e::Engine, g::LevelGeom; storage::Symbol=:auto, sx::Int=0, nb::Int=0, device_gib::Real=30, out=nothing, timer=nothing)
    be = e.backend
    n = g.n[1]
    g.n == (n, n, n) || error("Panphasia: non-cubic patch")
    nh = n ÷ 2 + 1
    T = ComplexF64
    tt(k, t0) = timer === nothing || (timer[k] = get(timer, k, 0.0) + time() - t0)
    storage == :auto && (storage = (be isa KA.CPU || _hostbytes(n) <= device_gib * 2^30) ? :device : :host)
    sx = sx > 0 ? sx : clamp(2 * ((Int(floor(4e9 / (n * n * (9 * 8 + 5 * 16 / 2)))) ÷ 2)), 2, 64)
    nb = nb > 0 ? nb : clamp(Int(floor(3e9 / (3 * nh * n * 16))), 1, n)
    fzh, gzh = axis_factors(n, nh); fn, gn = axis_factors(n)
    dfz, dgz, dfn, dgn = _to_dev(be, fzh), _to_dev(be, gzh), _to_dev(be, fn), _to_dev(be, gn)
    dev = storage == :device
    A0 = dev ? KA.allocate(be, T, nh, n, n) : Array{T,3}(undef, nh, n, n)
    A1 = dev ? KA.allocate(be, T, nh, n, n) : Array{T,3}(undef, nh, n, n)
    AG = dev ? KA.allocate(be, T, nh, n, n) : Array{T,3}(undef, nh, n, n)
    Pny = KA.zeros(be, T, nh, n)
    # ---------------- pass 1: x-slabs
    t0 = time()
    F = [KA.allocate(be, Float64, n, n, sx) for _ in 1:9]
    W = KA.allocate(be, T, nh, n, sx); S0 = KA.allocate(be, T, nh, n, sx); S1 = similar(S0); SG = similar(S0)
    hst = dev ? nothing : pin!(be, Array{T,3}(undef, nh, n, sx))
    pf = plan_rfft(F[1], (1, 2))
    tcell = 0.0
    for x0 in 0:sx:n-1
        s = min(sx, n - x0)
        if s != size(F[1], 3)
            F = [KA.allocate(be, Float64, n, n, s) for _ in 1:9]; W = KA.allocate(be, T, nh, n, s); S0 = KA.allocate(be, T, nh, n, s); S1 = similar(S0); SG = similar(S0)
            pf = plan_rfft(F[1], (1, 2)); dev || (hst = pin!(be, Array{T,3}(undef, nh, n, s)))
        end
        tc = time()
        cell_fields!(F, e, g, x0, s)
        tcell += time() - tc
        for f in 1:9
            mul!(W, pf, F[f])
            _acc_k!(be)(S0, S1, SG, W, f, dfz, dgz, dfn, dgn, n; ndrange=size(W))
            f == 1 && _pny_k!(be)(Pny, W, x0, s; ndrange=(nh, n))
        end
        KA.synchronize(be)
        off = nh * n * x0 + 1; len = nh * n * s
        for (A, Sb) in ((A0, S0), (A1, S1), (AG, SG))
            if dev
                copyto!(A, off, Sb, 1, len)
            else
                copyto!(hst, Sb); KA.synchronize(be); copyto!(A, off, hst, 1, len)
            end
        end
    end
    foreach(_free, F); foreach(_free, (W, S0, S1, SG)); F = nothing
    timer === nothing || (timer["pan_cells"] = get(timer, "pan_cells", 0.0) + tcell)
    tt("pass1", t0)
    # ---------------- pass 2: ky-blocks, FFT over x
    t0 = time()
    dfx, dgx = dfn, dgn
    B0 = KA.allocate(be, T, nh, nb, n); B1 = similar(B0); BG = similar(B0)
    hb = dev ? nothing : pin!(be, Array{T,3}(undef, nh, nb, n))
    for j0 in 0:nb:n-1
        b = min(nb, n - j0)
        if b != size(B0, 2)
            B0 = KA.allocate(be, T, nh, b, n); B1 = similar(B0); BG = similar(B0); dev || (hb = pin!(be, Array{T,3}(undef, nh, b, n)))
        end
        for (A, B) in ((A0, B0), (A1, B1), (AG, BG))
            if dev
                _gather_k!(be)(B, A, j0; ndrange=size(B))
            else
                _host_gather!(hb, A, j0); copyto!(B, hb); KA.synchronize(be)
            end
        end
        p3 = plan_fft!(B0, 3)
        p3 * B0; p3 * B1; p3 * BG
        _comb_k!(be)(B0, B1, BG, Pny, j0, dfz, dgz, dfn, dgn, dfx, dgx, n; ndrange=size(B0))
        ip3 = plan_bfft!(B0, 3); ip3 * B0
        KA.synchronize(be)
        if dev
            _scatter_k!(be)(A0, B0, j0; ndrange=size(B0))
        else
            copyto!(hb, B0); KA.synchronize(be); _host_scatter!(A0, hb, j0)
        end
    end
    KA.synchronize(be)
    foreach(_free, (B0, B1, BG, Pny))
    dev && (_free(A1); _free(AG)); A1 = nothing; AG = nothing
    tt("pass2", t0)
    # ---------------- pass 3: x-slabs, inverse FFT over (z, y)
    t0 = time()
    R = out === nothing ? Array{Float64,3}(undef, n, n, n) : out
    Sb = KA.allocate(be, T, nh, n, sx); Y = KA.allocate(be, Float64, n, n, sx)
    hy = pin!(be, Array{Float64,3}(undef, n, n, sx)); hs = dev ? nothing : pin!(be, Array{T,3}(undef, nh, n, sx))
    pb = plan_brfft(Sb, n, (1, 2))
    nrm = 1.0 / (Float64(n)^3)
    for x0 in 0:sx:n-1
        s = min(sx, n - x0)
        if s != size(Sb, 3)
            Sb = KA.allocate(be, T, nh, n, s); Y = KA.allocate(be, Float64, n, n, s); pb = plan_brfft(Sb, n, (1, 2))
            hy = pin!(be, Array{Float64,3}(undef, n, n, s)); dev || (hs = pin!(be, Array{T,3}(undef, nh, n, s)))
        end
        off = nh * n * x0 + 1; len = nh * n * s
        if dev
            copyto!(Sb, 1, A0, off, len)
        else
            copyto!(hs, 1, A0, off, len); copyto!(Sb, hs); KA.synchronize(be)
        end
        mul!(Y, pb, Sb)
        _scale_k!(be)(Y, nrm; ndrange=length(Y))
        KA.synchronize(be)
        copyto!(hy, Y); KA.synchronize(be); copyto!(R, n * n * x0 + 1, hy, 1, n * n * s)
    end
    foreach(_free, (Sb, Y)); dev && _free(A0)
    tt("pass3", t0)
    return R
end
function _host_gather!(hb, A, j0)
    nh, b, n = size(hb)
    Threads.@threads for x in 1:n
        @inbounds for j in 1:b, k in 1:nh; hb[k, j, x] = A[k, j0+j, x]; end
    end
end
function _host_scatter!(A, hb, j0)
    nh, b, n = size(hb)
    Threads.@threads for x in 1:n
        @inbounds for j in 1:b, k in 1:nh; A[k, j0+j, x] = hb[k, j, x]; end
    end
end
