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

# IC definition option (Tom, 7 Dec 2026; MUSIC [random] nyquist = patch|zero): zero = the Nyquist-plane modes of the patch (any |k_a| = n/2) are set to 0
# instead of keeping the p000 field's raw FFT (patch-geometry dependent).  env PANPHASIA_NYQUIST=zero (read at call time) or `set_nyquist!(:zero)`.
const NYQUIST_ZERO = Ref{Union{Nothing,Bool}}(nothing)
set_nyquist!(m::Symbol) = (m in (:patch, :zero) || error("nyquist $m"); NYQUIST_ZERO[] = (m === :zero); m)
nyquist_zero() = NYQUIST_ZERO[] === nothing ? get(ENV, "PANPHASIA_NYQUIST", "patch") == "zero" : NYQUIST_ZERO[]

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

@kernel function _acc_k!(A0, A1, G, @Const(W), f::Int, @Const(fz), @Const(gz), @Const(fy), @Const(gy), n::Int, zq::Bool)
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
                    A0[kz, ky, xs] = zq ? zero(w) : w; A1[kz, ky, xs] = zero(w)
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
@kernel function _pny_k!(Pny, @Const(W), x0::Int, sx::Int, zq::Bool)
    kz, ky = @index(Global, NTuple)
    @inbounds begin
        s = zero(eltype(Pny))
        for xs in 1:(zq ? 0 : sx)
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


@kernel function _addmag_k!(B0, @Const(BG), j0::Int, @Const(fz), @Const(gz), @Const(fy), @Const(gy), @Const(fx), @Const(gx), n::Int)
    kz, kyl, kx = @index(Global, NTuple)
    ky = j0 + kyl
    @inbounds if !((kz - 1 == n ÷ 2) | (ky - 1 == n ÷ 2) | (kx - 1 == n ÷ 2))
        tx = ComplexF64(fx[kx], SQ3 * gx[kx]); ty = ComplexF64(fy[ky], SQ3 * gy[ky]); tz = ComplexF64(fz[kz], SQ3 * gz[kz])
        tc = tx * ty * tz
        B0[kz, kyl, kx] = B0[kz, kyl, kx] + sqrt(1.0 - abs2(tc)) * BG[kz, kyl, kx]
    end
end
@kernel function _combL_k!(B0, @Const(B1), @Const(Pny), j0::Int, @Const(fx), @Const(gx), n::Int)
    kz, kyl, kx = @index(Global, NTuple)
    ky = j0 + kyl
    @inbounds if !((kz - 1 == n ÷ 2) | (ky - 1 == n ÷ 2))
        if kx - 1 == n ÷ 2
            B0[kz, kyl, kx] = Pny[kz, ky]
        else
            B0[kz, kyl, kx] = fx[kx] * B0[kz, kyl, kx] + ComplexF64(0.0, SQ3 * gx[kx]) * B1[kz, kyl, kx]
        end
    end
end

# CPU FFTW plans: ESTIMATE.  The default MEASURE re-plans every pass-2 block and for some sizes (n = 576, 1120) costs 50-500 s of planning per level (bench_cpu_noise.jl: 576^3 pass 2 = 51 s vs 0.33 s at n = 560).
_pk(be) = be isa KA.CPU ? (; flags=FFTW.ESTIMATE) : (;)
# The pass-2 transform runs over the SLOWEST axis of (nh, b, n) blocks.  FFTW's speed there depends erratically on the block width b: for n = 1120, b = 99 takes 8.7 s per block (140 ns/element), b = 96 0.53 s, b = 100 0.017 s
# (/tmp/fftx2.jl, 48 threads).  On the CPU backend the width is therefore measured once per (n, precision): the candidates up to the memory-derived maximum are timed on a scratch block (the remainder block of the
# loop is timed too) and the fastest per element wins.
const _NB_CACHE = Dict{Tuple{Int,DataType},Int}()
function _tune_nb(n, nb0, Tw)
    get!(_NB_CACHE, (n, Tw)) do
        nh = n ÷ 2 + 1; T = Complex{Tw}
        tm(b) = (A = zeros(T, nh, b, n); p = plan_fft!(A, 3; flags=FFTW.ESTIMATE); p * A; t = time(); p * A; (time() - t) / length(A))
        cands = unique(clamp.(vcat([16, 32, 50, 64, 100], Int.(round.(nb0 .* [1.0, 0.75]))), 1, min(nb0, 100)))
        best = nb0; bt = Inf
        for b in cands
            r = n % b; t = max(tm(b), r == 0 ? 0.0 : tm(r)); t < bt && (bt = t; best = b)
        end
        best
    end
end
_hostbytes(n, nspec=3, Ts=Float64) = nspec * (n ÷ 2 + 1) * Float64(n) * n * 2 * sizeof(Ts)

"""
    level_noise(e::Engine, g::LevelGeom; storage=:auto, nspec=3, sx=0, nb=0, device_gib=30, out=nothing, timer=nothing) -> Array{Float64,3}

The PANPHASIA white noise of one MUSIC level (fill_grid output R, Julia order (z, y, x), no r2c padding) on the backend of `e`.
`Tw = Float32` (device noise, approved by T. Abel): the cell coefficients stay Float64 (same draws, same octree), the Legendre projection / FFTs / combination run in `Tw`; `cells = (F, x0, sx) -> ...` replaces the cell evaluation of the x-slab [x0, x0+sx) (fills the nine (n, n, sx) arrays F; used for cached cell fields); `device_out = true` returns the noise as a `Tw` device array (no host round trip).
`storage = :device | :host | :auto` (spectra on the device if they fit in `device_gib`); `nspec = 3` (A0, A1, G held at once) or 2 (the independent
field in a second sweep: two thirds of the memory, the cells evaluated twice; same result bits); `sx` slab thickness, `nb` ky-block (0: by size).
"""
function level_noise(e::Engine, g::LevelGeom; storage::Symbol=:auto, nspec::Int=3, sx::Int=0, nb::Int=0, device_gib::Real=30, out=nothing, timer=nothing,
                     Ts::Type{<:AbstractFloat}=Float64, invx::Bool=true, Tw::Type{<:AbstractFloat}=Float64, device_out::Bool=false, cells=nothing)
    be = e.backend
    n = g.n[1]
    g.n == (n, n, n) || error("Panphasia: non-cubic patch")
    nh = n ÷ 2 + 1
    T = Complex{Ts}                                     # IC-fast 5: storage type of the three spectra (device arithmetic stays Float64)
    tt(k, t0) = timer === nothing || (timer[k] = get(timer, k, 0.0) + time() - t0)
    storage == :auto && (storage = (be isa KA.CPU || _hostbytes(n, nspec, Ts) <= device_gib * 2^30) ? :device : :host)
    sx = sx > 0 ? sx : clamp(2 * ((Int(floor(4e9 / (n * n * (9 * 8 + 5 * 16 / 2)))) ÷ 2)), 2, 64)
    nb = nb > 0 ? nb : clamp(Int(floor(3e9 / (3 * nh * n * 16))), 1, n)
    nb0 = nb; be isa KA.CPU && (nb = _tune_nb(n, nb0, Tw))
    fzh, gzh = axis_factors(n, nh); fn, gn = axis_factors(n)
    fac = (_to_dev(be, fzh), _to_dev(be, gzh), _to_dev(be, fn), _to_dev(be, gn))
    dev = storage == :device
    alloc() = dev ? KA.allocate(be, T, nh, n, n) : pin!(be, Array{T,3}(undef, nh, n, n))
    Pny = KA.zeros(be, T, nh, n)
    A0 = alloc(); A1 = alloc()
    if nspec == 3
        AG = alloc()
        t0 = time(); _pass1!(e, g, (A0, A1, AG), Pny, fac, sx, dev, timer, :all, Tw, cells); tt("pass1", t0)
        t0 = time(); _pass2!(be, (A0, A1, AG), Pny, fac, n, nb, dev, :all, Tw; invx); tt("pass2", t0)
        dev && (_free(A1); _free(AG)); A1 = nothing; AG = nothing
    else
        t0 = time(); _pass1!(e, g, (A0, A1, nothing), Pny, fac, sx, dev, timer, :legendre, Tw, cells); tt("pass1", t0)
        t0 = time(); _pass2!(be, (A0, A1, nothing), Pny, fac, n, nb, dev, :legendre, Tw); tt("pass2", t0)
        t0 = time(); _pass1!(e, g, (nothing, nothing, A1), Pny, fac, sx, dev, timer, :indep, Tw, cells); tt("pass1b", t0)
        t0 = time(); _pass2!(be, (A0, nothing, A1), Pny, fac, n, nb, dev, :indep, Tw; invx); tt("pass2b", t0)
        dev && _free(A1); A1 = nothing
    end
    _free(Pny)
    invx || return A0                                   # IC-fast 5 hand-off: the spectrum N(kz, ky, kx) itself (see level_spectrum)
    t0 = time(); R = _pass3!(be, A0, n, sx, dev, out, Tw, device_out); tt("pass3", t0)
    dev && _free(A0)
    return R
end

"""
    level_spectrum(e::Engine, g::LevelGeom; nspec=3, sx=0, nb=0, timer=nothing) -> device Array{ComplexF64,3} (n/2+1, n, n)

IC-fast 5 (the spectrum hand-off, docs/zoomlpt/reports/IC_fast5.md): the half spectrum N(k) of the level's white noise (kz the halved axis 1, Julia
(z, y, x) order, unnormalised: noise = brfft(N) / n^3, so rfft(noise) = N up to round-off), i.e. `level_noise` without pass 2's inverse x-FFT and pass 3.
Device storage (the in-core convolution levels).  The out-of-core levels use `level_spectrum_blocked`.
"""
level_spectrum(e::Engine, g::LevelGeom; nspec::Int=3, sx::Int=0, nb::Int=0, timer=nothing) =
    level_noise(e, g; storage=:device, nspec, sx, nb, timer, Ts=Float64, invx=false)

# pass 1: x-slabs -> the (kz, ky)-spectra; which = :all (A0, A1, G), :legendre (A0, A1, Pny), :indep (G only)
function _pass1!(e, g, As, Pny, fac, sx, dev, timer, which, Tw::Type=Float64, cells=nothing)
    be = e.backend; n = g.n[1]; nh = n ÷ 2 + 1; T = Complex{Tw}
    zq = nyquist_zero()
    dfz, dgz, dfn, dgn = fac
    mk(s) = (F = [KA.allocate(be, Float64, n, n, s) for _ in 1:9], W = KA.allocate(be, T, nh, n, s),
             S = [As[k] === nothing ? nothing : KA.allocate(be, T, nh, n, s) for k in 1:3],
             Fw = Tw == Float64 ? nothing : KA.allocate(be, Tw, n, n, s), pf = plan_rfft(KA.allocate(be, Tw, n, n, s), (1, 2); _pk(be)...))
    B = mk(sx); tcell = 0.0; tfft = 0.0
    fs = which == :all ? (1:9) : which == :legendre ? (1:8) : (9:9)
    for x0 in 0:sx:n-1
        s = min(sx, n - x0)
        s != size(B.W, 3) && (B = mk(s))
        tc = time(); cells === nothing ? cell_fields!(B.F, e, g, x0, s) : cells(B.F, x0, s); KA.synchronize(be); tcell += time() - tc
        S0 = something(B.S[1], B.W); S1 = something(B.S[2], B.W); SG = something(B.S[3], B.W)
        tf = time()
        for f in fs
            if B.Fw === nothing; mul!(B.W, B.pf, B.F[f]); else; B.Fw .= B.F[f]; mul!(B.W, B.pf, B.Fw); end
            _acc_k!(be)(S0, S1, SG, B.W, f, dfz, dgz, dfn, dgn, n, zq; ndrange=size(B.W))
            f == 1 && _pny_k!(be)(Pny, B.W, x0, s, zq; ndrange=(nh, n))
        end
        KA.synchronize(be); tfft += time() - tf
        off = nh * n * x0 + 1; len = nh * n * s
        for k in 1:3
            As[k] === nothing && continue
            _put!(be, As[k], off, B.S[k], len)
            KA.synchronize(be)
        end
    end
    timer === nothing || (timer["pan_cells"] = get(timer, "pan_cells", 0.0) + tcell; timer["p1_fft"] = get(timer, "p1_fft", 0.0) + tfft)
    return nothing
end
# pass 2: ky-blocks, FFT over x and the combination; which = :all, :legendre (A0 <- f_x A0 + sqrt3 g_x A1, kx spectral), :indep (A0 += K G, inverse over x)
function _pass2!(be, As, Pny, fac, n, nb, dev, which, Tw::Type=Float64; invx::Bool=true)
    nh = n ÷ 2 + 1; T = Complex{Tw}
    dfz, dgz, dfn, dgn = fac
    use = [As[k] !== nothing for k in 1:3]
    Ts = eltype(something(As...))
    mk(b) = (B = [use[k] ? KA.allocate(be, T, nh, b, n) : nothing for k in 1:3], h = (dev || !(be isa KA.CPU)) ? nothing : Array{Ts,3}(undef, nh, b, n),
             stg = (dev || be isa KA.CPU || Ts == T) ? nothing : KA.allocate(be, Ts, nh, b, n))
    W = mk(nb)
    for j0 in 0:nb:n-1
        b = min(nb, n - j0)
        b != size(something(W.B[1], W.B[3]), 2) && (W = mk(b))
        for k in 1:3
            use[k] || continue
            (which == :indep && k == 1) && continue                       # A0 is already kx-spectral
            dev ? _gather_k!(be)(W.B[k], As[k], j0; ndrange=size(W.B[k])) : _blk_h2dc!(be, W.B[k], As[k], j0, W.h, W.stg)
            plan_fft!(W.B[k], 3; _pk(be)...) * W.B[k]
        end
        if which == :indep
            dev ? _gather_k!(be)(W.B[1], As[1], j0; ndrange=size(W.B[1])) : _blk_h2dc!(be, W.B[1], As[1], j0, W.h, W.stg)
            _addmag_k!(be)(W.B[1], W.B[3], j0, dfz, dgz, dfn, dgn, dfn, dgn, n; ndrange=size(W.B[1]))
        elseif which == :legendre
            _combL_k!(be)(W.B[1], W.B[2], Pny, j0, dfn, dgn, n; ndrange=size(W.B[1]))
        else
            _comb_k!(be)(W.B[1], W.B[2], W.B[3], Pny, j0, dfz, dgz, dfn, dgn, dfn, dgn, n; ndrange=size(W.B[1]))
        end
        (which == :legendre || !invx) || (plan_bfft!(W.B[1], 3; _pk(be)...) * W.B[1])
        KA.synchronize(be)
        dev ? _scatter_k!(be)(As[1], W.B[1], j0; ndrange=size(W.B[1])) : _blk_d2hc!(be, As[1], W.B[1], j0, W.h, W.stg)
    end
    KA.synchronize(be)
    foreach(x -> x === nothing || _free(x), W.B); W.stg === nothing || _free(W.stg)
    return nothing
end
# pass 3: x-slabs, inverse FFT over (z, y), times 1/n^3
function _pass3!(be, A0, n, sx, dev, out, Tw::Type=Float64, device_out::Bool=false)
    nh = n ÷ 2 + 1; T = Complex{Tw}
    R = out !== nothing ? out : device_out ? KA.allocate(be, Tw, n, n, n) : pin!(be, Array{Tw,3}(undef, n, n, n))
    mk(s) = (S = KA.allocate(be, T, nh, n, s), Y = KA.allocate(be, Tw, n, n, s),
)
    B = mk(sx); pb = plan_brfft(B.S, n, (1, 2); _pk(be)...)
    nrm = 1.0 / (Float64(n)^3)
    for x0 in 0:sx:n-1
        s = min(sx, n - x0)
        s != size(B.S, 3) && (B = mk(s); pb = plan_brfft(B.S, n, (1, 2); _pk(be)...))
        off = nh * n * x0 + 1; len = nh * n * s
        _get!(be, B.S, A0, off, len); KA.synchronize(be)
        mul!(B.Y, pb, B.S)
        _scale_k!(be)(B.Y, nrm; ndrange=length(B.Y))
        KA.synchronize(be)
        copyto!(R, n * n * x0 + 1, B.Y, 1, n * n * s); KA.synchronize(be)
    end
    _free(B.S); _free(B.Y)
    return R
end
"ky-block j0 of the host spectrum A -> device block B (CPU backend: staged copy; CUDA: one strided 3-D memcpy, PanphasiaCUDAExt)"
_blk_h2d!(be, B, A, j0, h) = (_host_gather!(h, A, j0); copyto!(B, h); KA.synchronize(be))
_blk_d2h!(be, A, B, j0, h) = (copyto!(h, B); KA.synchronize(be); _host_scatter!(A, h, j0))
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

# IC-fast 5: copies between the (Float64) device work arrays and spectra stored in another precision (Float32 noise spectra, approved by T. Abel)
@kernel function _cvt_k!(D, @Const(S))
    i = @index(Global, Linear)
    @inbounds D[i] = S[i]
end
@kernel function _cpoff_k!(D, doff::Int, @Const(S), soff::Int)
    i = @index(Global, Linear)
    @inbounds D[doff+i] = S[soff+i]
end
const _STG = Dict{Any,Any}()          # device staging buffers for host spectra of another precision, by (backend, eltype)
function _stage(be, ::Type{E}, len) where {E}
    k = (typeof(be), E); b = get(_STG, k, nothing)
    (b === nothing || length(b) < len) && (b === nothing || _free(b); b = KA.allocate(be, E, len); _STG[k] = b)
    return b
end
release_staging!() = (foreach(_free, values(_STG)); empty!(_STG); nothing)
"A[off : off+len-1] = S[1:len] (S a device work array; A device or host storage, any complex precision)"
function _put!(be, A, off, S, len)
    if eltype(A) == eltype(S) || be isa KA.CPU
        copyto!(A, off, S, 1, len)
    elseif !(A isa Array)
        _cpoff_k!(be)(A, off - 1, S, 0; ndrange=len)
    else
        st = _stage(be, eltype(A), len); _cvt_k!(be)(st, S; ndrange=len); KA.synchronize(be); copyto!(A, off, st, 1, len)
    end
    return A
end
"S[1:len] = A[off : off+len-1]"
function _get!(be, S, A, off, len)
    if eltype(A) == eltype(S) || be isa KA.CPU
        copyto!(S, 1, A, off, len)
    elseif !(A isa Array)
        _cpoff_k!(be)(S, 0, A, off - 1; ndrange=len)
    else
        st = _stage(be, eltype(A), len); copyto!(st, 1, A, off, len); _cvt_k!(be)(S, st; ndrange=len)
    end
    return S
end
_blk_h2dc!(be, B, A, j0, h, stg) = stg === nothing ? _blk_h2d!(be, B, A, j0, h) : (_blk_h2d!(be, stg, A, j0, h); _cvt_k!(be)(B, stg; ndrange=length(B)); KA.synchronize(be); B)
_blk_d2hc!(be, A, B, j0, h, stg) = stg === nothing ? _blk_d2h!(be, A, B, j0, h) : (_cvt_k!(be)(stg, B; ndrange=length(B)); KA.synchronize(be); _blk_d2h!(be, A, stg, j0, h))
