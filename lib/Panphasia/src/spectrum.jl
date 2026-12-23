# spectrum.jl — IC-fast 5 (docs/zoomlpt/reports/IC_fast5.md): the spectrum hand-off for the out-of-core convolution levels.
#
# `level_noise` ends with pass 2's inverse x-FFT and pass 3 (inverse (z, y) FFTs) to return the noise array; the convolution's first operation is the forward
# FFT of that array, i.e. N(k) again.  Here the spectra are held in the BLOCKED host layout of StreamFFT Path B (dim 1 = kz split into nb blocks of c rows,
# block b = a contiguous (c, n, n) array, rows beyond n/2+1 zero) and `spec_fill!` produces the pencil block (c, n, n) of N(k) (all three axes spectral) on
# the device, as the input callback of `StreamFFT.spectral_apply_fill!`: the convolution multiplies it by its kernels and inverts it without ever forming
# the noise.  Pass 1 is that of `level_noise` (x-slabs: cells once, 2-D FFTs over (z, y)); with nspec = 2 the Legendre combination over x (the old pass 2)
# is done per kz block here and the independent field G is added in `spec_fill!`; with nspec = 3 the whole combination runs in `spec_fill!`.
# Storage precision `Ts` (Float32 by default: T. Abel, "F32 is plenty for noise"); device arithmetic Float64 as everywhere in Panphasia.

"blocked level spectra: As = (A0, A1[, G]) flat host vectors of nb (c, n, n) blocks; nspec 2: A0 = f_x A0 + sqrt3 g_x A1 (kx spectral), A1 = G (x real)"
mutable struct BlockedSpec{V,B,D}
    be::B; n::Int; nh::Int; c::Int; nb::Int; nspec::Int
    As::Vector{V}; Pny::D; fac::Any; bufs::Dict{Int,Any}
end
blocked_bytes(n, c, nspec, Ts=Float32) = nspec * c * cld(n ÷ 2 + 1, c) * Float64(n) * n * 2 * sizeof(Ts)

@kernel function _relay_k!(D, @Const(S), c::Int, nh::Int)
    kzl, ky, xs, b = @index(Global, NTuple)
    kz = (b - 1) * c + kzl
    @inbounds D[kzl, ky, xs, b] = kz <= nh ? S[kz, ky, xs] : zero(eltype(D))
end
# kz-block versions of _comb_k! / _combL_k! / _addmag_k! (rows i0+1 .. i0+c of the half axis; rows beyond nh are padding -> 0)
@kernel function _combb_k!(B0, @Const(B1), @Const(BG), @Const(Pny), i0::Int, nh::Int, @Const(fz), @Const(gz), @Const(fy), @Const(gy), @Const(fx), @Const(gx), n::Int)
    kzl, ky, kx = @index(Global, NTuple)
    kz = i0 + kzl
    @inbounds if kz > nh
        B0[kzl, ky, kx] = zero(eltype(B0))
    elseif !((kz - 1 == n ÷ 2) | (ky - 1 == n ÷ 2))
        if kx - 1 == n ÷ 2
            B0[kzl, ky, kx] = Pny[kz, ky]
        else
            tx = ComplexF64(fx[kx], SQ3 * gx[kx]); ty = ComplexF64(fy[ky], SQ3 * gy[ky]); tz = ComplexF64(fz[kz], SQ3 * gz[kz])
            tc = tx * ty * tz
            mag = sqrt(1.0 - abs2(tc))
            B0[kzl, ky, kx] = fx[kx] * B0[kzl, ky, kx] + ComplexF64(0.0, SQ3 * gx[kx]) * B1[kzl, ky, kx] + mag * BG[kzl, ky, kx]
        end
    end
end
@kernel function _combLb_k!(B0, @Const(B1), @Const(Pny), i0::Int, nh::Int, @Const(fx), @Const(gx), n::Int)
    kzl, ky, kx = @index(Global, NTuple)
    kz = i0 + kzl
    @inbounds if kz > nh
        B0[kzl, ky, kx] = zero(eltype(B0))
    elseif !((kz - 1 == n ÷ 2) | (ky - 1 == n ÷ 2))
        if kx - 1 == n ÷ 2
            B0[kzl, ky, kx] = Pny[kz, ky]
        else
            B0[kzl, ky, kx] = fx[kx] * B0[kzl, ky, kx] + ComplexF64(0.0, SQ3 * gx[kx]) * B1[kzl, ky, kx]
        end
    end
end
@kernel function _addmagb_k!(B0, @Const(BG), i0::Int, nh::Int, @Const(fz), @Const(gz), @Const(fy), @Const(gy), @Const(fx), @Const(gx), n::Int)
    kzl, ky, kx = @index(Global, NTuple)
    kz = i0 + kzl
    @inbounds if kz <= nh && !((kz - 1 == n ÷ 2) | (ky - 1 == n ÷ 2) | (kx - 1 == n ÷ 2))
        tx = ComplexF64(fx[kx], SQ3 * gx[kx]); ty = ComplexF64(fy[ky], SQ3 * gy[ky]); tz = ComplexF64(fz[kz], SQ3 * gz[kz])
        tc = tx * ty * tz
        B0[kzl, ky, kx] = B0[kzl, ky, kx] + sqrt(1.0 - abs2(tc)) * BG[kzl, ky, kx]
    end
end

"""
    level_spectrum_blocked(e::Engine, g::LevelGeom; c, Ts = Float32, nspec = 2, sx = 0, timer = nothing) -> BlockedSpec

The level's spectra in StreamFFT's blocked layout with `c` rows per block (pinned host memory on CUDA), ready for `spec_fill!`.
Host bytes: `blocked_bytes(n, c, nspec, Ts)` (level 29, n = 3114, nspec 2, Float32: 242 GB).
"""
function level_spectrum_blocked(e::Engine, g::LevelGeom; c::Int, Ts::Type{<:AbstractFloat}=Float32, nspec::Int=2, sx::Int=0, timer=nothing)
    be = e.backend; n = g.n[1]; g.n == (n, n, n) || error("Panphasia: non-cubic patch")
    nh = n ÷ 2 + 1; nb = cld(nh, c); T = ComplexF64; E = Complex{Ts}
    nspec in (2, 3) || error("Panphasia: nspec must be 2 or 3")
    tt(k, t0) = timer === nothing || (timer[k] = get(timer, k, 0.0) + time() - t0)
    sx = sx > 0 ? sx : clamp(2 * ((Int(floor(4e9 / (n * n * (9 * 8 + 5 * 16 / 2)))) ÷ 2)), 2, 64)
    fzh, gzh = axis_factors(n, nh); fn, gn = axis_factors(n)
    fac = (_to_dev(be, fzh), _to_dev(be, gzh), _to_dev(be, fn), _to_dev(be, gn))
    len = c * nb * n * n
    As = [pin!(be, Vector{E}(undef, len)) for _ in 1:nspec]
    Pny = KA.zeros(be, T, nh, n)
    bs = BlockedSpec(be, n, nh, c, nb, nspec, As, Pny, fac, Dict{Int,Any}())
    t0 = time()
    _pass1b!(e, g, bs, nspec == 3 ? (1:9) : (1:8), nspec == 3 ? (1, 2, 3) : (1, 2, 0), sx, timer)
    tt("pass1", t0)
    if nspec == 2
        t0 = time(); _legendre_b!(bs); tt("pass2", t0)
        t0 = time(); _pass1b!(e, g, bs, 9:9, (0, 0, 2), sx, timer); tt("pass1b", t0)       # G -> A1 (x real)
    end
    return bs
end

# pass 1 into the blocked layout: fields fs of each x-slab, accumulated into the slab spectra S0 (ox = 0), S1 (ox = 1), SG; dst[k] = which As receives S_k
function _pass1b!(e, g, bs::BlockedSpec, fs, dst, sx, timer)
    be = e.backend; n = bs.n; nh = bs.nh; c = bs.c; nb = bs.nb; T = ComplexF64; E = eltype(bs.As[1])
    dfz, dgz, dfn, dgn = bs.fac
    need = [dst[k] != 0 for k in 1:3]
    zq = nyquist_zero()
    mk(s) = (F = [KA.allocate(be, Float64, n, n, s) for _ in 1:9], W = KA.allocate(be, T, nh, n, s),
             S = [need[k] ? KA.allocate(be, T, nh, n, s) : nothing for k in 1:3], D = KA.allocate(be, E, c, n, s, nb),
             pf = plan_rfft(KA.allocate(be, Float64, n, n, s), (1, 2)))
    B = mk(sx); tcell = 0.0; tfft = 0.0
    for x0 in 0:sx:n-1
        s = min(sx, n - x0)
        s != size(B.W, 3) && (B = mk(s))
        tc = time(); cell_fields!(B.F, e, g, x0, s); KA.synchronize(be); tcell += time() - tc
        S0 = something(B.S[1], B.W); S1 = something(B.S[2], B.W); SG = something(B.S[3], B.W)
        tf = time()
        for f in fs
            mul!(B.W, B.pf, B.F[f])
            _acc_k!(be)(S0, S1, SG, B.W, f, dfz, dgz, dfn, dgn, n, zq; ndrange=size(B.W))
            f == 1 && _pny_k!(be)(bs.Pny, B.W, x0, s, zq; ndrange=(nh, n))
        end
        KA.synchronize(be); tfft += time() - tf
        for k in 1:3
            need[k] || continue
            _relay_k!(be)(B.D, B.S[k], c, nh; ndrange=size(B.D)); KA.synchronize(be)
            A = bs.As[dst[k]]
            for b in 1:nb
                copyto!(A, (b - 1) * c * n * n + x0 * c * n + 1, B.D, (b - 1) * c * n * s + 1, c * n * s)
            end
            KA.synchronize(be)
        end
    end
    foreach(_free, B.F); _free(B.W); foreach(x -> x === nothing || _free(x), B.S); _free(B.D)
    timer === nothing || (timer["pan_cells"] = get(timer, "pan_cells", 0.0) + tcell; timer["p1_fft"] = get(timer, "p1_fft", 0.0) + tfft)
    return nothing
end

# nspec = 2: A0 <- f_x A0 + sqrt3 g_x A1 over x (kx spectral), block by block
function _legendre_b!(bs::BlockedSpec)
    be = bs.be; n = bs.n; c = bs.c; T = ComplexF64; E = eltype(bs.As[1]); blk = c * n * n
    X0 = KA.allocate(be, T, c, n, n); X1 = KA.allocate(be, T, c, n, n)
    st = E == T ? nothing : KA.allocate(be, E, c, n, n)
    pl = plan_fft!(X0, 3)
    dfz, dgz, dfn, dgn = bs.fac
    for b in 1:bs.nb
        off = (b - 1) * blk + 1
        _ldblk!(be, X0, bs.As[1], off, blk, st); _ldblk!(be, X1, bs.As[2], off, blk, st)
        pl * X0; pl * X1
        _combLb_k!(be)(X0, X1, bs.Pny, (b - 1) * c, bs.nh, dfn, dgn, n; ndrange=size(X0))
        KA.synchronize(be)
        _stblk!(be, bs.As[1], off, X0, blk, st)
    end
    _free(X0); _free(X1); st === nothing || _free(st)
    return nothing
end
_ldblk!(be, X, A, off, len, st) = st === nothing ? (copyto!(X, 1, A, off, len); X) : (copyto!(st, 1, A, off, len); _cvt_k!(be)(X, st; ndrange=len); X)
function _stblk!(be, A, off, X, len, st)
    if st === nothing
        copyto!(A, off, X, 1, len)
    else
        _cvt_k!(be)(st, X; ndrange=len); KA.synchronize(be); copyto!(A, off, st, 1, len)
    end
    KA.synchronize(be)
end

"""
    spec_fill!(bs::BlockedSpec, xp, i0, c, slot)

The pencil block of N(k) with half-axis rows i0+1 .. i0+c (all ky, kx; Float64 complex (c, n, n) device array `xp`), the input callback of
`StreamFFT.spectral_apply_fill!` (runs on the caller's stream; per-slot work buffers).  Reads block i0/c + 1 of the stored spectra only, so the caller may
overwrite that block of `bs.As` with its outputs afterwards (the convolution's output spectra alias the noise spectra).
"""
function spec_fill!(bs::BlockedSpec, xp, i0::Int, c::Int, slot::Int)
    c == bs.c && i0 % c == 0 || error("Panphasia.spec_fill!: block ($i0, $c) does not match the stored blocking (c = $(bs.c))")
    be = bs.be; n = bs.n; T = ComplexF64; E = eltype(bs.As[1]); blk = c * n * n; off = i0 * n * n + 1
    W = get!(bs.bufs, slot) do
        X1 = KA.allocate(be, T, c, n, n); XG = bs.nspec == 3 ? KA.allocate(be, T, c, n, n) : nothing
        (; X1, XG, st = E == T ? nothing : KA.allocate(be, E, c, n, n), pl = plan_fft!(X1, 3), plx = plan_fft!(xp, 3))
    end
    dfz, dgz, dfn, dgn = bs.fac
    if bs.nspec == 2
        _ldblk!(be, xp, bs.As[1], off, blk, W.st)             # f_x A0 + sqrt3 g_x A1 (kx spectral)
        _ldblk!(be, W.X1, bs.As[2], off, blk, W.st); W.pl * W.X1   # G
        _addmagb_k!(be)(xp, W.X1, i0, bs.nh, dfz, dgz, dfn, dgn, dfn, dgn, n; ndrange=size(xp))
    else
        _ldblk!(be, xp, bs.As[1], off, blk, W.st); W.plx * xp
        _ldblk!(be, W.X1, bs.As[2], off, blk, W.st); W.pl * W.X1
        _ldblk!(be, W.XG, bs.As[3], off, blk, W.st); W.pl * W.XG
        _combb_k!(be)(xp, W.X1, W.XG, bs.Pny, i0, bs.nh, dfz, dgz, dfn, dgn, dfn, dgn, n; ndrange=size(xp))
    end
    return xp
end
"free the device work buffers (and drop the host spectra unless `keep`)"
function release!(bs::BlockedSpec; keep::Bool=false)
    for (_, W) in bs.bufs; _free(W.X1); W.XG === nothing || _free(W.XG); W.st === nothing || _free(W.st); end
    empty!(bs.bufs)
    keep || isempty(bs.As) || (empty!(bs.As); _free(bs.Pny))        # (Pny freed once: As emptied marks a released spectrum)
    return nothing
end
"the full half spectrum (nh, n, n) from a BlockedSpec on the host (tests): every block through spec_fill!"
function spectrum_from_blocked(bs::BlockedSpec)
    be = bs.be; n = bs.n; nh = bs.nh; c = bs.c
    N = Array{ComplexF64,3}(undef, nh, n, n); xp = KA.allocate(be, ComplexF64, c, n, n)
    for b in 1:bs.nb
        spec_fill!(bs, xp, (b - 1) * c, c, 1); KA.synchronize(be)
        h = Array(xp); r = (b - 1) * c
        for i in 1:min(c, nh - r); N[r+i, :, :] .= h[i, :, :]; end
    end
    _free(xp); release!(bs; keep=true)
    return N
end
