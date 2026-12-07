# musicconv.jl — IC-fast 2 (docs/zoomlpt/reports/IC_fast2.md): MUSIC's density hierarchy (GenerateDensityHierarchy + coarsen_density +
# normalize_density of the density_only branch, PANPHASIA, Fourier splicing) computed on the device from MUSIC's per-level white noise.
# Included inside `module DeepDisp` (KernelAbstractions helpers).  MUSIC (music2-deep-fast, `[setup] noise_only = yes, noise_dump = <dir>`)
# writes meta.txt (both grid structures), tf1.bin / tf2.bin (the convolution kernels T(k) = sqrt(pnorm) k^(n_s/2) T_tf(k), uniform in log k)
# and noise_LXX.bin (+ .done) level by level, as PANPHASIA produces them; this code convolves each level as soon as its noise exists, for
# every transfer function at once (one noise upload and one forward FFT per level).
#
# Per level (MUSIC densities.cc / convolution_kernel.cc, same order of operations):
#   y = IFFT[ FFT(noise) T(kfac |k|) fftnorm ], DC = 0  (fftnorm = (2pi)^1.5 / sqrt(lx ly lz) / sqrt(nx ny nz), unnormalised FFTs, dc_fix = yes)
#   fft_interpolate(coarse, fine): fine spectrum blended with 8 e^(-i pi/2 (k/nc)) x the coarse spectrum of the overlapping coarse block,
#     weight prod_a Meyer(k_a, nc_a/4); IFFT / (nx ny nz)
#   the unpadded interior is the level's TF-grid data; the padded grid is the next level's coarse grid.
# Then on the host (Float64, deterministic): restriction of the finest level onto lmax-1 (2x2x2 means), cut_patch to the Poisson grid with
# the coarse-mean correction (ascending levels), the top-grid mean subtracted from the top grid, then from every level.
# Device arithmetic: Float32 FFTs and fields (CUDA), Float64 multipliers/blend weights; CPU backend with Float64 arrays = the parity oracle.


# ── ic-l29: the DELTA STORE — disk-backed (mmap) level arrays for the convolution and the restriction pass ─────────────────────────────────────────────
# `ConvStore(dir)` hands out Float64 3-D arrays backed by files in `dir` (NVMe scratch, MAP_SHARED): the pages are file-backed, so resident memory is the working set of the access
# pattern (one level + its parent in the restriction pass), not the hierarchy, and a level is final the moment `music_conv_finish` has cut it.  `alloc(store)` is the `alloc`
# hook of `music_conv` / `music_conv_finish` / `music_conv_fields`; `release!(store, A)` drops the file (the mapping is freed with the array).  The arithmetic is the in-memory
# code's: the results are BIT-IDENTICAL (test_convstore.jl).
mutable struct ConvStore
    dir::String
    files::IdDict{Any,String}
    n::Int
    bytes::Int
    peak::Int
end
function ConvStore(dir::AbstractString)
    mkpath(dir); ConvStore(String(dir), IdDict{Any,String}(), 0, 0, 0)
end
function (st::ConvStore)(kind::Symbol, t::Integer, l::Integer, dims)
    st.n += 1; path = joinpath(st.dir, string(kind, "_t", t, "_l", l, "_", st.n, ".f64"))
    A = open(path, "w+") do io; Mmap.mmap(io, Array{Float64,3}, Tuple(dims); shared=true); end
    st.files[A] = path; st.bytes += 8 * prod(dims); st.peak = max(st.peak, st.bytes)
    return A
end
function release!(st::ConvStore, A)
    path = pop!(st.files, A, nothing); path === nothing && return nothing
    st.bytes -= 8 * length(A); rm(path; force=true); return nothing
end
cleanup!(st::ConvStore) = (for (_, p) in st.files; rm(p; force=true); end; empty!(st.files); st.bytes = 0; nothing)
# hook helpers: `alloc === nothing` = the in-memory behaviour
_dst(alloc, kind, t, l, dims) = alloc === nothing ? Array{Float64,3}(undef, dims...) : alloc(kind, t, l, dims)
_keep(alloc, t, l, A::AbstractArray{Float64,3}) = alloc === nothing ? A : (B = alloc(:data, t, l, size(A)); copyto!(B, A); B)
_is_pad(st::ConvStore, A) = startswith(basename(get(st.files, A, "")), "pad_")

"meta.txt of a MUSIC noise dump"
function noise_meta(dir)
    lines = readlines(joinpath(dir, "meta.txt"))
    kv = Dict{String,String}()
    lev = Dict{Int,Any}()
    for l in lines
        startswith(l, "#") && continue
        t = split(l)
        if t[1] == "L"
            v = parse.(Int, t[2:end]); L_ = v[1]
            lev[L_] = (; tf_off=Tuple(v[2:4]), tf_abs=Tuple(v[5:7]), tf_n=Tuple(v[8:10]), p_off=Tuple(v[11:13]), p_abs=Tuple(v[14:16]), p_n=Tuple(v[17:19]))
        else
            kv[t[1]] = t[2]
        end
    end
    return (; levelmin=parse(Int, kv["levelmin"]), levelmax=parse(Int, kv["levelmax"]), boxlength=parse(Float64, kv["boxlength"]), margin=parse(Int, kv["margin"]), lev)
end

"kernel table (log kmin, log kmax, n; T values) -> (u0, du, logT) for linear interpolation of log T in log k"
function read_tf_table(path)
    io = open(path, "r"); hd = Vector{Float64}(undef, 3); read!(io, hd); n = Int(hd[3])
    t = Vector{Float64}(undef, n); read!(io, t); close(io)
    all(>(0), t) || error("read_tf_table: non-positive kernel values in $path")
    return (; u0=hd[1], du=(hd[2] - hd[1]) / (n - 1), lt=log.(t), n)
end

@inline function _tk_interp(lt, u0, du, n, k)
    u = (log(k) - u0) / du
    u <= 0 && return exp(@inbounds lt[1])
    u >= n - 1 && return exp(@inbounds lt[n])
    i0 = unsafe_trunc(Int, u); t = u - i0
    return exp(@inbounds (1 - t) * lt[i0+1] + t * lt[i0+2])
end

# Y = X * T(kfac |k|) * fftnorm on the r2c half spectrum of an (n1, n2, n3) grid; |k| from the signed integer indices (MUSIC: kz >= 0 half axis is the FIRST
# Julia axis here: Julia's rfft halves axis 1, MUSIC's r2c halves its last (z) axis; the noise arrives in C order, i.e. Julia axes (z, y, x))
@kernel function _conv_k!(Y, @Const(X), n1::Int, n2::Int, n3::Int, kfac::Float64, fftnorm::Float64, @Const(lt), u0::Float64, du::Float64, nt::Int)
    i, j, k = @index(Global, NTuple)
    f1 = i - 1; f2 = j - 1 > n2 ÷ 2 ? j - 1 - n2 : j - 1; f3 = k - 1 > n3 ÷ 2 ? k - 1 - n3 : k - 1
    kv = sqrt(Float64(f3) * f3 + Float64(f2) * f2 + Float64(f1) * f1)          # MUSIC: sqrt(kx^2 + ky^2 + kz^2), x = Julia axis 3
    fac = (i == 1 && j == 1 && k == 1) ? 0.0 : _tk_interp(lt, u0, du, nt, kfac * kv) * fftnorm
    TT = typeof(real(X[1]))
    @inbounds Y[i, j, k] = X[i, j, k] * TT(fac)
end

# IC definition option (Tom, 7 Dec 2026; MUSIC [setup] splice_window): :meyer = MUSIC's linear ramp nu(t) = t (default, bit-faithful), :cinf = the C-infinity step
# s(t) = e^{-1/t} / (e^{-1/t} + e^{-1/(1-t)}) on the same transition band (s(t) + s(1-t) = 1 like nu); env M2G_SPLICE=meyer|cinf (read at module load)
const SPLICE_CINF = Ref{Union{Nothing,Bool}}(nothing)      # nothing = read the env at call time (not at precompile time)
set_splice_window!(w::Symbol) = (w in (:meyer, :cinf) || error("splice window $w"); SPLICE_CINF[] = (w === :cinf); w)
_splice_cinf() = SPLICE_CINF[] === nothing ? get(ENV, "M2G_SPLICE", "meyer") == "cinf" : SPLICE_CINF[]
@inline function _cinf_step(t)
    t <= 0 && return 0.0
    t >= 1 && return 1.0
    a = exp(-1 / t); b = exp(-1 / (1 - t)); return a / (a + b)
end
@inline function _meyer(k, kmax, cinf::Bool=false)
    x = abs(k) / kmax * 2π
    x < 2π / 3 && return 1.0
    x < 4π / 3 && (t = clamp(3x / (2π) - 1, 0.0, 1.0); return cos(0.5π * (cinf ? _cinf_step(t) : t)))
    return 0.0
end
# fine half spectrum (n1 = nz_f/2+1 along the halved Julia axis 1 = MUSIC z): blend with 8 e^{i phase} x coarse (half spectrum of the (nc1..3) block)
@kernel function _splice_k!(F, @Const(C), nf1::Int, nf2::Int, nf3::Int, nc1::Int, nc2::Int, nc3::Int, cinf::Bool)
    i, j, k = @index(Global, NTuple)
    # signed fine frequencies (Julia axis 1 = z half axis, 2 = y, 3 = x)
    fz = i - 1; fy = j - 1 > nf2 ÷ 2 ? j - 1 - nf2 : j - 1; fx = k - 1 > nf3 ÷ 2 ? k - 1 - nf3 : k - 1
    # coarse modes visited by MUSIC: kz in 0..nc/2, ky, kx in (-nc/2, nc/2] (i <= nc/2 positive)
    inz = fz <= nc1 ÷ 2; iny = (fy <= nc2 ÷ 2) & (fy > -(nc2 ÷ 2)) | (fy == nc2 ÷ 2); inx = (fx <= nc3 ÷ 2) & (fx > -(nc3 ÷ 2)) | (fx == nc3 ÷ 2)
    if inz & iny & inx
        b = _meyer(Float64(fx), Float64(nc3 ÷ 4), cinf) * _meyer(Float64(fy), Float64(nc2 ÷ 4), cinf) * _meyer(Float64(fz), Float64(nc1 ÷ 4), cinf)     # MUSIC: nxc / 4 is an int division
        if b > 0
            ci = fz + 1; cj = fy >= 0 ? fy + 1 : fy + nc2 + 1; ck = fx >= 0 ? fx + 1 : fx + nc3 + 1
            ph = -0.5π * (fx / nc3 + fy / nc2 + fz / nc1)
            @inbounds c = C[ci, cj, ck]
            cr = (Float64(real(c)) * cos(ph) - Float64(imag(c)) * sin(ph)) * 8; cim = (Float64(real(c)) * sin(ph) + Float64(imag(c)) * cos(ph)) * 8
            @inbounds f = F[i, j, k]
            TT = typeof(real(f))
            @inbounds F[i, j, k] = Complex{TT}((1 - b) * Float64(real(f)) + b * cr, (1 - b) * Float64(imag(f)) + b * cim)
        end
    end
end
# MUSIC's historic `dc_fix = no` (default for levelmax <= 30 when the conf does not set dc_fix; convolution_kernel.cc:157-170): after the c2r, the constant
# mean = Re(X_0) * fftnorm / N (X_0 = the DC mode of the NOISE spectrum, no transfer function) is added to the first N = nx*ny*nz ENTRIES of the in-place r2c
# layout (rows padded to nzp = 2 (nz/2 + 1)), i.e. to the cells (x, y, z) with (x ny + y) nzp + z < N.  Julia axes (z, y, x).
@kernel function _dcadd_k!(y, mean::Float64, ny::Int, nz::Int, nzp::Int, nelem::Int)
    i, j, k = @index(Global, NTuple)
    if ((k - 1) * ny + (j - 1)) * nzp + (i - 1) < nelem
        @inbounds y[i, j, k] += eltype(y)(mean)
    end
end
@kernel function _scale_k!(A, s::Float64)
    i = @index(Global, Linear)
    @inbounds A[i] = eltype(A)(Float64(A[i]) * s)
end
@kernel function _cblock_k!(dst, @Const(src), o1::Int, o2::Int, o3::Int)
    i, j, k = @index(Global, NTuple)
    @inbounds dst[i, j, k] = src[i+o1, j+o2, k+o3]
end

# IC-fast 4: levels whose in-core Float64 convolution does not fit the device (level 28: the finest padded patch ~1564^3, 31 GB per real array) go through
# StreamFFT Path B with this kernel as the device multiplier of every pencil block.  MUSIC's splice F' = (1 - b) F + b 8 e^{i ph} C with F = FFT(y) and
# y = IFFT[X T fftnorm] is folded into ONE spectrum: F = N X T fftnorm exactly in exact arithmetic (X, T radial: Hermitian), so the spliced level is
# y' = IFFT_unnorm[(1 - b) X T fftnorm + b 8 e^{i ph} C / N] -- no second transform pair of the np^3 grid; the same per-mode Float64 arithmetic otherwise
# (_conv_k! factor, _splice_k! weights / phases).  Round-off differs from the in-core path (different FFT factorisation, one transform pair less).
@kernel function _conv_ooc_k!(Y, @Const(X), i0::Int, P1h::Int, n2::Int, n3::Int, kfac::Float64, fftnorm::Float64, @Const(lt), u0::Float64, du::Float64, nt::Int,
                              splice::Bool, @Const(C), nc1::Int, nc2::Int, nc3::Int, invN::Float64, K2::Int, K3::Int, cinf::Bool)
    il, j, k = @index(Global, NTuple)
    i = i0 + il
    TT = typeof(real(X[1]))
    if i > P1h
        @inbounds Y[il, j, k] = zero(eltype(Y))
    else
        f1 = i - 1; f2 = j - 1 > n2 ÷ 2 ? j - 1 - n2 : j - 1; f3 = k - 1 > n3 ÷ 2 ? k - 1 - n3 : k - 1
        kv = sqrt(Float64(f3) * f3 + Float64(f2) * f2 + Float64(f1) * f1)
        fac = (i == 1 && j == 1 && k == 1) ? 0.0 : _tk_interp(lt, u0, du, nt, kfac * kv) * fftnorm
        @inbounds y = X[il, j, k] * TT(fac)
        if splice
            fz = f1; fy = f2; fx = f3
            inz = fz <= nc1 ÷ 2; iny = (fy <= nc2 ÷ 2) & (fy > -(nc2 ÷ 2)) | (fy == nc2 ÷ 2); inx = (fx <= nc3 ÷ 2) & (fx > -(nc3 ÷ 2)) | (fx == nc3 ÷ 2)
            if inz & iny & inx
                b = _meyer(Float64(fx), Float64(nc3 ÷ 4), cinf) * _meyer(Float64(fy), Float64(nc2 ÷ 4), cinf) * _meyer(Float64(fz), Float64(nc1 ÷ 4), cinf)
                if b > 0
                    ci = fz + 1; cj = fy >= 0 ? fy + 1 : fy + 2K2 + 2; ck = fx >= 0 ? fx + 1 : fx + 2K3 + 2      # IC-fast 5: C cropped to |f| <= K (_conv_crop)
                    ph = -0.5π * (fx / nc3 + fy / nc2 + fz / nc1)
                    @inbounds c = C[ci, cj, ck]
                    cr = (Float64(real(c)) * cos(ph) - Float64(imag(c)) * sin(ph)) * 8; cim = (Float64(real(c)) * sin(ph) + Float64(imag(c)) * cos(ph)) * 8
                    y = Complex{TT}((1 - b) * Float64(real(y)) + b * cr * invN, (1 - b) * Float64(imag(y)) + b * cim * invN)
                end
            end
        end
        @inbounds Y[il, j, k] = y
    end
end
"in-core device bytes of one music_conv level (Float64: x, X, Y, the per-TF y and F, the coarse spectra) and of the carried coarse grids"
_conv_bytes(np, np_prev, nT) = 8 * prod(Float64.(np)) * 5 + 8 * prod(Float64.(np_prev)) * (nT + 1)
"device budget of an in-core music_conv level (env DEEPDISP_CONV_GIB, default 24; 0 forces every level after the top grid out of core)"
_conv_budget() = parse(Float64, get(ENV, "DEEPDISP_CONV_GIB", "24")) * 2^30
const CONV_ENGINE = Ref{Any}(nothing)
"the Float64 StreamFFT engine of the out-of-core convolution (Path B; DEEPDISP_CONV_OOC_GIB device budget, default 20 GiB)"
function _conv_engine()
    CONV_ENGINE[] === nothing && (CONV_ENGINE[] = StreamFFT.Engine(Float64; budget=Int(round(parse(Float64, get(ENV, "DEEPDISP_CONV_OOC_GIB", "20")) * 2^30)),
                                                                host_budget=Int(round(parse(Float64, get(ENV, "DEEPDISP_CONV_HOST_GIB", "200")) * 2^30)), path=:B))
    return CONV_ENGINE[]
end
"the coarse block (MUSIC offsets o, Julia size jc) of a carried coarse grid (device array or, after an out-of-core level, a host Array) on the device"
function _conv_cblock(w, cg, o, jc)
    if cg isa Array
        return _dev(w, cg[o[3]+1:o[3]+jc[1], o[2]+1:o[2]+jc[2], o[1]+1:o[1]+jc[3]])
    end
    cb = KA.allocate(w.backend, eltype(cg), jc...)
    _launch!(_cblock_k!, w.backend, jc, cb, cg, o[3], o[2], o[1])
    return cb
end

# IC-fast 5: the splice reads the coarse spectrum C only where the Meyer weight b > 0, i.e. |f_a| < (2/3) (nc_a / 4) on every axis, so the out-of-core
# path keeps only that corner of C ((K1+1) x (2K2+1) x (2K3+1), ~1/27 of the spectrum; the same values, bit-identical results): level 29's 1557^3 coarse
# block would need 2 x 30 GB of complex Float64 C on the device otherwise.  The block's FFT runs on the device when block + spectrum fit
# (DEEPDISP_CONV_CDEV_GIB, default 12), else out of core (StreamFFT Path B, host spectrum).
"crop half-widths (Julia axes z, y, x) of the splice's coarse spectrum for a coarse block jc"
_conv_K(jc) = ntuple(a -> min(jc[a] ÷ 2, floor(Int, 2 * (jc[a] ÷ 4) / 3) + 1), 3)
@kernel function _ccrop_k!(Cc, @Const(C), K2::Int, K3::Int, n2::Int, n3::Int)
    i, j, k = @index(Global, NTuple)
    fy = j - 1 <= K2 ? j - 1 : j - 2 - 2K2; fx = k - 1 <= K3 ? k - 1 : k - 2 - 2K3
    @inbounds Cc[i, j, k] = C[i, fy >= 0 ? fy + 1 : fy + n2 + 1, fx >= 0 ? fx + 1 : fx + n3 + 1]
end
function _conv_cspec(w, cg, o, jc, K, eng)
    T = w.T; be = w.backend; dims = (K[1] + 1, 2K[2] + 1, 2K[3] + 1)
    Cc = KA.allocate(be, Complex{T}, dims...)
    devb = (8.0 + 8.0) * prod(Float64.(jc)) * sizeof(T) / 8
    if !(cg isa Array) || devb <= parse(Float64, get(ENV, "DEEPDISP_CONV_CDEV_GIB", "12")) * 2^30
        cb = _conv_cblock(w, cg, o, jc)
        C = KA.allocate(be, Complex{T}, jc[1] ÷ 2 + 1, jc[2], jc[3]); mul!(C, plan_rfft(cb), cb); _free!(cb)
        _launch!(_ccrop_k!, be, dims, Cc, C, K[2], K[3], jc[2], jc[3]); _free!(C)
    else
        Ch = StreamFFT.rfft3(eng, cg[o[3]+1:o[3]+jc[1], o[2]+1:o[2]+jc[2], o[1]+1:o[1]+jc[3]])
        h = Array{Complex{T},3}(undef, dims...)
        Threads.@threads for k in 1:dims[3]
            fx = k - 1 <= K[3] ? k - 1 : k - 2 - 2K[3]; ks = fx >= 0 ? fx + 1 : fx + jc[3] + 1
            @inbounds for j in 1:dims[2], i in 1:dims[1]
                fy = j - 1 <= K[2] ? j - 1 : j - 2 - 2K[2]
                h[i, j, k] = Ch[i, fy >= 0 ? fy + 1 : fy + jc[2] + 1, ks]
            end
        end
        Ch = nothing; copyto!(Cc, h)
    end
    return Cc
end

"read a noise dump level (C order [x][y][z_p], Float64) as a Julia (nz, ny, nx) Array{T} (the r2c padding dropped)"
function _read_noise(dir, l, n::NTuple{3,Int}, ::Type{T}) where {T}
    nzp = 2 * (n[3] ÷ 2 + 1)
    raw = Array{Float64,3}(undef, nzp, n[2], n[1])
    open(io -> read!(io, raw), joinpath(dir, @sprintf("noise_L%02d.bin", l)))
    out = Array{T,3}(undef, n[3], n[2], n[1])
    Threads.@threads for x in 1:n[1]
        @inbounds for y in 1:n[2], z in 1:n[3]; out[z, y, x] = T(raw[z, y, x]); end
    end
    return out
end
function _wait_file(f; timeout=4 * 3600, poll=0.5)
    t0 = time()
    while !isfile(f)
        time() - t0 > timeout && error("musicconv: timeout waiting for $f")
        sleep(poll)
    end
end

"""
    music_conv(dir; backend, T=Float32, tfs=["tf1.bin", "tf2.bin" (if present)], wait=true) -> (; meta, data, times)

The density hierarchies (one per transfer function) from MUSIC's noise dump: `data[t][l]` = the level-l density on the MUSIC TF grid (host Float64,
Julia (z, y, x) = MUSIC C order), before coarsening; `music_conv_finish` applies MUSIC's coarsen/cut/normalise.  `wait`: poll for each level's
`.done` file (MUSIC still running).  `noise = (l, np) -> Array{Float64,3}`: generate each level's noise instead of reading noise_LXX.bin (Panphasia GPU).
"""
function music_conv(dir; backend, T=Float64, tfs=nothing, tabs=nothing, wait::Bool=true, ooc_force::Bool=false, noise=nothing, noise_spec=nothing, alloc=nothing, lmax_conv=nothing, dc_fix::Bool=true)
    wait && _wait_file(joinpath(dir, "meta.done"))
    meta = noise_meta(dir)
    # species set (docs/zoomlpt/reports/gas_smoke.md, species ICs): `tabs` = any number of kernel tables (u0, du, lt, n) (e.g. ZoomLPT.Species.kernel_table), all convolved with the SAME noise
    # in one pass per level (one noise upload + one forward FFT, then one multiplier + inverse FFT + splice per table); default: the run's tf1/tf2.bin
    tfiles = tfs === nothing ? filter(f -> isfile(joinpath(dir, f)), ["tf1.bin", "tf2.bin"]) : tfs
    tabs = tabs === nothing ? [read_tf_table(joinpath(dir, f)) for f in tfiles] : tabs; nT = length(tabs)
    w = KAWork(backend, T)
    dlt = [_dev(w, tb.lt) for tb in tabs]
    L = meta.boxlength; lmin = meta.levelmin; m = meta.margin
    data = [Dict{Int,Array{Float64,3}}() for _ in 1:nT]
    coarse = Any[nothing for _ in 1:nT]; coarse_n = nothing
    times = Dict{String,Float64}()
    tadd(k, t0) = (times[k] = get(times, k, 0.0) + time() - t0)
    for l in lmin:(lmax_conv === nothing ? meta.levelmax : lmax_conv)          # R7: lmax_conv < levelmax = the block-local ICs convolve only the dense levels
        lv = meta.lev[l]
        np = l == lmin ? lv.tf_n : lv.tf_n .+ 2m                       # padded patch (MUSIC x, y, z)
        jn0 = (np[3], np[2], np[1]); np_prev0 = l == lmin ? (0, 0, 0) : (l == lmin + 1 ? meta.lev[lmin].tf_n : meta.lev[l-1].tf_n .+ 2m)
        ooc = !(backend isa KA.CPU) && (ooc_force || _conv_bytes(np, np_prev0, nT) > _conv_budget())
        ooc && !dc_fix && error("music_conv: dc_fix = false is implemented for the in-core path only")
        h = nothing; Xs = nothing; spb = nothing
        if noise_spec !== nothing
            # IC-fast 5 (the spectrum hand-off): PANPHASIA's spectrum N(k) goes straight into the convolution (no noise array, no forward FFT):
            # in-core levels get the device half spectrum (or, if it does not fit, the noise array as before), out-of-core levels the blocked
            # host spectra with a device fill callback (StreamFFT.spectral_apply_fill!, the output spectra alias the noise spectra)
            t0 = time()
            if ooc
                cfill = StreamFFT.fill_rows(_conv_engine(), jn0; nbuf=6)
                spb = noise_spec.blocked(l, np, cfill)
            else
                r = noise_spec.incore(l, np)
                r isa Array ? (h = eltype(r) == T ? r : T.(r)) : (Xs = r)
            end
            tadd("gen_noise", t0)
        elseif noise === nothing
            t0 = time(); wait && _wait_file(joinpath(dir, @sprintf("noise_L%02d.bin.done", l))); tadd("wait_noise", t0)
            t0 = time(); h = _read_noise(dir, l, np, T); tadd("read_noise", t0)
        else
            # Panphasia GPU (Panphasia_GPU.md): the level's white noise from a generator `noise(l, np)` -> Julia (z, y, x) Float64 (lib/Panphasia, on the device)
            t0 = time(); h = noise(l, np); eltype(h) == T || (h = T.(h)); tadd("gen_noise", t0)
        end
        t0 = time()
        jn = (np[3], np[2], np[1])                                        # Julia axes (z, y, x)
        np_prev = l == lmin ? (0, 0, 0) : (l == lmin + 1 ? meta.lev[lmin].tf_n : meta.lev[l-1].tf_n .+ 2m)
        if ooc     # (the top grid too: levelmin 10 = 1024^3)
            # IC-fast 4: out of core (StreamFFT Path B, Float64), see _conv_ooc_k!
            eng = _conv_engine(); lx = ntuple(d -> np[d] / 2.0^l * L, 3); kfac = 2π / lx[1]; Nf = Float64(np[1]) * np[2] * np[3]
            fftnorm = (2π)^1.5 / sqrt(lx[1] * lx[2] * lx[3]) / sqrt(Nf)
            o = l == lmin + 1 ? lv.tf_off .- m ÷ 2 : lv.tf_off .+ m ÷ 2; nc = np .÷ 2; jc = (nc[3], nc[2], nc[1])
            top = l == lmin
            KC = _conv_K(jc)
            Cs = top ? [KA.zeros(backend, Complex{T}, 1, 1, 1) for _ in 1:nT] : map(1:nT) do t
                _conv_cspec(w, coarse[t], o, jc, KC, eng)
            end
            fin = l == meta.levelmax
            dests = [(fin && !top) ? _dst(alloc, :data, t_, l, (lv.tf_n[3], lv.tf_n[2], lv.tf_n[1])) : _dst(alloc, top ? :data : :pad, t_, l, jn) for t_ in 1:nT]
            outs = [StreamFFT.Out(dests[t]; off=(fin && !top) ? (m, m, m) : (0, 0, 0)) for t in 1:nT]
            P1h = jn[1] ÷ 2 + 1
            kmul = (io, y, x, i0, c) -> (tb = tabs[io]; _launch!(_conv_ooc_k!, backend, size(y), y, x, i0, P1h, jn[2], jn[3], kfac, fftnorm, dlt[io], tb.u0, tb.du, tb.n,
                                                                  !top, Cs[io], jc..., 1.0 / Nf, KC[2], KC[3], _splice_cinf()))
            if spb === nothing
                StreamFFT.spectral_apply!(eng, h, outs; P=jn, kmul); h = nothing
            else
                StreamFFT.spectral_apply_fill!(eng, spb.fill, outs; P=jn, c=spb.c, kmul, store=spb.store[1:nT]); spb.free(); spb = nothing
                times["fused_levels"] = get(times, "fused_levels", 0.0) + 1
            end
            foreach(_free!, Cs)
            for t in 1:nT
                if fin || top
                    data[t][l] = dests[t]           # (top grid: the whole periodic box; also the next level's coarse grid, read before music_conv_finish)
                else
                    data[t][l] = alloc === nothing ? dests[t][m+1:m+lv.tf_n[3], m+1:m+lv.tf_n[2], m+1:m+lv.tf_n[1]] : _keep(alloc, t, l, view(dests[t], m+1:m+lv.tf_n[3], m+1:m+lv.tf_n[2], m+1:m+lv.tf_n[1]))
                end
                coarse[t] === nothing || (_free!(coarse[t]); alloc isa ConvStore && _is_pad(alloc, coarse[t]) && release!(alloc, coarse[t])); coarse[t] = fin ? nothing : dests[t]
            end
            tadd("device_ooc", t0); times["ooc_levels"] = get(times, "ooc_levels", 0.0) + 1
            continue
        end
        if Xs === nothing
            x = _dev(w, h); h = nothing
            X = KA.allocate(backend, Complex{T}, jn[1] ÷ 2 + 1, jn[2], jn[3]); pf = plan_rfft(x); mul!(X, pf, x)
        else
            X = Xs; Xs = nothing; x = KA.allocate(backend, T, jn...); pf = plan_rfft(x)        # (x: the real template of the plans and the y's)
        end
        Y = similar(X); pb = plan_brfft(Y, jn[1])
        lx = ntuple(d -> np[d] / 2.0^l * L, 3)
        dcmode = dc_fix ? 0.0 : Float64(real(Array(view(X, 1:1, 1:1, 1:1))[1]))          # Re(X_0) of the noise, before the kernel
        kfac = 2π / lx[1]
        fftnorm = (2π)^1.5 / sqrt(lx[1] * lx[2] * lx[3]) / sqrt(Float64(np[1]) * np[2] * np[3])
        for t in 1:nT
            tb = tabs[t]
            _launch!(_conv_k!, backend, size(X), Y, X, jn..., kfac, fftnorm, dlt[t], tb.u0, tb.du, tb.n)
            y = similar(x); mul!(y, pb, Y)                                 # convolved padded patch (unnormalised c2r, as FFTW in MUSIC)
            dc_fix || _launch!(_dcadd_k!, backend, size(y), y, dcmode * fftnorm / (Float64(np[1]) * np[2] * np[3]), jn[2], jn[1], 2 * (jn[1] ÷ 2 + 1), np[1] * np[2] * np[3])
            if l > lmin
                # fft_interpolate(coarse, fine, margin, from_basegrid = (l == lmin + 1)): the coarse block under the padded fine patch
                o = l == lmin + 1 ? lv.tf_off .- m ÷ 2 : lv.tf_off .+ m ÷ 2           # MUSIC x, y, z offsets into the coarse (padded) grid
                nc = np .÷ 2; jc = (nc[3], nc[2], nc[1])
                cb = KA.allocate(backend, T, jc...)
                coarse[t] isa Array ? copyto!(cb, coarse[t][o[3]+1:o[3]+jc[1], o[2]+1:o[2]+jc[2], o[1]+1:o[1]+jc[3]]) : _launch!(_cblock_k!, backend, jc, cb, coarse[t], o[3], o[2], o[1])
                C = KA.allocate(backend, Complex{T}, jc[1] ÷ 2 + 1, jc[2], jc[3]); mul!(C, plan_rfft(cb), cb); _free!(cb)
                F = KA.allocate(backend, Complex{T}, jn[1] ÷ 2 + 1, jn[2], jn[3]); mul!(F, pf, y)
                _launch!(_splice_k!, backend, size(F), F, C, jn..., jc..., _splice_cinf())
                _free!(C)
                mul!(y, pb, F); _free!(F)
                _launch!(_scale_k!, backend, length(y), y, 1.0 / (Float64(np[1]) * np[2] * np[3]))
            end
            # level data on the TF grid: the interior (margin m) of the padded patch; the top grid is the whole periodic box
            if l == lmin
                data[t][l] = _keep(alloc, t, l, Array{Float64,3}(Array(y)))
            else
                ji = (lv.tf_n[3], lv.tf_n[2], lv.tf_n[1]); yi = KA.allocate(backend, T, ji...)
                _launch!(_cblock_k!, backend, ji, yi, y, m, m, m)
                data[t][l] = _keep(alloc, t, l, Array{Float64,3}(Array(yi))); _free!(yi)
            end
            coarse[t] === nothing || (coarse[t] isa Array || _free!(coarse[t])); coarse[t] = y
        end
        _free!(x); _free!(X); _free!(Y)
        tadd("device", t0)
    end
    foreach(c -> (c === nothing || c isa Array) || _free!(c), coarse); foreach(_free!, dlt)
    CONV_ENGINE[] === nothing || StreamFFT.release!(CONV_ENGINE[])
    return (; meta, data, times, ntf=nT)
end

"""
    music_conv_finish(meta, d::Dict{Int,Array}) -> Dict{Int,Array{Float64,3}}

MUSIC's coarsen_density(rh_Poisson, f, false, true) + normalize_density on one hierarchy (TF grids, Julia (z, y, x) order) -> the Poisson-grid levels.
"""
function music_conv_finish(meta, d; alloc=nothing, lmax_data=nothing, rcons=get(ENV, "M2G_RCONS", "0") == "1")
    lmin = meta.levelmin; lmax = lmax_data === nothing ? meta.levelmax : lmax_data; lev = meta.lev          # R7: lmax_data < levelmax: no restriction of the (absent) finest level; levels <= lmax - 1 are those of the full hierarchy for lmax <= levelmax - 1
    g = d                                                                # (consumed: the TF-grid arrays are modified / replaced in place)
    off = Dict(l => lev[l].tf_off for l in lmin:lmax)                  # current relative offsets (MUSIC x, y, z) of level l in its parent
    absf = Dict(l => lev[l].tf_abs for l in lmin:lmax)
    # restrict the finest level onto lmax - 1 (mg_straight: 0.125 x the 8 children, MUSIC's summation order)
    lmax_data === nothing && let v = g[lmax], V = g[lmax-1], o = off[lmax], n = size(v)          # n = (nz, ny, nx)
        Threads.@threads for i in 0:n[3]÷2-1
            i2 = 2i
            @inbounds for j in 0:n[2]÷2-1, k in 0:n[1]÷2-1
                j2 = 2j; k2 = 2k
                vv(a, b, c) = v[c+1, b+1, a+1]
                V[k+o[3]+1, j+o[2]+1, i+o[1]+1] = 0.125 * (vv(i2 + 1, j2, k2) + vv(i2, j2 + 1, k2) + vv(i2, j2, k2 + 1) + vv(i2 + 1, j2 + 1, k2) +
                                                         vv(i2 + 1, j2, k2 + 1) + vv(i2 + 1, j2 + 1, k2 + 1) + vv(i2, j2 + 1, k2 + 1) + vv(i2, j2, k2))
            end
        end
    end
    # cut_patch (ascending), enforce_coarse_mean = true (PANPHASIA: no Fourier coarsening)
    for l in lmin+1:lmax
        p = lev[l]
        (p.p_abs == absf[l] && p.p_n == p.tf_n) && continue
        dx = p.p_abs .- absf[l]; all(iseven, dx) || error("cut_patch: odd shift")
        nx = p.p_n
        old = g[l]
        new = _dst(alloc, :cut, 1, l, (nx[3], nx[2], nx[1]))
        part = zeros(nx[1])
        Threads.@threads for i in 1:nx[1]
            acc = 0.0
            @inbounds for j in 1:nx[2], k in 1:nx[3]
                v = old[k+dx[3], j+dx[2], i+dx[1]]; new[k, j, i] = v; acc += v
            end
            part[i] = acc
        end
        finesum = 0.0; for i in 1:nx[1]; finesum += part[i]; end
        g[l] = new; alloc isa ConvStore && release!(alloc, old)
        absf[l] = absf[l] .+ dx
        off[l] = off[l] .+ dx .÷ 2
        l < lmax && (off[l+1] = off[l+1] .- dx)
        o = off[l]; V = g[l-1]
        cpart = zeros(nx[1] ÷ 2)
        Threads.@threads for i in 0:nx[1]÷2-1
            acc = 0.0
            @inbounds for j in 0:nx[2]÷2-1, k in 0:nx[3]÷2-1; acc += V[k+o[3]+1, j+o[2]+1, i+o[1]+1]; end
            cpart[i+1] = acc
        end
        coarsesum = 0.0; for c in cpart; coarsesum += c; end
        coarsesum /= (nx[1] ÷ 2) * (nx[2] ÷ 2) * (nx[3] ÷ 2); finesum /= prod(nx)
        _tadd!(new, coarsesum - finesum)
        off[l] == p.p_off || error("cut_patch: level $l offset $(off[l]) != Poisson $(p.p_off)")
    end
    # normalize_levelmin_density, then normalize_density (top-grid mean, per-plane partial sums in order)
    _tadd!(g[lmin], -_topmean(g[lmin]))
    smean = _topmean(g[lmin])
    for l in lmin:lmax; _tadd!(g[l], -smean); end
    rcons && restrict_consistent!(g, Dict(l => lev[l].p_off for l in lmin+1:lmax), lmin, lmax)
    return g
end
"""
    restrict_consistent!(g, poff, lmin, lmax; verbose=true)

[setup] restrict_consistent = yes (MUSIC `restrict_consistent_sources`): for L = lmin ... lmax-1 in order, f_{L+1} -= P (R f_{L+1} - f_L) over the whole fine patch,
R = MUSIC's 8-cell mean (same summation order as mg_straight), P = piecewise-constant injection of the coarse-cell correction d (each of the 8 children -= d), so R P = I
exactly up to round-off.  `poff[l]` = Poisson-box offset (MUSIC x, y, z) of level l in level l-1 (coarse cells); g[l] is (z, y, x).  Returns per-level (max|d| before, max|R f - f_c| after).
"""
function restrict_consistent!(g, poff, lmin, lmax; verbose=true)
    stats = Tuple{Int,Float64,Float64}[]
    for L in lmin:lmax-1
        F = g[L+1]; C = g[L]; o = poff[L+1]; n = size(F)          # n = (nz, ny, nx)
        nz, ny, nx = n .÷ 2
        dm = zeros(nx); rm = zeros(nx)
        Threads.@threads for i in 0:nx-1
            i2 = 2i; a = 0.0
            @inbounds for j in 0:ny-1, k in 0:nz-1
                j2 = 2j; k2 = 2k
                vv(p, q, r) = F[r+1, q+1, p+1]
                r = 0.125 * (vv(i2 + 1, j2, k2) + vv(i2, j2 + 1, k2) + vv(i2, j2, k2 + 1) + vv(i2 + 1, j2 + 1, k2) +
                             vv(i2 + 1, j2, k2 + 1) + vv(i2 + 1, j2 + 1, k2 + 1) + vv(i2, j2 + 1, k2 + 1) + vv(i2, j2, k2))
                dd = r - C[k+o[3]+1, j+o[2]+1, i+o[1]+1]; a = max(a, abs(dd))
                for p in 0:1, q in 0:1, r_ in 0:1; F[k2+r_+1, j2+q+1, i2+p+1] -= dd; end
            end
            dm[i+1] = a
        end
        Threads.@threads for i in 0:nx-1
            i2 = 2i; a = 0.0
            @inbounds for j in 0:ny-1, k in 0:nz-1
                j2 = 2j; k2 = 2k
                vv(p, q, r) = F[r+1, q+1, p+1]
                r = 0.125 * (vv(i2 + 1, j2, k2) + vv(i2, j2 + 1, k2) + vv(i2, j2, k2 + 1) + vv(i2 + 1, j2 + 1, k2) +
                             vv(i2 + 1, j2, k2 + 1) + vv(i2 + 1, j2 + 1, k2 + 1) + vv(i2, j2 + 1, k2 + 1) + vv(i2, j2, k2))
                a = max(a, abs(r - C[k+o[3]+1, j+o[2]+1, i+o[1]+1]))
            end
            rm[i+1] = a
        end
        push!(stats, (L + 1, maximum(dm), maximum(rm)))
        verbose && println("restrict_consistent L$(L+1): max|R f_fine - f| before ", maximum(dm), "  after ", maximum(rm))
    end
    return stats
end
"mean of a (z, y, x) top grid: per-x-plane partial sums added in plane order (MUSIC's deterministic reduction)"
function _topmean(A::Array{Float64,3})
    n = size(A); part = zeros(n[3])
    Threads.@threads for x in 1:n[3]
        acc = 0.0
        @inbounds for y in 1:n[2], z in 1:n[1]; acc += A[z, y, x]; end
        part[x] = acc
    end
    tot = 0.0; for q in part; tot += q; end
    return tot / length(A)
end
"A .+= c, threaded over the last axis (A .-= s in MUSIC: x - s == x + (-s) exactly)"
function _tadd!(A::Array{Float64,3}, c::Float64)
    Threads.@threads for k in axes(A, 3)
        @inbounds for j in axes(A, 2), i in axes(A, 1); A[i, j, k] += c; end
    end
    return A
end
