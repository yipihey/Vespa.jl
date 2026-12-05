# R7 block-local ICs: provider wrapper (P17_BLOCKLOCAL).  Levels <= l_base: the DENSE provider (unchanged, its full-patch state exported through `capture`);
# levels above: psi1 / psi2 at the selected cells by the block-local recursion (sharp PANPHASIA noise, MUSIC's Meyer splice, three separable 1-D b kernels of half-width S):
#     F_l(R) = I8[ b (x) F_{l-1} ](R) + HP_l(R)  (F = psi1, T);  psi2_l = I8[ b (x) psi2_{l-1} ] + Poisson[(1-b) Sd(T_l) w] on R +- H2.
# Validated at the provider interface against the dense chain (test_bl_provider.jl).  CPU Float64 reference implementation; the GPU port reuses the same blocks.
# Not yet here: the restricted L(LEV-1) path (MUSIC's music_conv_finish) and the GPU base export (T of the KA state).
module BlockLocal
using Serialization, Printf
using Panphasia, ZoomLPT, KernelAbstractions, FFTW, Printf, Statistics
const P = Panphasia; const DD = ZoomLPT.DeepDisp
export BLCtx, bl_context, bl_capture, bl_capture_ka, bl_provider, restricted_psi_region

mutable struct BLCtx
    pm::Any; e::Any; mt::Any; tf::Any; L::Float64; m::Int; hH::Int; S::Int; H2::Int; B::Int; l_base::Int
    filt::Any                                  # nothing or k -> B_i(k) (growth-component filter of psi1)
    order::Int
    dev::Any                                   # nothing (host Float64 path) or a BLDev (KernelAbstractions path, Float32 arrays on the device)
    Sr::Int; gr::Int                            # restricted LEV-1: half-width of the real-space (1-b) kernel at the coarse level and Poisson halo
    base::Dict{Int,Any}                        # level -> (lo (x,y,z lattice of element 1), psi (3 x (z,y,x)), T (6 x ..) or nothing, psi2 (3 x ..) or nothing)
end
const ALL_CTX = Any[]
# End of the block-local tier (driver): drop the device caches of every context, the host noise stores and the background task, then a full GC.  The dense outside chain that follows needs the whole card (38 GiB single arrays at L28).
function release_all!()
    for c in ALL_CTX; try; dev_release!(c.dev); catch; end; end
    empty!(ALL_CTX); lock(DEVLOCK) do; empty!(NSTORES); end; PLAN_TASK[] = nothing; empty!(PLANNED); BL_RECLAIM[](); BL_MEMLOG_HOOK[] !== nothing && BL_MEMLOG_HOOK[]("after release_all!"); nothing
end
function bl_context(dn; l_base, hH=32, S=48, H2=24, B=64, filt=nothing, order=2, dev_w=nothing, dev_engine=nothing, Sr=S, gr=32)
    pm = P.music_meta(dn); c = BLCtx(pm, P.Engine(KernelAbstractions.CPU()), DD.noise_meta(dn), DD.read_tf_table(joinpath(dn, "tf1.bin")), 16384.0, 4, hH, S, H2, B, l_base, filt, order, nothing, Sr, gr, Dict{Int,Any}())
    dev_w === nothing || (c.dev = bl_dev(c, dev_w; eng=(dev_engine === nothing ? c.e : dev_engine)); push!(ALL_CTX, c))
    c
end
# --- the provider's `capture` hook: store the dense base level as absolute fields (z,y,x arrays) -----------------------------------------------------------------------------
function bl_capture(ctx::BLCtx)
    return function (level, lv, res)
        level == ctx.l_base || return nothing
        ab(A, V) = [permutedims(A[:, :, :, c] .+ V[c], (3, 2, 1)) for c in 1:3]
        ctx.base[level] = (; lo=Tuple(Int.(lv.start)), psi=ab(res.ψ, res.V), psi2=ab(res.ψ2, res.V2), T=[permutedims(res.T[:, :, :, q], (3, 2, 1)) for q in 1:6], delta=[permutedims(lv.δ, (3, 2, 1))])
    end
end
# the same for the KA provider: opt-in `export_cb` of `deepdisp_provider_ka(...; export_level = l_base, export_cb = bl_capture_ka(ctx))` (host Float64 copies of the full-patch fields of the base level)
function bl_capture_ka(ctx::BLCtx)
    return function (lv, ψ, Tf, ψ2, V, V2)
        H(A) = Float64.(Array(A)); ab(A, V_) = A === nothing ? nothing : (h = H(A); [permutedims(h[:, :, :, c] .+ V_[c], (3, 2, 1)) for c in 1:3])
        ctx.base[lv.l] = (; lo=Tuple(Int.(lv.start)), psi=ab(ψ, V), psi2=ab(ψ2, V2), T=Tf === nothing ? nothing : (h = H(Tf); [permutedims(h[:, :, :, q], (3, 2, 1)) for q in 1:6]), delta=[permutedims(lv.δ, (3, 2, 1))])
    end
end
mode(n) = [i <= n ÷ 2 ? i : i - n for i in 0:n-1]
meyer(k, kmax) = (x = abs(k) / kmax * 2π; x < 2π/3 ? 1.0 : x < 4π/3 ? cos(0.5π * clamp(3x / (2π) - 1, 0.0, 1.0)) : 0.0)
dxl(c, l) = c.L / 2.0^l
kmaxl(c, l) = (nc = (c.mt.lev[l].tf_n[1] + 2c.m) ÷ 2; (nc ÷ 4) * 2π / (nc * 2 * dxl(c, l)))
base_idx(c, l) = c.mt.lev[l].tf_abs .- c.m
Tk(tf, k) = (u = (log(k) - tf.u0) / tf.du; i = clamp(floor(Int, u), 0, tf.n - 2); f = u - i; exp((1 - f) * tf.lt[i+1] + f * tf.lt[i+2]))
const TIJ = ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))
function hp_multi(c::BLCtx, Rb, l, kinds)
    n = size(Rb, 1); dx = dxl(c, l); km = kmaxl(c, l); mm = mode(n); k1 = 2π .* mm ./ (n * dx); fn = HPSCALE[] * (2π)^1.5 / ((n * dx)^1.5 * n^1.5); X = fft(Rb); filt = c.filt
    outs = Dict(k => [similar(X) for _ in 1:(k == :T ? 6 : k == :delta ? 1 : 3)] for k in kinds)
    Threads.@threads for cc in 1:n; for b in 1:n, a in 1:n
        kz, ky, kx = k1[a], k1[b], k1[cc]; kq2 = kz^2 + ky^2 + kx^2
        if kq2 == 0; for k in kinds, o in outs[k]; o[a, b, cc] = 0; end; continue; end
        kq = sqrt(kq2); w = X[a, b, cc] * Tk(c.tf, kq) * fn * (1 - meyer(kz, km) * meyer(ky, km) * meyer(kx, km)); kv = (kx, ky, kz); mv = (mm[cc], mm[b], mm[a])
        for k in kinds
            if k == :delta; outs[k][1][a, b, cc] = w
            elseif k == :psi; wf = filt === nothing ? w : w * filt(kq); for d in 1:3; outs[k][d][a, b, cc] = abs(mv[d]) == n ÷ 2 ? 0.0im : im * kv[d] / kq2 * wf; end
            else; kvo = ntuple(d -> abs(mv[d]) == n ÷ 2 ? 0.0 : kv[d], 3)          # DeepDisp's :zero convention: odd factors vanish on the Nyquist planes (off-diagonal tide)
                for (q, (i, j)) in enumerate(TIJ); outs[k][q][a, b, cc] = (i == j ? kv[i] * kv[j] : kvo[i] * kvo[j]) / kq2 * w; end; end
        end
    end; end
    Dict(k => [real(bfft(o)) for o in v] for (k, v) in outs)
end
function kern1(c, l)
    N = 8192; dxc = 2dxl(c, l); mm = mode(N); k = 2π .* mm ./ (N * dxc); w = [meyer(x, kmaxl(c, l)) for x in k]; kr = real(ifft(w)); ker = [kr[mod(j, N)+1] for j in -c.S:c.S]; NORMK[] ? ker ./ sum(ker) : ker       # NORMK: the DC gain of the truncated kernel is exactly 1 (it was 1 + 5.4e-5 per axis at S = 48: bulk psi grew by 1.6e-4 per level)
end
function conv1(A, ax, ker)
    S = (length(ker) - 1) ÷ 2; n = size(A, ax); out = zeros(ntuple(d -> d == ax ? n - 2S : size(A, d), 3))
    for (j, kv) in enumerate(ker); off = j - 1; out .+= kv .* view(A, ntuple(d -> d == ax ? (off+1:off+n-2S) : (1:size(A, d)), 3)...); end
    out
end
const TAPS = 8; const TLO = 3; const THI = 4
const W8 = (W = zeros(2, 8); for (r, t) in enumerate((-0.25, 0.25)), a in 1:8; W[r, a] = prod((t - (-3:4)[b]) / ((-3:4)[a] - (-3:4)[b]) for b in 1:8 if b != a); end; W)
function interp8(C, clo, flo, fn_)
    out = zeros(fn_[3], fn_[2], fn_[1])
    Threads.@threads for kz in 0:fn_[3]-1; for ky in 0:fn_[2]-1, kx in 0:fn_[1]-1
        f = (flo[1] + kx, flo[2] + ky, flo[3] + kz); j = ntuple(a -> fld(f[a], 2) - clo[a] + 1, 3); pa = ntuple(a -> mod(f[a], 2) + 1, 3); s_ = 0.0
        for cc in 1:8, b in 1:8, a in 1:8; s_ += W8[pa[1], a] * W8[pa[2], b] * W8[pa[3], cc] * C[j[3]+cc-4, j[2]+b-4, j[1]+a-4]; end
        out[kz+1, ky+1, kx+1] = s_
    end; end
    out
end
cubify(lo, hi) = (lo, lo .+ maximum(hi .- lo))
function base_slice(c::BLCtx, l, lo, hi, kind)
    b = c.base[l]; n = hi .- lo .+ 1; ix = ntuple(a -> lo[a] - b.lo[a] + 1, 3); F = getfield(b, kind)
    sz = size(F[1]); all(1 .<= ix) && all(ix .+ n .- 1 .<= (sz[3], sz[2], sz[1])) || error("BlockLocal: region outside the dense base patch at L$l ($ix, $n, patch $sz)")
    [a[ix[3]:ix[3]+n[3]-1, ix[2]:ix[2]+n[2]-1, ix[1]:ix[1]+n[1]-1] for a in F]
end
lowpass(c, ps, l, lo, n) = (ker = kern1(c, l); plo = ntuple(a -> fld(lo[a], 2) - 3 - c.S, 3);
    [interp8(conv1(conv1(conv1(a, 1, ker), 2, ker), 3, ker), ntuple(a -> plo[a] + c.S, 3), lo, n) for a in ps])
function fields_region(c::BLCtx, l, lo, hi, kinds)          # kinds ⊂ (:psi, :T) ; lo, hi lattice boxes (x,y,z), cubic
    n = hi .- lo .+ 1
    l == c.l_base && return Dict(k => base_slice(c, l, lo, hi, k) for k in kinds)
    plo = ntuple(a -> fld(lo[a], 2) - 3 - c.S, 3); phi = ntuple(a -> fld(hi[a], 2) + 4 + c.S, 3); plo, phi = cubify(plo, phi)
    pf = fields_region(c, l - 1, plo, phi, kinds)
    nb = nicefft(maximum(n) + 2c.hH); gl = P.level_geom(c.pm, l); bs = base_idx(c, l); cen = ntuple(a -> lo[a] - (nb - n[a]) ÷ 2, 3)
    gb = P.LevelGeom(gl.level, gl.level_p, (nb, nb, nb), ntuple(a -> gl.rel[a] + (cen[a] - bs[a]), 3), gl.abs0, gl.per)
    hb = hp_multi(c, P.level_noise(c.e, gb), l, kinds); NOHP[] && foreach(v -> foreach(x -> x .= 0, v), values(hb)); o = ntuple(a -> lo[a] - cen[a], 3)
    Dict(k => [lp .+ h[o[3]+1:o[3]+n[3], o[2]+1:o[2]+n[2], o[1]+1:o[1]+n[1]] for (lp, h) in zip(lowpass(c, pf[k], l, lo, n), hb[k])] for k in kinds)
end
# Amplitude convention of the dense chain: the tiered drivers hand the providers delta/D (music_delta(lev, D) = MUSIC rho / D), so the dense levels (and the exported base) are psi/D, T/D, psi2/D^2.
# The block-local HP noise is built from the MUSIC-normalised kernel T(k); HPSCALE = 1/D puts it on the same footing (set by bl_provider from ld.D; 1 for the D = 1 chains of the harness).  Without it the HP was
# 1/D (about 158 at the real run's D = 6.34e-3) too small next to the low-pass: psi = low-pass chain only.
const HPSCALE = Ref(1.0)
const NORMK = Ref(get(ENV, "BL_NORMK", "1") == "1")      # normalise the b-window kernels to unit DC gain
# FFT-friendly noise-block size: the smallest multiple of 4 that is 7-smooth (cuFFT/FFTW are several times slower on sizes with large prime factors, e.g. 368 = 16 x 23)
"smallest FFT edge >= n on a coarse ladder (7-smooth multiples of 32 from 64 up; 4-step below): few distinct sizes => few cuFFT plans (each plan keeps 0.1-1 GiB of device workspace; 70 odd sizes held ~20 GiB of the pool)"
function qfft(n)
    n < 64 && return nicefft(n)
    m = cld(n, 32) * 32
    while true; k = m; for p in (2, 3, 5, 7); while k % p == 0; k ÷= p; end; end; k == 1 && return m; m += 32; end
end
const QFFT = Ref(get(ENV, "BL_QFFT", "1") == "1")
fftsize(n) = QFFT[] ? qfft(n) : nicefft(n)
"halos (low, high) of the psi2 T region of a block of edge n: H2 each, grown to a ladder FFT size E = n + h1 + h2"
function h2geom(c, n)
    e = fftsize(n + 2c.H2) - (n + 2c.H2); return (c.H2 + e ÷ 2, c.H2 + e - e ÷ 2)
end
"restricted level: extra halo g (Poisson halo, c.gr) grown to a ladder FFT size m0 = n + glo + ghi"
function rgeom(c, n)
    e = fftsize(n + 2c.gr) - (n + 2c.gr); return (c.gr + e ÷ 2, c.gr + e - e ÷ 2)
end
function nicefft(n)
    m = n + mod(-n, 4)
    while true; k = m; for p in (2, 3, 5, 7); while k % p == 0; k ÷= p; end; end; k == 1 && return m; m += 4; end
end
# device bytes of one block task (peak, with 30 % margin), as a function of the block size.  First estimate (56/100/40 B per cell) was 2.6x too low: B = 192 with 3 tasks reached a pool use of 35.4 GiB (11.6 GiB per task) and ran out of memory.
# Now psi1 150 B per noise-block cell, psi2 (T chain + S dealiased) 270 B per cell of its noise block plus 80 B per cell of the 3/2-padded source, restricted 70 B per cell of its (2 (B + 2 (g + S)) + 64)^3 noise block
# (3 restricted tasks of B_r = 64 fitted in the L26e run); at least 2 GiB.  BL_BLOCK_GIB overrides.
function blk_bytes(B, restricted, order)
    haskey(ENV, "BL_BLOCK_GIB") && return parse(Float64, ENV["BL_BLOCK_GIB"]) * 2.0^30
    if restricted; nb = nicefft(2 * (B + 160) + 64); return max(2.0 * 2.0^30, 1.3 * 70 * Float64(nb)^3); end
    b1 = 150 * Float64(nicefft(B + 64))^3; b2 = order >= 2 ? 270 * Float64(nicefft(B + 48 + 64))^3 + 80 * (1.5 * (B + 48))^3 : 0.0
    return max(2.0 * 2.0^30, 1.3 * max(b1, b2))
end
const NOHP = Ref(false)      # diagnostics: drop the HP noise contribution of every level (the pure base chain)
sf(t) = t <= 0 ? 0.0 : exp(-1 / t); stp(t) = (a = sf(1 - t); a / (a + sf(t)))
win3(E) = (w = [(u = abs(i - (E + 1) / 2) / (E / 2); u <= 0.5 ? 1.0 : stp((u - 0.5) / 0.5)) for i in 1:E]; w .* reshape(w, 1, :) .* reshape(w, 1, 1, :))
function bhp(c, D, l)
    n = size(D, 1); mm = mode(n); k1 = 2π .* mm ./ (n * dxl(c, l)); X = fft(D); km = kmaxl(c, l)
    Threads.@threads for cc in 1:n; for b in 1:n, a in 1:n; X[a, b, cc] *= 1 - meyer(k1[a], km) * meyer(k1[b], km) * meyer(k1[cc], km); end; end
    real(ifft(X))
end
function psi2_region(c::BLCtx, l, lo, hi)
    n = hi .- lo .+ 1
    l == c.l_base && return base_slice(c, l, lo, hi, :psi2)
    plo = ntuple(a -> fld(lo[a], 2) - 3 - c.S, 3); phi = ntuple(a -> fld(hi[a], 2) + 4 + c.S, 3); plo, phi = cubify(plo, phi)
    lp = lowpass(c, psi2_region(c, l - 1, plo, phi), l, lo, n)
    elo = lo .- c.H2; ehi = hi .+ c.H2; E = n[1] + 2c.H2
    T6 = fields_region(c, l, elo, ehi, [:T])[:T]; T4 = cat((permutedims(t, (3, 2, 1)) for t in T6)...; dims=4)
    Sd = permutedims(DD.S_dealiased(T4), (3, 2, 1)); D = bhp(c, Sd, l) .* win3(E)
    p = DD.poisson_all(permutedims(D, (3, 2, 1)), dxl(c, l); pad=0, scale=3 / 14)[1]
    [lp[d] .+ permutedims(p[:, :, :, d], (3, 2, 1))[c.H2+1:c.H2+n[3], c.H2+1:c.H2+n[2], c.H2+1:c.H2+n[1]] for d in 1:3]
end
# --- the restricted L(LEV-1) (MUSIC's music_conv_finish: in the finest footprint delta_(LEV-1) = 2x2x2 mean of delta_LEV) -----------------------------------------------------------------
function kern_sp(c, l, spacing, S=c.S)         # 1-D kernel of the window b_l on a lattice of the given spacing, taps -S..S
    N = 8192; mm = mode(N); k = 2π .* mm ./ (N * spacing); w = [meyer(x, kmaxl(c, l)) for x in k]; kr = real(ifft(w)); ker = [kr[mod(j, N)+1] for j in -S:S]; NORMK[] ? ker ./ sum(ker) : ker
end
function restricted_psi_region(c::BLCtx, l, lo, hi)      # l = LEV-1; returns psi1 (3 x (z,y,x)) of the restricted level on the coarse box [lo, hi]
    n = hi .- lo .+ 1; g = c.gr; S = c.Sr
    elo = lo .- (g + S); ehi = hi .+ (g + S); en = ehi .- elo .+ 1                                   # coarse region on which the restricted delta is needed
    flo = 2 .* elo; fhi = 2 .* ehi .+ 1; flo, fhi = cubify(flo, fhi)
    dL = fields_region(c, l + 1, flo, fhi, [:delta])[:delta][1]                                       # delta_LEV on the fine region (z,y,x)
    nf = size(dL, 1); Dres = zeros(nf ÷ 2, nf ÷ 2, nf ÷ 2)
    for dz in 0:1, dy in 0:1, dx in 0:1; Dres .+= view(dL, 1+dz:2:nf, 1+dy:2:nf, 1+dx:2:nf); end; Dres ./= 8
    ker = kern_sp(c, l, dxl(c, l), S); Dlp = conv1(conv1(conv1(Dres, 1, ker), 2, ker), 3, ker)           # b (x) D on the interior [elo+S, ehi-S] (size en - 2S, possibly padded cubic)
    m0 = size(Dlp, 1); Dh = Dres[S+1:S+m0, S+1:S+m0, S+1:S+m0] .- Dlp                                 # (1-b) D on coarse [elo+S, ...]
    # op: i k/k^2 (filtered) on the box, windowed
    N = m0; dx = dxl(c, l); mm = mode(N); k1 = 2π .* mm ./ (N * dx); X = fft(Dh .* win3(N)); outs = [similar(X) for _ in 1:3]; filt = c.filt
    Threads.@threads for cc in 1:N; for b in 1:N, a in 1:N
        kz, ky, kx = k1[a], k1[b], k1[cc]; kq2 = kz^2 + ky^2 + kx^2; kv = (kx, ky, kz); mv = (mm[cc], mm[b], mm[a])
        for d in 1:3; outs[d][a, b, cc] = (kq2 == 0 || abs(mv[d]) == N ÷ 2) ? 0.0im : im * kv[d] / kq2 * X[a, b, cc] * (filt === nothing ? 1.0 : filt(sqrt(kq2))); end
    end; end
    hp = [real(ifft(o)) for o in outs]; o0 = ntuple(a -> lo[a] - (elo[a] + S), 3)
    plo = ntuple(a -> fld(lo[a], 2) - 3 - c.S, 3); phi = ntuple(a -> fld(hi[a], 2) + 4 + c.S, 3); plo, phi = cubify(plo, phi)
    lp = lowpass(c, fields_region(c, l - 1, plo, phi, [:psi])[:psi], l, lo, n)
    [lp[d] .+ hp[d][o0[3]+1:o0[3]+n[3], o0[2]+1:o0[2]+n[2], o0[1]+1:o0[1]+n[1]] for d in 1:3]
end
# --- gather at selected cells (3 x ne lattice indices), absolute psi1 / psi2 ------------------------------------------------------------------------------------------------------
const BL_FREEMEM_HOOK = Ref{Union{Nothing,Function}}(nothing); const BL_MEMLOG_HOOK = Ref{Union{Nothing,Function}}(nothing); const BL_BLOCK_GIB = parse(Float64, get(ENV, "BL_BLOCK_GIB", "4.0"))
const PROFLOG = Ref(get(ENV, "BL_PROFLOG", "1") == "1")      # per-gather stage profile (device-synced timers add small overhead)
const FAKE_OOM = Ref(parse(Int, get(ENV, "BL_FAKE_OOM", "0"))); const FAKE_OOM_N = Threads.Atomic{Int}(parse(Int, get(ENV, "BL_FAKE_OOM", "0")))      # test hook: the first N block attempts fail as if out of device memory
const BLOCK_PEAK = Dict{Tuple{Int,Bool,Int,Int},Float64}()      # measured device peak per block task, by (block size, restricted, order)
const BL_USED_HOOK = Ref{Union{Nothing,Function}}(nothing)   # driver hook: bytes in use in the device pool
const GATHLOG_N = Ref(0); const GATHDUMP_N = Ref(0)
# Block regions.  BL_SHRINK=1 (default): the region of a lattice block is the cubic cover (side rounded up to BL_QUANT) of the cells actually selected in it, anchored at their minimum corner: sparse mask blocks and
# small tier patches cost what they need, and a B=384 block never reaches outside the (small) coarse patches.  BL_SHRINK=0: the full lattice block [k B, k B + B - 1].
const BL_SHRINK = Ref(get(ENV, "BL_SHRINK", "1") == "1"); const BL_QUANT = parse(Int, get(ENV, "BL_QUANT", "64"))
function block_region(k, B, cmin, cmax, pat=nothing)          # pat = (org, n) of the level patch: the rounded-up cover is shifted back inside it (and capped at its size)
    BL_SHRINK[] || (lo = (k[1] * B, k[2] * B, k[3] * B); return lo, lo .+ (B - 1))
    m = min(B, cld(maximum(cmax .- cmin .+ 1), BL_QUANT) * BL_QUANT); lo = (cmin[1], cmin[2], cmin[3])
    if pat !== nothing
        org, n = pat; m = min(m, minimum(n)); lo = ntuple(a -> clamp(lo[a], org[a], org[a] + n[a] - m), 3)
    end
    lo, lo .+ (m - 1)
end
function block_extents(cells, B)             # lattice block key -> (min corner, max corner) of the selected cells (cells: 3 x ne)
    ext = Dict{NTuple{3,Int},Tuple{NTuple{3,Int},NTuple{3,Int}}}()
    for e in 1:size(cells, 2)
        x, y, z = cells[1, e], cells[2, e], cells[3, e]; k = (fld(x, B), fld(y, B), fld(z, B)); o = get(ext, k, nothing)
        ext[k] = o === nothing ? ((x, y, z), (x, y, z)) : (min.(o[1], (x, y, z)), max.(o[2], (x, y, z)))
    end
    ext
end
const PLAN_GEO = Ref{Any}(nothing); const PLANNED = Set{Any}()           # driver hook: the tier geometry (level, n, sel per level) of the whole provider run, to plan every level's noise store up front
const PLAN_TASK = Ref{Any}(nothing)
const PLAN_DEFER = Ref(get(ENV, "BL_PLAN_DEFER", "0") == "1")      # GPU store builds: wait for the dense -> block-local handoff (dense device state released), then build all stores on the emptied device (the async build OOM-ed into the CPU fallback)
function start_plan_async!(c::BLCtx)
    PLAN_TASK[] === nothing || return nothing
    PLAN_DEFER[] && NOISE_GPU[] && c.dev !== nothing && return nothing                  # bl_provider's handoff calls plan_all!
    PLAN_TASK[] = Threads.@spawn plan_all!(c); nothing
end      # CPU path: build the noise stores in the background while the dense chain runs on the GPU
function wait_store(l)                  # the stores of every level <= l are ready (or the background builder has finished / failed)
    t = PLAN_TASK[]; t === nothing && return
    while !istaskdone(t) && LEVELS_DONE[] < l; sleep(0.05); end
    istaskfailed(t) && wait(t); nothing
end
function plan_all!(c::BLCtx)
    geo = PLAN_GEO[]; (geo === nothing || c.dev === nothing || !(NOISE_STORE[] && NOISE32[] && c.dev.w.T == Float32)) && return
    pk = nskey(c, 0)[1:3]; pk in PLANNED && return; push!(PLANNED, pk); PLAN_SMAX[] = parse(Int, get(ENV, "BL_PLAN_SMAX", "64")); acc = Dict{Int,Tuple{NTuple{3,Int},NTuple{3,Int}}}()
    for g in geo
        l = g.level; l <= c.l_base && continue; restr = l == c.mt.levelmax - 1; B = restr ? parse(Int, get(ENV, "BL_BR", string(c.B))) : parse(Int, get(ENV, "BL_B", string(c.B)))
        org = c.mt.lev[l].p_abs; n = g.n; sel = g.sel; ne = length(sel); nth = Threads.nthreads(); parts = Vector{Any}(undef, nth)
        @sync for t in 1:nth                      # explicit tasks (not @threads :static: this runs in the background next to the main task)
            Threads.@spawn begin
                my = Dict{NTuple{3,Int},Tuple{NTuple{3,Int},NTuple{3,Int}}}()
                for e in t:nth:ne
                    s0 = sel[e] - 1; x = org[1] + s0 % n[1]; y = org[2] + (s0 ÷ n[1]) % n[2]; z = org[3] + s0 ÷ (n[1] * n[2]); k = (fld(x, B), fld(y, B), fld(z, B)); o = get(my, k, nothing)
                    my[k] = o === nothing ? ((x, y, z), (x, y, z)) : (min.(o[1], (x, y, z)), max.(o[2], (x, y, z)))
                end
                parts[t] = my
            end
        end
        agg = parts[1]; for t in 2:nth; for (k, v) in parts[t]; o = get(agg, k, nothing); agg[k] = o === nothing ? v : (min.(o[1], v[1]), max.(o[2], v[2])); end; end
        regs = [block_region(k, B, v[1], v[2], (org, n)) for (k, v) in agg]
        for (lv, (mn, mx)) in noise_plan(c, l, regs, restr); _nacc!(acc, lv, mn, mx); end
    end
    PLAN_SMAX[] = 0; noise_store_ensure!(c, acc)
end
const BL_GROUPLOG = Ref(get(ENV, "BL_GROUPLOG", "1") == "1")
function gather(c::BLCtx, l, cells; restricted::Bool=false, multi=nothing)        # cells: 3 x ne Int64 lattice indices (x,y,z) at level l ; returns (psi1 3 x ne, psi2 3 x ne or nothing)
    B = restricted ? parse(Int, get(ENV, "BL_BR", string(c.B))) : parse(Int, get(ENV, "BL_B", string(c.B))); ne = size(cells, 2); out1 = zeros(3, ne); out2 = c.order >= 2 ? zeros(3, ne) : nothing
    outs = multi === nothing ? nothing : [zeros(3, ne) for _ in multi]      # multi: the contexts (species) of ONE block pass sharing every noise cube and its forward FFT; the result is the vector of their psi1 arrays
    t_grp0 = time(); gl, ext = DD.group_blocks(cells, B); pat_ = (c.mt.lev[l].p_abs, c.mt.lev[l].p_n); regs = [block_region(kv[1], B, ext[kv[1]]..., pat_) for kv in gl]
    BL_GROUPLOG[] && (println(Libc.strftime("%H:%M:%S", time()), " [BL] level ", l, ": grouped ", ne, " cells into ", length(gl), " blocks in ", round(time() - t_grp0; digits=2), " s"); flush(stdout))
    # blocks are independent: evaluated by BLOCKTHREADS tasks at a time (default: all Julia threads), each writing its own cells (no shared state besides the read-only base fields and PANPHASIA tables)
    nt = parse(Int, get(ENV, "BL_BLOCKTHREADS", string(min(8, Threads.nthreads()))))
    t_g0 = time()
    c.dev !== nothing && NOISE_STORE[] && NOISE32[] && c.dev.w.T == Float32 && (plan_all!(c); noise_store_ensure!(c, noise_plan(c, l, regs, restricted)))      # white noise of all needed levels over the blocks' bounding boxes, once, on the CPU
    c.dev === nothing || dev_trim!(c.dev, (restricted ? 24.0 : 14.0) * 2.0^30)            # make room for the block tasks (the tile cache fills whatever is free)
    blk = blk_bytes(B, restricted, c.order)                                        # device bytes budgeted per concurrent block (measured peaks are lower; 512^3 noise for restricted)
    if BL_FREEMEM_HOOK[] !== nothing
        nt = max(1, min(nt, Int(floor((BL_FREEMEM_HOOK[]() - 3 * 2.0^30) / blk))))
        c.dev === nothing || (CELL_RESERVE[] = nt * blk + 3 * 2.0^30)                       # the tile cache must leave room for the running blocks
        BL_MEMLOG_HOOK[] !== nothing && BL_MEMLOG_HOOK[]("gather level $l: block tasks = $nt; " * (c.dev === nothing ? "" : dev_cache_report(c.dev)))      # concurrent blocks bounded by measured free device memory
    end
    t_guard = time() - t_g0
    tg_start = time(); c.dev !== nothing && PROFLOG[] && (BL_PROF[] = Dict{String,Float64}())
    nxt = Threads.Atomic{Int}(1); ndone = Threads.Atomic{Int}(0); tg0 = time(); step = max(1, length(gl) ÷ 20)
    println(Libc.strftime("%H:%M:%S", time()), " [BL] gather level ", l, restricted ? " (restricted)" : "", ": ", length(gl), " blocks, ", min(nt, length(gl)), " concurrent"); flush(stdout)
    # blocks run as tasks from a queue.  The first block of every (block size, kind) runs ALONE as a probe: a sampler records the peak of the device pool minus the shared caches (tiles, base fields), and the concurrency of
    # the remaining blocks follows from that measured peak (1.25 x margin), not from an estimate.  A task that still runs out of device memory puts its block back, lowers the allowed concurrency and retries (OOM cannot kill the stage).
    ord = sortperm([-maximum(r[2] .- r[1] .+ 1) for r in regs]; alg=MergeSort)                  # the probe block is the largest one: its measured peak bounds the rest; equal sizes keep the z-slab order
    queue = Channel{Int}(length(gl) + 8); for i in ord; put!(queue, i); end
    remaining = Threads.Atomic{Int}(length(gl)); active = Threads.Atomic{Int}(0); allowed = Threads.Atomic{Int}(1); oomn = Threads.Atomic{Int}(0); taken = Threads.Atomic{Int}(0); stopafter = Threads.Atomic{Int}(typemax(Int))
    tries = Dict{Int,Int}()
    doblock(ib) = begin
        FAKE_OOM[] > 0 && haskey(BLOCK_PEAK, (B, restricted, c.order, l)) && Threads.atomic_sub!(FAKE_OOM_N, 1) > 0 && error("Out of GPU memory (injected test failure)")
        k, idx = gl[ib]; lo, hi = regs[ib]
        if multi !== nothing
            fl = wt(restricted ? "block: dev_restricted_multi (inclusive)" : "block: dev_fields_region_multi (inclusive)") do; restricted ? dev_restricted_multi(multi, l, lo, hi) : [r[:psi] for r in dev_fields_region_multi(multi, l, lo, hi, [:psi])]; end
            fh = wt("block: dev_down multi (D2H)") do; [[dev_down(a) for a in x] for x in fl]; end; foreach(x -> foreach(KAm.unsafe_free!, x), fl)
            wt("block: Float64 convert + index copy (host)") do
                Threads.@threads for q in eachindex(idx)
                    e = idx[q]; i = cells[1, e] - lo[1] + 1; j = cells[2, e] - lo[2] + 1; kk = cells[3, e] - lo[3] + 1
                    @inbounds for s in eachindex(multi), d in 1:3; outs[s][d, e] = fh[s][d][kk, j, i]; end
                end
            end
        else
            if c.dev !== nothing
            f1d = wt(restricted ? "block: dev_restricted (inclusive)" : "block: dev_fields_region psi1 (inclusive)") do; (restricted ? dev_restricted(c, c.dev, l, lo, hi) : dev_fields_region(c, c.dev, l, lo, hi, [:psi])[:psi]); end
            f = wt("block: dev_down psi1 (D2H)") do; [dev_down(a) for a in f1d]; end; foreach(KAm.unsafe_free!, f1d)
            f2 = c.order >= 2 ? (f2d = wt("block: dev_psi2 (inclusive)") do; dev_psi2(c, c.dev, l, lo, hi); end; wt("block: dev_down psi2 (D2H)") do; r_ = [dev_down(a) for a in f2d]; foreach(KAm.unsafe_free!, f2d); r_; end) : nothing
        else
            f = restricted ? restricted_psi_region(c, l, lo, hi) : fields_region(c, l, lo, hi, [:psi])[:psi]; f2 = c.order >= 2 ? psi2_region(c, l, lo, hi) : nothing
        end
            wt("block: Float64 convert + index copy (host)") do
            Threads.@threads for q in eachindex(idx)          # threaded, no Float64 copy of the block (3.07 s/block of the 5.65 at L28 was this loop, single-threaded, on 7e6 selected cells)
                e = idx[q]; i = cells[1, e] - lo[1] + 1; j = cells[2, e] - lo[2] + 1; kk = cells[3, e] - lo[3] + 1
                @inbounds for d in 1:3; out1[d, e] = f[d][kk, j, i]; f2 === nothing || (out2[d, e] = f2[d][kk, j, i]); end
            end
            end
            if c.dev !== nothing && HPLOG[] && GATHDUMP_N[] < 4 && !restricted && !isempty(get(ENV, "BL_DUMP", ""))      # diagnostics: dump block field f and the gathered values of the same block for an offline check
                lock(DEVLOCK) do; GATHDUMP_N[] += 1; end
                Serialization.serialize(joinpath(ENV["BL_DUMP"], @sprintf("blk_L%d_%d_%d_%d.jls", l, lo[1], lo[2], lo[3])), (; level=l, lo, f=[Float32.(x) for x in f], cells=cells[:, idx], out1=out1[:, idx], order=c.order))
            end
            if c.dev !== nothing && HPLOG[] && GATHLOG_N[] < 12 && !restricted           # diagnostics: Laplacian-power proxy of the block field f vs of the gathered values of the same block
                lock(DEVLOCK) do; GATHLOG_N[] += 1; end
                lap(x, i, j, k) = x[k+1, j, i] + x[k-1, j, i] + x[k, j+1, i] + x[k, j-1, i] + x[k, j, i+1] + x[k, j, i-1] - 6 * x[k, j, i]
                sf_ = 0.0; nf_ = 0; for i in 2:B-1, j in 2:B-1, k in 2:B-1; sf_ += lap(f[1], i, j, k)^2; nf_ += 1; end
                pos = Dict{NTuple{3,Int},Int}(); for e in idx; pos[(cells[1, e], cells[2, e], cells[3, e])] = e; end
                sg_ = 0.0; ng_ = 0; for e in idx; x_, y_, z_ = cells[1, e], cells[2, e], cells[3, e]; nb_ = (get(pos, (x_ + 1, y_, z_), 0), get(pos, (x_ - 1, y_, z_), 0), get(pos, (x_, y_ + 1, z_), 0), get(pos, (x_, y_ - 1, z_), 0), get(pos, (x_, y_, z_ + 1), 0), get(pos, (x_, y_, z_ - 1), 0)); any(==(0), nb_) && continue
                    sg_ += (sum(out1[1, q] for q in nb_) - 6 * out1[1, e])^2; ng_ += 1; end
                println("[BL gather] level ", l, " block ", lo, ": Laplacian rms of f (whole block) ", sqrt(sf_ / max(nf_, 1)), " ; of the gathered values (", ng_, " cells with full neighbours) ", ng_ > 0 ? sqrt(sg_ / ng_) : NaN, " ; f(z,y,x) rms ", sqrt(sum(abs2, f[1]) / length(f[1]))); flush(stdout)
            end
        end
        nd_ = Threads.atomic_add!(ndone, 1) + 1; (nd_ % step == 0 || nd_ == length(gl)) && (println(Libc.strftime("%H:%M:%S", time()), " [BL] level ", l, ": ", nd_, "/", length(gl), " blocks, ", round(time() - tg0; digits=1), " s"); flush(stdout))
    end
    isoom(e) = (s_ = sprint(showerror, e); occursin("Out of GPU memory", s_) || occursin("OutOfGPUMemory", string(typeof(e))) || occursin("CUFFT_INTERNAL_ERROR", s_) || occursin("CUFFT_ALLOC_FAILED", s_))
    function worker()
        while remaining[] > 0
            taken[] >= stopafter[] && return
            if active[] >= allowed[]; sleep(0.02); continue; end
            ib = isready(queue) ? (try; take!(queue); catch; 0; end) : 0
            ib == 0 && (sleep(0.02); continue)
            Threads.atomic_add!(taken, 1); Threads.atomic_add!(active, 1)
            try
                doblock(ib); Threads.atomic_sub!(remaining, 1)
            catch e
                if c.dev !== nothing && isoom(e) && allowed[] == 1 && active[] == 1 && get!(tries, ib, 0) < 2        # single task: reclaim (full GC + pool trim) and retry the block
                    tries[ib] += 1; put!(queue, ib); Threads.atomic_sub!(taken, 1); Threads.atomic_add!(oomn, 1)
                    println("[BL oom] level ", l, ": out of device memory with one task, block ", ib, " retried after a full GC"); flush(stdout); GC.gc(); BL_RECLAIM[](); sleep(0.2)
                elseif c.dev !== nothing && isoom(e) && (allowed[] > 1 || active[] > 1)
                    put!(queue, ib); Threads.atomic_sub!(taken, 1); Threads.atomic_sub!(allowed, 1); allowed[] < 1 && (allowed[] = 1); Threads.atomic_add!(oomn, 1)
                    println("[BL oom] level ", l, ": device memory exhausted, block ", ib, " goes back to the queue, concurrency now ", allowed[]); flush(stdout); GC.gc(); BL_RECLAIM[](); sleep(0.5)
                else; println("[BL error] level ", l, " block ", ib, ": ", sprint(showerror, e, catch_backtrace())[1:min(end, 3000)]); flush(stdout); rethrow(); end
            finally; Threads.atomic_sub!(active, 1); end
        end
    end
    pkey = (B, restricted, c.order, l); ntasks = min(nt, length(gl))
    if c.dev !== nothing && BL_USED_HOOK[] !== nothing && !haskey(BLOCK_PEAK, pkey) && length(gl) > 0
        warm_ = PROBE_WARM[] && length(gl) >= 3      # BL_PROBE_WARM=1 (default): a first, unmeasured block creates the FFT plans / kernels (persistent, ~20 GiB of cuFFT workspaces at the first chain); the second block is the probe, so the peak is the task's own live set
        if warm_; allowed[] = 1; stopafter[] = 1; lock(ENSURE_LOCK) do; wait(Threads.@spawn worker()); end; BL_RECLAIM[](); end
        lock(() -> nothing, ENSURE_LOCK); BL_RECLAIM[](); allowed[] = 1; stop = Threads.Atomic{Bool}(false); base0 = BL_USED_HOOK[]() - dev_cache_bytes(c.dev); pk = Threads.Atomic{Float64}(0.0)
        peakby = Dict{String,Float64}(); smp = Threads.@spawn while !stop[]; v = Float64(BL_USED_HOOK[]() - dev_cache_bytes(c.dev) - base0); v > pk[] && (pk[] = v); st_ = CURSTAGE[]; v > get(peakby, st_, -Inf) && (peakby[st_] = v); sleep(0.002); end
        t_p = time(); stopafter[] = warm_ ? 2 : 1; ge0 = GC_EACH[]; PROBE_GC[] && (GC_EACH[] = true)      # BL_PROBE_GC=1 (default): young GC after every stage of the probe block, so unreachable arrays of earlier stages do not count as live: the lazily collected garbage inflated the measured peak 2-4x (L27 restricted: 17.6 vs ~4 GiB live) and limited the gather to 1 task
        lock(ENSURE_LOCK) do; wp = Threads.@spawn worker(); wait(wp); end; GC_EACH[] = ge0; stop[] = true; wait(smp); stopafter[] = typemax(Int)
        v1_ = Float64(BL_USED_HOOK[]() - dev_cache_bytes(c.dev) - base0); BL_RECLAIM[](); v2_ = Float64(BL_USED_HOOK[]() - dev_cache_bytes(c.dev) - base0)
        println("[BL peak]    after the probe block: ", round(v1_ / 2.0^30; digits=2), " GiB above the start (", round(v2_ / 2.0^30; digits=2), " GiB after a full GC = persistent; the rest is unfreed garbage)")
        BLOCK_PEAK[pkey] = max(pk[], 0.25 * 2.0^30)
        GC_EACH[] && for (k_, v_) in sort(collect(GARB); by=x -> -x[2])[1:min(10, length(GARB))]; println("[BL garbage]  ", rpad(k_, 58), @sprintf("%7.2f GiB released by GC after the stage (summed)", v_ / 2.0^30)); end; empty!(GARB)
        for (k_, v_) in sort(collect(peakby); by=x -> -x[2])[1:min(8, length(peakby))]; println("[BL peak]    ", rpad(k_, 58), @sprintf("%7.2f GiB", v_ / 2.0^30)); end
        println("[BL probe] level ", l, restricted ? " (restricted)" : "", " B=", B, ": one block alone took ", round(time() - t_p; digits=1), " s, device peak of the task (pool minus tile and base caches) ", round(pk[] / 2.0^30; digits=2), " GiB (estimate was ", round(blk / 2.0^30; digits=2), " GiB)"); flush(stdout)
    end
    if haskey(BLOCK_PEAK, pkey) && BL_FREEMEM_HOOK[] !== nothing
        blk = 1.25 * BLOCK_PEAK[pkey] + 0.25 * 2.0^30
        nt = max(1, min(parse(Int, get(ENV, "BL_BLOCKTHREADS", string(min(8, Threads.nthreads())))), Int(floor((BL_FREEMEM_HOOK[]() - 3 * 2.0^30) / blk)))); ntasks = min(nt, length(gl))
        c.dev === nothing || (CELL_RESERVE[] = nt * blk + 3 * 2.0^30)
        BL_MEMLOG_HOOK[] !== nothing && BL_MEMLOG_HOOK[]("gather level $l: measured task peak " * string(round(BLOCK_PEAK[pkey] / 2.0^30; digits=2)) * " GiB -> block tasks = $nt")
    end
    restricted && haskey(ENV, "BL_FORCE_TASKS_R") && (ntasks = min(parse(Int, ENV["BL_FORCE_TASKS_R"]), length(gl)))      # restricted level only (the probe peak includes lazily collected garbage; the OOM retry bounds the concurrency)
    haskey(ENV, "BL_FORCE_TASKS") && (ntasks = min(parse(Int, ENV["BL_FORCE_TASKS"]), length(gl)))      # diagnostic: ignore the memory-derived concurrency
    allowed[] = max(1, ntasks)
    @sync for _ in 1:max(1, ntasks); Threads.@spawn worker(); end
    oomn[] > 0 && (println("[BL oom] level ", l, ": ", oomn[], " blocks were retried after out-of-memory"); flush(stdout))
    if c.dev !== nothing && PROFLOG[] && BL_PROF[] !== nothing
        p = BL_PROF[]; BL_PROF[] = nothing; wall = time() - tg_start
        println("[BL prof] level ", l, restricted ? " (restricted)" : "", ": ", length(gl), " blocks, ", min(nt, length(gl)), " tasks, gather wall ", round(wall; digits=1), " s (", round(wall / length(gl); digits=2), " s/block); memory guard before the tasks (trim + free-memory query) ", round(t_guard; digits=2), " s; stage times are SUMS over the block tasks (device-synced; nested entries inclusive):")
        for (k, v) in sort([(k, v) for (k, v) in p if !startswith(k, "#")]; by=x -> -x[2])[1:min(16, count(!startswith(first(x), "#") for x in p))]; println("[BL prof]    ", rpad(k, 58), @sprintf("%9.1f s  %6.2f s/block  x%d", v, v / length(gl), round(Int, get(p, "#" * k, 0)))); end
        flush(stdout)
    end
    multi === nothing ? (out1, out2) : outs
end
"""
    bl_provider(inner, ctx) -> provider
`inner` = the dense provider created with `capture = bl_capture(ctx)`.  ld.level <= l_base: dense (its result is returned unchanged); above: gathered psi1' (3 x ne), psi2' and the frame
vectors V (psi at the cell containing q_ref) from the block-local recursion; needs ld.sel.
"""
function bl_provider(inner, c::BLCtx)
    released = Ref(false)
    return function (ld)
        ld isa Symbol && return inner(ld)                    # :offload / :reload of the dense chain state
        ld.level <= c.l_base && return inner(ld)
        if !released[]                                       # handoff dense -> block-local: free the dense chain's device state and plans, log usage before and after
            released[] = true; BL_MEMLOG_HOOK[] !== nothing && BL_MEMLOG_HOOK[]("handoff, before release")
            inner(:release); BL_RECLAIM[](); HANDOFF_DONE[] = true; BL_MEMLOG_HOOK[] !== nothing && BL_MEMLOG_HOOK[]("handoff, after release")
        end
        haskey(ld, :sel) && ld.sel !== nothing || error("BlockLocal: the provider needs ld.sel above the base level")
        t_p0 = time()
        PLAN_TASK[] === nothing ? plan_all!(c) : wait_store(ld.level)       # noise stores of every level over the blocks of the whole run (once per hierarchy; built in the background when start_plan_async! ran)
        HPSCALE[] = 1.0 / Float64(ld.D)                        # the dense levels carry psi/D (delta/D input): the HP of the block-local levels must too
        l = ld.level; n = ld.n; sel = ld.sel; ne = length(sel)
        org = c.mt.lev[l].p_abs                                                        # lattice index (x,y,z) of the first element of the level patch (stored frame)
        cells = Matrix{Int64}(undef, 3, ne)
        Threads.@threads for e in 1:ne; @inbounds (s0 = sel[e] - 1; cells[1, e] = org[1] + s0 % n[1]; cells[2, e] = org[2] + (s0 ÷ n[1]) % n[2]; cells[3, e] = org[3] + s0 ÷ (n[1] * n[2])); end
        t_p1 = time()
        restr = l == c.mt.levelmax - 1                                                 # MUSIC restricts the finest level onto L(LEV-1): psi1 there from the box mean of delta_LEV
        a1, a2 = gather(c, l, cells; restricted=restr); t_p2 = time()
        nlev = Int64(2)^l; fsh = Int64(2)^(l - c.mt.levelmin); gt = ntuple(d -> mod(Int64(floor(ld.q_ref[d] / ld.dx)), nlev), 3); gs = ntuple(d -> mod(gt[d] + Int64(ld.shift[d]) * fsh, nlev), 3)
        rc = reshape(Int64[gs[1], gs[2], gs[3]], 3, 1); Vr1, Vr2 = gather(c, l, rc; restricted=restr)
        V = Vr1[:, 1]; V2 = c.order >= 2 ? Vr2[:, 1] : zeros(3)
        t_p3 = time()
        c.dev === nothing || dev_release!(c.dev)                                       # free the cell-tile / FFT-plan caches (device memory is shared with the dense chain of the next tier)
        res = (a1 .- V, a2 === nothing ? nothing : a2 .- V2, V, V2)
        println(Libc.strftime("%H:%M:%S", time()), " [BL] provider level ", l, ": wait_store+cells ", round(t_p1 - t_p0; digits=1), " s, gather ", round(t_p2 - t_p1; digits=1), " s, V gather ", round(t_p3 - t_p2; digits=1), " s, release+sub ", round(time() - t_p3; digits=1), " s"); flush(stdout)
        return res
    end
end
include(joinpath(@__DIR__, "blocklocal_dev.jl"))
end # module
