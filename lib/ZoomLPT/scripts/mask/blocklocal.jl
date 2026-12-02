# R7 block-local ICs: provider wrapper (P17_BLOCKLOCAL).  Levels <= l_base: the DENSE provider (unchanged, its full-patch state exported through `capture`);
# levels above: psi1 / psi2 at the selected cells by the block-local recursion (sharp PANPHASIA noise, MUSIC's Meyer splice, three separable 1-D b kernels of half-width S):
#     F_l(R) = I8[ b (x) F_{l-1} ](R) + HP_l(R)  (F = psi1, T);  psi2_l = I8[ b (x) psi2_{l-1} ] + Poisson[(1-b) Sd(T_l) w] on R +- H2.
# Validated at the provider interface against the dense chain (test_bl_provider.jl).  CPU Float64 reference implementation; the GPU port reuses the same blocks.
# Not yet here: the restricted L(LEV-1) path (MUSIC's music_conv_finish) and the GPU base export (T of the KA state).
module BlockLocal
using Panphasia, ZoomLPT, KernelAbstractions, FFTW, Printf, Statistics
const P = Panphasia; const DD = ZoomLPT.DeepDisp
export BLCtx, bl_context, bl_capture, bl_provider

mutable struct BLCtx
    pm::Any; e::Any; mt::Any; tf::Any; L::Float64; m::Int; hH::Int; S::Int; H2::Int; B::Int; l_base::Int
    filt::Any                                  # nothing or k -> B_i(k) (growth-component filter of psi1)
    order::Int
    base::Dict{Int,Any}                        # level -> (lo (x,y,z lattice of element 1), psi (3 x (z,y,x)), T (6 x ..) or nothing, psi2 (3 x ..) or nothing)
end
function bl_context(dn; l_base, hH=32, S=48, H2=24, B=64, filt=nothing, order=2)
    pm = P.music_meta(dn); BLCtx(pm, P.Engine(KernelAbstractions.CPU()), DD.noise_meta(dn), DD.read_tf_table(joinpath(dn, "tf1.bin")), 16384.0, 4, hH, S, H2, B, l_base, filt, order, Dict{Int,Any}())
end
# --- the provider's `capture` hook: store the dense base level as absolute fields (z,y,x arrays) -----------------------------------------------------------------------------
function bl_capture(ctx::BLCtx)
    return function (level, lv, res)
        level == ctx.l_base || return nothing
        ab(A, V) = [permutedims(A[:, :, :, c] .+ V[c], (3, 2, 1)) for c in 1:3]
        ctx.base[level] = (; lo=Tuple(Int.(lv.start)), psi=ab(res.ψ, res.V), psi2=ab(res.ψ2, res.V2), T=[permutedims(res.T[:, :, :, q], (3, 2, 1)) for q in 1:6])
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
    n = size(Rb, 1); dx = dxl(c, l); km = kmaxl(c, l); mm = mode(n); k1 = 2π .* mm ./ (n * dx); fn = (2π)^1.5 / ((n * dx)^1.5 * n^1.5); X = fft(Rb); filt = c.filt
    outs = Dict(k => [similar(X) for _ in 1:(k == :T ? 6 : 3)] for k in kinds)
    Threads.@threads for cc in 1:n; for b in 1:n, a in 1:n
        kz, ky, kx = k1[a], k1[b], k1[cc]; kq2 = kz^2 + ky^2 + kx^2
        if kq2 == 0; for k in kinds, o in outs[k]; o[a, b, cc] = 0; end; continue; end
        kq = sqrt(kq2); w = X[a, b, cc] * Tk(c.tf, kq) * fn * (1 - meyer(kz, km) * meyer(ky, km) * meyer(kx, km)); kv = (kx, ky, kz); mv = (mm[cc], mm[b], mm[a])
        for k in kinds
            if k == :psi; wf = filt === nothing ? w : w * filt(kq); for d in 1:3; outs[k][d][a, b, cc] = abs(mv[d]) == n ÷ 2 ? 0.0im : im * kv[d] / kq2 * wf; end
            else; for (q, (i, j)) in enumerate(TIJ); outs[k][q][a, b, cc] = kv[i] * kv[j] / kq2 * w; end; end
        end
    end; end
    Dict(k => [real(bfft(o)) for o in v] for (k, v) in outs)
end
function kern1(c, l)
    N = 8192; dxc = 2dxl(c, l); mm = mode(N); k = 2π .* mm ./ (N * dxc); w = [meyer(x, kmaxl(c, l)) for x in k]; kr = real(ifft(w)); [kr[mod(j, N)+1] for j in -c.S:c.S]
end
function conv1(A, ax, ker)
    S = (length(ker) - 1) ÷ 2; n = size(A, ax); out = zeros(ntuple(d -> d == ax ? n - 2S : size(A, d), 3))
    for (j, kv) in enumerate(ker); off = j - 1; out .+= kv .* view(A, ntuple(d -> d == ax ? (off+1:off+n-2S) : (1:size(A, d)), 3)...); end
    out
end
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
    nb = maximum(n) + 2c.hH; nb += mod(-nb, 4); gl = P.level_geom(c.pm, l); bs = base_idx(c, l); cen = ntuple(a -> lo[a] - (nb - n[a]) ÷ 2, 3)
    gb = P.LevelGeom(gl.level, gl.level_p, (nb, nb, nb), ntuple(a -> gl.rel[a] + (cen[a] - bs[a]), 3), gl.abs0, gl.per)
    hb = hp_multi(c, P.level_noise(c.e, gb), l, kinds); o = ntuple(a -> lo[a] - cen[a], 3)
    Dict(k => [lp .+ h[o[3]+1:o[3]+n[3], o[2]+1:o[2]+n[2], o[1]+1:o[1]+n[1]] for (lp, h) in zip(lowpass(c, pf[k], l, lo, n), hb[k])] for k in kinds)
end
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
# --- gather at selected cells (3 x ne lattice indices), absolute psi1 / psi2 ------------------------------------------------------------------------------------------------------
function gather(c::BLCtx, l, cells)        # cells: 3 x ne Int64 lattice indices (x,y,z) at level l ; returns (psi1 3 x ne, psi2 3 x ne or nothing)
    B = c.B; ne = size(cells, 2); out1 = zeros(3, ne); out2 = c.order >= 2 ? zeros(3, ne) : nothing
    key = [(fld(cells[1, e], B), fld(cells[2, e], B), fld(cells[3, e], B)) for e in 1:ne]; groups = Dict{NTuple{3,Int},Vector{Int}}()
    for (e, k) in enumerate(key); push!(get!(groups, k, Int[]), e); end
    for (k, idx) in groups
        lo = (k[1] * B, k[2] * B, k[3] * B); hi = lo .+ (B - 1)
        f = fields_region(c, l, lo, hi, [:psi])[:psi]; f2 = c.order >= 2 ? psi2_region(c, l, lo, hi) : nothing
        for e in idx; i = cells[1, e] - lo[1] + 1; j = cells[2, e] - lo[2] + 1; kk = cells[3, e] - lo[3] + 1
            for d in 1:3; out1[d, e] = f[d][kk, j, i]; f2 === nothing || (out2[d, e] = f2[d][kk, j, i]); end; end
    end
    (out1, out2)
end
"""
    bl_provider(inner, ctx) -> provider
`inner` = the dense provider created with `capture = bl_capture(ctx)`.  ld.level <= l_base: dense (its result is returned unchanged); above: gathered psi1' (3 x ne), psi2' and the frame
vectors V (psi at the cell containing q_ref) from the block-local recursion; needs ld.sel.
"""
function bl_provider(inner, c::BLCtx)
    return function (ld)
        ld.level <= c.l_base && return inner(ld)
        haskey(ld, :sel) && ld.sel !== nothing || error("BlockLocal: the provider needs ld.sel above the base level")
        l = ld.level; n = ld.n; sel = ld.sel; ne = length(sel)
        org = c.mt.lev[l].p_abs                                                        # lattice index (x,y,z) of the first element of the level patch (stored frame)
        cells = Matrix{Int64}(undef, 3, ne)
        for (e, s) in enumerate(sel); s0 = s - 1; cells[1, e] = org[1] + s0 % n[1]; cells[2, e] = org[2] + (s0 ÷ n[1]) % n[2]; cells[3, e] = org[3] + s0 ÷ (n[1] * n[2]); end
        a1, a2 = gather(c, l, cells)
        nlev = Int64(2)^l; fsh = Int64(2)^(l - c.mt.levelmin); gt = ntuple(d -> mod(Int64(floor(ld.q_ref[d] / ld.dx)), nlev), 3); gs = ntuple(d -> mod(gt[d] + Int64(ld.shift[d]) * fsh, nlev), 3)
        rc = reshape(Int64[gs[1], gs[2], gs[3]], 3, 1); Vr1, Vr2 = gather(c, l, rc)
        V = Vr1[:, 1]; V2 = c.order >= 2 ? Vr2[:, 1] : zeros(3)
        return (a1 .- V, a2 === nothing ? nothing : a2 .- V2, V, V2)
    end
end
end # module
