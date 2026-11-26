# deepdisp_ooc.jl — IC-fast 4 (docs/zoomlpt/reports/IC_fast4.md): the DeepDisp level step for levels whose fields do not fit the device.
# Included inside `module DeepDisp` after deepdisp_ka.jl.
#
# Level 28: the finest patch is ~1556^3 (ψ alone 3 x 15 GB Float32, T 6 x 15 GB), level 27 ~1030^3; the round-3 `ka_level!` keeps every field of a level
# on the device.  `ka_level_host!` is the same step with the LEVEL's fields host-resident (plain Float32 arrays, one per component):
#   * the coarse-footprint solves (B, BT, B2: (n/2)^3 blocks) stay on the device, unchanged (`_iso_ka!`: resident / pruned / parity);
#   * the fine padded solves (δ -> ψ, T; Sw -> ψ2) go through StreamFFT Path B (pinned host spectra, slab / pencil passes, 3 CUDA streams) with the
#     device multiplier `_kmulB_k!` = `_kmul_k!` per pencil block (the same `_mfac`, incl. the Float32 filter lookup `_ftab32`): only the FFT factorisation
#     differs from the in-core path (round-off);
#   * the fine evaluation (`_fit_eval_ka!`, separable IC-fast 3 form), S / Sw and the child footprint blocks stream over z-slabs of the host fields
#     (per-cell arithmetic identical to the in-core kernels, so these steps are bit-identical; only the Float64 sum of Sw is reduced per slab);
#   * the gather of the selected cells and the frame subtraction (ψ .-= T(V)) are done on the host with the same Float32 arithmetic.
# Selected per level by `_host_level(n, order, child)` (device bytes of the in-core step > DEEPDISP_KA_RESIDENT_GIB, default 34) or forced for levels with
# at least DEEPDISP_KA_HOST_N cells (tests: a level that fits both ways).

const KA_RESIDENT = Ref{Union{Nothing,Float64}}(nothing)
_resident_budget() = (KA_RESIDENT[] === nothing && (KA_RESIDENT[] = parse(Float64, get(ENV, "DEEPDISP_KA_RESIDENT_GIB", "34")) * 2^30); KA_RESIDENT[]::Float64)
const KA_HOST_N = Ref{Union{Nothing,Int}}(nothing)
_host_nforce() = (KA_HOST_N[] === nothing && (KA_HOST_N[] = parse(Int, get(ENV, "DEEPDISP_KA_HOST_N", "0"))); KA_HOST_N[]::Int)
"""
    ka_level_bytes(n, order, haschild; T = Float32) -> device bytes of the in-core `ka_level!` step (peak, estimated)
Fields: δ, ψ (3), T (6, if needed), S + Sw, ψ2 (3) of the level, the parent footprint state (n/2)^3 x 14 and the padded-solve buffers (parity path, 3 Q^3
complex with Q = n for the P = 2n grid; the finest level frees T before ψ2).
"""
function ka_level_bytes(n, order, haschild; T=Float32)
    N = prod(Float64.(n)); s = sizeof(T)
    needT = order >= 2 || haschild
    f = 1 + 3 + (needT ? 6 : 0) + (order >= 2 ? 2 + 3 : 0)
    order >= 2 && !haschild && (f -= 6)                     # finest level: T freed once S is formed
    return s * N * (f + 14 / 8 + 6)
end
_host_level(n, order, haschild, backend) = !(backend isa KA.CPU) && ((_host_nforce() > 0 && prod(n) >= _host_nforce()) || ka_level_bytes(n, order, haschild) > _resident_budget())

const OOC_ENGINE = Ref{Any}(nothing)
"the StreamFFT engine of the host-resident levels (Path B; device budget DEEPDISP_OOC_GIB, default 30; host spectra per output group DEEPDISP_OOC_HOST_GIB, default 200)"
function _ooc_engine(::Type{T}) where {T}
    e = OOC_ENGINE[]
    (e === nothing || typeof(e).parameters[1] !== T) || return e
    OOC_ENGINE[] = StreamFFT.Engine(T; budget=Int(round(parse(Float64, get(ENV, "DEEPDISP_OOC_GIB", "30")) * 2^30)),
                                    host_budget=Int(round(parse(Float64, get(ENV, "DEEPDISP_OOC_HOST_GIB", "200")) * 2^30)), path=:B,
                                    group=parse(Int, get(ENV, "DEEPDISP_OOC_GROUP", "0")))     # IC-fast 5: DEEPDISP_OOC_GROUP = 1: one output spectrum pinned at a time
    return OOC_ENGINE[]
end
"drop the pinned host spectra of the out-of-core engine (after the last host-resident level)"
ooc_release!() = (OOC_ENGINE[] === nothing || StreamFFT.release!(OOC_ENGINE[]); nothing)

# the Poisson multiplier on one pencil block of the half spectrum (rows i0+1 .. i0+c of dim 1): `_kmul_k!` with the block's global row index
@kernel function _kmulB_k!(Y, @Const(X), i0::Int, P1h::Int, P1::Int, P2::Int, P3::Int, kind::Int, a::Int, b::Int, coef::Float64, h::Float64,
                           usef::Bool, @Const(ft), u0::Float64, du::Float64, nt::Int, lowp::Bool, @Const(fk), f32f::Bool)
    il, j, k = @index(Global, NTuple)
    i = i0 + il
    if i > P1h
        @inbounds Y[il, j, k] = zero(eltype(Y))
    else
        f1 = i - 1; f2 = _sfreq(j, P2); f3 = _sfreq(k, P3)
        @inbounds x = X[il, j, k]
        TT = typeof(real(x))
        fac = TT(lowp ? (f32f ? _mfac(TT, f1, f2, f3, P1, P2, P3, h, kind, a, b, coef, usef, ft, u0, du, nt, fk) : _mfac(TT, f1, f2, f3, P1, P2, P3, h, kind, a, b, coef, usef, ft, u0, du, nt)) :
                     _mfac(Float64, f1, f2, f3, P1, P2, P3, h, kind, a, b, coef, usef, ft, u0, du, nt))
        @inbounds Y[il, j, k] = kind == 1 ? Complex(-imag(x) * fac, real(x) * fac) : x * fac
    end
end

"""
    _iso_ooc!(w, outs, src, pad, h; ftab)
The fine padded solve of `_iso_ka!` with HOST source and outputs: `src` (host n-array, any real type: converted to w.T as `_devT` does) on P = n + 2 pad,
`outs` = [(dest::Array{w.T,3}, kind, a, b, coef)] (alpha = 1, acc = false: the fine solves write their fields).  StreamFFT Path B with `_kmulB_k!`.
"""
function _iso_ooc!(w::KAWork, outs, src, pad::Int, h::Float64; ftab)
    n = size(src); P = n .+ 2pad; eng = _ooc_engine(w.T)
    usef, ft, u0, du, nt = ftab[1:5]; fk = _fk(ftab); P1h = P[1] ÷ 2 + 1
    lowp = _f32mult(); f32f = _f32filt()
    kmul = (io, y, x, i0, c) -> (o = outs[io]; _launch!(_kmulB_k!, w.backend, size(y), y, x, i0, P1h, P..., o[2], o[3], o[4], Float64(o[5]), h, usef, ft, u0, du, nt, lowp, fk, f32f))
    so = [StreamFFT.Out(o[1]; off=(pad, pad, pad)) for o in outs]
    @kprof w "ooc_iso" StreamFFT.spectral_apply!(eng, src, so; P, off=(pad, pad, pad), kmul)
    return nothing
end

# ---- z-slab streaming of host fields
"z-slab ranges of a host n-array whose slab (n1, n2, zc) of `bpc` bytes per cell (all buffers of one step) stays under DEEPDISP_OOC_SLAB_GIB (default 4)"
function _zslabs(n, bpc)
    cap = parse(Float64, get(ENV, "DEEPDISP_OOC_SLAB_GIB", "4")) * 2^30
    zc = clamp(floor(Int, cap / (bpc * n[1] * n[2])), 1, n[3])
    return [k0:min(n[3], k0 + zc - 1) for k0 in 1:zc:n[3]]
end
# a contiguous z-slab of a host 3-array to / from the start of a device buffer (plain synchronous copies)
_up!(d, A::Array, ks) = (m = size(A, 1) * size(A, 2); copyto!(d, 1, A, (first(ks) - 1) * m + 1, m * length(ks)); d)
_down!(A::Array, d, ks) = (m = size(A, 1) * size(A, 2); copyto!(A, (first(ks) - 1) * m + 1, d, 1, m * length(ks)); A)

"""
    _fit_eval_host!(w, dpsi, dT, B, BT, fpn, cstart, fstart, fn, hc; D, rfit, r1, r2, nfit, ac, af)
`_fit_eval_ka!` (the separable IC-fast 3 evaluation) for HOST destinations `dpsi` (3 arrays or nothing), `dT` (6 arrays or nothing); B, BT on the device.
Per z-slab of the destination: T1 / T2 of the footprint planes the slab's band interpolation reads, then `_fine_eval3_k!` on the slab (bit-identical per cell).
"""
function _fit_eval_host!(w::KAWork, dpsi, dT, B, BT, fpn, cstart, fstart, fn, hc; D=16, rfit=0.9, r1=0.7, r2=0.9, nfit=28, ac=0.0, af=0.0)
    be = w.backend
    st = ntuple(d -> max(1, round(Int, fpn[d] / nfit)), 3); cells = ntuple(d -> 1:st[d]:fpn[d], 3)
    Bs, BTs = @kprof w "fit_sample" begin
        Bh = Array{Float64}(Array(B[cells..., :])); BTh = BT === nothing ? nothing : Array{Float64}(Array(BT[cells..., :]))
        ([Bh[:, :, :, d] for d in 1:3], BTh === nothing ? nothing : [BTh[:, :, :, q] for q in 1:6])
    end
    hf = @kprof w "fit_lsq" _harm_coefs(Bs, BTs, fpn, hc; D, rfit, nfit, ac)
    hb = hf.hb; q = hf.q; sigma = hf.sigma; cen = hf.cen; s = hf.s; ops(i) = i == 1 ? hb.Dx : i == 2 ? hb.Dy : hb.Dz
    @kprof w "fit_eval_ooc" begin
        uf = ntuple(d -> [(((fstart[d] + i + 0.5) / 2 - cstart[d]) - cen[d]) / s for i in 0:fn[d]-1], 3)
        xc = ntuple(d -> [(((fstart[d] + i + 0.5) / 2 - cstart[d]) - cen[d]) for i in 0:fn[d]-1], 3)
        Ff = ntuple(d -> phimat(uf[d], D + 1), 3)
        fpl = DLevel(0, ntuple(d -> cstart[d], 3), fpn, zeros(0, 0, 0)); fl = DLevel(0, fstart, fn, zeros(0, 0, 0))
        Wm = interp_mats(fl, fpl, 4); bands = map(_band4, Wm)
        dux, duy, duz = _dev(w, uf[1]), _dev(w, uf[2]), _dev(w, uf[3]); dxc = map(v -> _dev(w, v), xc); dFz = _dev(w, Ff[3])
        dl12 = (_dev(w, bands[1][1]), _dev(w, bands[2][1])); dw = map(b -> _dev(w, b[2]), bands); lzh = bands[3][1]
        dFy = _dev(w, Ff[2]); D1 = hb.D + 1
        A2 = KA.allocate(be, Float64, fn[1], fn[2], D1)
        jobs = Any[]
        dpsi === nothing || for d in 1:3
            push!(jobs, (dpsi[d], ops(d) * q ./ sigma, -af * hc, d, view(B, :, :, :, d)))
        end
        dT === nothing || for qq in 1:6
            a, b = _TPAIRS[qq]
            push!(jobs, (dT[qq], -(ops(a) * ops(b) * q) ./ sigma^2, qq <= 3 ? af : 0.0, 0, view(BT, :, :, :, qq)))
        end
        slabs = _zslabs(fn, 4 + 8 * 2 + 8)                             # dest Float32 + T2 (and T1 ~ half) Float64 per slab cell
        zcmax = maximum(length, slabs)
        dd = KA.allocate(be, w.T, fn[1], fn[2], zcmax)
        Kmx = maximum(min(fpn[3], lzh[last(ks)] + 3) - lzh[first(ks)] + 1 for ks in slabs)
        T1 = KA.allocate(be, Float64, fn[1], fpn[2], Kmx); T2 = KA.allocate(be, Float64, fn[1], fn[2], Kmx)
        for (dst, coef, afv, ad, src) in jobs
            afs, afc = ad == 0 ? (afv, 0.0) : (0.0, afv)
            @kprof w "fe_slab" begin
                C = _tensor(hb, coef); A1 = reshape(Ff[1] * reshape(C, D1, D1 * D1), fn[1], D1, D1)
                dA1 = _dev(w, A1); _launch!(_slab_k!, be, (fn[1], fn[2], D1), A2, dA1, dFy, D1); KA.synchronize(be); _free!(dA1)
            end
            for ks in slabs
                K0 = lzh[first(ks)]; K1 = min(fpn[3], lzh[last(ks)] + 3); nK = K1 - K0 + 1; zc = length(ks)
                dc = view(dd, :, :, 1:zc); t1 = view(T1, :, :, 1:nK); t2 = view(T2, :, :, 1:nK)
                @kprof w "ooc_io" (_up!(dd, dst, ks); KA.synchronize(be))
                @kprof w "fe_kern" begin
                    dlz = _dev(w, lzh[ks] .- (K0 - 1))
                    _launch!(_sepx_k!, be, (fn[1], fpn[2], nK), t1, view(src, :, :, K0:K1), dl12[1], dw[1])
                    _launch!(_sepy_k!, be, (fn[1], fn[2], nK), t2, t1, dl12[2], dw[2])
                    _launch!(_fine_eval3_k!, be, (fn[1], fn[2], zc), dc, A2, view(dFz, ks, :), D1, dux, duy, view(duz, ks), r1, r2, afs, afc, ad,
                             dxc[1], dxc[2], view(dxc[3], ks), t2, dlz, view(dw[3], :, ks))
                    KA.synchronize(be); _free!(dlz)
                end
                @kprof w "ooc_io" _down!(dst, dd, ks)
            end
        end
        foreach(_free!, (A2, T1, T2, dd, dFy, dux, duy, duz, dFz)); foreach(_free!, dxc); foreach(_free!, dl12); foreach(_free!, dw)
    end
    return nothing
end

"S = (tr T)^2 - tr T^2 and the edge-windowed Sw on z-slabs of the host T components (`_S_k!`); returns (S or nothing, Sw, Float64 sum of Sw)"
function _S_host(w::KAWork, Th, dwh, n; wantS::Bool)
    be = w.backend; T = w.T
    S = wantS ? Array{T,3}(undef, n...) : nothing; Sw = Array{T,3}(undef, n...)
    slabs = _zslabs(n, 4 * 8); zcmax = maximum(length, slabs)
    dT = [KA.allocate(be, T, n[1], n[2], zcmax) for _ in 1:6]; dS = KA.allocate(be, T, n[1], n[2], zcmax); dSw = similar(dS)
    dwx = _dev(w, dwh[1]); dwy = _dev(w, dwh[2]); dwz = _dev(w, dwh[3])
    tot = 0.0
    for ks in slabs
        zc = length(ks); v(A) = view(A, :, :, 1:zc)
        @kprof w "ooc_io" (for q in 1:6; _up!(dT[q], Th[q], ks); end; KA.synchronize(be))
        @kprof w "S" _launch!(_S_k!, be, (n[1], n[2], zc), v(dS), v(dSw), map(v, dT)..., dwx, dwy, view(dwz, ks))
        tot += @kprof w "sums" mapreduce(Float64, +, v(dSw))
        @kprof w "ooc_io" (wantS && _down!(S, dS, ks); _down!(Sw, dSw, ks))
    end
    foreach(_free!, dT); foreach(_free!, (dS, dSw, dwx, dwy, dwz))
    return S, Sw, tot
end

"host gather of the selected cells with the frame subtraction: out[d, e] = Float64(A[d][sel[e]] - T(V[d])) (= the in-core ψ .-= T(V) then `_gather_host`)"
function _gather_host_ooc(A::Vector{<:Array{T,3}}, sel::AbstractVector{<:Integer}, V) where {T}
    ne = length(sel); out = Matrix{GATHER32[] ? T : Float64}(undef, 3, ne); Vt = ntuple(d -> T(V[d]), 3)
    Threads.@threads for ch in 1:max(1, cld(ne, 1 << 20))
        lo = (ch - 1) * (1 << 20) + 1; hi = min(ne, ch << 20)
        @inbounds for e in lo:hi, d in 1:3; out[d, e] = A[d][sel[e]] - Vt[d]; end
    end
    return out
end
"the child footprint blocks of host fields (ψ, ψ2 with the frame subtracted in the field precision) on the device + the Float64 δ sum (`_fpblocks`)"
function _fpblocks_host(w, lv_n, lv_start, child, ψ, Vn, T6, ψ2, V2n, S, δhost)
    child === nothing && return (nothing, nothing, nothing, nothing, nothing, 0.0)
    lo = ntuple(d -> Int(child.start[d] ÷ 2 - lv_start[d]), 3); hi = ntuple(d -> lo[d] + child.n[d] ÷ 2, 3)
    (all(lo .>= 0) && all(hi .<= lv_n) && all(iseven.(child.start)) && all(iseven.(child.n))) || error("level $(child.l): footprint outside parent or odd start/size")
    fp = ntuple(d -> lo[d]+1:hi[d], 3); TT = w.T
    function blk(As, V)
        As === nothing && return nothing
        h = Array{TT,4}(undef, length.(fp)..., length(As))
        Threads.@threads for q in eachindex(As)
            Vq = V === nothing ? zero(TT) : TT(V[q])
            @inbounds h[:, :, :, q] .= V === nothing ? view(As[q], fp...) : view(As[q], fp...) .- Vq
        end
        return _dev(w, h)
    end
    δfp = view(δhost, fp...)
    return (blk(ψ, Vn), blk(T6, nothing), blk(ψ2, V2n), blk(S === nothing ? nothing : [S], nothing), _devT(w, δfp), sum(δfp))
end
_tohost(A) = A === nothing ? nothing : (h = Array(A); _free!(A); h)

"""
    ka_level_host!(w, pr, lv, child, L, c; ...) -> (state, ψ_host, ψ2_host)
`ka_level!` with the level's fields host-resident (see the file header).  Same arguments and results.
"""
function ka_level_host!(w::KAWork, pr::KAState, lv::DLevel, child, L, c; order=2, ftab, hdeg=16, rfit=0.9, r1=0.7, r2=0.9, sring_max=12, padfrac=0.5, filter_B0=1.0, out_psi1=true, sel=nothing)
    _ka_owner!()
    be = w.backend; T = w.T
    h = L / 2.0^lv.l; p = round(Int, padfrac * maximum(lv.n)); p2 = _pad2(lv.n, 2 * (p ÷ 2)); hc = 2h
    fpn = ntuple(d -> lv.n[d] ÷ 2, 3); cs = ntuple(d -> lv.start[d] ÷ 2, 3)
    needT = order >= 2 || child !== nothing
    n = lv.n
    sumδ = sum(lv.δ)
    # (1) the coarse-footprint solves on the device (they only need the parent state): B, BT; for order 2 also Swc -> B2
    B = pr.fpψ; BT = pr.fpT
    @kprof w "iso" _iso_ka!(w, vcat(_psi_outs(B, 1.0, -1.0, true), _T_outs(BT, -1.0, true)), pr.fpδ, p2 ÷ 2, hc; ftab)
    sring = clamp(round(Int, minimum(n) / 8), 2, sring_max)
    B2 = nothing; sumSwc = 0.0
    if order >= 2
        w1 = ntuple(d -> [sin(π / 2 * min(1.0, (min(i, n[d] - 1 - i) + 0.5) / sring))^2 for i in 0:n[d]-1], 3)
        wc1 = ntuple(d -> (v = w1[d]; [(v[2i-1] + v[2i]) / 2 for i in 1:n[d]÷2]), 3)
        dwc = map(v -> _dev(w, v), wc1)
        Swc = similar(pr.fpS, fpn...)
        _launch!(_win_k!, be, fpn, Swc, view(pr.fpS, :, :, :, 1), dwc...)
        sumSwc = mapreduce(Float64, +, Swc)
        B2 = pr.fpψ2
        @kprof w "iso" _iso_ka!(w, _psi_outs(B2, 3 / 14, -1.0, true), Swc, p2 ÷ 2, hc; ftab=_NOFILT(w))
        _free!(Swc); foreach(_free!, dwc)
    end
    _free!(pr.fpS); _free!(pr.fpδ)
    Ndc = prod(fpn .+ p2); Ndf = prod(n .+ 2p2)
    ac = filter_B0 * pr.sumδfp / Ndc / 3; af = filter_B0 * sumδ / Ndf / 3
    # (2) the footprint blocks wait on the host while the fine solves use the device
    _ka_release!(w)
    Bh, BTh, B2h = @kprof w "ooc_io" (_tohost(B), _tohost(BT), _tohost(B2)); GC.gc(false)
    ψ = [Array{T,3}(undef, n...) for _ in 1:3]; Tf = needT ? [Array{T,3}(undef, n...) for _ in 1:6] : nothing
    outs = Any[(ψ[d], 1, d, 0, 1.0) for d in 1:3]
    needT && append!(outs, [(Tf[q], 2, _TPAIRS[q][1], _TPAIRS[q][2], 1.0) for q in 1:6])
    _iso_ooc!(w, outs, lv.δ, p2, h; ftab)
    ledger_many!("host level psi", ψ); needT && ledger_many!("host level T", Tf)
    ledger!("OOC engine pinned pool", sum((sizeof(a) for a in values(_ooc_engine(T).pool)); init=0); where="pinned", ev="live")
    B = _dev(w, Bh); BT = _dev(w, BTh); Bh = nothing; BTh = nothing
    _fit_eval_host!(w, ψ, Tf, B, BT, fpn, cs, lv.start, n, hc; D=hdeg, rfit, r1, r2, ac, af)
    _free!(B); _free!(BT)
    ψ2 = nothing; S = nothing; V2n = zeros(3)
    if order >= 2
        w1 = ntuple(d -> [sin(π / 2 * min(1.0, (min(i, n[d] - 1 - i) + 0.5) / sring))^2 for i in 0:n[d]-1], 3)
        S, Sw, sumSw = _S_host(w, Tf, w1, n; wantS=child !== nothing)
        child === nothing && (Tf = nothing; GC.gc(false))          # finest level: T is not needed beyond S
        ψ2 = [Array{T,3}(undef, n...) for _ in 1:3]
        ledger!("host level Sw", Sw); S === nothing || ledger!("host level S", S); ledger_many!("host level psi2", ψ2)
        _iso_ooc!(w, [(ψ2[d], 1, d, 0, 3 / 14) for d in 1:3], Sw, p2, h; ftab=_NOFILT(w))
        Sw = nothing
        smin = minimum(fpn) / 2; rfit2 = min(rfit, 1 - sring / (2 * smin) - 0.05)
        ac2 = (3 / 14) * sumSwc / Ndc / 3; af2 = (3 / 14) * sumSw / Ndf / 3
        B2 = _dev(w, B2h); B2h = nothing
        _fit_eval_host!(w, ψ2, nothing, B2, nothing, fpn, cs, lv.start, n, hc; D=hdeg, rfit=rfit2, r1=min(r1, rfit2 - 0.15), r2=rfit2, ac=ac2, af=af2)
        _free!(B2)
        V2n = [Float64(ψ2[d][c...]) for d in 1:3]
    end
    all(1 .<= c .<= n) || error("reference cell outside level $(lv.l)")
    Vn = [Float64(ψ[d][c...]) for d in 1:3]
    blk = @kprof w "fpblocks" _fpblocks_host(w, n, lv.start, child, ψ, Vn, Tf, ψ2, V2n, S, lv.δ)
    Tf = nothing; S = nothing
    ψh, ψ2h = @kprof w "download" begin
        g(A, V) = sel === nothing ? (out = Array{Float64}(undef, n..., 3); for d in 1:3; out[:, :, :, d] .= Float64.(A[d] .- T(V[d])); end; out) : _gather_host_ooc(A, sel isa Array ? sel : Array(sel), V)
        (out_psi1 ? g(ψ, Vn) : nothing, ψ2 === nothing ? nothing : g(ψ2, V2n))
    end
    ψ = nothing; ψ2 = nothing; GC.gc(true)
    ledger!("host level fields (psi, T, S, Sw, psi2)", 0.0; ev="free")
    st = KAState(lv.l, lv.start, n, blk[1:5]..., blk[6], pr.V .+ Vn, pr.V2 .+ V2n)
    return st, ψh, ψ2h
end

# ------------------------------------------------------------------------------------------------- the host-resident periodic root (levelmin 10: 1024^3)
"device bytes of the in-core `ka_root!` (δ, ψ, T, the 3/2-rule S: six (3n/2)^3 grids + the product, ψ2, the periodic-solve buffers)"
function ka_root_bytes(n, order; T=Float32)
    N = prod(Float64.(n)); s = sizeof(T)
    return s * N * (1 + 3 + 6 + 6 + (order >= 2 ? 7 * 3.375 + 1 + 3 : 0))
end
_host_root(n, order, backend) = !(backend isa KA.CPU) && ((_host_nforce() > 0 && prod(n) >= _host_nforce()) || ka_root_bytes(n, order) > _resident_budget())

"S = (tr T)^2 - tr T^2 on the host from the six Float32 tide components (the `_S6_k!` Float64 arithmetic), threaded over the last axis"
function _S6_host!(S::Array{T,3}, U) where {T}
    Threads.@threads for k in axes(S, 3)
        @inbounds for j in axes(S, 2), i in axes(S, 1)
            t1 = Float64(U[1][i, j, k]); t2 = Float64(U[2][i, j, k]); t3 = Float64(U[3][i, j, k]); t4 = Float64(U[4][i, j, k]); t5 = Float64(U[5][i, j, k]); t6 = Float64(U[6][i, j, k])
            t = t1 + t2 + t3
            S[i, j, k] = T(t * t - (t1 * t1 + t2 * t2 + t3 * t3 + 2 * (t4 * t4 + t5 * t5 + t6 * t6)))
        end
    end
    return S
end

"""
    ka_root_host!(w, r, child, L, c; order, ftab, sel) -> (state, ψ_host, ψ2_host)
`ka_root!` with host-resident fields: the periodic solves (P = n) through StreamFFT Path B with `_kmulB_k!`, the 3/2-rule S as StreamFFT spectral resizes
(n -> 3n/2 per tide component, the product on the host, 3n/2 -> n; the `_resize_k!` conventions: Nyquist planes of n dropped, 1/N^3 and 1/M^3 scales).
"""
function ka_root_host!(w::KAWork, r::DLevel, child, L, c; order=2, ftab, sel=nothing)
    _ka_owner!()
    T = w.T; n = r.n; h = L / n[1]; eng = _ooc_engine(T)
    _ka_release!(w)
    ψ = [Array{T,3}(undef, n...) for _ in 1:3]; Tt = [Array{T,3}(undef, n...) for _ in 1:6]
    _iso_ooc!(w, vcat(Any[(ψ[d], 1, d, 0, 1.0) for d in 1:3], Any[(Tt[q], 2, _TPAIRS[q][1], _TPAIRS[q][2], 1.0) for q in 1:6]), r.δ, 0, h; ftab)
    ledger_many!("root psi", ψ); ledger_many!("root T", Tt)
    ψ2 = nothing; S = nothing; V2 = zeros(3)
    if order >= 2
        all(==(n[1]), n) || error("ka_root_host!: cubic root grid expected")
        N = n[1]; M = 3N ÷ 2; Mg = (M, M, M)
        U = Vector{Array{T,3}}(undef, 6)
        @kprof w "root_S32" begin
            for q in 1:6
                U[q] = Array{T,3}(undef, Mg...)
                StreamFFT.spectral_apply!(eng, Tt[q], [StreamFFT.Out(U[q]; Q=Mg)]; P=n)
            end
            ledger_many!("root 3/2-rule U", U)
            SM = _S6_host!(Array{T,3}(undef, Mg...), U); U = nothing; GC.gc(false)
            S = Array{T,3}(undef, n...)
            StreamFFT.spectral_apply!(eng, SM, [StreamFFT.Out(S; Q=n)]; P=Mg); SM = nothing
        end
        ψ2 = [Array{T,3}(undef, n...) for _ in 1:3]
        _iso_ooc!(w, [(ψ2[d], 1, d, 0, 3 / 14) for d in 1:3], S, 0, h; ftab=_NOFILT(w))
        V2 = [Float64(ψ2[d][c...]) for d in 1:3]
    end
    V = [Float64(ψ[d][c...]) for d in 1:3]
    blk = @kprof w "fpblocks" _fpblocks_host(w, n, r.start, child, ψ, V, Tt, ψ2, V2, S, r.δ)
    Tt = nothing; S = nothing
    sh = sel === nothing ? nothing : (sel isa Array ? sel : Array(sel))
    g(A, Vv) = sh === nothing ? (out = Array{Float64}(undef, n..., 3); for d in 1:3; out[:, :, :, d] .= Float64.(A[d] .- T(Vv[d])); end; out) : _gather_host_ooc(A, sh, Vv)
    ψh = @kprof w "download" g(ψ, V); ψ2h = ψ2 === nothing ? nothing : g(ψ2, V2)
    ψ = nothing; ψ2 = nothing; GC.gc(true)
    return KAState(r.l, r.start, r.n, blk[1:5]..., blk[6], V, Float64.(V2)), ψh, ψ2h
end

# ------------------------------------------------------------------------------------------------- IC-fast 4: allocation ledger (measured bytes of the large arrays)
"ledger of large allocations: (t, tag, name, type, shape, bytes, where = host | pinned | device, ev = alloc | free | live); LEDGER_TAG = the current stage/level/chain"
const LEDGER = Any[]
const LEDGER_TAG = Ref("init")
const LEDGER_ON = Ref(false)
function ledger!(name, x; where="host", ev="alloc", tag=LEDGER_TAG[])
    LEDGER_ON[] || return nothing
    b = x isa Real ? Float64(x) : x isa AbstractArray && isbitstype(eltype(x)) ? Float64(sizeof(x)) : Float64(Base.summarysize(x))
    ty = x isa AbstractArray ? string(eltype(x)) : x isa Real ? "-" : first(string(nameof(typeof(x))), 30)
    sh = x isa AbstractArray ? join(size(x), "x") : ""
    push!(LEDGER, (; t=time(), tag, name, type=ty, shape=sh, bytes=b, where, ev))
    return nothing
end
ledger_many!(name, xs; kw...) = (for (i, x) in enumerate(xs); ledger!("$name[$i]", x; kw...); end)
