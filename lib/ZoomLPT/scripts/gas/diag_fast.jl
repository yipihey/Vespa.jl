# diag_fast.jl -- device-side cell selection / block prefilters for the periodic diagnostics and the Jeans limiter of run_gas.jl (included there).
# The old host implementations stay as gas_diag_ref / dense_cells_ref / core_conc_ref / gas_profile_ref / vprof_ref (GAS_DIAGCHECK=1 compares them).
# Same cells, same visiting order (slot order, then k,j,i), same host arithmetic on the selected cells => bit-identical results; only the device->host traffic and the
# host loop length shrink: whole-level copies of D/Ge/cov-mask/species (GB per print at collapse) are replaced by a device mask + gather of the selected cells.

const _selt = zeros(4); const _dct = zeros(4)
"device-selected leaf cells of level l in the candidate `slots` with rho = D*Dsc > thr: slot, (i,j,k) and the requested field values, in the old visiting order"
# chunked over the candidate slots (same visiting order, identical result): the full gather + Float64 product + findall/cumsum temporaries are ~8 B x stride x nslots each
# (2-3 GiB at 35 k candidate blocks) and OOMed J64 runs on the 44 GiB limit.
function sel_cells(hier, l, slots, cmd, Dsc, thr, fields; chunk::Int = 4096)
    fields = map(f -> f isa Symbol ? BA.hostpool(hier, hier.levels[l+1], f) : f, fields)      # streamed level: host stores (one copy per call), gathered on the host
    length(slots) <= chunk && return _sel_cells(hier, l, slots, cmd, Dsc, thr, fields)
    parts = [_sel_cells(hier, l, view(slots, c0:min(c0 + chunk - 1, length(slots))), cmd, Dsc, thr, fields) for c0 in 1:chunk:length(slots)]
    return (; slot = reduce(vcat, [p.slot for p in parts]), i = reduce(vcat, [p.i for p in parts]), j = reduce(vcat, [p.j for p in parts]),
            k = reduce(vcat, [p.k for p in parts]), vals = ntuple(q -> reduce(vcat, [p.vals[q] for p in parts]), length(fields)))
end
function _sel_cells(hier, l, slots, cmd, Dsc, thr, fields)
    lev = hier.levels[l+1]; stride = lev.stride; ng = lev.ng; nd = lev.nd; _t0 = time()
    csd = BA.to_device(be, Int32.(slots), Int32)
    pat = interior_pat(lev)
    dsc = BA.to_device(be, Float64.(Dsc[slots]), Float64)
    Dm = fields[1] isa Array ? BA.to_device(be, reshape(fields[1], stride, :)[:, Int.(slots)], eltype(fields[1])) : reshape(fields[1], stride, :)[:, csd]; cmm = reshape(cmd, stride, :)[:, csd]
    sel = pat .& (cmm .== 0x00) .& ((Float64.(Dm) .* reshape(dsc, 1, :)) .> thr)
    ix = Array(findall(vec(sel))); n = length(ix); _selt[1] += time() - _t0; _t0 = time()
    slot = Vector{Int}(undef, n); ci = Vector{Int}(undef, n); cj = similar(ci); ck = similar(ci); orig = Vector{Int}(undef, n)
    _sel_decode!(slot, ci, cj, ck, orig, ix, slots, Int(stride), Int(ng), Int(nd))
    _selt[3] += time() - _t0; _t0 = time()
    od = BA.to_device(be, Int32.(orig), Int32)     # linear cell indices < 2^31 (cap*stride)
    _selt[4] += time() - _t0; _t0 = time()
    vals = map(f -> (BA.is_device_array(f) ? Array(vec(f)[od]) : vec(f)[Array(od)]), fields); _selt[2] += time() - _t0
    return (; slot, i = ci, j = cj, k = ck, vals)
end
function _sel_decode!(slot, ci, cj, ck, orig, ix, slots, stride, ng, nd)
    @inbounds for q in eachindex(ix)
        t = ix[q] - 1; s = Int(slots[t ÷ stride + 1]); loc = t % stride
        slot[q] = s; orig[q] = (s - 1) * stride + loc + 1
        ci[q] = loc % nd - ng; cj[q] = (loc ÷ nd) % nd - ng; ck[q] = loc ÷ (nd * nd) - ng
    end
end
function interior_pat(lev)
    get!(_INTERIOR, (lev.B, lev.ng, lev.stride)) do
        v = zeros(Bool, lev.stride); B = lev.B; ng = lev.ng; nd = lev.nd
        for k in 0:B-1, j in 0:B-1, i in 0:B-1; v[((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1] = true; end
        BA.to_device(be, v, Bool)
    end
end

# per-cell properties of the selected cells, threaded (type-stable function barrier; every cell independent => same values as the sequential reference).
# returns (ρ, intg, e, xe, T, h2, hd) vectors; intg uses the same arithmetic as intgt().
function _intgt_params()
    TGTR > 0 ? (tgt_c[], (TGTR * RL / L)^2) : (let r = jreg[]; (r.center, r.radius^2); end)
end
function _cellprops(sc, Dsc, Gsc, gi0, gfr, hl, u, gc, fhh, Nn, need_chem)
    Dv, Gev, s1v = sc.vals[1], sc.vals[2], sc.vals[3]
    s2v = need_chem ? sc.vals[4] : sc.vals[3]; s3v = need_chem ? sc.vals[5] : sc.vals[3]
    n = length(sc.slot); ρ = Vector{Float64}(undef, n); intg = Vector{Bool}(undef, n); e = similar(ρ); xe = similar(ρ); T = similar(ρ); h2 = similar(ρ); hd = similar(ρ)
    c, r2 = JCONF > 0 ? _intgt_params() : ((0.0, 0.0, 0.0), 0.0); uv = u.v; jc = JCONF > 0
    _cellprops_k!(ρ, intg, e, xe, T, h2, hd, sc.slot, sc.i, sc.j, sc.k, Dv, Gev, s1v, s2v, s3v, Dsc, Gsc, gi0, gfr, hl, uv, gc, fhh, Nn, c, r2, jc, need_chem)
    return (; ρ, intg, e, xe, T, h2, hd)
end
function _cellprops_k!(ρ, intg, e, xe, T, h2, hd, slot, ci, cj, ck, Dv, Gev, s1v, s2v, s3v, Dsc, Gsc, gi0, gfr, hl, uv, gc, fhh, Nn, c, r2, jc, need_chem)
    Threads.@threads :static for n in eachindex(slot)
        @inbounds begin
            s = slot[n]; b0 = 3 * (s - 1); i = ci[n]; j = cj[n]; k = ck[n]
            r = Float64(Dv[n]) * Float64(Dsc[s]); ρ[n] = r
            ig = true
            if jc
                x = ((Float64(gi0[b0+1]) + Float64(gfr[b0+1])) + (i + 0.5) * hl) / Nn; y = ((Float64(gi0[b0+2]) + Float64(gfr[b0+2])) + (j + 0.5) * hl) / Nn; z = ((Float64(gi0[b0+3]) + Float64(gfr[b0+3])) + (k + 0.5) * hl) / Nn
                ig = (x - c[1])^2 + (y - c[2])^2 + (z - c[3])^2 <= r2
            end
            intg[n] = ig
            en = Float64(Gev[n]) * Float64(Gsc[s]) / r; x_e = CK.decode_log2sp(Float64, s1v[n]) / fhh
            e[n] = en; xe[n] = x_e; T[n] = BA.gas_T_of_e(gc, en * uv^2, x_e)
            if need_chem; h2[n] = CK.decode_log2sp(Float64, s2v[n]); hd[n] = CK.decode_log2sp(Float64, s3v[n]); end
        end
    end
end

function _append_dense!(nHv, Tv, mv, pr, usereg::Bool, nHm, fbb, vol, Mu)
    ρ = pr.ρ; keep = usereg ? pr.intg : trues(length(ρ))
    @inbounds for n in eachindex(ρ)
        keep[n] || continue
        push!(nHv, nHm * ρ[n] / fbb); push!(Tv, pr.T[n]); push!(mv, ρ[n] * vol * Mu)
    end
end
function dense_cells(hier, gc, a)      # == dense_cells_ref
    u = BA.gas_units(gc, a); z = 1 / a - 1; nHm = fh * Ωb * hlittle^2 * 1.87847e-29 / 1.6735e-24 * (1 + z)^3; Mu = Ωm * 2.775366e11 * L^3 / hlittle
    nHv = Float64[]; Tv = Float64[]; mv = Float64[]; fill!(_dct, 0.0)
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l+1]; isempty(lev.live) && continue
        _t0 = time(); Dsc = Array(lev.Dsc); slots = dense_slots(lev, Dsc); _dct[1] += time() - _t0; isempty(slots) && continue
        _t0 = time(); sc = sel_cells(hier, l, slots, BA._cov_mask!(hier, l), Dsc, JFL * fb, (BA.poolref(hier, lev, :D), BA.poolref(hier, lev, :Ge), BA.poolref(hier, lev, :sp1))); _dct[2] += time() - _t0; _t0 = time()
        Gsc = Array(lev.Gsc); (gi0, gfr) = BA.block_geometry_exact(lev); hl = 2.0^(-l); vol = BA.level_dx(hier, l)^3
        pr = _cellprops(sc, Dsc, Gsc, gi0, gfr, hl, u, gc, fh, N, false); _dct[3] += time() - _t0; _t0 = time()
        _append_dense!(nHv, Tv, mv, pr, JCONF > 0, nHm, fb, vol, Mu)
        _dct[4] += time() - _t0
    end
    return nHv, Tv, mv, nHm
end

function _diag_acc(pr, sc, jc::Bool, thr, fbb, jcoef_a, dx, vol, cmo, cmm, l, gi0, gfr, hl, Nn, efT = 0.0)
    ljmin = Inf; ljlive = Inf; wsum = 0.0; h2w = 0.0; hdw = 0.0; Tw = 0.0; ρmax = 0.0; Tmax = 0.0; h2max = 0.0; xemax = 0.0; hdmax = 0.0
    ljat = (ρ = 0.0, T = 0.0, x = 0.0, y = 0.0, z = 0.0); ljviol = 0; ljviol_in = 0; ljnv = 0         # M21 S2 (f): where the minimum lamJ(T_J)/dx sits, and how many leaf cells are below the criterion NJ
    @inbounds for n in eachindex(sc.slot)
        s = sc.slot[n]; b0 = 3 * (s - 1); i = sc.i[n]; j = sc.j[n]; k = sc.k[n]; ρ = pr.ρ[n]
        if ρ > thr && jc && !pr.intg[n]
            if ρ / fbb > cmo[1]; cmo[1] = ρ / fbb; cmo[2] = l; cmo[3] = ((Float64(gi0[b0+1]) + Float64(gfr[b0+1])) + (i + 0.5) * hl) / Nn; cmo[4] = ((Float64(gi0[b0+2]) + Float64(gfr[b0+2])) + (j + 0.5) * hl) / Nn; cmo[5] = ((Float64(gi0[b0+3]) + Float64(gfr[b0+3])) + (k + 0.5) * hl) / Nn; end
            ρ > thr && (cmm[1] += ρ * vol; ρ / fbb > 100 && (cmm[2] += ρ * vol))
        elseif ρ > thr
            e = pr.e[n]; T = pr.T[n]; h2 = pr.h2[n]; hd = pr.hd[n]
            wsum += ρ; h2w += ρ * h2; hdw += ρ * hd; Tw += ρ * T
            ljv_ = efT > 0 ? sqrt(jcoef_a * efT / ρ) / dx : sqrt(jcoef_a * e / ρ) / dx      # the criterion's own value (lamJ(T_J)/dx under GAS_JEANS_TFIX)
            ljnv += 1
            if ljv_ < NJ; ljviol += 1; in_jreg(((Float64(gi0[b0+1]) + Float64(gfr[b0+1])) + (i + 0.5) * hl) / Nn, ((Float64(gi0[b0+2]) + Float64(gfr[b0+2])) + (j + 0.5) * hl) / Nn, ((Float64(gi0[b0+3]) + Float64(gfr[b0+3])) + (k + 0.5) * hl) / Nn) && (ljviol_in += 1); end      # M21 S2b: ... and how many of them lie inside the Jeans sphere the flags used
            ljv_ < ljmin && (ljat = (ρ = ρ / fbb, T = T, x = ((Float64(gi0[b0+1]) + Float64(gfr[b0+1])) + (i + 0.5) * hl) / Nn, y = ((Float64(gi0[b0+2]) + Float64(gfr[b0+2])) + (j + 0.5) * hl) / Nn, z = ((Float64(gi0[b0+3]) + Float64(gfr[b0+3])) + (k + 0.5) * hl) / Nn))
            ljmin = min(ljmin, ljv_)
            ljlive = min(ljlive, sqrt(jcoef_a * e / ρ) / dx)
            ρ > ρmax && (ρmax = ρ; Tmax = T; h2max = h2; xemax = pr.xe[n]; hdmax = hd)
        end
    end
    return ljmin, ljlive, wsum, h2w, hdw, Tw, ρmax, Tmax, h2max, xemax, hdmax, ljat, ljviol, ljviol_in, ljnv
end
function gas_diag(hier, gc, a)      # == gas_diag_ref
    cmax_out[1] = 0.0; cmax_out[2] = -1; cm_out .= 0.0
    u = BA.gas_units(gc, a); rows = NamedTuple[]; Mtot = 0.0; jcoef_a = 8π^2 * hier.gamma * (hier.gamma - 1) / (3 * hz.spec.Ωm * a); efT = BA.jeans_efix_code(gc, a, hier.gamma)
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l+1]; isempty(lev.live) && continue
        dx = BA.level_dx(hier, l); vol = dx^3
        cmd = BA._cov_mask!(hier, l); Dsc = Array(lev.Dsc)
        nleaf, mass = leaf_sums(lev, cmd, Dsc, vol)
        slots = dense_slots(lev, Dsc)
        (gi0, gfr) = BA.block_geometry_exact(lev); hl = 2.0^(-l)
        ljmin = Inf; ljlive = Inf; wsum = 0.0; h2w = 0.0; hdw = 0.0; Tw = 0.0; ρmax = 0.0; Tmax = 0.0; h2max = 0.0; xemax = 0.0; hdmax = 0.0
        ljat = (ρ = 0.0, T = 0.0, x = 0.0, y = 0.0, z = 0.0); ljviol = 0; ljviol_in = 0; ljnv = 0
        if !isempty(slots)
            Gsc = Array(lev.Gsc)
            sc = sel_cells(hier, l, slots, cmd, Dsc, JFL * fb, (BA.poolref(hier, lev, :D), BA.poolref(hier, lev, :Ge), BA.poolref(hier, lev, :sp1), BA.poolref(hier, lev, :sp2), NSP >= 3 ? BA.poolref(hier, lev, :sp3) : BA.poolref(hier, lev, :sp2)))
            pr = _cellprops(sc, Dsc, Gsc, gi0, gfr, hl, u, gc, fh, N, true)
            cmo = Float64[cmax_out[1], cmax_out[2], cmax_out[3], cmax_out[4], cmax_out[5]]; cmm = Float64[cm_out[1], cm_out[2]]
            ljmin, ljlive, wsum, h2w, hdw, Tw, ρmax, Tmax, h2max, xemax, hdmax, ljat, ljviol, ljviol_in, ljnv = _diag_acc(pr, sc, JCONF > 0, JFL * fb, fb, jcoef_a, dx, vol, cmo, cmm, l, gi0, gfr, hl, N, efT)
            cmax_out[1] = cmo[1]; cmax_out[2] = Int(cmo[2]); cmax_out[3] = cmo[3]; cmax_out[4] = cmo[4]; cmax_out[5] = cmo[5]; cm_out[1] = cmm[1]; cm_out[2] = cmm[2]
        end
        Mtot += mass
        push!(rows, (l = l, dx = dx, nblk = length(lev.live), nleaf = nleaf, ρmax = ρmax / fb, T_ρmax = Tmax, h2_ρmax = h2max, hd_ρmax = hdmax, xe_ρmax = xemax,
                     h2_w = wsum > 0 ? h2w / wsum : 0.0, hd_w = wsum > 0 ? hdw / wsum : 0.0, T_w = wsum > 0 ? Tw / wsum : 0.0, jeans_cells = wsum, lj_min = ljmin, lj_live = ljlive, lj_at = ljat, lj_viol = ljviol, lj_viol_in = ljviol_in, lj_n = ljnv))
    end
    return Mtot, rows
end

"live slots (live order) of level l whose bounding box intersects the sphere (c, rmax) [box units, non-periodic as in the reference]"
function sphere_slots(lev, l, c, rmax)
    (gi0, gfr) = BA.block_geometry_exact(lev); hl = 2.0^(-l); out = Int32[]; w = lev.B * hl / N; sl = 1e-6 * hl / N
    for s in lev.live
        b0 = 3 * (Int(s) - 1); d2 = 0.0
        for d in 1:3
            lo = (Float64(gi0[b0+d]) + Float64(gfr[b0+d])) / N - sl; hi = lo + w + 2sl
            dd = c[d] < lo ? lo - c[d] : (c[d] > hi ? c[d] - hi : 0.0); d2 += dd * dd
        end
        d2 <= rmax^2 && push!(out, s)
    end
    return out
end
gat_slots(lev, x, csd) = Array(reshape(x, lev.stride, :)[:, csd])

# type-stable inner loops (function barrier): the reference ran them on untyped globals / tuple broadcasts, ~1 us per cell, tens of millions of cells at 8 r10
function _sph_k!(mg, cen, thr2, cm, D, Dsc, slots, gi0, gfr, hl, B, ng, nd, vol, c1, c2, c3, rmax2, Nn, fbb, wsum0)
    wsum = wsum0; cx = cen[1]; cy = cen[2]; cz = cen[3]; nf = length(thr2)
    @inbounds for (n, sl) in enumerate(slots)
        b0 = 3 * (Int(sl) - 1); ds = Float64(Dsc[sl])
        for k in 0:B-1, j in 0:B-1, i in 0:B-1
            idx = ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1; cm[idx, n] != 0x00 && continue
            x = ((Float64(gi0[b0+1]) + Float64(gfr[b0+1])) + (i + 0.5) * hl) / Nn; y = ((Float64(gi0[b0+2]) + Float64(gfr[b0+2])) + (j + 0.5) * hl) / Nn; z = ((Float64(gi0[b0+3]) + Float64(gfr[b0+3])) + (k + 0.5) * hl) / Nn
            r2 = (x - c1)^2 + (y - c2)^2 + (z - c3)^2; r2 < rmax2 || continue; m = Float64(D[idx, n]) * ds * vol
            for q in 1:nf; r2 < thr2[q] && (mg[q] += m / fbb); end
            wsum += m; cx += m * (x - c1); cy += m * (y - c2); cz += m * (z - c3)
        end
    end
    cen[1] = cx; cen[2] = cy; cen[3] = cz
    return wsum
end
function _sph_levels(hier, c, rmax, thr2)       # sums over all levels: (mg, cen, wsum)
    mg = zeros(length(thr2)); cen = zeros(3); wsum = 0.0
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l+1]; isempty(lev.live) && continue
        slots = sphere_slots(lev, l, c, rmax); isempty(slots) && continue
        csd = BA.to_device(be, Int32.(slots), Int32)
        cm = gat_slots(lev, BA._cov_mask!(hier, l), csd); D = gat_slots(lev, BA.devpool(hier, lev, :D), csd); Dsc = Array(lev.Dsc); (gi0, gfr) = BA.block_geometry_exact(lev)
        wsum = _sph_k!(mg, cen, thr2, cm, D, Dsc, slots, gi0, gfr, 2.0^(-l), lev.B, lev.ng, lev.nd, BA.level_dx(hier, l)^3, c[1], c[2], c[3], rmax^2, N, fb, wsum)
    end
    return mg, cen, wsum
end
const _COREV = Ref{Any}(nothing)      # ic.V[coreidx] (host, built once)
function core_conc(hier, hz, st; fac = 1.0)      # == core_conc_ref (device preselection of the sphere, exact host predicate on the subset: same elements, same order, same sum)
    rs = fac * st.r10 / L; c = st.c; P = hz.parts; _COREV[] === nothing && (_COREV[] = (@isdefined(Vic_core) ? Vic_core : ic.V[coreidx]))
    if PSOPT !== nothing      # gaszoom-stream: streamed particles (host store, O(core) gather)
        px = core_part(hz, :px); py = core_part(hz, :py); pz = core_part(hz, :pz)
        Mdm = sum(_COREV[][(px .- c[1]) .^ 2 .+ (py .- c[2]) .^ 2 .+ (pz .- c[3]) .^ 2 .< rs^2]) / L^3
    else
    xs, ys, zs, idx = core_subset(P.px[coredev], P.py[coredev], P.pz[coredev], c, rs)
    Mdm = sum(_COREV[][idx][(xs .- c[1]) .^ 2 .+ (ys .- c[2]) .^ 2 .+ (zs .- c[3]) .^ 2 .< rs^2]) / L^3
    end
    mg, _, _ = _sph_levels(hier, c, rs, [rs^2]); Mgf = mg[1]      # accumulates m / fb (differs from the reference (sum m)/fb by round-off only)
    return (; Mg_over_fb = Mgf, Mdm_over_fc = Mdm, conc = Mgf / Mdm)
end
function gas_profile(hier, hz, st, facs)      # == gas_profile_ref
    P = hz.parts; c = st.c; rmax = maximum(facs) * st.r10 / L; _COREV[] === nothing && (_COREV[] = (@isdefined(Vic_core) ? Vic_core : ic.V[coreidx]))
    if PSOPT !== nothing      # gaszoom-stream: streamed particles (host store, O(core) gather)
        px = core_part(hz, :px); py = core_part(hz, :py); pz = core_part(hz, :pz)
        r2p = (px .- c[1]) .^ 2 .+ (py .- c[2]) .^ 2 .+ (pz .- c[3]) .^ 2; Vc = _COREV[]
    else
    xs, ys, zs, idx = core_subset(P.px[coredev], P.py[coredev], P.pz[coredev], c, rmax)
    r2p = (xs .- c[1]) .^ 2 .+ (ys .- c[2]) .^ 2 .+ (zs .- c[3]) .^ 2; Vc = _COREV[][idx]
    end
    mdm = [sum(Vc[r2p .< (f * st.r10 / L)^2]) / L^3 / fc for f in facs]
    mg, cen, wsum = _sph_levels(hier, c, rmax, [(f * st.r10 / L)^2 for f in facs])
    return (; facs, gas = mg, dm = mdm, off = wsum > 0 ? norm(cen ./ wsum) * L / st.r10 : NaN, offR = wsum > 0 ? norm(cen ./ wsum) * L / RL : NaN, offvec = wsum > 0 ? (cen ./ wsum) .* L ./ RL : zeros(3))
end

const _SHELLIDX = Ref{Any}(nothing)
function vprof(hier, gc, a)      # == vprof_ref (shell index lists built once; same ascending order => same sums)
    _SHELLIDX[] === nothing && (_SHELLIDX[] = [findall(vec((rmap .>= RB[b]) .& (rmap .< RB[b+1]))) for b in 1:length(RB)-1])
    D = level0_field(hier, :D); S = [level0_field(hier, f) for f in (:S1, :S2, :S3)]; vb = BA._stream_code(gs, a); res = NTuple{3,Float64}[]
    for ix in _SHELLIDX[]
        w = sum(D[ix])
        push!(res, ntuple(d -> w > 0 ? BA.gas_kms(gc, a, (sum(S[d][ix]) / w - vb[d],  0.0, 0.0))[1] : 0.0, 3))
    end
    return res
end

# GAS_DIAGCHECK=1: compare old host code against the device-selected one on the current state (restart snapshot); prints max abs/rel differences and the timings
maxrel(x::Number, y::Number) = x == y || (isnan(x) && isnan(y)) ? 0.0 : abs(x - y) / max(abs(x), abs(y), 1e-300)
maxrel(x::Union{Tuple,NamedTuple,AbstractVector}, y::Union{Tuple,NamedTuple,AbstractVector}) = maximum((maxrel(a, b) for (a, b) in zip(x, y)); init = 0.0)
maxrel(x, y) = 0.0
function diag_check(hier, hz, gc, a, st)
    tt(f) = (t0 = time(); r = f(); (r, time() - t0))
    rel(x, y) = x == y ? 0.0 : abs(x - y) / max(abs(x), abs(y), 1e-300)
    if get(ENV, "GAS_DIAGREF", "1") == "0"
        for _ in 1:4; (rb, tb) = tt(() -> dense_cells(hier, gc, a)); say(@sprintf("DIAGCHECK dense_cells new %.3f s: slots %.3f sel %.3f props %.3f push %.3f | sel(mask %.3f gather %.3f hostloop %.3f upload %.3f)", tb, _dct..., _selt...)); _selt .= 0; end
        for _ in 1:3; (gb, tb) = tt(() -> gas_diag(hier, gc, a)); say(@sprintf("DIAGCHECK gas_diag new %.3f s", tb)); end
        for _ in 1:3; (gb, tb) = tt(() -> core_conc(hier, hz, st)); say(@sprintf("DIAGCHECK core_conc new %.3f s", tb)); (gb, tb) = tt(() -> gas_profile(hier, hz, st, (1.0, 2.0, 4.0, 8.0))); say(@sprintf("DIAGCHECK gas_profile new %.3f s", tb)); end
        return nothing
    end
    (ra, ta) = tt(() -> dense_cells_ref(hier, gc, a)); (rb, tb) = tt(() -> dense_cells(hier, gc, a)); (rb, tb) = tt(() -> dense_cells(hier, gc, a))
    say(@sprintf("DIAGCHECK dense_cells: n %d vs %d, identical=%s | ref %.2f s new %.2f s (sel mask+findall %.2f, gather %.2f over 2 calls)", length(ra[1]), length(rb[1]), ra == rb, ta, tb, _selt[1], _selt[2]))
    (ga, ta) = tt(() -> gas_diag_ref(hier, gc, a)); co = (copy(cmax_out), copy(cm_out)); (gb, tb) = tt(() -> gas_diag(hier, gc, a)); (gb, tb) = tt(() -> gas_diag(hier, gc, a))
    ident = ga[1] == gb[1] && all(isequal(x, y) for (x, y) in zip(ga[2], gb[2])) && co == (cmax_out, cm_out)
    say(@sprintf("DIAGCHECK gas_diag: identical=%s | ref %.2f s new %.2f s", ident, ta, tb))
    for (nm, f1, f2) in (("core_conc", () -> core_conc_ref(hier, hz, st), () -> core_conc(hier, hz, st)), ("gas_profile", () -> gas_profile_ref(hier, hz, st, (1.0, 2.0, 4.0, 8.0)), () -> gas_profile(hier, hz, st, (1.0, 2.0, 4.0, 8.0))), ("vprof", () -> vprof_ref(hier, gc, a), () -> vprof(hier, gc, a)))
        (r1, t1) = tt(f1); (r2, t2) = tt(f2); (r2, t2) = tt(f2)
        say(@sprintf("DIAGCHECK %s: identical=%s max rel diff %.2e | ref %.2f s new %.2f s", nm, isequal(r1, r2), maxrel(r1, r2), t1, t2))
    end
    # limiter value: the dt limit from the old and the new cell lists
    for (nm, cells) in (("ref", dense_cells_ref(hier, gc, a)), ("new", dense_cells(hier, gc, a)))
        nff, Mab, MJ, Tw = jeans_unstable_contour(cells[1], cells[2], cells[3]; mfac = JMFAC); say(@sprintf("DIAGCHECK limiter %s: nH_ff %.9e Mab %.9e MJ %.9e Tw %.6f nHmax %.9e", nm, nff, Mab, MJ, Tw, isempty(cells[1]) ? 0.0 : maximum(cells[1])))
    end
end
