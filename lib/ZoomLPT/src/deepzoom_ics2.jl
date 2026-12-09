# deepzoom_ics2.jl — the compact hybrid-IC particle format `deepzoom-ics/2` (IC_fast4 §7, saving #8), its streamed writer and lean readers.
#
# deepzoom-ics/1 stores per particle Float64 xrel, p, prel, qrel (3 each), V and an Int64 level: 112 B/particle (level 28: 92.6 GB).
# deepzoom-ics/2 keeps only what is not exactly recomputable:
#   qidx  Int16 (Int32 if a level's lattice offset does not fit) 3×n   the integer lattice offset nr of the particle's cell (qrel = (nr + ½ − f_ℓ)·dx_ℓ,
#                                                                       the formula of `_nested_assemble` / `tiered_geometry`; exact, bit for bit)
#   dxq   Float32 3×n   xrel − qrel  (the displacement about the cell centre in the frame; xrel = qrel + Float64(dxq))
#   prel  Float32 3×n   p − p_f0 (canonical momentum relative to the frame momentum)
#   level UInt8   n     MUSIC level of the particle (tier = levelmax − level)
#   = 31 B/particle (37 with Int32 offsets).  Dropped: p (= p_f0 + prel), V (= dx_ℓ³ per level, a table), qrel (from qidx), the world x (= x_c0 + xrel).
# Per-level tables (levels, level_dx, level_fc (3×nlev), level_V, level_count) and every Float64 frame quantity are exact attributes.
# If the lattice reconstruction of qrel is not bit-exact for some particle (a NestedSources not built by the standard assemblers, no box length known)
# the file stores qrel as Float64 instead (`qrel_mode = "float64"`, 24 B more); if V is not constant per level, V is stored as Float64.
#
# Accuracy: the only lossy fields are dxq and prel (Float32 round to nearest): |Δxrel| ≤ ½ ulp_f32(|xrel − qrel|) + ½ ulp_f64(|xrel|) ≈ 3e-8·|displacement|
# (the writer measures and stores the maximum as attributes `dxq_err_max` and, per level in its own cell size, `dxq_err_cells`); |Δprel| ≤ 3e-8·|prel|.
# Storing xrel itself in Float32 would cost the same bytes but err by 3e-8·|xrel| (~3e-4 dx_f at r ~ R_T of a level-28 set); about the cell centre the
# error scales with the displacement instead (≪ 1e-6 cell at a_start).

export write_deep_zoom_ics_streamed, write_deep_zoom_ics_blocks, DZSrcBlock, deep_zoom_ics_chunks, deep_zoom_ics_format

const DZ2_FORMAT = "deepzoom-ics/2"
const DZ2_CHUNK = Ref(1 << 22)          # particles per HDF5 chunk / write block (tests lower it)

# ---- lazy, exact views (lean reads): no Float64 per-particle copy is formed --------------------------------------------------------------------
"Per-level lattice tables indexed by `level + 1` (levels 0..255)."
struct DZLattice
    dx::Vector{Float64}
    fc::Matrix{Float64}
    V::Vector{Float64}
end
DZLattice() = DZLattice(fill(NaN, 256), fill(NaN, 3, 256), fill(NaN, 256))

"qrel of a deepzoom-ics/2 file: (qidx + ½ − f_ℓ)·dx_ℓ, computed on access (bit-identical to the writer's qrel)."
struct DZQrel{TI<:Integer} <: AbstractMatrix{Float64}
    qi::Matrix{TI}
    lev::Vector{UInt8}
    lat::DZLattice
end
Base.size(A::DZQrel) = size(A.qi)
@inline function Base.getindex(A::DZQrel, c::Int, j::Int)
    @boundscheck checkbounds(A, c, j)
    @inbounds l = Int(A.lev[j]) + 1
    @inbounds return (Float64(A.qi[c, j]) + 0.5 - A.lat.fc[c, l]) * A.lat.dx[l]
end

"xrel (or the world x = xrel + x_c0 when `world`) of a deepzoom-ics/2 file: qrel + Float64(dxq) [+ x_c0], computed on access."
struct DZPos{Q<:AbstractMatrix{Float64}} <: AbstractMatrix{Float64}
    q::Q
    d::Matrix{Float32}
    off::NTuple{3,Float64}
    world::Bool
end
Base.size(A::DZPos) = size(A.d)
@inline function Base.getindex(A::DZPos, c::Int, j::Int)
    @boundscheck checkbounds(A, c, j)
    @inbounds v = A.q[c, j] + Float64(A.d[c, j])
    @inbounds return A.world ? v + A.off[c] : v
end

"The absolute canonical momentum p = Float64(prel) + p_f0, computed on access."
struct DZMom <: AbstractMatrix{Float64}
    prel::Matrix{Float32}
    pf::NTuple{3,Float64}
end
Base.size(A::DZMom) = size(A.prel)
@inline Base.getindex(A::DZMom, c::Int, j::Int) = (@boundscheck checkbounds(A, c, j); @inbounds Float64(A.prel[c, j]) + A.pf[c])

"V = dx_ℓ³ of the particle's level, from the per-level table."
struct DZVol <: AbstractVector{Float64}
    lev::Vector{UInt8}
    lat::DZLattice
end
Base.size(A::DZVol) = size(A.lev)
@inline Base.getindex(A::DZVol, j::Int) = (@boundscheck checkbounds(A, j); @inbounds A.lat.V[Int(A.lev[j])+1])

"Threaded materialisation of a lazy matrix / vector (the eager read)."
function _dz_collect(A::AbstractMatrix{Float64})
    out = Matrix{Float64}(undef, size(A)); m = size(A, 1)
    Threads.@threads for j in 1:size(A, 2)
        @inbounds for c in 1:m; out[c, j] = A[c, j]; end
    end
    return out
end
function _dz_collect(A::AbstractVector{Float64})
    out = Vector{Float64}(undef, length(A))
    Threads.@threads for j in eachindex(A); @inbounds out[j] = A[j]; end
    return out
end

# ---- the writer core ---------------------------------------------------------------------------------------------------------------------------
# A particle SOURCE fills Float64 block buffers: `fill!(buf, b, want_x)` -> m (particles of block b), with buf.q (3×m), buf.V, buf.lev always and
# buf.x, buf.p (xrel, prel) only when want_x.  Pass 1 (want_x = false) validates the lattice / V tables; pass 2 computes, encodes and writes.
mutable struct DZBuf
    x::Matrix{Float64}
    p::Matrix{Float64}
    q::Matrix{Float64}
    V::Vector{Float64}
    lev::Vector{UInt8}
end
DZBuf(cap::Int) = DZBuf(Matrix{Float64}(undef, 3, cap), Matrix{Float64}(undef, 3, cap), Matrix{Float64}(undef, 3, cap), Vector{Float64}(undef, cap), Vector{UInt8}(undef, cap))

"(dx, f) of level `l` per axis, the arithmetic of `_nested_assemble` / `tiered_geometry` (`_qcells` with the exact origin, else the Float64 q_ref)."
function _dz_level_lattice(L::Float64, l::Int, origin, q_ref)
    dx = L / 2.0^l
    fc = ntuple(a -> _qcells(origin, a, Float64(q_ref[a]), l, dx)[2], 3)
    return dx, fc
end

# pass 1: per-level counts, lattice exactness, V constancy, offset range
function _dz2_validate(fill_block!, nb::Int, cap::Int, lat::DZLattice, have_lat::Bool)
    buf = DZBuf(cap)
    cnt = zeros(Int, 256); nrmax = 0; lat_ok = have_lat; v_ok = true
    Vlev = fill(NaN, 256)
    nt = Threads.nthreads()
    for b in 1:nb
        m = fill_block!(buf, b, false)
        m == 0 && continue
        okl = fill(true, nt); okv = fill(true, nt); mx = zeros(Int, nt); cl = [zeros(Int, 256) for _ in 1:nt]
        @inbounds for i in 1:m                                    # first V of each level (serial, cheap)
            l = Int(buf.lev[i]) + 1; isnan(Vlev[l]) && (Vlev[l] = buf.V[i])
        end
        Threads.@threads for t in 1:nt
            lo = div((t - 1) * m, nt) + 1; hi = div(t * m, nt)
            @inbounds for i in lo:hi
                l = Int(buf.lev[i]) + 1; cl[t][l] += 1
                buf.V[i] == Vlev[l] || (okv[t] = false)
                if lat_ok
                    dx = lat.dx[l]
                    for c in 1:3
                        f = lat.fc[c, l]; q = buf.q[c, i]
                        r = q / dx - 0.5 + f
                        if !(abs(r) < 2.0^40)
                            okl[t] = false; continue
                        end
                        nr = round(Int, r)
                        (nr + 0.5 - f) * dx == q || (okl[t] = false)
                        mx[t] = max(mx[t], abs(nr))
                    end
                end
            end
        end
        lat_ok &= all(okl); v_ok &= all(okv); nrmax = max(nrmax, maximum(mx)); cnt .+= reduce(+, cl)
    end
    return (; cnt, lat_ok, v_ok, nrmax, Vlev)
end

"""
Write a deepzoom-ics/2 file from a block source (see `_dz2_write`).  `meta` = the Float64 frame quantities (a_start, R_T, q_ref, x_c0, x_c0_rel, p_f0, mean_psi);
`L` = box length (for dx_ℓ) or `nothing`; `origin` = `lattice_origin` NamedTuple or `nothing`.
"""
function _dz2_write(path::AbstractString, fill_block!, nb::Int, cap::Int; meta, L, origin, attrs=Dict{String,Any}(), levels_hint=nothing, chunk::Int=DZ2_CHUNK[])
    lat = DZLattice(); have_lat = L !== nothing
    if have_lat
        for l in (levels_hint === nothing ? (0:255) : levels_hint)
            dx, fc = _dz_level_lattice(Float64(L), Int(l), origin, meta.q_ref)
            lat.dx[l+1] = dx; lat.V[l+1] = dx^3; for a in 1:3; lat.fc[a, l+1] = fc[a]; end
        end
    end
    t0 = time()
    val = _dz2_validate(fill_block!, nb, cap, lat, have_lat)
    tval = time() - t0
    n = sum(val.cnt); n > 0 || error("write_deep_zoom_ics (v2): no particles")
    levs = [l - 1 for l in 1:256 if val.cnt[l] > 0]
    TI = val.nrmax < typemax(Int16) ? Int16 : Int32
    qmode = val.lat_ok ? "lattice" : "float64"
    vmode = val.v_ok ? "level" : "float64"
    for l in levs; lat.V[l+1] = val.Vlev[l+1]; end                 # the V actually carried (== dx³ when the lattice is known; checked per particle in pass 1)
    ch = min(chunk, n)
    errmax = 0.0; errcells = zeros(256); dmax = zeros(256); pmax = 0.0
    HDF5.h5open(path, "w") do h
        a = HDF5.attributes(h)
        a["format"] = DZ2_FORMAT; a["n"] = n; a["a_start"] = meta.a_start; a["R_T"] = meta.R_T; a["q_ref"] = collect(Float64.(meta.q_ref)); a["x_c0"] = collect(Float64.(meta.x_c0))
        a["x_frame"] = "xrel, prel relative to the frame at a_start: x = x_c0 + xrel, x_c0 = q_ref + x_c0_rel; p = p_f0 + prel; xrel = qrel + dxq, qrel = (qidx + 1/2 - level_fc)*level_dx"
        meta.x_c0_rel === nothing || (a["x_c0_rel"] = collect(Float64.(meta.x_c0_rel)))
        meta.p_f0 === nothing || (a["p_f0"] = collect(Float64.(meta.p_f0)))
        if origin !== nothing
            a["q_ref_level"] = origin.level; a["q_ref_idx2"] = join(string.(origin.idx2), ","); a["boxlength"] = origin.boxlength
        elseif L !== nothing
            a["boxlength"] = Float64(L)
        end
        a["qrel_mode"] = qmode; a["V_mode"] = vmode; a["qidx_type"] = string(TI)
        a["levels"] = Int64.(levs); a["level_count"] = Int64.(val.cnt[levs .+ 1]); a["level_V"] = lat.V[levs .+ 1]
        if val.lat_ok
            a["level_dx"] = lat.dx[levs .+ 1]; h["level_fc"] = lat.fc[:, levs .+ 1]
        end
        for (k, v) in attrs; haskey(a, String(k)) || (a[String(k)] = v); end
        meta.mean_psi === nothing || (h["mean_psi"] = meta.mean_psi)
        mk(name, T, dims, chk) = HDF5.create_dataset(h, name, HDF5.datatype(T), HDF5.dataspace(dims); chunk=chk)
        dd = mk("dxq", Float32, (3, n), (3, ch)); dp = mk("prel", Float32, (3, n), (3, ch)); dl = mk("level", UInt8, (n,), (ch,))
        dq = val.lat_ok ? mk("qidx", TI, (3, n), (3, ch)) : mk("qrel", Float64, (3, n), (3, ch))
        dv = val.v_ok ? nothing : mk("V", Float64, (n,), (ch,))
        buf = DZBuf(cap)
        D32 = Matrix{Float32}(undef, 3, cap); P32 = Matrix{Float32}(undef, 3, cap); QI = Matrix{TI}(undef, 3, cap)
        nt = Threads.nthreads(); off = 0; tf = 0.0; tcomp = 0.0; twr = 0.0
        for b in 1:nb
            t_ = time(); m = fill_block!(buf, b, true); tf += time() - t_; t_ = time()
            m == 0 && continue
            em = zeros(nt); ec = [zeros(256) for _ in 1:nt]; dm = [zeros(256) for _ in 1:nt]; pm = zeros(nt)
            Threads.@threads for t in 1:nt
                lo = div((t - 1) * m, nt) + 1; hi = div(t * m, nt)
                @inbounds for i in lo:hi
                    l = Int(buf.lev[i]) + 1
                    for c in 1:3
                        q = buf.q[c, i]; x = buf.x[c, i]
                        d = Float32(x - q); D32[c, i] = d
                        e = abs((q + Float64(d)) - x); em[t] = max(em[t], e); ec[t][l] = max(ec[t][l], e)
                        dm[t][l] = max(dm[t][l], abs(x - q))
                        p = buf.p[c, i]; p32 = Float32(p); P32[c, i] = p32; pm[t] = max(pm[t], abs(Float64(p32) - p) / max(abs(p), floatmin(Float64)))
                        if val.lat_ok
                            QI[c, i] = TI(round(Int, q / lat.dx[l] - 0.5 + lat.fc[c, l]))
                        end
                    end
                end
            end
            errmax = max(errmax, maximum(em)); pmax = max(pmax, maximum(pm))
            for t in 1:nt; errcells .= max.(errcells, ec[t]); dmax .= max.(dmax, dm[t]); end
            tcomp += time() - t_; t_ = time()
            r = off+1:off+m
            dd[:, r] = view(D32, :, 1:m); dp[:, r] = view(P32, :, 1:m); dl[r] = view(buf.lev, 1:m)
            val.lat_ok ? (dq[:, r] = view(QI, :, 1:m)) : (dq[:, r] = view(buf.q, :, 1:m))
            dv === nothing || (dv[r] = view(buf.V, 1:m))
            twr += time() - t_
            off += m
        end
        get(ENV, "DZ_PROF", "0") == "1" && (println("[dz2 prof] validate ", round(tval, digits=1), " s; pass 2: fill ", round(tf, digits=1), " s, compute/encode ", round(tcomp, digits=1), " s, HDF5 write ", round(twr, digits=1), " s"); flush(stdout))
        off == n || error("write_deep_zoom_ics (v2): pass 2 produced $off particles, pass 1 counted $n")
        # accuracy record: absolute (h^-1 Mpc), per level in its own cell size, and the largest |xrel - qrel| per level
        dxl = [have_lat ? lat.dx[l+1] : cbrt(lat.V[l+1]) for l in levs]
        a["dxq_err_max"] = errmax; a["dxq_err_cells"] = errcells[levs .+ 1] ./ dxl; a["dxq_absmax_cells"] = dmax[levs .+ 1] ./ dxl; a["prel_relerr_max"] = pmax
        for d in (dd, dp, dl, dq); close(d); end
        dv === nothing || close(dv)
    end
    return (; path, n, levels=levs, level_count=val.cnt[levs .+ 1], qrel_mode=qmode, V_mode=vmode, qidx_type=TI, dxq_err_max=errmax,
            dxq_err_cells=errcells[levs .+ 1] ./ [have_lat ? lat.dx[l+1] : cbrt(lat.V[l+1]) for l in levs], prel_relerr_max=pmax, t_validate=tval)
end

"`write_deep_zoom_ics(path, ic; format = 2)`: the v2 file from an existing `hybrid_particles` NamedTuple, converted block by block (no full copies)."
function _write_deep_zoom_ics2(path::AbstractString, ic; attrs=Dict{String,Any}(), origin=nothing, boxlength=nothing, chunk::Int=DZ2_CHUNK[])
    n = length(ic.V); cap = min(chunk, n); nb = cld(n, cap)
    L = origin !== nothing ? origin.boxlength : boxlength
    function fill_block!(buf, b, want_x)
        lo = (b - 1) * cap + 1; hi = min(b * cap, n); m = hi - lo + 1
        Threads.@threads for i in 1:m
            j = lo + i - 1
            @inbounds for c in 1:3
                buf.q[c, i] = ic.qrel[c, j]
                if want_x; buf.x[c, i] = ic.xrel[c, j]; buf.p[c, i] = ic.prel[c, j]; end
            end
            @inbounds buf.V[i] = ic.V[j]; @inbounds buf.lev[i] = UInt8(ic.level[j])
        end
        return m
    end
    meta = (; a_start=ic.a_start, R_T=ic.R_T, q_ref=ic.q_ref, x_c0=ic.x_c0, x_c0_rel=get(ic, :x_c0_rel, nothing), p_f0=get(ic, :p_f0, nothing), mean_psi=get(ic, :mean_psi, nothing))
    return _dz2_write(path, fill_block!, nb, cap; meta, L, origin, attrs, levels_hint=sort(unique(Int.(ic.level))), chunk)
end

"""
    write_deep_zoom_ics_streamed(path, src::NestedSources, R_T; a0, Omega_m, order = src.order, law = nothing, attrs, origin = nothing, chunk = 2^22)
        -> (; path, n, level::Vector{UInt8}, levels, level_count, sumV, x_c0_rel, x_c0, p_f0, mean_psi, D0, dxq_err_max, dxq_err_cells, prel_relerr_max, ...)

`hybrid_particles(src, R_T; a0, Omega_m, order, law)` + `write_deep_zoom_ics(path, ic; format = 2)` WITHOUT the particle arrays: the particles are made
block by block (`chunk` source elements at a time, threaded, the per-element arithmetic of `hybrid_particles`, bit for bit) and written as produced
(two passes over the sources: count + validate, then compute + encode + write).  Host memory: O(chunk) buffers + the per-particle `level` byte returned
(for the tier file).  `origin` = `lattice_origin(...)` of q_ref (the exact lattice: needed for the lattice qrel at deep levels; without it the Float64
q_ref fraction is used, which is what the assemblers do then).
"""
function write_deep_zoom_ics_streamed(path::AbstractString, src::NestedSources, R_T::Real; a0::Real, Omega_m::Real=NaN, order::Int=src.order, law=nothing,
                                      attrs=Dict{String,Any}(), origin=nothing, chunk::Int=DZ2_CHUNK[])
    rT = Float64(R_T)
    # coefficients: per-element arithmetic of hybrid_particles (legacy) / _hybrid_particles_law, factored so that the products are formed identically
    #   legacy: prel += ((pref*o)*Dn)*dpsi with Dn = D0^(o-1) (repeated products); v += Dn'*dpsi with Dn' = D0^o
    #   law:    prel += (pref*dwda[o])*dpsi;                                             v += w[o]*dpsi
    if law === nothing
        D0 = growth_D(a0; Ωm=Omega_m); Dp = growth_dDda(a0; Ωm=Omega_m); pref = a0^3 * pm_E(a0, Omega_m) * Dp
        cp = zeros(order); cx = zeros(order); Dn = 1.0
        for o in 1:order; cp[o] = pref * o * Dn; Dn *= D0; cx[o] = Dn; end
    else
        D0 = lt_D(law, a0); w = lt_weights(law, D0)[1:order]; dwda = lt_dWda(law, D0)[1:order]; pref = a0^3 * lt_E(law, a0)
        cp = [pref * dwda[o] for o in 1:order]; cx = Float64.(w)
    end
    t_m = time(); mloc = _mean_psi_local(src, R_T); m = mloc .+ src.bulk
    get(ENV, "DZ_PROF", "0") == "1" && println("[dz2 prof] _mean_psi_local ", round(time() - t_m, digits=1), " s")
    xc0_rel = zeros(3); pf = zeros(3)
    if law === nothing
        Dn = 1.0; Dm = 1.0
        for o in 1:order; pf .+= pref * o * Dm .* m[:, o]; Dm *= D0; Dn *= D0; xc0_rel .+= Dn .* m[:, o]; end
    else
        for o in 1:order; pf .+= pref * dwda[o] .* m[:, o]; xc0_rel .+= w[o] .* m[:, o]; end
    end
    N = length(src); cap = min(chunk, max(N, 1)); nb = cld(N, cap)
    qr = src.qrel; psi = src.psi; li = src.li; levs = src.levels
    cpc = copy(cp); cxc = copy(cx)            # single-assignment copies for the closure below (cp / cx are assigned in both branches above: captured they would be boxed, ~10x slower)
    lv8 = UInt8[UInt8(l) for l in levs]
    levall = UInt8[]                                       # the per-particle level (returned; 1 B/particle)
    pass = Ref(0)
    function fill_block!(buf, b, want_x)
        e0 = (b - 1) * cap + 1; e1 = min(b * cap, N)
        ids = _tfindall(e -> sqrt(qr[1, e]^2 + qr[2, e]^2 + qr[3, e]^2) < rT, e0:e1)     # positions in e0:e1, index order
        mm = length(ids)
        Threads.@threads for a in 1:mm
            e = e0 + ids[a] - 1
            @inbounds begin
                buf.V[a] = src.V[e]; buf.lev[a] = lv8[Int(li[e])]
                for c in 1:3
                    v = qr[c, e]; buf.q[c, a] = v
                    if want_x
                        pp = 0.0
                        for o in 1:order
                            dpsi = psi[o][c, e] - mloc[c, o]
                            pp += cpc[o] * dpsi
                            v += cxc[o] * dpsi
                        end
                        buf.x[c, a] = v; buf.p[c, a] = pp
                    end
                end
            end
        end
        want_x && append!(levall, view(buf.lev, 1:mm))
        return mm
    end
    meta = (; a_start=Float64(a0), R_T=rT, q_ref=copy(src.q_ref), x_c0=src.q_ref .+ xc0_rel, x_c0_rel=xc0_rel, p_f0=pf, mean_psi=m)
    L = origin !== nothing ? origin.boxlength : src.L
    r = _dz2_write(path, fill_block!, nb, cap; meta, L, origin, attrs, levels_hint=levs, chunk)
    sumV = sum(r.level_count[i] * (src.level_dx[findfirst(==(r.levels[i]), levs)])^3 for i in eachindex(r.levels))
    return merge(r, (; level=levall, sumV, x_c0_rel=xc0_rel, x_c0=meta.x_c0, p_f0=pf, mean_psi=m, D0, a_start=Float64(a0), R_T=rT))
end

"""
Block of NestedSources-like elements handed to `write_deep_zoom_ics_blocks`'s `load_block!`: `qr` (3xm), `V`, `li` (level INDEX into `levs`, UInt8), `psi[o]` (3xm, the stored psi without `bulk`; only when asked).
"""
mutable struct DZSrcBlock
    qr::Matrix{Float64}
    V::Vector{Float64}
    li::Vector{UInt8}
    psi::Vector{Matrix{Float64}}
end
DZSrcBlock(cap::Int, order::Int) = DZSrcBlock(Matrix{Float64}(undef, 3, cap), Vector{Float64}(undef, cap), Vector{UInt8}(undef, cap), [Matrix{Float64}(undef, 3, cap) for _ in 1:order])

"""
    write_deep_zoom_ics_blocks(path, N, levs, level_dx, q_ref, bulk, R_T, load_block!; a0, law, attrs, origin, chunk) -> same NamedTuple as write_deep_zoom_ics_streamed

`write_deep_zoom_ics_streamed` for an OUT-OF-CORE source: instead of the NestedSources arrays, `load_block!(B::DZSrcBlock, e0, e1, want_psi::Bool)` fills B (m = e1-e0+1 elements, first m columns; psi only if `want_psi`).
The arithmetic (V-weighted local mean in particle order, the per-element expressions, the two-pass writer) is that of `write_deep_zoom_ics_streamed` (law branch), so the file is bit-identical for identical element values.
Host memory: O(chunk) (+ the per-particle level byte returned).
"""
function write_deep_zoom_ics_blocks(path::AbstractString, N::Int, levs::Vector{Int}, level_dx::Vector{Float64}, q_ref, bulk::Matrix{Float64}, R_T::Real, load_block!::LB; a0::Real, law,
                                    attrs=Dict{String,Any}(), origin=nothing, chunk::Int=DZ2_CHUNK[]) where {LB}
    rT = Float64(R_T); order = size(bulk, 2); L = origin !== nothing ? origin.boxlength : error("write_deep_zoom_ics_blocks: origin required")
    D0 = lt_D(law, a0); w = lt_weights(law, D0)[1:order]; dwda = lt_dWda(law, D0)[1:order]; pref = a0^3 * lt_E(law, a0)
    cp = [pref * dwda[o] for o in 1:order]; cx = Float64.(w)
    cap = min(chunk, max(N, 1)); nb = cld(N, cap); B = DZSrcBlock(cap, order)
    # V-weighted local mean of psi over the elements within R_T: serial, in particle order (== _mean_psi_local)
    t_m = time(); msum = zeros(3, order); Vt = 0.0
    for b in 1:nb
        e0 = (b - 1) * cap + 1; e1 = min(b * cap, N); m = e1 - e0 + 1
        load_block!(B, e0, e1, true)
        qr = B.qr; Vb = B.V; psi = B.psi
        @inbounds for i in 1:m
            r2 = qr[1, i]^2 + qr[2, i]^2 + qr[3, i]^2
            r2 < rT^2 || continue
            Vt += Vb[i]
            for o in 1:order, c in 1:3
                msum[c, o] += Vb[i] * psi[o][c, i]
            end
        end
    end
    Vt > 0 || error("write_deep_zoom_ics_blocks: no element within R = $rT")
    mloc = msum ./ Vt; m_ = mloc .+ bulk
    get(ENV, "DZ_PROF", "0") == "1" && println("[dz2 prof] mean_psi_local ", round(time() - t_m, digits=1), " s")
    xc0_rel = zeros(3); pf = zeros(3)
    for o in 1:order; pf .+= pref * dwda[o] .* m_[:, o]; xc0_rel .+= w[o] .* m_[:, o]; end
    cpc = copy(cp); cxc = copy(cx); lv8 = UInt8[UInt8(l) for l in levs]; levall = UInt8[]
    function fill_block!(buf, b, want_x)
        e0 = (b - 1) * cap + 1; e1 = min(b * cap, N); m = e1 - e0 + 1
        load_block!(B, e0, e1, want_x)
        qr = B.qr; psi = B.psi
        ids = _tfindall(i -> sqrt(qr[1, i]^2 + qr[2, i]^2 + qr[3, i]^2) < rT, 1:m)
        mm = length(ids)
        Threads.@threads for a in 1:mm
            e = ids[a]
            @inbounds begin
                buf.V[a] = B.V[e]; buf.lev[a] = lv8[Int(B.li[e])]
                for c in 1:3
                    v = qr[c, e]; buf.q[c, a] = v
                    if want_x
                        pp = 0.0
                        for o in 1:order
                            dpsi = psi[o][c, e] - mloc[c, o]
                            pp += cpc[o] * dpsi
                            v += cxc[o] * dpsi
                        end
                        buf.x[c, a] = v; buf.p[c, a] = pp
                    end
                end
            end
        end
        want_x && append!(levall, view(buf.lev, 1:mm))
        return mm
    end
    meta = (; a_start=Float64(a0), R_T=rT, q_ref=copy(q_ref), x_c0=q_ref .+ xc0_rel, x_c0_rel=xc0_rel, p_f0=pf, mean_psi=m_)
    r = _dz2_write(path, fill_block!, nb, cap; meta, L, origin, attrs, levels_hint=levs, chunk)
    sumV = sum(r.level_count[i] * (level_dx[findfirst(==(r.levels[i]), levs)])^3 for i in eachindex(r.levels))
    return merge(r, (; level=levall, sumV, x_c0_rel=xc0_rel, x_c0=meta.x_c0, p_f0=pf, mean_psi=m_, D0, a_start=Float64(a0), R_T=rT))
end

# ---- readers -------------------------------------------------------------------------------------------------------------------------------------
"The `format` attribute of a deepzoom IC file (\"deepzoom-ics/1\" or \"deepzoom-ics/2\")."
deep_zoom_ics_format(path::AbstractString) = HDF5.h5open(h -> read(HDF5.attributes(h)["format"]), path, "r")

function _dz2_origin(a)
    haskey(a, "q_ref_idx2") ? (; level=Int(read(a["q_ref_level"])), idx2=Tuple(parse.(Int128, split(read(a["q_ref_idx2"]), ','))), boxlength=Float64(read(a["boxlength"]))) : nothing
end
function _dz2_lattice(h)
    a = HDF5.attributes(h); lat = DZLattice()
    levs = Int.(read(a["levels"])); Vl = read(a["level_V"])
    for (i, l) in enumerate(levs); lat.V[l+1] = Vl[i]; end
    if read(a["qrel_mode"]) == "lattice"
        dxl = read(a["level_dx"]); fcl = read(h["level_fc"])
        for (i, l) in enumerate(levs); lat.dx[l+1] = dxl[i]; for c in 1:3; lat.fc[c, l+1] = fcl[c, i]; end; end
    end
    return lat
end

"""
The v2 reader behind `read_deep_zoom_ics` (same fields as v1).  `lean = false`: Float64 arrays, recomputed eagerly (threaded).  `lean = true`: `xrel`, `x`,
`q`, `p`, `V` are LAZY exact views (`DZPos`, `DZQrel`, `DZMom`, `DZVol`: AbstractArray{Float64}, the same values as the eager arrays, computed on access),
`prel` is the stored Float32 matrix and `level` the UInt8 vector: 31 B/particle resident instead of 136.
"""
function _read_deep_zoom_ics2(h; lean::Bool=false)
    a = HDF5.attributes(h)
    xc0 = read(a["x_c0"]); pf = haskey(a, "p_f0") ? read(a["p_f0"]) : zeros(3)
    lat = _dz2_lattice(h)
    lev = read(h["level"])::Vector{UInt8}
    d = read(h["dxq"])::Matrix{Float32}; p32 = read(h["prel"])::Matrix{Float32}
    q = read(a["qrel_mode"]) == "lattice" ? DZQrel(read(h["qidx"]), lev, lat) : read(h["qrel"])::Matrix{Float64}
    V = read(a["V_mode"]) == "level" ? DZVol(lev, lat) : read(h["V"])::Vector{Float64}
    xrel = DZPos(q, d, (xc0[1], xc0[2], xc0[3]), false); x = DZPos(q, d, (xc0[1], xc0[2], xc0[3]), true); p = DZMom(p32, (pf[1], pf[2], pf[3]))
    if !lean
        xrel = _dz_collect(xrel); x = xrel .+ xc0; q = q isa Matrix{Float64} ? q : _dz_collect(q)
        prel = Float64.(p32); p = prel .+ pf; V = V isa Vector{Float64} ? V : _dz_collect(V); levo = Int.(lev)
    else
        prel = p32; levo = lev
    end
    return (; x, xrel, prel, x_c0=xc0, x_c0_rel=haskey(a, "x_c0_rel") ? read(a["x_c0_rel"]) : nothing, p_f0=haskey(a, "p_f0") ? pf : nothing, origin=_dz2_origin(a),
            p, V, level=levo, q, RT=read(a["R_T"]), RN=haskey(a, "R_N") ? read(a["R_N"]) : NaN, a_start=read(a["a_start"]), q_c=read(a["q_ref"]), target="deepzoom",
            format=DZ2_FORMAT, mean_psi=haskey(h, "mean_psi") ? read(h["mean_psi"]) : nothing)
end

"""
    deep_zoom_ics_chunks(f, path; chunk = 2^22)

Stream a deepzoom IC file (v1 or v2) in blocks of `chunk` particles: `f(r, blk)` with `r` the particle range and `blk = (; xrel, prel, q, V, level)` Float64
(level Int) arrays of that block (recomputed exactly as the eager reader).  For filling a pinned particle store directly without the full arrays.
"""
function deep_zoom_ics_chunks(f, path::AbstractString; chunk::Int=DZ2_CHUNK[])
    HDF5.h5open(path, "r") do h
        a = HDF5.attributes(h); fmt = read(a["format"])
        if fmt == "deepzoom-ics/1"
            n = length(h["V"])
            for lo in 1:chunk:n
                r = lo:min(lo + chunk - 1, n)
                f(r, (; xrel=h["xrel"][:, r], prel=haskey(h, "prel") ? h["prel"][:, r] : nothing, q=h["qrel"][:, r], V=h["V"][r], level=Int.(h["level"][r])))
            end
        elseif fmt == DZ2_FORMAT
            n = Int(read(a["n"])); lat = _dz2_lattice(h); latm = read(a["qrel_mode"]) == "lattice"; vlev = read(a["V_mode"]) == "level"
            for lo in 1:chunk:n
                r = lo:min(lo + chunk - 1, n)
                lev = h["level"][r]; d = h["dxq"][:, r]
                q = latm ? _dz_collect(DZQrel(h["qidx"][:, r], lev, lat)) : h["qrel"][:, r]
                f(r, (; xrel=_dz_collect(DZPos(q, d, (0.0, 0.0, 0.0), false)), prel=Float64.(h["prel"][:, r]), q, V=vlev ? _dz_collect(DZVol(lev, lat)) : h["V"][r], level=Int.(lev)))
            end
        else
            error("deep_zoom_ics_chunks($path): unknown format $fmt")
        end
    end
    return nothing
end
