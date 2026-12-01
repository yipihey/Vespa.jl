# levelstream.jl — ic-l29 Task B: the level-streamed, disk-backed source store and ICs writer (docs/zoomlpt/reports/ic_mask_l29.md).
#
# The in-memory generator (`tiered_sources_multi` + `hybrid_particles` / `write_deep_zoom_ics_streamed`) holds the gathered displacement blocks of ALL levels (every
# chain) until the NestedSources are assembled: at level 29 that is O(10^9..10^10) elements x (qrel + psi per component) = TB.  Here every level's blocks are written to an
# HDF5 file the moment the chain returns them and freed; the host holds one level's block of one chain at a time.  The store is the NestedSources of that field cut into
# per-level groups (raw, NOT frame-shifted: the per-level frame vectors Vs are stored and the shift Vs[level] - Vs[finest] is applied on read, the same Float64 addition as
# the in-memory assembly), so reading it back reproduces the in-memory arrays bit for bit.
#
# Layout (HDF5, Float64):  attributes L, levelmin, q_ref, nlev, r (growth components), unity (Bool per component), rmax (elements with |qrel| >= rmax are not stored), D;
#   /L<l>/qrel (3 x nk) /L<l>/o2p1 /L<l>/o2p2 /L<l>/c<i> (3 x nk each: the order-2 chain's psi1, psi2, and the order-1 chain of every non-unity component i)
#   attributes of /L<l>: level, dx, n, start (true-frame lattice start mod 2^l), ne (all selected cells), nk (stored); Vs_o2 (3 x 2), Vs_c<i> (3 x 1) frame vectors.
# Chunked (3, CH) so the particle writer reads them in blocks.

export levelstream_begin, levelstream_level!, levelstream_slot!, levelstream_close!, levelstream_nested, levelstream_info, write_deep_zoom_ics_levelstream, LevelStreamWriter

const LS_CHUNK = Ref(1 << 20)

mutable struct LevelStreamWriter
    h::HDF5.File
    path::String
    nlev::Int
    r::Int
    unity::Vector{Bool}
end

"""
    levelstream_begin(path; L, levelmin, q_ref, nlev, unity, rmax = Inf, D) -> LevelStreamWriter

`unity[i]`: growth component i is the order-2 chain's psi1 (no separate chain).
"""
function levelstream_begin(path::AbstractString; L, levelmin::Int, q_ref, nlev::Int, unity::AbstractVector{Bool}, rmax::Real=Inf, D::Real=NaN)
    h = HDF5.h5open(path, "w"); a = HDF5.attributes(h)
    a["L"] = Float64(L); a["levelmin"] = levelmin; a["q_ref"] = collect(Float64.(q_ref)); a["nlev"] = nlev; a["r"] = length(unity); a["unity"] = Int64.(unity)
    a["rmax"] = Float64(rmax); a["D"] = Float64(D); a["format"] = "zoomlpt-levelstream/1"
    return LevelStreamWriter(h, String(path), nlev, length(unity), collect(Bool, unity))
end

"""
    levelstream_level!(w, il; level, dx, n, start, qrel, keep = nothing)

Open the group of level index `il` and write its cell-centre offsets `qrel` (3 x ne, Float64, or a function `cols -> 3 x length(cols)` evaluated in chunks);
`keep` = the (increasing) indices of the cells to store (`nothing` = all).  Returns the number stored.
"""
function levelstream_level!(w::LevelStreamWriter, il::Int; level::Int, dx::Real, n, start, ne::Int, qrel, keep=nothing)
    g = HDF5.create_group(w.h, "L$(level)"); a = HDF5.attributes(g)
    a["level"] = level; a["dx"] = Float64(dx); a["n"] = collect(Int64.(n)); a["start"] = collect(Int64.(start)); a["ne"] = ne; a["il"] = il
    nk = keep === nothing ? ne : length(keep); a["nk"] = nk
    nk == 0 && return 0
    ch = min(LS_CHUNK[], nk)
    d = HDF5.create_dataset(g, "qrel", HDF5.datatype(Float64), HDF5.dataspace((3, nk)); chunk=(3, ch))
    for lo in 1:ch:nk
        hi = min(nk, lo + ch - 1); cols = keep === nothing ? (lo:hi) : view(keep, lo:hi)
        d[:, lo:hi] = qrel isa AbstractMatrix ? Float64.(qrel[:, cols]) : Float64.(qrel(cols))
    end
    close(d)
    return nk
end

"write one chain's block `A` (3 x ne, as returned by the provider with `ld.sel`) of the open level `level` into slot `name` (\"o2p1\", \"o2p2\", \"c<i>\") and its frame vector `Vs` (3 x o)"
function levelstream_slot!(w::LevelStreamWriter, level::Int, name::AbstractString, A::AbstractMatrix, Vs::AbstractMatrix; keep=nothing)
    g = w.h["L$(level)"]; ne = Int(read(HDF5.attributes(g)["ne"])); size(A) == (3, ne) || error("levelstream_slot!: block size $(size(A)) != (3, $ne)")
    vkey = startswith(name, "o2") ? "Vs_o2" : "Vs_$(name)"
    haskey(HDF5.attributes(g), vkey) || (HDF5.attributes(g)[vkey] = Float64.(Vs))
    nk = keep === nothing ? ne : length(keep); nk == 0 && return nothing
    ch = min(LS_CHUNK[], nk)
    d = HDF5.create_dataset(g, name, HDF5.datatype(Float64), HDF5.dataspace((3, nk)); chunk=(3, ch))
    for lo in 1:ch:nk
        hi = min(nk, lo + ch - 1)
        d[:, lo:hi] = keep === nothing ? Float64.(view(A, :, lo:hi)) : Float64.(A[:, view(keep, lo:hi)])
    end
    close(d)
    return nothing
end
levelstream_close!(w::LevelStreamWriter) = (close(w.h); w.path)

# ---- reading -----------------------------------------------------------------------------------------------------------------------------------------------------
"meta of a store: levels (in level order), counts, dx, n, start, ne, q_ref, L, unity, rmax"
function levelstream_info(path::AbstractString)
    HDF5.h5open(path, "r") do h
        a = HDF5.attributes(h); nlev = Int(read(a["nlev"]))
        lev = Int[]; nk = Int[]; ne = Int[]; dx = Float64[]; nn = NTuple{3,Int}[]; st = NTuple{3,Int}[]; il = Int[]
        for k in keys(h)
            startswith(k, "L") || continue
            ga = HDF5.attributes(h[k]); push!(lev, Int(read(ga["level"]))); push!(nk, Int(read(ga["nk"]))); push!(ne, Int(read(ga["ne"]))); push!(dx, Float64(read(ga["dx"])))
            push!(nn, Tuple(Int.(read(ga["n"])))); push!(st, Tuple(Int.(read(ga["start"])))); push!(il, Int(read(ga["il"])))
        end
        p = sortperm(il); length(p) == nlev || error("levelstream_info: $(length(p)) level groups, expected $nlev")
        return (; L=Float64(read(a["L"])), levelmin=Int(read(a["levelmin"])), q_ref=Float64.(read(a["q_ref"])), nlev, r=Int(read(a["r"])), unity=Bool.(read(a["unity"])), rmax=Float64(read(a["rmax"])),
                D=Float64(read(a["D"])), levels=lev[p], nk=nk[p], ne=ne[p], dx=dx[p], n=nn[p], start=st[p])
    end
end

# component descriptors: (slot name, column k of that chain's psi, Vs key)
function _ls_components(info)
    comps = Tuple{String,Int,String}[]
    for i in 1:info.r; push!(comps, info.unity[i] ? ("o2p1", 1, "Vs_o2") : ("c$(i)", 1, "Vs_c$(i)")); end
    push!(comps, ("o2p2", 2, "Vs_o2"))
    return comps
end
"frame shifts d[ip][comp] (3 vectors) = Vs[level ip] - Vs[finest], and the finest frame vectors per component (the `bulk` columns)"
function _ls_shifts(h, info)
    comps = _ls_components(info); nl = info.nlev
    vs(ip, key) = Float64.(read(HDF5.attributes(h["L$(info.levels[ip])"])[key]))
    bulk = zeros(3, length(comps)); sh = [Vector{Vector{Float64}}(undef, length(comps)) for _ in 1:nl]
    for (j, (_, k, key)) in enumerate(comps)
        Vfin = vs(nl, key); bulk[:, j] = Vfin[:, k]
        for ip in 1:nl
            V = vs(ip, key); sh[ip][j] = [V[c, k] - Vfin[c, k] for c in 1:3]
        end
    end
    return comps, sh, bulk
end
# stored psi columns lo:hi of component j of level index ip with the frame shift added (the in-memory `d == 0 ? x : x + d`)
function _ls_read_psi(h, info, comps, sh, ip, j, lo, hi)
    A = h["L$(info.levels[ip])"][comps[j][1]][:, lo:hi]; d = sh[ip][j]
    for e in axes(A, 2), c in 1:3; d[c] == 0 && continue; A[c, e] += d[c]; end
    return A
end

"""
    levelstream_nested(path) -> NestedSources

Reassemble the in-memory `NestedSources` of a store (all cells: needs `rmax = Inf`; with a finite rmax the NestedSources of the stored cells only).  Bit-identical to what
`tiered_sources_law_geo` / `tiered_sources_multi` return for the same field (validation and small runs; production reads the store in blocks).
"""
function levelstream_nested(path::AbstractString)
    info = levelstream_info(path)
    HDF5.h5open(path, "r") do h
        comps, sh, bulk = _ls_shifts(h, info); nl = info.nlev; cnt = info.nk; N = sum(cnt); offs = cumsum(vcat(0, cnt[1:end-1]))
        qrel = Matrix{Float64}(undef, 3, N); V = Vector{Float64}(undef, N); li = Vector{UInt8}(undef, N); psi = [Matrix{Float64}(undef, 3, N) for _ in comps]
        for ip in 1:nl
            cnt[ip] == 0 && continue
            r = offs[ip]+1:offs[ip]+cnt[ip]
            qrel[:, r] = h["L$(info.levels[ip])"]["qrel"][:, :]; fill!(view(V, r), info.dx[ip]^3); fill!(view(li, r), UInt8(ip))
            for j in eachindex(comps); psi[j][:, r] = _ls_read_psi(h, info, comps, sh, ip, j, 1, cnt[ip]); end
        end
        return NestedSources(info.L, info.levelmin, info.q_ref, length(comps), info.levels, info.dx, info.n, [ntuple(a -> mod(s[a], 2^l), 3) for (s, l) in zip(info.start, info.levels)],
                             collect(offs), cnt, li, qrel, V, psi, bulk, Float64[])
    end
end

"""
    write_deep_zoom_ics_levelstream(path, store, R_T; a0, law, attrs = Dict(), origin = nothing, chunk = DZ2_CHUNK[]) -> NamedTuple

`write_deep_zoom_ics_streamed(path, src, R_T; a0, law, ...)` with the sources read block by block from the store of `levelstream_*` (host memory: O(chunk), never the NestedSources).
Same file, bit for bit (same particle order, same Float64 arithmetic, the V-weighted frame mean accumulated in the same element order).
"""
function write_deep_zoom_ics_levelstream(path::AbstractString, store::AbstractString, R_T::Real; a0::Real, law, attrs=Dict{String,Any}(), origin=nothing, chunk::Int=DZ2_CHUNK[])
    info = levelstream_info(store); rT = Float64(R_T); r2T = rT^2
    D0 = lt_D(law, a0); order = info.r + 1; w = lt_weights(law, D0)[1:order]; dwda = lt_dWda(law, D0)[1:order]; pref = a0^3 * lt_E(law, a0)
    cp = [pref * dwda[o] for o in 1:order]; cx = Float64.(w)
    HDF5.h5open(store, "r") do h
        comps, sh, bulk = _ls_shifts(h, info); nl = info.nlev; cnt = info.nk; N = sum(cnt); offs = cumsum(vcat(0, cnt[1:end-1]))
        cap = min(chunk, max(N, 1)); nb = cld(N, cap)
        lv8 = UInt8[UInt8(l) for l in info.levels]
        # one block of stored elements e0:e1 (global stored order) -> qrel, psi per component, per-element level index (the segments of the levels it overlaps)
        function block(e0, e1)
            nbk = e1 - e0 + 1; q = Matrix{Float64}(undef, 3, nbk); ps = [Matrix{Float64}(undef, 3, nbk) for _ in comps]; li = Vector{Int}(undef, nbk)
            for ip in 1:nl
                cnt[ip] == 0 && continue
                a = max(e0, offs[ip] + 1); b = min(e1, offs[ip] + cnt[ip]); a > b && continue
                lo = a - offs[ip]; hi = b - offs[ip]; dst = a - e0 + 1:b - e0 + 1
                q[:, dst] = h["L$(info.levels[ip])"]["qrel"][:, lo:hi]; li[dst] .= ip
                for j in eachindex(comps); ps[j][:, dst] = _ls_read_psi(h, info, comps, sh, ip, j, lo, hi); end
            end
            return q, ps, li
        end
        # frame mean over |qrel| < R_T in the stored element order (= _mean_psi_local)
        mloc = zeros(3, order); Vt = 0.0
        for b in 1:nb
            e0 = (b - 1) * cap + 1; e1 = min(b * cap, N); q, ps, li = block(e0, e1)
            @inbounds for e in 1:size(q, 2)
                q[1, e]^2 + q[2, e]^2 + q[3, e]^2 < r2T || continue
                Ve = info.dx[li[e]]^3; Vt += Ve
                for o in 1:order, c in 1:3; mloc[c, o] += Ve * ps[o][c, e]; end
            end
        end
        Vt > 0 || error("write_deep_zoom_ics_levelstream: no element within R_T")
        mloc ./= Vt; m = mloc .+ bulk
        pf = zeros(3); xc0_rel = zeros(3)
        for o in 1:order; pf .+= pref * dwda[o] .* m[:, o]; xc0_rel .+= w[o] .* m[:, o]; end
        levall = UInt8[]
        cache = Ref{Any}((0, nothing))
        function fill_block!(buf, b, want_x)
            e0 = (b - 1) * cap + 1; e1 = min(b * cap, N)
            q, ps, li = block(e0, e1)
            ids = findall(e -> sqrt(q[1, e]^2 + q[2, e]^2 + q[3, e]^2) < rT, 1:size(q, 2))
            mm = length(ids)
            Threads.@threads for a in 1:mm
                e = ids[a]
                @inbounds begin
                    buf.V[a] = info.dx[li[e]]^3; buf.lev[a] = lv8[li[e]]
                    for c in 1:3
                        v = q[c, e]; buf.q[c, a] = v
                        if want_x
                            pp = 0.0
                            for o in 1:order
                                dpsi = ps[o][c, e] - mloc[c, o]
                                pp += cp[o] * dpsi
                                v += cx[o] * dpsi
                            end
                            buf.x[c, a] = v; buf.p[c, a] = pp
                        end
                    end
                end
            end
            want_x && append!(levall, view(buf.lev, 1:mm))
            return mm
        end
        meta = (; a_start=Float64(a0), R_T=rT, q_ref=copy(info.q_ref), x_c0=info.q_ref .+ xc0_rel, x_c0_rel=xc0_rel, p_f0=pf, mean_psi=m)
        Lb = origin !== nothing ? origin.boxlength : info.L
        r = _dz2_write(path, fill_block!, nb, cap; meta, L=Lb, origin, attrs, levels_hint=info.levels, chunk)
        sumV = sum(r.level_count[i] * (info.dx[findfirst(==(r.levels[i]), info.levels)])^3 for i in eachindex(r.levels))
        return merge(r, (; level=levall, sumV, x_c0_rel=xc0_rel, x_c0=meta.x_c0, p_f0=pf, mean_psi=m, D0, a_start=Float64(a0), R_T=rT))
    end
end
