# IC-fast source assembly (docs/zoomlpt/reports/IC_fast.md), on top of p12/tiered.jl:
#  * `tiered_sources_law_fast`: the rank-r growth-law sources from r' + 1 DeepDisp chains instead of r + 1:  the ORDER-2 chain is unfiltered, so its ψ1 IS the component of every
#    growth filter B_i that is unity to < `unity_tol` (the all-matter ODE law has B_1 = 1: a spline of ones, 1 ± few ulp); only the non-unity components run their own
#    (order-1, no ψ2/S) chain.  Element geometry, selection and bulk handling are those of `tiered_sources_law`.
#  * `outside_fields`: the outside (exp(-(k/k_c)^6)) MUSIC run truncated at `lcut` (MUSIC `levelmax_density`), completed with the INSIDE layout above lcut (fields come from
#    `DeepDisp.prolong_provider`; no delta is stored above lcut, the table does not use it).
using ZoomLPT
const ZLf = ZoomLPT

"(level, true start, n) of every level of a MusicFields"
music_layouts(m) = [(lev.level, Int64.(ZLf.music_true_start(m, lev.level)), lev.n) for lev in m.levels]

"is k -> B(k) unity (|B - 1| < tol) on a log grid over the whole k range of the hierarchy?"
is_unity(B; kmin=1e-5, kmax=1e6, tol=1e-12) = maximum(abs(B(k) - 1) for k in exp.(range(log(kmin), log(kmax); length=4001))) < tol

"""
    tiered_sources_law_fast(m1; q_ref, D, law, make_provider, origin, rin, smax = Inf, verbose = false, unity_tol = 1e-12)
`make_provider(filter, order)` -> provider.  Same result as `tiered_sources_law(m1, m1; ...)` up to the B_i = 1 ± ulp of the unity components.
"""
function tiered_sources_law_fast(m1; q_ref, D, law, make_provider, origin, rin, smax=Inf, verbose=false, unity_tol=1e-12, tm=nothing)
    r = size(law.c, 1)
    t0 = time(); s2 = tiered_sources(m1, m1; q_ref, D, provider=make_provider(nothing, 2), origin, rin, verbose, smax)
    tm === nothing || (tm["chain_order2"] = time() - t0)
    psi = Matrix{Float64}[]; bulk = zeros(3, 0)
    for i in 1:r
        Bi = ZLf.lin_Bfun(law, i)
        if is_unity(Bi; tol=unity_tol)
            push!(psi, s2.psi[1]); bulk = hcat(bulk, s2.bulk[:, 1])
            verbose && println("  growth component $i: unity filter -> the order-2 chain's psi1")
        else
            t0 = time(); s = tiered_sources(m1, nothing; q_ref, D, provider=make_provider(Bi, 1), origin, rin, verbose=false, smax)
            tm === nothing || (tm["chain_B$i"] = time() - t0)
            (length(s) == length(s2) && s.qrel == s2.qrel) || error("component sources differ in geometry")
            push!(psi, s.psi[1]); bulk = hcat(bulk, s.bulk[:, 1])
        end
    end
    push!(psi, s2.psi[2]); bulk = hcat(bulk, s2.bulk[:, 2])
    return ZLf.NestedSources(s2.L, s2.levelmin, s2.q_ref, size(bulk, 2), s2.levels, s2.level_dx, s2.level_n, s2.level_start, s2.level_offsets, s2.level_sizes, s2.li, s2.qrel, s2.V, psi, bulk, s2.delta)
end

"""
    outside_fields(out_trunc, in1) -> MusicFields
The truncated outside run (levels levelmin..lcut) followed by the inside layout of the finer levels (no fields).  Errors if the common levels differ in layout.
"""
function outside_fields(out_trunc, in1)
    lcut = out_trunc.levelmax
    for (a, b) in zip(out_trunc.levels, in1.levels)
        (a.level == b.level && a.start == b.start && a.n == b.n) || error("inside/outside layouts differ at level $(a.level) (<= lcut = $lcut)")
    end
    out_trunc.shift == in1.shift || error("inside/outside domain shifts differ")
    levs = vcat(out_trunc.levels, [ZLf.MusicLevel(l.level, l.offset, l.start, l.n, Dict{Symbol,Array{Float64,3}}()) for l in in1.levels if l.level > lcut])
    return ZLf.MusicFields(out_trunc.levelmin, in1.levelmax, out_trunc.boxlength, out_trunc.nbnd, out_trunc.shift, levs)
end

"""
    outside_lcut(kc, n, L; levelmin, tol = 1e-7, margin = 2)
Coarsest level at which the exp(-(k/k_c)^n) outside field is resolved: the filter is below `tol` at the level's Nyquist pi/dx, plus `margin` levels.
"""
function outside_lcut(kc, nsg, L; levelmin, tol=1e-7, margin=2)
    l = levelmin
    while exp(-(π / (L / 2.0^l) / kc)^nsg) > tol; l += 1; end
    return l + margin
end

# ------------------------------------------------------------------------------------------------------------------------------------------------------
# IC-fast 2 (docs/zoomlpt/reports/IC_fast2.md): the tier geometry is computed ONCE (threaded) and shared by every chain (inside and outside: same layouts);
# the providers gather only the selected cells on the device (ld.sel, 3 x ne blocks) instead of downloading n^3 x 3 Float64 arrays per level and chain.
# Bit-identical to `tiered_sources` (same selection rule and order, same arithmetic).
# ------------------------------------------------------------------------------------------------------------------------------------------------------
"""
    tiered_geometry(m1; q_ref, origin, rin, smax = Inf) -> Vector of per-level (; level, dx, n, start, sel, qm)
The selection of `tiered_sources` (cells with min-distance^2 >= rin[l]^2, < smax^2, parent not acceptable) as linear indices into the level's n^3 patch,
in the same order (k outer, j, i inner), and the cell-centre offsets qm (3 x ne).  Threaded over k-planes.
"""
function tiered_geometry(m1; q_ref, origin, rin::AbstractDict, smax::Real=Inf)
    L = m1.boxlength; qr = Float64[q_ref[1], q_ref[2], q_ref[3]]
    geo = Any[]
    for (il, lev) in enumerate(m1.levels)
        l = lev.level; dx = L / 2.0^l; n = lev.n
        st = Int64.(ZLf.music_true_start(m1, l))
        ax = [_axis_rel(origin, a, qr[a], l, dx, st[a] .+ (0:n[a]-1)) for a in 1:3]
        hasparent = il > 1
        pax = hasparent ? [_axis_rel(origin, a, qr[a], l - 1, 2dx, (st[a] .+ (0:n[a]-1)) .>> 1) for a in 1:3] : nothing
        if rin[l] isa ZoomLPT.TierRegion || (hasparent && rin[l-1] isa ZoomLPT.TierRegion)      # ic-l29: mask-shaped tiers (src/tiermask.jl)
            sel = ZoomLPT.select_cells(l, rin, st, n, ax, pax, dx, hasparent, smax)
            push!(geo, (; level=l, dx, n=Tuple(n), start=st, sel, ax=[Float64.(a) for a in ax])); continue
        end
        sm2 = Float64(smax)^2; rl2 = rin[l] isa Real ? Float64(rin[l])^2 : 0.0; rp2 = hasparent && rin[l-1] isa Real ? Float64(rin[l-1])^2 : 0.0
        cl(q, h) = (v = abs(q) - h; v > 0 ? v * v : 0.0)
        per = [Int[] for _ in 1:n[3]]
        Threads.@threads for k in 1:n[3]
            out = per[k]
            ck = cl(ax[3][k], dx / 2); pk = hasparent ? cl(pax[3][k], dx) : 0.0
            @inbounds for j in 1:n[2]
                cj = cl(ax[2][j], dx / 2); pj = hasparent ? cl(pax[2][j], dx) : 0.0
                for i in 1:n[1]
                    a2 = cl(ax[1][i], dx / 2) + cj + ck
                    a2 >= rl2 || continue
                    a2 < sm2 || continue
                    if hasparent
                        p2 = cl(pax[1][i], dx) + pj + pk
                        p2 >= rp2 && continue
                    end
                    push!(out, i + n[1] * ((j - 1) + n[2] * (k - 1)))
                end
            end
        end
        sel = reduce(vcat, per)            # (no init: the specialised vcat; with init it is a quadratic fold)
        # IC-fast 5 (round-4 saving #5): no qm (3 x ne Float64, 72 GB at level 28) is stored; the per-axis centre offsets `ax` are, and the
        # cell-centre offsets are formed from sel + ax where they are used (geo_qm / _qrel_cat): the same values
        push!(geo, (; level=l, dx, n=Tuple(n), start=st, sel, ax=[Float64.(a) for a in ax]))
    end
    return geo
end
"the cell-centre offsets (3 x ne) of a tiered_geometry level, written into `out[:, o+1 : o+ne]` (default: a new matrix)"
function geo_qm(g, out=Matrix{Float64}(undef, 3, length(g.sel)), o::Int=0)
    sel = g.sel; n = g.n; ax = g.ax; ne = length(sel)
    Threads.@threads for e in 1:ne
        q = sel[e] - 1; i = q % n[1] + 1; j = (q ÷ n[1]) % n[2] + 1; k = q ÷ (n[1] * n[2]) + 1
        @inbounds out[1, o+e] = ax[1][i]; @inbounds out[2, o+e] = ax[2][j]; @inbounds out[3, o+e] = ax[3][k]
    end
    return out
end
"qrel of all levels (= reduce(hcat, qm of every level)), formed directly"
function _qrel_cat(geo)
    cnt = [length(g.sel) for g in geo]; out = Matrix{Float64}(undef, 3, sum(cnt)); o = 0
    for (g, c) in zip(geo, cnt); geo_qm(g, out, o); o += c; end
    return out
end

"`tiered_sources` on a precomputed `tiered_geometry`: providers that understand `ld.sel` (deepdisp_provider_ka) return 3 x ne gathered blocks."
function tiered_sources_geo(m1, geo; q_ref, D::Real, provider, order::Int, verbose=false, with_delta::Bool=true)
    L = m1.boxlength; qr = Float64[q_ref[1], q_ref[2], q_ref[3]]; nlev = length(m1.levels)
    Vs = Vector{Any}(); psi_l = Vector{Vector{Matrix{Float64}}}(); dlt_l = Vector{Vector{Float64}}(); cnt = Int[]
    for (il, lev) in enumerate(m1.levels)
        t_l0 = time(); gc0 = Base.gc_time_ns()
        g = geo[il]; g.level == lev.level || error("geometry/level mismatch"); l = g.level; dx = g.dx
        dlt = haskey(lev.fields, :delta) ? ZLf.music_delta(lev, D) : nothing
        ld = (; level=l, dx, n=lev.n, start=g.start, shift=m1.shift, boxlength=L, delta=dlt, q_ref=Float64.(q_ref), D=Float64(D), order, first=il == 1, sel=g.sel)
        t_l1 = time(); r = provider(ld); t_l2 = time()
        ne = length(g.sel)
        pm = Matrix{Float64}[]
        for o in 1:order
            A = o == 1 ? r[1] : (r[2] === nothing ? error("provider returned no psi2") : r[2])
            if size(A) == (3, ne)
                push!(pm, A)                                             # gathered on the device
            else                                                         # a provider returning full (n..., 3) arrays
                N = prod(lev.n); B = Matrix{Float64}(undef, 3, ne)
                @inbounds for e in 1:ne, c in 1:3; B[c, e] = A[g.sel[e] + (c - 1) * N]; end
                push!(pm, B)
            end
        end
        push!(Vs, hcat(Float64.(r[3]), order >= 2 ? Float64.(r[4]) : zeros(3))[:, 1:order])
        push!(psi_l, pm); push!(cnt, ne)
        push!(dlt_l, (with_delta && dlt !== nothing) ? dlt[g.sel] : Float64[])
        verbose && println(Libc.strftime("%H:%M:%S", time()), "  tiered level ", l, ": patch ", lev.n, " -> ", ne, " cells ; pre ", round(t_l1 - t_l0; digits=1), " s, provider ", round(t_l2 - t_l1; digits=1), " s, post ", round(time() - t_l2; digits=1), " s, GC ", round((Base.gc_time_ns() - gc0) / 1e9; digits=1), " s")
        dlt = nothing; r = nothing
    end
    Vfin = Vs[end]
    for ip in 1:nlev, o in 1:order, c in 1:3
        d = Vs[ip][c, o] - Vfin[c, o]
        d == 0 || (psi_l[ip][o][c, :] .+= d)
    end
    N = sum(cnt); offs = cumsum(vcat(0, cnt[1:end-1]))
    li = UInt8[]; for (ip, c) in enumerate(cnt); append!(li, fill(UInt8(ip), c)); end
    qrel = _qrel_cat(geo); V = reduce(vcat, [fill(g.dx^3, length(g.sel)) for g in geo])
    psi = [reduce(hcat, [p[o] for p in psi_l]) for o in 1:order]
    hasd = (sum(length, dlt_l) == N)
    dl = hasd ? reduce(vcat, dlt_l) : Float64[]
    levels = [g.level for g in geo]; ldx = [g.dx for g in geo]; lns = [g.n for g in geo]; lst = [ntuple(a -> mod(g.start[a], 2^g.level), 3) for g in geo]
    return ZLf.NestedSources(Float64(L), m1.levelmin, qr, order, levels, ldx, lns, lst, collect(offs), cnt, li, qrel, V, psi, Matrix{Float64}(Vfin), dl)
end

"`tiered_sources_law_fast` on a shared geometry (IC-fast 2)."
function tiered_sources_law_geo(m1, geo; q_ref, D, law, make_provider, verbose=false, unity_tol=1e-12, tm=nothing)
    r = size(law.c, 1)
    t0 = time(); s2 = tiered_sources_geo(m1, geo; q_ref, D, provider=make_provider(nothing, 2), order=2, verbose)
    tm === nothing || (tm["chain_order2"] = time() - t0)
    psi = Matrix{Float64}[]; bulk = zeros(3, 0)
    for i in 1:r
        Bi = ZLf.lin_Bfun(law, i)
        if is_unity(Bi; tol=unity_tol)
            push!(psi, s2.psi[1]); bulk = hcat(bulk, s2.bulk[:, 1])
            verbose && println("  growth component $i: unity filter -> the order-2 chain's psi1")
        else
            t0 = time(); s = tiered_sources_geo(m1, geo; q_ref, D, provider=make_provider(Bi, 1), order=1, with_delta=false)
            tm === nothing || (tm["chain_B$i"] = time() - t0)
            push!(psi, s.psi[1]); bulk = hcat(bulk, s.bulk[:, 1])
        end
    end
    push!(psi, s2.psi[2]); bulk = hcat(bulk, s2.bulk[:, 2])
    return ZLf.NestedSources(s2.L, s2.levelmin, s2.q_ref, size(bulk, 2), s2.levels, s2.level_dx, s2.level_n, s2.level_start, s2.level_offsets, s2.level_sizes, s2.li, s2.qrel, s2.V, psi, bulk, s2.delta)
end

# ------------------------------------------------------------------------------------------------------------------------------------------------------
# IC-fast 3 (docs/zoomlpt/reports/IC_fast3.md): ONE sweep over the levels for every field (inside, outside) and every chain (the unfiltered order-2 chain,
# the order-1 chains of the non-unity growth components).  Per level and field the MUSIC delta is converted once and handed to all of its chains; the
# per-level results are kept as gathered 3 x ne blocks and the NestedSources are assembled at the end with threaded copies (the round-2 driver rebuilt
# qrel / V / li and concatenated 3 x 3.7e8 Float64 matrices single-threaded per chain: ~45 s at level 27).  Chains share whatever `make_provider`
# shares (prepare17: one KAWork, i.e. one set of FFT plans and buffers).  At the finest level the waiting chains' carried state is moved to the host
# (`:offload` / `:reload`), so the device holds one chain's finest step at a time, as in round 2.
# Bit-identical to `tiered_sources_law_geo` per field: the same providers see the same level inputs in the same order; only the interleaving differs.
# ------------------------------------------------------------------------------------------------------------------------------------------------------
"threaded hcat of 3 x n_i blocks, adding the per-row constants add[i][c] while copying (= hcat(...) followed by the per-level .+= of tiered_sources_geo)"
function _thcat3(blocks::AbstractVector{<:AbstractMatrix}, add::Vector{Vector{Float64}})      # (IC-fast 4: Float32 or Float64 blocks; Float64 output, the same values)
    cnt = [size(b, 2) for b in blocks]; offs = cumsum(vcat(0, cnt[1:end-1])); N = sum(cnt)
    out = Matrix{Float64}(undef, 3, N)
    jobs = [(ib, lo, min(lo + 1 << 20 - 1, cnt[ib])) for ib in eachindex(blocks) for lo in 1:(1<<20):max(cnt[ib], 1) if cnt[ib] > 0]
    Threads.@threads for jb in jobs
        ib, lo, hi = jb
        _cpblk!(out, blocks[ib], offs[ib], lo, hi, add[ib])          # (function barrier: blocks may be Float32 or Float64)
    end
    return out
end
function _cpblk!(out, b::AbstractMatrix, o, lo, hi, a)
    @inbounds for e in lo:hi, c in 1:3
        d = a[c]
        x = Float64(b[c, e]); out[c, o+e] = d == 0 ? x : x + d
    end
end
function _tvcat(vs::Vector{Vector{Float64}})
    cnt = length.(vs); offs = cumsum(vcat(0, cnt[1:end-1])); out = Vector{Float64}(undef, sum(cnt))
    Threads.@threads for i in eachindex(vs); @inbounds copyto!(out, offs[i] + 1, vs[i], 1, cnt[i]); end
    return out
end
"IC-fast 5 (GC slack): return the freed heap of dropped arrays to the OS (glibc malloc_trim; Julia's big arrays are malloc'd)"
_trim() = (Sys.islinux() && ccall(:malloc_trim, Cint, (Csize_t,), 0); nothing)
"threaded δ / D of a level (the same per-element division as music_delta)"
function _tdelta(lev, D)
    A = lev.fields[:delta]; B = similar(A); nk = size(A, 3); Df = Float64(D)
    Threads.@threads for k in 1:nk; @inbounds for j in axes(A, 2), i in axes(A, 1); B[i, j, k] = A[i, j, k] / Df; end; end
    return B
end

"""
    tiered_sources_multi(ms, geos; q_ref, D, law, make_provider, with_delta, verbose, unity_tol, tm) -> Vector{NestedSources}
`ms[f]`, `geos[f]` = the MusicFields and `tiered_geometry` of field f (same level layout); `make_provider(filter, order)` -> provider (or a vector, one per field).
Returns, per field, what `tiered_sources_law_geo(ms[f], geos[f]; ...)` returns.  `tm["chains"]` = total sweep time, `tm["assembly"]` the assembly.
"""
# IC-fast 4: `free_fields = true` empties each level's MUSIC fields once every chain of every field has used them; `after_sweep` runs before the assembly
# (prepare17: release the out-of-core engine's pinned spectra); the gathered blocks are freed slot by slot while assembling.  Results unchanged.
function tiered_sources_multi(ms, geos; q_ref, D, law, make_provider, with_delta=fill(true, length(ms)), verbose=false, unity_tol=1e-12, tm=nothing, offload=true, offload_cells=typemax(Int),
                              free_fields::Bool=false, after_sweep=nothing)
    r = size(law.c, 1); nf = length(ms); nlev = length(ms[1].levels)
    Bs = [ZLf.lin_Bfun(law, i) for i in 1:r]; unity = [is_unity(B; tol=unity_tol) for B in Bs]
    comps = [i for i in 1:r if !unity[i]]
    t0 = time()
    # chains[f] = [(order, comp, provider)]: the order-2 chain first, then the order-1 chains of the non-unity components (the order of tiered_sources_law_geo)
    mkp(f) = make_provider isa AbstractVector ? make_provider[f] : make_provider          # one make_provider per field, or one for all
    chains = [vcat([(2, 0, mkp(f)(nothing, 2))], [(1, i, mkp(f)(Bs[i], 1)) for i in comps]) for f in 1:nf]
    L = ms[1].boxlength; qr = Float64[q_ref[1], q_ref[2], q_ref[3]]
    psi = [[AbstractMatrix[] for _ in 1:(length(chains[f]) + 1)] for f in 1:nf]     # [f][slot][level]: slot 1 = o2 psi1, 2 = o2 psi2, 2+j = chain j+1 psi1
    Vs = [[Matrix{Float64}[] for _ in chains[f]] for f in 1:nf]
    dl = [Vector{Float64}[] for _ in 1:nf]
    big = false
    for il in 1:nlev
        last = il == nlev
        big = big || prod(ms[1].levels[il].n) >= offload_cells            # (sticky: once states move to the host they stay there between levels)
        for f in 1:nf
            lev = ms[f].levels[il]; g = geos[f][il]; g.level == lev.level || error("geometry/level mismatch")
            ZLf.DeepDisp.LEDGER_TAG[] = "deepdisp L$(g.level) $(f == 1 ? "in" : "out")"
            dlt = haskey(lev.fields, :delta) ? _tdelta(lev, D) : nothing
            dlt === nothing || ZLf.DeepDisp.ledger!("delta/D copy", dlt)
            ld0 = (; level=g.level, dx=g.dx, n=lev.n, start=g.start, shift=ms[f].shift, boxlength=L, delta=dlt, q_ref=Float64.(q_ref), D=Float64(D), first=il == 1, sel=g.sel)
            ne = length(g.sel)
            for (jc, (o, ci, p)) in enumerate(chains[f])
                if (last || big) && offload                   # IC-fast 4: also at the big (host-resident) levels below the finest
                    for (ff, chs) in enumerate(chains), (jj, ch) in enumerate(chs); (ff, jj) == (f, jc) || ch[3](:offload); end
                    p(:reload)
                end
                res = p(merge(ld0, (; order=o)))
                for k in 1:o
                    A = k == 1 ? res[1] : res[2]
                    size(A) == (3, ne) || error("tiered_sources_multi: the provider must gather (ld.sel)")
                    push!(psi[f][jc == 1 ? k : 1 + jc], A)
                end
                push!(Vs[f][jc], hcat(Float64.(res[3]), o >= 2 ? Float64.(res[4]) : zeros(3))[:, 1:o])
            end
            push!(dl[f], (with_delta[f] && dlt !== nothing) ? dlt[g.sel] : Float64[])
            verbose && f == 1 && println(Libc.strftime("%H:%M:%S", time()), "  tiered level ", g.level, ": patch ", lev.n, " -> ", ne, " cells")
            dlt = nothing
        end
        ZLf.DeepDisp.ledger!("gathered blocks so far (all chains, both fields)", Float64(sum(sum(sizeof, sl; init=0) for pf in psi for sl in pf)); ev="live")
        free_fields && (for f in 1:nf; ZLf.DeepDisp.ledger!("MUSIC delta freed", Float64(sum(sizeof, values(ms[f].levels[il].fields); init=0)); ev="free"); empty!(ms[f].levels[il].fields); end; GC.gc(false); _trim())
    end
    tm === nothing || (tm["chains"] = time() - t0)
    after_sweep === nothing || after_sweep()
    t1 = time(); out = ZLf.NestedSources[]
    for f in 1:nf
        geo = geos[f]; cnt = [length(g.sel) for g in geo]; N = sum(cnt); offs = cumsum(vcat(0, cnt[1:end-1]))
        li = Vector{UInt8}(undef, N); for (ip, c) in enumerate(cnt); fill!(view(li, offs[ip]+1:offs[ip]+c), UInt8(ip)); end
        qrel = _qrel_cat(geo)
        V = Vector{Float64}(undef, N); for (ip, g) in enumerate(geo); fill!(view(V, offs[ip]+1:offs[ip]+cnt[ip]), g.dx^3); end
        # per chain: the frame shift of each level (Vs[level] - Vs[finest]) added while concatenating, as tiered_sources_geo
        cat(slot, jc, k) = (Vfin = Vs[f][jc][end]; o = _thcat3(psi[f][slot], [[Vs[f][jc][ip][c, k] - Vfin[c, k] for c in 1:3] for ip in 1:nlev]); empty!(psi[f][slot]); GC.gc(false); _trim(); o)
        p1_o2 = cat(1, 1, 1); p2_o2 = cat(2, 1, 2)
        pc = Dict(ci => cat(1 + jc, jc, 1) for (jc, (o, ci, _)) in enumerate(chains[f]) if jc > 1)
        Vfin2 = Vs[f][1][end]
        psis = Matrix{Float64}[]; bulk = zeros(3, 0)
        for i in 1:r
            if unity[i]
                push!(psis, p1_o2); bulk = hcat(bulk, Vfin2[:, 1]); verbose && f == 1 && println("  growth component $i: unity filter -> the order-2 chain's psi1")
            else
                jc = findfirst(ch -> ch[2] == i, chains[f]); push!(psis, pc[i]); bulk = hcat(bulk, Vs[f][jc][end][:, 1])
            end
        end
        push!(psis, p2_o2); bulk = hcat(bulk, Vfin2[:, 2])
        hasd = sum(length, dl[f]) == N
        dlv = hasd ? _tvcat(dl[f]) : Float64[]
        levels = [g.level for g in geo]; ldx = [g.dx for g in geo]; lns = [g.n for g in geo]; lst = [ntuple(a -> mod(g.start[a], 2^g.level), 3) for g in geo]
        push!(out, ZLf.NestedSources(Float64(L), ms[f].levelmin, qr, size(bulk, 2), levels, ldx, lns, lst, collect(offs), cnt, li, qrel, V, psis, bulk, dlv))
        psi[f] = [AbstractMatrix[]]; dl[f] = Vector{Float64}[]
        any(ff -> geos[ff] === geos[f], f+1:nf) || (for g in geos[f]; empty!(g.sel); end)     # (IC-fast 4: the selections are not needed after the assembly)
    end
    tm === nothing || (tm["assembly"] = time() - t1)
    return out
end
