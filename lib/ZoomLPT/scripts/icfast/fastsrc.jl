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
        sm2 = Float64(smax)^2; rl2 = Float64(rin[l])^2; rp2 = hasparent ? Float64(rin[l-1])^2 : 0.0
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
        sel = reduce(vcat, per); ne = length(sel)            # (no init: the specialised vcat; with init it is a quadratic fold)
        qm = Matrix{Float64}(undef, 3, ne)
        Threads.@threads for e in 1:ne
            q = sel[e] - 1; i = q % n[1] + 1; j = (q ÷ n[1]) % n[2] + 1; k = q ÷ (n[1] * n[2]) + 1
            @inbounds qm[1, e] = ax[1][i]; @inbounds qm[2, e] = ax[2][j]; @inbounds qm[3, e] = ax[3][k]
        end
        push!(geo, (; level=l, dx, n=Tuple(n), start=st, sel, qm))
    end
    return geo
end

"`tiered_sources` on a precomputed `tiered_geometry`: providers that understand `ld.sel` (deepdisp_provider_ka) return 3 x ne gathered blocks."
function tiered_sources_geo(m1, geo; q_ref, D::Real, provider, order::Int, verbose=false, with_delta::Bool=true)
    L = m1.boxlength; qr = Float64[q_ref[1], q_ref[2], q_ref[3]]; nlev = length(m1.levels)
    Vs = Vector{Any}(); psi_l = Vector{Vector{Matrix{Float64}}}(); dlt_l = Vector{Vector{Float64}}(); cnt = Int[]
    for (il, lev) in enumerate(m1.levels)
        g = geo[il]; g.level == lev.level || error("geometry/level mismatch"); l = g.level; dx = g.dx
        dlt = haskey(lev.fields, :delta) ? ZLf.music_delta(lev, D) : nothing
        ld = (; level=l, dx, n=lev.n, start=g.start, shift=m1.shift, boxlength=L, delta=dlt, q_ref=Float64.(q_ref), D=Float64(D), order, first=il == 1, sel=g.sel)
        r = provider(ld)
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
        verbose && println("  tiered level ", l, ": patch ", lev.n, " -> ", ne, " cells")
        dlt = nothing; r = nothing
    end
    Vfin = Vs[end]
    for ip in 1:nlev, o in 1:order, c in 1:3
        d = Vs[ip][c, o] - Vfin[c, o]
        d == 0 || (psi_l[ip][o][c, :] .+= d)
    end
    N = sum(cnt); offs = cumsum(vcat(0, cnt[1:end-1]))
    li = UInt8[]; for (ip, c) in enumerate(cnt); append!(li, fill(UInt8(ip), c)); end
    qrel = reduce(hcat, [g.qm for g in geo]); V = reduce(vcat, [fill(g.dx^3, length(g.sel)) for g in geo])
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
