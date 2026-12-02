# P11: SPHERICALLY TIERED nested sources.  Instead of MUSIC's cubic "own cells" (patch minus child patch), every level contributes the cells
#   selected = acceptable(c) && !acceptable(parent(c)),   acceptable(c at level l) := min distance from the target to the cube of c  >=  rin[l]
# with rin increasing towards coarser levels.  This is the top-down octree rule of `merged_lattice_tiling` (a cell straddling a shell boundary goes to the
# FINER level), so the selected cells tile the whole periodic box exactly (sum V = L^3) and the tier shells are spherical: tier j (level lmax - j) holds the cells
# rin[l] <= s < rin[l-1] (+ the straddling skin).  Cells of level l are taken from the whole level-l patch (MUSIC's coarse values under a child patch are
# restrictions, the level-l displacement field exists everywhere on the patch).  Everything else (providers, bulk shift, frame-relative qrel) is as `nested_sources`.
using ZoomLPT
const ZLt = ZoomLPT

"per-axis cube-centre offset (relative to the target) of the lattice cells `tt` (true-frame indices, mod 2^l) of level `lvl`, as `nested_sources`."
function _axis_rel(origin, a, qr_a, lvl, dx, tt)
    nl = 2^lvl
    Ic, fc = ZLt._qcells(origin, a, qr_a, lvl, dx)
    out = Vector{Float64}(undef, length(tt))
    @inbounds for (i, t) in enumerate(tt)
        nr = Int(mod(t, nl)) - Ic
        nr -= nl * round(Int, (nr + 0.5 - fc) / nl)
        out[i] = (nr + 0.5 - fc) * dx
    end
    return out
end

"""
    tiered_sources(m1, m2; q_ref, D, provider, origin, rin::Dict{Int,Float64}) -> NestedSources
`rin[l]` for every level l of the hierarchy (the root's is the radius beyond which root cells are kept).
"""
function tiered_sources(m1, m2; q_ref, D::Real, provider, origin, rin::AbstractDict, verbose=false, smax::Real=Inf)
    L = m1.boxlength; order = m2 === nothing ? 1 : 2
    qr = Float64[q_ref[1], q_ref[2], q_ref[3]]
    nlev = length(m1.levels)
    Vs = Vector{Any}()
    qrel_l = Vector{Matrix{Float64}}(); V_l = Vector{Vector{Float64}}(); psi_l = Vector{Vector{Matrix{Float64}}}(); dlt_l = Vector{Vector{Float64}}(); cnt = Int[]
    levels = Int[]; ldx = Float64[]; lns = NTuple{3,Int}[]; lst = NTuple{3,Int}[]
    for (il, lev) in enumerate(m1.levels)
        l = lev.level; dx = L / 2.0^l
        dlt = haskey(lev.fields, :delta) ? ZLt.music_delta(lev, D) : nothing
        ld = (; level=l, dx, n=lev.n, start=Int64.(ZLt.music_true_start(m1, l)), shift=m1.shift, boxlength=L, delta=dlt, q_ref=Float64.(q_ref), D=Float64(D), order, first=il == 1)
        r = provider(ld)
        psi = Array{Float64,4}[r[1]]
        order >= 2 && push!(psi, r[2] === nothing ? error("provider returned no psi2") : r[2])
        push!(Vs, hcat(Float64.(r[3]), order >= 2 ? Float64.(r[4]) : zeros(3))[:, 1:order])
        st = Int64.(ZLt.music_true_start(m1, l)); n = lev.n
        # per-axis arrays of min-distance terms of the cell and of its parent
        ax = [_axis_rel(origin, a, qr[a], l, dx, st[a] .+ (0:n[a]-1)) for a in 1:3]
        hasparent = il > 1
        pax = hasparent ? [_axis_rel(origin, a, qr[a], l - 1, 2dx, (st[a] .+ (0:n[a]-1)) .>> 1) for a in 1:3] : nothing
        sm2 = Float64(smax)^2; rl2 = rin[l] isa Real ? Float64(rin[l])^2 : 0.0; rp2 = hasparent && rin[l-1] isa Real ? Float64(rin[l-1])^2 : 0.0
        cl(q, h) = (v = abs(q) - h; v > 0 ? v * v : 0.0)
        qrel = Float64[]; Vv = Float64[]; dd = Float64[]; ps = [Float64[] for _ in 1:order]
        idx = Tuple{Int,Int,Int}[]
        if rin[l] isa ZLt.TierRegion || (hasparent && rin[l-1] isa ZLt.TierRegion)      # ic-l29: mask-shaped tiers
            for e in ZLt.select_cells(l, rin, st, n, ax, pax, dx, hasparent, smax)
                q0 = e - 1; push!(idx, (q0 % n[1] + 1, (q0 ÷ n[1]) % n[2] + 1, q0 ÷ (n[1] * n[2]) + 1))
            end
        else
            for k in 1:n[3]
                ck = cl(ax[3][k], dx / 2); pk = hasparent ? cl(pax[3][k], dx) : 0.0
                for j in 1:n[2]
                    cj = cl(ax[2][j], dx / 2); pj = hasparent ? cl(pax[2][j], dx) : 0.0
                    for i in 1:n[1]
                        a2 = cl(ax[1][i], dx / 2) + cj + ck
                        a2 >= rl2 || continue
                        a2 < sm2 || continue
                        if hasparent
                            p2 = cl(pax[1][i], dx) + pj + pk
                            p2 >= rp2 && continue
                        end
                        push!(idx, (i, j, k))
                    end
                end
            end
        end
        ne = length(idx)
        qm = Matrix{Float64}(undef, 3, ne); Vl = fill(dx^3, ne); dl = dlt === nothing ? Float64[] : Vector{Float64}(undef, ne)
        pm = [Matrix{Float64}(undef, 3, ne) for _ in 1:order]
        for (e, (i, j, k)) in enumerate(idx)
            qm[1, e] = ax[1][i]; qm[2, e] = ax[2][j]; qm[3, e] = ax[3][k]
            dlt === nothing || (dl[e] = dlt[i, j, k])
            for o in 1:order, c in 1:3
                pm[o][c, e] = psi[o][i, j, k, c]
            end
        end
        push!(qrel_l, qm); push!(V_l, Vl); push!(psi_l, pm); push!(dlt_l, dl); push!(cnt, ne)
        push!(levels, l); push!(ldx, dx); push!(lns, Tuple(n)); push!(lst, ntuple(a -> mod(st[a], 2^l), 3))
        verbose && println("  tiered level ", l, ": patch ", n, " -> ", ne, " cells")
        GC.gc(false)
    end
    Vfin = Vs[end]
    for ip in 1:nlev, o in 1:order, c in 1:3
        d = Vs[ip][c, o] - Vfin[c, o]
        d == 0 || (psi_l[ip][o][c, :] .+= d)
    end
    N = sum(cnt); offs = cumsum(vcat(0, cnt[1:end-1]))
    li = UInt8[]; for (ip, c) in enumerate(cnt); append!(li, fill(UInt8(ip), c)); end
    qrel = hcat(qrel_l...); V = vcat(V_l...)
    psi = [hcat([p[o] for p in psi_l]...) for o in 1:order]
    hasd = (sum(length, dlt_l) == N)
    dlt = hasd ? vcat(dlt_l...) : Float64[]
    return ZLt.NestedSources(Float64(L), m1.levelmin, qr, order, levels, ldx, lns, lst, collect(offs), cnt, li, qrel, V, psi, Matrix{Float64}(Vfin), dlt)
end

"As `ZoomLPT.nested_sources_law` with the spherical tier selection."
function tiered_sources_law(m1, m2; q_ref, D, law, make_provider, origin, rin, verbose=false, smax=Inf)
    r = size(law.c, 1)
    comps = [tiered_sources(m1, nothing; q_ref, D, provider=make_provider(ZLt.lin_Bfun(law, i), 1), origin, rin, verbose=verbose && i == 1, smax) for i in 1:r]
    s0 = comps[1]
    for s in comps; (length(s) == length(s0) && s.qrel == s0.qrel) || error("component sources differ in geometry"); end
    psi = Matrix{Float64}[s.psi[1] for s in comps]
    bulk = hcat([s.bulk[:, 1] for s in comps]...)
    if m2 !== nothing
        s2 = tiered_sources(m1, m2; q_ref, D, provider=make_provider(nothing, 2), origin, rin, smax)
        length(s2) == length(s0) || error("2LPT source geometry differs")
        push!(psi, s2.psi[2]); bulk = hcat(bulk, s2.bulk[:, 2])
    end
    return ZLt.NestedSources(s0.L, s0.levelmin, s0.q_ref, size(bulk, 2), s0.levels, s0.level_dx, s0.level_n, s0.level_start, s0.level_offsets, s0.level_sizes, s0.li, s0.qrel, s0.V, psi, bulk, s0.delta)
end

"""
    tier_rin(lay, Rcov; lmax, levelmin, G, L, margin = 3.6) -> (Dict level => rin, Dict level => rout)

inner tiers (levels lmax .. lmax-J+1): the layout's shell boundaries, with the outermost tier extended to `Rcov` (zone S + taper + a cell: it must be covered by cells of spacing <= h_top);
coarser levels l: rout[l] = 0.7 G_l - margin dx_l, rin[l-1] = rout[l] (their shell is [rin[l], rout[l]) ), the root keeps everything beyond rin[root].
"""
function tier_rin(lay, Rcov; lmax::Int, levelmin::Int, G, L::Real, margin::Real=3.6, used_frac::Real=0.7)
    rin = Dict{Int,Float64}(); rout = Dict{Int,Float64}()
    J = lay.J
    for t in lay.tiers
        l = lmax - t.j; rin[l] = t.r_in; rout[l] = t.r_out
    end
    lout = lmax - (J - 1)
    rout[lout] = Rcov
    for l in lout-1:-1:levelmin
        rin[l] = rout[l+1]
        l == levelmin && continue
        rout[l] = used_frac * G[l-levelmin+1] - margin * L / 2.0^l
        rout[l] > rin[l] || error("tier_rin: level $l has no shell (rout $(rout[l]) <= rin $(rin[l])): pad too small")
    end
    return rin, rout
end
