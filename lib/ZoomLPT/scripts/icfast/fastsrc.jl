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
