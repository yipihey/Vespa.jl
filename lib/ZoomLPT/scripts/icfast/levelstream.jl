# ic-l29 Task B: the level-streamed driver of the sources of ONE field (see src/levelstream.jl for the store).  Same chains, same per-level inputs, same order as
# `tiered_sources_multi` (single field): per level the chain providers are called one after the other and each gathered block is written to the store and freed.
#   levelstream_sources(m1, geo; q_ref, D, law, make_provider, path, rmax, delta_fn)  -> path
# `delta_fn(il, D)` (optional) supplies the level's delta/D (e.g. straight from the device convolution); default: the level's MusicFields delta.
@inline _ls_cell(g, e) = (q = g.sel[e] - 1; (q % g.n[1] + 1, (q ÷ g.n[1]) % g.n[2] + 1, q ÷ (g.n[1] * g.n[2]) + 1))
"cell-centre offsets (3 x length(cols)) of the selected cells `cols` of a tiered_geometry level"
function ls_qcols(g, cols)
    out = Matrix{Float64}(undef, 3, length(cols))
    for (a, e) in enumerate(cols); i, j, k = _ls_cell(g, e); out[1, a] = g.ax[1][i]; out[2, a] = g.ax[2][j]; out[3, a] = g.ax[3][k]; end
    return out
end
"indices of the selected cells with |qrel| < rmax, increasing (threaded over blocks, order preserved)"
function ls_keep(g, rmax::Real)
    ne = length(g.sel); r2 = Float64(rmax)^2; nt = Threads.nthreads(); ch = cld(ne, nt); parts = [Int[] for _ in 1:nt]
    Threads.@threads for t in 1:nt
        for e in (t-1)*ch+1:min(ne, t * ch)
            i, j, k = _ls_cell(g, e); g.ax[1][i]^2 + g.ax[2][j]^2 + g.ax[3][k]^2 < r2 && push!(parts[t], e)
        end
    end
    return reduce(vcat, parts)
end
function levelstream_sources(m1, geo; q_ref, D::Real, law, make_provider, path::AbstractString, rmax::Real=Inf, delta_fn=nothing, offload::Bool=true, offload_cells::Int=typemax(Int),
                             unity_tol=1e-12, verbose=false, tm=nothing)
    r = size(law.c, 1); nlev = length(m1.levels); L = m1.boxlength
    Bs = [ZLf.lin_Bfun(law, i) for i in 1:r]; unity = [is_unity(B; tol=unity_tol) for B in Bs]; comps = [i for i in 1:r if !unity[i]]
    chains = vcat([(2, 0, make_provider(nothing, 2))], [(1, i, make_provider(Bs[i], 1)) for i in comps])
    w = ZLf.levelstream_begin(path; L, levelmin=m1.levelmin, q_ref, nlev, unity, rmax, D); big = false; t0 = time(); nstored = 0
    for il in 1:nlev
        lev = m1.levels[il]; g = geo[il]; g.level == lev.level || error("geometry/level mismatch"); last = il == nlev
        big = big || prod(lev.n) >= offload_cells
        dlt = delta_fn === nothing ? (haskey(lev.fields, :delta) ? _tdelta(lev, D) : nothing) : delta_fn(il, D)
        ld0 = (; level=g.level, dx=g.dx, n=lev.n, start=g.start, shift=m1.shift, boxlength=L, delta=dlt, q_ref=Float64.(q_ref), D=Float64(D), first=il == 1, sel=g.sel)
        ne = length(g.sel); keep = isinf(rmax) ? nothing : ls_keep(g, rmax)
        nstored += ZLf.levelstream_level!(w, il; level=g.level, dx=g.dx, n=lev.n, start=g.start, ne, qrel=cols -> ls_qcols(g, cols), keep)
        for (jc, (o, ci, p)) in enumerate(chains)
            if (last || big) && offload; for (jj, ch) in enumerate(chains); jj == jc || ch[3](:offload); end; p(:reload); end
            res = p(merge(ld0, (; order=o)))
            Vs = hcat(Float64.(res[3]), o >= 2 ? Float64.(res[4]) : zeros(3))[:, 1:o]
            for k in 1:o
                A = k == 1 ? res[1] : res[2]; size(A) == (3, ne) || error("levelstream_sources: the provider must gather (ld.sel)")
                ZLf.levelstream_slot!(w, g.level, jc == 1 ? (k == 1 ? "o2p1" : "o2p2") : "c$(ci)", A, Vs; keep)
            end
            res = nothing
        end
        dlt = nothing; GC.gc(false); _trim()
        verbose && (println("  levelstream L", g.level, ": patch ", lev.n, " -> ", ne, " cells, stored ", isinf(rmax) ? ne : length(keep), " (", round(time() - t0; digits=1), " s)"); flush(stdout))
    end
    ZLf.levelstream_close!(w); tm === nothing || (tm["levelstream"] = time() - t0)
    return path
end
