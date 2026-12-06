# Step 1 (after the port): coverage margin of the dense deep-zoom tier cells inside MUSIC's Poisson level boxes (meta.txt of noise_only dumps), per level and the minimum.
# The tier bounding boxes are computed ONCE (unwrapped about the first cell of each level) and checked against any number of meta dirs.
#   julia -t 8 --project=lib/ZoomLPT/scripts/p10 ics_cover.jl <dense run dir (ics.h5)> <required margin> <noise dir 1> [<noise dir 2> ...]
using HDF5, Printf
include(joinpath(@__DIR__, "ics_common.jl"))
dense = ARGS[1]; need = parse(Int, ARGS[2]); dirs = ARGS[3:end]
d = dense_cells(joinpath(dense, "ics.h5")); lmax = d.levs[end]
bb = Dict{Int,Any}()
for l in d.levs
    lo_ = findfirst(==(l), d.lev); hi_ = findlast(==(l), d.lev); nl = 2^l; c = d.tt[:, lo_]
    lo = fill(typemax(Int), 3); hi = fill(typemin(Int), 3)
    for e in lo_:hi_, a in 1:3
        r = mod(d.tt[a, e] - c[a] + nl ÷ 2, nl) - nl ÷ 2; lo[a] = min(lo[a], r); hi[a] = max(hi[a], r)
    end
    bb[l] = (; c, lo, hi, n=hi_ - lo_ + 1)
end
for l in (d.levs[end], d.levs[end] - 1, d.levs[end] - 3)
    b = bb[l]; nl = 2^l
    @printf("ABS tier bbox L%d (cell index mod 2^%d, absolute true frame): lo %s hi %s  (ref_center*2^L = %s, extent cells %s)\n", l, l, string(mod.(b.c .+ b.lo, nl)), string(mod.(b.c .+ b.hi, nl)),
            string(round.((mod.(b.c .+ b.lo, nl) .+ mod.(b.c .+ b.hi, nl) .+ 1) ./ 2; digits=1)), string(b.hi .- b.lo .+ 1))
end
for nd in dirs
    meta = read_m2g_meta(nd); minm = typemax(Int); s = ""
    for l in sort(d.levs; rev=true)
        st = true_start(meta, l); pn = meta.lev[l].pn; nl = 2^l; b = bb[l]
        bl = [mod(st[a] - b.c[a] + nl ÷ 2, nl) - nl ÷ 2 for a in 1:3]      # box lo in the same unwrapped frame
        mlo = [b.lo[a] - bl[a] for a in 1:3]; mhi = [bl[a] + pn[a] - 1 - b.hi[a] for a in 1:3]; ml = min(minimum(mlo), minimum(mhi)); minm = min(minm, ml)
        s *= @sprintf("  L%d box %s margin %d", l, string(pn[1]), ml)
    end
    @printf("%s: MIN MARGIN %d (required %d) %s |%s\n", nd, minm, need, minm >= need ? "OK" : "FAIL", s)
end
