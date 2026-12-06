# m2g -> deep-zoom ICs: shared helpers (meta.txt of the noise dump, dense layout reader, per-level cell geometry).
using HDF5, Printf
struct M2GLevel; l::Int; pn::NTuple{3,Int}; poff_abs::NTuple{3,Int}; end
function read_m2g_meta(dumpdir)
    lev = Dict{Int,M2GLevel}(); shift = (0, 0, 0); lmin = 0; L = 0.0
    for ln in eachline(joinpath(dumpdir, "meta.txt"))
        t = split(ln); isempty(t) && continue
        t[1] == "shift" && (shift = Tuple(parse.(Int, t[2:4])))
        t[1] == "levelmin" && (lmin = parse(Int, t[2]))
        t[1] == "boxlength" && (L = parse(Float64, t[2]))
        if t[1] == "L"; v = parse.(Int, t[2:end]); lev[v[1]] = M2GLevel(v[1], Tuple(v[17:19]), Tuple(v[14:16]), ); end
    end
    return (; lev, shift, lmin, L)
end
"true-frame lattice start (mod 2^l) of the Poisson interior of level l (musicfields.jl music_true_start)"
true_start(meta, l) = ntuple(a -> mod(meta.lev[l].poff_abs[a] - meta.shift[a] * 2^(l - meta.lmin), 2^l), 3)
"dense layout (deepzoom-ics/2): per particle level, absolute true-frame cell index tt (mod 2^level) per axis"
function dense_cells(ip)
    h5open(ip, "r") do h
        a = attributes(h); lev = read(h["level"]); qidx = Int.(read(h["qidx"])); fc = read(h["level_fc"]); levs = Int.(read(a["levels"]))
        ql = Int(read(a["q_ref_level"])); idx2 = parse.(Int128, split(read(a["q_ref_idx2"]), ',')); L = Float64(read(a["boxlength"]))
        N = length(lev); tt = Matrix{Int}(undef, 3, N)
        pos = Dict(l => i for (i, l) in enumerate(levs))
        Ic = Dict{Int,NTuple{3,Int}}()
        for l in levs
            k = ql - l; nl = Int128(2)^l
            Ic[l] = ntuple(ax -> k >= 0 ? Int(mod(fldmod(idx2[ax], Int128(2)^(k + 1))[1], nl)) : Int(mod(idx2[ax] * Int128(2)^(-k - 1), nl)), 3)
        end
        Threads.@threads for e in 1:N
            l = Int(lev[e]); c = Ic[l]; nl = 2^l
            for ax in 1:3; tt[ax, e] = mod(c[ax] + qidx[ax, e], nl); end
        end
        return (; lev=Int.(lev), tt, levs, L, ql, idx2, N)
    end
end
