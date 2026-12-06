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

"number of consecutive finer MUSIC Poisson boxes (l+1, l+2, ..) that cover each particle cell completely (all 2^j x 2^j x 2^j descendants inside the box interior); 0 = uncovered"
function cover_depth(meta, d)
    N = d.N; lmax = d.levs[end]; depth = zeros(Int8, N)
    Threads.@threads for e in 1:N
        l = d.lev[e]; m = 0
        for j in 1:(lmax - l)
            lj = l + j; haskey(meta.lev, lj) || break; st = true_start(meta, lj); pn = meta.lev[lj].pn; nlj = 2^lj; s = 2^j; ok = true
            for a in 1:3
                r = mod(s * d.tt[a, e] - st[a], nlj); r >= nlj ÷ 2 && (r -= nlj)
                (r >= 0 && r + s <= pn[a]) || (ok = false; break)
            end
            ok || break; m = j
        end
        depth[e] = m
    end
    return depth
end

using Mmap
"""
    gather_xv(meta, d, xvDir; cmode="fine") -> (X, V)   (3 x N Float64, box units)

x, v of every particle cell of the dense layout `d` from a run's per-level dumps (x_c_Lxx.f32 / v_c_Lxx.f32); covered cells = 8-mean of the finest covering level (cmode "fine", as ics_write.jl), "mg" = the dump as is.
"""
function gather_xv(meta, d, xvDir; cmode="fine", NB=4)
    N = d.N; X = zeros(3, N); V = zeros(3, N); ranges = Dict(l => findfirst(==(l), d.lev):findlast(==(l), d.lev) for l in d.levs)
    for c in 0:2, (nm, dst) in (("x", X), ("v", V))
        prev = nothing
        for l in sort(d.levs; rev=true)
            st = true_start(meta, l); pn = meta.lev[l].pn; nl = 2^l; r = ranges[l]; dims = (pn[3] + 2NB, pn[2] + 2NB, pn[1] + 2NB)
            A = open(io -> Mmap.mmap(io, Array{Float32,3}, dims), joinpath(xvDir, @sprintf("%s_%d_L%02d.f32", nm, c, l)))
            if cmode == "fine" && prev !== nothing && l <= d.levs[end] - 2
                B = Array{Float32,3}(undef, dims); copyto!(B, A); pv, pst, ppn, pl = prev; n1 = 2^pl; hn = n1 ÷ 2
                Threads.@threads for i in 0:pn[1]-1
                    ri = mod(2 * mod(st[1] + i, nl) - pst[1], n1); ri >= hn && (ri -= n1); (ri >= 0 && ri + 1 < ppn[1]) || continue
                    for j in 0:pn[2]-1
                        rj = mod(2 * mod(st[2] + j, nl) - pst[2], n1); rj >= hn && (rj -= n1); (rj >= 0 && rj + 1 < ppn[2]) || continue
                        for k in 0:pn[3]-1
                            rk = mod(2 * mod(st[3] + k, nl) - pst[3], n1); rk >= hn && (rk -= n1); (rk >= 0 && rk + 1 < ppn[3]) || continue
                            a = 0.0
                            for dk in 0:1, dj in 0:1, di in 0:1; a += pv[rk+dk+1+NB, rj+dj+1+NB, ri+di+1+NB]; end
                            @inbounds B[k+1+NB, j+1+NB, i+1+NB] = Float32(a / 8)
                        end
                    end
                end
                A = B
            end
            Threads.@threads for e in r
                i = mod(d.tt[1, e] - st[1], nl); j = mod(d.tt[2, e] - st[2], nl); k = mod(d.tt[3, e] - st[3], nl)
                @inbounds dst[c+1, e] = A[k+1+NB, j+1+NB, i+1+NB]
            end
            prev = (A, st, pn, l)
        end
    end
    return X, V
end
