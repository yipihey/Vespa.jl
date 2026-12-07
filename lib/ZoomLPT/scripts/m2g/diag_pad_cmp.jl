# DIAGNOSTIC: per-stage, per-level comparison of two padding runs (outputs of diag_pad_stages.jl) on the common cells, with the error profile versus the distance to the SMALLER box's edge.
#   julia -t 32 --project=../p10 diag_pad_cmp.jl <noise meta dir A (ref, large padding)> <out dir A> <meta dir B> <out dir B> [lo=10] [hi=27] [mrg=16]
# stages: noise y0 y (TF interior, Float32), f (Poisson interior, Float32), u1 (Float64, 4 ghosts), gu1 = 4th-order d/dx(u1) (axis x = Julia dim 3), xA = x_0 of ic_all (xv dir) if present.
# per level: rel rms = rms(B-A)/rms(A) over common cells with distance d >= mrg to the edge of box B ("raw" and level-mean removed "c"), then the profile of rel rms (mean removed with the d>=mrg means) per distance bin.
using Printf, Mmap
function rmeta(d)
    lev = Dict{Int,NamedTuple}(); for ln in eachline(joinpath(d, "meta.txt")); t = split(ln); (isempty(t) || t[1] != "L") && continue
        v = parse.(Int, t[2:end]); lev[v[1]] = (; tfa=Tuple(v[5:7]), tfn=Tuple(v[8:10]), pa=Tuple(v[14:16]), pn=Tuple(v[17:19])); end; lev
end
mA, oA, mB, oB = ARGS[1:4]; lo = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 10; hi = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 27; mrg = length(ARGS) >= 7 ? parse(Int, ARGS[7]) : 16
LA = rmeta(mA); LB = rmeta(mB); BINS = [0, 4, 8, 16, 32, 64, 128, 1 << 30]
function mapa(path, T, dims) ; open(io -> Mmap.mmap(io, Array{T,3}, dims), path); end
# returns (accessor getA(i,j,k) over abs coords...) -- implemented by explicit index offsets
function stagearr(dir, st, l, L)
    n = st in ("noise", "y0", "y") ? L[l].tfn : L[l].pn; o = st in ("noise", "y0", "y") ? L[l].tfa : L[l].pa
    if st == "f"; return mapa(joinpath(dir, "stages", @sprintf("f_L%02d.f32", l)), Float32, (n[3], n[2], n[1])), o, 0
    elseif st == "u1" || st == "gu1"; return mapa(joinpath(dir, "stages", @sprintf("u1_L%02d.f64", l)), Float64, (n[3] + 8, n[2] + 8, n[1] + 8)), o, 4
    elseif st == "x"; return mapa(joinpath(dir, "icall", "xv", @sprintf("x_0_L%02d.f32", l)), Float32, (n[3] + 8, n[2] + 8, n[1] + 8)), o, 4
    else return mapa(joinpath(dir, "stages", @sprintf("%s_L%02d.f32", st, l)), Float32, (n[3], n[2], n[1])), o, 0 end
end
function cmp_stage(st, l)
    isfile(joinpath(oA, "stages", @sprintf("%s_L%02d.f%s", st == "gu1" ? "u1" : st, l, st in ("u1", "gu1") ? "64" : "32"))) || st == "x" || return nothing
    A, oa, ga = stagearr(oA, st, l, LA); B, ob, gb = stagearr(oB, st, l, LB)
    na = st in ("noise", "y0", "y") ? LA[l].tfn : LA[l].pn; nb = st in ("noise", "y0", "y") ? LB[l].tfn : LB[l].pn
    # Julia index (z,y,x) <-> MUSIC (x,y,z) abs: cell abs coordinate c (axis r) -> index c - o[r] + g + 1 along Julia dim 4-r
    # common range in abs coords restricted to d >= 0 inside box B (and inside A); work in B-local coordinates 0..nb-1
    rel = ntuple(r -> (x = mod(ob[r] - oa[r], 2^l); x >= 2^(l - 1) ? x - 2^l : x), 3)      # B local -> A local: a = b + rel
    lo_ = ntuple(r -> max(0, -rel[r]), 3); hi_ = ntuple(r -> min(nb[r], na[r] - rel[r]) - 1, 3)
    # child box of B in level-l local coordinates (ring mask): level l+1 box of B (needs meta of l+1)
    haskey(LB, l + 1) ? (cb = ntuple(r -> (LB[l+1].pa[r] ÷ 2 - ob[r], LB[l+1].pa[r] ÷ 2 - ob[r] + LB[l+1].pn[r] ÷ 2), 3)) : (cb = nothing)
    ds = st == "gu1" ? 2 : 0                                    # gradient stencil halo
    NBN = length(BINS) - 1; cnt = zeros(Int, NBN, Threads.maxthreadid()); sa = zeros(NBN, Threads.maxthreadid()); sb = copy(sa); saa = copy(sa); sbb = copy(sa); sab = copy(sa)
    val(M, g, o, i, j, k, scale) = (v = st == "gu1" ? (-M[k+g, j+g, i+g+2] + 8M[k+g, j+g, i+g+1] - 8M[k+g, j+g, i+g-1] + M[k+g, j+g, i+g-2]) / 12 : M[k+g, j+g, i+g]; Float64(v))
    # pass 1 accumulates sums per bin (ring cells only if requested), pass 2 not needed: use sums for mean-removed rms: var(d) = <d^2> - <d>^2 per bin; the level-mean removal uses the d >= mrg pooled sums
    for ring in (false,)
        Threads.@threads for i in max(lo_[1], ds):min(hi_[1], nb[1] - 1 - ds)
            t = Threads.threadid(); di = min(i, nb[1] - 1 - i)
            for j in lo_[2]:hi_[2]; dj = min(di, j, nb[2] - 1 - j)
                for k in lo_[3]:hi_[3]
                    d = min(dj, k, nb[3] - 1 - k)
                    if cb !== nothing && cb[1][1] <= i < cb[1][2] && cb[2][1] <= j < cb[2][2] && cb[3][1] <= k < cb[3][2]; continue; end      # ring only: cells NOT covered by the child level of B
                    a = val(A, ga, oa, i + rel[1] + 1, j + rel[2] + 1, k + rel[3] + 1, 1.0) * 1.0; b = val(B, gb, ob, i + 1, j + 1, k + 1, 1.0)
                    bi = 1; while bi < NBN && d >= BINS[bi+1]; bi += 1; end
                    cnt[bi, t] += 1; sa[bi, t] += a; sb[bi, t] += b; saa[bi, t] += a * a; sbb[bi, t] += b * b; sab[bi, t] += a * b
                end
            end
        end
    end
    c = vec(sum(cnt; dims=2)); S(x) = vec(sum(x; dims=2))
    return (; c, sa=S(sa), sb=S(sb), saa=S(saa), sbb=S(sbb), sab=S(sab))
end
function summarize(r)
    NBN = length(BINS) - 1; pool(x) = sum(x[BINS[1:NBN] .>= mrg])
    n = pool(r.c); n == 0 && return nothing
    ma = pool(r.sa) / n; mb = pool(r.sb) / n; va = pool(r.saa) - n * ma^2; dd = pool(r.sbb) - 2pool(r.sab) + pool(r.saa); md = mb - ma
    raw = sqrt(dd / pool(r.saa)); cc = sqrt(max(dd - n * md^2, 0) / va)
    prof = [r.c[b] == 0 ? NaN : sqrt(max((r.sbb[b] - 2r.sab[b] + r.saa[b]) - 2 * md * (r.sb[b] - r.sa[b]) + r.c[b] * md^2, 0) / va * n / r.c[b]) for b in 1:NBN]   # rms(d - <d>_pool) / rms(a - ma), per bin
    return (; n, raw, cc, prof)
end
@printf("A(ref)=%s\nB=%s  mrg=%d  ring cells only (not covered by B's child level)\n", oA, oB, mrg)
@printf("stage level  cells(d>=mrg)   rel_raw    rel_c  | profile by distance to B's edge [%s) : rel rms (mean removed)\n", join(BINS[1:end-1], ","))
for st in (length(ARGS) >= 8 ? split(ARGS[8], ",") : ["noise", "y0", "y", "f", "u1", "gu1", "x"]), l in lo:hi
    haskey(LA, l) && haskey(LB, l) || continue
    r = try cmp_stage(st, l) catch e; @printf("%-5s L%02d error %s\n", st, l, sprint(showerror, e)); nothing end
    r === nothing && continue; s = summarize(r); s === nothing && continue
    @printf("%-5s L%02d %11d  %.3e %.3e | %s\n", st, l, s.n, s.raw, s.cc, join([@sprintf("%.2e", p) for p in s.prof], " ")); flush(stdout)
end
