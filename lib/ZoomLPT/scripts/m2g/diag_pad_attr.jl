# DIAGNOSTIC: attribute the padding difference of u1 (and d/dx u1) to (i) the f difference and (ii) the composite-grid geometry.
#   T = u_B - crop(u_A) (total, from the two full runs), U = MG response of B's geometry to f_B - crop(f_A) (diag_pad_fdiff.jl), G = T - U (geometry; solver BC / refined-area extent)
#   julia -t 32 --project=../p10 diag_pad_attr.jl <meta A> <out A> <meta B> <out B> <fdiff out dir> [lo=10] [hi=27] [mrg=16]
# per level and quantity (u1, du1/dx = 4th-order central) on ring cells (not covered by B's child level) with distance d >= mrg to B's edge, level means removed:
#   relT = rms(T)/rms(u_B), rU = rms(U)/rms(T), rG = rms(G)/rms(T), c = <T,U>/<T,T>;  bins by distance to B's edge for rms(T)/rms(u_B) and rms(G)/rms(T)
using Printf, Mmap
function rmeta(d)
    lev = Dict{Int,NamedTuple}(); for ln in eachline(joinpath(d, "meta.txt")); t = split(ln); (isempty(t) || t[1] != "L") && continue
        v = parse.(Int, t[2:end]); lev[v[1]] = (; pa=Tuple(v[14:16]), pn=Tuple(v[17:19])); end; lev
end
mA, oA, mB, oB, oD = ARGS[1:5]; lo = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 10; hi = length(ARGS) >= 7 ? parse(Int, ARGS[7]) : 27; mrg = length(ARGS) >= 8 ? parse(Int, ARGS[8]) : 16
CROP = get(ENV, "DIAG_CROP", "0") == "1"      # fdiff dir holds u_C (B geometry, f = crop(f_A)): U = u_B - u_C (f effect), G = u_C - crop(u_A) (geometry)
LA = rmeta(mA); LB = rmeta(mB); BINS = [0, 16, 32, 64, 128, 1 << 30]; NB = length(BINS) - 1
mp(dir, l, n) = open(io -> Mmap.mmap(io, Array{Float64,3}, (n[3] + 8, n[2] + 8, n[1] + 8)), joinpath(dir, "stages", @sprintf("u1_L%02d.f64", l)))
@printf("A(ref)=%s  B=%s  fdiff=%s\nq     level      cells |  relT=rms(T)/rms(uB)   rU=|U|/|T|  rG=|G|/|T|  c=<T,U>/<T,T> | by d [16,32) [32,64) [64,128) [128,): relT ; rG\n", oA, oB, oD)
for l in lo:hi, q in ("u", "dx")
    haskey(LA, l) && haskey(LB, l) || continue
    na = LA[l].pn; nb = LB[l].pn; oa = LA[l].pa; ob = LB[l].pa
    A = mp(oA, l, na); B = mp(oB, l, nb); D = mp(oD, l, nb)
    rel = ntuple(r -> (x = mod(ob[r] - oa[r], 2^l); x >= 2^(l - 1) ? x - 2^l : x), 3)
    ds = q == "dx" ? 2 : 0; g = 4
    cb = haskey(LB, l + 1) ? ntuple(r -> (LB[l+1].pa[r] ÷ 2 - ob[r], LB[l+1].pa[r] ÷ 2 - ob[r] + LB[l+1].pn[r] ÷ 2), 3) : nothing
    val(M, i, j, k) = q == "dx" ? (-M[k+g, j+g, i+g+2] + 8M[k+g, j+g, i+g+1] - 8M[k+g, j+g, i+g-1] + M[k+g, j+g, i+g-2]) / 12 : M[k+g, j+g, i+g]
    nt = Threads.maxthreadid(); S = zeros(NB, 8, nt)       # per bin: n, sT, sU, sTT, sUU, sTU, sB, sBB
    Threads.@threads for i in max(0, ds):min(nb[1] - 1, nb[1] - 1 - ds)
        t = Threads.threadid(); di = min(i, nb[1] - 1 - i)
        for j in 0:nb[2]-1; dj = min(di, j, nb[2] - 1 - j)
            for k in 0:nb[3]-1
                d = min(dj, k, nb[3] - 1 - k); d < mrg && continue
                (cb !== nothing && cb[1][1] <= i < cb[1][2] && cb[2][1] <= j < cb[2][2] && cb[3][1] <= k < cb[3][2]) && continue
                (i + rel[1] - ds < 0 || i + rel[1] + ds >= na[1]) && continue
                b = val(B, i + 1, j + 1, k + 1); a = val(A, i + rel[1] + 1, j + rel[2] + 1, k + rel[3] + 1); u = val(D, i + 1, j + 1, k + 1); CROP && (u = b - u); T = b - a
                bi = 1; while bi < NB && d >= BINS[bi+1]; bi += 1; end
                s = view(S, bi, :, t); s[1] += 1; s[2] += T; s[3] += u; s[4] += T * T; s[5] += u * u; s[6] += T * u; s[7] += b; s[8] += b * b
            end
        end
    end
    P = dropdims(sum(S; dims=3); dims=3)
    function stats(r)       # r = rows (bins) pooled
        n = sum(P[r, 1]); n == 0 && return nothing; sT, sU, sTT, sUU, sTU, sB, sBB = (sum(P[r, c]) for c in 2:8)
        vT = sTT - sT^2 / n; vU = sUU - sU^2 / n; cTU = sTU - sT * sU / n; vB = sBB - sB^2 / n; vG = vT - 2cTU + vU
        (n, sqrt(vT / vB), sqrt(vU / vT), sqrt(max(vG, 0) / vT), cTU / vT)
    end
    r = stats(1:NB); r === nothing && continue
    @printf("%-3s L%02d %10d | %.3e  %.3f  %.3f  %.3f |", q, l, r[1], r[2], r[3], r[4], r[5])
    for b in 2:NB; rb = stats(b:b); rb === nothing ? @printf(" NaN") : @printf(" %.2e;%.2f", rb[2], rb[4]); end
    println(); flush(stdout)
end
