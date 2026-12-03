# R7: per-block map of the high-pass deficit of the cached production src_in vs the dense CPU chain level, using a discrete-Laplacian proxy (no FFT; works on shell-shaped tiers).
# usage: julia -t 8 --project=../p10 srcin_blockmap.jl <src_in.jls> <meta dir> <ddchain dir> <lt> [B=64]
using Serialization, Printf, Statistics, ZoomLPT
sfile, dn, ddir, lt = ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]); B = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 64
s = deserialize(sfile); il = findfirst(==(lt), s.levels); o = s.level_offsets[il]; n = s.level_sizes[il]; dx = s.level_dx[il]
ml = readlines(joinpath(dn, "meta.txt")); shift = [parse(Int, x) for x in split(strip(first(l for l in ml if startswith(l, "shift ")))[7:end])]
Lline = split(first(l for l in ml if startswith(l, "L $lt ")))                      # L level TFoff(3) TFabs(3) TFsize(3) PoissonOff(3) PoissonAbs(3) size(3)
org = parse.(Int, Lline[end-5:end-3]); dd = deserialize(joinpath(ddir, @sprintf("L%02d.jls", lt))); nd = size(dd.psi)[1:3]
ijk = floor.(Int, (s.q_ref .+ s.qrel[:, o+1:o+n]) ./ dx) .- (-shift .* 2^(lt - 9)) .+ 0       # placeholder replaced below
ijk = floor.(Int, (s.q_ref .+ s.qrel[:, o+1:o+n]) ./ dx) .+ shift .* 2^(lt - 9) .- org .+ 1   # index into the dense level array (x, y, z), 1-based
println("L$lt: ", n, " cells; dense array ", nd, "; index range ", extrema(ijk[1, :]), extrema(ijk[2, :]), extrema(ijk[3, :]))
mk() = fill(NaN32, nd...)
P = [mk() for _ in 1:3]; for e in 1:n; i, j, k = ijk[1, e], ijk[2, e], ijk[3, e]; (1 <= i <= nd[1] && 1 <= j <= nd[2] && 1 <= k <= nd[3]) || continue; for c in 1:3; P[c][i, j, k] = s.psi[1][c, o+e]; end; end
D = [Float32.(dd.psi[:, :, :, c]) for c in 1:3]
# global scale (production = scale * dense up to the mean), regression on valid cells
valid = .!isnan.(P[1]); sc = sum(Float64(P[1][i]) * Float64(D[1][i]) for i in findall(valid)[1:50:end]) / sum(Float64(D[1][i])^2 for i in findall(valid)[1:50:end]); @printf("regression scale %.4f\n", sc)
lap(A) = (L = fill(NaN32, size(A)); @views L[2:end-1, 2:end-1, 2:end-1] .= A[1:end-2, 2:end-1, 2:end-1] .+ A[3:end, 2:end-1, 2:end-1] .+ A[2:end-1, 1:end-2, 2:end-1] .+ A[2:end-1, 3:end, 2:end-1] .+ A[2:end-1, 2:end-1, 1:end-2] .+ A[2:end-1, 2:end-1, 3:end] .- 6 .* A[2:end-1, 2:end-1, 2:end-1]; L)
LP = lap.(P); LD = lap.(D)
# block table
keys = Dict{NTuple{3,Int},Vector{Int}}(); for e in 1:n; i, j, k = ijk[1, e], ijk[2, e], ijk[3, e]; (1 <= i <= nd[1] && 1 <= j <= nd[2] && 1 <= k <= nd[3]) || continue; push!(get!(keys, ((i - 1) ÷ B, (j - 1) ÷ B, (k - 1) ÷ B), Int[]), e); end
cen = nd ./ 2; rows = []
for (key, es) in keys
    sp = 0.0; sd = 0.0; m = 0
    for e in es; i, j, k = ijk[1, e], ijk[2, e], ijk[3, e]; a = LP[1][i, j, k]; b = LD[1][i, j, k]; (isnan(a) || isnan(b)) && continue; sp += (a / sc)^2; sd += Float64(b)^2; m += 1; end
    m < 200 && continue; ctr = (B .* (key .+ 0.5) .- cen); push!(rows, (key, m, sqrt(sp / sd), sqrt(sum(abs2, ctr)), (key[3] * 10000 + key[2] * 100 + key[1])))
end
sort!(rows; by=r -> r[5])      # processing order of the gather: blocks sorted by (z, y, x)
@printf("blocks with >= 200 interior cells: %d ; HP-proxy ratio (production/dense): median %.3f, min %.3f, max %.3f\n", length(rows), median(r[3] for r in rows), minimum(r[3] for r in rows), maximum(r[3] for r in rows))
println(" idx  block(x,y,z)   cells   ratio   dist-from-centre[cells]")
for (ix, r) in enumerate(rows); (ix <= 6 || ix % max(1, length(rows) ÷ 14) == 0 || ix > length(rows) - 3) && @printf("%4d  %s  %7d  %.3f  %6.1f\n", ix, string(r[1]), r[2], r[3], r[4]); end
x = [Float64(ix) for ix in 1:length(rows)]; y = [r[3] for r in rows]; d = [r[4] for r in rows]
@printf("corr(ratio, processing order) %.3f ; corr(ratio, distance from centre) %.3f\n", cor(x, y), cor(d, y))
for (lo_, hi_) in ((0, 100), (100, 150), (150, 200), (200, 400)); mm = [lo_ <= dd_ < hi_ for dd_ in d]; any(mm) && @printf("  distance %3d-%3d: %2d blocks, ratio median %.3f\n", lo_, hi_, count(mm), median(y[mm])); end
nq = length(rows) ÷ 4; for q in 1:4; rr = rows[(q-1)*nq+1:q*nq]; @printf("  order quartile %d: ratio median %.3f\n", q, median(r[3] for r in rr)); end
