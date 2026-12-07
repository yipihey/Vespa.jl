using ZoomLPT, Serialization, Printf; const SPc = ZoomLPT.Species
A = deserialize(ARGS[1]); B = deserialize(ARGS[2]); l = parse(Int, ARGS[3])
a = A.levels[l]; b = B.levels[l]; dx = a.dx; offs = ntuple(d -> round(Int, (a.first[d] - b.first[d]) / dx), 3)
println("ours n ", a.n, " ref n ", b.n, " offs ", offs, " types ", typeof(a.rb), " ", typeof(b.rb))
dense(x) = x isa SPc.BlockArr ? Array(x) : x
ra = dense(a.rb); rb_ = dense(b.rb); println(size(ra), size(rb_))
nO = 0; nR = 0; dist = Dict{Int,Int}(); bnd = zeros(Int, 3, 2); ex = Tuple[]
na = size(ra); nb = size(rb_)
for k in 1:na[3], j in 1:na[2], i in 1:na[1]
    I = (i + offs[1], j + offs[2], k + offs[3]); all(d -> 1 <= I[d] <= nb[d], 1:3) || continue
    x = ra[i, j, k]; y = rb_[I...]
    if isfinite(x) != isfinite(y)
        isfinite(x) ? (global nR += 1) : (global nO += 1)
        d = minimum(min(c - 1, na[d] - c) for (d, c) in enumerate((i, j, k))); dist[d] = get(dist, d, 0) + 1
        for (d, c) in enumerate((i, j, k)); c <= 2 && (bnd[d, 1] += 1); c > na[d] - 2 && (bnd[d, 2] += 1); end
    end
end
println("NaN only in ours: ", nO, "  NaN only in ref: ", nR); println("min dist-to-edge histogram (cells from our crop edge): ", sort(collect(dist))); println("near lo/hi face counts per axis: ", bnd)
println("ours: total NaN ", count(isnan, ra), " of ", length(ra), " ; ref total NaN ", count(isnan, rb_), " of ", length(rb_))
