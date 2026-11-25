# compare_ckpt_tol.jl A B -- CPU vs GPU two-fluid checkpoints: per-field max / rms relative difference (vs field rms) per level (blocks matched by origin), particles, counters
using Serialization, Statistics, Printf
a = deserialize(ARGS[1]); b = deserialize(ARGS[2])
println("loaded"); flush(stdout); println("levels ", length(a.levels), " vs ", length(b.levels), "; step ", a.extra.step, " vs ", b.extra.step, "; a ", a.extra.a, " vs ", b.extra.a)
function cmp(name, x, y)
    x = Float64.(x); y = Float64.(y); sc = sqrt(mean(abs2, x)); d = abs.(x .- y)
    @printf("  %-12s rms|x| %.3e  max|dx|/rms %.3e  rms|dx|/rms %.3e  %s\n", name, sc, maximum(d) / max(sc, 1e-300), sqrt(mean(abs2, d)) / max(sc, 1e-300), x == y ? "(identical)" : "")
end
for l in 1:min(length(a.levels), length(b.levels))
    A = a.levels[l]; B = b.levels[l]; ia = Dict(o => i for (i, o) in enumerate(A.origins)); ib = Dict(o => i for (i, o) in enumerate(B.origins))
    common = collect(intersect(keys(ia), keys(ib)))
    @printf("L%d blocks %d vs %d (common %d)\n", l - 1, length(ia), length(ib), length(common)); isempty(common) && continue
    for f in (:D, :S1, :S2, :S3, :Tau, :Ge, :phi)
        fa = getfield(A, f); fb = getfield(B, f); cmp(string(f), fa[:, [ia[o] for o in common]], fb[:, [ib[o] for o in common]])
    end
end
for k in keys(a.extra.rs.parts); x = a.extra.rs.parts[k]; y = b.extra.rs.parts[k]; size(x) == size(y) ? cmp("part." * string(k), x, y) : println("  part.$k size differs ", size(x), size(y)); end
