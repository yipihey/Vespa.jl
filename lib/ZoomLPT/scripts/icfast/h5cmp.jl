# IC-fast 3: compare two HDF5 files dataset by dataset: bit-identical, or the max |a - b| / max |a| (relative to the dataset's scale)
#   julia --project=lib/ZoomLPT/scripts/p10 h5cmp.jl a.h5 b.h5
using HDF5, Printf
function walk(g, pre, out)
    for k in keys(g)
        o = g[k]; p = pre * "/" * k
        o isa HDF5.Group ? walk(o, p, out) : push!(out, p)
    end
    out
end
a = h5open(ARGS[1]); b = h5open(ARGS[2])
ds = walk(a, "", String[]); nid = 0
for p in ds
    haskey(b, p[2:end]) || (println(rpad(p, 40), " MISSING in b"); continue)
    x = read(a[p[2:end]]); y = read(b[p[2:end]])
    if x == y || (x isa AbstractArray && eltype(x) <: AbstractFloat && size(x) == size(y) && isequal(x, y))
        global nid += 1; println(rpad(p, 40), " bit-identical ", x isa AbstractArray ? size(x) : "")
    elseif x isa AbstractArray && eltype(x) <: Number && size(x) == size(y)
        d = maximum(abs.(Float64.(x) .- Float64.(y))); s = maximum(abs.(Float64.(x)))
        println(rpad(p, 40), @sprintf(" rel %.3e (abs %.3e, scale %.3e)", d / max(s, 1e-300), d, s), " ", size(x))
    else
        println(rpad(p, 40), " differs ", typeof(x), " ", x isa AbstractArray ? size(x) : x, " vs ", y isa AbstractArray ? size(y) : y)
    end
end
println("bit-identical: $nid / $(length(ds))")
