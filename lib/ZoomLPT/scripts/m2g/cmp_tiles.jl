# usage: cmp_tiles.jl <xv dir A (reference)> <xv dir B> : per-file relative rms difference of the x/v level dumps (.tiles tile format and dense .f32).
# raw = rms(diff)/rms(A); mr/spread = rms(diff - mean(diff)) / rms(A - mean(A))  (the frame constant is removed by ics_write).  Prints the worst per kind (x, v).
using Printf, Mmap
function readcells(path)
    if endswith(path, ".tiles")
        io = open(path); h = Vector{Int64}(undef, 8); read!(io, h); B, ni = Int(h[2]), Int(h[3]); skip(io, 4 * 3 * ni); off = position(io); close(io)
        return Mmap.mmap(path, Vector{Float32}, B^3 * ni, off)
    else
        return Mmap.mmap(path, Vector{Float32})
    end
end
function st(a, b)
    n = 0; sd = 0.0; sa = 0.0; md = 0.0; ma = 0.0
    @inbounds for i in eachindex(a)
        x = Float64(a[i]); y = Float64(b[i])
        (isfinite(x) && isfinite(y)) || continue
        n += 1; d = y - x; sd += d * d; sa += x * x; md += d; ma += x
    end
    md /= n; ma /= n
    sdm = 0.0; sam = 0.0
    @inbounds for i in eachindex(a)
        x = Float64(a[i]); y = Float64(b[i]); (isfinite(x) && isfinite(y)) || continue
        sdm += ((y - x) - md)^2; sam += (x - ma)^2
    end
    return sqrt(sd / sa), sqrt(sdm / sam), n
end
A, Bd = ARGS[1:2]; worst = Dict("x" => (0.0, 0.0), "v" => (0.0, 0.0))
for f in sort(readdir(A))
    (endswith(f, ".tiles") || endswith(f, ".f32")) || continue
    isfile(joinpath(Bd, f)) || (println("missing ", f); continue)
    a = readcells(joinpath(A, f)); b = readcells(joinpath(Bd, f))
    length(a) == length(b) || (println("size mismatch ", f); continue)
    raw, mr, n = st(a, b); k = startswith(f, "x") ? "x" : "v"
    worst[k] = (max(worst[k][1], raw), max(worst[k][2], mr))
    get(ENV, "CMP_VERBOSE", "0") == "1" && @printf("%-22s n %11d raw %.3e  mean-removed/spread %.3e\n", f, n, raw, mr)
end
for k in ("x", "v"); @printf("WORST %s: raw/rms %.3e  mean-removed/spread %.3e\n", k, worst[k]...); end
