# Compare two ic_all.jl runs on the SAME noise dir: rel rms of the dumped psi_s (dc,db,Gc,Gb) and x, v per level over the box interior (and the covered-excluded leaf cells are NOT separated: all cells).
#   julia -t 8 cmp_runs.jl <noise dir (meta.txt)> <run A dir> <run B dir> [lmin_print=19]
using Mmap, Printf, Statistics
include(joinpath(@__DIR__, "ics_common.jl"))
meta = read_m2g_meta(ARGS[1]); A = ARGS[2]; B = ARGS[3]; l0 = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 19; NB = 4
levs = sort(collect(keys(meta.lev)))
function rr(fa, fb, pn)
    dims = (pn[3] + 2NB, pn[2] + 2NB, pn[1] + 2NB); a = open(io -> Mmap.mmap(io, Array{Float32,3}, dims), fa); b = open(io -> Mmap.mmap(io, Array{Float32,3}, dims), fb)
    nx = pn[1]; num = zeros(nx); den = zeros(nx); sm = zeros(nx); sa = zeros(nx)
    Threads.@threads for i in 1:nx
        n = 0.0; d = 0.0; s = 0.0; q = 0.0
        @inbounds for j in 1:pn[2], k in 1:pn[3]; x = Float64(a[k+NB, j+NB, i+NB]); y = Float64(b[k+NB, j+NB, i+NB]); n += (x - y)^2; d += x^2; s += x - y; q += x; end
        num[i] = n; den[i] = d; sm[i] = s; sa[i] = q
    end
    N = nx * pn[2] * pn[3]; md = sum(sm) / N; ma = sum(sa) / N
    return sqrt(sum(num) / sum(den)), sqrt(max(sum(num) / N - md^2, 0.0) / max(sum(den) / N - ma^2, eps()))      # raw rel rms, mean-removed (spread-normalised)
end
@printf("%-10s %s\n", "field", join([@sprintf("L%-9d", l) for l in l0:levs[end]], " "))
worst = Dict{String,Float64}()
for (kind, names, dirs) in (("psi", ["dc", "db", "Gc", "Gb"], ("psi", "psi")), ("xv", ["x", "v"], ("xv", "xv")))
    for nm in names, c in 0:2
        row = String[]; w = 0.0
        for l in l0:levs[end]
            f = (d) -> joinpath(d, kind == "psi" ? "psi" : "xv", @sprintf("%s_%d_L%02d.f32", nm, c, l))
            isfile(f(A)) && isfile(f(B)) || (push!(row, "   -    "); continue)
            raw, mr = rr(f(A), f(B), meta.lev[l].pn); w = max(w, raw); push!(row, @sprintf("%.2e", raw))
        end
        @printf("%-10s %s   (worst raw %.2e)\n", "$nm$c", join(row, "  "), w)
    end
end
