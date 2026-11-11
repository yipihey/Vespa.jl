# T3 verdict tables from WJ/analysis/results.csv, contamination.csv -> WJ/analysis/summary.md  (plain Julia, no packages)
using Printf, Statistics
include(joinpath(@__DIR__, "common.jl"))
const ADIR = joinpath(WJ, "analysis")
lines = readlines(joinpath(ADIR, "results.csv"))[2:end]
R = Dict{Tuple{String,String,Float64},Dict{String,Float64}}()      # (model, target, z) -> C -> value
cols = ["C1_h", "C2", "C3diag", "C4_h", "C5_h", "C6"]
for ln in lines
    f = split(ln, ','); R[(f[1], f[2], parse(Float64, f[3]))] = Dict(cols[i] => parse(Float64, f[3+i]) for i in 1:6)
end
thr = Dict("C1_h" => [0.1, 0.1, 0.25], "C2" => [0.01, 0.01, 0.03], "C4_h" => [0.1, 0.1, 0.5], "C5_h" => [0.1, 0.1, 0.1], "C6" => [0.02, 0.02, 0.02])
zs = [1.0, 0.5, 0.0]; models = ["floor", "lpt", "conv-merge", "conv-music"]
med(m, c, z) = median([R[(m, h, z)][c] for h in HALOS if haskey(R, (m, h, z))])
io = IOBuffer()
println(io, "| criterion | z | thr | floor | LPT B=15 | conv-merge | conv-MUSIC | LPT <= 1.5 x merge | LPT <= 0.25 thr | T3 (LPT) | LPT vs thr | merge vs thr | MUSIC vs thr |")
println(io, "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
allpass = true; allthr = Dict("lpt" => true, "conv-merge" => true, "conv-music" => true, "floor" => true)
for c in ["C1_h", "C2", "C4_h", "C5_h", "C6"], (iz, z) in enumerate(zs)
    t = thr[c][iz]; v = Dict(m => med(m, c, z) for m in models)
    p1 = v["lpt"] <= 1.5 * v["conv-merge"]; p2 = v["lpt"] <= 0.25 * t; pass = p1 || p2
    global allpass &= pass
    for m in models[2:end]; v[m] <= t || (allthr[m] = false); end
    v["floor"] <= t || (allthr["floor"] = false)
    @printf io "| %s | %.1f | %g | %.3g | %.3g | %.3g | %.3g | %s | %s | %s | %s | %s | %s |\n" c z t v["floor"] v["lpt"] v["conv-merge"] v["conv-music"] p1 p2 pass ifelse(v["lpt"] <= t, "ok", "FAIL") ifelse(v["conv-merge"] <= t, "ok", "FAIL") ifelse(v["conv-music"] <= t, "ok", "FAIL")
end
println(io, "\n**T3 pass criterion (LPT vs conv-merge, all 15 (C,z) cells): ", allpass ? "PASS" : "FAIL", "**")
println(io, "\nAll medians within the frozen T2a thresholds: ", join(["$m=$(allthr[m])" for m in models], ", "))
println(io, "\n### Per-halo values (C1_h, C2, C4_h, C5_h, C6; C3diag [h,8h] last)\n")
println(io, "| model | halo | z | C1_h | C2 | C4_h | C5_h | C6 | C3diag |\n|---|---|---|---|---|---|---|---|---|")
for m in models, h in HALOS, z in zs
    haskey(R, (m, h, z)) || continue
    r = R[(m, h, z)]
    @printf io "| %s | %s | %.1f | %.3g | %.3g | %.3g | %.3g | %.3g | %.3g |\n" m h z r["C1_h"] r["C2"] r["C4_h"] r["C5_h"] r["C6"] r["C3diag"]
end
println(io, "\n### Contamination (heavy = non-level-8 particles; centre = parent target centre at that z)\n")
println(io, "| model | halo | z | sphere | radius | N(all) | N(heavy) | N(L7) | N(L6) | heavy mass fraction | nearest heavy [Mpc/h] |\n|---|---|---|---|---|---|---|---|---|---|---|")
for ln in readlines(joinpath(ADIR, "contamination.csv"))[2:end]
    f = split(ln, ','); (f[4] == "R_N" && f[3] != "0.0") && continue
    @printf io "| %s | %s | %s | %s | %.2f | %s | %s | %s | %s | %.3g | %.2f |\n" f[1] f[2] f[3] f[4] parse(Float64, f[5]) f[6] f[7] f[8] f[9] parse(Float64, f[10]) parse(Float64, f[11])
end
write(joinpath(ADIR, "summary.md"), String(take!(io)))
println(read(joinpath(ADIR, "summary.md"), String))
