# WP-M: pre-fix vs post-fix T2a verdicts (B = 10, 15; medians over halo01-10) and T3 criterion.  Plain Julia.
#   julia --project=lib/ZoomLPT/scripts/gpu_gen compare_fix.jl  ->  WM/analysis/fix_summary.md
using Printf, Statistics, DelimitedFiles
const WI = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpI"; const WJ = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpJ"; const WM = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpM"
function readcsv(path)
    d, hd = readdlm(path, ','; header = true)
    return [Dict(String(hd[j]) => d[i, j] for j in eachindex(hd)) for i in axes(d, 1)]
end
H(n) = [@sprintf("halo%02d", i) for i in 1:n]
pre = [r for r in readcsv(joinpath(WI, "analysis_b15", "results.csv")) if r["set"] == "frozen"]
post = readcsv(joinpath(WM, "analysis", "results.csv"))
thr(c, z) = c == "C1_h" ? (z > 0 ? 0.1 : 0.25) : c == "C2" ? (z > 0 ? 0.01 : 0.03) : c == "C4_h" ? (z > 0 ? 0.1 : 0.5) : c == "C5_h" ? 0.1 : c == "C6_vs_allparent" ? 0.02 : NaN
med(v) = (v = filter(isfinite, Float64.(v)); isempty(v) ? NaN : median(v))
fmt(x) = isfinite(x) ? @sprintf("%.3g", x) : "n/a"
sel(R, model, B, z, tg) = [r for r in R if r["model"] == model && r["B"] == B && r["z"] == z && r["target"] in tg]
vd(x, t) = !isfinite(t) ? "-" : x <= t ? "PASS" : "FAIL"
CR = ["C1_h", "C2", "C4_h", "C5_h", "C6_vs_allparent", "C6_vs_parentN"]
io = IOBuffer()
verd = Dict{Float64,Tuple{Bool,Bool}}()
for B in (10.0, 15.0)
    println(io, "## T2a, B = $(Int(B)), median over halo01-10, PRE-fix (WI) vs POST-fix (WM) LPT; oracle is PRE-fix (not rerun)\n")
    println(io, "| crit | z | thr | LPT pre | LPT post | oracle (pre-fix) | pre verdict | post verdict |\n|---|---|---|---|---|---|---|---|")
    okpre = true; okpost = true
    for c in CR, z in (1.0, 0.5, 0.0)
        t = thr(c, z); a = med([r[c] for r in sel(pre, "lpt", B, z, H(10))]); b = med([r[c] for r in sel(post, "lpt", B, z, H(10))]); o = med([r[c] for r in sel(pre, "oracle", B, z, H(10))])
        isfinite(t) && (okpre &= vd(a, t) == "PASS"; okpost &= vd(b, t) == "PASS")
        nm = c == "C6_vs_allparent" ? "C6 (frozen)" : c == "C6_vs_parentN" ? "C6 variant (zone-N only)" : c
        println(io, "| ", nm, " | ", z, " | ", isfinite(t) ? fmt(t) : "-", " | ", fmt(a), " | ", fmt(b), " | ", fmt(o), " | ", vd(a, t), " | ", vd(b, t), " |")
    end
    println(io, "\nOverall (C1, C2, C4, C5, C6 frozen; C3 not evaluable): pre ", okpre ? "PASS" : "FAIL", ", post ", okpost ? "PASS" : "FAIL", "\n")
    verd[B] = (okpre, okpost)
end
for (c, nm) in (("C5_h", "C5 [h] (thr 0.1)"), ("C2", "C2"), ("C6_vs_allparent", "C6 frozen"))
    println(io, "## Per halo ", nm, ": pre / post, z = 1, 0.5, 0\n\n| halo | B | z=1 | z=0.5 | z=0 |\n|---|---|---|---|---|")
    for B in (10.0, 15.0), n in H(10)
        g(R, z) = (rr = sel(R, "lpt", B, z, [n]); isempty(rr) ? NaN : rr[1][c])
        println(io, "| ", n, " | ", Int(B), " | ", join([fmt(g(pre, z)) * " / " * fmt(g(post, z)) for z in (1.0, 0.5, 0.0)], " | "), " |")
    end
    println(io)
end
# ---- T3
R = Dict{Tuple{String,String,Float64},Dict{String,Float64}}()
cols = ["C1_h", "C2", "C3diag", "C4_h", "C5_h", "C6"]
for ln in readlines(joinpath(WJ, "analysis", "results.csv"))[2:end]
    f = split(ln, ','); R[(f[1], f[2], parse(Float64, f[3]))] = Dict(cols[i] => parse(Float64, f[3+i]) for i in 1:6)
end
h3 = H(3); zs = [1.0, 0.5, 0.0]
mw(m, c, z) = median([R[(m, h, z)][c] for h in h3])
cm = Dict("C1_h" => "C1_h", "C2" => "C2", "C4_h" => "C4_h", "C5_h" => "C5_h", "C6" => "C6_vs_allparent")
mpost(c, z) = med([r[cm[c]] for r in sel(post, "lpt", 15.0, z, h3)]); mpre(c, z) = med([r[cm[c]] for r in sel(pre, "lpt", 15.0, z, h3)])
println(io, "## T3 (halo01-03, B = 15): LPT pre / post vs conv-merge (unchanged WJ)\n")
println(io, "| crit | z | thr | LPT pre | LPT post | conv-merge | 1.5 x merge | 0.25 thr | pre T3 | post T3 | post/merge |\n|---|---|---|---|---|---|---|---|---|---|---|")
apre = true; apost = true; npre = 0; npost = 0
for c in ["C1_h", "C2", "C4_h", "C5_h", "C6"], (iz, z) in enumerate(zs)
    t = thr(cm[c], z); a = mpre(c, z); b = mpost(c, z); m = mw("conv-merge", c, z)
    pa = a <= 1.5m || a <= 0.25t; pb = b <= 1.5m || b <= 0.25t
    global apre &= pa; global apost &= pb; global npre += !pa; global npost += !pb
    @printf io "| %s | %.1f | %g | %.3g | %.3g | %.3g | %.3g | %.3g | %s | %s | %.2f |\n" c z t a b m 1.5m 0.25t pa ? "pass" : "FAIL" pb ? "pass" : "FAIL" (m > 0 ? b / m : NaN)
end
println(io, "\n**T3 criterion: pre ", apre ? "PASS" : "FAIL", " ($(npre) failing cells), post ", apost ? "PASS" : "FAIL", " ($(npost) failing cells).**")
println(io, "\nT2a overall verdicts: B=10 pre ", verd[10.0][1] ? "PASS" : "FAIL", " / post ", verd[10.0][2] ? "PASS" : "FAIL", "; B=15 pre ", verd[15.0][1] ? "PASS" : "FAIL", " / post ", verd[15.0][2] ? "PASS" : "FAIL")
println(io, "\n### T3 per-halo C5 (h): LPT pre / post / conv-merge\n\n| halo | z=1 | z=0.5 | z=0 |\n|---|---|---|---|")
for n in h3
    g(Rr, z) = (rr = sel(Rr, "lpt", 15.0, z, [n]); rr[1]["C5_h"])
    println(io, "| ", n, " | ", join([fmt(g(pre, z)) * " / " * fmt(g(post, z)) * " / " * fmt(R[("conv-merge", n, z)]["C5_h"]) for z in zs], " | "), " |")
end
# ---- expansion validity / cost
rs = readcsv(joinpath(WM, "analysis", "runs_summary.csv")); rp = [r for r in readcsv(joinpath(WI, "analysis_b15", "runs_summary.csv")) if r["model"] == "lpt"]
println(io, "\n### Expansion validity (min R_valid/max_N|x-x_c| over the run, parent-R_valid) and cost, post-fix\n\n| target | B | min ratio post | min ratio pre | end ratio post | #steps<1 post | mesh | run s | C5 track max h post / pre |\n|---|---|---|---|---|---|---|---|---|")
for r in sort(rs; by = r -> (r["B"], r["target"]))
    p = [q for q in rp if q["target"] == r["target"] && q["B"] == r["B"]]
    println(io, "| ", r["target"], " | ", Int(r["B"]), " | ", fmt(r["Rv_over_rmaxN_min_parentRv"]), " | ", isempty(p) ? "n/a" : fmt(p[1]["Rv_over_rmaxN_min_parentRv"]), " | ", fmt(r["Rv_over_rmaxN_end_parentRv"]), " | ", r["n_steps_below1_parentRv"], " | ", r["mesh_N"], " | ", fmt(r["wall_run_s"]), " | ", fmt(r["C5track_max_h"]), " / ", isempty(p) ? "n/a" : fmt(p[1]["C5track_max_h"]), " |")
end
write(joinpath(WM, "analysis", "fix_summary.md"), String(take!(io)))
println(read(joinpath(WM, "analysis", "fix_summary.md"), String))
