# WP-I T2a-ext: frozen T2a verdict (10 halos, B=10), B=15 (halo01-03), per-halo C2/C5/C6, C6 variant (zone-N-only PDF in both runs)
using Printf, Statistics, DelimitedFiles
include(joinpath(@__DIR__, "common_i.jl"))
function readcsv(path)
    d, hd = readdlm(path, ','; header = true)
    return [Dict(String(hd[j]) => d[i, j] for j in eachindex(hd)) for i in axes(d, 1)]
end
res = [r for r in readcsv(joinpath(ADIR, "results.csv")) if r["set"] == "frozen"]
fl32 = readcsv(joinpath(WG, "chaos_floor.csv")); fl64 = readcsv(joinpath(WG, "chaos64_floor.csv"))
CR = ["C1_h", "C2", "C3diag", "C4_h", "C5_h", "C6_vs_allparent", "C6_vs_parentN"]
FLC = Dict("C1_h" => "C1_h", "C2" => "C2", "C3diag" => "C3diag", "C4_h" => "C4_h", "C5_h" => "C5_h", "C6_vs_allparent" => "C6_fullbox", "C6_vs_parentN" => "C6_Nonly")
thr(c, z) = c == "C1_h" ? (z > 0 ? 0.1 : 0.25) : c == "C2" ? (z > 0 ? 0.01 : 0.03) : c == "C4_h" ? (z > 0 ? 0.1 : 0.5) : c == "C5_h" ? 0.1 : c == "C6_vs_allparent" ? 0.02 : NaN
med(v) = (v = filter(isfinite, Float64.(v)); isempty(v) ? NaN : median(v))
fmt(x) = isfinite(x) ? @sprintf("%.3g", x) : "n/a"
H(n) = [@sprintf("halo%02d", i) for i in 1:n]
sel(model, B, z, tg) = [r for r in res if r["model"] == model && r["B"] == B && r["z"] == z && r["target"] in tg]
fsel(B, z, tg) = [r for r in (z == 0.0 ? fl64 : fl32) if r["B"] == B && r["z"] == z && r["target"] in tg]
vd(x, t) = !isfinite(t) ? "var/diag" : !isfinite(x) ? "n/a" : (x <= t ? "PASS" : "FAIL")
io = IOBuffer()
function verdict(title, B, tg)
    println(io, "## ", title, "\n\n| criterion | z | thr | LPT | oracle | chaos floor | LPT verdict | oracle verdict |\n|---|---|---|---|---|---|---|---|")
    okl = true; oko = true
    for c in CR, z in (1.0, 0.5, 0.0)
        t = thr(c, z); l = med([r[c] for r in sel("lpt", B, z, tg)]); o = med([r[c] for r in sel("oracle", B, z, tg)]); f = med([r[FLC[c]] for r in fsel(B, z, tg)])
        isfinite(t) && (okl &= vd(l, t) == "PASS"; oko &= vd(o, t) == "PASS")
        nm = c == "C3diag" ? "C3 (not evaluable; diag [h,8h])" : c == "C6_vs_parentN" ? "C6 VARIANT (zone-N only, not frozen)" : c == "C6_vs_allparent" ? "C6 (frozen)" : c
        println(io, "| ", nm, " | ", z, " | ", isfinite(t) ? fmt(t) : "-", " | ", fmt(l), " | ", fmt(o), " | ", fmt(f), " | ", vd(l, t), " | ", vd(o, t), " |")
    end
    println(io, "\nOverall (C1,C2,C4,C5,C6 frozen; C3 not evaluable): LPT ", okl ? "PASS" : "FAIL", ", oracle ", oko ? "PASS" : "FAIL", "\n")
end
verdict("Frozen T2a verdict: B = 10, median over the 10 clusters", 10.0, H(10))
verdict("B = 15, median over halo01-03", 15.0, H(3))
verdict("B = 10, median over halo01-03 (same halos, for the B comparison)", 10.0, H(3))
println(io, "## Random point rand01 (B = 10 and 15, single value)\n\n| criterion | z | B | LPT | oracle | floor |\n|---|---|---|---|---|---|")
for c in CR, z in (1.0, 0.5, 0.0), B in (10.0, 15.0)
    g(m) = (rr = sel(m, B, z, ["rand01"]); isempty(rr) ? NaN : rr[1][c]); f = fsel(B, z, ["rand01"])
    println(io, "| ", c, " | ", z, " | ", Int(B), " | ", fmt(g("lpt")), " | ", fmt(g("oracle")), " | ", isempty(f) ? "n/a" : fmt(f[1][FLC[c]]), " |")
end
println(io)
for (c, nm) in (("C2", "C2 (|dM/M|; thresholds 0.01, 0.01, 0.03)"), ("C6_vs_allparent", "C6 frozen (threshold 0.02)"), ("C6_vs_parentN", "C6 VARIANT zone-N only (not frozen)"), ("C5_h", "C5 zoom-N COM drift [h] (threshold 0.1)"))
    println(io, "## Per halo: ", nm, "\n\n| halo | B | LPT z=1 | LPT z=0.5 | LPT z=0 | oracle z=1 | oracle z=0.5 | oracle z=0 | M_ref z=1 / 0.5 / 0 |\n|---|---|---|---|---|---|---|---|---|")
    for B in (10.0, 15.0), n in H(B == 10.0 ? 10 : 3)
        g(m, z) = (rr = sel(m, B, z, [n]); isempty(rr) ? NaN : rr[1][c]); mr = [(rr = sel("lpt", B, z, [n]); isempty(rr) ? "n/a" : string(Int(rr[1]["M_ref"]))) for z in (1.0, 0.5, 0.0)]
        println(io, "| ", n, " | ", Int(B), " | ", join([fmt(g("lpt", z)) for z in (1.0, 0.5, 0.0)], " | "), " | ", join([fmt(g("oracle", z)) for z in (1.0, 0.5, 0.0)], " | "), " | ", join(mr, " / "), " |")
    end
    println(io)
end
rs = [r for r in readcsv(joinpath(ADIR, "runs_summary.csv")) if r["set"] == "frozen"]
println(io, "## C5 track (max over all 201 steps of |COM_N(zoom) - COM_N(parent)| [h]), expansion validity, GPU time\n\n| target | B | model | R_N | R_S | mesh N | C5 track max [h] | min R_valid/max_N|x-x_c| (parent Rv) | #steps<1 | s/step | mem GiB n/a |\n|---|---|---|---|---|---|---|---|---|---|---|")
for r in sort(rs; by = r -> (r["B"], r["target"], r["model"]))
    println(io, "| ", r["target"], " | ", Int(r["B"]), " | ", r["model"], " | ", fmt(r["R_N"]), " | ", fmt(r["R_S"]), " | ", r["mesh_N"], " | ", fmt(r["C5track_max_h"]), " | ", fmt(r["Rv_over_rmaxN_min_parentRv"]), " | ", r["n_steps_below1_parentRv"], " | ", fmt(r["wall_run_s"] / 200), " | |")
end
for m in ("lpt", "oracle")
    v = [r["wall_run_s"] / 200 for r in rs if r["model"] == m]
    println(io, "\n", m, ": s/step median ", fmt(median(v)), ", range ", fmt(minimum(v)), "-", fmt(maximum(v)), "; run seconds total ", fmt(sum(r["wall_run_s"] for r in rs if r["model"] == m)))
end
write(joinpath(ADIR, "summary_ext.md"), String(take!(io)))
println(read(joinpath(ADIR, "summary_ext.md"), String))
