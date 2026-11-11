# WP-I: verdict tables for T2a-lite from WI/analysis/results.csv + runs_summary.csv  ->  WI/analysis/summary_tables.md
using Printf, Statistics, DelimitedFiles
include(joinpath(@__DIR__, "common_i.jl"))
function readcsv(path)
    d, hd = readdlm(path, ','; header = true)
    return [Dict(String(hd[j]) => d[i, j] for j in eachindex(hd)) for i in axes(d, 1)]
end
res = readcsv(joinpath(ADIR, "results.csv"))
fl32 = readcsv(joinpath(WG, "chaos_floor.csv")); fl64 = readcsv(joinpath(WG, "chaos64_floor.csv"))
CR = ["C1_h", "C2", "C3diag", "C4_h", "C5_h", "C6_vs_allparent"]
FLC = Dict("C1_h" => "C1_h", "C2" => "C2", "C3diag" => "C3diag", "C4_h" => "C4_h", "C5_h" => "C5_h", "C6_vs_allparent" => "C6_fullbox")
thr(c, z) = c == "C1_h" ? (z > 0 ? 0.1 : 0.25) : c == "C2" ? (z > 0 ? 0.01 : 0.03) : c == "C4_h" ? (z > 0 ? 0.1 : 0.5) : c == "C5_h" ? 0.1 : c == "C6_vs_allparent" ? 0.02 : NaN
med(v) = (v = filter(isfinite, Float64.(v)); isempty(v) ? NaN : median(v))
fmt(x) = isfinite(x) ? @sprintf("%.3g", x) : "n/a"
HALOS = ["halo01", "halo02", "halo03"]
sel(; set, model, z, tg) = [r for r in res if r["set"] == set && r["model"] == model && r["tag"] == "" && r["B"] == 10 && r["z"] == z && r["target"] in tg]
fsel(z, tg) = [r for r in (z == 0.0 ? fl64 : fl32) if r["B"] == 10 && r["z"] == z && r["target"] in tg]
vd(x, t) = !isfinite(t) ? "diag" : !isfinite(x) ? "n/a" : (x <= t ? "PASS" : "FAIL")
io = IOBuffer()
for (title, tg) in (("B = 10, median over halo01-03", HALOS), ("B = 10, rand01 (separate)", ["rand01"]))
    println(io, "## Verdict table: ", title, "\n")
    println(io, "| criterion | z | thr | LPT frozen | oracle frozen | floor | LPT auto | LPT frozen | oracle | LPT auto |\n|---|---|---|---|---|---|---|---|---|---|")
    ok = Dict(:lf => true, :o => true, :la => true)
    for c in CR, z in (1.0, 0.5, 0.0)
        t = thr(c, z)
        lf = med([r[c] for r in sel(set = "frozen", model = "lpt", z = z, tg = tg)]); o = med([r[c] for r in sel(set = "frozen", model = "oracle", z = z, tg = tg)])
        la = med([r[c] for r in sel(set = "auto", model = "lpt", z = z, tg = tg)]); f = med([r[FLC[c]] for r in fsel(z, tg)])
        isfinite(t) && (ok[:lf] &= vd(lf, t) == "PASS"; ok[:o] &= vd(o, t) == "PASS"; ok[:la] &= vd(la, t) == "PASS")
        println(io, "| ", c == "C3diag" ? "C3 (not evaluable; diag [h,8h] shown)" : c, " | ", z, " | ", isfinite(t) ? fmt(t) : "-", " | ", fmt(lf), " | ", fmt(o), " | ", fmt(f), " | ", fmt(la), " | ", vd(lf, t), " | ", vd(o, t), " | ", vd(la, t), " |")
    end
    println(io, "\nOverall (C1,C2,C4,C5,C6): LPT frozen ", ok[:lf] ? "PASS" : "FAIL", ", oracle ", ok[:o] ? "PASS" : "FAIL", ", LPT auto ", ok[:la] ? "PASS" : "FAIL", "\n")
end
println(io, "## Per target values (frozen LPT / oracle / auto LPT)\n\n| target | criterion | z | LPT frozen | oracle | LPT auto | floor |\n|---|---|---|---|---|---|---|")
for tg in vcat(HALOS, ["rand01"]), c in CR, z in (1.0, 0.5, 0.0)
    g(set, model) = (rr = sel(; set, model, z, tg = [tg]); isempty(rr) ? NaN : rr[1][c])
    f = fsel(z, [tg]); println(io, "| ", tg, " | ", c, " | ", z, " | ", fmt(g("frozen", "lpt")), " | ", fmt(g("frozen", "oracle")), " | ", fmt(g("auto", "lpt")), " | ", isempty(f) ? "n/a" : fmt(f[1][FLC[c]]), " |")
end
println(io)
rs = readcsv(joinpath(ADIR, "runs_summary.csv"))
println(io, "## Expansion validity: R_valid / max_N|x - x_c| (zone-N particles of the run itself)\n")
println(io, "R_valid(parent) = nearest zone-F element (weight > 1e-3) at its PARENT position (WP-G oracle data; auto set: WP-H oracle_auto); R_valid(ref) = the run's own reference (table R_valid(D) for LPT, the same oracle R_valid for oracle runs); ratio < 1 = interior expansion invalid at that step.\n")
println(io, "| set | model | target | R_N | R_S | mesh N | min ratio (parent Rv) | ratio at z=0 | #steps<1 (of 201) | min ratio (table/ref Rv) | #steps<1 (ref) | min ratio (shell elements) | C5 track max [h] | s/step | setup s | diverged |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rs
    println(io, "| ", r["set"], " | ", r["model"], " | ", r["target"], " | ", fmt(r["R_N"]), " | ", fmt(r["R_S"]), " | ", r["mesh_N"], " | ", fmt(r["Rv_over_rmaxN_min_parentRv"]), " | ", fmt(r["Rv_over_rmaxN_end_parentRv"]), " | ", r["n_steps_below1_parentRv"],
            " | ", fmt(r["Rv_over_rmaxN_min_ref"]), " | ", r["n_steps_below1_ref"], " | ", fmt(r["Rvshell_min"]), " | ", fmt(r["C5track_max_h"]), " | ", fmt(r["wall_run_s"] / 200), " | ", fmt(r["wall_setup_s"]), " | ", r["diverged"], " |")
end
write(joinpath(ADIR, "summary_tables.md"), String(take!(io)))
println(read(joinpath(ADIR, "summary_tables.md"), String))
