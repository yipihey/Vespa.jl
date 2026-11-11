# WP-H step 5: medians and PASS/FAIL tables from WH/analysis/*.csv  ->  WH/analysis/summary_tables.md
using Printf, Statistics, DelimitedFiles
include(joinpath(@__DIR__, "common_h.jl"))
const ADIR = joinpath(WH, "analysis")
function readcsv(path)
    d, hd = readdlm(path, ','; header = true)
    return [Dict(String(hd[j]) => d[i, j] for j in eachindex(hd)) for i in axes(d, 1)]
end
res = readcsv(joinpath(ADIR, "results.csv"))
fl32 = readcsv(joinpath(WG, "chaos_floor.csv")); fl64 = readcsv(joinpath(WG, "chaos64_floor.csv"))
CR = ["C1_h", "C2", "C3diag", "C4_h", "C5_h", "C6_vs_allparent", "C6_vs_parentN"]
FLC = Dict("C1_h" => "C1_h", "C2" => "C2", "C3diag" => "C3diag", "C4_h" => "C4_h", "C5_h" => "C5_h", "C6_vs_allparent" => "C6_fullbox", "C6_vs_parentN" => "C6_Nonly")
thr(c, z) = c == "C1_h" ? (z > 0 ? 0.1 : 0.25) : c == "C2" ? (z > 0 ? 0.01 : 0.03) : c == "C4_h" ? (z > 0 ? 0.1 : 0.5) : c == "C5_h" ? 0.1 : c == "C6_vs_allparent" ? 0.02 : NaN
med(v) = (v = filter(isfinite, Float64.(v)); isempty(v) ? NaN : median(v))
isha(r) = startswith(r["target"], "halo")
function pick(rows; set, model, tag = "", B, z, halo = true)
    return [r for r in rows if r["set"] == set && r["model"] == model && r["tag"] == tag && r["B"] == B && r["z"] == z && isha(r) == halo]
end
function floorpick(B, z, halo)
    rows = z == 0.0 ? fl64 : fl32
    return [r for r in rows if r["B"] == B && r["z"] == z && (r["kind"] == (halo ? "halo" : "random"))]
end
fmt(x) = isfinite(x) ? @sprintf("%.3g", x) : "n/a"
io = IOBuffer()
# ---- verdict (B = 10, 10 halos)
println(io, "## Verdict tables (B = 10, median over the 10 clusters; thresholds as frozen)\n")
for set in ("frozen", "auto")
    println(io, "### ", set == "frozen" ? "T2a (frozen setup, w = 0.64 R_N)" : "T2a-auto (declared variant)", "\n")
    println(io, "| criterion | z | threshold | LPT | oracle | chaos floor | LPT verdict | oracle verdict |\n|---|---|---|---|---|---|---|---|")
    allp = true; allo = true
    for c in CR, z in (1.0, 0.5, 0.0)
        c in ("C6_vs_parentN",) && continue
        t = thr(c, z)
        l = med([r[c] for r in pick(res; set, model = "lpt", B = 10.0, z)]); o = med([r[c] for r in pick(res; set, model = "oracle", B = 10.0, z)])
        f = med([r[FLC[c]] for r in floorpick(10.0, z, true)])
        vl = !isfinite(t) ? "diag" : !isfinite(l) ? "n/a" : (l <= t ? "PASS" : "FAIL"); vo = !isfinite(t) ? "diag" : !isfinite(o) ? "n/a" : (o <= t ? "PASS" : "FAIL")
        isfinite(t) && (allp &= vl == "PASS"; allo &= vo == "PASS")
        cname = c == "C3diag" ? "C3 (frozen: not evaluable; diag [h,8h])" : c
        println(io, "| ", cname, " | ", z, " | ", isfinite(t) ? fmt(t) : "-", " | ", fmt(l), " | ", fmt(o), " | ", fmt(f), " | ", vl, " | ", vo, " |")
    end
    println(io, "\nOverall (C1,C2,C4,C5,C6; C3 not evaluable): LPT ", allp ? "PASS" : "FAIL", ", oracle ", allo ? "PASS" : "FAIL", "\n")
end
# ---- B dependence
println(io, "## B-dependence (median over 10 clusters)\n")
for set in ("frozen", "auto")
    println(io, "### ", set, "\n")
    println(io, "| criterion | z | B=5 LPT | B=5 oracle | B=5 floor | B=10 LPT | B=10 oracle | B=10 floor | B=15 LPT | B=15 oracle | B=15 floor |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for c in CR, z in (1.0, 0.5, 0.0)
        cells = String[]
        for B in BS
            push!(cells, fmt(med([r[c] for r in pick(res; set, model = "lpt", B, z)])), fmt(med([r[c] for r in pick(res; set, model = "oracle", B, z)])),
                  fmt(med([r[FLC[c]] for r in floorpick(B, z, true)])))
        end
        println(io, "| ", c, " | ", z, " | ", join(cells, " | "), " |")
    end
    println(io)
end
# ---- random points
println(io, "## Random Lagrangian points (R_L = 4), median over the 5\n")
for set in ("frozen", "auto")
    println(io, "### ", set, "\n")
    println(io, "| criterion | z | B | LPT | oracle | floor |\n|---|---|---|---|---|---|")
    for c in CR, z in (1.0, 0.5, 0.0), B in BS
        println(io, "| ", c, " | ", z, " | ", Int(B), " | ", fmt(med([r[c] for r in pick(res; set, model = "lpt", B, z, halo = false)])), " | ",
                fmt(med([r[c] for r in pick(res; set, model = "oracle", B, z, halo = false)])), " | ", fmt(med([r[FLC[c]] for r in floorpick(B, z, false)])), " |")
    end
    println(io)
end
# ---- variants (B = 10, halos, post hoc)
println(io, "## Order / filter variants (post hoc diagnostics, B = 10, frozen width, median over the halos available)\n")
println(io, "| criterion | z | order 3 filtered (baseline) | order 2 | order 7 | order 3 unfiltered |\n|---|---|---|---|---|---|")
for c in CR, z in (1.0, 0.5, 0.0)
    cells = [fmt(med([r[c] for r in pick(res; set = "frozen", model = "lpt", B = 10.0, z)]))]
    for tg in ("_o2", "_o7", "_unf")
        push!(cells, fmt(med([r[c] for r in pick(res; set = "variants", model = "lpt", tag = tg, B = 10.0, z)])))
    end
    println(io, "| ", c, " | ", z, " | ", join(cells, " | "), " |")
end
println(io)
# ---- LPT - oracle direct
dec = readcsv(joinpath(ADIR, "lpt_minus_oracle.csv"))
println(io, "## LPT zoom vs oracle zoom directly (median over halos; the part of LPT-minus-parent due to the LPT outside)\n")
println(io, "| set | tag | B | z | C1 [h] | C2 | C4 [h] | C5 [h] | C6 |\n|---|---|---|---|---|---|---|---|---|")
for set in ("frozen", "auto", "variants"), tag in (set == "variants" ? ["_o2", "_o7", "_unf"] : [""]), B in (set == "variants" ? [10.0] : BS), z in (1.0, 0.5, 0.0)
    rr = [r for r in dec if r["set"] == set && r["tag"] == tag && r["B"] == B && r["z"] == z && startswith(r["target"], "halo")]
    isempty(rr) && continue
    println(io, "| ", set, " | ", tag, " | ", Int(B), " | ", z, " | ", fmt(med([r["C1_h"] for r in rr])), " | ", fmt(med([r["C2"] for r in rr])), " | ", fmt(med([r["C4_h"] for r in rr])), " | ",
            fmt(med([r["C5_h"] for r in rr])), " | ", fmt(med([r["C6"] for r in rr])), " |")
end
println(io)
# ---- run summary: validity ratios, timing, C5 track
rs = readcsv(joinpath(ADIR, "runs_summary.csv"))
println(io, "## Expansion validity R_valid / max_N|x - x_c| (zone-N particles of the run itself), timings, C5 track\n")
println(io, "R_valid(parent) = nearest zone-F element (weight > 1e-3) at its PARENT position (WP-G oracle data); ratio < 1 means the interior expansion is invalid at that step.\n")
println(io, "| set | model | B | kind | median min-over-run ratio (parent R_valid) | median ratio at z=0 | median #steps<1 (of 201) | frac. runs with min<1 | median R_S | median mesh N | median s/step | median setup s | median C5 track max [h] |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for set in ("frozen", "auto"), model in ("lpt", "oracle"), B in BS, halo in (true, false)
    rr = [r for r in rs if r["set"] == set && r["model"] == model && r["tag"] == "" && r["B"] == B && startswith(r["target"], "halo") == halo]
    isempty(rr) && continue
    println(io, "| ", set, " | ", model, " | ", Int(B), " | ", halo ? "halo" : "random", " | ", fmt(med([r["Rv_over_rmaxN_min_parentRv"] for r in rr])), " | ", fmt(med([r["Rv_over_rmaxN_end_parentRv"] for r in rr])),
            " | ", fmt(med([r["n_steps_below1_parentRv"] for r in rr])), " | ", @sprintf("%d/%d", count(r -> r["Rv_over_rmaxN_min_parentRv"] < 1, rr), length(rr)), " | ", fmt(med([r["R_S"] for r in rr])), " | ",
            fmt(med([r["mesh_N"] for r in rr])), " | ", fmt(med([r["wall_run_s"] / 200 for r in rr])), " | ", fmt(med([r["wall_setup_s"] for r in rr])), " | ", fmt(med([r["C5track_max_h"] for r in rr])), " |")
end
println(io)
write(joinpath(ADIR, "summary_tables.md"), String(take!(io)))
println(read(joinpath(ADIR, "summary_tables.md"), String))
