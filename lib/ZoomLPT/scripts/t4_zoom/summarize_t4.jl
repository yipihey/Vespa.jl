# WP-M B4: T4 verdict tables from results_main.csv / results_diag.csv (+ WL chaos floor, run files for cost and expansion validity) -> WM/t4/analysis/summary.md
using HDF5, Printf, Statistics, DelimitedFiles
include(joinpath(@__DIR__, "common_t4.jl"))
function readcsv(path)
    d, hd = readdlm(path, ','; header = true)
    return [Dict(String(hd[j]) => d[i, j] for j in eachindex(hd)) for i in axes(d, 1)]
end
thr(c, z) = z == 20 ? Dict("C1_h" => 0.25, "C2" => 0.03, "C4_h" => 0.5, "C5_h" => 0.1, "C6_frozen" => 0.02, "C6_zoneN_only" => 0.02)[c] :
                      Dict("C1_h" => 0.1, "C2" => 0.01, "C4_h" => 0.1, "C5_h" => 0.1, "C6_frozen" => 0.02, "C6_zoneN_only" => 0.02)[c]
c2_eval(n, z) = !(z == 30 || (z == 25 && n in ("A1", "A2")))
CR = ["C1_h", "C2", "C4_h", "C5_h", "C6_frozen"]
fmt(x) = isfinite(x) ? @sprintf("%.3g", x) : "n/a"
function cellpass(r, crits)
    ok = true; bad = String[]
    for c in crits
        (c == "C2" && !c2_eval(r["target"], r["z"])) && continue
        v = r[c]; t = thr(c, r["z"])
        if !(isfinite(v) && v <= t); ok = false; push!(bad, @sprintf("%s(z=%d)=%.3g>%.3g", c, r["z"], v, t)); end
    end
    return ok, bad
end
io = IOBuffer()
main = readcsv(joinpath(ADIR, "results_main.csv")); diag = isfile(joinpath(ADIR, "results_diag.csv")) ? readcsv(joinpath(ADIR, "results_diag.csv")) : []
floor_ = readcsv(joinpath(WL, "chaos_floor.csv"))
rtab = readcsv(joinpath(WL, "rtau.csv"))
function tau_pass(rows, n, crits)
    res = Dict{Float64,Tuple{Bool,Vector{String}}}()
    for τ in TAUS
        rr = [r for r in rows if r["target"] == n && r["tau"] == τ]
        isempty(rr) && continue
        bads = String[]; ok = true
        for r in rr; o, b = cellpass(r, crits); ok &= o; append!(bads, b); end
        res[τ] = (ok, bads)
    end
    return res
end
function verdict(label, rows, crits)
    println(io, "### ", label, "\n\n| target | ", join(["tau=$τ" for τ in TAUS], " | "), " | tau_pass | failing cells |\n|---|---|---|---|---|---|---|---|")
    tp = Dict{String,Float64}()
    for n in TARGETS
        res = tau_pass(rows, n, crits)
        passing = [τ for τ in TAUS if haskey(res, τ) && res[τ][1]]
        tp[n] = isempty(passing) ? NaN : maximum(passing)
        fails = join(["tau=$(τ): " * join(res[τ][2], "; ") for τ in TAUS if haskey(res, τ) && !res[τ][1]], " | ")
        println(io, "| ", n, " | ", join([haskey(res, τ) ? (res[τ][1] ? "PASS" : "FAIL") : "-" for τ in TAUS], " | "), " | ", isnan(tp[n]) ? "none" : string(tp[n]), " | ", fails, " |")
    end
    τc = minimum(tp[n] for n in TARGETS)
    println(io, "\n**tau_crit = ", isnan(τc) ? "none" : string(τc), "**\n")
    return tp, τc
end
println(io, "## T4 verdict (frozen criteria; C3 not evaluable; C2 not evaluable at z=30 (all) and z=25 (A1, A2))\n")
tp, τc = verdict("FROZEN (C1, C2, C4, C5, C6 as frozen: run = zone-N particles only vs ALL parent particles in the R_N/2 sphere)", main, CR)
tp2, τc2 = verdict("VARIANT, not frozen: C6 with the parent's zone-N particles only in the reference (as in T2a's C6 variant)", [merge(r, Dict("C6_frozen" => r["C6_zoneN_only"])) for r in main], CR)
# per-cell values
println(io, "## Per-cell values (medians not applicable: one halo per row).  thr for z=30/25/20: C1 0.1/0.1/0.25, C2 0.01/0.01/0.03, C4 0.1/0.1/0.5, C5 0.1, C6 0.02 (h = h_mesh = 1/512 h^-1Mpc)\n")
println(io, "| target | tau | R_N [kpc/h] | n zone N | z | C1 [h] | C2 | C4 [h] | C5 [h] | C6 frozen | C6 zone-N-only | chaos floor C1 / C4 / C5 / C6 | pass (frozen) |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n in TARGETS, τ in TAUS, z in (30.0, 25.0, 20.0)
    r = first(q for q in main if q["target"] == n && q["tau"] == τ && q["z"] == z)
    f = first(q for q in floor_ if q["target"] == n && q["tau"] == τ && q["z"] == z)
    o, b = cellpass(r, CR)
    println(io, "| ", n, " | ", τ, " | ", fmt(1000 * r["R_N"]), " | ", r["n_zoneN"], " | ", Int(z), " | ", fmt(r["C1_h"]), " | ", (c2_eval(n, z) ? fmt(r["C2"]) : "n/e (" * fmt(r["C2"]) * ")"), " | ", fmt(r["C4_h"]), " | ", fmt(r["C5_h"]), " | ", fmt(r["C6_frozen"]), " | ", fmt(r["C6_zoneN_only"]), " | ",
            join([fmt(f[k]) for k in ("C1_h", "C4_h", "C5_h", "C6_fullbox")], " / "), " | ", o ? "pass" : "FAIL", " |")
end
# r(tau)/R_L
println(io, "\n## Region size at tau_pass and tau_crit (R_L vol / R_L 90; report L predicts 7-10 R_L, WP-F z=20 medians 6.1 / 5.1 / 4.2 R_L at tau 0.5 / 0.6 / 0.7)\n")
println(io, "| target | tau_pass | r(tau_pass)/R_L vol (90) | r(tau_crit)/R_L vol (90) | r(tau_crit) [kpc/h] | R_S(tau_crit) [kpc/h] |\n|---|---|---|---|---|---|")
rl(n, τ) = first(q for q in rtab if q["target"] == n && q["tau"] == τ)
ratios = Float64[]
for n in TARGETS
    a = isnan(tp[n]) ? nothing : rl(n, tp[n]); b = isnan(τc) ? nothing : rl(n, τc)
    isnothing(b) || push!(ratios, b["r_tau_over_RLvol"])
    println(io, "| ", n, " | ", tp[n], " | ", isnothing(a) ? "-" : @sprintf("%.2f (%.2f)", a["r_tau_over_RLvol"], a["r_tau_over_RL90"]), " | ", isnothing(b) ? "-" : @sprintf("%.2f (%.2f)", b["r_tau_over_RLvol"], b["r_tau_over_RL90"]), " | ", isnothing(b) ? "-" : fmt(1e3 * b["r_tau"]), " | ", isnothing(b) ? "-" : fmt(1e3 * b["R_S"]), " |")
end
isempty(ratios) || println(io, "\nmedian r(tau_crit)/R_L vol over the 4 targets: ", fmt(median(ratios)), "\n")
# cost and expansion validity
println(io, "## Cost and expansion validity (main runs; GPU RTX A6000, Float32)\n\n| target | tau | mesh | n zone N | n zone S | table s | ms/step (median) | run s (200 steps) | GPU mem GiB | min R_valid/max_N|x-x_c| (all steps) | at z=30 / 25 / 20 | #steps ratio<1 | diverged |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
tlog = Dict{String,Float64}()
for ln in readlines(joinpath(WM, "logs", "gen_tables_t4.log"))
    m = match(r"(\w+_tau[\d.]+)\.h5: table ([\d.]+) s", ln); m === nothing || (tlog[m.captures[1]] = parse(Float64, m.captures[2]))
end
nSlog = Dict{String,String}()
for ln in readlines(joinpath(WM, "logs", "run_zoom_t4.log"))
    m = match(r"(\w+_tau[\d.]+)\.h5: .*nS=(\d+)", ln); m === nothing || (nSlog[m.captures[1]] = m.captures[2])
end
tot_run = 0.0; tot_tab = sum(values(tlog))
for n in TARGETS, τ in TAUS
    fn = joinpath(RDIR, "main", tname(n, τ))
    h5open(fn, "r") do h
        a = attrs(h); w = read(h["step_seconds"]); rv = read(h["Rvalid_ref"]) ./ read(h["rmaxN"]); aa = read(h["a"])
        at(z) = rv[argmin(abs.(aa .- 1 / (1 + z)))]
        global tot_run += a["wall_run_s"]
        println(io, "| ", n, " | ", τ, " | ", a["mesh_N"], "^3 | ", a["n_zoneN"], " | ", get(nSlog, "$(n)_tau$(τ)", "?"), " | ", fmt(get(tlog, "$(n)_tau$(τ)", NaN)), " | ", fmt(1e3 * median(w[2:end])), " | ", fmt(a["wall_run_s"]), " | ", fmt(a["gpu_mem_gib"]), " | ", fmt(minimum(rv)), " | ", fmt(at(30.0)), " / ", fmt(at(25.0)), " / ", fmt(at(20.0)), " | ", count(<(1), rv), " | ", a["fail_step"] > 0 ? "YES" : "no", " |")
    end
end
println(io, "\nTotal zoom run time (16 runs): ", fmt(tot_run), " s; total table time (16, incl. ~50 s JIT in the first): ", fmt(tot_tab), " s.\n")
# diagnostic
if !isempty(diag)
    println(io, "## Labelled DIAGNOSTIC: k_c = 0.2 k_Nyq at each target's frozen tau_pass (4 runs) vs the primary k_c = 0.4 k_Nyq at the same tau\n")
    println(io, "| target | tau | z | C1 0.2 / 0.4 [h] | C2 0.2 / 0.4 | C4 0.2 / 0.4 [h] | C5 0.2 / 0.4 [h] | C6 frozen 0.2 / 0.4 | C6 zone-N 0.2 / 0.4 | pass at 0.2 |\n|---|---|---|---|---|---|---|---|---|---|")
    for r in diag
        p = first(q for q in main if q["target"] == r["target"] && q["tau"] == r["tau"] && q["z"] == r["z"])
        o, b = cellpass(r, CR)
        println(io, "| ", r["target"], " | ", r["tau"], " | ", Int(r["z"]), " | ", join([fmt(r[c]) * " / " * fmt(p[c]) for c in ("C1_h", "C2", "C4_h", "C5_h", "C6_frozen", "C6_zoneN_only")], " | "), " | ", o ? "pass" : "FAIL", " |")
    end
end
write(joinpath(ADIR, "summary.md"), String(take!(io)))
println(read(joinpath(ADIR, "summary.md"), String))
