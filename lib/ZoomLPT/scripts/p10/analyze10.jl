# P10 step 7 (CPU): C1, C2, C4, C5, C6 (zone-N variant), contamination of the BlockAMR runs H1/H2/H3 against the 1024^3 parent at z = 30, 25, 20, and H2/H3 against H1 (the all-fine control).
# Criteria: P10_criteria_frozen.md.  Metrics: t4/metrics.jl (T2a definitions, C3 not evaluable at this resolution... see frozen file).
#   P10_TARGET=T0xx julia -t 16 --project=lib/ZoomLPT/scripts/p10 analyze10.jl [variants]
using HDF5, Printf, Statistics, Mmap
include(joinpath(@__DIR__, "common_h10.jl")); include(joinpath(@__DIR__, "..", "t4", "metrics.jl"))
const PFX = get(ENV, "P10_PFX", "bamr_"); const SUF = get(ENV, "P10_SUF", "")
const CTRL = get(ENV, "P10_CTRL", "H1")
const VARS = isempty(ARGS) ? ["H1", "H2", "H3"] : ARGS
const THR = Dict(30.0 => (C1 = 0.1, C2 = 0.01, C4 = 0.1), 25.0 => (C1 = 0.1, C2 = 0.01, C4 = 0.1), 20.0 => (C1 = 0.25, C2 = 0.03, C4 = 0.5))
const THR_C5 = 0.1; const THR_C6 = 0.02
tg = h5open(joinpath(WL, "targets.h5"), "r")
qc = read(tg[TARGET]["q_c"]); idsT = Int.(read(tg[TARGET]["ids"])); MT = read_attribute(tg[TARGET], "M_Msun") * HLITTLE
rho_mean = RHO_CRIT * OMEGA_M; R200 = (3 * MT / (4π * 200 * rho_mean))^(1 / 3)
say(@sprintf("%s: R_200 = %.5f (%.2f cells), R_f = %.5f (%.1f cells), R_T = %.5f (%.1f cells)", TARGET, R200, R200 / H_MESH, RF, RF_CELLS, RT, RT / H_MESH))
maskT = falses(NP^3); maskT[idsT] .= true
runs = Dict{String,NamedTuple}()
for v in VARS
    f = joinpath(RDIR, "$(PFX)$v$(SUF).h5")
    isfile(f) || (say("missing $f"); continue)
    h5open(f, "r") do h
        runs[v] = (; pos = read(h["pos_out"]), size = read(h["size"]), lid = Int.(read(h["lid"])), V = read(h["V"]), nlast = Int(read_attribute(h, "last_step_done")), fail = Int(read_attribute(h, "fail_step")),
                   ms = 1e3 * read_attribute(h, "wall_run_s") / 200, NB = Int(read_attribute(h, "NB")), mem = read_attribute(h, "gpu_mem_gib"), drift = read_attribute(h, "mass_drift"))
    end
end
sfin(e) = s_of((((e - 1) % NP + 0.5) * H_MESH, ((((e - 1) ÷ NP) % NP) + 0.5) * H_MESH, (((e - 1) ÷ NP^2) + 0.5) * H_MESH), qc)
rows = NamedTuple[]
for (jz, z) in enumerate(OUT_Z)
    Xp_all = Mmap.mmap(joinpath(WL, "parent", @sprintf("snap_z%.1f.pos.f32", z)), Matrix{Float32}, (3, NP^3))
    say("z=$z parent mapped")
    refrun = nothing
    for v in VARS
        haskey(runs, v) || continue
        R = runs[v]
        fi = findall(j -> R.size[j] == 1 && sfin(R.lid[j]) < RF, eachindex(R.lid)); lidf = R.lid[fi]
        XNr = Float64.(R.pos[:, fi, jz]); XNp = Float64.(Xp_all[:, lidf]); mask = maskT[lidf]
        m = target_metrics(; run = (XN = XNr, X6 = XNr), ref = (XN = XNp, X6 = XNp), ids_mask = mask, L = L_BOX, h = H_MESH, R_N = RF, R200 = R200)
        cf = m.centre_ref
        Xall = Float64.(R.pos[:, :, jz])
        d = [sqrt(sum(k -> minimg(Xall[k, j] - cf[k], L_BOX)^2, 1:3)) for j in 1:size(Xall, 2)]
        coarse = R.size .> 1
        frac(r) = (mt = sum(R.V[d .< r]); mt > 0 ? sum(R.V[(d .< r) .& coarse]) / mt : 0.0)
        ncoarse(r) = count((d .< r) .& coarse)
        dmin = any(coarse) ? minimum(d[coarse]) : NaN
        # relative to the all-fine control H1: same fine ids; C1/C4/C5/C6/C2 of v against H1 (not the parent)
        rel = (; C1 = NaN, C2 = NaN, C4 = NaN, C5 = NaN, C6 = NaN)
        if v != CTRL && haskey(runs, CTRL)
            R1 = runs[CTRL]
            pos1 = Dict(R1.lid[j] => j for j in eachindex(R1.lid) if R1.size[j] == 1)
            XN1 = Float64.(R1.pos[:, [pos1[l] for l in lidf], jz])
            mm = target_metrics(; run = (XN = XNr, X6 = XNr), ref = (XN = XN1, X6 = XN1), ids_mask = mask, L = L_BOX, h = H_MESH, R_N = RF, R200 = R200)
            rel = (; C1 = mm.C1, C2 = mm.C2, C4 = mm.C4, C5 = mm.C5, C6 = mm.C6)
        end
        push!(rows, (; v, z, nP = length(R.V), nfine = length(fi), C1 = m.C1, C2 = m.C2, C4 = m.C4, C5 = m.C5, C6N = m.C6, M_run = m.M_run, M_ref = m.M_ref, rel,
                     f200 = frac(R200), f2200 = frac(2R200), ffine = frac(RF), n200 = ncoarse(R200), n2200 = ncoarse(2R200), nfinesph = ncoarse(RF), dmin_cells = dmin / H_MESH,
                     fail = R.fail, ms = R.ms, NB = R.NB, mem = R.mem, drift = R.drift))
        say(@sprintf("  %s z=%.0f: C1 %.4f C2 %.4f C4 %.4f C5 %.4f C6N %.4f (M %d vs %d)", v, z, m.C1, m.C2, m.C4, m.C5, m.C6, m.M_run, m.M_ref))
    end
    Xp_all = nothing; GC.gc()
end
sort!(rows; by = r -> (r.v, -r.z))
open(joinpath(ADIR, "results$(SUF).csv"), "w") do io
    println(io, "variant,z,n_particles,n_fine,C1_h,C2,C4_h,C5_h,C6_zoneN,M_run,M_ref,relH1_C1,relH1_C2,relH1_C4,relH1_C5,relH1_C6,coarse_frac_R200,coarse_frac_2R200,coarse_frac_fine_sphere,n_coarse_R200,n_coarse_2R200,n_coarse_finesphere,nearest_coarse_cells,diverged,ms_per_step,NB,gpu_gib,mass_drift")
    for r in rows
        @printf io "%s,%.0f,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%d,%d,%.5g,%.5g,%.5g,%.5g,%.5g,%.4g,%.4g,%.4g,%d,%d,%d,%.4g,%d,%.4g,%d,%.3g,%.3g\n" r.v r.z r.nP r.nfine r.C1 r.C2 r.C4 r.C5 r.C6N r.M_run r.M_ref r.rel.C1 r.rel.C2 r.rel.C4 r.rel.C5 r.rel.C6 r.f200 r.f2200 r.ffine r.n200 r.n2200 r.nfinesph r.dmin_cells r.fail r.ms r.NB r.mem r.drift
    end
end
get_(v, z) = first(r for r in rows if r.v == v && r.z == z)
evalC2(r) = r.M_ref >= 10
io = IOBuffer()
println(io, "# P10 verdict (criteria in P10_criteria_frozen.md), target $TARGET, R_f = $(RF_CELLS) cells = $(round(RF_CELLS / TR.RL_cells, digits = 2)) R_L\n")
println(io, "| variant | z | C1 [h] | C2 | C4 [h] | C5 [h] | C6 zone-N | Q3 abs |")
println(io, "|---|---|---|---|---|---|---|---|")
q3 = Dict{String,Bool}()
for v in VARS
    haskey(runs, v) || continue
    ok = true
    for z in OUT_Z
        r = get_(v, z); t = THR[z]
        pass = r.C1 <= t.C1 && r.C4 <= t.C4 && r.C5 <= THR_C5 && r.C6N <= THR_C6 && (!evalC2(r) || r.C2 <= t.C2)
        ok &= pass
        @printf io "| %s | %.0f | %.4f | %s | %.4f | %.4f | %.4f | %s |\n" v z r.C1 evalC2(r) ? @sprintf("%.4f", r.C2) : @sprintf("n/e (%d)", r.M_ref) r.C4 r.C5 r.C6N pass ? "pass" : "FAIL"
    end
    q3[v] = ok
end
println(io, "\nQ3 (absolute vs parent): ", join(("$v=$(q3[v] ? "PASS" : "FAIL")" for v in VARS if haskey(q3, v)), ", "))
println(io, "\nQ4 (relative: H3 <= max(1.5 x H2, 0.25 x thr), H2 against the parent):\n")
for (vn, vc) in (("H3", "H2"), ("H5", "H2b"))
    (haskey(runs, vc) && haskey(runs, vn)) || continue
    ok = true; bad = String[]
    for z in OUT_Z
        r = get_(vn, z); r2 = get_(vc, z); t = THR[z]
        for (nm, a_, b, th) in (("C1", r.C1, r2.C1, t.C1), ("C4", r.C4, r2.C4, t.C4), ("C5", r.C5, r2.C5, THR_C5), ("C6N", r.C6N, r2.C6N, THR_C6), ("C2", r.C2, r2.C2, t.C2))
            nm == "C2" && !evalC2(r) && continue
            (a_ <= max(1.5b, 0.25th)) || (ok = false; push!(bad, @sprintf("%s z=%.0f %.4g vs %s %.4g", nm, z, a_, vc, b)))
        end
    end
    println(io, "* $vn vs $vc: ", ok ? "PASS" : "FAIL (" * join(bad, "; ") * ")")
end
println(io, "\nAgainst the all-fine control H1 (same ICs, same code: isolates the effect of merging; C* = H_v vs H1):\n")
println(io, "| variant | z | C1 | C2 | C4 | C5 | C6 |\n|---|---|---|---|---|---|---|")
for v in VARS, z in OUT_Z
    (v == CTRL || !haskey(runs, v)) && continue
    r = get_(v, z); @printf io "| %s | %.0f | %.4f | %.4f | %.4f | %.4f | %.4f |\n" v z r.rel.C1 r.rel.C2 r.rel.C4 r.rel.C5 r.rel.C6
end
println(io, "\nQ8 (H_v vs the all-fine control H1, thresholds as Q3): ", join((let ok = all(z -> (r = get_(v, z); t = THR[z]; r.rel.C1 <= t.C1 && r.rel.C4 <= t.C4 && r.rel.C5 <= THR_C5 && r.rel.C6 <= THR_C6 && (!evalC2(r) || r.rel.C2 <= t.C2)), OUT_Z); "$v=$(ok ? "PASS" : "FAIL")" end for v in VARS if v != CTRL && haskey(runs, v) && haskey(runs, CTRL)), ", "))
println(io, "\nContamination (coarse = block > 1; about the parent centre):\n")
println(io, "| variant | z | coarse within R200 | within 2 R200 | within R_f (n, mass frac) | nearest coarse [cells] | mass drift |\n|---|---|---|---|---|---|---|")
for v in VARS, z in OUT_Z
    haskey(runs, v) || continue
    r = get_(v, z); @printf io "| %s | %.0f | %d | %d | %d, %.3f | %.2f | %.1e |\n" v z r.n200 r.n2200 r.nfinesph r.ffine r.dmin_cells r.drift
end
println(io, "\nR_200 = $(round(R200 / H_MESH, digits = 2)) cells; R_f = $(RF_CELLS) cells.")
write(joinpath(ADIR, "verdict$(SUF).md"), String(take!(io)))
say("DONE")
