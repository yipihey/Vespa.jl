# P9 step 3 (CPU): C1-C6 (t4/metrics.jl = t2a/metrics.jl, T2a definitions) of the tier hybrids H2/H3/H4 (+ the T4 all-fine zoom ALL) against the WL parent at z = 30, 25, 20,
# contamination, particle counts; verdict against the criteria frozen in CRITERIA_FROZEN.md.
#   julia -t 16 --project=$P9ENV analyze_tiers.jl [variants...]
using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "common9.jl")); include(joinpath(@__DIR__, "..", "t4", "metrics.jl"))
const PFX = get(ENV, "P9_PFX", "run_"); const SUF = get(ENV, "P9_SUF", "")      # P9b: P9_PFX=bamr_ analyses the BlockAMR runs
const VARS = isempty(ARGS) ? (PFX == "run_" ? ["H2", "H3", "H4", "ALL"] : ["H1", "H2", "H3", "H4"]) : ARGS
const THR = Dict(30.0 => (C1 = 0.1, C2 = 0.01, C4 = 0.1), 25.0 => (C1 = 0.1, C2 = 0.01, C4 = 0.1), 20.0 => (C1 = 0.25, C2 = 0.03, C4 = 0.5))
const THR_C5 = 0.1; const THR_C6 = 0.02
tg = h5open(joinpath(WL, "targets.h5"), "r")
qc = read(tg["B1"]["q_c"]); idsT = Int.(read(tg["B1"]["ids"])); MT = read_attribute(tg["B1"], "M_Msun") * HLITTLE
rho_mean = RHO_CRIT * OMEGA_M; R200 = (3 * MT / (4π * 200 * rho_mean))^(1 / 3)
RT = load_rt()
say(@sprintf("B1: R_200 = %.5f (%.2f cells), R_f = %.5f, R_T = %.5f", R200, R200 / H_MESH, RF, RT))
maskT = falses(NP^3); maskT[idsT] .= true
sL = lagr_radii(qc, L_BOX, NP)
# run data
runs = Dict{String,NamedTuple}()
for v in VARS
    if v == "ALL"
        f = joinpath(WM, "t4", "runs", "main", "B1_tau0.4.h5")
        h5open(f, "r") do h
            ids = Int.(read(h["ids"])); pos = Float32.(read(h["pos_out"]))
            runs[v] = (; pos, size = ones(Int8, length(ids)), lid = ids, V = fill(H_MESH^3, length(ids)), nlast = Int(read_attribute(h, "last_step_done")), fail = Int(read_attribute(h, "fail_step")),
                       ms = 1e3 * read_attribute(h, "wall_run_s") / 200, mesh = Int(haskey(attrs(h), "mesh_N") ? read_attribute(h, "mesh_N") : read_attribute(h, "NB")), mem = read_attribute(h, "gpu_mem_gib"), nS = length(read(h["a"])) * 0)
        end
    else
        f = joinpath(RDIR, "$(PFX)$v$(TAG)$(SUF).h5")
        isfile(f) || (say("missing $f"); continue)
        h5open(f, "r") do h
            runs[v] = (; pos = read(h["pos_out"]), size = read(h["size"]), lid = Int.(read(h["lid"])), V = read(h["V"]), nlast = Int(read_attribute(h, "last_step_done")), fail = Int(read_attribute(h, "fail_step")),
                       ms = 1e3 * read_attribute(h, "wall_run_s") / 200, mesh = Int(haskey(attrs(h), "mesh_N") ? read_attribute(h, "mesh_N") : read_attribute(h, "NB")), mem = read_attribute(h, "gpu_mem_gib"), nS = haskey(attrs(h), "nS_elements") ? Int(read_attribute(h, "nS_elements")) : 0)
        end
    end
end
function cic_nodes_w(X, w, c, R, L, h)
    nloc = ceil(Int, R / h) + 3; i0 = round.(Int, c ./ h); M = 2nloc + 1
    rho = zeros(M, M, M)
    for j in axes(X, 2)
        u = ntuple(k -> minimg(X[k, j] - (i0[k] - nloc) * h, L) / h, 3)
        all(k -> 0 <= u[k] < M - 1, 1:3) || continue
        f = ntuple(k -> floor(Int, u[k]), 3); ww = ntuple(k -> u[k] - f[k], 3)
        for dz in 0:1, dy in 0:1, dx in 0:1
            rho[f[1]+dx+1, f[2]+dy+1, f[3]+dz+1] += w[j] * (dx == 0 ? 1 - ww[1] : ww[1]) * (dy == 0 ? 1 - ww[2] : ww[2]) * (dz == 0 ? 1 - ww[3] : ww[3])
        end
    end
    vals = Float64[]
    for k in 1:M, j in 1:M, i in 1:M
        d = ntuple(l -> minimg((i0[l] - nloc + ((i, j, k)[l] - 1)) * h - c[l], L), 3)
        sqrt(d[1]^2 + d[2]^2 + d[3]^2) < R && push!(vals, rho[i, j, k])
    end
    return vals
end
near_idx(X, c, half) = findall(j -> all(k -> abs(minimg(X[k, j] - c[k], L_BOX)) < half, 1:3), 1:size(X, 2))
rows = NamedTuple[]
for (jz, z) in enumerate(OUT_Z)
    Xp = h5open(f -> read(f["pos"]), joinpath(WL, "parent", @sprintf("snap_z%.1f.h5", z)), "r")
    say("z=$z parent loaded")
    for v in VARS
        haskey(runs, v) || continue
        R = runs[v]
        fi = findall(j -> R.size[j] == 1 && sL[R.lid[j]] < RF, eachindex(R.lid))
        lidf = R.lid[fi]
        XNr = Float64.(R.pos[:, fi, jz]); XNp = Float64.(Xp[:, lidf]); mask = maskT[lidf]
        cf = shrinking_sphere(XNp[:, mask], L_BOX)
        # frozen zone-N variant of C6: fine-tier particles of run and parent
        m = target_metrics(; run = (XN = XNr, X6 = XNr), ref = (XN = XNp, X6 = XNp), ids_mask = mask, L = L_BOX, h = H_MESH, R_N = RF, R200 = R200)
        # all-particle C6 (V-weighted run density vs the full parent field)
        Xall = Float64.(R.pos[:, :, jz]); sel = near_idx(Xall, cf, RF / 2 + 3H_MESH)
        vr = cic_nodes_w(Xall[:, sel], R.V[sel] ./ H_MESH^3, cf, RF / 2, L_BOX, H_MESH)
        vf = cic_sphere_nodes(Float64.(Xp[:, near_idx(Xp, cf, RF / 2 + 3H_MESH)]), cf, RF / 2, L_BOX, H_MESH)
        C6all = ks_stat(vr, vf)
        # contamination about the PARENT centre: coarse = block size > 1
        d = [sqrt(sum(k -> minimg(Xall[k, j] - cf[k], L_BOX)^2, 1:3)) for j in 1:size(Xall, 2)]
        coarse = R.size .> 1
        frac(r) = (mt = sum(R.V[d .< r]); mt > 0 ? sum(R.V[(d .< r) .& coarse]) / mt : 0.0)
        ncoarse(r) = count((d .< r) .& coarse)
        dmin = any(coarse) ? minimum(d[coarse]) : NaN
        push!(rows, (; v, z, nP = length(R.V), nfine = length(fi), C1 = m.C1, C2 = m.C2, C4 = m.C4, C5 = m.C5, C6N = m.C6, C6all, M_run = m.M_run, M_ref = m.M_ref,
                     f200 = frac(R200), f2200 = frac(2R200), ffine = frac(RF), n200 = ncoarse(R200), n2200 = ncoarse(2R200), nfinesph = ncoarse(RF), dmin_cells = dmin / H_MESH,
                     fail = R.fail, ms = R.ms, mesh = R.mesh, mem = R.mem))
    end
    Xp = nothing; GC.gc()
end
sort!(rows; by = r -> (r.v, -r.z))
open(joinpath(ADIR, "results$(TAG)$(PFX == "run_" ? "" : "_bamr")$(SUF).csv"), "w") do io
    println(io, "variant,z,n_particles,n_fine,C1_h,C2,C4_h,C5_h,C6_zoneN,C6_all,M_run,M_ref,coarse_frac_R200,coarse_frac_2R200,coarse_frac_fine_sphere,n_coarse_R200,n_coarse_2R200,n_coarse_finesphere,nearest_coarse_cells,diverged,ms_per_step,mesh_N,gpu_gib")
    for r in rows
        @printf io "%s,%.0f,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d,%d,%.4g,%.4g,%.4g,%d,%d,%d,%.4g,%d,%.4g,%d,%.3g\n" r.v r.z r.nP r.nfine r.C1 r.C2 r.C4 r.C5 r.C6N r.C6all r.M_run r.M_ref r.f200 r.f2200 r.ffine r.n200 r.n2200 r.nfinesph r.dmin_cells r.fail r.ms r.mesh r.mem
    end
end
# verdict
get_(v, z) = first(r for r in rows if r.v == v && r.z == z)
evalC2(r) = r.M_ref >= 10
io = IOBuffer()
println(io, "# P9 verdict (criteria in CRITERIA_FROZEN.md), R_f = $(RF_CELLS) cells$(isempty(TAG) ? "" : " [POST HOC fine-radius scan, not frozen]")\n")
println(io, "| variant | z | C1 [h] | C2 | C4 [h] | C5 [h] | C6 zone-N | C6 all | P1 abs |")
println(io, "|---|---|---|---|---|---|---|---|---|")
p1 = Dict{String,Bool}()
for v in VARS
    haskey(runs, v) || continue
    ok = true
    for z in OUT_Z
        r = get_(v, z); t = THR[z]
        pass = r.C1 <= t.C1 && r.C4 <= t.C4 && r.C5 <= THR_C5 && r.C6N <= THR_C6 && (!evalC2(r) || r.C2 <= t.C2)
        ok &= pass
        @printf io "| %s | %.0f | %.4f | %s | %.4f | %.4f | %.4f | %.4f | %s |\n" v z r.C1 evalC2(r) ? @sprintf("%.4f", r.C2) : @sprintf("n/e (%d)", r.M_ref) r.C4 r.C5 r.C6N r.C6all pass ? "pass" : "FAIL"
    end
    p1[v] = ok
end
println(io, "\nP1 (absolute) per variant: ", join(("$v=$(p1[v] ? "PASS" : "FAIL")" for v in VARS if haskey(p1, v)), ", "))
println(io, "\nP2 (relative to H2: value <= max(1.5 x H2, 0.25 x thr)):\n")
p2 = Dict{String,Bool}()
if haskey(runs, "H2")
    for v in ("H3", "H4")
        haskey(runs, v) || continue
        ok = true; bad = String[]
        for z in OUT_Z
            r = get_(v, z); r2 = get_("H2", z); t = THR[z]
            for (nm, a, b, th) in (("C1", r.C1, r2.C1, t.C1), ("C4", r.C4, r2.C4, t.C4), ("C5", r.C5, r2.C5, THR_C5), ("C6N", r.C6N, r2.C6N, THR_C6), ("C2", r.C2, r2.C2, t.C2))
                nm == "C2" && !evalC2(r) && continue
                (a <= max(1.5b, 0.25th)) || (ok = false; push!(bad, @sprintf("%s z=%.0f %.4g vs H2 %.4g", nm, z, a, b)))
            end
        end
        p2[v] = ok
        println(io, "* $v: ", ok ? "PASS" : "FAIL (" * join(bad, "; ") * ")")
    end
end
println(io, "\nP4 contamination (coarse = block size > 1; about the parent centre):\n")
println(io, "| variant | z | coarse particles within R200 | within 2 R200 | within fine sphere R_f (n, mass frac) | nearest coarse [cells] |")
println(io, "|---|---|---|---|---|---|")
for v in VARS, z in OUT_Z
    haskey(runs, v) || continue
    r = get_(v, z)
    @printf io "| %s | %.0f | %d | %d | %d, %.3f | %.2f |\n" v z r.n200 r.n2200 r.nfinesph r.ffine r.dmin_cells
end
println(io, "\nR_200 = $(round(R200 / H_MESH, digits = 2)) cells; R_f = $(RF_CELLS) cells.")
write(joinpath(ADIR, "verdict$(TAG)$(PFX == "run_" ? "" : "_bamr")$(SUF).md"), String(take!(io)))
say("DONE")
