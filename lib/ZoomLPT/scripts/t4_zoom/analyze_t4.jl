# WP-M B3: C1-C6 (t4/metrics.jl = t2a/metrics.jl, T2a definitions) of the T4 zoom runs against the WL parent at z = 30, 25, 20 (thresholds of z = 1, 0.5, 0).
#   julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen analyze_t4.jl [main|diag|all]       CPU only.  Writes WM/t4/analysis/results_<set>.csv
using HDF5, Printf, Statistics, Dates
include(joinpath(@__DIR__, "common_t4.jl")); include(joinpath(@__DIR__, "..", "t4", "metrics.jl"))
const SET = length(ARGS) >= 1 ? ARGS[1] : "main"
rt = load_rtau(); tg = h5open(joinpath(WL, "targets.h5"), "r")
TG = Dict(n => (; qc = read(tg[n]["q_c"]), ids = Int.(read(tg[n]["ids"])), M = read_attribute(tg[n], "M_Msun") * HLITTLE) for n in TARGETS)
rho_mean = RHO_CRIT * OMEGA_M
r200(n) = (3 * TG[n].M / (4π * 200 * rho_mean))^(1 / 3)
jobs = SET == "main" ? [(n, τ, "") for n in TARGETS for τ in TAUS] :
       [(split(f, "_tau")[1], parse(Float64, replace(split(f, "_tau")[2], r"_kc02\.h5$" => "")), "_kc02") for f in sort(readdir(joinpath(RDIR, "diag"))) if endswith(f, "_kc02.h5")]
runfile(n, τ, tag) = joinpath(RDIR, tag == "" ? "main" : "diag", tname(n, τ, tag))
jobs = [j for j in jobs if isfile(runfile(j...))]
say("$(length(jobs)) runs to analyse ($SET)")
function near(X, cf, RN)
    n = size(X, 2); keep = falses(n); half = RN / 2 + 3H_MESH
    Threads.@threads for j in 1:n
        keep[j] = abs(minimg(Float64(X[1, j]) - cf[1], L_BOX)) < half && abs(minimg(Float64(X[2, j]) - cf[2], L_BOX)) < half && abs(minimg(Float64(X[3, j]) - cf[3], L_BOX)) < half
    end
    return Float64.(X[:, keep])
end
# zone-N index sets (lattice ids) come from the run files
rows = NamedTuple[]; lk = ReentrantLock()
runs = Dict(j => h5open(f -> (; ids = Int.(read(f["ids"])), pos = read(f["pos_out"]), nlast = Int(read_attribute(f, "last_step_done")), fail = Int(read_attribute(f, "fail_step"))), runfile(j...), "r") for j in jobs)
for (jz, z) in enumerate(OUT_Z)
    Xp = h5open(f -> read(f["pos"]), joinpath(WL, "parent", @sprintf("snap_z%.1f.h5", z)), "r")        # Float32 3 x N^3
    say("z=$z parent snapshot loaded")
    nxt = Threads.Atomic{Int}(1)
    ws = [Threads.@spawn begin
              while (ji = Threads.atomic_add!(nxt, 1)) <= length(jobs)
                  (n, τ, tag) = jobs[ji]; R = runs[jobs[ji]]; RN = rt[(n, τ)]
                  idxN = R.ids
                  mask = falses(NP^3); mask[TG[n].ids] .= true; idsmask = mask[idxN]
                  XNp = Float64.(Xp[:, idxN]); XNr = R.pos[:, :, jz]
                  cf = shrinking_sphere(XNp[:, idsmask], L_BOX)
                  X6p = near(Xp, cf, RN)
                  m = target_metrics(; run = (XN = XNr, X6 = XNr), ref = (XN = XNp, X6 = X6p), ids_mask = idsmask, L = L_BOX, h = H_MESH, R_N = RN, R200 = r200(n))
                  mN = target_metrics(; run = (XN = XNr, X6 = XNr), ref = (XN = XNp, X6 = XNp), ids_mask = idsmask, L = L_BOX, h = H_MESH, R_N = RN, R200 = r200(n))
                  lock(lk) do
                      push!(rows, (; z, name = n, τ, tag, RN, nN = length(idxN), C1 = m.C1, C2 = m.C2, C3 = m.C3, C3d = m.C3d, C4 = m.C4, C5 = m.C5, C6 = m.C6, C6N = mN.C6, M_run = m.M_run, M_ref = m.M_ref, fail = R.fail))
                  end
              end
          end for _ in 1:min(8, Threads.nthreads())]
    foreach(wait, ws)
    Xp = nothing; GC.gc()
end
sort!(rows; by = r -> (r.name, r.τ, -r.z))
open(joinpath(ADIR, "results_$(SET).csv"), "w") do io
    println(io, "target,tau,tag,z,R_N,n_zoneN,C1_h,C2,C3,C3diag,C4_h,C5_h,C6_frozen,C6_zoneN_only,M_run,M_ref,diverged")
    for r in rows
        @printf io "%s,%.1f,%s,%.0f,%.6g,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d,%d,%d\n" r.name r.τ r.tag r.z r.RN r.nN r.C1 r.C2 r.C3 r.C3d r.C4 r.C5 r.C6 r.C6N r.M_run r.M_ref r.fail
    end
end
say("DONE")
