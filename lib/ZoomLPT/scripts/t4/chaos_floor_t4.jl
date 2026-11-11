# WP-L step 6: chaos floor = C1-C6 (metrics.jl, ADR-0007 T2a definitions) between the parent run and the perturbed parent run
# (initial positions + U(+-1e-6 h_mesh)), at z = 30, 25, 20 (thresholds of z = 1, 0.5, 0), for every target and every tau (R_N = r_tau).
# usage: julia -t 8 --project=lib/ZoomLPT/scripts/t4 chaos_floor_t4.jl [other_dir=chaos] [tag=chaos]
using HDF5, Printf, Statistics, Dates, DelimitedFiles
include(joinpath(@__DIR__, "common.jl")); include(joinpath(@__DIR__, "metrics.jl"))
const OD = length(ARGS) >= 1 ? ARGS[1] : "chaos"; const TAG = length(ARGS) >= 2 ? ARGS[2] : "chaos"
rd(dir, z) = h5open(f -> read(f["pos"]), joinpath(WL, dir, @sprintf("snap_z%.1f.h5", z)), "r")      # Float32 3 x N^3
rt = readdlm(joinpath(WL, "rtau.csv"), ',', header = true)[1]
tg = h5open(joinpath(WL, "targets.h5"), "r"); names = sort(collect(keys(tg)))
rho_mean = RHO_CRIT * OMEGA_M                                  # h^2 Msun / Mpc^3 (comoving)
THR = Dict(30.0 => (C1 = 0.1, C2 = 0.01, C3 = 0.02, C4 = 0.1, C5 = 0.1, C6 = 0.02), 25.0 => (C1 = 0.1, C2 = 0.01, C3 = 0.02, C4 = 0.1, C5 = 0.1, C6 = 0.02),
           20.0 => (C1 = 0.25, C2 = 0.03, C3 = 0.05, C4 = 0.5, C5 = 0.1, C6 = 0.02))
# Lagrangian zone-N index sets per (target, tau)
function zone(qc, RN)
    s = lagr_radii(qc, L_BOX, NP); return findall(<(RN), s)
end
zones = Dict{Tuple{String,Float64},Vector{Int}}()
for n in names
    qc = read(tg[n]["q_c"]); s = lagr_radii(qc, L_BOX, NP)
    for τ in [0.4, 0.5, 0.6, 0.7]
        r = rt[findfirst(i -> rt[i, 1] == n && rt[i, 6] == τ, 1:size(rt, 1)), 7]
        zones[(n, τ)] = findall(<(r), s)
    end
end
rows = NamedTuple[]
function near(X, cf, RN)
    n = size(X, 2); keep = falses(n); half = RN / 2 + 3H_MESH
    Threads.@threads for j in 1:n
        keep[j] = abs(minimg(Float64(X[1, j]) - cf[1], L_BOX)) < half && abs(minimg(Float64(X[2, j]) - cf[2], L_BOX)) < half && abs(minimg(Float64(X[3, j]) - cf[3], L_BOX)) < half
    end
    return Float64.(X[:, keep])
end
for z in OUT_Z
    Xp = rd("parent", z); Xc = rd(OD, z)
    mx = 0.0
    for j in 1:4:size(Xp, 2), k in 1:3; mx = max(mx, abs(minimg(Float64(Xp[k, j]) - Float64(Xc[k, j]), L_BOX))); end
    @printf "z=%.0f: snapshots read; max |dx| over every 4th particle = %.3e h_mesh\n" z mx / H_MESH; flush(stdout)
    for n in names
        g = tg[n]; ids = Int.(read(g["ids"])); M = attrs(g)["M_Msun"] * HLITTLE
        R200 = (3 * M / (4π * 200 * rho_mean))^(1 / 3)
        for τ in [0.4, 0.5, 0.6, 0.7]
            idxN = zones[(n, τ)]; RN = rt[findfirst(i -> rt[i, 1] == n && rt[i, 6] == τ, 1:size(rt, 1)), 7]
            mask = falses(NP^3); mask[ids] .= true; idsmask = mask[idxN]
            XNp, XNc = Float64.(Xp[:, idxN]), Float64.(Xc[:, idxN])
            cf = shrinking_sphere(XNp[:, idsmask], L_BOX)
            mN = target_metrics(; run = (XN = XNc, X6 = XNc), ref = (XN = XNp, X6 = XNp), ids_mask = idsmask, L = L_BOX, h = H_MESH, R_N = RN, R200)
            mF = target_metrics(; run = (XN = XNc, X6 = near(Xc, cf, RN)), ref = (XN = XNp, X6 = near(Xp, cf, RN)), ids_mask = idsmask, L = L_BOX, h = H_MESH, R_N = RN, R200)
            push!(rows, (; z, name = n, τ, RN, nN = length(idxN), nid = count(idsmask), R200, C1 = mN.C1, C2 = mN.C2, C3 = mN.C3, C3d = mN.C3d, C4 = mN.C4, C5 = mN.C5, C6N = mN.C6, C6F = mF.C6, M_ref = mN.M_ref, M_run = mN.M_run))
            @printf "  %s tau=%.1f z=%.0f: nN=%d C1=%.2e C2=%.2e C4=%.2e C5=%.2e C6N=%.2e C6F=%.2e\n" n τ z length(idxN) mN.C1 mN.C2 mN.C4 mN.C5 mN.C6 mF.C6; flush(stdout)
        end
    end
    Xp = Xc = nothing; GC.gc()
end
open(joinpath(WL, "$(TAG)_floor.csv"), "w") do io
    println(io, "z,target,tau,R_N,n_zoneN,n_ids,R200m_analytic,C1_h,C2,C3,C3diag,C4_h,C5_h,C6_Nonly,C6_fullbox,M_ref,M_run")
    for r in rows
        @printf io "%.0f,%s,%.1f,%.6g,%d,%d,%.4g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d,%d\n" r.z r.name r.τ r.RN r.nN r.nid r.R200 r.C1 r.C2 r.C3 r.C3d r.C4 r.C5 r.C6N r.C6F r.M_ref r.M_run
    end
end
println("wrote ", joinpath(WL, "$(TAG)_floor.csv"))
