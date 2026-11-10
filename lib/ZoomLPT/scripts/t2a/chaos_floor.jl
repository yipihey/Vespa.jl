# T2a / WP-G step 7: chaos floor = C1-C6 between the parent run and the perturbed parent (initial positions + U(+-1e-6 h_mesh)),
# at z = 1, 0.5, 0, for every target and B in {5,10,15} (primary B = 10).  Uses metrics.jl.  No oracle/zoom involved.
# usage: julia -t 8 --project=<env> chaos_floor.jl [parent_dir=parent] [other_dir=chaos] [tag=chaos]
using HDF5, Printf, Statistics, Dates
include(joinpath(@__DIR__, "common.jl")); include(joinpath(@__DIR__, "metrics.jl"))
const PD = length(ARGS) >= 1 ? ARGS[1] : "parent"; const OD = length(ARGS) >= 2 ? ARGS[2] : "chaos"
const TAG = length(ARGS) >= 3 ? ARGS[3] : "chaos"
const F64 = get(ENV, "T2A_F64", "0") == "1"      # z = 0 only, from the Float64 final positions (final_x64.h5) instead of the Float32 snapshot
rd(dir, z) = F64 ? h5open(f -> read(f["x"]), joinpath(WG, dir, "final_x64.h5"), "r") :
             h5open(f -> Float64.(read(f["pos"])), joinpath(WG, dir, @sprintf("snap_z%.1f.h5", z)), "r")
tg = h5open(joinpath(WG, "targets.h5"), "r")
names = sort(collect(keys(tg)))
rows = NamedTuple[]
for z in (F64 ? [0.0] : OUT_Z)
    Xp = rd(PD, z); Xc = rd(OD, z)
    @printf "z=%.1f: snapshots read; max |dx| over ALL particles = %.3e h_mesh\n" z maximum(abs, [minimg(Xp[k, j] - Xc[k, j], L_BOX) for k in 1:3, j in 1:4:size(Xp, 2)]) / H_MESH
    for n in names
        g = tg[n]; qc = read(g["q_c"]); RL = read_attribute(g, "R_L"); R200 = read_attribute(g, "R200m")
        s = lagr_radii(qc, L_BOX, NP)
        ids = Int.(read(g["ids"]))
        for B in BS
            RN = RL + B; idxN = findall(<(RN), s)
            mask = falses(NP^3); mask[ids] .= true
            idsmask = mask[idxN]
            XNp, XNc = Xp[:, idxN], Xc[:, idxN]
            # C6 samples: (a) zone-N particles only (what a zoom provides), (b) all particles of the box (truth)
            cf = shrinking_sphere(XNp[:, idsmask], L_BOX)
            function near(X)
                keep = [all(k -> abs(minimg(X[k, j] - cf[k], L_BOX)) < RN / 2 + 3H_MESH, 1:3) for j in 1:size(X, 2)]
                return X[:, keep]
            end
            mN = target_metrics(; run = (XN = XNc, X6 = XNc), ref = (XN = XNp, X6 = XNp), ids_mask = idsmask, L = L_BOX, h = H_MESH, R_N = RN, R200)
            mF = target_metrics(; run = (XN = XNc, X6 = near(Xc)), ref = (XN = XNp, X6 = near(Xp)), ids_mask = idsmask, L = L_BOX, h = H_MESH, R_N = RN, R200)
            push!(rows, (; z, name = n, B, kind = startswith(n, "halo") ? :halo : :random, nN = length(idxN), nid = count(idsmask),
                         C1 = mN.C1, C2 = mN.C2, C3 = mN.C3, C3d = mN.C3d, C4 = mN.C4, C5 = mN.C5, C6N = mN.C6, C6F = mF.C6, M_ref = mN.M_ref, M_run = mN.M_run))
        end
    end
end
open(joinpath(WG, "$(TAG)_floor.csv"), "w") do io
    println(io, "z,target,B,kind,n_zoneN,n_ids,C1_h,C2,C3,C3diag,C4_h,C5_h,C6_Nonly,C6_fullbox,M_ref,M_run")
    for r in rows
        @printf io "%.1f,%s,%d,%s,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d,%d\n" r.z r.name r.B r.kind r.nN r.nid r.C1 r.C2 r.C3 r.C3d r.C4 r.C5 r.C6N r.C6F r.M_ref r.M_run
    end
end
# summary: median over the 10 halos per (z, B); and the 5 random points
function med(v); v = filter(isfinite, v); isempty(v) ? NaN : median(v); end
io = IOBuffer()
println(io, "| z | B | C1 [h] | C2 | C3 (frozen) | C3 diag [h,8h] | C4 [h] | C5 [h] | C6 (zone-N particles) | C6 (all particles) |")
println(io, "|---|---|---|---|---|---|---|---|---|---|")
for kind in (:halo, :random), B in BS, z in (F64 ? [0.0] : reverse(OUT_Z))
    sel = filter(r -> r.kind == kind && r.B == B && r.z == z, rows)
    @printf(io, "| %s z=%.1f | %d | %.2e | %.2e | %.2e | %.2e | %.2e | %.2e | %.2e | %.2e |\n", kind, z, B, med([r.C1 for r in sel]), med([r.C2 for r in sel]), med([r.C3 for r in sel]),
            med([r.C3d for r in sel]), med([r.C4 for r in sel]), med([r.C5 for r in sel]), med([r.C6N for r in sel]), med([r.C6F for r in sel]))
end
write(joinpath(WG, "$(TAG)_floor_summary.md"), String(take!(io)))
println(read(joinpath(WG, "$(TAG)_floor_summary.md"), String))
