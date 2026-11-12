using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "..", "t4", "common.jl")); include(joinpath(@__DIR__, "..", "t4", "metrics.jl"))
tg = h5open(joinpath(WL, "targets.h5"), "r")
qc = read(tg["B1"]["q_c"]); ids = Int.(read(tg["B1"]["ids"]))
println(keys(tg["B1"]), " ", attrs(tg["B1"]) |> keys)
s = lagr_radii(qc, L_BOX, NP)
sid = s[ids]
println("n ids=", length(ids), "  q_c=", qc)
for q in (0.5, 0.9, 0.99, 1.0); @printf("s quantile %.2f: %.3f cells (%.2f kpc/h)\n", q, quantile(sid, q)/H_MESH, 1e3*quantile(sid, q)); end
for r in (6,8,10,12,14,16,20,29.4); @printf("N(s<%.1f cells)=%d  frac ids inside=%.3f\n", r, count(<(r*H_MESH), s), count(<(r*H_MESH), sid)/length(ids)); end
