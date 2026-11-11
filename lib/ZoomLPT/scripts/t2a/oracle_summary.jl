# Summary of the stored oracle files: zone sizes, R_valid margin, R_proj, frame-centre vs parent zone-N COM, file sizes.
using HDF5, Printf, LinearAlgebra, Statistics
include(joinpath(@__DIR__, "common.jl"))
files = sort(filter(f -> endswith(f, ".h5"), readdir(joinpath(WG, "oracle"); join = true)))
println("| file | R_N | R_S | nN | nS | R_valid/R_N min | R_proj range | max abs(x_c - COM_N) [h] (z=0) | size MB |")
println("|---|---|---|---|---|---|---|---|---|")
tot = 0.0
for p in files
    h5open(p, "r") do h
        RN = read_attribute(h, "R_N"); RS = read_attribute(h, "R_S")
        nS = length(read(h["S_idx"])); nN = length(read(h["N_idx"]))
        Rv = read(h["R_valid"]); Rp = read(h["R_proj"]); xc = read(h["xc"]); com = read(h["N_com"])
        dr = [norm(xc[:, k] .- com[:, k]) / H_MESH for k in axes(xc, 2)]
        sz = filesize(p) / 1e6; global tot += sz
        @printf "| %s | %.1f | %.1f | %d | %d | %.2f | %.0f-%.0f | %.3f (max %.3f) | %.0f |\n" basename(p) RN RS nN nS minimum(Rv) / RN minimum(Rp) maximum(Rp) dr[end] maximum(dr) sz
    end
end
@printf "total %.1f GB\n" tot / 1e3
