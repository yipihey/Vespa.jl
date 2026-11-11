# WP-L: chaos amplification at full (hi+lo, Float64) precision at z = 20: parent vs parent rerun (GPU atomics non-determinism),
# parent vs perturbed, and the Float32-snapshot quantisation.   usage: julia -t 8 --project=... chaos_f64.jl
using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "common.jl"))
rd(d) = h5open(f -> read(f["x"]), joinpath(WL, d, "final_x64.h5"), "r")
function stats(a, b, tag)
    n = size(a, 2); d = a .- b; d .-= L_BOX .* round.(d ./ L_BOX)
    r = vec(sqrt.(sum(abs2, d; dims = 1))) ./ H_MESH
    @printf "%-28s rms|dx| = %.3e h  median = %.3e h  99.9%% = %.3e h  max = %.3e h\n" tag sqrt(mean(abs2, r)) median(r) quantile(r[1:7:end], 0.999) maximum(r)
end
Xp = rd("parent_f64"); Xc = rd("chaos_f64")
X0 = h5open(f -> read(f["pos"]), joinpath(WL, "parent", "snap_z20.0.h5"), "r")           # first parent run, Float32 snapshot
stats(Xp, Xc, "parent_f64 vs chaos_f64:")
stats(Xp, Float64.(X0), "parent_f64 vs parent(F32 snap):")
stats(Float64.(Float32.(Xp) .* 1.0), Xp, "F32 rounding of parent_f64:")
