# Compare the x, v (box units) of the tier particles of two per-level dumps (each with its own noise/meta dir): per level rel rms of the difference.
# The V-weight-free frame constant (level-wise mean) is kept (raw) AND removed (mean-removed); the particle layout is the dense one.
#   julia -t 16 cmp_xv.jl <dense dir> <meta dir A> <xv dir A> <meta dir B> <xv dir B>
using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "ics_common.jl"))
dense, mA, xA, mB, xB = ARGS[1:5]
d = dense_cells(joinpath(dense, "ics.h5")); XA, VA = gather_xv(read_m2g_meta(mA), d, xA); XB, VB = gather_xv(read_m2g_meta(mB), d, xB)
function st(a, b, idx)
    da = a[:, idx]; db = b[:, idx]; df = da .- db
    return sqrt(sum(abs2, df) / sum(abs2, da)), sqrt(sum(abs2, df .- mean(df; dims=2)) / sum(abs2, da)), maximum(abs, df) / sqrt(sum(abs2, da) / length(da))
end
@printf("%-5s %9s | x: raw  mean-removed  max/rms | v: raw  mean-removed  max/rms   (rel to rms of the level's values)\n", "lev", "N")
w = 0.0
for l in sort(unique(d.lev))
    idx = findall(==(l), d.lev); sx = st(XA, XB, idx); sv = st(VA, VB, idx); global w = max(w, sx[1], sv[1])
    @printf("L%-4d %9d | %.3e %.3e %.3e | %.3e %.3e %.3e\n", l, length(idx), sx..., sv...)
end
@printf("worst raw rel rms %.3e\n", w)
