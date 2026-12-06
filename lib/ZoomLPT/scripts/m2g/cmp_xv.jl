# Compare the x, v (box units) of the tier particles of two per-level dumps (each with its own noise/meta dir): per level rel rms of the difference.
# The V-weight-free frame constant (level-wise mean) is kept (raw) AND removed (mean-removed); the particle layout is the dense one.
#   julia -t 16 cmp_xv.jl <dense dir> <meta dir A> <xv dir A> <meta dir B> <xv dir B>
using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "ics_common.jl"))
dense, mA, xA, mB, xB = ARGS[1:5]; cA = length(ARGS) >= 6 ? ARGS[6] : "fine"; cB = length(ARGS) >= 7 ? ARGS[7] : "fine"      # covered-cell mode of each dump: "fine" (host recursion) | "mg" (as written)
d = dense_cells(joinpath(dense, "ics.h5")); XA, VA = gather_xv(read_m2g_meta(mA), d, xA; cmode=cA); XB, VB = gather_xv(read_m2g_meta(mB), d, xB; cmode=cB)
function st(a, b, idx)
    da = a[:, idx]; db = b[:, idx]; df = da .- db
    sp = sum(abs2, da .- mean(da; dims=2))        # spread of the level's values about their mean (the frame constant is removed by ics_write: bulk = value at the particle nearest q_ref)
    mr = sqrt(sum(abs2, df .- mean(df; dims=2)))
    return sqrt(sum(abs2, df) / sum(abs2, da)), mr / sqrt(sum(abs2, da)), mr / sqrt(sp)
end
@printf("%-5s %9s | x: raw/rms  mean-removed/rms  mean-removed/spread | v: same   (rms of the level values; spread = rms about the level mean; the frame constant is removed by ics_write)\n", "lev", "N")
w = 0.0
for l in sort(unique(d.lev))
    idx = findall(==(l), d.lev); sx = st(XA, XB, idx); sv = st(VA, VB, idx); global w = max(w, sx[2], sv[2])
    @printf("L%-4d %9d | %.3e %.3e %.3e | %.3e %.3e %.3e\n", l, length(idx), sx..., sv...)
end
@printf("worst mean-removed / rms %.3e\n", w)
