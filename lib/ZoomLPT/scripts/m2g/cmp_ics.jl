# Compare two DM ICs written by ics_write.jl (same dense layout): per tier level rel rms of (x - q) and of p, plus max rel diff, over the particles of each level.
#   julia -t 16 cmp_ics.jl <ics A dir> <ics B dir>
using ZoomLPT, Printf, Statistics
A = ZoomLPT.read_deep_zoom_ics(joinpath(ARGS[1], "ics.h5")); B = ZoomLPT.read_deep_zoom_ics(joinpath(ARGS[2], "ics.h5"))
size(A.xrel) == size(B.xrel) || error("layouts differ")
dxA = A.xrel .- A.q; dxB = B.xrel .- B.q
function stat(a, b, idx)
    # frame-relative fields: remove the V-weighted particle-set mean? (both written frame-relative to the finest particle nearest q_ref); report raw and mean-removed
    d = a[:, idx] .- b[:, idx]; m = mean(a[:, idx]; dims=2); dm = d .- mean(d; dims=2)
    return sqrt(sum(abs2, d) / sum(abs2, a[:, idx] .- m)), sqrt(sum(abs2, dm) / sum(abs2, a[:, idx] .- m))
end
@printf("%-6s %9s | %-26s | %-26s\n", "level", "N", "x-q : rel rms (raw, mean-removed)", "p : rel rms (raw, mean-removed)")
worst = 0.0
for l in sort(unique(A.level))
    idx = findall(==(l), A.level); sx = stat(dxA, dxB, idx); sp = stat(A.prel, B.prel, idx); global worst = max(worst, sx[2], sp[2])
    @printf("L%-5d %9d | %.3e  %.3e      | %.3e  %.3e\n", l, length(idx), sx..., sp...)
end
@printf("worst mean-removed rel rms %.3e\n", worst)
