# IC-fast: delta of two MUSIC runs with different patch layouts (per-level vs global padding) on the cells common to both, per level; and near the target.
#   julia --project=../p10 delta_overlap.jl a/ic.hdf5 b/ic.hdf5 lmin_compare
using ZoomLPT, Printf, Statistics
const DD = ZoomLPT.DeepDisp
fa, fb = ARGS[1], ARGS[2]; lc = parse(Int, ARGS[3])
sh(f) = ZoomLPT.music_domain_shift(joinpath(dirname(f), "music.conf_log.txt"))
A = DD.read_deep(fa, sh(fa), 9); B = DD.read_deep(fb, sh(fb), 9)
for (a, b) in zip(A, B)
    a.l < lc && continue
    nl = Int64(2)^a.l
    lo = ntuple(d -> max(a.start[d], b.start[d]), 3); hi = ntuple(d -> min(a.start[d] + a.n[d], b.start[d] + b.n[d]), 3)   # (no wrap at these levels)
    ia = ntuple(d -> lo[d]-a.start[d]+1:hi[d]-a.start[d], 3); ib = ntuple(d -> lo[d]-b.start[d]+1:hi[d]-b.start[d], 3)
    da = a.δ[ia...]; db = b.δ[ib...]; d = da .- db
    # central half of the common block (around the target, away from either run's patch edges)
    q = ntuple(d_ -> (n = size(d, d_); n÷4+1:n-n÷4), 3); dc = d[q...]
    @printf("level %d: common %s of %s/%s ; rms d/rms δ %.2e  max %.2e ; central half: rms %.2e max %.2e\n", a.l, string(size(d)), string(a.n), string(b.n),
            sqrt(mean(abs2, d)) / sqrt(mean(abs2, db)), maximum(abs, d) / maximum(abs, db), sqrt(mean(abs2, dc)) / sqrt(mean(abs2, db[q...])), maximum(abs, dc) / maximum(abs, db[q...]))
end
