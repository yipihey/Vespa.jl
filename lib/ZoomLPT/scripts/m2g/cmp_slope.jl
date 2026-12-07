# Per-level LSQ slope and residual of the displacement dx = xrel - q and momentum p of run B vs run A (same particle layout).
#   julia --project=../p10 cmp_slope.jl <ics.h5 A (reference)> <ics.h5 B> [out.txt]
# slope s = <dB,dA>/<dA,dA> (level means removed); res = rms(dB - dA)/rms(dA); res_s = rms(dB - s dA)/rms(dA)  (after removing the pure amplitude ratio)
using ZoomLPT, Statistics, Printf
const ZL = ZoomLPT; A = ZL.read_deep_zoom_ics(ARGS[1]); B = ZL.read_deep_zoom_ics(ARGS[2]); out = length(ARGS) >= 3 ? open(ARGS[3], "w") : devnull
lg(args...) = (s = string(args...); println(s); println(out, s); flush(out))
A.level == B.level || error("layout"); dA = A.xrel .- A.q; dB = B.xrel .- B.q
lg("A=", ARGS[1], "\nB=", ARGS[2]); lg("level      N |  x: slope  res(raw)  res(after slope) | p: slope  res(raw)  res(after slope)")
function st(a, b)
    a = a .- mean(a; dims=2); b = b .- mean(b; dims=2); n = sum(abs2, a); s = sum(a .* b) / n
    return s, sqrt(sum(abs2, b .- a) / n), sqrt(sum(abs2, b .- s .* a) / n)
end
# no level-mean removal at all (only the frame bulk constant that ics_write already removed): rms(dB - dA) / rms(dA)
raw(a, b) = sqrt(sum(abs2, b .- a) / sum(abs2, a))
for l in sort(unique(A.level))
    id = findall(==(l), A.level); sx = st(dA[:, id], dB[:, id]); sp = st(A.prel[:, id], B.prel[:, id])
    lg(@sprintf("L%2d %9d | %.5f %.3e %.3e | %.5f %.3e %.3e | x raw (no mean removal) %.3e", l, length(id), sx..., sp..., raw(dA[:, id], dB[:, id])))
end
