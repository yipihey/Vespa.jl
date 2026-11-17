# IC-fast: is the filtered outside field resolved at level l?  delta_{l+1} (MUSIC) vs the order-m prolongation of delta_l, per level (P16 outside run).
using ZoomLPT, HDF5, Printf, Statistics
const DD = ZoomLPT.DeepDisp
f = ARGS[1]; lmaxr = parse(Int, ARGS[2])
sh = ZoomLPT.music_domain_shift(joinpath(dirname(f), "music.conf_log.txt"))
lev = DD.read_deep(f, sh, 9)[1:lmaxr-8]
# stored-frame starts (read_deep returns true-frame starts; patches are contiguous in the stored frame)
for k in 2:length(lev)-1
    c = lev[k]; fi = lev[k+1]
    nl = Int64(2)^c.l; nf = Int64(2)^fi.l
    cs = ntuple(d -> mod(c.start[d] + sh[d] * Int64(2)^(c.l - 9), nl), 3); fs = ntuple(d -> mod(fi.start[d] + sh[d] * Int64(2)^(fi.l - 9), nf), 3)
    C = DD.DLevel(c.l, cs, c.n, c.δ); F = DD.DLevel(fi.l, fs, fi.n, fi.δ)
    for m in (4, 8)
        P = DD.apply3(DD.interp_mats(F, C, m), C.δ)
        d = P .- F.δ; i0 = 8; I = (i0+1:F.n[1]-i0, i0+1:F.n[2]-i0, i0+1:F.n[3]-i0)
        @printf("level %d -> %d  m=%d : max|dδ| %.3e  rms dδ %.3e  rms δ %.3e  rel max %.2e rel rms %.2e  (mean dδ %.2e)\n", c.l, fi.l, m,
                maximum(abs.(d[I...])), sqrt(mean(abs2, d[I...])), sqrt(mean(abs2, F.δ[I...])), maximum(abs.(d[I...])) / maximum(abs.(F.δ[I...])), sqrt(mean(abs2, d[I...])) / sqrt(mean(abs2, F.δ[I...])), mean(d[I...]))
    end
end
