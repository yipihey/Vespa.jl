# per-tier rigid (mean) error of dx and p between two IC exports, fluctuating remainder and seam jumps between adjacent tiers.  usage: julia -t 8 --project=../p10 tier_seams.jl <run_old.toml> <run_new.toml>
using ZoomLPT, TOML, HDF5, Statistics, Printf
const ZL = ZoomLPT; cA = TOML.parsefile(ARGS[1]); cB = TOML.parsefile(ARGS[2]); A = ZL.read_deep_zoom_ics(cA["ics"]); B = ZL.read_deep_zoom_ics(cB["ics"]); L = 16384.0
tier = h5open(h -> Int.(read(h["tier"])), cA["tiers"]); rms(x) = sqrt(mean(abs2, x))
dA = A.xrel .- A.q; dB = B.xrel .- B.q; d = dB .- dA; pd = B.prel .- A.prel
ts = sort(unique(tier)); mean_d = Dict(); mean_p = Dict(); lev = Dict()
println("tier level | rigid dx error [Mpc/h] (x y z) | in level cells | fluct. rms dx [cells] | rigid p error / p rms [%] | fluct. p rms / p rms [%]")
for t in ts
    id = findall(==(t), tier); l = A.level[id[1]]; lev[t] = l; dxl = L / 2.0^l
    md = vec(mean(d[:, id]; dims=2)); mp = vec(mean(pd[:, id]; dims=2)); mean_d[t] = md; mean_p[t] = mp; prm = rms(A.prel[:, id])
    @printf("t%d L%d | (%+.2e %+.2e %+.2e) | %.3f | %.2e | %.2f %% | %.2f %%\n", t, l, md..., sqrt(sum(abs2, md)) / dxl, rms(d[:, id] .- md) / dxl, 100 * sqrt(sum(abs2, mp)) / prm, 100 * rms(pd[:, id] .- mp) / prm)
end
println("seams (difference of the rigid errors of adjacent tiers), in cells of the finer tier of the pair, and p jump in % of the finer tier's p rms:")
for i in 1:length(ts)-1
    ta, tb = ts[i], ts[i+1]; fine = lev[ta] > lev[tb] ? ta : tb; dxf = L / 2.0^lev[fine]; idf = findall(==(fine), tier)
    jd = mean_d[ta] .- mean_d[tb]; jp = mean_p[ta] .- mean_p[tb]
    @printf("  t%d|t%d (L%d|L%d): dx jump (%+.2e %+.2e %+.2e) = %.4f cells of L%d ; p jump = %.2f %% of p rms\n", ta, tb, lev[ta], lev[tb], jd..., sqrt(sum(abs2, jd)) / dxf, lev[fine], 100 * sqrt(sum(abs2, jp)) / rms(A.prel[:, idf]))
end
