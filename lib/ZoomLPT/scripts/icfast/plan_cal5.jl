# IC-fast 5: planner calibration on the measured round-4 GPU stages of levels 26, 27, 28 (icfast/r4/{l26d,l27,l28final}: mem.toml + driver.log counts),
# per-stage host factor = least-squares ratio measured / modelled (base excluded); then the round-5 prediction per level with the fitted factors.
#   julia --project=lib/ZoomLPT/scripts/p10 plan_cal5.jl
using ZoomLPT, Printf; const ZL = ZoomLPT
R = "/zpool/nvme/data/tabel_scratch/icfast/r4"
runs = [(26, 9, 6, "l26d", (; N_out=185635815.0, N_in=18853066.0, N_part=18853066.0, N_inner=74586694.0, N_rem=104569925.0), (conv=14.2, dd=47.0, tab=57.2)),
        (27, 9, 7, "l27", (; N_out=370945303.0, N_in=122636270.0, N_part=122636270.0, N_inner=156112978.0, N_rem=104569925.0), (conv=60.8, dd=99.4, tab=124.5)),
        (28, 10, 9, "l28final", (; N_out=2163247465.0, N_in=826804027.0, N_part=826804027.0, N_inner=607841798.0, N_rem=836558852.0), (conv=318.5, dd=1060.3, tab=795.3))]
r4 = (; noise_gen=:music)                 # the r4 runs: MUSIC noise dump (the GPU stage's host term = the convolution of the dump)
lays = [ZL.ic_layout_meta(joinpath(R, d, "music_noise"); level=l, n_tiers=J, counts=c) for (l, lm, J, d, c, m) in runs]
base = ZL.IC_PLAN_CAL["h_base"]
st(p, s) = only(filter(x -> x.stage == s, p.stages)).host
cal = copy(ZL.IC_PLAN_CAL); unit = merge(copy(ZL.IC_PLAN_CAL), Dict(k => 1.0 for k in ("h_conv", "h_deepdisp", "h_assembly", "h_table")))
for (k, s, f) in (("h_conv", "convolution", :conv), ("h_deepdisp", "deepdisp", :dd), ("h_table", "setup+table", :tab))
    pr = [st(ZL.ic_plan(lay; cal=unit, r4...), s) - base for lay in lays]; me = [getfield(r[6], f) * 1e9 - base for r in runs]
    cal[k] = sum(pr .* me) / sum(pr .^ 2)
    @printf("%-11s factor %.3f   per level measured/model: %s\n", k, cal[k], join([@sprintf("L%d %.2f", r[1], m / p) for (r, m, p) in zip(runs, me, pr)], ", "))
end
cal["h_assembly"] = cal["h_deepdisp"]
r5 = (; noise_gen=:gpu, pan_nspec=2, pan_ts=4, pan_fused=true, geo_qm=false, cropC=true, ooc_group=1, ics_v2=true)
for (lay, r) in zip(lays, runs)
    println("== level $(r[1]) (measured counts), round 4 calibrated, then round 5 calibrated"); ZL.print_plan(ZL.ic_plan(lay; cal, r4...)); ZL.print_plan(ZL.ic_plan(lay; cal, r5...))
end
# level 29: counts scaled from the measured level-28 ratios to the tier-shell estimate
e28 = ZL.ic_layout(28; levelmin=10, n_tiers=9); l29 = ZL.ic_layout(29; levelmin=10); c28 = runs[3][5]
sc(k) = getfield(c28, k) * getfield(l29, k) / getfield(e28, k)
l29 = merge(l29, (; N_out=sc(:N_out), N_in=sc(:N_in), N_part=sc(:N_part), N_inner=sc(:N_inner), N_rem=sc(:N_rem)))
println("== level 29 (counts scaled from level 28), round 5 calibrated"); ZL.print_plan(ZL.ic_plan(l29; cal, r5...))
println("calibration: ", join([@sprintf("%s => %.3f", k, cal[k]) for k in ("h_conv", "h_deepdisp", "h_assembly", "h_table")], ", "))
