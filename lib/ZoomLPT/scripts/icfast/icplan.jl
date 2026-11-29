# IC-fast 4: capacity plans for particle levels 26-29 (ZoomLPT.ic_layout / ic_plan) with the prepare17 layout rules of each level
# (26: levelmin 9, 6 tiers; 27: 9, 7; 28: 10, 9; 29: the smallest valid tier count at levelmin 10), and the measured per-stage peaks of runs (mem.toml).
#   julia --project=lib/ZoomLPT/scripts/p10 icplan.jl [level=wd ...]       e.g. 28=/zpool/.../l28m10
using ZoomLPT, TOML, Printf
const ZL = ZoomLPT
runs = Dict(parse(Int, split(a, "=")[1]) => split(a, "=")[2] for a in ARGS)
rules = Dict(26 => (9, 6), 27 => (9, 7), 28 => (10, 9), 29 => (10, nothing))
for lev in (26, 27, 28, 29)
    lmin, J = rules[lev]
    lay = try
        haskey(runs, lev) ? ZL.ic_layout_meta(joinpath(runs[lev], "music_noise"); level=lev, n_tiers=J) : ZL.ic_layout(lev; n_tiers=J, levelmin=lmin)
    catch err
        println("level $lev: ", sprint(showerror, err)); continue
    end
    p = ZL.ic_plan(lay); ZL.print_plan(p)
    # Panphasia GPU (Panphasia_GPU.md): the same plan with the noise generated on the device (3 and 2 host-staged spectra)
    for ns in (3, 2)
        q = ZL.ic_plan(lay; noise_gen=:gpu, pan_nspec=ns); println("  -- noise_gen = gpu, nspec = $ns:"); ZL.print_plan(q)
    end
    # IC-fast 5 (IC_fast5.md): the round-5 steps one by one (Float32 spectra, the hand-off, no qm, the cropped splice spectrum)
    for (nm, kw) in (("+ Float32 spectra", (; pan_ts=4)), ("+ spectrum hand-off", (; pan_ts=4, pan_fused=true)),
                     ("+ geometry without qm", (; pan_ts=4, pan_fused=true, geo_qm=false)), ("+ cropped splice spectrum", (; pan_ts=4, pan_fused=true, geo_qm=false, cropC=true)),
                     ("+ Path B one output per group + ics v2 streamed (all round-5 steps)", (; pan_ts=4, pan_fused=true, geo_qm=false, cropC=true, ooc_group=1, ics_v2=true)))
        q = ZL.ic_plan(lay; noise_gen=:gpu, pan_nspec=2, kw...); println("  -- round 5 $nm:"); ZL.print_plan(q)
    end
    # l29-run (level29.md): the level-at-a-time design (projection)
    r5 = (; noise_gen=:gpu, pan_nspec=2, pan_ts=4, pan_fused=true, geo_qm=false, cropC=true, ooc_group=1, ics_v2=true)
    for (nm, kw) in (("level-streamed", (; level_stream=true)), ("+ no table-only elements", (; level_stream=true, no_table_only=true)),
                     ("+ finest DeepDisp level streamed", (; level_stream=true, no_table_only=true, finest_stream=true)))
        q = ZL.ic_plan(lay; r5..., kw...); println("  -- l29-run $nm:"); ZL.print_plan(q); q.nvme > 0 && @printf("     NVMe scratch %.0f GB\n", q.nvme / 1e9)
    end
    if haskey(runs, lev) && isfile(joinpath(runs[lev], "mem.toml"))
        m = TOML.parsefile(joinpath(runs[lev], "mem.toml"))
        println("  measured per-stage peaks (GB, RSS / pinned / device): ", join([@sprintf("%s %.0f/%.0f/%.1f", k, v["rss"], v["pinned"], v["device"]) for (k, v) in sort(collect(m); by=first) if v["rss"] > 5], ", "))
    end
end
