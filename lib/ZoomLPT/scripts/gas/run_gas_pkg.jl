# Thin wrapper: julia -t 8 --project=<env with GasZoomRun> run_gas_pkg.jl <prep dir> <outdir> [MAXSTEPS=0] [TAG=run]
# M14: a silent death leaves a trace: top-level catch (error + backtrace) and an atexit marker with the exit code and the wall time
using GasZoomRun
const _T0_ = time()
atexit(code -> (try; println(stderr, "===== ATEXIT pid=", getpid(), " exit_code=", code, " wall=", round(time() - _T0_; digits = 1), " s at ", Libc.strftime("%F %T", time()), " ====="); flush(stderr); catch; end))
if get(ENV, "BAM_RGPROFILE", "0") == "1"      # M14: sampling profile of every cascade round (flat, top entries) -> $BAM_RGPROFILE_DIR/rgprofile_round<N>.txt
    using Profile
    GasZoomRun.BlockAMR.RGPROFILE_HOOK[] = function (what, it)
        if what === :start
            Profile.clear(); Profile.init(n = 50_000_000, delay = 0.02); Profile.start_timer()
        else
            Profile.stop_timer()
            open(joinpath(get(ENV, "BAM_RGPROFILE_DIR", "."), "rgprofile_round$(it).txt"), "w") do io
                Profile.print(io; format = :flat, sortedby = :count, mincount = 40, noisefloor = 2.0, maxdepth = 40)
                println(io, "\n=== TREE (C=false) ==="); Profile.print(io; format = :tree, C = false, mincount = 200, noisefloor = 2.0, maxdepth = 22)
            end
            Profile.clear()
        end
    end
end
try
    GasZoomRun.main(GasZoomRun.RunConfig(ARGS))
catch err
    println(stderr, "===== FATAL top-level exception: ", sprint(showerror, err, catch_backtrace()), " =====")
    flush(stderr)
    rethrow()
end
