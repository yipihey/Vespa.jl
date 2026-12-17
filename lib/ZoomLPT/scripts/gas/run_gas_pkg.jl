# Thin wrapper: julia -t 8 --project=<env with GasZoomRun> run_gas_pkg.jl <prep dir> <outdir> [MAXSTEPS=0] [TAG=run]
# M14: a silent death leaves a trace: top-level catch (error + backtrace) and an atexit marker with the exit code and the wall time
using GasZoomRun
const _T0_ = time()
atexit(code -> (try; println(stderr, "===== ATEXIT pid=", getpid(), " exit_code=", code, " wall=", round(time() - _T0_; digits = 1), " s at ", Libc.strftime("%F %T", time()), " ====="); flush(stderr); catch; end))
try
    GasZoomRun.main(GasZoomRun.RunConfig(ARGS))
catch err
    println(stderr, "===== FATAL top-level exception: ", sprint(showerror, err, catch_backtrace()), " =====")
    flush(stderr)
    rethrow()
end
