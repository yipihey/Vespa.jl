# prof_hooks.jl — load with `julia -L prof_hooks.jl ...` (B1 precompilation study): counts GPU kernel compilations (GPUCompiler.compile_hook) and
# samples Julia's cumulative compile time (inference + codegen: Base.cumulative_compile_time_ns, split into recompile) once per 10 s into $PROF_HOOKS_LOG.
using Printf
Base.cumulative_compile_timing(true)
const _PH_T0 = time(); const _PH_LOG = open(get(ENV, "PROF_HOOKS_LOG", "/dev/stderr"), "a")
const _PH_NK = Ref(0); const _PH_NAMES = Dict{String,Int}()
function _ph_install()
    gc = Base.require(Base.PkgId(Base.UUID("61eb1bfa-7361-4325-ad38-22787b887f55"), "GPUCompiler"))
    gc.compile_hook[] = job -> begin
        _PH_NK[] += 1
        nm = try string(job.source.specTypes.parameters[1]) catch; "?" end
        _PH_NAMES[nm] = get(_PH_NAMES, nm, 0) + 1
        @printf(_PH_LOG, "[GPUCOMPILE %.1f s] #%d %s\n", time() - _PH_T0, _PH_NK[], first(string(job.source.specTypes), 200)); flush(_PH_LOG)
    end
end
try; _ph_install(); catch e; println(_PH_LOG, "hook install failed: ", e); end
@async while true
    sleep(10)
    t, r = Base.cumulative_compile_time_ns()
    @printf(_PH_LOG, "[COMPILETIME %.0f s] julia compile %.1f s (recompile %.1f s), gpu kernel compiles %d\n", time() - _PH_T0, t / 1e9, r / 1e9, _PH_NK[]); flush(_PH_LOG)
end
atexit() do
    t, r = Base.cumulative_compile_time_ns()
    @printf(_PH_LOG, "[PROFHOOKS EXIT %.0f s] julia compile %.1f s (recompile %.1f s), gpu kernel compiles %d, distinct kernel fns %d\n", time() - _PH_T0, t / 1e9, r / 1e9, _PH_NK[], length(_PH_NAMES))
    for (k, v) in sort(collect(_PH_NAMES); by = x -> -x[2])[1:min(40, end)]; @printf(_PH_LOG, "  %4d  %s\n", v, k); end
    flush(_PH_LOG)
end
