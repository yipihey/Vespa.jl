# precompile_workload.jl — PrecompileTools workload (B3): see precompile_fixture.jl.  CPU backend only (the GPU/CuArray specialisations are
# covered by BlockAMRCUDAExt's workload when a device is present at precompile time).  No ENV is read here.
import PrecompileTools
PrecompileTools.@setup_workload begin
    PrecompileTools.@compile_workload begin
        try
            hz = _pcw_hz(:cpu)
            a = 0.02
            for _ in 1:3; a *= 1.02; hybrid_step!(hz, a); end
            ck = tempname() * ".jls"
            save_checkpoint(ck, hz.hier; extra = (mark = 1,))
            rm(ck; force = true)      # (restore needs a gas hierarchy: gravity-only fixtures hold no gas fields)
        catch e
            @warn "BlockAMR precompile workload failed (precompilation continues)" exception = (e, catch_backtrace())
        end
    end
end
