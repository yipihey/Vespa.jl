"""
    GasZoomRun

The two-fluid gas zoom driver (CDM particles + baryon gas on the BlockAMR hierarchy, H2/HD chemistry, Jeans refinement, HF frame following, streamed
particles, checkpoint/restart) as a package.  `main(cfg::RunConfig)` evaluates `src/driver.jl` (the former `run_gas.jl`) in a fresh sandbox module.

  * RunConfig = positional arguments (prep dir with run.toml, output dir, max steps, tag) + `env`, a SNAPSHOT of the process environment taken once
    when the config is built: every `GAS_*` switch the driver reads comes from it (no ENV read is frozen into a precompile cache; the libraries
    BlockAMR/ZoomLPT still read their own `BAM_*` switches at run time).
  * The packages the driver needs are loaded by this module (pkgimages; `using` in the sandbox is then a cache hit).
  * `GasZoomRun.precompile_check()` runs the PrecompileTools-covered path (RunConfig + sandbox smoke) and returns the load time.
"""
module GasZoomRun

using Profile, BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, Statistics, LinearAlgebra, Dates, FFTW, Serialization
import ChemistryKernels
import PrecompileTools

export RunConfig, main

const SCRIPTDIR = normpath(joinpath(@__DIR__, "..", "..", "ZoomLPT", "scripts", "gas"))
const DRIVER = joinpath(@__DIR__, "driver.jl")
const THERMO_DEFAULT = normpath(joinpath(@__DIR__, "..", "data", "class_thermodynamics.dat"))     # CLASS mean x_e(z), T_b(z)

"""
    RunConfig(wd, outdir, maxsteps = 0, tag = "run"; env = ENV)
    RunConfig(args::Vector{String}; env = ENV)         # the script's ARGS

`env` is copied once into a `Dict{String,String}`: later changes of the process environment do not reach the driver.
"""
struct RunConfig
    wd::String
    outdir::String
    maxsteps::Int
    tag::String
    env::Dict{String,String}
end
RunConfig(wd::AbstractString, outdir::AbstractString, maxsteps::Integer = 0, tag::AbstractString = "run"; env = ENV) =
    RunConfig(String(wd), String(outdir), Int(maxsteps), String(tag), Dict{String,String}(string(k) => string(v) for (k, v) in env))
function RunConfig(args::AbstractVector{<:AbstractString}; env = ENV)
    length(args) >= 2 || error("usage: <prep dir with run.toml> <outdir> [MAXSTEPS=0] [TAG=run]")
    RunConfig(args[1], args[2], length(args) >= 3 ? parse(Int, args[3]) : 0, length(args) >= 4 ? args[4] : "run"; env)
end

"""
    main(cfg::RunConfig)

Run the driver (setup or restart per `GAS_RESTART`, steps, snapshots, checkpoints) to its stop; returns the sandbox module (its globals are the run state).
"""
function main(cfg::RunConfig)
    # M15: CUDA.jl's memory-pressure collector (maybe_collect, called from every synchronize/alloc) runs a full GC.gc(false) whenever live/limit > 0.5 (> 0.75 off sync), rate-limited only to ~5-40 % GC time;
    # with a ~1.5 TB host heap (streamed NREFP=8 state: millions of BlockMeta/Dict objects) one collection takes seconds and the first step thrashed in gc_sweep_pool_parallel (M14_S1).
    # Streamed runs therefore switch it off (JULIA_CUDA_GC_EARLY=false); allocation failures still collect + reclaim (CUDA.jl retry_reclaim, BlockAMR device_zeros) and the driver reclaims at its explicit safe points.
    # GAS_CUDA_GC_EARLY=1 restores the heuristic; an explicit JULIA_CUDA_GC_EARLY in the environment wins.
    haskey(ENV, "JULIA_CUDA_GC_EARLY") || get(cfg.env, "GAS_CUDA_GC_EARLY", haskey(cfg.env, "GAS_STREAM") ? "0" : "1") == "1" || (ENV["JULIA_CUDA_GC_EARLY"] = "false")
    sandbox = Module(:GasRun)
    Core.eval(sandbox, :(const CFGENV = $(cfg.env)))
    Core.eval(sandbox, :(const CFGRUN = $cfg))
    Core.eval(sandbox, :(const SCRIPTDIR = $SCRIPTDIR))
    Core.eval(sandbox, :(const THERMO_DEFAULT = $THERMO_DEFAULT))
    Core.eval(sandbox, :(include(p::AbstractString) = Base.include($sandbox, p)))     # Module(:X) has no `include` (the driver includes core_dev/diag_fast/jeans_limiter)
    Core.eval(sandbox, :(using Profile, BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, Statistics, LinearAlgebra, Dates, FFTW, Serialization))
    Base.include(sandbox, DRIVER)
    return sandbox
end

PrecompileTools.@setup_workload begin
    PrecompileTools.@compile_workload begin
        cfg = RunConfig(["/nonexistent/prep", "/nonexistent/out", "2", "pc"]; env = Dict("GAS_NDYN" => "3", "GAS_B" => "8"))
        cfg.maxsteps == 2 && haskey(cfg.env, "GAS_B")
    end
end

end # module
