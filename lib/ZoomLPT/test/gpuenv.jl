# GPU-subprocess test environments (scripts/gpufft, scripts/gpu_gen).  Manifests are gitignored repo-wide, so a fresh worktree has none
# and the subprocess tests used to skip silently ("2 broken").  `gpu_env_ready(envdir)` instantiates a missing Manifest once (offline
# resolve against the depot; `[sources]` paths are honoured because the env is the active root of the subprocess).  Opt out with
# ZOOMLPT_GPU_ENV_INSTANTIATE=0.  Returns (ready::Bool, reason::String).
function gpu_env_ready(envdir::AbstractString)
    isfile(joinpath(envdir, "Project.toml")) || return (false, "no Project.toml in $envdir")
    if !isfile(joinpath(envdir, "Manifest.toml"))
        get(ENV, "ZOOMLPT_GPU_ENV_INSTANTIATE", "1") == "0" && return (false, "no Manifest.toml in $envdir (ZOOMLPT_GPU_ENV_INSTANTIATE=0)")
        @info "instantiating GPU test environment" envdir
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$envdir -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'`
        ok = success(pipeline(ignorestatus(cmd); stdout=stderr, stderr=stderr))
        ok && isfile(joinpath(envdir, "Manifest.toml")) || return (false, "Pkg.instantiate failed for $envdir")
    end
    return (true, "")
end
# CUDA_VISIBLE_DEVICES="" (a CPU-only run) means no GPU even though nvidia-smi still reports the card.
gpu_free_mib() = (smi = Sys.which("nvidia-smi"); smi === nothing || get(ENV, "CUDA_VISIBLE_DEVICES", "x") == "" ? 0 :
    try; parse(Int, strip(split(read(`$smi --query-gpu=memory.free --format=csv,noheader,nounits`, String), '\n')[1])); catch; 0; end)
