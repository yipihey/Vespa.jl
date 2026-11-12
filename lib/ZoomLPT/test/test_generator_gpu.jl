# GPU table generator (WP-K): GPU vs CPU at Np = 32.  Runs `scripts/gpu_gen/test_gpu_small.jl` in a subprocess with the GPU environment
# (the CPU test environment has no CUDA).  Skipped when there is no NVIDIA GPU, no instantiated GPU environment, or < 4 GiB of free device memory.
using Test
@testset "generator GPU (skipped without a GPU)" begin
    envdir = joinpath(@__DIR__, "..", "scripts", "gpu_gen")
    script = joinpath(envdir, "test_gpu_small.jl")
    smi = Sys.which("nvidia-smi")
    free_mib = 0
    if smi !== nothing
        try
            free_mib = parse(Int, strip(read(`$smi --query-gpu=memory.free --format=csv,noheader,nounits`, String) |> x -> split(x, '\n')[1]))
        catch
        end
    end
    if free_mib < 4096 || !isfile(joinpath(envdir, "Manifest.toml")) || !isdir(joinpath(envdir, "..", "..", "ext"))
        @info "skipping GPU generator test" free_mib
        @test_skip false
    else
        cmd = `$(Base.julia_cmd()) -t 4 --project=$envdir $script`
        withenv("JULIA_CUDA_HARD_MEMORY_LIMIT" => "4GiB") do
            proc = run(ignorestatus(cmd))
            proc.exitcode == 77 ? (@info "no functional GPU: skipped"; @test_skip false) : @test proc.exitcode == 0
        end
        # P2: nested-source generator, GPU vs CPU
        cmdn = `$(Base.julia_cmd()) -t 4 --project=$envdir $(joinpath(envdir, "..", "p2_nested", "test_gpu_nested.jl"))`
        withenv("JULIA_CUDA_HARD_MEMORY_LIMIT" => "4GiB") do
            proc = run(ignorestatus(cmdn))
            proc.exitcode == 77 ? (@info "no functional GPU: skipped"; @test_skip false) : @test proc.exitcode == 0
        end
    end
end
