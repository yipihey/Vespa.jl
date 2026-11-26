# ZoomLPT tests (T0 = CPU, seconds). Run:
#   ~/.juliaup/bin/julia --project=lib/ZoomLPT/test lib/ZoomLPT/test/runtests.jl
using Test, ZoomLPT

@testset "ZoomLPT" begin
    for f in ("test_multipoles.jl", "test_timetable.jl", "test_ball.jl", "test_schema.jl",
              "test_pm.jl", "test_musicfields.jl", "test_zoom.jl", "test_deepzoom.jl", "test_deepdisp.jl", "test_deepdisp_ka.jl", "test_icfast2.jl", "test_icfast3.jl", "test_lincosmo.jl", "test_peakpatch.jl", "test_generator.jl", "test_generator_gpu.jl", "test_gas_ics.jl", "test_species.jl", "test_ics2.jl")
        isfile(joinpath(@__DIR__, f)) && include(f)
    end
end
