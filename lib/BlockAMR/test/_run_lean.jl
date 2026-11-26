using BlockAMR, Test
using CUDA
const BA = BlockAMR
const BACKENDS = (:cpu, (has_backend(:cuda) ? (:cuda,) : ())...)
@testset "lean" begin
include("test_overlap.jl")
include("test_pstream.jl")
end
