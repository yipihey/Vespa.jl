# M14: the staged window copy (`_st_win_copy_staged!`: gather per class into one staging vector, one copy, F frames through a staging array + scatter) is the per-run copy,
# bit for bit.  The CPU engine is `nothing`; here it gets the CUDA extension's staging hooks as plain host arrays, so the whole streamed-parent / regrid test group below runs through
# the staged path.  (Must run after test_stream.jl / test_stream_parent.jl: the emulation stays on for the rest of the process.)
BA._st_stage_ok(::Nothing) = true
BA._st_stage_wait!(::Nothing, slot::Int) = nothing
BA._st_stage_vec!(::Nothing, slot::Int, key, ::Type{T}, n::Int) where {T} = zeros(T, max(n, 1))
BA._st_stage_dev!(::Nothing, ::Type{T}, n::Int) where {T} = zeros(T, max(n, 1))
function BA._st_scatter_frames!(::Nothing, dst, src, pos, nrows::Int, stride::Int)
    for j in 1:nrows, c in 1:stride
        dst[Int(pos[j]) * stride + c] = src[(j - 1) * stride + c]
    end
    return nothing
end
BA._st_gstage_dev!(::Nothing, slot::Int, key, ::Type{T}, n::Int) where {T} = (get!(() -> Dict{Any,Any}(), BA._TEST_GSTAGE, (slot, key, T)); d = BA._TEST_GSTAGE[(slot, key, T)]; (!haskey(d, :a) || length(d[:a]) < n) && (d[:a] = zeros(T, max(n, 1))); d[:a])
function BA._st_gather_frames!(::Nothing, dst, src, pos, nrows::Int, stride::Int)
    for j in 1:nrows, c in 1:stride
        dst[(j - 1) * stride + c] = src[Int(pos[j]) * stride + c]
    end
    return nothing
end
@testset "M14 staged window copies (CPU emulation of the staging hooks): streamed parents, regrid, news prolongation" begin
    include("test_stream_parent.jl")
end
