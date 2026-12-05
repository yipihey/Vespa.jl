# group_blocks == the single-threaded Dict grouping (keys, ascending index lists, extents); timing on 20 M cells.  julia -t 16 --project=../p10 test_group_blocks.jl
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal; const BL = BlockLocal
using Random, Test, ZoomLPT; const DD = ZoomLPT.DeepDisp
function old_group(cells, B)
    ne = size(cells, 2); key = [(fld(cells[1, e], B), fld(cells[2, e], B), fld(cells[3, e], B)) for e in 1:ne]; groups = Dict{NTuple{3,Int},Vector{Int}}()
    for (e, k) in enumerate(key); push!(get!(groups, k, Int[]), e); end
    sort!(collect(groups); by = kv -> (kv[1][3], kv[1][2], kv[1][1])), DD._block_extents(cells, B)
end
Random.seed!(1)
for (ne, B, spread) in ((1000, 64, 300), (200_000, 192, 900), (50_000, 64, 20_000), (7, 16, 40), (1, 16, 4))
    cells = rand(-spread:spread, 3, ne); cells = Matrix{Int64}(cells)
    g1, e1 = old_group(cells, B); g2, e2 = DD.group_blocks(cells, B)
    @test length(g1) == length(g2); @test all(a.first == b.first && a.second == b.second for (a, b) in zip(g1, g2)); @test e1 == e2
end
cells = Matrix{Int64}(undef, 3, 20_000_000); Threads.@threads for e in 1:size(cells, 2); cells[1, e] = rand(0:700); cells[2, e] = rand(0:700); cells[3, e] = rand(0:700); end
t_old = @elapsed old_group(cells, 192); t_new = @elapsed DD.group_blocks(cells, 192); t_new = @elapsed DD.group_blocks(cells, 192)
println("20 M cells: old ", round(t_old; digits=2), " s, new ", round(t_new; digits=2), " s")
