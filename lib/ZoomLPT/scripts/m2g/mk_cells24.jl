# level-24 cell coordinates (unwrapped) of the tier cells of a dense layout -> cells.h5 (dataset "cells", 3 x N), the mask-cells input of scripts/mask/ic_validate_mt.jl
#   julia --project=../p10 mk_cells24.jl <ics.h5> <out cells.h5>
using HDF5
include(joinpath(@__DIR__, "ics_common.jl"))
d = dense_cells(ARGS[1]); nl = 2^24
idx = findall(==(24), d.lev); c0 = d.tt[:, idx[1]]
cells = Matrix{Int}(undef, 3, length(idx))
for (e, ix) in enumerate(idx), a in 1:3; cells[a, e] = mod(d.tt[a, ix] - c0[a] + nl ÷ 2, nl) - nl ÷ 2 + c0[a]; end
h5open(f -> f["cells"] = cells, ARGS[2], "w")
println("L24 cells ", size(cells, 2), " bbox ", vec(minimum(cells; dims=2)), vec(maximum(cells; dims=2)))
