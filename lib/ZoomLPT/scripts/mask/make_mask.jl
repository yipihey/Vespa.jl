# ic-l29: the Lagrangian mask of the collapsing C5b halo as global level-24 cell indices.
#   julia --project=../p10 make_mask.jl <n1prep24 run.toml> <lagK_idx.h5 (0-based indices into ic order)> <out.h5>
# The index set comes from scripts/gas/deepdm_lagrangian.py (tier-0 particles within k R200 of the host).  The cells are the L24 tier-0 lattice cells of those particles.
using ZoomLPT, TOML, HDF5
cfg = TOML.parsefile(ARGS[1]); ic = ZoomLPT.read_deep_zoom_ics(cfg["ics"]); idx = h5open(h -> Int.(read(h["idx"])), ARGS[2]) .+ 1
q = Float64.(ic.q[:, idx]); lv = ic.level[idx]; all(==(24), lv) || error("non-L24 particles in the set")
cells = ZoomLPT.tier_mask_cells(q, ic.origin, 24)
length(unique(eachcol(cells))) == size(cells, 2) || error("duplicate cells")
h5open(ARGS[3], "w") do h
    h["cells"] = cells; a = HDF5.attributes(h); a["lvl"] = 24; a["n"] = size(cells, 2); a["source_idx"] = ARGS[2]; a["prep"] = ARGS[1]
    a["q_c"] = collect(Float64.(ic.q_c)); a["origin_idx2"] = collect(Int.(ic.origin.idx2))
end
println("mask cells ", size(cells, 2), " bbox ", extrema(cells; dims=2))
