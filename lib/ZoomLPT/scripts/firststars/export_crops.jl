# Convert a serialized crop geometry (windows and kept 8^3 blocks of the baryon species fields, per level) to the HDF5 file that m2g/species_post.jl reads.
#   julia --project=../p10 export_crops.jl <geometry .jls> <out .h5>
using HDF5, Serialization
R = deserialize(ARGS[1])
h5open(ARGS[2], "w") do h
    a = HDF5.attributes(h); a["q_ref"] = collect(Float64.(R.q_ref)); a["db_shift"] = collect(Float64.(R.db_shift)); a["R_T"] = Float64(R.RT); a["n_particles"] = Int(R.npart)
    for l in sort!(collect(keys(R.levels)))
        x = R.levels[l]; g = create_group(h, "L$l"); b = HDF5.attributes(g)
        b["dx"] = Float64(x.dx); b["first"] = collect(Float64.(x.first)); b["n"] = collect(Int64.(x.n)); b["sparse"] = Int(x.sparse); b["B"] = Int(x.B)
        x.sparse && (g["keep", chunk=size(x.keep), deflate=9] = UInt8.(x.keep))
    end
end
# read back
h5open(ARGS[2], "r") do h
    for (l, x) in R.levels; g = h["L$l"]; r(k) = read(HDF5.attributes(g)[k])
        ok = r("dx") == x.dx && Tuple(r("first")) == Tuple(x.first) && Tuple(r("n")) == Tuple(x.n) && r("sparse") == Int(x.sparse) && r("B") == x.B && (!x.sparse || BitArray(read(g["keep"]) .== 1) == x.keep)
        ok || error("level $l differs after the round trip"); end
    println("CROPS OK: ", length(R.levels), " levels, db_shift ", R.db_shift)
end
