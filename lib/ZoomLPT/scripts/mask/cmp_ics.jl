# ic-l29: STREAM == MEM comparison of two deepzoom-ics/2 files (all datasets and attributes).  julia cmp_ics.jl dirWithics_mem.h5_and_ics_stream.h5
using HDF5
d = ARGS[1]; same = Ref(true)
h5open(joinpath(d, "ics_mem.h5")) do a; h5open(joinpath(d, "ics_stream.h5")) do b
    for k in keys(a); eq = read(a[k]) == read(b[k]); same[] &= eq; println("dataset ", k, ": ", eq ? "IDENTICAL" : "DIFFERENT"); end
    for k in keys(HDF5.attributes(a)); eq = read(HDF5.attributes(a)[k]) == read(HDF5.attributes(b)[k]); eq || (same[] = false; println("attribute ", k, " differs")); end
end; end
println("STREAM == MEM (all datasets and attributes): ", same[])
