using Panphasia; const P = Panphasia
t = @elapsed zs = P.build_exceptions()
println("exceptions: ", length(zs), " of 2^31-1 (", length(zs) / (2^31 - 1), "), ", t, " s")
