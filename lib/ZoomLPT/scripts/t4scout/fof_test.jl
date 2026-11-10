include(joinpath(@__DIR__, "fof.jl"))
f = ARGS[1]
Psi = h5read(f, "Psi")
@time h, X, npairs = fof_halos(Psi, 2.0)
println("npairs=$npairs nhalos=$(length(h)) sizes: ", length.(h)[1:min(10, end)])
