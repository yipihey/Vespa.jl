include(joinpath(@__DIR__, "deep_tf.jl"))
# usage: julia tf_check.jl class_tk kJ
f = ARGS[1]; kJ = parse(Float64, ARGS[2])
k, T, _ = read_class_tk(f)
println("CLASS k range ", k[1], " .. ", k[end])
fe, info = extend_log(k, T; kJ)
println("extension: ", info)
println("EH-nowiggle / CLASS (normalised at k=1e-3): ")
i0 = findfirst(>=(1e-3), k); n = T[i0] / eh_nowiggle(k[i0])
for kk in 10.0 .^ (-3:0.5:log10(k[end]))
    j = argmin(abs.(log.(k) .- log(kk)))
    @printf("  k=%9.3e  EH/CLASS=%.4f  ext/CLASS=%.4f\n", k[j], n * eh_nowiggle(k[j]) / T[j], fe(k[j]) / T[j])
end
