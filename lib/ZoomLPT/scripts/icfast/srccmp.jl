# IC-fast: compare two NestedSources (serialized .jls): geometry bit-identical?, per displacement component max/rms errors relative to the field rms, bulk.
#   julia --project=../p10 srccmp.jl new.jls ref.jls
using ZoomLPT, Serialization, Printf, Statistics
a = deserialize(ARGS[1]); b = deserialize(ARGS[2])
println("elements ", length(a), " vs ", length(b), " ; qrel identical: ", a.qrel == b.qrel, " ; V identical: ", a.V == b.V, " ; level sizes identical: ", a.level_sizes == b.level_sizes)
for o in 1:min(a.order, b.order)
    pa = a.psi[o] .+ a.bulk[:, o]; pb = b.psi[o] .+ b.bulk[:, o]          # absolute psi
    d = pa .- pb; rms = sqrt(mean(abs2, b.psi[o])); rmsa = sqrt(mean(abs2, pb))
    @printf("component %d: max|d| %.3e  rms d %.3e ; rel to rms(psi') %.3e / %.3e ; rel to rms(psi_abs) %.3e ; bulk diff %s\n", o, maximum(abs, d), sqrt(mean(abs2, d)),
            maximum(abs, d) / rms, sqrt(mean(abs2, d)) / rms, maximum(abs, d) / rmsa, string(round.(a.bulk[:, o] .- b.bulk[:, o], sigdigits=3)))
    for (il, l) in enumerate(a.levels)
        r = a.level_offsets[il]+1:a.level_offsets[il]+a.level_sizes[il]; isempty(r) && continue
        dl = view(d, :, r); sl = sqrt(mean(abs2, view(b.psi[o], :, r)))
        @printf("   level %2d (%9d el): max|d|/rms %.2e  rms d/rms %.2e\n", l, length(r), maximum(abs, dl) / sl, sqrt(mean(abs2, dl)) / sl)
    end
end
