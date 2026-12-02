# chemfix_v11_origins.jl <ckpt.jls> -- diagnose the snapshot-position bug: exact integer block origins (UInt128, level-l cell units) vs the snapshot writer's Float32(gi0)+gfr.
# Per level l>=17: #blocks, #distinct exact origins, #distinct Float32-quantised origins, #blocks displaced; then, around the densest block, per-y-block-row mean log10(rho) with exact vs quantised y.  CPU only, read-only.
using Serialization, Printf, Statistics
ck = deserialize(ARGS[1]); println("levels ", length(ck.levels), " nbase ", ck.nbase, " B ", ck.B)
B = ck.B; nb = ck.nbase[1]
function quant(o::UInt128, l)          # the snapshot writer's (and gravity kernels') expression: Float32(Int32 gi0) + Float32(frac)  -> Float32, in top-cell units
    gi0 = Int32(o >> l); gfr = Float32((o & ((UInt128(1) << l) - 1)) / exp2(l)); return Float32(gi0) + gfr
end
dens = (0.0, 0, 0)
for (l1, lv) in enumerate(ck.levels)
    l = l1 - 1; n = length(lv.origins); n == 0 && continue
    l < 17 && continue
    ex = [Tuple(Int128.(o)) for o in lv.origins]; qn = [ntuple(d -> quant(o[d], l), 3) for o in lv.origins]
    nd_ex = length(unique(ex)); nd_q = length(unique(qn))
    disp = count(i -> any(d -> Float64(quant(lv.origins[i][d], l)) != Float64(lv.origins[i][d] >> l) + Float64((lv.origins[i][d] & ((UInt128(1) << l) - 1)) / exp2(l)), 1:3), 1:n)
    @printf("L%d blocks %d distinct exact %d distinct quantised %d  displaced %d (%.1f%%)\n", l, n, nd_ex, nd_q, disp, 100disp / n)
    rho = Float64.(lv.D) .* reshape(Float64.(lv.Dsc), 1, :); bm = vec(maximum(rho, dims = 1)); i = argmax(bm)
    bm[i] > dens[1] && (global dens = (bm[i], l, i))
end
rm_, l, i = dens; println("densest block: L", l, " slot ", i, " rho ", rm_)
lv = ck.levels[l + 1]; o0 = lv.origins[i]
for l2 in max(l - 2, 17):l
    lv2 = ck.levels[l2 + 1]; isempty(lv2.origins) && continue; sh = l - l2
    rho = Float64.(lv2.D) .* reshape(Float64.(lv2.Dsc), 1, :)
    near = [j for j in eachindex(lv2.origins) if all(d -> abs(Int128(lv2.origins[j][d]) - Int128(o0[d] >> sh)) < 8B * 8, 1:3)]   # within +-64 blocks-ish
    # row index along y: exact block index (origin/B) and quantised block index
    rows_ex = Dict{Int128,Vector{Float64}}(); rows_q = Dict{Int128,Vector{Float64}}()
    for j in near
        m = log10(mean(rho[:, j])); ye = Int128(lv2.origins[j][2]) ÷ B; yq = Int128(round(Float64(quant(lv2.origins[j][2], l2)) * 2.0^l2)) ÷ B
        push!(get!(rows_ex, ye, Float64[]), m); push!(get!(rows_q, yq, Float64[]), m)
    end
    println("L", l2, " blocks near densest: ", length(near))
    for (nm, R) in (("exact y-block", rows_ex), ("quantised y-block", rows_q)); ks = sort!(collect(keys(R))); println("  ", nm, " (idx-min: n, mean log10 rho): ", join([@sprintf("%d:%d,%.2f", k - ks[1], length(R[k]), mean(R[k])) for k in ks], "  ")); end
end
