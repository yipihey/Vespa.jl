using ZoomLPT, LinearAlgebra, Printf
const DD = ZoomLPT.DeepDisp
P="/zpool/nvme/data/tabel_scratch/deepzoom/p1/val/L20/a"
sh = ZoomLPT.music_domain_shift(joinpath(P,"log.txt")); lv = DD.read_deep(joinpath(P,"ic.hdf5"), sh, 7)[1:6]
f = lv[end]; xs = Int64.(f.start) .+ f.n .÷ 2; lmax=lv[end].l
cidx(l) = Tuple(Int((xs[d] >> (lmax - l.l)) - l.start[d]) + 1 for d in 1:3)
function chain(fast)
    DD.FASTFIT[] = fast; r = DD.deep_root(lv[1], 100.0, cidx(lv[1])); out=[r]
    for k in 2:6; push!(out, DD.deep_step(out[end], lv[k-1], lv[k], 100.0, cidx(lv[k]))); end; out
end
a = chain(false); empty!(DD.PROF); b = chain(true); empty!(DD.PROF); t=@elapsed b = chain(true)
for k in 2:6; @printf("L%d psi %.1e T %.1e psi2 %.1e\n", lv[k].l, norm(a[k].ψ-b[k].ψ)/norm(a[k].ψ), norm(a[k].T-b[k].T)/norm(a[k].T), norm(a[k].ψ2-b[k].ψ2)/norm(a[k].ψ2)); end
println(DD.PROF)
