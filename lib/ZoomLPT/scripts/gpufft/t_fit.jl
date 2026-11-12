using ZoomLPT, LinearAlgebra, Printf
const DD = ZoomLPT.DeepDisp
P="/zpool/nvme/data/tabel_scratch/deepzoom/p1/val/L20/a"
sh = ZoomLPT.music_domain_shift(joinpath(P,"log.txt")); lv = DD.read_deep(joinpath(P,"ic.hdf5"), sh, 7)[1:4]
f = lv[end]; xs = Int64.(f.start) .+ f.n .÷ 2; lmax=lv[end].l
cidx(l) = Tuple(Int((xs[d] >> (lmax - l.l)) - l.start[d]) + 1 for d in 1:3)
DD.FASTFIT[] = false
r = DD.deep_root(lv[1], 100.0, cidx(lv[1])); r = DD.deep_step(r, lv[1], lv[2], 100.0, cidx(lv[2]))
DD.DEBUG_FIT[] = 0
DD.FASTFIT[] = false; r1 = DD.deep_step(r, lv[2], lv[3], 100.0, cidx(lv[3])); (A0, y0) = DD.DEBUG_FIT[]
DD.FASTFIT[] = true;  r2 = DD.deep_step(r, lv[2], lv[3], 100.0, cidx(lv[3])); (A1, y1) = DD.DEBUG_FIT[]
@printf("A size %s; |A0-A1|/|A0| = %.2e, y diff %.2e\n", size(A0), norm(A0-A1)/norm(A0), norm(y0-y1)/norm(y0))
s = svdvals(A0); @printf("cond(A) = %.2e  (s1 %.2e, s_min %.2e)\n", s[1]/s[end], s[1], s[end])
c0 = qr(A0, ColumnNorm()) \ y0
c1 = DD._lsq(A0, y0)
@printf("coef diff rel %.2e ; residuals %.6e vs %.6e (|y| %.3e)\n", norm(c0-c1)/norm(c0), norm(A0*c0-y0), norm(A0*c1-y0), norm(y0))
c2 = DD._lsq(A1, y1); @printf("fast design + fast lsq vs legacy coef: %.2e\n", norm(c2-c0)/norm(c0))
@printf("psi diff rel after step: %.2e\n", norm(r1.ψ-r2.ψ)/norm(r1.ψ))
