using ZoomLPT, LinearAlgebra, Printf
const ZL = ZoomLPT
tab = ZL.read_table(ARGS[1]); LT = ZL.LawTime(tab.growth); Om = LT.bg.Ωc + LT.bg.Ωb
mpsi = reshape(Float64.(tab.criterion["mean_psi"]), 3, :); no = size(mpsi, 2)
println("law a range ", LT.a[1], " .. ", LT.a[end], " D range ", LT.D[1], " .. ", LT.D[end], " table D1 ", tab.D[1], " node1/D0 ", tab.D[1] / LT.D[1])
println("lt_D(a0)=", ZL.lt_D(LT, LT.a[1]), " lt_weights at D0 ", ZL.lt_weights(LT, LT.D[1]), " at 0.97 D0 ", ZL.lt_weights(LT, 0.97 * LT.D[1]), " at 1.2 D0 ", ZL.lt_weights(LT, 1.2 * LT.D[1]))
pf(a) = (D = ZL.lt_D(LT, a); dw = ZL.lt_dWda(LT, D); ZL.lt_E(LT, a) * a^3 .* [sum(dw[o] * mpsi[c, o] for o in 1:no) for c in 1:3])
function accf(a; rel = 1e-4); ε = rel * a; alo = max(a - ε, LT.a[1]); ahi = min(a + ε, LT.a[end]); (a^2 * ZL.lt_E(LT, a) / (1.5 * Om)) .* ((pf(ahi) .- pf(alo)) ./ (ahi - alo)); end
k = 1; e1 = -[tab.alm[4, k], tab.alm[2, k], tab.alm[3, k]]; @printf("node 1: D %.5f ext1 %s\n", tab.D[1], string(round.(e1, sigdigits = 4)))
for f in (1.0, 1.01, 1.03, 1.06, 1.1, 1.2, 1.5, 2.0, 3.0)
    D = f * LT.D[1]; a = ZL.lt_a(LT, D); af = accf(a); al = ZL.table_eval(tab, D)[1]; e1 = -[al[4], al[2], al[3]]; r = e1 .- af
    @printf("D/D0 %.2f z %.1f acc %s ext %s res %s rel %.2e\n", f, 1 / a - 1, string(round.(af, sigdigits = 3)), string(round.(e1, sigdigits = 3)), string(round.(r, sigdigits = 2)), norm(r) / norm(af))
end
