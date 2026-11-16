using ZoomLPT, LinearAlgebra, Printf
const ZL = ZoomLPT
tab = ZL.read_table(ARGS[1]); LT = ZL.LawTime(tab.growth); Om = LT.bg.Ωc + LT.bg.Ωb
mpsi = reshape(Float64.(tab.criterion["mean_psi"]), 3, :); no = size(mpsi, 2)
pf(a) = (D = ZL.lt_D(LT, a); dw = ZL.lt_dWda(LT, D); ZL.lt_E(LT, a) * a^3 .* [sum(dw[o] * mpsi[c, o] for o in 1:no) for c in 1:3])
function accf(a; rel = 1e-4); ε = rel * a; alo = max(a - ε, LT.a[1]); ahi = min(a + ε, LT.a[end]); (a^2 * ZL.lt_E(LT, a) / (1.5 * Om)) .* ((pf(ahi) .- pf(alo)) ./ (ahi - alo)); end
println("node D z | acc_frame | ext1 | res | res/|acc|")
for k in eachindex(tab.D)
    D = tab.D[k]; a = ZL.lt_a(LT, D); D < ZL.lt_D(LT, LT.a[1]) && continue
    af = accf(a); e1 = -[tab.alm[4, k], tab.alm[2, k], tab.alm[3, k]]; res = e1 .- af
    @printf("%2d %.5f %7.2f | %9.3e %9.3e %9.3e | %9.3e %9.3e %9.3e | %9.2e\n", k, D, 1 / a - 1, af..., res..., norm(res) / norm(af))
end
