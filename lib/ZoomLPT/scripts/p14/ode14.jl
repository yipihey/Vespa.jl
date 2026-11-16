# (iii) growth-law consistency: (a^2 E/(1.5 Om)) d/da (a^3 E dW_o/da) = W_o for the linear components o = 1..ncomp
using ZoomLPT, Printf
const ZL = ZoomLPT
tab = ZL.read_table(ARGS[1]); LT = ZL.LawTime(tab.growth); Om = LT.bg.Ωc + LT.bg.Ωb
println("ncomp ", LT.ncomp, " nord ", LT.nord, " a range ", LT.a[1], " ", LT.a[end])
for o in 1:LT.nord
    mx = 0.0; at = 0.0; rows = String[]
    for a in exp.(range(log(LT.a[1] * 1.001), log(0.0625); length = 12))
        D = ZL.lt_D(LT, a)
        p(x) = ZL.lt_E(LT, x) * x^3 * ZL.lt_dWda(LT, ZL.lt_D(LT, x))[o]
        e = 1e-4 * a; lhs = (a^2 * ZL.lt_E(LT, a) / (1.5 * Om)) * (p(a + e) - p(a - e)) / (2e)
        w = ZL.lt_weights(LT, D)[o]
        if o <= LT.ncomp
            rel = abs(lhs - w) / (abs(w) + 1e-30 * 0 + abs(ZL.lt_weights(LT, D)[1])); push!(rows, @sprintf("a=%.4f lhs/W-1=%9.2e (|lhs-W|/D=%8.2e)", a, w == 0 ? NaN : lhs / w - 1, abs(lhs - w) / D))
            if rel > mx; mx = rel; at = a; end
        else
            w1 = ZL.lt_weights(LT, D)[1]; push!(rows, @sprintf("a=%.4f lhs=%.4e W3=%.4e  lhs/W3=%.4f  (EdS ratio for D2=D^2: lhs/W3 -> 2 + 2 a^5E^2 D'^2/(1.5 Om D^2) )", a, lhs, w, lhs / w))
        end
    end
    println("order ", o, ": ", o <= LT.ncomp ? "max |lhs-W|/(|W|+|W1|) = " * @sprintf("%.2e at a=%.4f", mx, at) : "(2LPT order; weight D_eff^2)"); foreach(r -> println("   ", r), rows)
end
