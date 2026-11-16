# consistency of the table frame position x_c(D) with the frame momentum p_f(a) = E a^3 sum_o dW_o/da m_o:  dx_c/da = p_f/(a^3 E) = sum_o dW_o/da m_o  (should hold exactly)
using ZoomLPT, LinearAlgebra, Printf
const ZL = ZoomLPT
for path in ARGS
    tab = ZL.read_table(path); LT = ZL.LawTime(tab.growth); mp = reshape(Float64.(tab.criterion["mean_psi"]), 3, :); no = size(mp, 2)
    println("== ", path, "  D nodes ", length(tab.D), " range ", tab.D[1], " .. ", tab.D[end], " x_c_frame=", tab.x_c_frame)
    xc_closed(D) = (w = ZL.lt_weights(LT, D); [sum(w[o] * mp[c, o] for o in 1:no) for c in 1:3])
    for D in (LT.D[1] * 1.001, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1)
        D > tab.D[end] && continue
        al, xc, d1, d2 = ZL.table_eval(tab, D); xc = xc .- tab.q_c
        xr = ZL.table_xc_rel(tab)   # nodes
        a = ZL.lt_a(LT, D); xcl = xc_closed(D)
        @printf("D=%.5f z=%6.2f  table x_c %s  closed form %s  diff %.2e (|x_c| %.3e)\n", D, 1 / a - 1, string(round.(xc, sigdigits = 5)), string(round.(xcl, sigdigits = 5)), norm(xc .- xcl), norm(xcl))
    end
end
