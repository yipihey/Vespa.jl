# P8 item 1: per-band report of the ODE (dynamically consistent, rank 2) law against CLASS' own CDM growth and against the rank-3/4 CLASS SVD fits (P7a), z 1000 -> 30.
using ZoomLPT, Printf
include(joinpath(@__DIR__, "load.jl"))
bg, lt = load_lin(; zstart=1000.0, kmax_ext=1e7)
a0 = exp(lt.lna[1]); a1 = 1 / 31.0
println("band [k h/Mpc]            ODE rank 2: max|g_ODE/g_CLASS-1|(z<=30)  at z=30   max|dg|(rel)  | CLASS-SVD rank 3: err_g err_dg | rank 4: err_g err_dg")
for kb in ((1e-3, 0.1), (0.1, 10.0), (10.0, 1e3), (1e3, 1e4), (1e4, 1e7))
    law = ode_law(lt, :c; kband=kb, arange=(a0, a1), nodes=400)
    ia = findall(l -> exp(l) <= a1 * (1 + 1e-9), lt.lna); ik = findall(l -> kb[1] * 0.9999 <= exp(l) <= kb[2] * 1.0001, lt.lnk[:c])
    g(k, a) = lin_T(lt, :c, k, a) / lin_T(lt, :c, k, a0)
    ks = exp.(lt.lnk[:c][ik]); emax = 0.0; e30 = 0.0
    for k in ks[1:3:end], l in lt.lna[ia][1:3:end]
        gl = sum(lin_c(law, exp(l)) .* lin_B(law, k)) / law.scale
        emax = max(emax, abs(gl / g(k, exp(l)) - 1))
    end
    for k in ks[1:3:end]; gl = sum(lin_c(law, a1) .* lin_B(law, k)) / law.scale; e30 = max(e30, abs(gl / g(k, a1) - 1)); end
    s3 = separable(lt, :c; kband=kb, arange=(a0, a1), rank=3); s4 = separable(lt, :c; kband=kb, arange=(a0, a1), rank=4)
    @printf("[%8.1e, %8.1e]   %.2e   %.2e   %.2e   | %.1e %.1e | %.1e %.1e\n", kb..., emax, e30, law.err_dg, s3.err, s3.err_dg, s4.err, s4.err_dg)
end
