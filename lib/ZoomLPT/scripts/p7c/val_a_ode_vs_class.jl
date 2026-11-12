# Diagnostic for validation (a): does the 0-D drag law  dv/dlna = -v - (Gamma/H)(v - v_t)  reproduce the CLASS (v_b - v_c)(a) from the P7b table?
# Done in the ROOT frame (no dVc_highk): v_t = (v_g - v_c)_root, v(a0) = (v_b - v_c)_root.   Pressure/gravity-difference terms are neglected (k <~ 0.1 h/Mpc modes).
using ZoomLPT, BlockAMR, Printf, LinearAlgebra
include(joinpath(@__DIR__, "common.jl"))
ics = read_ics(joinpath(P7B, "demo/twofluid_b1_z1000_L14.h5")); th = read_thermo()
gc, bg = make_gascosmo(ics, 0.125)
A = ics.vgamma["a"]; Vg = ics.vgamma["v_g"] .- ics.vgamma["v_c"]; Vb = ics.vgamma["v_b"] .- ics.vgamma["v_c"]
tg(a) = tab3(A, Vg, a); cl(a) = tab3(A, Vb, a)
global a0 = ics.astart; global v = collect(cl(a0)); global la = log(a0)
f(l, v, xef) = (a = exp(l); g = BlockAMR.gas_drag_over_H(gc, a, xef(a)); t = tg(a); ntuple(d -> -v[d] - g * (v[d] - t[d]), 3))
xef(a) = interp_z(th, 1 / a - 1, th.xe)
println("   z   |v_ODE|  |v_CLASS|  |diff|  (root frame, km/s)")
for z in [900.0, 800, 700, 600, 500, 400, 300, 200, 100]
    an = 1 / (1 + z); n = ceil(Int, (log(an) - la) / 2e-4); h = (log(an) - la) / n
    global v, la; for _ in 1:n
        k1 = f(la, v, xef); k2 = f(la + h/2, v .+ h/2 .* k1, xef); k3 = f(la + h/2, v .+ h/2 .* k2, xef); k4 = f(la + h, v .+ h .* k3, xef)
        v = v .+ h/6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4); la += h
    end
    c = cl(an); @printf("%6.0f %8.3f %8.3f %8.3f\n", z, norm(v), norm(c), norm(v .- collect(c)))
end
