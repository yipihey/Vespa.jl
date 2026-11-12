# P7a: how much of the CICASS DM under-growth (Enzo/RAMSES/Arepo, z=1000->20) could come from using matter+Lambda only?  Linear smooth-baryon / all-matter ODE, k = 70..1e3.
include(joinpath(@__DIR__, "load.jl"))
using ZoomLPT: growth_ode
bg, lt = load_lin(; zstart=1000.0)
Om = 0.27
bgM = LinBackground(; Ωc=0.2596, Ωb=0.0489, Ωr=0.0, ΩΛ=1 - 0.3085, amin=1e-4)     # same Ωm as CLASS run, NO radiation
bgM27 = LinBackground(; Ωc=0.27 - 0.0489, Ωb=0.0489, Ωr=0.0, ΩΛ=0.73, amin=1e-4)
a0 = 1 / 1001; lnas = log.(1 ./ (1 .+ [1000.0, 200.0, 100.0, 50.0, 20.0]))
println("# growth ratio δ(z)/δ(1000), all-matter source, k irrelevant for the ODE (sub-horizon, baryons following)")
for (lab, b, Ω, f0src) in (("radiation-aware E, θ-based IC velocity (CLASS)", bg, bg.Ωc + bg.Ωb, :class),
                           ("matter+Λ E only,  θ-based IC velocity", bgM, bgM.Ωc + bgM.Ωb, :class),
                           ("matter+Λ E only,  growing-mode IC f=1 (EdS)", bgM, bgM.Ωc + bgM.Ωb, :eds))
    k = 100.0
    d0 = lin_T(lt, :m, k, a0); f0 = f0src === :class ? lin_dlnT(lt, :m, k, a0) : 1.0
    y1, _ = growth_ode(b, Ω, lnas, d0, f0 * d0)
    println(rpad(lab, 52), join([@sprintf("%.3f", v / d0) for v in y1], "  "), "   (z=1000,200,100,50,20)")
end
