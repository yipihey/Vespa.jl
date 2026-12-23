include(joinpath(@__DIR__, "../../src/m2g_cosmo.jl")); using .M2GCosmo, Printf
c = MusicCosmo(Omega_m=0.3099, Omega_L=0.6901, H0=67.742)
v, f = vfact_music(c, 200.0)
@printf("vfact(MUSIC port) = %.10f  f=%.10f  (P4 fit 789.2394975; diff %.3e rel)\n", v, f, (v - 789.2394975) / 789.2394975)
