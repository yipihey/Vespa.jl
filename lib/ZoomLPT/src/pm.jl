# pm.jl — WP-B: reference particle-mesh integrator (ADR-0007 D3).
#
# Periodic box (parent run) and isolated region (zoom), CIC, comoving KDK.
# Split into pm_cosmo.jl (background, growth, drift/kick factors), pm_mesh.jl (CIC,
# FD gradient, Poisson solvers) and pm_sim.jl (PMSim, hooks, step!/run!).
#
# EQUATIONS (re-derived).  Comoving x, p = a² dx/dt, H0 = 1, E(a) = H/H0, ȧ = aE.
#   dx/da = (dx/dt)/ȧ = p / (a² · aE) = p / (a³E).
#   Newton in comoving coordinates: d(a² ẋ)/dt = −∇φ,  ∇²φ = (3/2) Ωm a⁻¹ δ  (H0=1)
#   ⇒ dp/dt = −(3/2) Ωm a⁻¹ ∇Φ̂ with ∇²Φ̂ = δ, hence
#   dp/da = (dp/dt)/(aE) = −(3/2) Ωm ∇Φ̂ / (a² E).
# Throughout, "acc" is g = −∇Φ̂ (reduced); dp/da = (3/2) Ωm g /(a²E).
# Zel'dovich: x = q + Dψ ⇒ p = a²·ẋ = a²·(aE dD/da)ψ = a³E (dD/da) ψ.

include("pm_cosmo.jl")
include("pm_mesh.jl")
include("pm_sim.jl")
