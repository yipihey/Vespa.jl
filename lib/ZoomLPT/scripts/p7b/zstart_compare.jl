# What changes between z_start = 1500, 1100 and 1000 (CLASS, Newtonian gauge): sigma_bc, species rms velocities, delta_b/delta_c plateau, and the "no-drag" 1/a expectation.
include(joinpath(@__DIR__, "vbc_field.jl"))
@printf("%5s %9s %9s %9s %9s %9s %9s | %12s %12s %12s\n", "z", "s_bc", "s_c", "s_b", "s_gam", "s_g-c", "s_bc*a/a0", "db/dc(k=10)", "db/dc(.1)", "rms dens frac")
cl0 = read_class(1500); s0 = sqrt(sigma2_cont(cl0, cl0.tb .- cl0.tc))
for z in (1500, 1400, 1300, 1200, 1100, 1000, 900, 700, 500, 300, 100, 20)
    cl = read_class(z); s(t) = sqrt(sigma2_cont(cl, t))
    @printf("%5d %9.3f %9.3f %9.3f %9.3f %9.3f %9.3f | %12.5f %12.5f\n", z, s(cl.tb .- cl.tc), s(cl.tc), s(cl.tb), s(cl.tg), s(cl.tg .- cl.tc), s0 * (1 + 1500) / (1 + z) , interp_log(cl.k, cl.db, 10.0) / interp_log(cl.k, cl.dc, 10.0), interp_log(cl.k, cl.db, 0.1) / interp_log(cl.k, cl.dc, 0.1))
end
println("(s_bc*a/a0 column = what pure 1/a decay without Compton drag would give from the z=1500 value)")
# per-mode change of theta_bc between 1500 and 1000 at the dominant modes
c1 = read_class(1500); c2 = read_class(1000)
println("k[h/Mpc]  theta_bc(1000)/theta_bc(1500)   (1500/1000 -> pure 1/a would be 0.6663)")
for k in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
    @printf("  %.3f   %.4f\n", k, interp_log(c2.k, c2.tb .- c2.tc, k) / interp_log(c1.k, c1.tb .- c1.tc, k))
end
