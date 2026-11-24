# other_halo.jl <snap.jls>: DM-only M200m (and M within 5 kpc/h) around the snapshot's densest-OTHER-gas location (snap.contam.c) and around the target (snap.core.c)
using Serialization, Printf
s = deserialize(ARGS[1]); L = s.L; rhob = s.Omega_m * 2.775366e11 / s.h^2 * s.h^2   # Msun/(Mpc/h)^3 * h^2 ... mean matter density in Msun h^2 / Mpc^3
rho_m = s.Omega_m * 2.775366e11   # Msun h^2 / Mpc^3
for (nm, c) in (("target (DM core)", s.core.c), ("other dense gas", s.contam.c))
    d = sort(sqrt.((Float64.(s.px) .- c[1]) .^ 2 .+ (Float64.(s.py) .- c[2]) .^ 2 .+ (Float64.(s.pz) .- c[3]) .^ 2) .* L)   # Mpc/h, comoving
    # tier mass: V in (Mpc/h)^3 -> mass = V rho_m
    r = sqrt.((Float64.(s.px) .- c[1]) .^ 2 .+ (Float64.(s.py) .- c[2]) .^ 2 .+ (Float64.(s.pz) .- c[3]) .^ 2) .* L
    o = sortperm(r); m = Float64.(s.V)[o] .* rho_m; cm = cumsum(m); rs = r[o]
    dens = cm ./ (4π / 3 .* max.(rs, 1e-6) .^ 3) ./ rho_m
    i = findlast(>=(200), dens[50:end]); i = i === nothing ? nothing : i + 49
    @printf("%s centre (%.5f %.5f %.5f): M200m = %s Msun/h (R200m = %s ckpc/h); M(<5 ckpc/h) = %.3e\n", nm, c..., i === nothing ? "none" : @sprintf("%.3e", cm[i]), i === nothing ? "-" : @sprintf("%.2f", rs[i] * 1000), cm[findlast(<=(0.005), rs)])
end
@printf("z = %.4f, contam nH %.3e, target nHmax %.3e\n", s.z, s.contam.nH, s.nHmax)
