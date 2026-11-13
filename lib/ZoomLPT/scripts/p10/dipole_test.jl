# P10d': tin-foil dipole hypothesis: g = p/(3 L^3) with p = sum over N+S of V (x - q - (x_c - q_c))  (delta = perturbed - lattice; N part vanishes by the CoM definition of x_c)
using ZoomLPT, Printf
include(joinpath(@__DIR__, "common10.jl"))
tab = ZoomLPT.read_table(ARGS[1]); sh = tab.shell; qc = tab.q_c
a0 = 1 / (1 + ZSTART_PM); D = ZoomLPT.growth_D(a0; Ωm = OMEGA_M)
al, xc, d1, d2 = ZoomLPT.table_eval(tab, D); dq = xc .- qc
p = zeros(3)
for j in eachindex(sh.V), c in 1:3
    p[c] += sh.V[j] * (D * sh.psi1[c, j] + D^2 * sh.psi2[c, j] - dq[c])
end
@printf "R_N=%.1f cells  p_S = %s  p/(3L^3) = %s\n" tab.R_N / H_MESH string(round.(p, sigdigits = 4)) string(round.(p ./ (3 * L_BOX^3), sigdigits = 4))
