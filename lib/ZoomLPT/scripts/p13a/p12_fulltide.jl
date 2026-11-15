# P13a (d) supplement: collapse table applied to the FULL-field linear tide at q_c measured in the P12 ICs (analyze_p12.py `tide`: volume-weighted displacement-gradient fit
# over balls of 10/30/100/200 R_L, all tiers = DeepDisp nested fields incl. the outside).  lambda(z=28) = D(28)/D(1000) x mu_a_start.
include("common.jl")
using DelimitedFiles
dg = readdlm("/zpool/nvme/data/tabel_scratch/deepzoom/p12/run1/dgrowth.csv", ','; skipstart = 1)
D28 = dg[findfirst(==(28.0), dg[:, 1]), 2]; keep = dg[:, 1] .>= 20
g = PP.GrowthTable(collect(-log.(1 .+ dg[keep, 1])), collect(log.(dg[keep, 2] ./ D28)))
tab = PP.default_table()
mu = Dict(10 => [0.0481855165789267, 0.03509508171503478, 0.015640377999565833], 30 => [0.04805880763104088, 0.03487283932856063, 0.015418314484456089],
          100 => [0.046896021344633665, 0.03334544243468922, 0.014567727239712489], 200 => [0.04344947716639118, 0.029817086701537057, 0.01326693701163307])
println("R[R_L]  lambda(z=28)               delta   e      p      z_ZA(1st axis)  z_c(3rd axis, ellipsoid)   z_c(sphere, delta_sc)")
for R in (10, 30, 100, 200)
    l = mu[R] .* D28; d0 = sum(l); e = (l[1] - l[3]) / (2d0); p = (l[1] + l[3] - 2l[2]) / (2d0)
    hh = PP.collapse_h(tab.lg, tab.n, l[1], l[2], l[3], 0.0, 0.0, 0.0)
    @printf("%5d   %.3f %.3f %.3f   %6.3f %.3f %.3f   %8.1f        %8.1f              %8.1f\n", R, l..., d0, e, p, PP.z_of_D(g, 1 / l[1]), hh > 0 ? PP.z_of_D(g, 1 / hh) : NaN, PP.z_of_D(g, PP.DELTA_SC / d0))
end
