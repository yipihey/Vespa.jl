# One-zone primordial collapse track from ChemistryKernels (gas_smoke.md s17): free-fall collapse d rho/dt = rho/t_ff(rho_tot = rho_b/f_b),
# adiabatic compression (gamma = 5/3) + solve_chem! (cooling, H2, HD) per sub-step.  usage: julia --project=<p> onezone_track.jl out.csv [n0 T0 xH2_0 xe_0 xHD_0 z]
using ChemistryKernels, Printf
const KB = 1.380649e-16; const MH = 1.6726e-24; const G = 6.674e-8; const fh = 0.76; const fb = 0.1585; const mu = 1.22
Om = 0.3085; H0 = 100 * 0.6766
out = ARGS[1]; v = [parse(Float64, x) for x in ARGS[2:end]]
n0, T0, fH2, xe, fHD, z = length(v) >= 6 ? v : (1.0, 1350.0, 4.7e-5, 2.1e-4, 6e-9, 14.7)
a = 1 / (1 + z); rho = n0 * MH / fh; e = KB * T0 / ((5 / 3 - 1) * mu * MH); fe = fh * xe
function main(out, rho, e, fe, fH2, fHD, a)
open(out, "w") do io
    println(io, "n_H,T,xH2,xe,xHD,t_yr")
    t = 0.0; ntot = 0
    while rho * fh / MH < 2e6
        tff = sqrt(3π / (32 * G * rho / fb)); dt = 0.02 * tff
        rn = rho * exp(dt / tff); e *= (rn / rho)^(2 / 3); rm = sqrt(rho * rn)
        hii = [fe * rm]; h2 = [fH2 * rm]; hd = [fHD * rm]; ee = [e]; rh = [rm]
        solve_chem!(rh, ee, hii, h2, hd; a_value = a, dt = dt, density_units = 1.0, length_units = 1.0, time_units = 1.0, hubble = H0, Om = Om, OL = 1 - Om, fh = fh, deuterium = true, hubble_expansion = false, precision = Float64)
        fe = hii[1] / rm; fH2 = h2[1] / rm; fHD = hd[1] / rm; e = ee[1]; rho = rn; t += dt
        T = e * (5 / 3 - 1) * mu * MH / KB   # constant-mu approximation (the run uses the species-dependent mu)
        @printf(io, "%.5e,%.2f,%.4e,%.4e,%.4e,%.4e\n", rho * fh / MH, T, fH2, fe / fh, fHD, t / 3.156e7)
        (ntot += 1) > 20000 && break
    end
end
end
main(out, rho, e, fe, fH2, fHD, a)
