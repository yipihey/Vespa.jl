# x_e(z), T_gas(z) at z_start: ChemistryKernels Peebles (peebles_k2 with C-factor, hubble_z_of) + implicit-free Compton coupling, integrated from z=1600 with CLASS initial values,
# against the CLASS thermodynamics table (the history the transfer functions were computed with).
#   julia --project=<ChemistryKernels env> xe_check.jl
using ChemistryKernels, Printf
const CK = ChemistryKernels
tab = [parse.(Float64, split(l)) for l in eachline("/zpool/nvme/data/tabel_scratch/deepzoom/p7b/class/thermo/th_thermodynamics.dat") if !startswith(l, "#") && !isempty(strip(l))]
zc = [r[1] for r in tab]; xc = [r[3] for r in tab]; Tc = [r[7] for r in tab]
function cl(z, y); j = findfirst(<(z), zc); j === nothing && return y[end]; j == 1 && return y[1]; t = (z - zc[j]) / (zc[j-1] - zc[j]); y[j] * (1 - t) + y[j-1] * t; end
function climp(z, y); j = searchsortedlast(zc, z); t = (z - zc[j]) / (zc[j+1] - zc[j]); y[j] * (1 - t) + y[j+1] * t; end
const h = 0.67742; const Om = 0.3099; const OL = 0.6901; const Ob = 0.048891054; const Tcmb = 2.7255; const YHe = 0.245; const fh = 1 - YHe
const aR = 7.5657e-15; const sigT = 6.6524e-25; const me = 9.1094e-28; const cc = 2.99792458e10; const mH = CK.MH
fHe = YHe / (4 * fh)
"Backward-Euler (quadratic) Peebles step over dz<0 at zm (C-factor lagged one iteration); stable through the Saha-stiff regime."
function xstep(zm, x, T, dz)
    Hz = CK.hubble_z_of(zm; hubble=100h, Om, OL); Tr = Tcmb * (1 + zm); dt = dz / (-Hz * (1 + zm))
    nH = Ob * 1.8788e-29 * h^2 * (1 + zm)^3 * fh / mH; aB = CK.recfast_alpha(T) * 1e6; beta = CK._recfast_beta_excited(Tr) * exp(-(157807.0 - 39451.5) / Tr)    # = CK.beta1s_freq(Tr): n=2 photoionisation weighted by the Lyman-alpha Boltzmann factor
    xn = x
    for _ in 1:4
        C = CK.peebles_k2(T, nH * max(1 - xn, 1e-12), Hz; Trad=Tr) / aB
        u = C * dt * beta; a = C * dt * aB * nH
        xn = min((-(1 + u) + sqrt((1 + u)^2 + 4a * (x + u))) / (2a), 1.0)
    end
    xn
end
"Exact exponential update of T over dz<0 for dT/dt = -2HT + G (Tr-T) with G, Tr frozen at the midpoint (unconditionally stable)."
function Tstep(z, x, T, dz)
    zm = z + dz / 2; Hz = CK.hubble_z_of(zm; hubble=100h, Om, OL); Tr = Tcmb * (1 + zm)
    G = (x / (1 + fHe + x)) * (8 * sigT * aR * Tr^4 / (3 * me * cc)); dt = dz / (-Hz * (1 + zm))
    Teq = G * Tr / (G + 2Hz); Teq + (T - Teq) * exp(-(G + 2Hz) * dt)
end
function integrate()
    z = 1600.0; x = climp(z, xc); T = climp(z, Tc); dz = -0.05
    @printf("start z=%.0f: x_e(CLASS)=%.5f T_b(CLASS)=%.3f K (T_cmb=%.2f)\n", z, x, T, Tcmb * (1 + z))
    out = Dict{Int,Tuple{Float64,Float64}}()
    while z > 20 + 1e-9
        xn = xstep(z + dz / 2, x, T, dz)
        Tn = Tstep(z, 0.5 * (x + xn), T, dz); x = xn; T = Tn; z += dz
        for zz in (1500, 1100, 1000, 500, 200, 100, 50, 20); abs(z - zz) < 1e-6 && (out[zz] = (x, T)); end
    end
    out
end
out = integrate()
println("   z   x_e(CK Peebles)  x_e(CLASS)  rel.diff |  T_gas(CK)  T_b(CLASS)  rel.diff | T_cmb")
for zz in (1500, 1100, 1000, 500, 200, 100, 50, 20)
    haskey(out, zz) || continue
    xk, Tk = out[zz]; xcl = climp(float(zz), xc); Tcl = climp(float(zz), Tc)
    @printf("%5d   %.6f   %.6f   %+.2e |  %9.3f  %9.3f  %+.2e | %.2f\n", zz, xk, xcl, xk / xcl - 1, Tk, Tcl, Tk / Tcl - 1, Tcmb * (1 + zz))
end
