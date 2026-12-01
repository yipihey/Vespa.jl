# chemfix_z22_tcool.jl <profile.csv> <out.csv> <z> [xe] -- t_cool/t_ff per shell of a chemfix_z22_profiles.py CSV with ChemistryKernels.cooling_edot (H, H2, HD, Compton, atomic; no metals).
# Shell state = mass-weighted (nH, T, xH2, xHD); x_e is not stored in the snapshots -> fixed (default 2.2e-4, the run's initial residual ionisation; irrelevant at T<~500 K where H2/HD dominate).
# t_cool = e/|edot|, e = 3/2 n_tot kB T;  t_ff = sqrt(3 pi / (32 G rho_tot)), rho_tot = shell gas + DM density.  xH2, xHD are mass fractions of the total gas density.  CPU only.
using ChemistryKernels, DelimitedFiles, Printf
const kB = 1.380649e-16; const mH = 1.6735e-24; const G = 6.674e-8; const pcm = 3.0857e18; const Msun = 1.989e33; const XH = 0.76; const YHe = 0.24
fn, outfn, z = ARGS[1], ARGS[2], parse(Float64, ARGS[3]); xe = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 2.2e-4
raw = readdlm(fn, ',', Any; comments = true, comment_char = '#'); hdr = strip.(split(strip(readlines(fn)[2], ['#', ' ']), ","))
col(n) = Float64.(raw[:, findfirst(==(n), hdr)])
nH = col("nH"); T = col("T"); x2 = col("xH2"); xhd = col("xHD"); rg = col("rho_gas"); rd = col("rho_dm"); rgc = col("rho_gas_cgs")
tc = fill(NaN, length(nH)); tff = fill(NaN, length(nH))
for i in eachindex(nH)
    (nH[i] > 0 && T[i] > 0) || continue
    rho = rgc[i]; nHn = XH * rho / mH; nH2 = x2[i] * rho / (2mH); nHD = xhd[i] * rho / (3mH); nde = xe * nHn; nHII = nde
    nHI = max(nHn - 2nH2 - nHII - nHD, 1e-30); nHe = YHe * rho / (4mH)
    ed = cooling_edot(nHI, nHII, nHe, nde, nH2, nHD, T[i], z)
    ntot = nHI + nHII + nH2 + nHD + nde + nHe; e = 1.5 * ntot * kB * T[i]
    rhot = (rg[i] + rd[i]) * Msun / pcm^3
    tc[i] = ed < 0 ? e / (-ed) : Inf; tff[i] = sqrt(3pi / (32 * G * rhot))
end
writedlm(outfn, [["r_mid" "t_cool_s" "t_ff_s" "tcool_over_tff"]; col("r_mid") tc tff tc ./ tff], ',')
@printf("wrote %s; tcool/tff range %.3g .. %.3g\n", outfn, minimum(filter(isfinite, tc ./ tff)), maximum(filter(isfinite, tc ./ tff)))
