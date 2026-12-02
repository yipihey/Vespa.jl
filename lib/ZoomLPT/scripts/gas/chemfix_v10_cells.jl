# chemfix_v10_cells.jl <snap.h5> <out.h5> [rmax_pc=3] [xe=2.2e-4] -- per-cell cooling channels for gas with n_H>1e3 within rmax of the density peak (attr cpeak) of a chemfix_dump.jl HDF5.
# Uses ChemistryKernels.cooling_edot (optically thin, no metals) split by switching nHD / nH2 off (as chemfix_v8_cooling.jl).  erg/cm3/s, positive = cooling; "other" = atomic + Compton (HEATING when T<T_CMB).
# x_e is not stored in snapshots: fixed (default 2.2e-4).  Output arrays: r_pc nH T xH2 xHD gm_Msun dx_pc e_H2 e_HD e_oth e_all eth (3/2 n_tot kT), ntot.  CPU only.
using ChemistryKernels, HDF5, Base.Threads
const kB = 1.380649e-16; const mH = 1.6735e-24; const XH = 0.76; const YHe = 0.24
fn, outfn = ARGS[1], ARGS[2]; rmax = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 3.0; xe = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 2.2e-4
f = h5open(fn, "r"); A = Dict(k => read_attribute(f, k) for k in keys(attributes(f))); z = A["z"]; L = A["L"]; PC = L * 1e6 / (A["h"] * (1 + z)); Mu = A["Omega_m"] * 2.775366e11 * L^3 / A["h"]
c = Float64.(A["cpeak"]); X = [read(f["g_" * a]) for a in ("x", "y", "z")]; rho = read(f["g_rho"]); dx = read(f["g_dx"]); T = read(f["g_T"]); x2 = read(f["g_xH2"]); xhd = read(f["g_xHD"]); close(f)
w1(d) = d - round(d)
r = [PC * sqrt(sum(w1(X[k][i] - c[k])^2 for k in 1:3)) for i in eachindex(rho)]
sel = findall(i -> r[i] < rmax && A["nHm"] * rho[i] > 1e3, eachindex(rho)); n = length(sel); println("cells selected ", n)
out = zeros(n, 13)
@threads for j in 1:n
    i = sel[j]; nHn = A["nHm"] * rho[i]; rg = nHn * mH / XH; nH2 = x2[i] * rg / (2mH); nHD = xhd[i] * rg / (3mH); Tc = Float64(T[i])
    nHII = xe * nHn; nHI = max(nHn - 2nH2 - nHII - nHD, 1e-30); nHe = YHe / XH * nHn / 4; nde = nHII
    e_all = cooling_edot(nHI, nHII, nHe, nde, nH2, nHD, Tc, z); e_noHD = cooling_edot(nHI, nHII, nHe, nde, nH2, 0.0, Tc, z); e_noH2 = cooling_edot(nHI, nHII, nHe, nde, 0.0, nHD, Tc, z); e_none = cooling_edot(nHI, nHII, nHe, nde, 0.0, 0.0, Tc, z)
    ntot = nHI + nHII + nH2 + nHD + nde + nHe
    out[j, :] = [r[i], nHn, Tc, x2[i], xhd[i], A["fb"] * rho[i] * dx[i]^3 * Mu, dx[i] * PC, -(e_noHD - e_none), -(e_noH2 - e_none), -e_none, -e_all, 1.5 * ntot * kB * Tc, ntot]
end
h5open(outfn, "w") do g
    for (k, nm) in enumerate(("r_pc", "nH", "T", "xH2", "xHD", "gm", "dx_pc", "e_H2", "e_HD", "e_oth", "e_all", "eth", "ntot")); g[nm] = out[:, k]; end
    attributes(g)["z"] = z; attributes(g)["xe"] = xe; attributes(g)["Tcmb"] = 2.725 * (1 + z)
end
println("wrote ", outfn)
