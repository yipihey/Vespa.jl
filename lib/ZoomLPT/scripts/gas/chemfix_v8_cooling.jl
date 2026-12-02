# chemfix_v8_cooling.jl <snap.h5> <out.csv> [xe=2.2e-4] -- per-cell cooling budget of a chemfix_dump.jl HDF5 with ChemistryKernels.cooling_edot (optically thin, no metals): H2, HD and "other"
# (atomic + Compton, which is a HEATING term when T < T_CMB) contributions, split by switching nHD / nH2 off.  Mass-weighted summaries in decades of n_H (n_H > 1e2) + the densest cell.
# x_e is not stored in the snapshots -> fixed (default 2.2e-4, residual); it only enters through the e-/H+ collisional partners (minor at T < 1e3 K).
# t_cool = (3/2) n_tot kT / |edot_total|; t_ff = sqrt(3 pi/(32 G rho_tot)), rho_tot = rho_gas / f_b (DM carries the rest, as in onezone_track.jl).  Columns of the csv: nH bin, M, <T>, <xH2>, <xHD>, <Lam_H2>, <Lam_HD>, <Lam_other>, HD fraction, <tcool/tff>.
using ChemistryKernels, HDF5, Printf, Statistics
const kB = 1.380649e-16; const mH = 1.6735e-24; const G = 6.674e-8; const XH = 0.76; const YHe = 0.24
fn, outfn = ARGS[1], ARGS[2]; xe = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 2.2e-4
f = h5open(fn, "r"); A = Dict(k => read_attribute(f, k) for k in keys(attributes(f)))
z = A["z"]; L = A["L"]; Mu = A["Omega_m"] * 2.775366e11 * L^3 / A["h"]
rho = read(f["g_rho"]); dx = read(f["g_dx"]); T = read(f["g_T"]); x2 = read(f["g_xH2"]); xhd = read(f["g_xHD"]); close(f)
nHc = A["nHm"] .* rho; gm = A["fb"] .* rho .* dx .^ 3 .* Mu; sel = findall(>(1e2), nHc); n = length(sel)
lam = zeros(n, 3); tcf = zeros(n); tcool = zeros(n)
function edots(nHn, nH2, nHD, Tc)
    nHII = xe * nHn; nde = nHII; nHI = max(nHn - 2nH2 - nHII - nHD, 1e-30); nHe = YHe / XH * nHn / 4
    e_all = cooling_edot(nHI, nHII, nHe, nde, nH2, nHD, Tc, z); e_noHD = cooling_edot(nHI, nHII, nHe, nde, nH2, 0.0, Tc, z); e_noH2 = cooling_edot(nHI, nHII, nHe, nde, 0.0, nHD, Tc, z); e_none = cooling_edot(nHI, nHII, nHe, nde, 0.0, 0.0, Tc, z)
    ntot = nHI + nHII + nH2 + nHD + nde + nHe
    return (-(e_noHD - e_none), -(e_noH2 - e_none), -e_none, e_all, 1.5 * ntot * kB * Tc)   # positive = cooling, erg/cm3/s
end
for (j, i) in enumerate(sel)
    rg = rho[i] * 0 + nHc[i] * mH / XH; nHn = nHc[i]; nH2 = x2[i] * rg / (2mH); nHD = xhd[i] * rg / (3mH); Tc = Float64(T[i])
    lh2, lhd, lot, ea, eth = edots(nHn, nH2, nHD, Tc); lam[j, :] = [lh2, lhd, lot] ./ nHn^2
    tcool[j] = ea < 0 ? eth / (-ea) : Inf; tcf[j] = tcool[j] / sqrt(3pi / (32 * G * rg / A["fb"]))
end
open(outfn, "w") do io
    println(io, "# z=$z xe=$xe  columns: nH_lo,nH_hi,Msun,T,xH2,xHD,LamH2_per_nH2,LamHD_per_nH2,LamOther_per_nH2 [erg cm3/s; positive=cooling],HDfrac=HD/(HD+H2),tcool_over_tff(median),Ncell")
    edges = [1e2, 1e3, 1e4, 1e5, 3e5, 1e6, 1e7]
    for b in 1:length(edges)-1
        m = findall(k -> edges[b] <= nHc[sel[k]] < edges[b+1], 1:n); isempty(m) && continue
        w = gm[sel[m]]; W = sum(w); av(q) = sum(q .* w) / W
        l = [av(lam[m, c]) for c in 1:3]; ii = sel[m]
        @printf(io, "%g,%g,%.4g,%.4g,%.4g,%.4g,%.4g,%.4g,%.4g,%.3f,%.4g,%d\n", edges[b], edges[b+1], W, av(Float64.(T[ii])), av(Float64.(x2[ii])), av(Float64.(xhd[ii])), l[1], l[2], l[3], l[2] / (l[1] + l[2]), median(tcf[m]), length(m))
    end
    ip = sel[argmax(nHc[sel])]; k = argmax(nHc[sel])
    @printf(io, "# densest cell: nH=%.4g T=%.4g xH2=%.4g xHD=%.4g  Lam_H2=%.4g Lam_HD=%.4g Lam_other=%.4g (per nH^2) HDfrac=%.3f tcool/tff=%.4g\n", nHc[ip], T[ip], x2[ip], xhd[ip], lam[k, 1], lam[k, 2], lam[k, 3], lam[k, 2] / (lam[k, 1] + lam[k, 2]), tcf[k])
end
print(read(outfn, String))
