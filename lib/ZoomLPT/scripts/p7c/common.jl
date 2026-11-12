# P7c common: cosmology / P7b-ICs loading for the BlockAMR two-fluid gas runs.
using HDF5, Printf, Statistics
import ChemistryKernels
const CK = ChemistryKernels
const P7C = "/zpool/nvme/data/tabel_scratch/deepzoom/p7c"
const P7B = "/zpool/nvme/data/tabel_scratch/deepzoom/p7b"

"CLASS thermodynamics: (z, xe, Tb) sorted by DEscending z."
function read_thermo()
    tab = [parse.(Float64, split(l)) for l in eachline(joinpath(P7B, "class/thermo/th_thermodynamics.dat")) if !startswith(l, "#") && !isempty(strip(l))]
    o = sortperm([r[1] for r in tab]; rev = true)
    (z = [tab[i][1] for i in o], xe = [tab[i][3] for i in o], Tb = [tab[i][7] for i in o])
end
interp_z(th, z, y) = (j = clamp(searchsortedlast(-th.z, -z), 1, length(th.z) - 1); t = (z - th.z[j]) / (th.z[j+1] - th.z[j]); y[j] * (1 - t) + y[j+1] * t)

"Minimal reader of a P7b `twofluid_*.h5` (everything the P7c drivers consume)."
function read_ics(path)
    h5open(path) do f
        g(grp) = Dict(k => read(f[grp][k]) for k in keys(f[grp]))
        (; zstart = read(f["zstart"]), astart = read(f["astart"]), cosmo = g("cosmo"), target = g("target"), frame = g("frame"),
         cdm = g("cdm"), gas = g("gas"), vgamma = g("vgamma"), recomb = g("recomb"))
    end
end

"Linear interpolation in a of a 3 x nz table given on `a` nodes."
function tab3(A, V, a)
    o = sortperm(A); A = A[o]; V = V[:, o]
    j = clamp(searchsortedlast(A, a), 1, length(A) - 1); t = (a - A[j]) / (A[j+1] - A[j])
    ntuple(d -> V[d, j] * (1 - t) + V[d, j+1] * t, 3)
end
"Photon velocity in the CDM frame: (v_gamma - v_c)(a) - dVc_highk  [km/s].  The minus sign makes it equal frame.v_gamma_c at a_start (checked in the drivers)."
drag_target(ics, a) = (v = tab3(ics.vgamma["a"], ics.vgamma["v_g"] .- ics.vgamma["v_c"], a); ntuple(d -> v[d] - ics.frame["dVc_highk"][d], 3))
"CLASS baryon-minus-CDM velocity (frame-relative) [km/s]: (v_b - v_c)(a) - dVc_highk."
vbc_class(ics, a) = (v = tab3(ics.vgamma["a"], ics.vgamma["v_b"] .- ics.vgamma["v_c"], a); ntuple(d -> v[d] - ics.frame["dVc_highk"][d], 3))

function make_gascosmo(ics, box; zs = 100:50:1100)
    using_zl = Main.ZoomLPT
    bg = using_zl.LinBackground(joinpath(P7B, "class/newt_background.dat"); Ωc = ics.cosmo["Omega_c"], Ωb = ics.cosmo["Omega_b"])
    E = a -> using_zl.lin_E(bg, a)
    h = ics.cosmo["h"]
    om, ol = Main.BlockAMR.match_chem_cosmology(E, h, collect(zs))
    gc = Main.BlockAMR.GasCosmo(; E, drift = (a1, a2) -> using_zl.drift_factor(a1, a2, bg), kick = (a1, a2) -> using_zl.kick_factor(a1, a2, bg),
                                Ωb = ics.cosmo["Omega_b"], Ωc = ics.cosmo["Omega_c"], h, box, Tcmb0 = ics.cosmo["Tcmb"], Om_chem = om, OL_chem = ol)
    return gc, bg
end
