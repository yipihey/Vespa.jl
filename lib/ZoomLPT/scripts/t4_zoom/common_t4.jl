# WP-M / T4 zooms: common definitions.  Reuses WL's constants (t4/common.jl), writes only under WM.
include(joinpath(@__DIR__, "..", "t4", "common.jl"))      # WL, L_BOX, NP, H_MESH, OMEGA_M, OUT_Z, step_list(), step_of_z, HLITTLE, ...
using DelimitedFiles
const WM = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpM"
const TDIR = joinpath(WM, "t4", "tables"); const RDIR = joinpath(WM, "t4", "runs"); const NDIR = joinpath(WM, "t4", "ics_N"); const ADIR = joinpath(WM, "t4", "analysis")
for d in (TDIR, RDIR, NDIR, ADIR, joinpath(WM, "logs")); mkpath(d); end
const TARGETS = ["A1", "A2", "B1", "B2"]
const TAUS = [0.4, 0.5, 0.6, 0.7]
const KC_FAC = 0.4                         # primary filter k_c = 0.4 k_Nyq, n = 6 (ADR "T4 parent results and the filter decision")
const KC_DIAG_FAC = 0.2                    # labelled diagnostic
const NFILT = 6.0; const LMAX = 24; const NT = 16
const KNYQ = π * NP / L_BOX
tname(n, τ, tag = "") = @sprintf("%s_tau%.1f%s.h5", n, τ, tag)
"r_tau table of WL: (target, tau) -> r_tau [h^-1 Mpc]"
function load_rtau()
    d, hd = readdlm(joinpath(WL, "rtau.csv"), ','; header = true)
    ci(nm) = findfirst(==(nm), vec(hd))
    return Dict((String(d[i, ci("target")]), Float64(d[i, ci("tau")])) => Float64(d[i, ci("r_tau")]) for i in axes(d, 1))
end
