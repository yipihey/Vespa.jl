# P10 (ADR-0008) Part A: 1024^3 PANPHASIA periodic parent, L = 0.5 h^-1 Mpc.  Same cosmology/physics as T4 (common.jl there).
using Printf, Random, Statistics, HDF5, Dates
const WL = "/zpool/nvme/data/tabel_scratch/deepzoom/p10"
const L_BOX = 0.5                 # h^-1 Mpc
const NP = 1024
const H_MESH = L_BOX / NP
const OMEGA_M = 0.3099
const ZSTART_PM = parse(Float64, get(ENV, "P10_ZSTART", "200"))      # P10d: earlier starts for the identity-closure test
const ICSUB = get(ENV, "P10_ICSUB", "ics")
const OUT_Z = [30.0, 25.0, 20.0]
const DESCRIPTOR = "[Panph1,L10,(379,641,187),S1,CH-999,VESPA_P10_L05]"
const SIGMA8 = 0.8102
const MUSIC_NAME = "music_p10"
const RHO_CRIT = 2.77536627e11
const MP_HMSUN = RHO_CRIT * OMEGA_M * H_MESH^3     # particle mass h^-1 Msun
const HLITTLE = 0.67742
mkpath(WL)
say(msg) = (println("[", Dates.format(Dates.now(), "HH:MM:SS"), "] ", msg); flush(stdout))
# 200 nodes... step list identical in construction to T4's (uniform in ln a within the segments z 200->30, 30->25, 25->20); NSTEPS is a parameter
function step_list(nsteps = 200)
    edges = log.([1 / (1 + ZSTART_PM), 1 / 31, 1 / 26, 1 / 21])
    span = diff(edges); n = round.(Int, nsteps .* span ./ sum(span))
    n[1] += nsteps - sum(n)
    a = Float64[]
    for s in 1:3
        seg = range(edges[s], edges[s+1]; length = n[s] + 1)
        append!(a, s == 1 ? seg : seg[2:end])
    end
    a = exp.(a); a[end] = 1 / 21
    return a
end
step_of_z(a_list, z) = (i = argmin(abs.(a_list .- 1 / (1 + z))); abs(a_list[i] - 1 / (1 + z)) < 1e-12 || error("z = $z not on the step list"); i)
