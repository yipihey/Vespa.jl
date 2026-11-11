# WP-L / T4 parent side: common definitions (ADR-0007 "T4 setup and calibration criterion (FROZEN 2026-11-11)").
using Printf, Random, Statistics, HDF5, Dates
const WL = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpL"
const L_BOX = 1.0                 # h^-1 Mpc
const NP = 512
const H_MESH = L_BOX / NP
const OMEGA_M = 0.3099
const ZSTART_PM = 200.0
const NSTEPS = 200
const OUT_Z = [30.0, 25.0, 20.0]
const DESCRIPTOR_L = 9
const DESCRIPTOR = "[Panph1,L9,(211,347,431),S1,CH-999,VESPA_T4_L1]"      # == MusicLib.panphasia_descriptor(level=9, origin=(211,347,431), side=1, name="VESPA_T4_L1")
const SIGMA8 = 0.8102
const MUSIC_NAME = "music_t4"
const RHO_CRIT = 2.77536627e11         # h^2 Msun / Mpc^3
const MP_HMSUN = RHO_CRIT * OMEGA_M * (L_BOX / NP)^3     # particle mass, Msun/h
const HLITTLE = 0.67742
mkpath(WL)
say(msg) = (println("[", Dates.format(Dates.now(), "HH:MM:SS"), "] ", msg); flush(stdout))

"""
Step list a_0 = 1/201 (z = 200) -> 1/21 (z = 20): 200 steps, uniform in ln a WITHIN each segment z 200->30, 30->25, 25->20
(step counts proportional to the ln a span, first segment takes the remainder), so that z = 30, 25, 20 are exact nodes.
"""
function step_list()
    edges = log.([1 / (1 + ZSTART_PM), 1 / 31, 1 / 26, 1 / 21])
    span = diff(edges); n = round.(Int, NSTEPS .* span ./ sum(span))
    n[1] += NSTEPS - sum(n)
    a = Float64[]
    for s in 1:3
        seg = range(edges[s], edges[s+1]; length = n[s] + 1)
        append!(a, s == 1 ? seg : seg[2:end])
    end
    a = exp.(a); a[end] = 1 / 21
    return a
end
function step_of_z(a_list, z)
    i = argmin(abs.(a_list .- 1 / (1 + z)))
    abs(a_list[i] - 1 / (1 + z)) < 1e-12 || error("z = $z is not on the step list")
    return i
end
