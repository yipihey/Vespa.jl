# T2a / WP-G common definitions (parent side of gate T2a, ADR-0007 "T2a setup ... FROZEN").
# Run everything with   julia -t 32 --project=<scratch env>   (see README in the report; the env is
# scripts/t2a/Project.toml with ZoomLPT pointed at a frozen snapshot of lib/ZoomLPT).
using Printf, Random, Statistics, HDF5
const WG = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpG"
const L_BOX = 500.0
const NP = 256
const H_MESH = L_BOX / NP
const ZSTART_PM = 49.0
const NSTEPS = 200
const OUT_Z = [1.0, 0.5, 0.0]
const BS = [5.0, 10.0, 15.0]
const KC = 0.245
const NFILT = 6.0
const LMAX = 24
const NT = 16
const DESCRIPTOR = "[Panph1,L8,(101,177,43),S1,CH-999,VESPA_T2A_L500]"
const MUSIC_NAME = "music_t2a"
mkpath(WG)

"""
Step list a_0 = 1/50 (z = 49) -> 1: 200 steps, uniform in ln a WITHIN each of the three segments
z 49->1, 1->0.5, 0.5->0 (step counts proportional to the ln a span), so that the output epochs
z = 1, 0.5, 0 are exact nodes.  Returns Vector of length NSTEPS+1.
"""
function step_list()
    edges = log.([1 / (1 + ZSTART_PM), 1 / 2, 1 / 1.5, 1.0])
    span = diff(edges); n = round.(Int, NSTEPS .* span ./ sum(span))
    n[1] += NSTEPS - sum(n)
    a = Float64[]
    for s in 1:3
        seg = range(edges[s], edges[s+1]; length = n[s] + 1)
        append!(a, s == 1 ? seg : seg[2:end])
    end
    a = exp.(a); a[end] = 1.0
    return a
end
"Index (in step_list, 1-based) of the node at redshift z (must be a node)."
function step_of_z(a_list, z)
    i = argmin(abs.(a_list .- 1 / (1 + z)))
    abs(a_list[i] - 1 / (1 + z)) < 1e-12 || error("z = $z is not on the step list (nearest a = $(a_list[i]))")
    return i
end
