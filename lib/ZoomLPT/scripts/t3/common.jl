# WP-J / T3 common definitions.  Reuses the WP-G constants and step list (t2a/common.jl); writes only under WJ.
include(joinpath(@__DIR__, "..", "t2a", "common.jl"))      # WG, L_BOX, NP, H_MESH, step_list(), OUT_Z, ...
using Dates
const WH = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpH"
const WI = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpI"
const WJ = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpJ"
const NDIR = joinpath(WH, "ics_N")               # zone-N particle subsets of the parent ICs (ids = lattice index e)
const HALOS = ["halo01", "halo02", "halo03"]
const BZONE = 15.0
const OMEGA_M = 0.3099
for d in ("logs", "floor", "music", "ics", "runs", "analysis", "parity"); mkpath(joinpath(WJ, d)); end
say(msg) = (println("[", Dates.format(Dates.now(), "HH:MM:SS"), "] ", msg); flush(stdout))
# lattice index e = i + N(j-1) + N^2(k-1) <-> cell-centred Lagrangian position q = (i-1/2) h
lattice_ijk(e) = ((e - 1) % NP, ((e - 1) ÷ NP) % NP, (e - 1) ÷ NP^2)          # 0-based
lattice_q(e) = let (i, j, k) = lattice_ijk(e); ((i + 0.5) * H_MESH, (j + 0.5) * H_MESH, (k + 0.5) * H_MESH) end
lattice_e(i, j, k) = (mod(i, NP) + 1) + NP * mod(j, NP) + NP^2 * mod(k, NP)       # 0-based wrapped i,j,k
