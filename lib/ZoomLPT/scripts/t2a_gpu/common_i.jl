# WP-I common definitions (T2a-lite on the GPU).  Reuses WP-G constants/step list and WP-H's table/ICs locations (read-only).
include(joinpath(@__DIR__, "..", "t2a", "common.jl"))      # WG, L_BOX, NP, H_MESH, step_list(), BS, KC, NFILT, LMAX, NT, ...
using Dates
const WH = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpH"
const WI = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpI"
const TDIR_F = joinpath(WH, "tables")            # frozen-width tables (B10 regenerated with the WP-D fix)
const TDIR_A = joinpath(WH, "tables_auto")       # auto-width tables
const ODIR_A = joinpath(WH, "oracle_auto")
const NDIR = joinpath(WH, "ics_N")               # zone-N particle subsets of the parent ICs
const RDIR = joinpath(WI, "runs")
const ADIR = get(ENV, "T2A_ADIR", joinpath(WI, "analysis"))
for d in (RDIR, ADIR, joinpath(WI, "logs")); mkpath(d); end
const OMEGA_M = 0.3099
const TARGETS = ["halo01", "halo02", "halo03", "rand01"]
tname(name, B, tag = "") = @sprintf("%s_B%02d%s.h5", name, round(Int, B), tag)
say(msg) = (println("[", Dates.format(Dates.now(), "HH:MM:SS"), "] ", msg); flush(stdout))
