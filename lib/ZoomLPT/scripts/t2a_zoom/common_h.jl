# WP-H common definitions (T2a zoom side).  Reuses WP-G's frozen constants/step list (scripts/t2a/common.jl) and metrics.
# Run with   julia -t 16 --project=$WH/env   (env points ZoomLPT at a frozen copy of lib/ZoomLPT, see report).
include(joinpath(@__DIR__, "..", "t2a", "common.jl"))      # WG, L_BOX, NP, H_MESH, step_list(), BS, KC, NFILT, LMAX, NT, ...
const WH = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpH"
const TDIR_F = joinpath(WH, "tables")            # frozen-width tables (+ order/filter variants)
const TDIR_A = joinpath(WH, "tables_auto")       # auto-width tables
const ODIR_A = joinpath(WH, "oracle_auto")       # oracle data for the auto widths (new)
const NDIR = joinpath(WH, "ics_N")               # zone-N particle subsets of the parent ICs
const RDIR = joinpath(WH, "runs")                # zoom run outputs
for d in (TDIR_F, TDIR_A, ODIR_A, NDIR, RDIR, joinpath(WH, "logs")); mkpath(d); end
const OMEGA_M = 0.3099
const W_FROZEN = 0.64
const RHO_AUTO = 0.7
tname(name, B, tag = "") = @sprintf("%s_B%02d%s.h5", name, round(Int, B), tag)
say(msg) = (println("[", Dates.format(Dates.now(), "HH:MM:SS"), "] ", msg); flush(stdout))
