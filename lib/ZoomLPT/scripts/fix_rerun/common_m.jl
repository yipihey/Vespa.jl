# WP-M: T2a-fix / T3-fix.  Same definitions as t2a_gpu/common_i.jl, but tables / runs / analysis live under WM (WI, WH, WG are read-only).
include(joinpath(@__DIR__, "..", "t2a", "common.jl"))      # WG, L_BOX, NP, H_MESH, step_list(), BS, KC, NFILT, LMAX, NT, ...
using Dates
const WH = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpH"
const WI = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpI"
const WJ = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpJ"
const WM = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpM"
const TDIR_F = joinpath(WM, "tables")            # POST-FIX tables (fixed GPU generator)
const TDIR_PRE = joinpath(WH, "tables")          # pre-fix tables (read-only)
const TDIR_A = joinpath(WH, "tables_auto"); const ODIR_A = joinpath(WH, "oracle_auto")   # unused here (auto set not rerun)
const NDIR = joinpath(WH, "ics_N")
const RDIR = joinpath(WM, "runs")
const ADIR = joinpath(WM, "analysis")
for d in (RDIR, ADIR, joinpath(WM, "logs"), TDIR_F); mkpath(d); end
const OMEGA_M = 0.3099
tname(name, B, tag = "") = @sprintf("%s_B%02d%s.h5", name, round(Int, B), tag)
say(msg) = (println("[", Dates.format(Dates.now(), "HH:MM:SS"), "] ", msg); flush(stdout))
