# bench_s7_hz.jl — ADR-0009 S7 acceptance (a): the P16 level-26 production run (run A: NDYN 1, dynamic frame, tiers,
# lattice hole, static tier refinement, fd4amr, compensated drift) restarted from its last checkpoint (z = 15.5) for
# NSTEP late steps on a FIXED a-sequence, in `:device` mode or with streamed particles (and optionally streamed grid
# levels), under a forced device budget (JULIA_CUDA_HARD_MEMORY_LIMIT).  Writes the final positions/momenta for the
# streamed-vs-device comparison.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=8GiB numactl --cpunodebind=6 --preferred=6 julia -t 16 --project=lib/ZoomLPT/scripts/p10 \
#       lib/BlockAMR/bench/overlap/bench_s7_hz.jl <run dir (prep)> <out.h5>
# env: S7_MODE = device | stream (particles) ; S7_TILE (2^22) ; S7_K (3) ; S7_NSTEP (20) ; S7_DLNA (0.003) ; S7_GRID = "" | "auto" (stream grid levels too)
using BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, Statistics, LinearAlgebra, Dates
const BA = BlockAMR; const ZL = ZoomLPT
wd = ARGS[1]; outh5 = ARGS[2]
MODE = get(ENV, "S7_MODE", "device"); TILE = parse(Int, get(ENV, "S7_TILE", string(1 << 22))); KS = parse(Int, get(ENV, "S7_K", "3"))
NSTEP = parse(Int, get(ENV, "S7_NSTEP", "20")); DLNA = parse(Float64, get(ENV, "S7_DLNA", "0.003"))
say(args...) = (println("[", Dates.format(Dates.now(), "HH:MM:SS"), "] ", args...); flush(stdout))
devused() = (CUDA.total_memory() - CUDA.free_memory()) / 2^30
peak = Ref(0.0); track() = (peak[] = max(peak[], devused()))
cfg = TOML.parsefile(joinpath(wd, "run.toml")); be = BA.backend(:cuda)
tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"])
tier_h5 = h5open(cfg["tiers"], "r") do h; (; tier = Int.(read(h["tier"])), r_out = read(h["r_out"]), d = read(h["d"])); end
NB = cfg["NB"]; L = cfg["L"]; Ωm = cfg["Omega_m"]; h_top = cfg["h_top"]
NDYN = parse(Int, get(ENV, "P13C_NDYN", "1")); NREF = parse(Float64, get(ENV, "P13C_NREF", "64")); NBUF = 2
mtier = Int8.(tier_h5.tier); tier0 = findall(==(0), tier_h5.tier); d_tier = tier_h5.d
lstat = maximum(max(0, ceil(Int, log2(h_top / d) - 1e-9)) for d in d_tier); lmax = lstat + NDYN
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm, lin = ZL.lin_option(ZL.LawTime(tab.growth).bg, :all))
restart = get(ENV, "S7_CKPT", joinpath(wd, "runA", "ckpt_latest.h5"))
local xrel0, prel0, astart, XD_CK, PD_CK
h5open(restart, "r") do h
    global xrel0 = read(h["xrel"]); global prel0 = read(h["prel"]); global astart = read(HDF5.attributes(h)["a"])
    at = HDF5.attributes(h); global XD_CK = read(at["xd"]); global PD_CK = read(at["pd"])
end
_D, _xcq, _pf = BA._frame(spec, astart)
xrel0 = xrel0 .+ (XD_CK .- collect(_xcq)); prel0 = prel0 .+ (PD_CK .- collect(_pf))
say("restart a = $astart (z = $(1 / astart - 1)), $(length(ic.V)) particles, mode $MODE, tile $TILE, K $KS, limit $(get(ENV, "JULIA_CUDA_HARD_MEMORY_LIMIT", "-"))")
t0 = time()
hier = AMRHierarchy(; nbase = (NB, NB, NB), ng = 3, B = 8, backend = :cuda, T = Float32, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(lmax, 1), scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
pol = BlockRefinementPolicy(; dthresh = NREF / 8.0^lstat, nbuf = NBUF, every = 4, lmax, dm_criterion = true, must_refine_lmax = lstat, must_refine_thr = 0.5)
hz = HybridZoom(hier, spec, it; x_rel = xrel0, p_rel = prel0, V = ic.V, a0 = astart, mode = :frame, gradient = :fd4amr, amr_levels = lmax, policy = pol, regrid_every = 4,
                mg = (ncycle = 12, mgeps = 1e-5), fine_idx = MODE == "stream" ? nothing : BA.to_device(be, Int32.(tier0), Int32), compensated = true,
                pstream = MODE == "stream" ? (tile = TILE, K = KS) : nothing)     # streamed: the particles are born in pinned host memory
track()
BA.set_tiers!(hz, mtier; block = ic.V .^ (1 / 3), drive = mtier .== 0); track()
BA.set_tier_refinement!(hz, d_tier; rtier = mtier, r_out = tier_h5.r_out, nbuf = NBUF, marg_fac = 3.0)
BA.set_lattice_hole!(hz, ic.q); track()
for _ in 1:lmax+1; BA.tier_regrid!(hz); track(); end
wq = ic.V ./ sum(ic.V); xd0 = collect(hz.xcq) .+ xrel0 * wq; pd0 = collect(hz.pf) .+ prel0 * wq
BA.set_dynamic_frame!(hz; source = :gathered, xd0, pd0)
setup_peak = peak[]
MODE == "stream" && (CUDA.synchronize(); GC.gc(true); CUDA.reclaim())
say(@sprintf("setup %.1f s, device used peak during setup %.2f GiB, after %.2f GiB; live %s", time() - t0, setup_peak, devused(),
             string([length(l.live) for l in hier.levels])))
peak[] = 0.0
BA.hybrid_compute_accel!(hz, astart); CUDA.synchronize(); track()
alist = [astart * exp(DLNA * i) for i in 1:NSTEP]
tws = Float64[]
BA.reset_timers!(); BA.enable_timers!(get(ENV, "S7_TIMERS", "0") == "1")
MODE == "stream" && particle_stream_reset_stats!(hz)
for an in alist
    ts = time(); BA.hybrid_step!(hz, an); CUDA.synchronize(); push!(tws, time() - ts); track()
end
x = BA.hybrid_positions_rel(hz; to = :target); p = BA.hybrid_momenta_rel(hz)
st = MODE == "stream" ? particle_stream_stats(hz) : nothing
say(@sprintf("STEPS %d: mean %.3f s/step (median %.3f, min %.3f, max %.3f), device used peak %.2f GiB, live %s", NSTEP, mean(tws), median(tws), minimum(tws),
             maximum(tws), peak[], string([length(l.live) for l in hier.levels])))
st === nothing || say(@sprintf("particle stream: H2D %.2f GB, D2H %.2f GB per step, %d passes per step, %d tiles of %d, device tile sets %.2f GiB, host pinned %.2f GiB",
                               st.h2d / 1e9 / NSTEP, st.d2h / 1e9 / NSTEP, round(Int, st.passes / NSTEP), st.tiles, st.tile, st.device_bytes / 2^30, st.host_bytes / 2^30))
get(ENV, "S7_TIMERS", "0") == "1" && BA.timer_report()
h5open(outh5, "w") do h
    h["x"] = x; h["p"] = p; h["tws"] = tws
    HDF5.attributes(h)["peak"] = peak[]; HDF5.attributes(h)["mode"] = MODE; HDF5.attributes(h)["a"] = hz.a
end
say("wrote $outh5")
