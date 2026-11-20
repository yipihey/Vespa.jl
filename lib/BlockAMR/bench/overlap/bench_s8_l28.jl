# ADR-0009 S8 acceptance benchmark (a): the level-28 deep zoom (P18 ICs, 8.27e8 particles) with ONE finer static level than the
# P18 production configuration — finest cell h_top/2^8 = 0.061 kpc/h (the tier-0 spacing; P18_LSTAT_MAX unset = uncapped) — with the
# finest level(s) STREAMED together with the STREAMED particles.  The setup is run17.jl's (P17b/P18: tiers, static tier refinement,
# lattice hole, dynamic frame, NDYN = 0); the level that does not fit is born pool-less (`defer_pools`) and streamed right after the
# regrid that creates it.  A few steps from z = 200 on a fixed Δln a, then memory / PCIe / s-per-step and the projection.
#
#   JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB FFTW_NUM_THREADS=1 numactl --cpunodebind=6 --interleave=all \
#     julia -t 16 --project=lib/ZoomLPT/scripts/p10 lib/BlockAMR/bench/overlap/bench_s8_l28.jl <prep dir> <outdir> [nsteps = 6]
# env: S8_STREAM = "8" | "7,8" (levels to stream), S8_CHUNK (blocks per chunk, 16384), S8_K (3), S8_PSTREAM ("4194304,3"), S8_NREF (32768
#      = P18's 4096 tier-0 masses per level-7 cell, at level 8), S8_DLNA (0.02), BAM_STREAM_MG (cg | stat | stat1)
using BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, Statistics, LinearAlgebra, Dates
const BA = BlockAMR; const ZL = ZoomLPT
CUDA.zeros(Float32, 1); CUDA.synchronize()          # claim the GPU before the minute-long IC read (shared card)
prep = ARGS[1]; out = ARGS[2]; nsteps = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 6
mkpath(out)
logio = open(joinpath(out, "bench.log"), "a")
say(args...) = (s = string("[", Dates.format(Dates.now(), "HH:MM:SS"), "] ", args...); println(s); println(logio, s); flush(logio); flush(stdout))
_rss() = (for l in eachline("/proc/self/status"); startswith(l, "VmRSS:") && return parse(Int, split(l)[2]) / 1e6; end; NaN)
_hwm() = (for l in eachline("/proc/self/status"); startswith(l, "VmHWM:") && return parse(Int, split(l)[2]) / 1e6; end; NaN)
gpu_used() = (CUDA.total_memory() - CUDA.free_memory()) / 2^30
SLEV = parse.(Int, split(get(ENV, "S8_STREAM", "8"), ","))
CB = parse(Int, get(ENV, "S8_CHUNK", "16384")); KS = parse(Int, get(ENV, "S8_K", "3"))
pv = parse.(Int, split(get(ENV, "S8_PSTREAM", "4194304,3"), ",")); PSTREAM = (tile = pv[1], K = pv[2])
NREF = parse(Float64, get(ENV, "S8_NREF", "32768")); DLNA = parse(Float64, get(ENV, "S8_DLNA", "0.02"))
cfg = TOML.parsefile(joinpath(prep, "run.toml")); be = BA.backend(:cuda)
say("S8 bench: stream levels $SLEV, chunk $CB blocks, K $KS, particles $PSTREAM, NREF $NREF, BAM_STREAM_MG=", get(ENV, "BAM_STREAM_MG", "cg"), ", threads ", Threads.nthreads())
t_ = time(); tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"]); say(@sprintf("read table + ics: %.1f s (RSS %.1f GB)", time() - t_, _rss()))
tier_h5 = h5open(cfg["tiers"], "r") do h; (; tier = Int.(read(h["tier"])), r_out = read(h["r_out"]), d = read(h["d"])); end
NB = cfg["NB"]; L = cfg["L"]; h_top = cfg["h_top"]; astart = cfg["a_start"]
LT = ZL.LawTime(tab.growth)
n = length(ic.V); mtier = Int8.(tier_h5.tier); d_tier = tier_h5.d
lstat = maximum(max(0, ceil(Int, log2(h_top / d) - 1e-9)) for d in d_tier); lmax = lstat
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm = cfg["Omega_m"], lin = ZL.lin_option(LT.bg, :all))
BA.set_memory_mode!(:stream)
hier = AMRHierarchy(; nbase = (NB, NB, NB), ng = 3, B = 8, backend = :cuda, T = Float32, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = lmax, scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BA._RHODM[] = 1.0
pol = BlockRefinementPolicy(; dthresh = NREF / 8.0^lstat, nbuf = 2, every = 4, lmax, dm_criterion = true, must_refine_lmax = lstat, must_refine_thr = 0.5)
t0 = time()
tsay(tag) = say(@sprintf("  setup %-26s %7.1f s  (RSS %.1f GB, GPU %.2f GiB)", tag, time() - t0, _rss(), gpu_used()))
hz = HybridZoom(hier, spec, it; x_rel = ic.xrel, p_rel = ic.prel, V = ic.V, a0 = astart, mode = :frame, gradient = :fd4amr, amr_levels = lmax, policy = pol,
                regrid_every = 4, mg = (ncycle = 12, mgeps = 1e-5), compensated = true, pstream = PSTREAM)
tsay("HybridZoom")
BA.set_tiers!(hz, mtier; block = ic.V .^ (1 / 3), drive = mtier .== 0); tsay("set_tiers!")
BA.set_tier_refinement!(hz, d_tier; rtier = mtier, r_out = tier_h5.r_out, nbuf = 2, marg_fac = 3.0); tsay("set_tier_refinement!")
BA.set_lattice_hole!(hz, ic.q); tsay("set_lattice_hole!")
ic = nothing; GC.gc()
TCONF = Dict{Int,Float64}()
for k in 1:lmax+1
    # S8: the deepest streamed level is born pool-less; every requested level is streamed right after the regrid that creates it
    # (parents first: a level streamed before its children exist stores unpacked pools, so it serves their windows)
    # (the regrid creates the level objects up to lmax at once, empty: the deepest streamed one is made pool-less while empty)
    (!isempty(SLEV) && maximum(SLEV) < length(hier.levels)) && BA.defer_level!(hier, maximum(SLEV))
    BA.tier_regrid!(hz)
    BA._ensure_all_tables!(hier)
    for l in sort(SLEV)
        (l < length(hier.levels) && !isempty(hier.levels[l+1].live) && !BA.is_streamed(hier, l)) || continue
        tc = time(); withenv("BAM_STPROF" => "1") do; BA.stream_level!(hier, l; chunk_blocks = CB, K = KS); end; TCONF[l] = time() - tc
        say(@sprintf("  stream_level!(%d): %d blocks, %d chunks, configure %.1f s", l, length(hier.levels[l+1].live), length(BA._stream(hier.levels[l+1]).chunks), TCONF[l]))
    end
    tsay("tier_regrid! $k  live $(string([length(lv.live) for lv in hier.levels]))")
end
tc = time(); BA.hybrid_compute_accel!(hz, astart); CUDA.synchronize(); tsay(@sprintf("first force evaluation (%.1f s)", time() - tc))
BA.set_dynamic_frame!(hz; source = :gathered); BA.hybrid_compute_accel!(hz, astart); CUDA.synchronize(); tsay("dynamic frame")
let pg = BA.particle_grid_stats(hz); say("S8 sort state: ", string(pg)); end
io = IOBuffer(); BA.memory_report(hier; io); say("memory_report:\n", String(take!(io)))
lv = [length(l.live) for l in hier.levels]
say(@sprintf("live blocks per level %s ; streamed %s ; GPU used %.2f GiB ; pinned particles %.1f GB ; RSS %.1f GB (HWM %.1f)",
             string(lv), string([l for l in 0:length(lv)-1 if BA.is_streamed(hier, l)]), gpu_used(),
             BA.particle_stream_stats(hz).host_bytes / 1e9, _rss(), _hwm()))
# ---- steps: `nsteps` clean (no timers: the timers synchronise every pass), then NTIMED with the pass timers
NTIMED = parse(Int, get(ENV, "S8_NTIMED", "2"))
BA.particle_stream_reset_stats!(hz)
tws = Float64[]; rows = NamedTuple[]
a = astart
for s in 1:nsteps + NTIMED
    s == nsteps + 1 && (BA.reset_timers!(); BA.enable_timers!(true))
    ps0 = BA.particle_stream_stats(hz); gs0 = BA.stream_stats(hier)
    an = a * exp(DLNA)
    ts = time(); BA.hybrid_step!(hz, an); CUDA.synchronize(); dt = time() - ts
    global a = hz.a; push!(tws, dt)
    ps1 = BA.particle_stream_stats(hz); gs1 = BA.stream_stats(hier)
    gh = gs1.h2d - gs0.h2d; gd = gs1.d2h - gs0.d2h
    gh < 0 && (gh = gs1.h2d; gd = gs1.d2h)          # a re-stream (regrid) starts fresh counters
    r = (; step = s, z = 1 / a - 1, dt, regrid = (s - 1) % 4 == 0, ph2d = (ps1.h2d - ps0.h2d) / 1e9, pd2h = (ps1.d2h - ps0.d2h) / 1e9, gh2d = gh / 1e9, gd2h = gd / 1e9, gpu = gpu_used())
    push!(rows, r)
    say(@sprintf("step %d z=%.2f: %.2f s%s ; particles H2D %.1f / D2H %.1f GB ; grid H2D %.1f / D2H %.1f GB ; GPU %.2f GiB ; RSS %.1f GB ; sort %s",
                 s, r.z, dt, r.regrid ? " (regrid)" : "", r.ph2d, r.pd2h, r.gh2d, r.gd2h, r.gpu, _rss(), string(BA.particle_grid_stats(hz))))
end
BA.enable_timers!(false)
io = IOBuffer(); BA.timer_report(; io); say("timers ($NTIMED timed steps):\n", String(take!(io)))
open(joinpath(out, "timers.toml"), "w") do f; TOML.print(f, Dict(string(k[1], "_", k[2]) => v / NTIMED for (k, v) in BA._TIMERS)); end
# cost model: a prediction from the constants of an EARLIER run (S8_CAL = its cal.toml), then the calibration on this one
if haskey(ENV, "S8_CAL")
    c_ = TOML.parsefile(ENV["S8_CAL"]); BA.STREAM_CAL_HZ[] = merge(BA.STREAM_CAL_HZ[], (; (Symbol(k) => Float64(v) for (k, v) in c_)...))
    prc = BA.stream_predict_hz(hz)
    say(@sprintf("cost model with the constants of %s: predicted %.2f s/step (without the sort / regrid)", ENV["S8_CAL"], prc.T))
end
let T_ = BA._TIMERS, tm = Dict{Symbol,Float64}()
    g_(k, l) = get(T_, (k, l), 0.0) / NTIMED
    tm[:passA] = g_(:ps_passA, 0); tm[:passB] = g_(:ps_passB, 0)
    for l in 0:length(hier.levels)-1
        BA.is_streamed(hier, l) || continue
        tm[Symbol(:deposit, l)] = g_(:st_deposit_ps, l); tm[Symbol(:gather, l)] = g_(:st_gather_ps, l); tm[Symbol(:fold, l)] = g_(:st_fold, l)
        tm[Symbol(:mgA, l)] = g_(:st_gravA, l); tm[Symbol(:mgB, l)] = g_(:st_gravB, l)
    end
    wall_ns = median([r.dt for r in rows[2:min(end, nsteps)] if !r.regrid])
    pgs = BA.particle_grid_stats(hz); tsort = pgs.sort_s / max(pgs.sorts, 1) * (pgs.sorts - 1) / max(nsteps + NTIMED, 1)
    cal = BA.calibrate_stream_hz!(hz, tm; wall = wall_ns - tsort)
    open(joinpath(out, "cal.toml"), "w") do f; TOML.print(f, Dict(string(k) => v for (k, v) in pairs(cal))); end
    say(@sprintf("cost model calibrated on this run: %s ; measured passes %s ; sort %.2f s/step amortised", string(cal), string(tm), tsort))
end
pr = BA.stream_predict_hz(hz); say(@sprintf("cost model (uncalibrated): %.2f s/step ; passes %s", pr.T, join([@sprintf("%s %.2f s (%.1f/%.1f GB)", p.name, p.t, p.H / 1e9, p.D / 1e9) for p in pr.passes], ", ")))
rows = rows[1:nsteps]
nr = [r.dt for r in rows if !r.regrid && r.step > 1]; rg = [r.dt for r in rows if r.regrid && r.step > 1]
say(@sprintf("SUMMARY: s/step normal %s, regrid %s, step 1 %.2f ; PCIe per step (mean of steps ≥ 2) particles %.1f+%.1f GB, grid %.1f+%.1f GB ; GPU peak %.2f GiB ; RSS HWM %.1f GB",
             string(round.(nr, digits = 2)), string(round.(rg, digits = 2)), rows[1].dt, mean(r.ph2d for r in rows[2:end]), mean(r.pd2h for r in rows[2:end]),
             mean(r.gh2d for r in rows[2:end]), mean(r.gd2h for r in rows[2:end]), maximum(r.gpu for r in rows), _hwm()))
open(joinpath(out, "bench.toml"), "w") do f
    TOML.print(f, Dict("stream_levels" => SLEV, "chunk" => CB, "K" => KS, "live" => lv, "configure_s" => Dict(string(k) => v for (k, v) in TCONF),
                       "steps" => [Dict(string(k) => v for (k, v) in pairs(r)) for r in rows], "rss_hwm_gb" => _hwm(),
                       "pinned_particles_gb" => BA.particle_stream_stats(hz).host_bytes / 1e9))
end
say("done")
