# ADR-0009 S3/S4 benchmark: the synthetic DM + gas W-cycle of bench_ooc.jl under :device, :managed and :stream.
#
#   numactl --cpunodebind=6 --preferred=6 env JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB FFTW_NUM_THREADS=1 BAM_BSMG_KRYLOV=0 \
#     julia -t 8 --project=lib/ZoomLPT/scripts/p10 lib/BlockAMR/bench/overlap/bench_stream.jl <size> <mode> <outdir> [nroot = 3]
#
#   size : fit (0.8×: L0 512³, L1 448, L2 448) | over (1.9×: L0 512³, L1 512, L2 768) | big (2.8×: L0 256³, L1 512, L2 1024)
#          | tiny (smoke: L0 128³, L1 128, L2 128)
#   mode : device | managed | stream (the S4 plan for BENCH_BUDGET GiB, default 44; BENCH_FORCE=1 streams L2 even when it
#          fits; BENCH_CHUNK_GB chunk size, default 1; BENCH_K slot sets, default 3; BENCH_NRES overrides the resident chunks)
# All modes Morton-compact L1/L2 (the executor's precondition; pure data movement) and run the stationary V-cycle
# (BAM_BSMG_KRYLOV=0: 3 + 1 compact work vectors — the plan's choice under streaming, the default under :managed).
# Root steps: 1 warm-up, 2 phase timers, 3 under the CUPTI profiler (busy, overlap, per-direction copy time), 4.. plain.
using BlockAMR, CUDA, KernelAbstractions, TOML, Printf, Statistics, Dates, Random
const BA = BlockAMR; const KA = KernelAbstractions
size_ = ARGS[1]; MODE = Symbol(ARGS[2]); outdir = ARGS[3]; NROOT = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 4
mkpath(outdir); tag = "$(size_)_$(MODE)" * get(ENV, "BENCH_TAG", "")
logio = open(joinpath(outdir, "stream_$tag.log"), "w")
say(args...) = (s = string("[", Dates.format(Dates.now(), "HH:MM:SS"), "] ", args...); println(s); println(logio, s); flush(logio); flush(stdout))
NB, S1, S2_ = size_ == "fit" ? (512, 448, 448) : size_ == "over" ? (512, 512, 768) : size_ == "big" ? (256, 512, 1024) :
              size_ == "x4" ? (384, 768, 1024) : size_ == "x8" ? (256, 768, 1536) :
              size_ == "tiny" ? (128, 128, 128) : error("size")
# ADR-0009 S7: BENCH_LEVELS = "1,2" streams several levels (parents included) with chunks of BENCH_CHUNK_GB; levels that
# cannot exist on the device are born pool-less
LEVELS = haskey(ENV, "BENCH_LEVELS") ? parse.(Int, split(ENV["BENCH_LEVELS"], ",")) : Int[]
S2 = parse(Int, get(ENV, "BENCH_S2", string(S2_)))
PSORT = get(ENV, "BENCH_PSORT", "0") == "1"
NP = parse(Int, get(ENV, "BENCH_NP", size_ == "tiny" ? "1000000" : "32000000"))
BA.set_memory_mode!(MODE)
MODE === :managed && BA.disable_kernel_prefetch!()
say("size $size_ mode $MODE: MG $(BA.mgsolver()) krylov $(get(ENV, "BAM_BSMG_KRYLOV", "default")), threads $(Threads.nthreads()), particles $NP")
B = 16
t0 = time()
hier = AMRHierarchy(; nbase = (NB, NB, NB), B, ng = 2, backend = :cuda, T = Float32, nsp = 0, gamma = 5 / 3, cfl = 0.3, Lcap = 2, scheme = :ctu)
BA.reserve!(hier.levels[1], (NB ÷ B)^3 + 8)
init_base_level!(hier)
function tile_level!(hier, l, side)
    plev = hier.levels[l]; Pp = Int(plev.P[1]); half = side ÷ 4
    lo = Pp ÷ 2 - half; hi = Pp ÷ 2 + half
    parents = [s for s in plev.live if all(d -> lo <= Int(plev.meta[s].origin[d]) < hi, 1:3)]
    lev = BA.ensure_level!(hier, l); BA.reserve!(lev, 8 * length(parents) + 8)
    for p in parents, oz in (0, B ÷ 2), oy in (0, B ÷ 2), ox in (0, B ÷ 2)
        BA.add_block!(hier, l, p, (ox, oy, oz); sync = false)
    end
    BA.sync_live!(lev)
    return length(lev.live)
end
# :stream builds L2 pool-less when it cannot fit (its data is born in pinned host memory by stream_level!)
DEFER = MODE === :stream && (size_ in ("over", "big", "x4", "x8") || get(ENV, "BENCH_DEFER", "0") == "1")
DEFER1 = DEFER && 1 in LEVELS && size_ in ("x4", "x8")
DEFER1 ? BA.defer_pools(() -> tile_level!(hier, 1, S1)) : tile_level!(hier, 1, S1)
DEFER ? BA.defer_pools(() -> tile_level!(hier, 2, S2)) : tile_level!(hier, 2, S2)
for l in 0:2
    BA.build_level_tables!(hier, l); l >= 1 && BA.build_cf_register!(hier, l)
end
for l in 1:2
    BA.compact_level!(hier, l) && (BA.build_level_tables!(hier, l); BA.build_cf_register!(hier, l))
end
@kernel function _ic_k!(D, Tau, Ge, stride::Int32, i0::Int)
    il = @index(Global)
    @inbounds begin
        i = il + i0
        s = (i - 1) ÷ stride
        x = Float32(((i - 1) % stride)) * 1.0f-3 + Float32(s) * 0.37f0
        D[il] = Float16(1.0f0 + 0.05f0 * sin(x))
        Tau[il] = Float16(1.5f-2); Ge[il] = Float16(1.5f-2)
    end
end
for lev in hier.levels
    length(lev.D) == 0 && continue
    _ic_k!(lev.be)(lev.D, lev.Tau, lev.Ge, Int32(lev.stride), 0; ndrange = length(lev.D))
end
rng = Xoshiro(42)
dev(a) = BA.to_device(hier.be, a, Float32)
parts = (px = dev(rand(rng, Float32, NP)), py = dev(rand(rng, Float32, NP)), pz = dev(rand(rng, Float32, NP)),
         vx = BA.device_zeros(hier.be, Float32, (NP,)), vy = BA.device_zeros(hier.be, Float32, (NP,)), vz = BA.device_zeros(hier.be, Float32, (NP,)))
pax = BA.device_zeros(hier.be, Float32, (NP,)); pay = similar(pax); paz = similar(pax)
mass_code = 0.2 / NP
for l in 0:2                                                                # allocates dm before the plan
    DEFER && l == 2 && continue
    DEFER1 && l == 1 && continue
    deposit_particles_level!(hier, l, parts; mass_code)
end
MODE === :managed && BA.advise_all_host!(hier)
CUDA.synchronize()
plan = nothing
if MODE === :stream && !isempty(LEVELS)                 # S7: explicit multi-level streaming
    tc = time()
    for l in sort(LEVELS)
        lev = hier.levels[l + 1]
        cb = max(1, floor(Int, parse(Float64, get(ENV, "BENCH_CHUNK_GB", "1")) * 2.0^30 / BA._st_set_bytes_per_block(lev)))
        ss = BA.stream_level!(hier, l; chunk_blocks = cb, K = parse(Int, get(ENV, "BENCH_K", "3")))
        say(@sprintf("streamed L%d: %d blocks in %d chunks of %d, host %.1f GiB", l, ss.nb, length(ss.chunks), ss.cb,
                     sum(length(h) * sizeof(eltype(h)) for h in values(ss.host)) / 2^30))
        if (l == 2 && DEFER) || (l == 1 && DEFER1)
            BA.stream_map!(hier, l, Symbol[], [:D, :S1, :S2, :S3, :Tau, :Ge]) do cl, s0
                for f in (:S1, :S2, :S3); fill!(getfield(cl, f), 0.0f0); end
                _ic_k!(cl.be)(cl.D, cl.Tau, cl.Ge, Int32(cl.stride), (s0 - 1) * cl.stride; ndrange = cl.cap * cl.stride)
            end
            CUDA.synchronize(); BA.stream_sync!(hier)
        end
    end
    GC.gc(true); CUDA.reclaim()
    say(@sprintf("stream configure %.1f s", time() - tc))
elseif MODE === :stream
    budget = parse(Float64, get(ENV, "BENCH_BUDGET", "44")) * 2.0^30
    plan = BA.stream_plan(hier; budget, chunk_bytes = parse(Float64, get(ENV, "BENCH_CHUNK_GB", "1")) * 2.0^30,
                          K = parse(Int, get(ENV, "BENCH_K", "3")))
    if plan.streamed === nothing && get(ENV, "BENCH_FORCE", "0") == "1"
        plan = BA.stream_plan(hier; budget = 0.0, chunk_bytes = parse(Float64, get(ENV, "BENCH_CHUNK_GB", "1")) * 2.0^30,
                              K = parse(Int, get(ENV, "BENCH_K", "3")))
        plan = merge(plan, (nresident = 0,))
    end
    if get(ENV, "BENCH_AUTOTUNE", "0") == "1"       # ADR-0009 S6: the cost model picks chunk size, K and the resident chunks
        plan = BA.stream_autotune(hier; budget, verbose = true)
        say(@sprintf("autotune: predicted %.2f s per root step", plan.predicted.T))
    end
    haskey(ENV, "BENCH_NRES") && get(ENV, "BENCH_AUTOTUNE", "0") != "1" && plan.streamed !== nothing && (plan = merge(plan, (nresident = parse(Int, ENV["BENCH_NRES"]),)))
    say("plan: ", plan.streamed === nothing ? "everything fits — executor bypassed" :
        @sprintf("stream L%d, %d chunks of %d blocks, %d resident, K = %d", plan.streamed, plan.nchunks, plan.chunk_blocks, plan.nresident, plan.K))
    tc = time(); BA.stream_apply!(hier, plan); CUDA.synchronize()
    if DEFER
        BA.stream_map!(hier, 2, Symbol[], [:D, :S1, :S2, :S3, :Tau, :Ge]) do cl, s0
            for f in (:S1, :S2, :S3); fill!(getfield(cl, f), 0.0f0); end
            _ic_k!(cl.be)(cl.D, cl.Tau, cl.Ge, Int32(cl.stride), (s0 - 1) * cl.stride; ndrange = cl.cap * cl.stride)
        end
        CUDA.synchronize(); BA.stream_sync!(hier)
    end
    say(@sprintf("stream configure %.1f s", time() - tc))
end
io = IOBuffer(); BA.memory_report(hier; io); mrep = String(take!(io))
say(@sprintf("setup %.1f s: blocks %s; GPU used %.2f GiB\n", time() - t0, string([length(l.live) for l in hier.levels]),
             (CUDA.total_memory() - CUDA.free_memory()) / 2^30), mrep)
sg = (coef = 1.0e-3, nsweep = 4, nsweep0 = 4, rho_mean = 1.0, use_dm = true, mg = true, ncycle = 2, nu1 = 3, nu2 = 3, nub = 40, mgeps = 1e-6)
ENV["BAM_MGMAXCYC"] = get(ENV, "BAM_MGMAXCYC", "6")
dmonf = joinpath(outdir, "stream_$tag.dmon")
dmon = run(pipeline(`nvidia-smi dmon -s ut -d 1 -o T`; stdout = dmonf, stderr = devnull); wait = false)
marks = Tuple{String,Float64,Float64}[]
function root_step!()
    ts = time(); be = hier.be
    _t = BA._tic(be)
    if PSORT                                           # ADR-0009 S2: BENCH_PSORT=1 — particles sorted by owner block; the streamed level deposits / gathers one range per chunk
        BA.psort_particles!(hier, parts); BA._toc(be, :ooc_psort, 0, _t); _t = BA._tic(be)
    end
    for l in 0:2; deposit_particles_level!(hier, l, parts; mass_code); end
    BA._toc(be, :ooc_deposit, 0, _t); _t = BA._tic(be)
    λ = BA.compute_lambda!(hier)
    BA._toc(be, :ooc_lambda, 0, _t); _t = BA._tic(be)
    BA.advance_level_w!(hier, 0, λ; selfgrav = sg)
    BA._toc(be, :ooc_wcycle, 0, _t); _t = BA._tic(be)
    gather_accel_particles!(hier, parts, pax, pay, paz)
    BA._toc(be, :ooc_gather, 0, _t); _t = BA._tic(be)
    dτ = λ * BA.level_dx(hier, 0)
    particles_kick!(hier, parts, pax, pay, paz, 0.5 * dτ); particles_drift!(hier, parts, dτ); particles_kick!(hier, parts, pax, pay, paz, 0.5 * dτ)
    BA._toc(be, :ooc_kdk, 0, _t)
    CUDA.synchronize(); MODE === :stream && BA.stream_sync!(hier)
    return time() - ts
end
summary = Dict{String,Any}("size" => size_, "mode" => string(MODE), "blocks" => [length(l.live) for l in hier.levels], "np" => NP,
                           "pool_GiB" => sum(BA._st_device_bytes(l) for l in hier.levels) / 2^30)
if !isempty(LEVELS)
    summary["levels"] = LEVELS
    # ideal: each streamed level's state (gas R, species, φ, dm — not the parents' O twins) crosses once per substep each way
    stb(l) = (ss = BA._stream(hier.levels[l + 1]); sum(length(h) * sizeof(eltype(h)) for (k, h) in ss.host if !(k in BA._ST_GASO) && !startswith(String(k), "spo")))
    summary["ideal_GB_per_dir"] = sum(2.0^l * stb(l) for l in LEVELS) / 1e9
    summary["host_GiB"] = sum(sum(length(h) * sizeof(eltype(h)) for h in values(BA._stream(hier.levels[l + 1]).host)) for l in LEVELS) / 2^30
elseif plan !== nothing && plan.streamed !== nothing
    lev2 = hier.levels[plan.streamed + 1]
    summary["plan"] = Dict("streamed" => plan.streamed, "nchunks" => plan.nchunks, "chunk_blocks" => plan.chunk_blocks,
                           "nresident" => plan.nresident, "K" => plan.K, "host_GiB" => plan.host_bytes / 2^30)
    # ideal: every streamed host pool crosses PCIe once per substep each way (2^l substeps per root step), the
    # resident chunks never
    frac = 1 - plan.nresident / plan.nchunks
    summary["ideal_GB_per_dir"] = 2.0^plan.streamed * plan.host_bytes * frac / 1e9
end
walls = Float64[]
try
    for i in 1:NROOT
        MODE === :stream && BA.stream_reset_stats!(hier)
        timers = i == 2; prof = i == 3
        timers && (BA.reset_timers!(); BA.enable_timers!(true); BA.reset_bsmg_stats!())
        tw = time()
        if prof
            local w
            p = BA.profile_device(() -> (w = root_step!()))
            summary["profile"] = Dict("wall" => p.wall, "busy" => p.busy, "kernel_s" => p.kernel_s, "h2d_GB" => p.h2d / 1e9, "d2h_GB" => p.d2h / 1e9,
                                      "h2d_s" => p.h2d_s, "d2h_s" => p.d2h_s, "xfer_s" => p.xfer_s, "overlap" => p.overlap, "bidir_s" => p.bidir_s,
                                      "nlaunch" => p.nlaunch, "nsync" => p.nsync)
            say(@sprintf("CUPTI root step: wall %.2f s, busy %.3f, H2D %.1f GB in %.2f s active (%.1f GB/s), D2H %.1f GB in %.2f s (%.1f GB/s), copies ∩ kernels %.3f, both directions at once %.2f s, launches %d, syncs %d",
                         p.wall, p.busy, p.h2d / 1e9, p.h2d_s, p.h2d / 1e9 / max(p.h2d_s, 1e-9), p.d2h / 1e9, p.d2h_s, p.d2h / 1e9 / max(p.d2h_s, 1e-9),
                         p.overlap, p.bidir_s, p.nlaunch, p.nsync))
        else
            w = root_step!()
        end
        push!(walls, w); push!(marks, ("root$i", tw, tw + w))
        st = MODE === :stream ? BA.stream_stats(hier) : (h2d = 0.0, d2h = 0.0, passes = 0.0)
        say(@sprintf("root step %d: %.2f s%s%s; executor H2D %.1f GB, D2H %.1f GB, %d passes; GPU used %.2f GiB", i, w,
                     timers ? " (timers)" : "", prof ? " (CUPTI)" : "", st.h2d / 1e9, st.d2h / 1e9, Int(st.passes),
                     (CUDA.total_memory() - CUDA.free_memory()) / 2^30))
        summary["root$i"] = Dict("wall" => w, "exec_h2d_GB" => st.h2d / 1e9, "exec_d2h_GB" => st.d2h / 1e9, "passes" => st.passes)
        if timers
            BA.enable_timers!(false)
            iob = IOBuffer(); BA.timer_report(; io = iob); say(String(take!(iob)))
            summary["timers"] = Dict(string(p, "_L", l) => v for ((p, l), v) in BA._TIMERS)
            say("block-sparse MG per root step: ", string(BA.bsmg_stats()))
        end
    end
finally
    sleep(2.5); kill(dmon)
end
summary["walls"] = walls
if MODE === :stream
    wm = mean(walls[2:end])                            # ADR-0009 S6: predicted (cost model) vs measured root-step time
    BA.stream_set_measured!(hier, wm)
    pr = BA.stream_predict(hier)
    say(@sprintf("COSTMODEL predicted %.2f s (kernels %.2f, copies %.2f; H2D %.0f GB, D2H %.0f GB) vs measured %.2f s: %+.1f %%", pr.T, pr.K, pr.X, pr.H / 1e9, pr.D / 1e9, wm, 100 * (pr.T / wm - 1)))
    summary["costmodel"] = Dict("predicted" => pr.T, "measured" => wm, "K" => pr.K, "X" => pr.X, "H_GB" => pr.H / 1e9, "D_GB" => pr.D / 1e9)
    io = IOBuffer(); BA.memory_report(hier; io); say(String(take!(io)))
end
function dmon_rows(f)
    rows = NamedTuple[]; hdr = String[]
    for ln in eachline(f)
        if startswith(ln, "#")
            occursin("Time", ln) && (hdr = split(strip(ln[2:end])))
            continue
        end
        v = split(strip(ln)); (isempty(v) || length(v) != length(hdr)) && continue
        d = Dict(zip(hdr, v))
        tt = Dates.DateTime(Dates.today(), Dates.Time(d["Time"]))
        val(k) = (x = tryparse(Float64, get(d, k, "-")); x === nothing ? 0.0 : x)
        push!(rows, (; t = Dates.datetime2unix(tt), sm = val("sm"), rx = val("rxpci"), tx = val("txpci")))
    end
    return rows
end
rows = dmon_rows(dmonf)
tz = Dates.datetime2unix(Dates.now(Dates.UTC)) - Dates.datetime2unix(Dates.now())
for (name, a, b) in marks
    sel = [r for r in rows if a - 0.5 <= r.t + tz <= b + 0.5]
    isempty(sel) && continue
    rx = sum(r.rx for r in sel) * 1e6; tx = sum(r.tx for r in sel) * 1e6; sm = mean(r.sm for r in sel) / 100
    say(@sprintf("%s: %.1f s, NVML H2D %.1f GB (%.2f GB/s), D2H %.1f GB (%.2f GB/s), SM-busy %.3f (%d samples)", name, b - a, rx / 1e9, rx / 1e9 / (b - a), tx / 1e9, tx / 1e9 / (b - a), sm, length(sel)))
    summary[name]["nvml_h2d_GB"] = rx / 1e9; summary[name]["nvml_d2h_GB"] = tx / 1e9; summary[name]["sm_busy"] = sm
end
open(joinpath(outdir, "stream_$tag.toml"), "w") do io; TOML.print(io, summary); end
say("done")
