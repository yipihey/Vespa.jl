# ADR-0009 benchmark (b), OUT-OF-CORE: a synthetic DM + gas W-cycle hierarchy whose pools exceed device memory, under `:managed` memory.
#
#   JULIA_CUDA_HARD_MEMORY_LIMIT=none FFTW_NUM_THREADS=1 julia -t 8 --project=lib/ZoomLPT/scripts/p10 \
#       lib/BlockAMR/bench/overlap/bench_ooc.jl <size = fit | over | tiny> <outdir> [tag] [nroot = 3]
#
# Hierarchy (B = 16, ng = 2, CTU hydro, f16 gas, masked-MG self-gravity on levels ≥ 1, RB on level 0, DM particles deposited on every level and
# gathered from the finest covering level, KDK per root step; strict 2:1 W-cycle: level l takes 2^l substeps):
#   L0 512³ (32768 blocks), L1 = a centred cube tiled by children of L0 blocks, L2 = a centred cube tiled by children of L1 blocks.
#   fit  : L1 side 448, L2 side 448           (77k blocks, 32 GB of pools + ~3.3 GB MG pyramids + 1.3 GB particles ≈ 0.8× of the 44 GB device)
#   full : L1 side 512, L2 side 512           (98k blocks, 41 GB of pools: ≈ 1.05×, just oversubscribed)
#   over : L1 side 512, L2 side 768           (176k blocks, 74 GB of pools + ~9.5 GB pyramids ≈ 1.9× the device)
#   tiny : L0 128³, L1 128, L2 128            (smoke test)
# Root steps: 1 = warm-up (compile + first touch), 2 = phase timers + host-wait counters, 3.. = plain.  PCIe bytes and the SM-busy fraction come
# from `nvidia-smi dmon -s ut` sampled every second (NVML PCIe throughput; driver paging included).
# Managed mode always runs with BlockAMR.disable_kernel_prefetch!() and advise_all_host! (the July lessons).
using BlockAMR, CUDA, KernelAbstractions, TOML, Printf, Statistics, Dates, Random
const BA = BlockAMR; const KA = KernelAbstractions
size_ = ARGS[1]; outdir = ARGS[2]; tag = length(ARGS) >= 3 ? ARGS[3] : "base"; NROOT = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 3
mkpath(outdir)
logio = open(joinpath(outdir, "ooc_$(size_)_$(tag).log"), "w")
say(args...) = (s = string("[", Dates.format(Dates.now(), "HH:MM:SS"), "] ", args...); println(s); println(logio, s); flush(logio); flush(stdout))
NB, S1, S2 = size_ == "fit" ? (512, 448, 448) : size_ == "full" ? (512, 512, 512) : size_ == "over" ? (512, 512, 768) : size_ == "tiny" ? (128, 128, 128) :
              error("size fit | full | over | tiny")
MODE = Symbol(get(ENV, "BENCH_MEM", "managed")); NP = parse(Int, get(ENV, "BENCH_NP", size_ == "tiny" ? "1000000" : "32000000"))
BA.set_memory_mode!(MODE)
MODE === :managed && BA.disable_kernel_prefetch!()
get(ENV, "BENCH_MANAGED_FORCE", "0") == "1" && BA.set_overlap_managed!(true)     # S1's :mgpipe/:mgfuse also under :managed (dense solver)
say("size $size_ tag $tag: memory mode $MODE, level-MG solver $(BA.mgsolver()), managed force $(BA._MANAGED_FORCE[]), overlap ", string(BA.overlap_mode()), ", threads ", Threads.nthreads(), ", particles $NP, root steps $NROOT")
B = 16
t0 = time()
hier = AMRHierarchy(; nbase = (NB, NB, NB), B, ng = 2, backend = :cuda, T = Float32, nsp = 0, gamma = 5 / 3, cfl = 0.3, Lcap = 2, scheme = :ctu)
BA.reserve!(hier.levels[1], (NB ÷ B)^3 + 8)
init_base_level!(hier)
# tile a centred cube of `side` level-l cells with children of level-(l−1) blocks (offsets 0 | B/2: lattice-aligned children)
function tile_level!(hier, l, side)
    plev = hier.levels[l]; Pp = Int(plev.P[1]); half = side ÷ 4          # parent cells covered: side/2, centred
    lo = Pp ÷ 2 - half; hi = Pp ÷ 2 + half
    parents = [s for s in plev.live if all(d -> lo <= Int(plev.meta[s].origin[d]) < hi, 1:3)]
    lev = BA.ensure_level!(hier, l); BA.reserve!(lev, 8 * length(parents) + 8)
    for p in parents, oz in (0, B ÷ 2), oy in (0, B ÷ 2), ox in (0, B ÷ 2)
        BA.add_block!(hier, l, p, (ox, oy, oz); sync = false)
    end
    BA.sync_live!(lev)
    return length(lev.live)
end
n1 = tile_level!(hier, 1, S1); n2 = tile_level!(hier, 2, S2)
for l in 0:2
    BA.build_level_tables!(hier, l); l >= 1 && BA.build_cf_register!(hier, l)
end
@kernel function _ic_k!(D, Tau, Ge, stride::Int32)
    i = @index(Global)
    @inbounds begin
        s = (i - 1) ÷ stride
        x = Float32(((i - 1) % stride)) * 1.0f-3 + Float32(s) * 0.37f0
        D[i] = Float16(1.0f0 + 0.05f0 * sin(x))
        Tau[i] = Float16(1.5f-2); Ge[i] = Float16(1.5f-2)
    end
end
for lev in hier.levels
    _ic_k!(lev.be)(lev.D, lev.Tau, lev.Ge, Int32(lev.stride); ndrange = length(lev.D))
end
for l in 0:2; BA.update_scales!(hier, l); end
rng = Xoshiro(42)
dev(a) = BA.to_device(hier.be, a, Float32)
parts = (px = dev(rand(rng, Float32, NP)), py = dev(rand(rng, Float32, NP)), pz = dev(rand(rng, Float32, NP)),
         vx = BA.device_zeros(hier.be, Float32, (NP,)), vy = BA.device_zeros(hier.be, Float32, (NP,)), vz = BA.device_zeros(hier.be, Float32, (NP,)))
pax = BA.device_zeros(hier.be, Float32, (NP,)); pay = similar(pax); paz = similar(pax)
mass_code = 0.2 / NP
MODE === :managed && BA.advise_all_host!(hier)
CUDA.synchronize()
io = IOBuffer(); BA.memory_report(hier; io); mrep = String(take!(io))
say(@sprintf("setup %.1f s: blocks %s; GPU used %.2f GiB of %.2f\n", time() - t0, string([length(l.live) for l in hier.levels]),
             (CUDA.total_memory() - CUDA.free_memory()) / 2^30, CUDA.total_memory() / 2^30), mrep)
sg = (coef = 1.0e-3, nsweep = 4, nsweep0 = 4, rho_mean = 1.0, use_dm = true, mg = true, ncycle = 2, nu1 = 3, nu2 = 3, nub = 40, mgeps = 1e-6)
ENV["BAM_MGMAXCYC"] = get(ENV, "BAM_MGMAXCYC", "6")
# NVML sampler (PCIe rx = host→device, tx = device→host, MB/s; sm = % of time a kernel ran)
dmonf = joinpath(outdir, "ooc_$(size_)_$(tag).dmon")
dmon = run(pipeline(`nvidia-smi dmon -s ut -d 1 -o T`; stdout = dmonf, stderr = devnull); wait = false)
marks = Tuple{String,Float64,Float64}[]
function root_step!(i)
    ts = time(); be = hier.be
    _t = BA._tic(be)
    for l in 0:2
        deposit_particles_level!(hier, l, parts; mass_code)
    end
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
    CUDA.synchronize()
    return time() - ts
end
summary = Dict{String,Any}("mgsolver" => string(BA.mgsolver()), "managed_force" => BA._MANAGED_FORCE[], "size" => size_, "tag" => tag, "mode" => string(MODE), "blocks" => [length(l.live) for l in hier.levels], "np" => NP,
                           "overlap" => Dict(string(k) => v for (k, v) in BA.overlap_mode()))
walls = Float64[]
try
    for i in 1:NROOT
        timers = i == 2
        if timers
            BA.reset_timers!(); BA.enable_timers!(true); BA.reset_instrumentation!(); BA.enable_instrumentation!(true)
            BA.reset_bsmg_stats!(); get(ENV, "BENCH_MGHIST", "0") == "1" && (BA._BSMG_HIST[] = Any[])
        end
        tw = time(); w = root_step!(i); push!(walls, w); push!(marks, ("root$i", tw, tw + w))
        say(@sprintf("root step %d: %.2f s%s; GPU used %.2f GiB", i, w, timers ? " (timers)" : "", (CUDA.total_memory() - CUDA.free_memory()) / 2^30))
        if timers
            BA.enable_timers!(false); ins = BA.instrumentation(); BA.enable_instrumentation!(false)
            iob = IOBuffer(); BA.timer_report(; io = iob); say(String(take!(iob)))
            iob = IOBuffer(); BA.instrumentation_report(ins; nsteps = 1, io = iob); say(String(take!(iob)))
            summary["host_waits_per_root"] = ins.host_waits; summary["host_waits_by_site"] = Dict(string(k) => v for (k, v) in ins.by_site)
            summary["timers"] = Dict(string(p, "_L", l) => v for ((p, l), v) in BA._TIMERS)
            bs = BA.bsmg_stats(); summary["bsmg_per_root"] = Dict(string(k) => v for (k, v) in bs)
            say("block-sparse MG per root step: ", string(bs))
            h = BA._BSMG_HIST[]
            if h !== nothing
                for x in h; x[2] <= 0 && say(@sprintf("  MG L%d %s r/‖rhs‖ %.2e", x[1], x[2] == 0 ? "entry" : "final", x[3] / x[4])); end
                say("  iterations per solve: ", string([count(y -> y[2] > 0, h[i:something(findnext(y -> y[2] == -1, h, i), length(h))]) for i in findall(y -> y[2] == 0, h)]))
                BA._BSMG_HIST[] = nothing
            end
        end
    end
finally
    sleep(2.5); kill(dmon)
end
summary["walls"] = walls
# integrate the dmon samples over each root step
function dmon_rows(f)
    rows = NamedTuple[]
    hdr = String[]
    for ln in eachline(f)
        if startswith(ln, "#")
            occursin("Time", ln) && (hdr = split(strip(ln[2:end])))
            continue
        end
        v = split(strip(ln)); isempty(v) && continue
        length(v) == length(hdr) || continue
        d = Dict(zip(hdr, v))
        tt = Dates.DateTime(Dates.today(), Dates.Time(d["Time"]))
        val(k) = (x = tryparse(Float64, get(d, k, "-")); x === nothing ? 0.0 : x)
        push!(rows, (; t = Dates.datetime2unix(tt) + (Dates.datetime2unix(Dates.now()) - time()) * 0, sm = val("sm"), rx = val("rxpci"), tx = val("txpci")))
    end
    return rows
end
rows = dmon_rows(dmonf)
tz = Dates.datetime2unix(Dates.now(Dates.UTC)) - Dates.datetime2unix(Dates.now())     # dmon prints local time
for (name, a, b) in marks
    sel = [r for r in rows if a - 0.5 <= r.t + tz <= b + 0.5]
    isempty(sel) && continue
    rx = sum(r.rx for r in sel) * 1e6; tx = sum(r.tx for r in sel) * 1e6; sm = mean(r.sm for r in sel) / 100
    say(@sprintf("%s: %.1f s, H2D %.1f GB (%.2f GB/s), D2H %.1f GB (%.2f GB/s), SM-busy %.3f (%d samples)", name, b - a, rx / 1e9, rx / 1e9 / (b - a), tx / 1e9, tx / 1e9 / (b - a), sm, length(sel)))
    summary[name] = Dict("wall" => b - a, "h2d_GB" => rx / 1e9, "d2h_GB" => tx / 1e9, "sm_busy" => sm, "nsamples" => length(sel))
end
open(joinpath(outdir, "ooc_$(size_)_$(tag).toml"), "w") do io; TOML.print(io, summary); end
say("done")
