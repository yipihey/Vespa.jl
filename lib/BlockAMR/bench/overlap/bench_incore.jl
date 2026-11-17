# ADR-0009 benchmark (a), IN-CORE: a late P15 HybridZoom run restarted from a snapshot, N steps, measured three ways.
#
#   JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB FFTW_NUM_THREADS=1 julia -t 8 --project=lib/ZoomLPT/scripts/p10 \
#       lib/BlockAMR/bench/overlap/bench_incore.jl <case = N1 | M1> <outdir> [tag]
#
# Cases (read-only inputs under /zpool/nvme/data/tabel_scratch/deepzoom/p15):
#   N1 — the larger-region primary run (prep/, NDYN = 1, 12.6 M particles), snapshot z = 12 (step 672; production 1.88 s/step, 4.4 s on regrid steps)
#   M1 — the movie run (m1/, NDYN = 2, 6.9 M particles), snapshot z = 13 (step 655; production 8.4 s/step, 10.4 s on regrid steps)
# The setup is run15.jl's restart path (dynamic frame re-initialised at the set's mean position / momentum; snapshots carry no frame
# attributes, so the frame restarts from the CoM — performance-equivalent).  The step rule is run15's (rho10, ETA 0.05).
#
# Segments (each a multiple of the regrid cadence, 4 steps, so every segment holds the same number of regrid steps):
#   warm   BENCH_WARM steps (default 4)    — compilation
#   timers BENCH_NT steps (default 8)      — sync-accurate phase timers (enable_timers!) + host-wait/transfer counters
#   prof   BENCH_NP steps (default 8)      — device timeline (profile_device: busy fraction, syncs, bytes), timers off
#   plain  BENCH_NW steps (default 8)      — wall time per step with no instrumentation at all (the number to compare)
# BENCH_NSYS=1: instead, 4 steps inside CUDA.@profile external=true (run under `nsys profile --capture-range=cudaProfilerApi`).
# BENCH_DUMP=1 (ADR-0009 S5): dump one step's level-MG solve inputs + the solver's result (mgdump_<case>_L<l>.h5) for bsmg_offline.jl, exit.
# BENCH_EQUIV=1 BENCH_EQUIV_SOLVER=1: the three equivalence runs are dense, dense, sparse; =tight: sparse 1e-5, sparse 1e-5, sparse 1e-6.
# BENCH_MOVIE=1 (default): the production zoom-movie tap every step (written to <outdir>/movie_<tag>).
# S1 switches are read by BlockAMR from the environment (see ADR-0009 S1 / BASELINE.md).
using BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, Statistics, LinearAlgebra, Dates
const BA = BlockAMR; const ZL = ZoomLPT
case = ARGS[1]; outdir = ARGS[2]; tag = length(ARGS) >= 3 ? ARGS[3] : "base"
mkpath(outdir)
P15 = "/zpool/nvme/data/tabel_scratch/deepzoom/p15"
wd, snap, step0, NDYN = case == "N1" ? (joinpath(P15, "prep"), joinpath(P15, "prep/runN1/snap_z012.h5"), 672, 1) :
                        case == "M1" ? (joinpath(P15, "m1"), joinpath(P15, "m1/run/snap_z013.h5"), 655, 2) : error("case N1 | M1")
NWARM = parse(Int, get(ENV, "BENCH_WARM", "4")); NT = parse(Int, get(ENV, "BENCH_NT", "8")); NP = parse(Int, get(ENV, "BENCH_NP", "8")); NW = parse(Int, get(ENV, "BENCH_NW", "8"))
NSYS = get(ENV, "BENCH_NSYS", "0") == "1"; MOVIE = get(ENV, "BENCH_MOVIE", "1") == "1"
logio = open(joinpath(outdir, "bench_$(case)_$(tag).log"), "w")
say(args...) = (s = string("[", Dates.format(Dates.now(), "HH:MM:SS"), "] ", args...); println(s); println(logio, s); flush(logio); flush(stdout))
ETA = 0.05; DMAX = 0.02; DMIN = 2e-4; NREF = 8.0; BBLK = 8; NBUF = 2
cfg = TOML.parsefile(joinpath(wd, "run.toml")); be = BA.backend(:cuda)
tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"])
tier_h5 = h5open(cfg["tiers"], "r") do h; (; tier = Int.(read(h["tier"])), r_out = read(h["r_out"]), d = read(h["d"])); end
NB = cfg["NB"]; L = cfg["L"]; Ωm = cfg["Omega_m"]; RL = cfg["R_L"]; h_top = cfg["h_top"]
LT = ZL.LawTime(tab.growth); Ωc = LT.bg.Ωc + LT.bg.Ωb
mtier = Int8.(tier_h5.tier); tier0 = findall(==(0), tier_h5.tier)
lstat = maximum(max(0, ceil(Int, log2(h_top / d) - 1e-9)) for d in tier_h5.d); lmax = lstat + NDYN
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm, lin = ZL.lin_option(LT.bg, :all))
xrel0, prel0, astart = h5open(snap, "r") do h; (read(h["xrel"]), read(h["prel"]), read(HDF5.attributes(h)["a"])); end
xrel0 = Float64.(xrel0); prel0 = Float64.(prel0)
# ADR-0009 S3/S4 no-regression check: BENCH_MEM=stream selects the staging executor; the residency plan (budget = the
# device) finds that everything fits, so nothing streams and the executor is bypassed
get(ENV, "BENCH_MEM", "device") == "stream" && BA.set_memory_mode!(:stream)
say("overlap switches: ", string(BA.overlap_mode()), "; threads ", Threads.nthreads(), "; memory mode ", BA.memory_mode())
say("case $case tag $tag: restart from $snap at a = $astart (z = $(round(1 / astart - 1, digits = 3))), production step $step0; lmax $lmax (static $lstat + dyn $NDYN)")
const MGEPS = Ref(1e-5)
function build()
hier = AMRHierarchy(; nbase = (NB, NB, NB), ng = 3, B = BBLK, backend = :cuda, T = Float32, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(lmax, 1), scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
pol = BlockRefinementPolicy(; dthresh = NREF / 8.0^lstat, nbuf = NBUF, every = 4, lmax, dm_criterion = true, must_refine_lmax = lstat, must_refine_thr = 0.5)
hz = HybridZoom(hier, spec, it; x_rel = xrel0, p_rel = prel0, V = ic.V, a0 = astart, mode = :frame, gradient = :fd4amr, amr_levels = lmax, policy = pol, regrid_every = 4,
                mg = (ncycle = 12, mgeps = MGEPS[]), fine_idx = BA.to_device(be, Int32.(tier0), Int32), compensated = true)
BA.set_tiers!(hz, mtier; block = ic.V .^ (1 / 3), drive = mtier .== 0)
# The tier-following STATIC levels refine by presence of the FROZEN a_start positions (set_tier_refinement! caches the driving particles' positions at
# their first use).  A restart that froze the z = 12 positions instead would build a different (much smaller) static footprint than the production run
# had at this redshift, so freeze the IC positions (u = x_rel/L + 1/2 at a_start, frame mode), then restore the snapshot positions.
let P = hz.parts, sv = (Array(P.px), Array(P.py), Array(P.pz))
    for (c, f) in enumerate((:px, :py, :pz)); copyto!(getfield(P, f), Float32.(ic.xrel[c, :] ./ L .+ 0.5)); end
    BA.set_tier_refinement!(hz, tier_h5.d; rtier = mtier, r_out = tier_h5.r_out, nbuf = NBUF, marg_fac = 3.0)
    tref = BA._TIERREF[hz]; for l in 0:lmax-1; tref.static_parts(l); end
    for (c, f) in enumerate((:px, :py, :pz)); copyto!(getfield(P, f), sv[c]); end
end
BA.set_lattice_hole!(hz, ic.q)
# The production hierarchy grows over its ~170 regrids (the dynamic finest level's footprint cascades into the static levels' tiles), so a fresh
# restart reaches the production block counts only after repeated passes: regrid until the total changes by < 0.3 % (cap BENCH_RGPASS, default 30).
let prev = 0, npass = parse(Int, get(ENV, "BENCH_RGPASS", "30"))
    for ip in 1:npass
        BA.tier_regrid!(hz)
        tot = sum(length(lv.live) for lv in hier.levels)
        (ip > lmax + 1 && abs(tot - prev) < 0.003 * tot) && break
        prev = tot
    end
end
BA.hybrid_compute_accel!(hz, astart); CUDA.synchronize()
wq = ic.V ./ sum(ic.V); xd0 = collect(hz.xcq) .+ xrel0 * wq; pd0 = collect(hz.pf) .+ prel0 * wq
BA.set_dynamic_frame!(hz; source = :gathered, xd0, pd0)
BA.hybrid_compute_accel!(hz, astart); CUDA.synchronize()
return hz, hier
end
t0 = time()
hz, hier = build()
# ADR-0009 S2: BENCH_PSORT=1 sorts the particles by owner block at every force evaluation; BENCH_MOVIE_ASYNC=1 makes the movie tap asynchronous
get(ENV, "BENCH_PSORT", "0") == "1" && BA.enable_psort!(hz)
if BA.memory_mode() === :stream
    plan = BA.stream_plan(hier; budget = 44 * 2.0^30, touches = :global)
    say("stream plan: ", plan.fits ? "everything fits (executor bypassed)" : "stream L$(plan.streamed)")
    BA.stream_apply!(hier, plan)
end
MW = nothing
if MOVIE
    mv_ = ZoomMovie(); global MW = ZoomMovieWriter(joinpath(outdir, "movie_$(case)_$(tag)"), mv_, hier; eps_gas = 0.01, eps_dm = 0.05, mstep = 1, burst = 3,
                                                   axes = [3], box_length = L, length_unit = "comoving h^-1 Mpc")
    get(ENV, "BENCH_MOVIE_ASYNC", "0") == "1" && BA.zoommovie_async!(MW)
    zoommovie_hybrid_attach!(MW, astart; every = 1, dlna = 0.0)
end
live() = [length(hier.levels[l+1].live) for l in 0:min(lmax, length(hier.levels) - 1)]
say(@sprintf("setup %.1f s; %d particles; live blocks %s; GPU %.2f GiB", time() - t0, length(ic.V), string(live()), (CUDA.total_memory() - CUDA.free_memory()) / 2^30))
coreidx = findall((mtier .== 0) .& (vec(sqrt.(sum(abs2, ic.q; dims = 1))) .< RL)); coredev = BA.to_device(be, Int32.(coreidx), Int32)
function core_state(hz)
    px = Float64.(BA._orig_host(hz, hz.parts.px)[coreidx]); py = Float64.(BA._orig_host(hz, hz.parts.py)[coreidx]); pz = Float64.(BA._orig_host(hz, hz.parts.pz)[coreidx])
    cx, cy, cz = median(px), median(py), median(pz)
    r = sort!(sqrt.((px .- cx) .^ 2 .+ (py .- cy) .^ 2 .+ (pz .- cz) .^ 2) .* L)
    r10 = r[max(2, length(r) ÷ 10)]
    return (; ρ10 = 0.1 * (RL / r10)^3)
end
dlna_of(a, st) = clamp(ETA * ZL.lt_E(LT, a) / sqrt(1.5 * Ωc * a^-3 * max(1.0, st.ρ10)), DMIN, DMAX)
st = core_state(hz); nst = Ref(0); walls = Dict{String,Vector{Float64}}()
function steps!(seg, n)
    w = get!(walls, seg, Float64[])
    for _ in 1:n
        an = hz.a * exp(dlna_of(hz.a, st))
        ts = time(); BA.hybrid_step!(hz, an); CUDA.synchronize(); push!(w, time() - ts)
        nst[] += 1
        nst[] % 4 == 0 && (global st = core_state(hz))
    end
    return w
end
if get(ENV, "BENCH_COMPACT", "0") == "1"
    # ADR-0009 S2 accuracy study: N steps from the same restart; ref, ref (the run-to-run spread of the device atomics), then the sorted run and
    # the sorted runs that replace the live state by what the compact format stores (16-bit block offsets / f16 velocities) after EVERY step.
    MW === nothing || (zoommovie_hybrid_detach!(); global MW = nothing)
    NE = parse(Int, get(ENV, "BENCH_NE", "16"))
    function runC(mode)
        if hz !== nothing       # the per-HybridZoom registries are IdDicts: drop them or the previous run's pools stay alive
            for d in (BA._TIERS, BA._LATHOLE, BA._TIERREF, BA._DYNFRAME, BA._TIMEBINS, BA._MASSSUM, BA._PSORT); delete!(d, hz); end
            delete!(BA._PSORTPLAN, hz.hier)
        end
        global hz = nothing; global hier = nothing; GC.gc(true); CUDA.reclaim()
        h, hi = build(); global hz = h; global hier = hi; global st = core_state(hz)
        mode === :ref || BA.enable_psort!(hz; fetch_cum = true)
        ts = time()
        for _ in 1:NE
            an = hz.a * exp(dlna_of(hz.a, st)); BA.hybrid_step!(hz, an)
            mode in (:cpos, :cvel, :cboth) && BA.compact_roundtrip!(hz; pos = mode !== :cvel, vel = mode !== :cpos)
        end
        CUDA.synchronize(); w = time() - ts
        x = BA.hybrid_positions_rel(hz; to = :target); p = BA.hybrid_momenta_rel(hz)
        say(@sprintf("COMPACT %s: %d steps in %.1f s, z -> %.4f", string(mode), NE, w, 1 / hz.a - 1))
        return x, p
    end
    res = Dict{Symbol,Any}()
    for m in (:ref, :ref2, :psort, :cpos, :cvel, :cboth); res[m] = runC(m === :ref2 ? :ref : m); end
    x0, p0 = res[:ref]
    sets = (("tier0 core (r < R_L)", coreidx), ("tier 0", findall(==(0), mtier)), ("tier 1", findall(==(1), mtier)), ("tier 2", findall(==(2), mtier)), ("tier >= 3", findall(>=(3), mtier)))
    sm = Dict{String,Any}()
    for m in (:ref2, :psort, :cpos, :cvel, :cboth), (nm, sel) in sets
        isempty(sel) && continue
        x, p = res[m]
        dd = vec(sqrt.(sum(abs2, x0[:, sel] .- x[:, sel]; dims = 1))); dp = vec(sqrt.(sum(abs2, p0[:, sel] .- p[:, sel]; dims = 1))); pn = vec(sqrt.(sum(abs2, p0[:, sel]; dims = 1)))
        say(@sprintf("COMPACTERR %-6s %-22s n %8d: |dx| rms %.3e max %.3e h^-1Mpc ; |dp|/|p| rms %.3e max %.3e", string(m), nm, length(sel), sqrt(sum(abs2, dd) / length(dd)), maximum(dd),
                     sqrt(sum(abs2, dp ./ max.(pn, 1e-30)) / length(dp)), maximum(dp ./ max.(pn, 1e-30))))
        sm["$(m)_$(nm)_dx_rms"] = sqrt(sum(abs2, dd) / length(dd)); sm["$(m)_$(nm)_dx_max"] = maximum(dd)
    end
    open(joinpath(outdir, "compact_$(case)_$(tag).toml"), "w") do io; TOML.print(io, sm); end
    exit(0)
end
if get(ENV, "BENCH_EQUIV", "0") == "1"
    # ADR-0009 S1 acceptance on the production case: the same N steps from the same restart under the reference path, again under the
    # reference path (the run-to-run spread: device atomics in the CIC deposits make GPU runs non-reproducible at the last bit), and under S1.
    MW === nothing || (zoommovie_hybrid_detach!(); global MW = nothing)
    NE = parse(Int, get(ENV, "BENCH_NE", "8"))
    function runN(mode)
        # BENCH_EQUIV=solver (ADR-0009 S5): the three runs are dense, dense, sparse (S1 switches on) instead of ref, ref, s1
        if get(ENV, "BENCH_EQUIV_SOLVER", "0") == "1"
            BA.set_overlap!(:s1); BA.set_mgsolver!(mode === :s1 ? :sparse : :dense)
        elseif get(ENV, "BENCH_EQUIV_SOLVER", "0") == "bins"     # ADR-0009 S4: ref, ref, per-tier time bins (opt-in physics change)
            BA.set_overlap!(:s1)
        elseif get(ENV, "BENCH_EQUIV_SOLVER", "0") == "tight"   # sparse, sparse, sparse at mgeps 1e-6 (is the 1e-5 solve converged?)
            BA.set_overlap!(:s1); BA.set_mgsolver!(:sparse); MGEPS[] = mode === :s1 ? 1e-6 : 1e-5
        else
            BA.set_overlap!(mode)
        end
        global hz = nothing; global hier = nothing; GC.gc(true); CUDA.reclaim()
        h, hi = build()
        global hz = h; global hier = hi; global st = core_state(hz)
        if get(ENV, "BENCH_EQUIV_SOLVER", "0") == "bins" && mode === :s1
            BA.set_time_bins!(hz; tier = mtier, bmax = parse(Int, get(ENV, "BENCH_BMAX", "2")), tmin = parse(Int, get(ENV, "BENCH_BTMIN", "1")))
            say("time bins: ", string(BA._TIMEBINS[hz].counts[1:4]), " particles in bins 0..3")
        end
        ts = time(); for _ in 1:NE; an = hz.a * exp(dlna_of(hz.a, st)); BA.hybrid_step!(hz, an); end; CUDA.synchronize(); w = time() - ts
        x = BA.hybrid_positions_rel(hz; to = :target); p = BA.hybrid_momenta_rel(hz)
        say(@sprintf("EQUIV %s: %d steps in %.1f s, z -> %.4f, live %s", string(mode), NE, w, 1 / hz.a - 1, string(live())))
        return x, p, BA.dynamic_frame_state(hz)
    end
    x0, p0, d0 = runN(get(ENV, "BENCH_EQUIV_SOLVER", "0") == "bins" ? :s1ref : :ref); x1, p1, d1 = runN(:ref); x2, p2, d2 = runN(:s1)
    if get(ENV, "BENCH_EQUIV_SOLVER", "0") == "bins"     # per-tier position differences (fine particles in the core, coarse tiers)
        for (nm, sel) in (("tier0 core (r < R_L)", coreidx), ("tier 0", findall(==(0), mtier)), ("tier 1", findall(==(1), mtier)),
                          ("tier 2", findall(==(2), mtier)), ("tier >= 3", findall(>=(3), mtier)))
            isempty(sel) && continue
            dd = vec(sqrt.(sum(abs2, x0[:, sel] .- x2[:, sel]; dims = 1))); d1_ = vec(sqrt.(sum(abs2, x0[:, sel] .- x1[:, sel]; dims = 1)))
            say(@sprintf("BINS %-22s n %8d: |dx| bins−ref rms %.3e max %.3e h^-1Mpc ; ref−ref rms %.3e max %.3e", nm, length(sel),
                         sqrt(sum(abs2, dd) / length(dd)), maximum(dd), sqrt(sum(abs2, d1_) / length(d1_)), maximum(d1_)))
        end
    end
    dx(a, b) = maximum(abs, a .- b); rel(a, b) = maximum(abs, a .- b) / maximum(abs, a)
    say(@sprintf("EQUIV ref vs ref: max|dx| %.3e h^-1Mpc (rel %.2e), max|dp| %.3e, frame |dxd| %.3e ; identical bits: x %s p %s",
                 dx(x0, x1), rel(x0, x1), dx(p0, p1), maximum(abs, d0.xd .- d1.xd), x0 == x1, p0 == p1))
    say(@sprintf("EQUIV ref vs s1 : max|dx| %.3e h^-1Mpc (rel %.2e), max|dp| %.3e, frame |dxd| %.3e ; identical bits: x %s p %s",
                 dx(x0, x2), rel(x0, x2), dx(p0, p2), maximum(abs, d0.xd .- d2.xd), x0 == x2, p0 == p2))
    open(joinpath(outdir, "equiv_$(case)_$(tag).toml"), "w") do io
        TOML.print(io, Dict("steps" => NE, "refref_dx" => dx(x0, x1), "refs1_dx" => dx(x0, x2), "refref_dp" => dx(p0, p1), "refs1_dp" => dx(p0, p2),
                            "refref_bits" => x0 == x1, "refs1_bits" => x0 == x2))
    end
    exit(0)
end
if get(ENV, "BENCH_DUMP", "0") == "1"
    # ADR-0009 S5: dump the masked-MG level-solve inputs (pre-pass φ incl. Dirichlet ghosts, rhs, block origins) and the dense solver's
    # output for one step, for offline (CPU) solver development.  Written to <outdir>/mgdump_<case>_L<l>.h5.
    steps!("warm", parse(Int, get(ENV, "BENCH_DUMPWARM", "2")))
    done_ = Set{Int}()
    BA._MGDUMP[] = function (stage, hier_, l, lev, info)
        l in done_ && return
        sl = Int.(lev.live); st_ = lev.stride
        grab(a) = (h = Array(a); reduce(vcat, [h[(s-1)*st_+1:s*st_] for s in sl]))
        fn = joinpath(outdir, "mgdump_$(case)_L$(l).h5")
        if stage === :pre
            CUDA.synchronize()
            orig = reduce(hcat, [collect(Int128.(lev.meta[s].origin)) for s in sl])
            anc = orig[:, 1]; P = Int128(lev.P[1])
            rel = Int64.(mod.(orig .- anc .+ P ÷ 2, P) .- P ÷ 2)
            h5open(fn, "w") do h
                h["phi_pre"] = grab(lev.phi); h["rhs"] = grab(lev.rhs); h["rel"] = rel
                for (k, v) in pairs(info); HDF5.attributes(h)[string(k)] = Float64(v); end
                HDF5.attributes(h)["B"] = lev.B; HDF5.attributes(h)["ng"] = lev.ng; HDF5.attributes(h)["nd"] = lev.nd; HDF5.attributes(h)["stride"] = st_
                HDF5.attributes(h)["l"] = l
            end
        else
            CUDA.synchronize()
            h5open(fn, "r+") do h; h["phi_post"] = grab(lev.phi); HDF5.attributes(h)["defect"] = Float64(info.defect); end
            push!(done_, l); say("dumped L$l: $(length(sl)) blocks -> $fn")
        end
    end
    BA.reset_timers!(); BA.enable_timers!(true)
    ts = time(); steps!("dump", 1); say(@sprintf("dump step %.2f s", time() - ts))
    BA._MGDUMP[] = nothing
    io = IOBuffer(); BA.timer_report(; io); say(String(take!(io)))
    exit(0)
end
summary = Dict{String,Any}("overlap" => Dict(string(k) => v for (k, v) in BA.overlap_mode()), "threads" => Threads.nthreads(), "case" => case, "tag" => tag, "a_start" => astart, "z_start" => 1 / astart - 1, "particles" => length(ic.V), "live_start" => live())
steps!("warm", NWARM)
say(@sprintf("warm-up %d steps: %s s", NWARM, string(round.(walls["warm"], digits = 3))))
if NSYS
    CUDA.@profile external = true steps!("nsys", 4)
    say(@sprintf("nsys capture 4 steps: %s s", string(round.(walls["nsys"], digits = 3))))
else
    # (1) phase timers + host-wait counters
    BA.reset_timers!(); BA.enable_timers!(true); BA.reset_instrumentation!(); BA.enable_instrumentation!(true); BA.reset_bsmg_stats!()
    steps!("timers", NT)
    bs = BA.bsmg_stats(); summary["mgsolver"] = string(BA.mgsolver()); summary["bsmg_per_step"] = Dict(string(k) => v / NT for (k, v) in bs)
    say("level-MG solver $(BA.mgsolver()); block-sparse stats per step: ", string(Dict(k => v / NT for (k, v) in bs)),
        bs[:solves] > 0 ? @sprintf(" (%.2f iterations per solve)", bs[:iters] / max(1, bs[:solves] - bs[:entry])) : "")
    BA.enable_timers!(false)
    if haskey(ENV, "BAM_RGPROF") && !isempty(BA._TBUILD)      # per-table host build durations (BAM_RGPROF=1): mean / max seconds per (level, table)
        g = Dict{Tuple{Int,Symbol},Vector{Float64}}()
        for (nm, l, t0, t1) in BA._TBUILD; push!(get!(Vector{Float64}, g, (l, nm)), t1 - t0); end
        rows = sort(collect(g); by = kv -> -maximum(kv[2]))[1:min(end, 24)]
        say("table builds (level table: n, mean, max seconds):\n", join([@sprintf("  L%d %-6s %3d  %.3f  %.3f", k[1], k[2], length(v), mean(v), maximum(v)) for (k, v) in rows], "\n"))
    end
    io = IOBuffer(); BA.timer_report(; io); trep = String(take!(io)); say("phase timers over $NT steps:\n", trep)
    ins = BA.instrumentation(); io = IOBuffer(); BA.instrumentation_report(ins; nsteps = NT, io); say(String(take!(io)))
    summary["timers"] = Dict(string(p, "_L", l) => v / NT for ((p, l), v) in BA._TIMERS)
    summary["host_waits_per_step"] = ins.host_waits / NT
    summary["host_waits_by_site"] = Dict(string(k) => v / NT for (k, v) in ins.by_site)
    summary["h2d_MB_per_step"] = ins.h2d / NT / 1e6; summary["d2h_MB_per_step"] = ins.d2h / NT / 1e6
    summary["uploads_per_step"] = ins.h2d_n / NT
    say(@sprintf("timer steps: %s s (mean %.3f)", string(round.(walls["timers"], digits = 3)), mean(walls["timers"])))
    # (2) device timeline
    BA.reset_instrumentation!()
    pr = BA.profile_device(() -> steps!("prof", NP))
    ins2 = BA.instrumentation(); BA.enable_instrumentation!(false)
    say(@sprintf("PROFILE %d steps: wall %.3f s, busy %.4f, kernel %.3f s (%d kernels, %d launches), syncs %d (%.3f s in sync calls), H2D %.2f MB (%d), D2H %.2f MB (%d), D2D %.1f MB; site-counted host waits %d",
                 NP, pr.wall, pr.busy, pr.kernel_s, pr.nkernels, pr.nlaunch, pr.nsync, pr.sync_s, pr.h2d / 1e6, pr.nh2d, pr.d2h / 1e6, pr.nd2h, pr.d2d / 1e6, ins2.host_waits))
    say("top kernels:\n", join([@sprintf("  %-70s %7d %9.3f s", first(k.name, 70), k.n, k.s) for k in pr.by_kernel], "\n"))
    say("top API calls:\n", join([@sprintf("  %-40s %7d %9.3f s", k.name, k.n, k.s) for k in pr.by_api], "\n"))
    summary["profile"] = Dict("steps" => NP, "wall" => pr.wall, "busy" => pr.busy, "kernel_s" => pr.kernel_s, "nkernels" => pr.nkernels, "nlaunch" => pr.nlaunch,
                              "nsync_per_step" => pr.nsync / NP, "sync_s_per_step" => pr.sync_s / NP, "h2d_MB_per_step" => pr.h2d / NP / 1e6, "d2h_MB_per_step" => pr.d2h / NP / 1e6,
                              "site_host_waits_per_step" => ins2.host_waits / NP, "prof_step_walls" => walls["prof"])
    # (3) plain
    steps!("plain", NW)
    say(@sprintf("plain steps: %s s (mean %.3f, regrid steps mean %.3f, other mean %.3f)", string(round.(walls["plain"], digits = 3)), mean(walls["plain"]),
                 mean(walls["plain"][1:4:end]), mean(walls["plain"][setdiff(1:end, 1:4:end)])))
end
summary["walls"] = walls; summary["live_end"] = live(); summary["z_end"] = 1 / hz.a - 1
MW === nothing || (zoommovie_hybrid_detach!(); flush(MW); close(MW))
open(joinpath(outdir, "bench_$(case)_$(tag).toml"), "w") do io; TOML.print(io, summary); end
say(@sprintf("done: z %.3f -> %.3f, live %s, GPU %.2f GiB", 1 / astart - 1, 1 / hz.a - 1, string(live()), (CUDA.total_memory() - CUDA.free_memory()) / 2^30))
