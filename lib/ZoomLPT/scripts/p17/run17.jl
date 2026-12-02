# P17: run16.jl with (a) a THIN on-device halo tracker (selection, shrinking sphere, spherical overdensity and coarse census on the GPU; only scalars are read back) every P17_TRACK_EVERY (8) steps
#   plus an adaptive bracket: every step once the M_200m trend predicts the 1e6 Msun crossing before the next scheduled call (until the crossing is found), (b) the per-step core statistics
#   (the step rule) unchanged from P16, (c) fine (tier-0) snapshots OFF unless P17_FINE=1 (unused by the analysis), (d) diagnostics timers (tracker, core, snapshots, MG/memory reports) and an
#   overhead summary against the physics (hybrid_step! + sync), (e) P17_PROBE=<k>: memory probe = build, take k steps, inventory of every device array reachable from the HybridZoom and the BlockAMR
#   registries (per-particle vs grid, intrinsic bytes) against CUDA.jl's pool (used / reserved), then exit, (f) P17_NOCOMP=1: no compensated drift (memory lever, declared).
# P16 (ADR-0009 code): (e) the ASYNCHRONOUS movie tap (zoommovie_async! before zoommovie_hybrid_attach!), (f) MG HEALTH per output from the solver's counters: block-sparse solves / iterations / entry exits /
#   capped (BlockAMR.bsmg_stats) and guard reverts (BAM_BSMG_DIAG=1, set here unless P16_MGDIAG=0), plus dense-solver fallbacks per level (MG dump hook: a sparse solve emits :pre,:post; a fallback emits an extra :pre),
#   written to mg_health.csv, (g) memory_report + stream_plan(budget = P16_BUDGET_GIB, touches = :global) at the start and at every output (memory.log), (h) P13C_NREF in tier-0 particle masses per cell.
# P16: run15.jl with (a) P16_STOP_AT_LAST_OUTPUT=1 (the run ends at the last P15_ZOUT output, the table is valid further), (b) an ONLINE M_200m=1e6 Msun crossing detector (halo tracker every step once M_200m > 0.7e6 Msun;
#   the first step with M_200m >= 1e6 writes snap_Mcross.h5 and crossing.txt), (c) snapshot names snap_zZZZ.F.h5 (non-integer outputs), (d) P16_MAXWALL seconds: stop gracefully with a checkpoint (budget guard).
#   P16_H (0.6766) converts h^-1 Msun to Msun.
# P15: run14.jl with (a) the BlockAMR zoom-movie tap (DM only, tier-mass-weighted NGP, one tap per global step thinned by P15_MOVIE_DLNA) streaming to P15_MOVIE=<dir>,
# (b) an on-device halo tracker every 4 steps -> halo_track.csv (centre in box fractions = the movie camera path, R_200m, M_200m, coarse particles inside R_200),
# (c) P15_ZOUT (comma list of snapshot redshifts), P15_NOTAP=1 for the passivity comparison.  Everything else is run14.jl.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB P14_FRAME=dyn P15_MOVIE=<dir> julia -t 8 --project=lib/ZoomLPT/scripts/p10 run15.jl <workdir (run.toml)> [MAXSTEPS=0] [TAG=run]
# P14: run13c.jl with (a) the frame choice P14_FRAME = table (default, the P13c frame) | dyn (dynamic frame, source :gathered) | dynl1 (dynamic frame, source :l1) | g0 (post-hoc zero-mean option),
# (b) outputs z = 30,25,20,18,17,16,15,14,13,12,11,10, (c) extra per-output frame diagnostics (dynamic-frame drift, CoM), (d) a position dump of the first MAXSTEPS steps for old-vs-new comparisons (P14_DUMP=1),
# (e) a restart that re-initialises the dynamic frame from the checkpoint's mean position / momentum, (f) P14_CKPT_EVERY, P14_RUNTOML (default run.toml of the workdir).
#   JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB julia -t 8 --project=lib/ZoomLPT/scripts/p10 run14.jl <workdir> [MAXSTEPS=0 (full)] [TAG=run]
# P13c: run the prepared 3-sigma 1e6 Msun zoom (prepare13c.jl; adapted from p12/run_p12.jl) in BlockAMR's HybridZoom on the GPU, ALL-MATTER Poisson source (DM-only, lin_option(bg, :all)):
#   spherical particle tiers, isolated topgrid, tier-following static AMR (one level per tier, B = 8, marg_fac 3 trim), lattice hole, gradient = :fd4amr (ng = 3), cube-averaged coarse softening,
#   compensated (double-float) drift, dynamic refinement on tier-0 particles beyond the static levels (P13C_NDYN levels), table Phi_ext + zone-S shell + frame force, periodic-dipole term OFF.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB julia -t 8 --project=lib/ZoomLPT/scripts/p10 run13c.jl <workdir> [MAXSTEPS=0 (full)] [TAG=run]
# env: P13C_NDYN (2), P13C_ETA (0.05), P13C_DLNA_MAX (0.02), P13C_DLNA_MIN (2e-4), P13C_NREF (8 tier-0 particles per cell), P13C_RESTART (checkpoint file), P13C_NOAMR=1 (topgrid only)
using BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, Statistics, LinearAlgebra, Dates
const BA = BlockAMR; const ZL = ZoomLPT
get(ENV, "P16_MGDIAG", "1") == "1" && (ENV["BAM_BSMG_DIAG"] = "1")
wd = ARGS[1]; maxsteps = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 0; TAG = length(ARGS) >= 3 ? ARGS[3] : "run"
NDYN = parse(Int, get(ENV, "P13C_NDYN", "2")); ETA = parse(Float64, get(ENV, "P13C_ETA", "0.05")); DMAX = parse(Float64, get(ENV, "P13C_DLNA_MAX", "0.02")); DMIN = parse(Float64, get(ENV, "P13C_DLNA_MIN", "2e-4"))
NREF = parse(Float64, get(ENV, "P13C_NREF", "8")); BBLK = 8; NBUF = parse(Int, get(ENV, "P13C_NBUF", "2"))
out = joinpath(wd, TAG); mkpath(out)
logio = open(joinpath(out, "run.log"), "a"); say(args...) = (s = string("[", Dates.format(Dates.now(), "HH:MM:SS"), "] ", args...); println(s); println(logio, s); flush(logio); flush(stdout))
cfg = TOML.parsefile(joinpath(wd, get(ENV, "P13C_RUNTOML", "run.toml"))); be = BA.backend(:cuda)
CUDA.zeros(Float32, 1); CUDA.synchronize()     # P18: claim the GPU (a context visible to nvidia-smi) BEFORE the minute-long IC read: the shared-GPU check of other jobs saw an idle card
tread_ = time(); tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"]; lean = get(ENV, "P17_ICS_LEAN", "1") == "1")
say(@sprintf("read table + ics: %.1f s (%s, %s: xrel %s)", time() - tread_, ic.format, get(ENV, "P17_ICS_LEAN", "1") == "1" ? "lean" : "eager", string(typeof(ic.xrel).name.name)))
# round 5: a lean deepzoom-ics/2 read gives exact LAZY views (xrel, q, V: AbstractArray{Float64}, no Float64 per-particle copies; prel Float32); HDF5 writes of
# such views go through _h5vec! (chunked, no full Float64 copy)
function _h5vec!(h, name, v::AbstractVector)
    v isa Array && return (h[name] = v)
    d = HDF5.create_dataset(h, name, HDF5.datatype(eltype(v)), HDF5.dataspace((length(v),)); chunk = (min(length(v), 1 << 22),))
    for lo in 1:(1 << 24):length(v); r = lo:min(lo + (1 << 24) - 1, length(v)); d[r] = v[r]; end
    close(d); return nothing
end
tier_h5 = h5open(cfg["tiers"], "r") do h; (; tier = Int8.(read(h["tier"])), r_out = read(h["r_out"]), d = read(h["d"])); end
# ic-l29: mask-shaped finest tiers: the outer-rim trim of the tier-following refinement follows the mask regions (ZoomLPT.make_rim_trim); needs the non-lean particle store (BAM_PLEAN=0)
const MASKM = h5open(h -> haskey(h, "tiermask") ? ZoomLPT.read_tier_mask(h) : nothing, cfg["tiers"], "r")
MASKM !== nothing && get(ENV, "BAM_PLEAN", "1") != "0" && error("this IC set has mask-shaped tiers: run with BAM_PLEAN=0 (the lean particle store's device trim is spherical)")
NB = cfg["NB"]; L = cfg["L"]; Ωm = cfg["Omega_m"]; RL = cfg["R_L"]; R_T = cfg["R_T"]; h_top = cfg["h_top"]; J = cfg["J"]; dxf = cfg["dx_fine"]
LT = ZL.LawTime(tab.growth); Ωc = LT.bg.Ωc + LT.bg.Ωb      # all matter clusters
a0 = cfg["a_start"]; a_end = cfg["a_end"]; a_end_tol = cfg["a_end"] * (1 + 1e-6)
zout = parse.(Float64, split(get(ENV, "P15_ZOUT", "30,25,20,18,17,16.5,16,15.5"), ",")); ATOL = 1e-6   # P11 fix: outputs matched with a relative tolerance 1e-6 (P11 used 1e-9 against a_end rounding) and the last step lands on the output exactly
zout = [z for z in zout if 1 / (1 + z) <= a_end * (1 + ATOL)]; aout = [1 / (1 + z) for z in zout]
get(ENV, "P16_STOP_AT_LAST_OUTPUT", "0") == "1" && !isempty(aout) && (a_end = aout[end]; a_end_tol = a_end * (1 + 1e-6))
if !isempty(aout) && abs(aout[end] / a_end - 1) < ATOL; a_end = aout[end]; end   # a_end snaps to the last output
# l29-run: O(chunk) helpers (no n-sized Float64 temporaries: at level 29 each is 50 GB)
function vwmean(f::AbstractVector, V::AbstractVector)         # sum_i f[i] V[i] / sum_i V[i] (Float64, threaded chunks)
    n = length(V); nt = Threads.nthreads(); ch = cld(n, nt); sf = zeros(nt); sv = zeros(nt)
    Threads.@threads :static for t in 1:nt
        a = 0.0; b = 0.0
        @inbounds for i in (t - 1) * ch + 1:min(n, t * ch); v = Float64(V[i]); a += Float64(f[i]) * v; b += v; end
        sf[t] = a; sv[t] = b
    end
    return sum(sf) / sum(sv)
end
rowwmean(M::AbstractMatrix, V::AbstractVector) = [vwmean(view(M, c, :), V) for c in 1:size(M, 1)]
function _tfind_eq(a::AbstractVector, x)                     # findall(==(x), a), order-preserving, threaded
    n = length(a); nt = Threads.nthreads(); ch = cld(n, nt); parts = Vector{Vector{Int}}(undef, nt)
    Threads.@threads :static for t in 1:nt
        v = Int[]; @inbounds for i in (t - 1) * ch + 1:min(n, t * ch); a[i] == x && push!(v, i); end; parts[t] = v
    end
    return reduce(vcat, parts)
end
function _core_find(mt::AbstractVector{Int8}, q::AbstractMatrix, rc::Float64)   # tier 0 and |q| < rc
    n = length(mt); nt = Threads.nthreads(); ch = cld(n, nt); parts = Vector{Vector{Int}}(undef, nt)
    Threads.@threads :static for t in 1:nt
        v = Int[]
        @inbounds for i in (t - 1) * ch + 1:min(n, t * ch)
            mt[i] == 0 || continue
            sqrt(Float64(q[1, i])^2 + Float64(q[2, i])^2 + Float64(q[3, i])^2) < rc && push!(v, i)
        end
        parts[t] = v
    end
    return reduce(vcat, parts)
end
# P19 / ADR-0009 S9: P19_SORT=1 orders the particles by Lagrangian radius |q| (the final halo's particles are the innermost ones), so that the streamed tiles are nearly bin-pure
PERM = nothing
if get(ENV, "P19_SORT", "0") == "1"
    tsort_ = time(); global PERM = sortperm(Float32.(vec(sqrt.(sum(abs2, ic.q; dims = 1)))))
    pm_(a) = a isa AbstractMatrix ? a[:, PERM] : a isa AbstractVector ? a[PERM] : a
    global ic = merge(ic, (; x = pm_(ic.x), xrel = pm_(ic.xrel), prel = ic.prel === nothing ? nothing : pm_(ic.prel), p = pm_(ic.p), V = pm_(ic.V), level = pm_(ic.level), q = pm_(ic.q)))
    global tier_h5 = merge(tier_h5, (; tier = tier_h5.tier[PERM]))
    say(@sprintf("P19_SORT: particles ordered by Lagrangian radius (%.1f s)", time() - tsort_))
end
n = length(ic.V); mtier = tier_h5.tier; tier0 = _tfind_eq(mtier, Int8(0))
d_tier = tier_h5.d
# P18: P18_LSTAT_MAX=<l> caps the static tier levels at l (the tiers finer than h_top/2^l refine only to l): level-28 ICs with the finest cell of P16 A / P17b
# (0.122 kpc/h = level 7 at h_top 15.6 kpc/h) instead of the tier-0 spacing (level 8).  NREF keeps its meaning (tier-0 masses per cell at the finest static level).
LSTAT_MAX = parse(Int, get(ENV, "P18_LSTAT_MAX", "99"))
LSTAT_MAX < 99 && (d_tier = max.(d_tier, h_top / 2.0^LSTAT_MAX))
lstat = maximum(max(0, ceil(Int, log2(h_top / d) - 1e-9)) for d in d_tier); lmax = lstat + (get(ENV, "P13C_NOAMR", "0") == "1" ? -lstat : NDYN)
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm, lin = ZL.lin_option(LT.bg, :all))      # P13: ALL-MATTER Poisson source
restart = get(ENV, "P13C_RESTART", "")
xrel0 = ic.xrel; prel0 = ic.prel; astart = a0; step0 = 0
if !isempty(restart)
    h5open(restart, "r") do h
        global xrel0 = read(h["xrel"]); global prel0 = read(h["prel"]); global astart = read(HDF5.attributes(h)["a"]); global step0 = Int(read(HDF5.attributes(h)["step"]))
        at = HDF5.attributes(h)
        if haskey(at, "xd")           # P14: the checkpoint of a dynamic-frame run holds x, p relative to the DYNAMIC frame; re-express them about the table frame (HybridZoom is built there)
            global XD_CK = read(at["xd"]); global PD_CK = read(at["pd"])
        end
    end
    say("RESTART from $restart at a = $astart (z = $(1/astart - 1)), step $step0")
end
PERM !== nothing && !isempty(restart) && (global xrel0 = xrel0[:, PERM]; global prel0 = prel0[:, PERM])
if @isdefined(XD_CK)
    _D, _xcq, _pf = BA._frame(spec, astart)
    global xrel0 = xrel0 .+ (XD_CK .- collect(_xcq)); global prel0 = prel0 .+ (PD_CK .- collect(_pf))
    say(@sprintf("restart from a dynamic-frame checkpoint: frame offset from the table frame %.3e h^-1Mpc (%.2e R_T)", norm(XD_CK .- collect(_xcq)), norm(XD_CK .- collect(_xcq)) / R_T))
end
hier = AMRHierarchy(; nbase = (NB, NB, NB), ng = 3, B = BBLK, backend = :cuda, T = Float32, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(lmax, 1), scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
pol = lmax == 0 ? nothing : BlockRefinementPolicy(; dthresh = NREF / 8.0^lstat, nbuf = NBUF, every = 4, lmax, dm_criterion = true, must_refine_lmax = lstat, must_refine_thr = 0.5)
PSTREAM = (ps_ = get(ENV, "P17_PSTREAM", ""); isempty(ps_) ? nothing : (v = parse.(Int, split(ps_, ",")); (tile = v[1], K = v[2])))
const PSTR = PSTREAM !== nothing
# P17b: positions (Float32 box units, original order) for the diagnostics; streamed particles: the pinned host store (only position-moving pending ops are flushed)
function pos_host(hz); ps = BA._PSTREAM[hz]; BA._ps_flush!(ps; positions = true); BA._ps_sync!(ps)
    BA._psg(ps) === nothing && (h = ps.main.host; return (h[:px], h[:py], h[:pz]))
    return (BA._ps_host_orig(ps, :px), BA._ps_host_orig(ps, :py), BA._ps_host_orig(ps, :pz))     # S8: the store is sorted by chunk
end
part_host(hz, f) = PSTR ? BA._hz_host(hz, f) : BlockAMR.to_host(getfield(hz.parts, f))
acc_host(hz, f) = PSTR ? BA._hz_host(hz, f) : BlockAMR.to_host(getfield(hz, f))
_rss_gb() = (for l in eachline("/proc/self/status"); startswith(l, "VmRSS:") && return parse(Int, split(l)[2]) / 1e6; end; NaN)
_hwm_gb() = (for l in eachline("/proc/self/status"); startswith(l, "VmHWM:") && return parse(Int, split(l)[2]) / 1e6; end; NaN)
t0 = time()
hz = HybridZoom(hier, spec, it; x_rel = xrel0, p_rel = prel0, V = ic.V, a0 = astart, mode = :frame, gradient = :fd4amr, amr_levels = lmax, policy = pol, regrid_every = 4,
                mg = (ncycle = 12, mgeps = 1e-5), fine_idx = PSTREAM === nothing ? BA.to_device(be, Int32.(tier0), Int32) : nothing, compensated = get(ENV, "P17_NOCOMP", "0") != "1",
                pstream = PSTREAM)     # P17b: P17_PSTREAM=tile,K -> streamed particles (ADR-0009 S7; as bench_s7_hz.jl); the diagnostics read the host store (pos_host, part_host)
tsay(tag) = say(@sprintf("  setup %-28s %7.1f s  (host RSS %.1f GB, CUDA used %.2f GiB)", tag, time() - t0, _rss_gb(), (CUDA.total_memory() - CUDA.free_memory()) / 2^30))
tsay("HybridZoom")
BA.set_tiers!(hz, mtier; block = ic.V .^ (1 / 3), drive = mtier .== 0); tsay("set_tiers!")
if lmax > 0
    RIM = MASKM === nothing ? nothing : ZoomLPT.make_rim_trim(MASKM, ic.x_c0, L, tier_h5.r_out; Lbox = (hasproperty(ic, :origin) && ic.origin !== nothing ? ic.origin.boxlength : 16384.0))
    BA.set_tier_refinement!(hz, d_tier; rtier = mtier, r_out = tier_h5.r_out, nbuf = NBUF, marg_fac = 3.0, rim = RIM)
end
tsay("set_tier_refinement!")
BA.set_lattice_hole!(hz, ic.q); tsay("set_lattice_hole!")
# S8 (ADR-0009): P18_STREAM=<levels> (e.g. "7,8") streams those grid levels together with the streamed particles; a level that cannot
# exist on the device is born pool-less in the regrid that creates it and streamed right after (P18_CHUNK blocks per chunk, K = 3)
SLEV = (s_ = get(ENV, "P18_STREAM", ""); isempty(s_) ? Int[] : parse.(Int, split(s_, ",")))
isempty(SLEV) || BA.set_memory_mode!(:stream)
lmax > 0 && for k_ in 1:lmax+1
    # S8: the deepest streamed level is born pool-less; every requested level is streamed right after the regrid that creates it
    # (the regrid creates the level objects up to lmax at once, empty: the deepest streamed one is made pool-less while empty)
    (!isempty(SLEV) && maximum(SLEV) < length(hier.levels)) && BA.defer_level!(hier, maximum(SLEV))
    BA.tier_regrid!(hz)
    isempty(SLEV) || BA._ensure_all_tables!(hier)
    for l in sort(SLEV)
        (l < length(hier.levels) && !isempty(hier.levels[l+1].live) && !BA.is_streamed(hier, l)) || continue
        BA.stream_level!(hier, l; chunk_blocks = parse(Int, get(ENV, "P18_CHUNK", "16384")), K = 3); tsay("stream_level!($l)")
    end
    tsay("tier_regrid! $k_")
end
BA.hybrid_compute_accel!(hz, astart); CUDA.synchronize()
D_, xcq_, pf_, gf_, dq_ = BA._frame(spec, astart)
wmacc() = L .* [vwmean(acc_host(hz, c), ic.V) for c in (:ax, :ay, :az)]         # = (A' .* L) * w0 without the 3 x n Float64 matrix
Aw_ = wmacc()
ID_PP = norm(rowwmean(prel0, ic.V)) / norm(collect(pf_)); ID_GG = norm(Aw_) / norm(collect(gf_))
isempty(restart) && say(@sprintf("S1 IDENTITY a_start: <p'>/|p_f| = %.3e  <g'>/|g_f| = %.3e  (|p_f| = %.4e |g_f| = %.4e |<g'>| = %.3e)", ID_PP, ID_GG, norm(collect(pf_)), norm(collect(gf_)), norm(Aw_)))
if get(ENV, "P13C_DECOMP", "0") == "1"      # mean acceleration at a_start by component (P6c/P10d method)
    gfv = collect(gf_)
    function meanacc(; ext, hole, shell, frame)
        hz.use_ext = ext; hz.use_hole = hole; hz.use_shell = shell
        BA.hybrid_compute_accel!(hz, astart); CUDA.synchronize()
        A = wmacc()
        frame || (A = A .- gfv); return A
    end
    lat = BA._LATHOLE[hz]
    T = Dict("self" => meanacc(ext = false, hole = false, shell = false, frame = false), "shell" => meanacc(ext = false, hole = false, shell = true, frame = false),
             "ext" => meanacc(ext = true, hole = false, shell = false, frame = false), "total" => meanacc(ext = true, hole = true, shell = true, frame = true))
    say(@sprintf("DECOMP |g_f| %.4e frame force %s", norm(gfv), string(round.(gfv, sigdigits = 4))))
    for k in ("self", "shell", "ext"); d = k == "self" ? T[k] : T[k] .- T["self"]; say(@sprintf("DECOMP %-6s %s |.|/|g_f| = %.3e", k, string(round.(d, sigdigits = 4)), norm(d) / norm(gfv))); end
    say(@sprintf("DECOMP TOTAL  %s |.|/|g_f| = %.3e", string(round.(T["total"], sigdigits = 4)), norm(T["total"]) / norm(gfv)))
    al1 = ZL.table_eval(tab, D_); say("DECOMP table l=1 (y,z,x) ", string(round.(al1[1][2:4], sigdigits = 4)))
    hz.use_ext = true; hz.use_hole = true; hz.use_shell = true
    get(ENV, "P13C_DECOMP_ONLY", "0") == "1" && exit(0)
end
FRAME = get(ENV, "P14_FRAME", "table")
if FRAME in ("dyn", "dynl1")
    xd0 = nothing; pd0 = nothing
    if !isempty(restart)      # particles carry the old frame's CoM offset: start the dynamic frame at the set's mean position / momentum (the library re-expresses the window and the coordinates)
        xw_ = rowwmean(xrel0, ic.V); pw_ = rowwmean(prel0, ic.V); xd0 = collect(hz.xcq) .+ xw_; pd0 = collect(hz.pf) .+ pw_
        say(@sprintf("restart: dynamic frame initial offset from the table frame %.3e h^-1Mpc (%.2e R_T), momentum offset %.3e (|p_f| %.3e)", norm(xw_), norm(xw_) / R_T, norm(pw_), norm(collect(hz.pf))))
    end
    BA.set_dynamic_frame!(hz; source = FRAME == "dyn" ? :gathered : :l1, xd0, pd0)
    say("P14 dynamic frame ON (source ", FRAME == "dyn" ? ":gathered" : ":l1", "): the frame is kicked with the external force on the particle set; <p'> = 0 by construction")
    BA.hybrid_compute_accel!(hz, astart); CUDA.synchronize()
    global ID_GG = norm(wmacc()) / norm(collect(gf_))
    say(@sprintf("S1 IDENTITY a_start with the dynamic frame: <g'>/|g_f(table)| = %.3e ; frame accel (dyn) %s vs table %s", ID_GG, string(round.(BA.dynamic_frame_state(hz).g, sigdigits = 5)), string(round.(-collect(gf_), sigdigits = 5))))
elseif FRAME == "g0"
    BA.set_zero_mean_accel!(hz); say("P14 post-hoc zero-mean-acceleration option ON")
end
get(ENV, "P13C_G0", "0") == "1" && (BA.set_zero_mean_accel!(hz); say("P13C_G0: mean acceleration forced to zero at every force evaluation (post-hoc frame fix, as P11 g0; SEPARATE run, declared in the criteria)"))
# P19 / ADR-0009 S9: hierarchical particle time steps.  P19_BINS=bmax[,fac,qref,dlna_cap]
if !isempty(get(ENV, "P19_BINS", ""))
    v_ = split(ENV["P19_BINS"], ","); bm_ = parse(Int, v_[1])
    fc_ = length(v_) >= 2 ? parse(Float64, v_[2]) : 1.0; qr_ = length(v_) >= 3 ? parse(Float64, v_[3]) : 0.003; cp_ = length(v_) >= 4 ? parse(Float64, v_[4]) : 0.016
    BA.set_particle_bins!(hz; bmax = bm_, fac = fc_, qref = qr_, dlna_cap = cp_)
    say("P19 particle bins: bmax $bm_ fac $fc_ qref $qr_ dlna_cap $cp_")
end
MOVIE = get(ENV, "P15_MOVIE", ""); TAPS = nothing; MW = nothing
if !isempty(MOVIE) && get(ENV, "P15_NOTAP", "0") != "1"
    mv_ = ZoomMovie(); global MW = ZoomMovieWriter(MOVIE, mv_, hier; eps_gas = 0.01, eps_dm = parse(Float64, get(ENV, "P15_MOVIE_EPS", "0.05")), mstep = 1, burst = 3,
                                                       axes = parse.(Int, split(get(ENV, "P15_MOVIE_AXES", "3"), ",")), box_length = L * 1e0, length_unit = "comoving h^-1 Mpc")
    zoommovie_async!(MW)      # P16: asynchronous tap (ADR-0009 S2), before attach
    global TAPS = zoommovie_hybrid_attach!(MW, astart; every = 1, dlna = parse(Float64, get(ENV, "P15_MOVIE_DLNA", "0.005")))
    say("zoom movie ON -> $MOVIE (dm eps ", MW.eps_dm, ", min dln a between taps ", TAPS.dlna, ")")
end
live = [length(hier.levels[l+1].live) for l in 0:min(lmax, length(hier.levels) - 1)]
efc = BA.ext_footprint_check(hz)
say(@sprintf("HybridZoom: %d particles, tiers %s, NB %d, L_dom %.4e (%.0f R_L), h_top %.3e, static levels %d + dynamic %d (finest cell %.4e = %.4f R_L), live blocks %s, setup %.1f s, Phi_ext footprint R_union %.3e / R_valid %.3e (ratio %.3f)",
             n, string([count(==(Int8(t)), mtier) for t in 0:J-1]), NB, L, L / RL, h_top, lstat, NDYN, h_top / 2.0^lmax, h_top / 2.0^lmax / RL, string(live), time() - t0, efc.R_union, efc.R_valid, efc.ratio))
if isempty(restart) && lmax > 0
    v0 = BA.tier_refine_violations(hz)
    say(@sprintf("S6 refinement restriction at a_start: tier-j particles in too-fine tiles: frac per tier %s (max %.4f; gate 0.02); count %s", string(round.(v0.frac, digits = 4)), maximum(v0.frac), string(v0.count)))
end
# ---- P16: MG health counters and memory report
const MGC = Dict{Int,Vector{Int}}()          # level -> [pre, post]
BA._MGDUMP[] = (kind, hier_, l, lev, info) -> (v = get!(MGC, l, [0, 0]); kind === :pre ? (v[1] += 1) : (v[2] += 1); nothing)
BA.reset_bsmg_stats!()
iomg = open(joinpath(out, "mg_health.csv"), "a"); isempty(restart) && println(iomg, "step,z,solves,iters,entry,capped,revert,dense_fallback,per_level_solves,diag")
MGLAST = Dict(:solves => 0, :iters => 0, :entry => 0, :capped => 0, :revert => 0); DENSELAST = Ref(0)
function mg_health(step, a)
    s = BA.bsmg_stats(); nd = sum((v[1] - v[2] for v in values(MGC)); init = 0)
    d = Dict(k => s[k] - MGLAST[k] for k in keys(MGLAST)); ddn = nd - DENSELAST[]
    pl = join(["L$(l):$(MGC[l][2])" for l in sort(collect(keys(MGC)))], " ")
    @printf(iomg, "%d,%.4f,%d,%d,%d,%d,%d,%d,%s,%s\n", step, 1 / a - 1, d[:solves], d[:iters], d[:entry], d[:capped], d[:revert], ddn, pl, get(ENV, "BAM_BSMG_DIAG", "0")); flush(iomg)
    for k in keys(MGLAST); MGLAST[k] = s[k]; end; DENSELAST[] = nd
    return (; d..., dense = ddn, cum = s, cumdense = nd)
end
iomem = open(joinpath(out, "memory.log"), "a")
BUDGET = parse(Float64, get(ENV, "P16_BUDGET_GIB", "42")) * 2^30
function mem_report(tag)
    println(iomem, "==== ", tag, " ===="); BA.memory_report(hier; io = iomem)
    pl = BA.stream_plan(hier; budget = BUDGET, touches = :global, warn = false)
    @printf(iomem, "stream_plan(budget %.0f GiB, :global): fits = %s, grid total %.2f GiB, streamed = %s ; CUDA used %.2f GiB ; particles %d\n", BUDGET / 2^30, string(pl.fits), pl.total / 2^30, string(pl.streamed),
            (CUDA.total_memory() - CUDA.free_memory()) / 2^30, n); flush(iomem)
    return pl
end
let pl = mem_report("start")
    say(@sprintf("P16 memory: stream_plan fits = %s (grid %.2f GiB incl. 1.5 GiB reserve), CUDA used %.2f GiB -> memory mode %s", string(pl.fits), pl.total / 2^30, (CUDA.total_memory() - CUDA.free_memory()) / 2^30, string(BA.memory_mode())))
end
RCORE = 1.0RL     # P13c: 25.9 particles per R_L: the core = tier-0 particles with Lagrangian s < R_L (~7e4)
coreidx = _core_find(mtier, ic.q, RCORE)
# P18: with streamed particles the tracker selects on the host (below), so no O(N_part) script arrays live on the device (6.6 GB at level 28)
coredev = PSTR ? nothing : BA.to_device(be, Int32.(coreidx), Int32); t0dev = PSTR ? nothing : BA.to_device(be, Int32.(tier0), Int32)
say("core (tier 0, Lagrangian s < R_L): $(length(coreidx)) particles; tier 0: $(length(tier0))")
# ---- on-device halo tracker (P15): shrinking sphere on the particles within RSEL of the core centre, spherical overdensity (P14 analyze14.so_index logic), coarse-particle census
VDEV = PSTR ? Float32.(ic.V) : BA.to_device(be, Float32.(ic.V), Float32); TDEV = PSTR ? mtier : BA.to_device(be, mtier, Int8);     # (host copies when streamed)
 RSEL = parse(Float64, get(ENV, "P15_RSEL", "0.012")); RHOCOMOVING = 1.0

# ---- P17 memory probe: build, k steps, device inventory, exit
function devinv!(acc, seenp, seeno, x, path, depth)
    depth > 14 && return
    if x isa CuArray
        p = UInt(pointer(x)); haskey(seenp, p) && return; seenp[p] = true
        push!(acc, (path, sizeof(x), length(x), eltype(x))); return
    end
    (x isa SubArray || x isa Base.ReshapedArray || x isa Base.ReinterpretArray) && return devinv!(acc, seenp, seeno, parent(x), path, depth + 1)
    T = typeof(x)
    (isbits(x) || x isa Module || x isa Function || x isa DataType || x isa String || x isa Symbol || x isa IO || x isa Task) && return
    (x isa AbstractArray && isbitstype(eltype(x))) && return
    haskey(seeno, x) && return; seeno[x] = true
    if x isa AbstractDict
        for (k, v) in x; devinv!(acc, seenp, seeno, v, path * "[" * first(string(k), 40) * "]", depth + 1); end
    elseif x isa AbstractArray || x isa Tuple
        for (i, v) in enumerate(x); i > 64 && break; devinv!(acc, seenp, seeno, v, path * "[$i]", depth + 1); end
    elseif x isa NamedTuple
        for k in keys(x); devinv!(acc, seenp, seeno, x[k], path * "." * string(k), depth + 1); end
    elseif isstructtype(T)
        for f in fieldnames(T); isdefined(x, f) && devinv!(acc, seenp, seeno, getfield(x, f), path * "." * string(f), depth + 1); end
    end
end
function probe_report(tag)
    GC.gc(true); CUDA.synchronize()
    acc = Tuple{String,Int,Int,Any}[]; seenp = Dict{UInt,Bool}(); seeno = IdDict{Any,Bool}()
    devinv!(acc, seenp, seeno, hz, "hz", 0)
    for nm in names(BA; all = true)
        isdefined(BA, nm) || continue; d = getfield(BA, nm)
        d isa IdDict || continue
        for k in (hz, hier); haskey(d, k) && devinv!(acc, seenp, seeno, d[k], "BA." * string(nm), 0); end
    end
    MW === nothing || devinv!(acc, seenp, seeno, MW, "movie", 0)
    for (nm, v) in (("coredev", coredev), ("t0dev", t0dev), ("VDEV", VDEV), ("TDEV", TDEV)); devinv!(acc, seenp, seeno, v, "script." * nm, 0); end
    pp = filter(t -> t[3] >= n ÷ 2, acc); gg = filter(t -> t[3] < n ÷ 2, acc)
    bpp = sum(t -> t[2], pp; init = 0); bgg = sum(t -> t[2], gg; init = 0)
    open(joinpath(out, "probe.txt"), "a") do io
        println(io, "==== ", tag, " : ", n, " particles, live blocks ", string([length(hier.levels[l+1].live) for l in 0:length(hier.levels)-1]))
        @printf(io, "reachable device arrays: %d ; length >= n/2 ('per particle'): %.3f GiB = %.1f B/particle ; others (grid, FFT, tables, scratch): %.3f GiB\n", length(acc), bpp / 2^30, bpp / n, bgg / 2^30)
        @printf(io, "CUDA.jl pool: used (live) %.3f GiB, cached (reserved) %.3f GiB ; device total used %.3f GiB of %.3f\n", CUDA.used_memory() / 2^30, CUDA.cached_memory() / 2^30, (CUDA.total_memory() - CUDA.free_memory()) / 2^30, CUDA.total_memory() / 2^30)
        println(io, "per-particle arrays (path, MiB, length, eltype):")
        for t in sort(pp; by = t -> -t[2]); @printf(io, "  %-60s %9.1f %12d %s\n", first(t[1], 60), t[2] / 2^20, t[3], string(t[4])); end
        println(io, "largest other arrays:")
        for t in first(sort(gg; by = t -> -t[2]), 40); @printf(io, "  %-60s %9.1f %12d %s\n", first(t[1], 60), t[2] / 2^20, t[3], string(t[4])); end
        BA.memory_report(hier; io = io)
        try; redirect_stdout(io) do; CUDA.memory_status(); end; catch; end
        if PSTR; st_ = BA.particle_stream_stats(hz); @printf(io, "particle stream: tile %d, K %d, %d tiles, device tile sets %.3f GiB, pinned host stores %.3f GiB (%.1f B/particle)\n", st_.tile, st_.K, st_.tiles, st_.device_bytes / 2^30, st_.host_bytes / 2^30, st_.host_bytes / n); end
    end
    return (; bpp, bgg)
end
PROBE = parse(Int, get(ENV, "P17_PROBE", "0"))
if PROBE > 0
    say("P17 PROBE: ", PROBE, " steps")
    try
        probe_report("after setup (before the first step)")
    catch e
        say("probe_report failed: ", sprint(showerror, e))
    end
    let a = astart
        for k in 1:PROBE
            ts = time(); BA.hybrid_step!(hz, a * exp(0.004)); CUDA.synchronize(); a = hz.a
            say(@sprintf("  probe step %d: %.3f s, CUDA pool used %.2f GiB reserved %.2f GiB, device used %.2f GiB, host RSS %.1f GB (HWM %.1f), pinned %.1f GB, z %.3f", k, time() - ts, CUDA.used_memory() / 2^30, CUDA.cached_memory() / 2^30, (CUDA.total_memory() - CUDA.free_memory()) / 2^30,
                        _rss_gb(), _hwm_gb(), PSTR ? BA.particle_stream_stats(hz).host_bytes / 1e9 : 0.0, 1 / a - 1))
        end
    end
    r = probe_report("after $PROBE steps"); mem_report("probe end")
    say(@sprintf("P17 PROBE done: per-particle %.1f B/particle (%.2f GiB), other device arrays %.2f GiB ; pool used %.2f GiB, reserved %.2f GiB -> %s", r.bpp / n, r.bpp / 2^30, r.bgg / 2^30, CUDA.used_memory() / 2^30, CUDA.cached_memory() / 2^30, joinpath(out, "probe.txt")))
    exit(0)
end

iot = open(joinpath(out, "halo_track.csv"), "a"); isempty(restart) && println(iot, "step,a,z,cbx,cby,cbz,R200_hMpc,M200_hMsun_V,N200,ncoarse_R200,ncoarse_2R200,mindist_coarse_over_R200,nsel,tap_secs")
RHOM15 = 2.77536627e11 * cfg["Omega_m"]
const TDIAG = Dict{Symbol,Float64}(:warm => 0.0, :track => 0.0, :core => 0.0, :snap => 0.0, :fine => 0.0, :report => 0.0, :ckpt => 0.0); const NDIAG = Dict{Symbol,Int}(k => 0 for k in keys(TDIAG))
macro diag(k, ex); quote; local _t = time(); local _v = $(esc(ex)); CUDA.synchronize(); TDIAG[$(esc(k))] += time() - _t; NDIAG[$(esc(k))] += 1; _v; end; end
# P17 on-device tracker: the P15/P16 algorithm (seed = median of the Lagrangian core, selection within RSEL, volume-weighted shrinking sphere frac 0.9 / nmin 200, cumulative SO at 200 rho_mean
# beyond the first nmin particles, coarse census within R_200 / 2 R_200, nearest coarse); all arrays stay on the device, only scalars and the core seed are read back.
@inline _ins(xi, yi, zi, c1, c2, c3, r2) = (xi - c1)^2 + (yi - c2)^2 + (zi - c3)^2 < r2
function _ss_sums(w, x, y, z, c1::Float32, c2::Float32, c3::Float32, r2::Float32)      # (count, sum w, sum w x, sum w y, sum w z) inside the sphere; captures are isbits
    cnt = mapreduce((xi, yi, zi) -> _ins(xi, yi, zi, c1, c2, c3, r2) ? 1 : 0, +, x, y, z; init = 0)
    sw = mapreduce((wi, xi, yi, zi) -> _ins(xi, yi, zi, c1, c2, c3, r2) ? Float64(wi) : 0.0, +, w, x, y, z; init = 0.0)
    sx = mapreduce((wi, xi, yi, zi) -> _ins(xi, yi, zi, c1, c2, c3, r2) ? Float64(wi) * xi : 0.0, +, w, x, y, z; init = 0.0)
    sy = mapreduce((wi, xi, yi, zi) -> _ins(xi, yi, zi, c1, c2, c3, r2) ? Float64(wi) * yi : 0.0, +, w, x, y, z; init = 0.0)
    sz = mapreduce((wi, xi, yi, zi) -> _ins(xi, yi, zi, c1, c2, c3, r2) ? Float64(wi) * zi : 0.0, +, w, x, y, z; init = 0.0)
    return cnt, sw, sx, sy, sz
end
_count_coarse(tr, dd, R::Float32) = mapreduce((t, d) -> (t >= 1) & (d < R) ? 1 : 0, +, tr, dd; init = 0)
_min_coarse(tr, dd) = mapreduce((t, d) -> t >= 1 ? d : Inf32, min, tr, dd; init = Inf32)
function _host_sel(hx, hy, hz_, cx::Float32, cy::Float32, cz::Float32, r2::Float32)      # = findall((px - cx)^2 + ... < r2) on the host, threaded, in order
    n = length(hx); nt = Threads.nthreads(); ch = cld(n, nt); parts = Vector{Vector{Int}}(undef, nt)
    Threads.@threads :static for t in 1:nt
        v = Int[]; @inbounds for i in (t-1)*ch+1:min(n, t*ch); (hx[i] - cx)^2 + (hy[i] - cy)^2 + (hz_[i] - cz)^2 < r2 && push!(v, i); end; parts[t] = v
    end
    return reduce(vcat, parts)
end
function halo_track(hz, st, step)
    fL = Float32(L); r2 = Float32((RSEL / L)^2)
    if PSTR      # P18: seed + RSEL selection on the host store (threaded, order-preserving), only the selection is uploaded (was: all positions, 9.9 GB at level 28)
        hx, hy, hz_ = pos_host(hz)
        cgx, cgy, cgz = Float32.(_core_medians(_gather3(hx, hy, hz_, coreidx)...))      # P20: threaded gather + quickselect (same medians)
        idh = _host_sel(hx, hy, hz_, cgx, cgy, cgz, r2); nsel = length(idh)
        nsel < 300 && return nothing
        x = CuArray((hx[idh] .- cgx) .* fL); y = CuArray((hy[idh] .- cgy) .* fL); z = CuArray((hz_[idh] .- cgz) .* fL)     # (Float32 ops: = the device path)
        w = CuArray(VDEV[idh]); tr = CuArray(TDEV[idh]); P = nothing
    else
        P = hz.parts
        cgx = Float32(median(Float64.(Array(P.px[coredev])))); cgy = Float32(median(Float64.(Array(P.py[coredev])))); cgz = Float32(median(Float64.(Array(P.pz[coredev]))))
        msk = @. (P.px - cgx)^2 + (P.py - cgy)^2 + (P.pz - cgz)^2 < r2
        idx = findall(msk); CUDA.unsafe_free!(msk); nsel = length(idx)
        nsel < 300 && (CUDA.unsafe_free!(idx); return nothing)
        x = (P.px[idx] .- cgx) .* fL; y = (P.py[idx] .- cgy) .* fL; z = (P.pz[idx] .- cgz) .* fL
        w = VDEV[idx]; tr = TDEV[idx]; CUDA.unsafe_free!(idx)
    end
    c = (0.0, 0.0, 0.0); r = RSEL
    for _ in 1:200
        cnt, sw, sx, sy, sz = _ss_sums(w, x, y, z, Float32.(c)..., Float32(r^2))
        cnt < 200 && break
        c = (sx / sw, sy / sw, sz / sw); r *= 0.9
    end
    e1, e2, e3 = Float32.(c)
    dd = @. sqrt((x - e1)^2 + (y - e2)^2 + (z - e3)^2); CUDA.unsafe_free!(x); CUDA.unsafe_free!(y); CUDA.unsafe_free!(z)
    # P18f: the SO radius is where the cumulative density FIRST drops below 200 after the first >= 200, i.e. it depends only on the sorted PREFIX of the
    # selection.  Sort first the particles inside 0.3 / 0.6 RSEL (identical result once the drop lies inside the cut), the whole selection last: the
    # 8 kpc/h selection of the grown halo (8.6e7 particles) OOMed the sortperm buffers at 44 GiB (P18f step 264).
    R200 = NaN; M200 = NaN; i200 = 0; nmin = 200
    for fr in (0.3, 0.6, 1.0)
        if fr < 1.0
            kk = findall(dd .< Float32(fr * RSEL)); length(kk) <= nmin + 1 && (CUDA.unsafe_free!(kk); continue)
            ddk = dd[kk]; wk = w[kk]; CUDA.unsafe_free!(kk)
        else
            ddk = dd; wk = w
        end
        o = sortperm(ddk); ds = ddk[o]; cm = cumsum(Float64.(wk[o])); CUDA.unsafe_free!(o)
        fr < 1.0 && (CUDA.unsafe_free!(ddk); CUDA.unsafe_free!(wk))
        rho = cm ./ (4 / 3 * pi .* max.(Float64.(ds), 1e-12) .^ 3)
        done = fr >= 1.0
        if length(rho) > nmin
            rr = view(rho, nmin+1:length(rho)); j0 = findfirst(>=(200.0), rr)
            if j0 !== nothing
                bel = findfirst(<(200.0), view(rr, j0:length(rr)))
                if bel !== nothing || fr >= 1.0
                    i200 = nmin + j0 + (bel === nothing ? length(rr) - j0 : bel - 2)
                    R200 = Float64(Array(view(ds, i200:i200))[1]); M200 = Array(view(cm, i200:i200))[1]; done = true
                end
            end
        end
        CUDA.unsafe_free!(rho); CUDA.unsafe_free!(ds); CUDA.unsafe_free!(cm)
        done && break
    end
    R2f = Float32(isnan(R200) ? 0.0 : R200)
    nc1 = isnan(R200) ? -1 : _count_coarse(tr, dd, R2f)
    nc2 = isnan(R200) ? -1 : _count_coarse(tr, dd, 2R2f)
    dmin = _min_coarse(tr, dd); mdc = isfinite(dmin) ? dmin / R200 : Inf
    CUDA.unsafe_free!(dd); CUDA.unsafe_free!(w); CUDA.unsafe_free!(tr)
    cabs = (Float64(cgx) * L + c[1], Float64(cgy) * L + c[2], Float64(cgz) * L + c[3])
    @printf(iot, "%d,%.8f,%.4f,%.9f,%.9f,%.9f,%.6e,%.6e,%d,%d,%d,%.4f,%d,%.1f\n", step, hz.a, 1 / hz.a - 1, cabs[1] / L, cabs[2] / L, cabs[3] / L, R200, M200, i200, nc1, nc2, mdc, nsel, TAPS === nothing ? 0.0 : TAPS.secs)
    step % 10 == 0 && flush(iot)
    return (; R200, M200, i200, nc1)
end
# P18: the bracket fired at step 96 of the level-28 run (M_200m 1.4e4 Msun, dlnM/dlna 45 while the halo first forms) and tracked every step from there
# (7.4 s per call at 1.3e8 selected particles, and its sortperm buffers OOMed the device at step 249): bracket only once M_200m >= P17_BRACKET_MIN (3e5 Msun)
const BRACKET_MIN = parse(Float64, get(ENV, "P17_BRACKET_MIN", "3e5"))
const TRK_EVERY = parse(Int, get(ENV, "P17_TRACK_EVERY", "8")); const TRK_MARGIN = parse(Float64, get(ENV, "P17_TRACK_MARGIN", "0.03"))
TRKH = Tuple{Float64,Float64}[]; BRACKET = false      # (ln a, ln M200) of the valid tracker calls; BRACKET = track every step until the crossing
msum(h) = sum(Float64, h.rho) / NB^3
const HH = parse(Float64, get(ENV, "P16_H", "0.6766")); LASTM = 0.0; CROSSED = false; MAXWALL = parse(Float64, get(ENV, "P16_MAXWALL", "1e9"))
BA.hybrid_compute_accel!(hz, astart); CUDA.synchronize(); m0 = msum(hz)
# P20: threaded, type-stable helpers (function barriers: the script's globals are untyped)
function _gather3(hx::AbstractVector{Float32}, hy::AbstractVector{Float32}, hz::AbstractVector{Float32}, idx::AbstractVector{<:Integer})
    n = length(idx); px = Vector{Float64}(undef, n); py = similar(px); pz = similar(px); nt = Threads.nthreads(); ch = cld(n, nt)
    Threads.@threads :static for t in 1:nt
        @inbounds for i in (t - 1) * ch + 1:min(n, t * ch); j = idx[i]; px[i] = Float64(hx[j]); py[i] = Float64(hy[j]); pz[i] = Float64(hz[j]); end
    end
    return px, py, pz
end
function _radii(px::Vector{Float64}, py::Vector{Float64}, pz::Vector{Float64}, cx::Float64, cy::Float64, cz::Float64, Lf::Float64)
    n = length(px); r = Vector{Float64}(undef, n); nt = Threads.nthreads(); ch = cld(n, nt)
    Threads.@threads :static for t in 1:nt
        @inbounds for i in (t - 1) * ch + 1:min(n, t * ch); r[i] = sqrt((px[i] - cx)^2 + (py[i] - cy)^2 + (pz[i] - cz)^2) * Lf; end
    end
    return r
end
function _core_medians(px::Vector{Float64}, py::Vector{Float64}, pz::Vector{Float64})
    tk = [Threads.@spawn(Statistics.median!(v)) for v in (px, py, pz)]
    return fetch(tk[1])::Float64, fetch(tk[2])::Float64, fetch(tk[3])::Float64
end
function _core_stats(px::Vector{Float64}, py::Vector{Float64}, pz::Vector{Float64}, Lf::Float64)
    # quickselect medians (the same values as `median`) and two order statistics of the radii (the same values as the sorted array's)
    tk = [Threads.@spawn(Statistics.median!(copy(v))) for v in (px, py, pz)]
    cx = fetch(tk[1])::Float64; cy = fetch(tk[2])::Float64; cz = fetch(tk[3])::Float64
    r = _radii(px, py, pz, cx, cy, cz, Lf); n = length(r)
    r10 = partialsort!(r, max(2, n ÷ 10)); rh = partialsort!(r, max(2, n ÷ 2))
    return rh, r10
end
function core_state(hz)
    if PSTR; hx, hy, hz_ = pos_host(hz); px, py, pz = _gather3(hx, hy, hz_, coreidx)
    else; px = Float64.(Array(hz.parts.px[coredev])); py = Float64.(Array(hz.parts.py[coredev])); pz = Float64.(Array(hz.parts.pz[coredev])); end
    rh, r10 = _core_stats(px, py, pz, Float64(L))
    return (; rh, r10, ρ10 = 0.1 * (RCORE / r10)^3, ρh = 0.5 * (RCORE / rh)^3)
end
STEPRULE = get(ENV, "P14_STEPRULE", "rho10")      # rho10 (P13c: density at the radius enclosing 10 % of the core, ~2-3 finest cells late: unresolved) | rhoh (density at the core half-mass radius)
dlna_of(a, st) = clamp(ETA * ZL.lt_E(LT, a) / sqrt(1.5 * Ωc * a^-3 * max(1.0, STEPRULE == "rhoh" ? st.ρh : st.ρ10)), DMIN, DMAX)
const SNAPTASK = Ref{Any}(nothing); const QREL32 = Float32.(ic.q); const IDS32 = Int32.(0:length(ic.V)-1)
wait_snap() = (t = SNAPTASK[]; t === nothing || fetch(t); SNAPTASK[] = nothing; nothing)
function snapshot_full(hz, name)      # P17: the device->host copy is synchronous, the HDF5 write runs on a background thread (one at a time; every other HDF5 use waits for it)
    wait_snap()
    x = Float32.(hybrid_positions_rel(hz; to = :frame)); p = Float32.(hybrid_momenta_rel(hz)); aa = hz.a; xc = collect(hz.xc)
    SNAPTASK[] = Threads.@spawn begin
        h5open(joinpath(out, name * ".tmp"), "w") do h
            h["xrel"] = x; h["prel"] = p; _h5vec!(h, "V", ic.V); h["tier"] = tier_h5.tier; h["qrel"] = QREL32; h["ids"] = IDS32
            a = HDF5.attributes(h); a["a"] = aa; a["z"] = 1 / aa - 1; a["R_L"] = RL; a["R_T"] = R_T; a["x_c"] = xc; a["frame"] = "xrel = x - x_c(a) [h^-1 Mpc]; prel = p - p_f (canonical)"
        end
        mv(joinpath(out, name * ".tmp"), joinpath(out, name); force = true)
    end
    return x
end
function snapshot_fine(hz, name)
    wait_snap()
    x = Float32.(hybrid_positions_rel(hz; to = :frame)[:, tier0])
    h5open(joinpath(out, name), "w") do h; h["xrel"] = x; h["ids"] = Int32.(tier0); a = HDF5.attributes(h); a["a"] = hz.a; a["z"] = 1 / hz.a - 1; end
end
function checkpoint(hz, step)
    wait_snap()
    h5open(joinpath(out, "ckpt.tmp"), "w") do h
        h["xrel"] = hybrid_positions_rel(hz; to = :frame); h["prel"] = hybrid_momenta_rel(hz)
        a = HDF5.attributes(h); a["a"] = hz.a; a["step"] = step
        d = BA.dynamic_frame_state(hz); if d !== nothing; a["xd"] = d.xd; a["pd"] = d.pd; end
    end
    mv(joinpath(out, "ckpt.tmp"), joinpath(out, "ckpt_latest.h5"); force = true)
end
ioc = open(joinpath(out, "steps.csv"), "a"); isempty(restart) && println(ioc, "step,a,z,dlna,rh_core,r10_core,rho10,wall_step,wall_total,nlive,rhoh")
fine_z = [z for z in vcat(collect(60.0:-4.0:40.0), collect(38.0:-1.0:10.0)) if 1 / (1 + z) <= a_end_tol]; nextfine = 1
while nextfine <= length(fine_z) && 1 / (1 + fine_z[nextfine]) <= astart * (1 + 1e-9); global nextfine += 1; end
nxt = 1; while nxt <= length(aout) && aout[nxt] <= astart * (1 + ATOL); global nxt += 1; end
COM0 = let x = hybrid_positions_rel(hz; to = :frame); vec(sum(x .* ic.V'; dims = 2)) ./ sum(ic.V); end     # P16 C5: CoM_V - x_frame at the start (the constant IC lattice-centroid offset)
say(@sprintf("C5 start: |CoM_V - x_frame| = %.4e R_T (vector %s h^-1Mpc)", norm(COM0) / R_T, string(round.(COM0, sigdigits = 4))))
st = core_state(hz); hrec = nothing; step = step0; a = astart; tws = Float64[]; mass = Float64[]; comrel = Float64[]; chk = NamedTuple[]
T0 = time()
MW === nothing || (zoommovie_hybrid_tap!(MW, hz; a0 = astart); flush(MW))
say("step rule: ", STEPRULE)
@diag :warm halo_track(hz, st, step0)      # P17: compile the device tracker before the loop (one-time, reported separately)
LASTCK = step0
# P18 (mass-drift test): the top-grid mass M/M0 - 1 after every step -> mass.csv; the deposit mode (BlockAMR.TOPDEP64, env BAM_TOPDEP64) is logged
MASSIO = open(joinpath(out, "mass.csv"), "a"); isempty(restart) && println(MASSIO, "step,a,dM")
say(@sprintf("top-grid deposit: %s (BAM_TOPDEP64, chunk %d)", BA.TOPDEP64[] ? "Float32 partial grids + Float64 accumulation" : "Float32 atomics", BA.TOPDEP64_CHUNK[]))
say(@sprintf("run: a %.6f -> %.6f (z %.1f -> %.2f), outputs z = %s, ETA %.3f dlna in [%.1e, %.1e], dynamic dthresh %.3e (%g tier-0 particle masses per cell)", astart, a_end, 1 / astart - 1, 1 / a_end - 1, string(zout), ETA, DMIN, DMAX, NREF / 8.0^lstat, NREF))
PSTR && BA.particle_stream_reset_stats!(hz)      # P18: count the loop's particle traffic only
get(ENV, "P20_TIMERS", "0") == "1" && (BA.enable_timers!(); BA.reset_timers!())      # P20: sync-accurate phase timers (perturb overlap; profile runs only)
function fail_save(err); say("FAILED at step $step a=$a: ", sprint(showerror, err)); try; checkpoint(hz, step); catch; end; end
try
    while a < a_end * (1 - 1e-12) && (maxsteps == 0 || step - step0 < maxsteps) && time() - T0 < MAXWALL
        dl = dlna_of(a, st); an = a * exp(dl)
        for tgt in (nxt <= length(aout) ? aout[nxt] : Inf, nextfine <= length(fine_z) ? 1 / (1 + fine_z[nextfine]) : Inf)
            an > tgt * (1 - 1e-12) && (an = min(an, tgt))
        end
        an = min(an, a_end)
        ts = time(); BA.hybrid_step!(hz, an); CUDA.synchronize(); dt = time() - ts; push!(tws, dt)
        global a = hz.a; global step += 1
        if get(ENV, "P20_NSYS", "0") == "1"      # P20: nsys capture window (cudaProfilerApi): steps 4-6 of the segment
            step - step0 == 3 && CUDA.Profile.start()
            step - step0 == 6 && CUDA.Profile.stop()
        end
        push!(mass, msum(hz) / m0)
        MASSIO === nothing || (println(MASSIO, step, ",", a, ",", mass[end] - 1); flush(MASSIO))      # P18: grid mass per step
        (step % 4 == 0 || step == 1 || LASTM >= 0.7e6) && (global st = @diag :core core_state(hz))     # the P16 step-rule cadence (unchanged)
        if step == 1 || step % TRK_EVERY == 0 || (BRACKET && !CROSSED)
            global hrec = @diag :track halo_track(hz, st, step)
            if hrec !== nothing && !isnan(hrec.M200)
                global LASTM = hrec.M200 * RHOM15 / HH
                push!(TRKH, (log(a), log(LASTM)))
                if !CROSSED && length(TRKH) >= 2 && !BRACKET && LASTM >= BRACKET_MIN        # predict ln M at the next scheduled call from the last two calls (P18: only once M_200m >= P17_BRACKET_MIN)
                    (l1, m1), (l2, m2) = TRKH[end-1], TRKH[end]; sl = (m2 - m1) / max(l2 - l1, 1e-12)
                    nxt_lna = log(a) + (TRK_EVERY - step % TRK_EVERY) * dlna_of(a, st)
                    if m2 + max(sl, 0.0) * (nxt_lna - l2) >= log(1.0e6) - TRK_MARGIN
                        global BRACKET = true; say(@sprintf("tracker: bracket ON at step %d (M_200m = %.4e Msun, dlnM/dlna = %.2f): every step until the crossing", step, LASTM, sl))
                    end
                end
                if !CROSSED && LASTM >= 1.0e6
                    global CROSSED = true; @diag :snap snapshot_full(hz, "snap_Mcross.h5")
                    say(@sprintf("CROSSING: M_200m = %.4e Msun >= 1e6 at step %d, a = %.6f, z = %.4f, N_200 = %d, R_200 = %.4e h^-1Mpc, coarse within R_200: %d -> snap_Mcross.h5", LASTM, step, a, 1 / a - 1, hrec.i200, hrec.R200, hrec.nc1))
                    global BRACKET = false
                    open(joinpath(out, "crossing.txt"), "w") do io; @printf(io, "step %d\na %.8f\nz %.5f\nM200_Msun %.5e\nN200 %d\nR200_hMpc %.6e\nncoarse_R200 %d\n", step, a, 1 / a - 1, LASTM, hrec.i200, hrec.R200, hrec.nc1); end
                end
            end
        end
        nl = sum(length(hier.levels[l+1].live) for l in 0:min(lmax, length(hier.levels) - 1))
        @printf(ioc, "%d,%.8f,%.4f,%.5f,%.4e,%.4e,%.4e,%.3f,%.1f,%d,%.4e\n", step, a, 1 / a - 1, dl, st.rh, st.r10, st.ρ10, dt, time() - T0, nl, st.ρh); step % 10 == 0 && flush(ioc)
        if nextfine <= length(fine_z) && abs(a - 1 / (1 + fine_z[nextfine])) < 1e-9 * a
            get(ENV, "P17_FINE", "0") == "1" && @diag :fine snapshot_fine(hz, @sprintf("fine_z%05.1f.h5", fine_z[nextfine])); global nextfine += 1
        end
        if nxt <= length(aout) && abs(a - aout[nxt]) < ATOL * a
            x = @diag :snap snapshot_full(hz, @sprintf("snap_z%05.1f.h5", zout[nxt]))
            c = vec(sum(x .* ic.V'; dims = 2)) ./ sum(ic.V); push!(comrel, norm(c) / R_T)
            say(@sprintf("  C5: |CoM_V - x_frame| = %.4e R_T ; change since the start |c - c0| = %.3e R_T (gate 1e-5)", norm(c) / R_T, norm(c .- COM0) / R_T))
            u = hcat([Float64.(part_host(hz, f)) for f in (:px, :py, :pz)]...)'
            push!(chk, (; z = 1 / a - 1, umin = minimum(u), umax = maximum(u), mass = mass[end] - 1, com = comrel[end]))
            ef = BA.ext_footprint_check(hz)
            say(@sprintf("SNAPSHOT z=%.2f step %d: core r_h %.3e (%.3f R_L) r10 %.3e rho10 %.3e ; CoM-x_c = %.3e R_T (S5 gate 0.02) ; mass drift %.2e ; u in [%.4f, %.4f] ; live blocks %s ; Phi_ext footprint ratio %.3f", 1 / a - 1, step, st.rh, st.rh / RL, st.r10, st.ρ10, comrel[end], mass[end] - 1,
                         minimum(u), maximum(u), string([length(hier.levels[l+1].live) for l in 0:min(lmax, length(hier.levels) - 1)]), ef.ratio))
            dfs = BA.dynamic_frame_state(hz)
            dfs === nothing || say(@sprintf("  dynamic frame: |x_dyn - x_c(table)| = %.3e h^-1Mpc = %.3e R_T ; |p_dyn - p_f| = %.3e", norm(dfs.drift), norm(dfs.drift) / R_T, norm(dfs.pd .- BA._frame(spec, a)[3] |> collect)))
            mh = mg_health(step, a); @diag :report mem_report(@sprintf("z=%.2f step %d", 1 / a - 1, step))
            say(@sprintf("  MG health since last output: %d block-sparse solves, %.1f iters/solve, %d entry exits, CAPPED %d, REVERTED %d (diag %s), dense fallbacks %d", mh.solves, mh.iters / max(mh.solves, 1), mh.entry, mh.capped, mh.revert, get(ENV, "BAM_BSMG_DIAG", "0"), mh.dense))
            (step - LASTCK >= 100 || nxt == length(aout)) && (@diag :ckpt checkpoint(hz, step); global LASTCK = step); MW === nothing || flush(MW); global nxt += 1
        end
        step % 25 == 0 && say(@sprintf("  step %d a=%.5f z=%.2f dlna=%.4f rho10=%.2e  %.3f s/step (avg last 25: %.3f)  wall %.0f s, GPU %.1f GiB", step, a, 1 / a - 1, dl, st.ρ10, dt, mean(tws[max(1, end-24):end]), time() - T0, (CUDA.total_memory() - CUDA.free_memory()) / 2^30))
        (MW !== nothing && step % 25 == 0) && say(@sprintf("  movie: %d taps, %.1f s in taps (%.2f %% of wall), %d records, %.1f MiB compressed so far (%.1f raw)", TAPS.ntap, TAPS.secs, 100 * TAPS.secs / (time() - T0), MW.nrec, MW.cbytes / 2^20, sum(MW.nbytes) / 2^20))
        (step % parse(Int, get(ENV, "P14_CKPT_EVERY", "150")) == 0 && step - LASTCK >= 50) && (@diag :ckpt checkpoint(hz, step); global LASTCK = step)
        step % 25 == 0 && say(@sprintf("  diag so far: physics %.1f s ; %s", sum(tws), join([@sprintf("%s %.1f s (%d)", k, TDIAG[k], NDIAG[k]) for k in sort(collect(keys(TDIAG)))], ", ")))
    end
    time() - T0 >= MAXWALL && (say("P16_MAXWALL reached: stopping with a checkpoint at step $step, z = $(1/a - 1)"); checkpoint(hz, step))
catch err
    fail_save(err); rethrow()
end
wait_snap(); close(ioc); close(iot)
let mh = mg_health(step, a); say(@sprintf("MG health (whole run): %s, dense fallbacks %d", string(mh.cum), mh.cumdense)); end
mem_report("end"); close(iomg); close(iomem)
if MW !== nothing; zoommovie_hybrid_detach!(); flush(MW); say(@sprintf("MOVIE: %d taps, %.1f s in taps (%.2f %% of the loop wall), %d records, payload %.1f MiB compressed (%.1f raw), per level records %s", TAPS.ntap, TAPS.secs, 100 * TAPS.secs / (time() - T0), MW.nrec, MW.cbytes / 2^20, sum(MW.nbytes) / 2^20, string(MW.nwritten))); close(MW); end
if get(ENV, "P14_DUMP", "0") == "1"       # positions (target-relative, true) and momenta of the particles after the (few) steps, for old-vs-new frame comparisons
    h5open(joinpath(out, "dump.h5"), "w") do h
        h["xtarget"] = Float32.(hybrid_positions_rel(hz; to = :target)); h["prel"] = Float32.(hybrid_momenta_rel(hz)); _h5vec!(h, "V", ic.V)
        d = BA.dynamic_frame_state(hz); a_ = HDF5.attributes(h); a_["a"] = hz.a; a_["frame"] = FRAME; a_["xcq"] = collect(hz.xcq); a_["pf"] = collect(hz.pf)
        a_["xtab"] = collect(BA._frame(spec, hz.a)[2])
    end
end
wall = time() - T0
let ph = sum(tws), dg = sum(values(TDIAG)) - TDIAG[:warm] - TDIAG[:ckpt], tk = TDIAG[:track] + TDIAG[:core]
    say(@sprintf("P17 OVERHEAD: physics (hybrid_step! + sync) %.1f s ; diagnostics (tracker + core + snapshots + reports) %.1f s = %.1f %% of the physics (tracker+core %.1f s = %.1f %%, %d tracker calls, %d core calls ; snapshots %.1f s ; fine %.1f s ; reports %.1f s) ; not counted: checkpoints %.1f s (%d), tracker compile before the loop %.1f s ; loop wall %.1f s",
                 ph, dg, 100dg / ph, tk, 100tk / ph, NDIAG[:track], NDIAG[:core], TDIAG[:snap], TDIAG[:fine], TDIAG[:report], TDIAG[:ckpt], NDIAG[:ckpt], TDIAG[:warm], wall))
end
u = hcat([Float64.(part_host(hz, f)) for f in (:px, :py, :pz)]...)'
bad = count(!isfinite, u)
fr = norm(hz.xc .- ZL.table_eval(tab, ZL.lt_D(LT, hz.a))[2])
dfs = BA.dynamic_frame_state(hz); dfs === nothing || say(@sprintf("dynamic frame at the end: |x_dyn - x_c(table)| = %.3e h^-1Mpc = %.3e R_T", norm(dfs.drift), norm(dfs.drift) / R_T))
PSTR && let s_ = BA.particle_stream_stats(hz), ns_ = max(step - step0, 1)      # P18: PCIe traffic of the particle stream in the loop
    say(@sprintf("particle stream: H2D %.1f GB, D2H %.1f GB, %d passes over %d steps (%.1f / %.1f GB per step), pinned host %.1f GB", s_.h2d / 1e9, s_.d2h / 1e9, s_.passes, ns_, s_.h2d / 1e9 / ns_, s_.d2h / 1e9 / ns_, s_.host_bytes / 1e9))
end
if get(ENV, "P20_TIMERS", "0") == "1"
    open(joinpath(out, "timers_$(TAG).txt"), "w") do io
        ns_ = max(step - step0, 1); println(io, "steps ", ns_); BA.timer_report(; io)
        if PSTR; for (k, v) in sort(collect(BA._PSTREAM[hz].stats); by = x -> string(x[1])); endswith(string(k), "_h2d") || endswith(string(k), "_d2h") || continue; @printf(io, "pcie %-14s %8.2f GB/step\n", k, v / 1e9 / ns_); end; end
    end
end
let rp = BA.particle_bins_report(hz)      # P19: occupancy history
    if rp !== nothing
        open(joinpath(out, "bins.csv"), "w") do io
            println(io, "nstep,a,z,B,lt_ref,c0,c1,c2,c3,c4,c5,c6,c7")
            for l in rp.log; println(io, l.nstep, ",", l.a, ",", 1 / l.a - 1, ",", l.B, ",", l.lt_ref, ",", join(l.counts, ",")); end
        end
        say(@sprintf("P19 bins: %d rebins, mean active-particle fraction per step %.4f, mean gathered-tile fraction %.4f", rp.nrebin, rp.mean_active, rp.mean_gathered_tiles))
    end
end
say(@sprintf("P20: regrids skipped (static fixed point) %d of %d scheduled", BA.RGSKIPPED[], (step - step0) ÷ 4))
say(@sprintf("RUN steps=%d (this run %d), wall %.1f s, mean %.3f s/step (median %.3f, last 20 mean %.3f), last a=%.5f z=%.3f, GPU mem %.2f GiB", step, step - step0, wall, mean(tws), median(tws), mean(tws[max(1, end-19):end]), a, 1 / a - 1, (CUDA.total_memory() - CUDA.free_memory()) / 2^30))
say(@sprintf("S2(b) grid mass drift max |M/M0-1| = %.2e (gate 1e-4) ; S3 u range [%.4f, %.4f], non-finite %d ; frame |x_c(hz) - table| = %.2e", maximum(abs.(mass .- 1)), minimum(u), maximum(u), bad, fr))
if lmax > 0 && get(ENV, "P20_FASTEXIT", "0") != "1"      # P20_FASTEXIT=1: skip the ~2.5 min host scan (profile / benchmark segments)
    v = BA.tier_refine_violations(hz); say(@sprintf("tier-in-too-fine-tile at the end (reported): frac per tier %s", string(round.(v.frac, digits = 3))))
end
open(joinpath(out, "summary.toml"), "w") do io
    TOML.print(io, Dict("steps" => step, "wall_s" => wall, "mean_s_per_step" => mean(tws), "final_z" => 1 / a - 1, "identity_pp" => ID_PP, "identity_gg" => ID_GG, "frame" => FRAME, "mass_drift_max" => maximum(abs.(mass .- 1)),
                        "u_min" => minimum(u), "u_max" => maximum(u), "nonfinite" => bad, "frame_err" => fr, "com_over_RT" => comrel, "ndyn" => NDYN, "lstat" => lstat, "n_particles" => n,
                        "gpu_gib" => (CUDA.total_memory() - CUDA.free_memory()) / 2^30, "tap_secs" => TAPS === nothing ? 0.0 : TAPS.secs, "physics_s" => sum(tws), "diag_s" => Dict(string(k) => v for (k, v) in TDIAG), "diag_n" => Dict(string(k) => v for (k, v) in NDIAG), "ntaps" => TAPS === nothing ? 0 : TAPS.ntap))
end
