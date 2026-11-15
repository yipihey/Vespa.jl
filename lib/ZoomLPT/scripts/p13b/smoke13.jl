# P13b smoke test: prepared dry-run zoom, ALL-MATTER source, a few BlockAMR steps; identities at a_start, GPU memory, s/step.  Based on p12/run_p12.jl.
#   spherical particle tiers, isolated topgrid, tier-following static AMR (one level per tier, B = 8, marg_fac 3 trim), lattice hole, gradient = :fd4amr (ng = 3), cube-averaged coarse softening,
#   compensated (double-float) drift, dynamic refinement on tier-0 particles beyond the static levels (P13_NDYN levels), table Phi_ext + zone-S shell + frame force, periodic-dipole term OFF.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB julia -t 8 --project=lib/ZoomLPT/scripts/p10 smoke13.jl <workdir> [MAXSTEPS=0 (full)] [TAG=run]
# env: P13_NDYN (2), P13_ETA (0.05), P13_DLNA_MAX (0.02), P13_DLNA_MIN (2e-4), P13_NREF (8 tier-0 particles per cell), P13_RESTART (checkpoint file), P13_NOAMR=1 (topgrid only)
using BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, Statistics, LinearAlgebra, Dates
const BA = BlockAMR; const ZL = ZoomLPT
wd = ARGS[1]; maxsteps = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 0; TAG = length(ARGS) >= 3 ? ARGS[3] : "run"
NDYN = parse(Int, get(ENV, "P13_NDYN", "0")); ETA = parse(Float64, get(ENV, "P13_ETA", "0.05")); DMAX = parse(Float64, get(ENV, "P13_DLNA_MAX", "0.02")); DMIN = parse(Float64, get(ENV, "P13_DLNA_MIN", "2e-4"))
NREF = parse(Float64, get(ENV, "P13_NREF", "8")); BBLK = 8; NBUF = parse(Int, get(ENV, "P13_NBUF", "2"))
out = joinpath(wd, TAG); mkpath(out)
logio = open(joinpath(out, "run.log"), "a"); say(args...) = (s = string("[", Dates.format(Dates.now(), "HH:MM:SS"), "] ", args...); println(s); println(logio, s); flush(logio); flush(stdout))
cfg = TOML.parsefile(joinpath(wd, get(ENV, "P13_RUNTOML", "run.toml"))); be = BA.backend(:cuda)
tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"])
tier_h5 = h5open(cfg["tiers"], "r") do h; (; tier = Int.(read(h["tier"])), r_out = read(h["r_out"]), d = read(h["d"])); end
NB = cfg["NB"]; L = cfg["L"]; Ωm = cfg["Omega_m"]; RL = cfg["R_L"]; R_T = cfg["R_T"]; h_top = cfg["h_top"]; J = cfg["J"]; dxf = cfg["dx_fine"]
LT = ZL.LawTime(tab.growth); Ωc = LT.bg.Ωc + LT.bg.Ωb      # all-matter source
a0 = cfg["a_start"]; a_end = cfg["a_end"]; a_end_tol = cfg["a_end"] * (1 + 1e-6)
zout = [100.0, 60.0, 45.0, 40.0, 35.0, 30.0, 28.0]; ATOL = 1e-6   # P11 fix: outputs matched with a relative tolerance 1e-6 (P11 used 1e-9 against a_end rounding) and the last step lands on the output exactly
zout = [z for z in zout if 1 / (1 + z) <= a_end * (1 + ATOL)]; aout = [1 / (1 + z) for z in zout]
if !isempty(aout) && abs(aout[end] / a_end - 1) < ATOL; a_end = aout[end]; end   # a_end snaps to the last output
n = length(ic.V); mtier = Int8.(tier_h5.tier); tier0 = findall(==(0), tier_h5.tier)
d_tier = tier_h5.d
lstat = maximum(max(0, ceil(Int, log2(h_top / d) - 1e-9)) for d in d_tier); lmax = lstat + (get(ENV, "P13_NOAMR", "0") == "1" ? -lstat : NDYN)
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm, lin = ZL.lin_option(LT.bg, :all))      # P13: ALL-MATTER Poisson source (DM-only, all matter clusters)
restart = get(ENV, "P13_RESTART", "")
xrel0 = ic.xrel; prel0 = ic.prel; astart = a0; step0 = 0
if !isempty(restart)
    h5open(restart, "r") do h; global xrel0 = read(h["xrel"]); global prel0 = read(h["prel"]); global astart = read(HDF5.attributes(h)["a"]); global step0 = Int(read(HDF5.attributes(h)["step"])); end
    say("RESTART from $restart at a = $astart (z = $(1/astart - 1)), step $step0")
end
hier = AMRHierarchy(; nbase = (NB, NB, NB), ng = 3, B = BBLK, backend = :cuda, T = Float32, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(lmax, 1), scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
pol = lmax == 0 ? nothing : BlockRefinementPolicy(; dthresh = NREF / 8.0^lstat, nbuf = NBUF, every = 4, lmax, dm_criterion = true, must_refine_lmax = lstat, must_refine_thr = 0.5)
t0 = time()
hz = HybridZoom(hier, spec, it; x_rel = xrel0, p_rel = prel0, V = ic.V, a0 = astart, mode = :frame, gradient = :fd4amr, amr_levels = lmax, policy = pol, regrid_every = 4,
                mg = (ncycle = 12, mgeps = 1e-5), fine_idx = BA.to_device(be, Int32.(tier0), Int32), compensated = true)
BA.set_tiers!(hz, mtier; block = ic.V .^ (1 / 3), drive = mtier .== 0)
if lmax > 0
    BA.set_tier_refinement!(hz, d_tier; rtier = mtier, r_out = tier_h5.r_out, nbuf = NBUF, marg_fac = 3.0)
end
BA.set_lattice_hole!(hz, ic.q)
lmax > 0 && for _ in 1:lmax+1; BA.tier_regrid!(hz); end
BA.hybrid_compute_accel!(hz, astart); CUDA.synchronize()
w0 = ic.V ./ sum(ic.V)
D_, xcq_, pf_, gf_, dq_ = BA._frame(spec, astart)
A_ = hcat(Float64.(BA.to_host(hz.ax)), Float64.(BA.to_host(hz.ay)), Float64.(BA.to_host(hz.az)))' .* L
ID_PP = norm(prel0 * w0) / norm(collect(pf_)); ID_GG = norm(A_ * w0) / norm(collect(gf_))
isempty(restart) && say(@sprintf("S1 IDENTITY a_start: <p'>/|p_f| = %.3e  <g'>/|g_f| = %.3e  (|p_f| = %.4e |g_f| = %.4e |<g'>| = %.3e)", ID_PP, ID_GG, norm(collect(pf_)), norm(collect(gf_)), norm(A_ * w0)))
if get(ENV, "P13_DECOMP", "0") == "1"      # mean acceleration at a_start by component (P6c/P10d method)
    gfv = collect(gf_)
    function meanacc(; ext, hole, shell, frame)
        hz.use_ext = ext; hz.use_hole = hole; hz.use_shell = shell
        BA.hybrid_compute_accel!(hz, astart); CUDA.synchronize()
        A = hcat(Float64.(BA.to_host(hz.ax)), Float64.(BA.to_host(hz.ay)), Float64.(BA.to_host(hz.az)))' .* L
        frame || (A .-= gfv); return A * w0
    end
    lat = BA._LATHOLE[hz]
    T = Dict("self" => meanacc(ext = false, hole = false, shell = false, frame = false), "shell" => meanacc(ext = false, hole = false, shell = true, frame = false),
             "ext" => meanacc(ext = true, hole = false, shell = false, frame = false), "total" => meanacc(ext = true, hole = true, shell = true, frame = true))
    say(@sprintf("DECOMP |g_f| %.4e frame force %s", norm(gfv), string(round.(gfv, sigdigits = 4))))
    for k in ("self", "shell", "ext"); d = k == "self" ? T[k] : T[k] .- T["self"]; say(@sprintf("DECOMP %-6s %s |.|/|g_f| = %.3e", k, string(round.(d, sigdigits = 4)), norm(d) / norm(gfv))); end
    say(@sprintf("DECOMP TOTAL  %s |.|/|g_f| = %.3e", string(round.(T["total"], sigdigits = 4)), norm(T["total"]) / norm(gfv)))
    al1 = ZL.table_eval(tab, D_); say("DECOMP table l=1 (y,z,x) ", string(round.(al1[1][2:4], sigdigits = 4)))
    hz.use_ext = true; hz.use_hole = true; hz.use_shell = true
    get(ENV, "P13_DECOMP_ONLY", "0") == "1" && exit(0)
end
get(ENV, "P13_G0", "1") == "1" && (BA.set_zero_mean_accel!(hz); say("P13_G0: mean acceleration forced to zero at every force evaluation (DECLARED post-hoc frame fix, as P11 g0)"))
live = [length(hier.levels[l+1].live) for l in 0:min(lmax, length(hier.levels) - 1)]
efc = BA.ext_footprint_check(hz)
say(@sprintf("HybridZoom: %d particles, tiers %s, NB %d, L_dom %.4e (%.0f R_L), h_top %.3e, static levels %d + dynamic %d (finest cell %.4e = %.4f R_L), live blocks %s, setup %.1f s, Phi_ext footprint R_union %.3e / R_valid %.3e (ratio %.3f)",
             n, string([count(==(Int8(t)), mtier) for t in 0:J-1]), NB, L, L / RL, h_top, lstat, NDYN, h_top / 2.0^lmax, h_top / 2.0^lmax / RL, string(live), time() - t0, efc.R_union, efc.R_valid, efc.ratio))
if isempty(restart) && lmax > 0
    v0 = BA.tier_refine_violations(hz)
    say(@sprintf("S6 refinement restriction at a_start: tier-j particles in too-fine tiles: frac per tier %s (max %.4f; gate 0.02); count %s", string(round.(v0.frac, digits = 4)), maximum(v0.frac), string(v0.count)))
end

RCORE = 2RL
coreidx = findall((mtier .== 0) .& (vec(sqrt.(sum(abs2, ic.q; dims = 1))) .< RCORE))
say("core (tier 0, s < 2 R_L): $(length(coreidx)) particles; tier 0: $(length(tier0)); per tier: ", [count(==(Int8(t)), mtier) for t in 0:J-1])
msum(h) = sum(Float64, h.rho) / NB^3
BA.hybrid_compute_accel!(hz, astart); CUDA.synchronize(); m0 = msum(hz)
NSM = maxsteps == 0 ? 10 : maxsteps; DL = parse(Float64, get(ENV, "P13_DLNA", "0.01")); a = astart; tws = Float64[]; mass = Float64[]
for s in 1:NSM
    an = a * exp(DL); ts = time(); BA.hybrid_step!(hz, an); CUDA.synchronize(); dt = time() - ts; push!(tws, dt); global a = hz.a; push!(mass, msum(hz) / m0)
    say(@sprintf("  step %d a=%.5f z=%.2f %.3f s/step  GPU %.1f GiB", s, a, 1 / a - 1, dt, (CUDA.total_memory() - CUDA.free_memory()) / 2^30))
end
u = hcat([Float64.(BlockAMR.to_host(getfield(hz.parts, f))) for f in (:px, :py, :pz)]...)'
w0 = ic.V ./ sum(ic.V)
x = Float32.(hybrid_positions_rel(hz; to = :frame)); c = vec(sum(x .* ic.V'; dims = 2)) ./ sum(ic.V)
say(@sprintf("SMOKE %d steps: mean %.3f s/step (median %.3f), GPU %.2f GiB, z %.2f -> %.3f, mass drift max %.2e, non-finite %d, u in [%.4f, %.4f], CoM-x_c = %.3e R_T", NSM, mean(tws), median(tws), (CUDA.total_memory() - CUDA.free_memory()) / 2^30, 1 / astart - 1, 1 / a - 1, maximum(abs.(mass .- 1)), count(!isfinite, u), minimum(u), maximum(u), norm(c) / R_T))
v = BA.tier_refine_violations(hz); say(@sprintf("tier-in-too-fine-tile after the smoke steps (reported): %s", string(round.(v.frac, digits = 3))))
