# P9c step 2': tier-following AMR + lattice hole with REAL dynamics on a prepared deep zoom (P8 shallow_ode: 1.06 M particles, MUSIC levels 9/10/11 = tiers 2/1/0, tier cells << h_top).
# The topgrid must be fine enough that the level-1 block union stays inside the validity sphere of Phi_ext (P9c finding): NB=64 here.  Reports ext_footprint_check, refinement violations,
# <g'>/|g_f| and CoM series, contamination, timing, and positions vs the reference run (same ICs, topgrid-only NB=32, analytic hole = the P8 run).
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=<snap>/lib/ZoomLPT/scripts/p3_blockamr lib/ZoomLPT/scripts/p9/deep_shallow.jl <workdir> [NB=64] [lathole=1] [tierref=1]
using BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, LinearAlgebra, Statistics
const BA = BlockAMR; const ZL = ZoomLPT
wd = ARGS[1]; NB = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 64; LAT = length(ARGS) < 3 || ARGS[3] == "1"; TREF = length(ARGS) < 4 || ARGS[4] == "1"
cfg = TOML.parsefile(joinpath(wd, "run.toml")); be = BA.backend(:cuda)
tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"]); L = cfg["L"]; Ωm = cfg["Omega_m"]; htop = L / NB
as = collect(exp.(range(log(cfg["a_start"]), log(cfg["a_end"] * (1 - 1e-8)), length = cfg["n_steps"] + 1)))
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm)
lmaxl = maximum(ic.level); tier = Int8.(lmaxl .- ic.level); nt = maximum(tier) + 1
blk = ic.V .^ (1 / 3); d_tier = [L / 2.0^(lmaxl - j) for j in 0:nt-1]
lj = [max(0, ceil(Int, log2(htop / d) - 1e-9)) for d in d_tier]; lstat = TREF ? maximum(lj) : 3
qr = vec(sqrt.(sum(abs2, ic.q; dims = 1))); rout = [maximum(qr[tier .== j]) for j in 0:nt-1]
@printf("tiers %s (counts %s), d = %s, h_top = %.4f, l_j = %s, r_out = %s, R_valid = %.3f\n", string(0:nt-1), string([count(==(j), tier) for j in 0:nt-1]), string(round.(d_tier, sigdigits = 3)), htop, string(lj), string(round.(rout, digits = 3)), spec.hole.rl * L)
hier = AMRHierarchy(; nbase = (NB, NB, NB), B = 16, backend = :cuda, T = Float16, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(lstat, 1), scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
pol = BlockRefinementPolicy(; dthresh = 3.0, nbuf = 2, every = 4, lmax = lstat, dm_criterion = true, must_refine_lmax = lstat, must_refine_thr = 0.5)
hz = HybridZoom(hier, spec, it; x_rel = ic.xrel, p_rel = ic.prel, V = ic.V, a0 = as[1], mode = :frame, gradient = :native, amr_levels = lstat, policy = pol, regrid_every = 4, mg = (ncycle = 12, mgeps = 1e-5))
BA.set_tiers!(hz, tier; block = blk, drive = tier .== 0)
TREF && BA.set_tier_refinement!(hz, d_tier; r_out = rout)
LAT && BA.set_lattice_hole!(hz, ic.q)
for _ in 1:lstat+1; BA.tier_regrid!(hz); end
live = [length(hier.levels[l+1].live) for l in 0:lstat]
fc = BA.ext_footprint_check(hz)
@printf("live blocks per level %s; refined union R = %.3f vs R_valid %.3f (ratio %.2f); softened %d\n", string(live), fc.R_union, fc.R_valid, fc.ratio, BA.get_tiers(hz).nsoft)
if TREF; v = BA.tier_refine_violations(hz); @printf("tier-j particles in tiles finer than l_j: frac %s\n", string(round.(v.frac, digits = 4))); end
w0 = ic.V ./ sum(ic.V); accel(h) = hcat(Float64.(BA.to_host(h.ax)), Float64.(BA.to_host(h.ay)), Float64.(BA.to_host(h.az)))' .* L
BA.hybrid_compute_accel!(hz, as[1]); CUDA.synchronize()
D_, xq_, pf_, gf_, dq_ = BA._frame(spec, as[1]); @printf("a_start: <g'>/|g_f| = %.3e\n", norm(accel(hz) * w0) / norm(collect(Float64.(gf_))))
gs = Float64[]; com = Float64[]; t0 = time()
BA.hybrid_run!(hz, as[2:end]; callback = (h, i) -> begin
    if i % 10 == 0
        Dq, xq, pq, gq, dqq = BA._frame(spec, h.a); push!(gs, norm(accel(h) * w0) / norm(collect(Float64.(gq))))
        xr = BA.hybrid_positions_rel(h; to = :frame); push!(com, norm(xr * w0) / cfg["R_N"])
    end
end)
CUDA.synchronize(); tel = time() - t0
xr = BA.hybrid_positions_rel(hz; to = :frame)
@printf("%d steps in %.1f s (%.3f s/step); <g'>/|g_f| series %s; CoM-x_c/R_N max %.4f\n", length(as) - 1, tel, tel / (length(as) - 1), string(round.(gs, sigdigits = 3)), maximum(com))
ct = BA.tier_contamination(hz, [0.25cfg["R_N"], 0.5cfg["R_N"], cfg["R_N"]]); @printf("coarse (tier>0) within [R_N/4,R_N/2,R_N]: %s of %s ; nearest %.3f\n", string(ct.n_coarse), string(ct.n_total), ct.nearest)
if TREF; v = BA.tier_refine_violations(hz); @printf("final violations frac %s\n", string(round.(v.frac, digits = 4))); end
# reference: P8 run output (topgrid-only NB=32, analytic hole) if present
ref = joinpath(wd, "run_output.h5")
if isfile(ref)
    h5open(ref, "r") do f
        println("reference file keys: ", join(keys(f), ","))
    end
end
h5open(joinpath(wd, @sprintf("deep_shallow_NB%d%s%s.h5", NB, LAT ? "_lat" : "", TREF ? "_tref" : "")), "w") do h; h["xr"] = xr; h["tier"] = Int.(tier); end
