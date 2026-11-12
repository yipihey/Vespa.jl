# P9 step 4 (GPU): BlockAMR HybridZoom with particle tiers on a real prepared deep zoom (default: the P8 shallow_ode case, 1.06 M particles, merged shells = tiers):
# timing of a global KDK step with/without the cube-averaged tier softening, refinement restriction (fine_idx = tier 0), contamination diagnostics, mass/CoM sanity.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=<snap>/lib/ZoomLPT/scripts/p3_blockamr lib/ZoomLPT/scripts/p9/tier_smoke.jl <workdir> [nsteps=20] [amr=1]
using BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, LinearAlgebra, Statistics
const BA = BlockAMR; const ZL = ZoomLPT
wd = ARGS[1]; nst = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 20; amr = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 1
cfg = TOML.parsefile(joinpath(wd, "run.toml")); be = BA.backend(:cuda)
tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"])
NB = cfg["NB"]; L = cfg["L"]; Ωm = cfg["Omega_m"]
as = collect(exp.(range(log(cfg["a_start"]), log(cfg["a_start"]) + 0.15, length = nst + 1)))
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm)
lmaxl = maximum(ic.level); tier = Int.(lmaxl .- ic.level)
println("tiers: ", [(t, count(==(t), tier)) for t in sort(unique(tier))], "  h_top = ", L / NB)
function make(soften)
    hier = AMRHierarchy(; nbase = (NB, NB, NB), B = 16, backend = :cuda, T = Float16, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(amr, 1), scheme = :ctu, gravity_only = true)
    init_base_level!(hier); build_level_tables!(hier, 0)
    it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
    Rref = get(cfg, "R_ref", 0.5 * cfg["R_N"])
    drive = (tier .== 0) .& (vec(sqrt.(sum(abs2, ic.q; dims = 1))) .< Rref)
    pol = amr > 0 ? BlockRefinementPolicy(; dthresh = 3.0, nbuf = 2, every = 4, lmax = amr, dm_criterion = true, must_refine_lmax = amr, must_refine_thr = 0.5) : nothing
    hz = HybridZoom(hier, spec, it; x_rel = ic.xrel, p_rel = ic.prel, V = ic.V, a0 = as[1], mode = :frame, gradient = :native, amr_levels = amr, policy = pol, regrid_every = 4,
                    mg = (ncycle = 12, mgeps = 1e-5))
    BA.set_tiers!(hz, tier; block = ic.V .^ (1 / 3), drive, soften)
    return hz
end
Vsum = sum(ic.V)
for soften in (false, true)
    hz = make(soften); tr = BA.get_tiers(hz)
    println("--- soften = $soften: softened particles ", tr.nsoft, ", ns per tier ", tr.ns_of_tier, ", driving fine particles ", length(Array(hz.fine_idx)))
    hybrid_compute_accel!(hz, as[1]); CUDA.synchronize()
    m0 = sum(Float64, hz.rho) / NB^3
    t0 = time()
    hybrid_run!(hz, as[2:end]); CUDA.synchronize(); tel = time() - t0
    m1 = sum(Float64, hz.rho) / NB^3
    xr = hybrid_positions_rel(hz; to = :frame); w = ic.V ./ Vsum
    ctn = BA.tier_contamination(hz, [0.25cfg["R_N"], 0.5cfg["R_N"], cfg["R_N"]])
    ov = amr > 0 ? BA.tier_refined_overlap(hz) : nothing
    @printf("  %d steps in %.2f s = %.3f s/step (%.1f Mparticle-steps/s); mass drift %.1e; |CoM-xc|/R_N = %.4f\n", nst, tel, tel / nst, length(ic.V) * nst / tel / 1e6, m1 / m0 - 1, norm(xr * w) / cfg["R_N"])
    @printf("  coarse within [R_N/4, R_N/2, R_N]: n = %s of %s, mass frac %s, nearest coarse %.3f\n", string(ctn.n_coarse), string(ctn.n_total), string(round.(ctn.mass_frac, digits = 4)), ctn.nearest)
    ov === nothing || println("  refined-tile overlap per level: fine ", ov.fine, " coarse ", ov.coarse, " restriction ok = ", ov.ok)
    # RMS displacement of the softened vs unsoftened run is compared through a saved snapshot
    h5open(joinpath(wd, soften ? "tier_smoke_soft.h5" : "tier_smoke_point.h5"), "w") do h; h["xr"] = xr; h["tier"] = tier; end
    hz = nothing; GC.gc(); CUDA.reclaim()
end
a = h5open(f -> read(f["xr"]), joinpath(wd, "tier_smoke_point.h5"), "r"); b = h5open(f -> read(f["xr"]), joinpath(wd, "tier_smoke_soft.h5"), "r")
for t in sort(unique(tier))
    s = tier .== t
    d = sqrt.(sum(abs2, a[:, s] .- b[:, s]; dims = 1)); @printf("tier %d: median |dx(soft)-dx(point)| = %.3e h-1Mpc (%.2e of its block)\n", t, median(d), median(d) / mean((ic.V[s]) .^ (1 / 3)))
end
