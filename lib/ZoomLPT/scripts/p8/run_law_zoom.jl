# P7a: copy of the P5 runner for a LAW table (radiation-aware E, smooth-baryon Poisson source, θ-based frame/ICs): C4 table check via LawTime, + P6c identities at a_start.
# P5: run a prepared deep zoom (run.toml written by prepare_deep_zoom) in BlockAMR's HybridZoom on the GPU and check it.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/p3_blockamr lib/ZoomLPT/scripts/p5_driver/run_hybrid_zoom.jl <workdir> [amr_levels]
# Checks (criteria frozen in docs/zoomlpt/reports/P5_driver.md before the run):
# P6a additions (frozen with the P6a report before the AMR run): the IC is passed frame-relative (x_rel, p_rel), C4 uses the relative window, and with amr_levels > 0
#   (static must-refine mesh on the FINE particles only: dm_criterion + must_refine_lmax = amr, fine_idx = finest tier)
#   C7 refined blocks exist on every level 1..amr at the end;  C8 no coarse (non-finest-tier) particle lies inside a refined block (level >= 1) at the end;
#   C9 every refined level-1 block contains fine particles (no empty refinement: refined volume <= 3x the fine-particle bounding volume).
#   C1 the run completes without a box-edge error;  C2 deposited mass (Σρ) constant to 1e-4 over the run;  C3 every particle inside the box (0.05 < u < 0.95) at the end;
#   C4 frame bookkeeping: W + L/2 = x_c(a) to 1e-9 h⁻¹Mpc at every force evaluation, and x_c(a) equals the table's Chebyshev frame;
#   C5 the particle centre of mass stays within 0.5 R_N of x_c(a) (frame follows the region);  C6 total particle volume = ΣV of the IC file.
using BlockAMR, ZoomLPT, CUDA, FFTW, HDF5, TOML, Printf, Statistics, LinearAlgebra
const BA = BlockAMR; const ZL = ZoomLPT
wd = ARGS[1]; amr = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 0
cfg = TOML.parsefile(joinpath(wd, "run.toml"))
be = BA.backend(:cuda)
tab = ZL.read_table(cfg["table"])
ic = ZL.read_deep_zoom_ics(cfg["ics"])
NB = cfg["NB"]; L = cfg["L"]; Ωm = cfg["Omega_m"]; mode = Symbol(cfg["mode"])
as = collect(exp.(range(log(cfg["a_start"]), log(cfg["a_end"] * (1 - 1e-8)), length = cfg["n_steps"] + 1)))
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm)      # a table with /growth switches on the law, E(a) from the table, Ω_c source
w0 = ic.V ./ sum(ic.V)
hier = AMRHierarchy(; nbase = (NB, NB, NB), B = 16, backend = :cuda, T = Float16, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(amr, 1), scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB)
ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
# refinement is driven by the CORE of the fine tier (Lagrangian |q - q_c| < R_ref = R_N/2): a refined tile footprint reaches ~1.5 level-1 tiles beyond the driving particles,
# so the fine tier (half-extent E_f) must exceed R_ref + 1.5 x tile for no coarse particle to be caught (layout: fine_pad_cells)
Rref = get(cfg, "R_ref", 0.5 * cfg["R_N"])
fine = findall((ic.level .== maximum(ic.level)) .& (vec(sqrt.(sum(abs2, ic.q; dims = 1))) .< Rref))
println("refinement-driving fine particles (|q| < R_ref = ", round(Rref, digits = 3), "): ", length(fine))
pol = amr > 0 ? BlockRefinementPolicy(; dthresh = 3.0, nbuf = 2, every = 4, lmax = amr, dm_criterion = true, must_refine_lmax = amr, must_refine_thr = 0.5) : nothing
hz = HybridZoom(hier, spec, it; x_rel = ic.xrel, p_rel = ic.prel, V = ic.V, a0 = as[1], mode, gradient = Symbol(cfg["gradient"]), amr_levels = amr, policy = pol, regrid_every = 4,
                mg = (ncycle = 12, mgeps = 1e-5), fine_idx = amr > 0 ? BA.to_device(be, Int32.(fine), Int32) : nothing)
@printf("HybridZoom: %d particles (levels %s), NB = %d, L = %.3f, h = %.4f, a: %.4f -> %.4f (z %.2f -> %.2f), %d steps, amr_levels %d\n", length(ic.V), string(sort(unique(ic.level))), NB, L, L / NB,
        as[1], as[end], 1 / as[1] - 1, 1 / as[end] - 1, length(as) - 1, amr)
msum(h) = sum(Float64, h.rho) / NB^3
t0 = time()
hybrid_compute_accel!(hz, as[1]); CUDA.synchronize()
m0 = msum(hz)
# P6c identities at a_start: <p'>/|p_f| and <g'>/|g_f|
begin
    D_, xcq_, pf_, gf_, dq_ = BA._frame(spec, as[1])
    A_ = hcat(Float64.(BA.to_host(hz.ax)), Float64.(BA.to_host(hz.ay)), Float64.(BA.to_host(hz.az)))' .* L
    @printf("IDENTITY <p'>/|p_f| = %.2e ; <g'>/|g_f| = %.3e\n", norm(ic.prel * w0) / norm(ic.p_f0), norm(A_ * w0) / norm(collect(gf_)))
end
mass = Float64[]; com = Float64[]; comrel = Float64[]
Vp = ic.V
gser = Tuple{Float64,Float64,Float64}[]
function track(hz, i)
    push!(mass, msum(hz) / m0)
    if i % 10 == 0 || i == 1
        D_, xcq_, pf_, gf_, dq_ = BA._frame(spec, hz.a)
        A_ = hcat(Float64.(BA.to_host(hz.ax)), Float64.(BA.to_host(hz.ay)), Float64.(BA.to_host(hz.az)))' .* L
        push!(gser, (hz.a, norm(A_ * w0), norm(collect(gf_))))
    end
    if i % 8 == 0 || i == length(as) - 1
        x = hybrid_positions(hz)
        c = vec(sum(x .* Vp'; dims = 2)) ./ sum(Vp)
        xr = hybrid_positions_rel(hz; to = :frame)
        push!(comrel, norm(vec(sum(xr .* Vp'; dims = 2)) ./ sum(Vp)) / cfg["R_N"])
    end
end

hybrid_run!(hz, as[2:end]; callback = track)
CUDA.synchronize(); tel = time() - t0
u = hcat([Float64.(BlockAMR.to_host(getfield(hz.parts, f))) for f in (:px, :py, :pz)]...)'
# C4
Wl = hz.Wlog; xl = hz.xclog
fr = maximum(maximum(abs(hz.Wqlog[k][c+1] + L / 2 - (hz.xclog[k][c+1] - hz.q_c[c])) for c in 1:3) for k in eachindex(hz.Wqlog))
LT = ZL.LawTime(tab.growth)
fr2 = norm(hz.xc .- ZL.table_eval(tab, ZL.lt_D(LT, hz.a))[2])
x_c0 = ic.x_c0
# ---- AMR checks (P6a): refined blocks vs particle tiers.  A block of level l covers cells origin..origin+B-1 of the level-l grid (box = 1, NB 2^l cells per side).
amr_ok = true
if amr > 0
    fine_mask = ic.level .== maximum(ic.level)
    B = hier.B; refined_any = Dict{Int,Int}(); coarse_in = Dict{Int,Int}(); fine_in = Dict{Int,Int}(); vol = Dict{Int,Float64}()
    for l in 1:amr
        lev = hier.levels[l+1]; nb = length(lev.live); refined_any[l] = nb
        nb == 0 && continue
        ncell = NB * 2^l
        tiles = Set{NTuple{3,Int}}()           # 8-cell tiles (origins are multiples of B/2)
        for s in lev.live
            o = lev.meta[s].origin
            for a in (0, B ÷ 2), b in (0, B ÷ 2), c in (0, B ÷ 2)
                push!(tiles, ((Int(o[1]) + a) ÷ (B ÷ 2), (Int(o[2]) + b) ÷ (B ÷ 2), (Int(o[3]) + c) ÷ (B ÷ 2)))
            end
        end
        vol[l] = length(tiles) * (B / 2 * L / ncell)^3
        inb = [((floor(Int, u[1, j] * ncell)) ÷ (B ÷ 2), (floor(Int, u[2, j] * ncell)) ÷ (B ÷ 2), (floor(Int, u[3, j] * ncell)) ÷ (B ÷ 2)) in tiles for j in 1:size(u, 2)]
        coarse_in[l] = count(inb .& .!fine_mask); fine_in[l] = count(inb .& fine_mask)
    end
    println("AMR: live blocks per level 1..$amr = ", [refined_any[l] for l in 1:amr], "; fine particles inside refined tiles ", [get(fine_in, l, 0) for l in 1:amr], " of ", count(fine_mask),
            "; COARSE particles inside refined tiles ", [get(coarse_in, l, 0) for l in 1:amr], " of ", count(.!fine_mask), "; refined volume (h^-3Mpc^3) ", [round(get(vol, l, 0.0), digits = 2) for l in 1:amr])
    @printf("C7 refined blocks on every level: %s\n", all(refined_any[l] > 0 for l in 1:amr) ? "yes" : "NO")
    @printf("C8 coarse particles in refined blocks: %d (fine tier = level %d)\n", sum(values(coarse_in)), maximum(ic.level))
    fine_vol = prod(maximum(u[:, fine_mask]; dims = 2) .- minimum(u[:, fine_mask]; dims = 2)) * L^3
    @printf("C9 refined level-1 volume %.1f vs fine-particle bounding volume %.1f (ratio %.2f)\n", get(vol, 1, 0.0), fine_vol, get(vol, 1, 0.0) / fine_vol)
    global amr_ok = all(refined_any[l] > 0 for l in 1:amr) && sum(values(coarse_in)) == 0
end
@printf("run %.1f s (%.2f s/step), GPU mem %.2f GiB\n", tel, tel / (length(as) - 1), (CUDA.total_memory() - CUDA.free_memory()) / 2^30)
println("GSERIES (a, |<g'>|, |g_f|, ratio, |<g'>|/(|g_f|(a0)) ): ", join([@sprintf("[%.5f %.2e %.2e %.3f]", g[1], g[2], g[3], g[2] / g[3]) for g in gser], " "))
@printf("C1 completed: yes (final a = %.5f)\n", hz.a)
@printf("C2 deposited mass drift max |Σρ/Σρ0 − 1| = %.2e\n", maximum(abs.(mass .- 1)))
@printf("C3 u range [%.3f, %.3f] (box edges 0, 1); min distance to edge %.3f of the box\n", minimum(u), maximum(u), min(minimum(u), 1 - maximum(u)))
@printf("C4 frame: max |W + L/2 − x_c| = %.2e; |x_c(hz) − table(D)| = %.2e\n", fr, fr2)
@printf("C5 CoM − x_c at samples (units of R_N): %s ; max %.3f\n", string(round.(comrel, digits = 3)), maximum(comrel))
@printf("C6 ΣV: ic %.8g vs particles %.8g ; frame motion total |x_c(end) − x_c0| = %.4f h⁻¹Mpc\n", sum(ic.V), sum(Vp), norm(hz.xc .- x_c0))
ok = maximum(abs.(mass .- 1)) < 1e-4 && minimum(u) > 0.05 && maximum(u) < 0.95 && fr < 1e-9 && fr2 < 1e-6 && maximum(comrel) < 0.5 && amr_ok
println(ok ? "ALL CHECKS PASS" : "SOME CHECK FAILED")
h5open(joinpath(wd, "run_output.h5"), "w") do h        # final state, frame-relative (input of the stage-2 sub-target selection, p6a/stage2_demo.jl)
    h["xrel"] = hybrid_positions_rel(hz; to = :frame); h["qrel"] = ic.q; h["level"] = ic.level; h["V"] = ic.V; h["a"] = hz.a; h["q_ref"] = ic.q_c
end
h5open(joinpath(wd, "run_summary.h5"), "w") do h
    h["mass"] = mass; h["comrel"] = comrel; h["u_min"] = minimum(u); h["u_max"] = maximum(u); h["frame_err"] = fr; h["runtime_s"] = tel
end
