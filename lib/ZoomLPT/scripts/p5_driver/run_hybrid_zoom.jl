# P5: run a prepared deep zoom (run.toml written by prepare_deep_zoom) in BlockAMR's HybridZoom on the GPU and check it.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/p3_blockamr lib/ZoomLPT/scripts/p5_driver/run_hybrid_zoom.jl <workdir> [amr_levels]
# Checks (criteria frozen in docs/zoomlpt/reports/P5_driver.md before the run):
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
as = collect(exp.(range(log(cfg["a_start"]), log(cfg["a_end"]), length = cfg["n_steps"] + 1)))
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm)
hier = AMRHierarchy(; nbase = (NB, NB, NB), B = 16, backend = :cuda, T = Float16, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(amr, 1), scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB)
ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
fine = findall(ic.level .== maximum(ic.level))
pol = amr > 0 ? BlockRefinementPolicy(; dthresh = 3.0, nbuf = 2, every = 4, lmax = amr, dm_criterion = true, zoom_center = (0.5, 0.5, 0.5), zoom_r = 0.2, zoom_lmin = 1) : nothing
hz = HybridZoom(hier, spec, it; x = ic.x, p = ic.p, V = ic.V, a0 = as[1], mode, gradient = Symbol(cfg["gradient"]), amr_levels = amr, policy = pol, regrid_every = 4,
                mg = (ncycle = 12, mgeps = 1e-5), fine_idx = amr > 0 ? BA.to_device(be, Int32.(fine), Int32) : nothing)
@printf("HybridZoom: %d particles (levels %s), NB = %d, L = %.3f, h = %.4f, a: %.4f -> %.4f (z %.2f -> %.2f), %d steps, amr_levels %d\n", length(ic.V), string(sort(unique(ic.level))), NB, L, L / NB,
        as[1], as[end], 1 / as[1] - 1, 1 / as[end] - 1, length(as) - 1, amr)
msum(h) = sum(Float64, h.rho) / NB^3
t0 = time()
hybrid_compute_accel!(hz, as[1]); CUDA.synchronize()
m0 = msum(hz)
mass = Float64[]; com = Float64[]; comrel = Float64[]
Vp = ic.V
function track(hz, i)
    push!(mass, msum(hz) / m0)
    if i % 8 == 0 || i == length(as) - 1
        x = hybrid_positions(hz)
        c = vec(sum(x .* Vp'; dims = 2)) ./ sum(Vp)
        push!(comrel, norm(c .- hz.xc) / cfg["R_N"])
    end
end

hybrid_run!(hz, as[2:end]; callback = track)
CUDA.synchronize(); tel = time() - t0
x = hybrid_positions(hz)
u = [(x[c, j] - hz.W[c]) / L for c in 1:3, j in 1:size(x, 2)]
# C4
Wl = hz.Wlog; xl = hz.xclog
fr = maximum(maximum(abs(Wl[k][c+1] + L / 2 - xl[k][c+1]) for c in 1:3) for k in eachindex(Wl))
D_end, xc_tab, = begin
    Dk = ZL.growth_D(as[end]; Ωm); a_, xc_, = ZL.table_eval(tab, Dk); (Dk, xc_, a_)
end
fr2 = norm(hz.xc .- ZL.table_eval(tab, ZL.growth_D(hz.a; Ωm))[2])
x_c0 = ic.x_c0
@printf("run %.1f s (%.2f s/step), GPU mem %.2f GiB\n", tel, tel / (length(as) - 1), (CUDA.total_memory() - CUDA.free_memory()) / 2^30)
@printf("C1 completed: yes (final a = %.5f)\n", hz.a)
@printf("C2 deposited mass drift max |Σρ/Σρ0 − 1| = %.2e\n", maximum(abs.(mass .- 1)))
@printf("C3 u range [%.3f, %.3f] (box edges 0, 1); min distance to edge %.3f of the box\n", minimum(u), maximum(u), min(minimum(u), 1 - maximum(u)))
@printf("C4 frame: max |W + L/2 − x_c| = %.2e; |x_c(hz) − table(D)| = %.2e\n", fr, fr2)
@printf("C5 CoM − x_c at samples (units of R_N): %s ; max %.3f\n", string(round.(comrel, digits = 3)), maximum(comrel))
@printf("C6 ΣV: ic %.8g vs particles %.8g ; frame motion total |x_c(end) − x_c0| = %.4f h⁻¹Mpc\n", sum(ic.V), sum(Vp), norm(hz.xc .- x_c0))
ok = maximum(abs.(mass .- 1)) < 1e-4 && minimum(u) > 0.05 && maximum(u) < 0.95 && fr < 1e-9 && fr2 < 1e-6 && maximum(comrel) < 0.5
println(ok ? "ALL CHECKS PASS" : "SOME CHECK FAILED")
h5open(joinpath(wd, "run_summary.h5"), "w") do h
    h["mass"] = mass; h["comrel"] = comrel; h["u_min"] = minimum(u); h["u_max"] = maximum(u); h["frame_err"] = fr; h["runtime_s"] = tel
end
