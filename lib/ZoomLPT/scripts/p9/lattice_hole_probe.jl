# P9b step 1 (GPU): lattice hole acceptance on the P8 shallow_ode case: NULL test (psi=0, no ext, frame=0; expect <g'> and max|g'| ~ roundoff) and the real <g'>/|g_f| at a_start, analytic vs lattice hole.
#   julia -t 8 --project=<snap>/lib/ZoomLPT/scripts/p3_blockamr lib/ZoomLPT/scripts/p9/lattice_hole_probe.jl <workdir>
using BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, LinearAlgebra, Statistics
const BA = BlockAMR; const ZL = ZoomLPT
wd = ARGS[1]; cfg = TOML.parsefile(joinpath(wd, "run.toml")); be = BA.backend(:cuda)
tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"])
NB = cfg["NB"]; L = cfg["L"]; Ωm = cfg["Omega_m"]
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm)
hier = AMRHierarchy(; nbase = (NB, NB, NB), B = 16, backend = :cuda, T = Float16, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = 1, scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
a0 = cfg["a_start"]; w = ic.V ./ sum(ic.V)
D, xcq, pf, gf, dq = BA._frame(spec, a0); gf = collect(Float64.(gf))
accel(h) = hcat(Float64.(BA.to_host(h.ax)), Float64.(BA.to_host(h.ay)), Float64.(BA.to_host(h.az)))' .* L
# NULL
sh = spec.shell; sh0 = BA.ShellData(sh.qrel, zero(sh.psi), sh.vw, sh.nS, sh.nord, nothing)
fr0 = a -> (1e-9, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
spec0 = BA.ZoomSpec(; Ωm = spec.Ωm, L = spec.L, frame_state = fr0, frame_rel = fr0, alm_at = spec.alm_at, kick_factor = spec.kick_factor, drift_factor = spec.drift_factor,
                    ext = spec.ext, hole = spec.hole, shell = sh0, q_c = spec.q_c, origin = spec.origin)
for lat in (false, true)
    h0 = HybridZoom(hier, spec0, it; x_rel = ic.q, p_rel = zeros(3, size(ic.q, 2)), V = ic.V, a0, mode = :frame, gradient = :native, amr_levels = 0)
    h0.use_ext = false
    lat && BA.set_lattice_hole!(h0, ic.q)
    BA.hybrid_compute_accel!(h0, a0); CUDA.synchronize()
    A = accel(h0); gm = A * w; amax = maximum(sqrt.(sum(abs2, A; dims = 1)))
    @printf("NULL %-9s hole: <g'> = %s |.|=%.3e (%.2e |g_f|)   max|g'| = %.3e (%.2e |g_f|)\n", lat ? "lattice" : "analytic", string(round.(gm, sigdigits = 3)), norm(gm), norm(gm) / norm(gf), amax, amax / norm(gf))
end
# REAL
for lat in (false, true)
    hz = HybridZoom(hier, spec, it; x_rel = ic.xrel, p_rel = ic.prel, V = ic.V, a0, mode = :frame, gradient = :native, amr_levels = 0)
    lat && BA.set_lattice_hole!(hz, ic.q)
    BA.hybrid_compute_accel!(hz, a0); CUDA.synchronize()
    A = accel(hz); gm = A * w
    @printf("REAL %-9s hole: <g'>/|g_f| = %.3e (|<g'>| = %.3e, |g_f| = %.3e)\n", lat ? "lattice" : "analytic", norm(gm) / norm(gf), norm(gm), norm(gf))
    if lat
        as = collect(exp.(range(log(a0), log(cfg["a_end"] * (1 - 1e-8)), length = 25)))
        gs = Float64[]; comrel = Float64[]
        BA.hybrid_run!(hz, as[2:end]; callback = (h, i) -> begin
            if i % 4 == 0
                Dq, xq, pq, gq, dqq = BA._frame(spec, h.a); A_ = accel(h)
                push!(gs, norm(A_ * w) / norm(collect(Float64.(gq))))
                xr = BA.hybrid_positions_rel(h; to = :frame); push!(comrel, norm(xr * w) / cfg["R_N"])
            end
        end)
        @printf("  evolution (24 steps to a=%.4f): <g'>/|g_f| series %s ; CoM-x_c/R_N max %.4f\n", hz.a, string(round.(gs, sigdigits = 3)), maximum(comrel))
    end
end
