# P9 step 5 (GPU): decomposition of the V-weighted mean particle acceleration <g'> at a_start into self / shell / hole / ext, for the P8 shallow_ode case, and the
# cross-checks that isolate the D-independent floor: (a) vary the shell/hole/ext switches, (b) translate the box by half a topgrid cell, (c) evaluate the SAME force with the
# fine-tier particles only, (d) the pure-table prediction of <g'> from the frame force.  Prints; no files.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=<snap>/lib/ZoomLPT/scripts/p3_blockamr lib/ZoomLPT/scripts/p9/floor_probe.jl <workdir>
using BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, LinearAlgebra, Statistics
const BA = BlockAMR; const ZL = ZoomLPT
wd = ARGS[1]
cfg = TOML.parsefile(joinpath(wd, "run.toml")); be = BA.backend(:cuda)
tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"])
NB = cfg["NB"]; L = cfg["L"]; Ωm = cfg["Omega_m"]
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm)
hier = AMRHierarchy(; nbase = (NB, NB, NB), B = 16, backend = :cuda, T = Float16, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = 1, scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
a0 = cfg["a_start"]; w = ic.V ./ sum(ic.V)
hz = HybridZoom(hier, spec, it; x_rel = ic.xrel, p_rel = ic.prel, V = ic.V, a0, mode = :frame, gradient = :native, amr_levels = 0)
macc() = (A = hcat(Float64.(BA.to_host(hz.ax)), Float64.(BA.to_host(hz.ay)), Float64.(BA.to_host(hz.az)))' .* L; A * w)
D, xcq, pf, gf, dq = BA._frame(spec, a0); gf = collect(Float64.(gf))
function m(e, h, s)
    hz.use_ext = e; hz.use_hole = h; hz.use_shell = s
    BA.hybrid_compute_accel!(hz, a0); CUDA.synchronize()
    return macc() .- gf            # the frame term is added to ax inside hybrid_compute_accel!: remove it to get the physical mean force
end
@printf("h_top = %.4f, R_N = %.4f, R_S = %.4f, |g_f| = %.4e  g_f = %s\n", L / NB, cfg["R_N"], cfg["R_S"], norm(gf), string(round.(gf, sigdigits = 4)))
self = m(false, false, false); sh = m(false, false, true) .- self; ho = m(false, true, false) .- self; ex = m(true, false, false) .- self; tot = m(true, true, true)
pr(nm, v) = @printf("%-8s %s  |.| = %.3e\n", nm, string(round.(v, sigdigits = 3)), norm(v))
pr("self", self); pr("shell", sh); pr("hole", ho); pr("ext", ex); pr("total", tot); pr("sum", self .+ sh .+ ho .+ ex)
@printf("<g'> = total_physical + g_frame_term:  |tot + g_f| = %.3e  (ratio %.3e); expected total_physical = -g_f? : |tot + gf|/|gf| = %.3e\n", norm(tot .+ gf), norm(tot .+ gf) / norm(gf), norm(tot .+ gf) / norm(gf))
# (B) NULL TEST of the geometry (D -> 0, uniform universe): psi = 0 everywhere (particles at x = q, shell at q), no ext, frame = 0.  A consistent scheme gives <g'> = 0.
sh = spec.shell
sh0 = BA.ShellData(sh.qrel, zero(sh.psi), sh.vw, sh.nS, sh.nord, nothing)
fr0 = a -> (1e-9, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
spec0 = BA.ZoomSpec(; Ωm = spec.Ωm, L = spec.L, frame_state = fr0, frame_rel = fr0, alm_at = spec.alm_at, kick_factor = spec.kick_factor, drift_factor = spec.drift_factor,
                    ext = spec.ext, hole = spec.hole, shell = sh0, q_c = spec.q_c, origin = spec.origin)
qm = ic.q * w
@printf("\n<q_rel> (V-weighted centroid of the particle set about q_ref) = %s ; |.|/h_top = %.2e ; <q>/3 = %s (compare the hole term above)\n", string(round.(qm, sigdigits = 4)), norm(qm) / (L / NB), string(round.(qm ./ 3, sigdigits = 4)))
function null_run(shift; use_hole = true, use_shell = true)
    h0 = HybridZoom(hier, spec0, it; x_rel = ic.q .+ reshape(shift, 3, 1), p_rel = zeros(3, size(ic.q, 2)), V = ic.V, a0, mode = :frame, gradient = :native, amr_levels = 0)
    h0.use_ext = false; h0.use_hole = use_hole; h0.use_shell = use_shell
    BA.hybrid_compute_accel!(h0, a0); CUDA.synchronize()
    A = hcat(Float64.(BA.to_host(h0.ax)), Float64.(BA.to_host(h0.ay)), Float64.(BA.to_host(h0.az)))' .* L
    return A * w
end
for (nm, shift) in (("as built", zeros(3)), ("set shifted by -<q> (centroid on the hole centre)", -qm), ("set shifted by +<q>", qm), ("set shifted by +1 cell(x)", [L / NB, 0, 0]))
    g = null_run(shift); gs = null_run(shift; use_hole = false); gh = null_run(shift; use_shell = false)
    @printf("NULL %-52s <g'> = %s |.| = %.3e   [no hole: %.3e ; no shell: %.3e]  (|g_f(a_start)| = %.3e)\n", nm, string(round.(g, sigdigits = 3)), norm(g), norm(gs), norm(gh), norm(gf))
end
