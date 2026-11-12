# P9c step 3 (GPU+CPU): where does the D-dependent part of <g'> come from?  Mesh force of the zone-S shell and of Phi_ext on the particles vs a DIRECT sum at the particle positions,
# at a_start and at the end of the P8 shallow_ode run (topgrid-only NB=32, lattice hole).  Units: physical g = a_code L; shell element j of weight m_j = V_j W_j at x_j gives
# g = -m_j (x - x_j)/(4 pi |x - x_j|^3).
#   julia -t 8 --project=<snap>/lib/ZoomLPT/scripts/p3_blockamr lib/ZoomLPT/scripts/p9/floor_direct.jl <workdir> [M=20000]
using BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, LinearAlgebra, Statistics, Random
const BA = BlockAMR; const ZL = ZoomLPT
wd = ARGS[1]; M = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 20000
cfg = TOML.parsefile(joinpath(wd, "run.toml")); be = BA.backend(:cuda)
tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"]); NB = parse(Int, get(ENV, "NBO", string(cfg["NB"]))); L = cfg["L"]; Ωm = cfg["Omega_m"]
as = collect(exp.(range(log(cfg["a_start"]), log(cfg["a_end"] * (1 - 1e-8)), length = cfg["n_steps"] + 1)))
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm)
hier = AMRHierarchy(; nbase = (NB, NB, NB), B = 16, backend = :cuda, T = Float16, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = 1, scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
hz = HybridZoom(hier, spec, it; x_rel = ic.xrel, p_rel = ic.prel, V = ic.V, a0 = as[1], mode = :frame, gradient = :native, amr_levels = 0)
BA.set_lattice_hole!(hz, ic.q)
w = ic.V ./ sum(ic.V); n = length(ic.V)
rng = Random.Xoshiro(11); sub = sort(randperm(rng, n)[1:M])
sh = spec.shell; qrel = Array(sh.qrel); psi = Array(sh.psi); vw = Float64.(Array(sh.vw)); nS = sh.nS
accel() = hcat(Float64.(BA.to_host(hz.ax)), Float64.(BA.to_host(hz.ay)), Float64.(BA.to_host(hz.az)))' .* L
function direct_shell(xp, D, dq)
    wts = sh.wfun === nothing ? [D^o for o in 1:sh.nord] : Float64.(sh.wfun(D)[1:sh.nord])
    xs = Float64.(qrel); for o in 1:sh.nord, c in 1:3; xs[c, :] .+= wts[o] .* Float64.(psi[c, :, o]); end
    xs .+= collect(Float64.(dq))
    G = zeros(3, size(xp, 2))
    Threads.@threads for i in 1:size(xp, 2)
        gx = 0.0; gy = 0.0; gz = 0.0; px = xp[1, i]; py = xp[2, i]; pz = xp[3, i]
        @inbounds for j in 1:nS
            dx = px - xs[1, j]; dy = py - xs[2, j]; dz = pz - xs[3, j]; r2 = dx * dx + dy * dy + dz * dz + 1e-12; f = vw[j] / (4π * r2 * sqrt(r2))
            gx -= f * dx; gy -= f * dy; gz -= f * dz
        end
        G[1, i] = gx; G[2, i] = gy; G[3, i] = gz
    end
    return G
end
function report(tag, a)
    D, xq, pf, gf, dq = BA._frame(spec, a)
    hz.use_ext = true; hz.use_hole = false; hz.use_shell = true
    BA.hybrid_compute_accel!(hz, a); CUDA.synchronize(); Aall = accel(); gm_all = Aall * w
    hz.use_shell = false; BA.hybrid_compute_accel!(hz, a); CUDA.synchronize(); Ano_sh = accel()
    hz.use_shell = true; hz.use_ext = false; BA.hybrid_compute_accel!(hz, a); CUDA.synchronize(); Ano_ext = accel()
    dsh = Aall .- Ano_sh; dext = Aall .- Ano_ext          # mesh force of the shell (with ext on) / of Phi_ext (with shell on)
    xp = BA.hybrid_positions_rel(hz; to = :frame)[:, sub]
    Gsh = direct_shell(xp, D, dq)
    # direct Phi_ext: coefficients at D, accel at the particle positions relative to x_c
    alm = spec.alm_at(D)
    Gext = Matrix{Float64}(ZL.eval_accel(alm, Matrix{Float64}(xp); lmin = 1))
    sg = norm(collect(Float64.(gf)))
    ms(A) = vec(mean(A[:, sub]; dims = 2))
    @printf("\n== %s (a = %.4f, D = %.4f, |g_f| = %.3e): subset mean of the mesh vs direct force\n", tag, a, D, sg)
    @printf("  <g'> (all particles, V-weighted) / |g_f| = %.3e\n", norm(gm_all) / sg)
    @printf("  shell: mesh <g> %s  direct <g> %s  | mean diff %.3e (%.2e |g_f|) ; rms per-particle diff %.3e (%.2e |g_f|)\n", string(round.(ms(dsh), sigdigits = 3)), string(round.(vec(mean(Gsh; dims = 2)), sigdigits = 3)),
            norm(ms(dsh) .- vec(mean(Gsh; dims = 2))), norm(ms(dsh) .- vec(mean(Gsh; dims = 2))) / sg, sqrt(mean(sum(abs2, dsh[:, sub] .- Gsh; dims = 1))), sqrt(mean(sum(abs2, dsh[:, sub] .- Gsh; dims = 1))) / sg)
    @printf("  ext  : mesh <g> %s  direct <g> %s  | mean diff %.3e (%.2e |g_f|) ; rms per-particle diff %.3e (%.2e |g_f|)   (direct sign: +/-: also vs -direct %.3e)\n", string(round.(ms(dext), sigdigits = 3)), string(round.(vec(mean(Gext; dims = 2)), sigdigits = 3)),
            norm(ms(dext) .- vec(mean(Gext; dims = 2))), norm(ms(dext) .- vec(mean(Gext; dims = 2))) / sg, sqrt(mean(sum(abs2, dext[:, sub] .- Gext; dims = 1))), sqrt(mean(sum(abs2, dext[:, sub] .- Gext; dims = 1))) / sg,
            norm(ms(dext) .+ vec(mean(Gext; dims = 2))))
    hz.use_ext = true; hz.use_hole = false; hz.use_shell = true
end
hz.use_ext = true; hz.use_shell = true
report("a_start", as[1])
BA.hybrid_run!(hz, as[2:end])
report("end", hz.a)
