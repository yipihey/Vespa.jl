# P6c regression: <p'> and <g'> identities at a_start and a short-run CoM-vs-frame check on a prepared deep zoom (default: the P4a workdir).
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/p3_blockamr regression.jl [workdir] [amr=3] [nsteps=48]
# Pre-fix (Phi_ext not evaluated out to the refined union) the CoM check gave 0.047 R_N at step 64 and the ext term vanished after the first regrid.
using BlockAMR, ZoomLPT, CUDA, TOML, Printf, LinearAlgebra, Test
const BA = BlockAMR; const ZL = ZoomLPT
wd = length(ARGS) >= 1 ? ARGS[1] : "/zpool/nvme/data/tabel_scratch/deepzoom/p6b/p4a"; amr = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 3; nst = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 48
cfg = TOML.parsefile(joinpath(wd, "run.toml")); be = BA.backend(:cuda)
tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"]); NB = cfg["NB"]; L = cfg["L"]; Ωm = cfg["Omega_m"]
alist = [parse(Float64, split(l, ',')[2]) for l in readlines("/zpool/nvme/data/tabel_scratch/zoomlpt/wpL/step_list.csv")[2:end]]
as = vcat(cfg["a_start"], filter(a -> a > cfg["a_start"] * (1 + 1e-9), alist))[1:nst+1]
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm)
hier = AMRHierarchy(; nbase = (NB, NB, NB), B = 16, backend = :cuda, T = Float16, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(amr, 1), scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
V = ic.V; w = V ./ sum(V); RN = cfg["R_N"]
Rref = get(cfg, "R_ref", 0.5 * RN)
fine = findall((ic.level .== maximum(ic.level)) .& (vec(sqrt.(sum(abs2, ic.q; dims = 1))) .< Rref))
pol = BlockRefinementPolicy(; dthresh = 3.0, nbuf = 2, every = 4, lmax = amr, dm_criterion = true, must_refine_lmax = amr, must_refine_thr = 0.5)
hz = HybridZoom(hier, spec, it; x_rel = ic.xrel, p_rel = ic.prel, V, a0 = as[1], mode = :frame, gradient = :native, amr_levels = amr, policy = pol, regrid_every = 4,
                mg = (ncycle = 12, mgeps = 1e-5), fine_idx = BA.to_device(be, Int32.(fine), Int32))
@testset "P6c hybrid identities" begin
    @test norm(ic.prel * w) / norm(ic.p_f0) < 1e-10                                        # <p'> = 0 (relative to p_f)
    macc() = (A = hcat(Float64.(BA.to_host(hz.ax)), Float64.(BA.to_host(hz.ay)), Float64.(BA.to_host(hz.az)))' .* L; A * w)
    BA.hybrid_compute_accel!(hz, as[1]); D, xcq, pf, gf, dq = BA._frame(spec, as[1])
    @test norm(macc()) / norm(collect(gf)) < 0.02                                          # <g'> = 0 at a_start (all forces + frame force)
    BA.hybrid_run!(hz, as[2:end])                                                          # includes regrids: refined union reaches beyond the particles
    BA.hybrid_compute_accel!(hz, hz.a); D, xcq, pf, gf, dq = BA._frame(spec, hz.a)
    @test norm(macc()) / norm(collect(gf)) < 0.1                                           # still balanced after the refined levels exist (pre-fix: 0.75)
    com = vec(BA.hybrid_positions_rel(hz; to = :frame) * w)
    @printf("CoM - x_c = %.4f R_N after %d steps\n", norm(com) / RN, nst)
    @test norm(com) / RN < 0.05
end
