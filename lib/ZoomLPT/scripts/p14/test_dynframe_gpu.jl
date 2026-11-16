# P14: GPU test of the dynamic frame on a subsampled P13c/P14 zoom (every 40th particle, mass x 40, NB = 96, topgrid only, 12 steps at dlna = 0.02).
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=../p10 test_dynframe_gpu.jl [workdir=p14/prep]
using BlockAMR, ZoomLPT, CUDA, TOML, Printf, LinearAlgebra, Test
const BA = BlockAMR; const ZL = ZoomLPT
wd = length(ARGS) >= 1 ? ARGS[1] : "/zpool/nvme/data/tabel_scratch/deepzoom/p14/prep"
cfg = TOML.parsefile(joinpath(wd, "run.toml")); be = BA.backend(:cuda)
tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"]); LT = ZL.LawTime(tab.growth); Ωc = LT.bg.Ωc + LT.bg.Ωb
NB = 96; L = cfg["L"]; R_T = cfg["R_T"]; a0 = cfg["a_start"]
sel = 1:40:length(ic.V); V = ic.V[sel] .* 40; xr = ic.xrel[:, sel]; pr = ic.prel[:, sel]
# remove the subsample's own mean so that <x'> = <p'> = 0 against the table frame, as the full ICs have
w = V ./ sum(V); xr = xr .- xr * w; pr = pr .- pr * w
function make(; frame = :table)
    spec = BA.zoom_spec(be, tab; N = NB, L, Ωm = Ωc, lin = ZL.lin_option(LT.bg, :all))
    hier = AMRHierarchy(; nbase = (NB, NB, NB), ng = 3, B = 8, backend = :cuda, T = Float32, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = 1, scheme = :ctu, gravity_only = true)
    init_base_level!(hier); build_level_tables!(hier, 0)
    it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
    hz = HybridZoom(hier, spec, it; x_rel = xr, p_rel = pr, V, a0, mode = :frame, gradient = :fd4, amr_levels = 0, compensated = true)
    frame === :table || BA.set_dynamic_frame!(hz; source = frame)
    return hz, spec
end
macc(hz, w) = (A = hcat(Float64.(BA.to_host(hz.ax)), Float64.(BA.to_host(hz.ay)), Float64.(BA.to_host(hz.az)))' .* hz.L; A * w)
function run12(hz)
    a = a0; for i in 1:12; an = a * exp(0.02); BA.hybrid_step!(hz, an); a = an; end; CUDA.synchronize(); return hz
end
@testset "P14 dynamic frame (GPU, subsampled zoom)" begin
    hzt, spec = make(frame = :table); BA.hybrid_compute_accel!(hzt, a0); D, xcq, pf, gf, dq = BA._frame(spec, a0)
    idt = norm(macc(hzt, w)) / norm(collect(gf))
    @printf("table frame: <g'>/|g_f| at a_start = %.3e\n", idt)
    @test idt < 2e-2                                    # table frame: identity at the percent level on the subsample (mesh NB = 96)
    hzg, _ = make(frame = :gathered); BA.hybrid_compute_accel!(hzg, a0)
    idg = norm(macc(hzg, w)) / norm(collect(gf)); @printf("dynamic :gathered: <g'>/|g_f| = %.3e\n", idg)
    @test idg < 1e-6
    hz1, _ = make(frame = :l1); BA.hybrid_compute_accel!(hz1, a0)
    id1 = norm(macc(hz1, w)) / norm(collect(gf)); @printf("dynamic :l1: <g'>/|g_f| = %.3e\n", id1)
    @test id1 < 2e-2
    @test_throws ErrorException BA.set_zero_mean_accel!(hzg)                       # exclusive with the post-hoc option
    run12(hzg); run12(hzt)
    zg = BA.dynamic_frame_state(hzg)
    pm = norm(BA.hybrid_momenta_rel(hzg) * w) / norm(collect(hzg.pf)); xm = norm(BA.hybrid_positions_rel(hzg; to = :frame) * w) / R_T
    @printf("after 12 steps (z = %.1f): dynamic <p'>/|p_f| = %.2e, <x'>/R_T = %.2e, frame drift from the table %.2e R_T ; table frame: CoM - x_c = %.2e R_T\n", 1 / hzg.a - 1, pm, xm, norm(zg.drift) / R_T,
            norm(BA.hybrid_positions_rel(hzt; to = :frame) * w) / R_T)
    @test pm < 1e-5 && xm < 1e-5                                                    # the frame IS the centre of mass (Float32 roundoff)
    @test norm(zg.drift) / R_T < 0.02
    @test norm(BA.hybrid_positions_rel(hzg; to = :target) * w .- zg.xd) / R_T < 1e-5      # true positions: the set's mean sits at the dynamic frame
    @test_throws ErrorException BA.set_dynamic_frame!(hzg)                          # not after the first step
    # a restart-style initial offset: the true positions must not change
    hzo, _ = make(frame = :table); BA.hybrid_compute_accel!(hzo, a0)
    x_before = BA.hybrid_positions_rel(hzo; to = :target)
    off = [2e-3, -1e-3, 5e-4]; BA.set_dynamic_frame!(hzo; xd0 = collect(hzo.xcq) .+ off, pd0 = collect(hzo.pf) .+ 1e-4 .* [1.0, 0, 0])
    BA.hybrid_compute_accel!(hzo, a0)
    @test maximum(abs.(BA.hybrid_positions_rel(hzo; to = :target) .- x_before)) < 2e-7 * 1.5         # Float32 shift of the domain fractions (1e-7 L)
end
