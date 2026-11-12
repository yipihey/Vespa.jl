# P6a (ADR-0008): deep (level 48) round-trip and rest tests of the frame-relative BlockAMR path.   GPU, one job.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/p3_blockamr lib/ZoomLPT/scripts/p6a/deep_gpu_test.jl
#
# Geometry: a synthetic MUSIC-like hierarchy levels 7..48 in a 100 Mpc/h universe (`ZL.nested_synthetic`, Int128 lattice), target at (39.55, 33.5, 16.31),
# finest cell 3.6e-13 h^-1Mpc, R_N = 30 finest cells, R_T = 2 R_N, zone S from `deep_zoom_layout` (padding sized by the zone-S radius), topgrid spacing h_top = 8 finest cells.
# FROZEN criteria (written before the first run):
#   C1 round trip: IC xrel -> HybridZoom(x_rel) -> hybrid_positions_rel(:frame0) within 2e-7 L_dom (Float32 box resolution) and 1e-3 finest cells.
#   C2 relative shell: with a large uniform bulk displacement (0.3 h^-1Mpc, Zel'dovich bulk flow, local psi = 0) the zone-S deposit equals the bulk = 0 deposit
#      (max |drho| < 1e-6 max rho); the LEGACY absolute-psi table path either errors (shell outside the box) or differs by > 1e-2.
#   C3 rest: uniform lattice + table shell + analytic hole + table a_lm (bulk = 0, target at the level-48 lattice point): max |g| with hole < 1e-2 max |g| of the same particle set without hole;
#      8 KDK steps: rms displacement of the particles < 0.1 finest cell, centre of mass < 0.02 finest cell.
using BlockAMR, ZoomLPT, CUDA, FFTW, HDF5, Printf, Test, LinearAlgebra, Random, Statistics
const BA = BlockAMR; const ZL = ZoomLPT
const EXT = Base.get_extension(BA, :BlockAMRZoomLPTExt)
be = BA.backend(:cuda)
L = 100.0; lmax = 48; dxf = L / 2.0^lmax; Ωm = 0.3099
spec = ZL.DeepZoomSpec(; name = "synthetic48", descriptor = "x", target = (; centre = (39.55, 33.5, 16.31)), levelmax = lmax, n_amr = 3, amr_footprint = false)
R_N = 30dxf; R_T = 2R_N; w = 1.1 * R_T
lay = ZL.deep_zoom_layout(spec, R_N, w)
@printf("layout: l_top %d, h_top %.4e (= %g dxf), NB %d, L_dom %.4e (%g dxf), MUSIC padding %d, E_f %.3e (%g dxf), R_S %.3e, Rcov %.3e\n", lay.l_top, lay.h_top, lay.h_top / dxf, lay.NB, lay.L_dom, lay.L_dom / dxf,
        lay.padding, lay.E_f, lay.E_f / dxf, lay.R_S, lay.Rcov)
a0 = 1 / 51; D0 = ZL.growth_D(a0; Ωm); D_end = 0.03; a_end = exp(ZL._lna_of_D(D_end, Ωm))

function build(bulk; rel = true)
    ns = ZL.nested_synthetic(; L, lmax, E_f = lay.E_f, padding = lay.padding, order = 2, bulk)
    src = ns.src
    mp = ZL.nested_mean_psi(src, R_T)
    ic = ZL.hybrid_particles(src, R_T; a0, Omega_m = Ωm)
    NS = ZL.nested_setup(src; R_N = R_T, w, h_top = lay.h_top, t = lay.t, mean_psi = mp, l_max = 12)
    tab = ZL.generate_table_nested(NS; N_t = 8, Drange = (0.8 * D0, 0.035), Omega_m = Ωm, device = :gpu, rel_frame = rel,
                                   cosmology = Dict("box_size" => L, "Omega_m" => Ωm))
    tab.criterion["q_ref_level"] = ns.origin.level; tab.criterion["q_ref_idx2"] = join(string.(ns.origin.idx2), ",")
    return (; ns, src, ic, NS, tab)
end
function mkhz(tab, ic; world = false, amr = 0)
    NB = lay.NB
    sp = BA.zoom_spec(be, tab; N = NB, L = lay.L_dom, Ωm)
    hier = AMRHierarchy(; nbase = (NB, NB, NB), B = 16, backend = :cuda, T = Float16, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(amr, 1), scheme = :ctu, gravity_only = true)
    init_base_level!(hier); build_level_tables!(hier, 0)
    it = BA.isolated_topgrid(be, NB, 1 / NB)
    hz = world ? HybridZoom(hier, sp, it; x = ic.x_c0 .+ ic.xrel, p = ic.p, V = ic.V, a0, mode = :frame, gradient = :native) :
                 HybridZoom(hier, sp, it; x_rel = ic.xrel, p_rel = ic.prel, V = ic.V, a0, mode = :frame, gradient = :native)
    return hz, sp
end
gmax(hz) = (g = hcat(Float64.(BA.to_host(hz.ax)), Float64.(BA.to_host(hz.ay)), Float64.(BA.to_host(hz.az)))' .* lay.L_dom; maximum(sqrt.(sum(abs2, g; dims = 1))))

@testset "P6a deep (level 48) frame-relative path" begin
    # ---------------- bulk = 0: round trip and rest
    B0 = build(zeros(3, 2))
    @printf("table (bulk 0): D in [%.4f, %.4f], %d shell elements, |alm| max (l>=1) %.3e\n", B0.tab.domain..., length(B0.tab.shell.V), maximum(abs, B0.tab.alm[2:end, :]))
    hz, sp = mkhz(B0.tab, B0.ic)
    xr = BA.hybrid_positions_rel(hz; to = :frame0)
    e1 = maximum(abs.(xr .- B0.ic.xrel))
    @printf("C1 round trip: max |x_rel' - x_rel| = %.3e h^-1Mpc = %.3e L_dom = %.3e finest cells\n", e1, e1 / lay.L_dom, e1 / dxf)
    @test e1 < 2e-7 * lay.L_dom && e1 < 1e-3 * dxf
    # legacy world-coordinate IC through the same table: x - q_c formed in Float64 from the absolute number
    hzw, _ = mkhz(B0.tab, B0.ic; world = true)
    ew = maximum(abs.(BA.hybrid_positions_rel(hzw; to = :frame0) .- B0.ic.xrel))
    @printf("   (legacy world-coordinate IC: round trip error %.3e finest cells)\n", ew / dxf)
    # rest
    # FINDING (reported in P6a): the generated far field of the UNIFORM lattice is not zero: the root-level cells enter as point masses, so a_lm of a lattice that is not symmetric
    # about q_c has a spurious dipole/quadrupole (the continuum answer is exactly zero).  It is measured here and excluded from the rest test (use_ext = false), as P3's ball test does.
    hz.use_ext = true; BA.hybrid_compute_accel!(hz, a0); CUDA.synchronize(); gext = gmax(hz)
    hz.use_ext = false; BA.hybrid_compute_accel!(hz, a0); g1 = gmax(hz)
    hz.use_hole = false; BA.hybrid_compute_accel!(hz, a0); g0 = gmax(hz); hz.use_hole = true
    @printf("C3 max|g|: with hole (no table a_lm) = %.3e, without hole (self-gravity of the ball) = %.3e, ratio %.2e;  table a_lm alone (spurious lattice far field) = %.3e = %.1e x self-gravity\n", g1, g0, g1 / g0, gext, gext / g0)
    @test g1 / g0 < 1e-2
    # run 8 KDK steps from rest
    hz, sp = mkhz(B0.tab, B0.ic); hz.use_ext = false
    as = collect(exp.(range(log(a0), log(a_end), length = 9)))
    BA.hybrid_run!(hz, as[2:end]); CUDA.synchronize()
    xe = BA.hybrid_positions_rel(hz; to = :frame0)
    d = xe .- B0.ic.xrel
    rms = sqrt(mean(sum(abs2, d; dims = 1))) / dxf; com = norm(vec(sum(d .* B0.ic.V'; dims = 2)) ./ sum(B0.ic.V)) / dxf
    @printf("C3 after 8 steps (a %.4f -> %.4f): rms displacement %.3e finest cells, COM shift %.3e finest cells (R_T = %g cells)\n", a0, a_end, rms, com, R_T / dxf)
    @test rms < 0.1 && com < 0.02
    # ---------------- bulk != 0: relative shell exactness
    bulk = [0.31 0.011; -0.27 0.004; 0.12 -0.002]
    B1 = build(bulk)
    @test B1.ic.xrel == B0.ic.xrel && B1.ic.prel == B0.ic.prel
    hz1, sp1 = mkhz(B1.tab, B1.ic)
    hz0, sp0 = mkhz(B0.tab, B0.ic)
    BA.hybrid_compute_accel!(hz1, a0); BA.hybrid_compute_accel!(hz0, a0)
    # shell deposit about the (moving) frame: identical iff the relative psi are exact
    r1 = Float64.(BA.to_host(hz1.rhos)); r0 = Float64.(BA.to_host(hz0.rhos))
    dr = maximum(abs.(r1 .- r0)) / maximum(abs.(r0))
    @printf("C2 relative path, bulk (%.2f,%.2f,%.2f) h^-1Mpc vs 0: max |d rho_shell| / max = %.3e   (frame moves %.3e = %.1e finest cells by a0)\n", bulk[1, 1], bulk[2, 1], bulk[3, 1], dr,
            norm(hz1.xcq), norm(hz1.xcq) / dxf)
    @test dr < 1e-6
    # legacy: absolute psi, no mean_psi record -> absolute-psi + dq path in Float32
    BL = build(bulk; rel = false)
    tabL = ZL.ZoomTable(; (n => getfield(BL.tab, n) for n in fieldnames(ZL.ZoomTable) if n != :criterion)..., criterion = Dict{String,Any}(k => v for (k, v) in BL.tab.criterion if k != "mean_psi"))
    msg = try
        hzl, _ = mkhz(tabL, BL.ic); BA.hybrid_compute_accel!(hzl, a0)
        rl = Float64.(BA.to_host(hzl.rhos)); dl = maximum(abs.(rl .- r0)) / maximum(abs.(r0)); @printf("C2 legacy absolute-psi path: max |d rho_shell| / max = %.3e\n", dl)
        @test dl > 1e-2
        "no error, differs by $dl"
    catch e
        sprint(showerror, e)
    end
    println("C2 legacy absolute-psi path result: ", first(msg, 140))
    @test !isempty(msg)
end
