# WP-E tests: frame algebra, zoom driver (oracle at N_p = 32, plumbing for LPT mode), far_coeffs_periodic.
# Full T1a measurement: scripts/t1/t1a.jl (N_p = 64) -> reports/zoomlpt/T1a.md.  ZOOMLPT_ZOOM_REPORT=1 prints numbers.
using Test, Random, Statistics, LinearAlgebra, Printf, FFTW
import ZoomLPT
const ZL = ZoomLPT
const _ZREPORT = get(ENV, "ZOOMLPT_ZOOM_REPORT", "0") == "1"
_zsay(args...) = _ZREPORT && println(args...)
include(joinpath(@__DIR__, "..", "scripts", "t1", "t1a_lib.jl"))

@testset "Zoom (WP-E)" begin

@testset "frame algebra" begin
    Ωm = 0.31
    # growth identity  d/da[a³E D′] = (3/2)Ωm D/(a²E)
    for a in (0.05, 0.3, 0.8)
        da = 1e-4 * a
        F(x) = x^3 * ZL.pm_E(x, Ωm) * ZL.growth_dDda(x; Ωm)
        lhs = (F(a + da) - F(a - da)) / (2da)
        rhs = 1.5 * Ωm * ZL.growth_D(a; Ωm) / (a^2 * ZL.pm_E(a, Ωm))
        @test lhs ≈ rhs rtol = 2e-5
    end
    # frame force vs numerical d p_f/da for x_c(D) = c0 + c1 D + c2 D²
    c1 = [0.3, -0.2, 0.1]; c2 = [0.05, 0.02, -0.04]
    pf(a) = (D = ZL.growth_D(a; Ωm); ZL.frame_momentum(a, Ωm, c1 .+ 2D .* c2, ZL.growth_dDda(a; Ωm)))
    gf(a) = (D = ZL.growth_D(a; Ωm); ZL.frame_force(a, Ωm, D, ZL.growth_dDda(a; Ωm), c1 .+ 2D .* c2, 2 .* c2))
    for a in (0.1, 0.5)
        da = 1e-4 * a
        dpda = (pf(a + da) - pf(a - da)) / (2da)
        @test dpda ≈ -1.5 * Ωm .* gf(a) ./ (a^2 * ZL.pm_E(a, Ωm)) rtol = 1e-4
    end
    # Zel'dovich frame: g_frame = −Dψ̄
    a = 0.4; D = ZL.growth_D(a; Ωm)
    @test ZL.frame_force(a, Ωm, D, ZL.growth_dDda(a; Ωm), c1, zeros(3)) ≈ -D .* c1
end

@testset "far_coeffs_periodic" begin
    # uniform F lattice + tapered hole: no far field; an extra heavy mass gives its (periodic) field
    Np = 32; h = 1.0; L = Np * h; xc = fill(L / 2, 3)
    q, _ = gaussian_psi(Np, h, 1e-9, 1)
    R_S = 0.37L; tS = 2h
    r = [norm(ZL._zl_minimg.(q[:, j] .- xc, L)) for j in axes(q, 2)]
    W = [ZL.taper_weight(rj; R = R_S, t = tS) for rj in r]
    w = h^3 .* (1 .- W)
    kw = (L = L, N_mesh = Np, R_out = 0.5L, t_out = 2h, lmax = 8, R_S = R_S, t_S = tS, R_proj = 0.22L)
    a0 = ZL.far_coeffs_periodic(q, w, xc; kw...)
    xm = xc .+ [0.0, 0.0, 0.34L]; m = 3.0
    a1 = ZL.far_coeffs_periodic(hcat(q, xm), vcat(w, m), xc; kw...)
    Rp = 0.22L
    amp0 = [norm(a0[l^2+1:(l+1)^2]) * Rp^l for l in 0:8]
    dmass = ZL.interior_coeffs(reshape(xm .- xc, 3, 1), [m]; lmax = 8)
    amp1 = [norm((a1.-a0)[l^2+1:(l+1)^2]) * Rp^l for l in 0:8]
    ref = [norm(dmass[l^2+1:(l+1)^2]) * Rp^l for l in 0:8]
    _zsay("far_coeffs_periodic: |a_l|R^l uniform lattice ", round.(amp0[2:6]; sigdigits = 2), " ; mass field ", round.(amp1[2:6]; sigdigits = 2), " vs free-space ", round.(ref[2:6]; sigdigits = 2))
    # uniform complement ⇒ no spurious far field, EXCEPT the cubic l = 4 (and 6, 8) periodic *images* of the compact inner set
    # (neutral but R_out = L/2 touches its images), which far_coeffs_periodic does not contain by design (documented).
    @test maximum(amp0[[2, 3, 4, 6, 7, 8, 9]]) < 0.05 * ref[2]
    @test 0.1 * ref[5] < amp0[5] < 3 * ref[5]
    for l in 2:5
        @test amp1[l+1] ≈ ref[l+1] rtol = 0.2             # periodic correction ~ (d/L)^3
    end
end

@testset "zoom oracle, N_p = 32 (small gap config)" begin
    Np = 32; h = 1.0; L = Np * h; Ωm = 0.31
    kwcfg = (Np = Np, nsteps = 80, RN_frac = 0.15, w_frac = 0.25, taper_mult = 2.0, lmax = 24, verbose = false)
    r = t1a(; kwcfg...)
    e0 = r.out[1][2]; e1 = r.out[end][2]
    rs = t1a(; kwcfg..., kernel = :sampled, do_run = false, nsteps = 80)
    es = zoom_errors(rs.zr, rs.rec, rs.idxN, 1)
    _zsay(@sprintf("oracle N_p=32: start Δg %.2e (sampled kernel %.2e) ; end Δx %.2e (rms %.2e) Δg %.2e ; rmsΨ_end %.3e", e0.g, es.g, e1.dx, e1.dx_rms, e1.g, e1.rmsPsi))
    @test e0.dx == 0
    @test e0.g < 3e-3
    @test es.g > 5 * e0.g                                   # kernel matching matters
    @test e1.dx < 1e-3
    @test e1.g < 6e-4
    # output in the parent frame is wrapped and mesh-sizing errors are explicit
    xo = ZL.positions(r.zr)
    @test all(0 .<= xo .< L)
    # parent-coordinate integration (default) vs the fictitious-frame mode: both reproduce the parent; Δx of the parent mode
    # does not depend on the number of steps (no analytic-frame vs leapfrog mismatch)
    rf = t1a(; kwcfg..., zkw = (frame_mode = :frame,))
    ef = rf.out[end][2]
    _zsay(@sprintf("frame mode: end Δx %.2e Δg %.2e ; parent mode: end Δx %.2e Δg %.2e", ef.dx, ef.g, e1.dx, e1.g))
    @test ef.dx < 3e-3 && ef.g < 2e-3
    @test e1.dx <= ef.dx
    @test_throws ErrorException begin
        z = t1a(; kwcfg..., Nz = 24, nsteps = 2, do_run = true)
    end
end

@testset "LPT-mode plumbing (S elements from the table = oracle S at a_start)" begin
    Np = 32; h = 1.0; L = Np * h; Ωm = 0.31; a0 = 0.02
    kwcfg = (Np = Np, nsteps = 4, RN_frac = 0.15, w_frac = 0.25, taper_mult = 2.0, lmax = 8, verbose = false, do_run = false)
    ro = t1a(; kwcfg...)
    rec = ro.rec; q = rec.q; idxN = ro.idxN; zr_o = ro.zr
    ψ = (rec.X[1] .- q) ./ ZL.growth_at(zr_o.growth, a0)[1]               # recover ψ (exact Zel'dovich at a_start)
    R_N = 0.15L; R_S = R_N + 0.25L; tt = 2h; q_c = fill(L / 2, 3)
    s = [norm(ZL._zl_minimg.(q[:, j] .- q_c, L)) for j in axes(q, 2)]
    ish = findall(j -> s[j] >= R_N && ZL.taper_weight(s[j]; R = R_S, t = tt) > 0, eachindex(s))
    base = ro.zr.table
    tab = ZL.ZoomTable(; cosmology = base.cosmology, provenance = Dict{String,Any}(), q_c = q_c, R_N = R_N, R_S = R_S,
        filter_n = 0.0, filter_kc = 0.0, lpt_order = 1, D = base.D, lna = base.lna, x_c = base.x_c, dx_c_dD = base.dx_c_dD,
        frame_accel = base.frame_accel, alm = zeros(81, length(base.D)), l_max = 8, R_valid = base.R_valid,
        shell = ZL.ShellData(q[:, ish], rec.V[ish], ψ[:, ish], zeros(3, length(ish))))
    gm = zr_o.growth; D0, dD0 = ZL.growth_at(gm, a0)
    x0 = rec.X[1][:, idxN]; p0 = a0^3 * ZL.pm_E(a0, Ωm) * dD0 .* ψ[:, idxN]
    zl = ZL.ZoomRun(tab, (x = x0, p = p0, V = rec.V[idxN], a = a0); mesh = (N = zr_o.sim.N[1], h = h), Ωm, mode = :lpt, box = L, taper_t = tt)
    ZL.compute_accel!(zl.sim, a0)
    @test zl.xS ≈ zr_o.xS rtol = 1e-12 atol = 1e-12
    @test zl.VS ≈ zr_o.VS
    @test zl.sim.origin == zr_o.sim.origin
    # swap options: LPT S + oracle far field has the oracle's coefficients; far_on_mesh leaves the force unchanged to ~1e-3
    zs2 = ZL.ZoomRun(tab, (x = x0, p = p0, V = rec.V[idxN], a = a0); mesh = (N = zr_o.sim.N[1], h = h), Ωm, mode = :lpt, box = L,
                     taper_t = tt, oracle_source = rec, far_source = :oracle, far_method = :mesh, lmax_far = 8)
    ZL.compute_accel!(zs2.sim, a0); ZL.compute_accel!(zr_o.sim, a0)
    @test zs2.alm ≈ zr_o.alm rtol = 1e-10 atol = 1e-14
    zm = ZL.ZoomRun(ro.zr.table, (x = x0, p = p0, V = rec.V[idxN], a = a0); mesh = (N = zr_o.sim.N[1], h = h), Ωm, mode = :oracle,
                    oracle_source = rec, taper_t = tt, box = L, lmax_far = 8, far_on_mesh = true)
    ZL.compute_accel!(zm.sim, a0)
    gm_ = ZL.accel_physical(zm); go_ = ZL.accel_physical(zr_o)
    @test norm(gm_ .- go_) < 2e-3 * norm(go_)
    # with a zero far table the LPT zoom differs from the oracle only by the far field: finite, same order as g
    ZL.compute_accel!(zr_o.sim, a0)
    gl = ZL.accel_physical(zl); go = ZL.accel_physical(zr_o)
    gp = rec.G[1][:, idxN]
    @test norm(go .- gp) < 0.05 * norm(gp)
    @test all(isfinite, gl)
    ZL.run!(zl, [0.03]); @test all(isfinite, ZL.positions(zl))
end

end # Zoom
