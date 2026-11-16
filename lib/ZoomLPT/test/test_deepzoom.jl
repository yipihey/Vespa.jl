# P5 (ADR-0008): provider interface, relative shell storage, validity range, hybrid IC round trip, r_τ helpers.  No MUSIC, CPU, seconds.
using Test, LinearAlgebra, Statistics, DiscoDJNative
import ZoomLPT
const ZL = ZoomLPT

@testset "deepzoom (P5)" begin
    # --- fake MUSIC hierarchy (levelmin 3 → 4, analytic ψ in x), as in test_generator.jl
    L8 = 8.0; D0 = 0.1
    mk(l, n, st, shift) = begin
        nl = 2^l; dxl = L8 / nl
        ix = [mod(st[1] + i - 1 - shift[1] * 2^(l - 3), nl) for i in 1:n[1]]
        fld = Dict{Symbol,Array{Float64,3}}(:dx => [(ix[i] + 0.5) * dxl / L8 * 1e-2 * D0 for i in 1:n[1], j in 1:n[2], k in 1:n[3]],
                                            :dy => zeros(n...), :dz => zeros(n...), :delta => [0.1 * i for i in 1:n[1], j in 1:n[2], k in 1:n[3]])
        ZL.MusicLevel(l, (0, 0, 0), st, n, fld)
    end
    shift = (2, 0, 1)
    m = ZL.MusicFields(3, 4, L8, 4, shift, [mk(3, (8, 8, 8), (0, 0, 0), shift), mk(4, (8, 6, 6), (6, 6, 6), shift)])
    q_ref = [4.2, 4.0, 3.9]
    s_music = ZL.nested_sources(m, nothing; q_ref, D=D0)
    # a function provider with per-level uniform offsets V_l must reproduce the same ψ_abs = psi + bulk
    function prov(ld)
        mm = ld.level == 3 ? m.levels[1] : m.levels[2]
        ps = ZL.music_psi1(mm, L8, D0)
        V = ld.level == 3 ? [0.3, -0.2, 0.1] : [0.31, -0.2, 0.1]
        pr = copy(ps); for c in 1:3; pr[:, :, :, c] .-= V[c]; end
        @test size(ld.delta) == ld.n && ld.dx ≈ L8 / 2^ld.level && ld.first == (ld.level == 3)
        return (pr, nothing, V, zeros(3))
    end
    s_fn = ZL.nested_sources(m, nothing; q_ref, D=D0, provider=prov)
    @test s_fn.bulk[:, 1] ≈ [0.31, -0.2, 0.1]
    @test maximum(abs, (s_fn.psi[1] .+ s_fn.bulk[:, 1]) .- (s_music.psi[1] .+ s_music.bulk[:, 1])) < 1e-12
    @test s_fn.qrel == s_music.qrel && length(s_fn.delta) == length(s_fn)
    # MUSIC displacements refused beyond level 25
    m26 = ZL.MusicFields(25, 26, L8, 4, (0, 0, 0), [ZL.MusicLevel(25, (0, 0, 0), (0, 0, 0), (8, 8, 8), Dict(:delta => zeros(8, 8, 8))),
                                                   ZL.MusicLevel(26, (0, 0, 0), (8, 8, 8), (8, 8, 8), Dict(:delta => zeros(8, 8, 8)))])
    @test_throws ErrorException ZL.nested_sources(m26, nothing; q_ref, D=D0)
    err = try; ZL.nested_sources(m26, nothing; q_ref, D=D0); "" catch e; sprint(showerror, e) end
    @test occursin("only allowed for levels", err) && occursin("psi_provider", err)
    zprov(ld) = (zeros(ld.n..., 3), nothing, zeros(3), zeros(3))
    @test length(ZL.nested_sources(m26, nothing; q_ref, D=D0, provider=zprov)) > 0

    # --- r_τ helpers
    r = exp.(range(log(0.1), log(10), length=200)); y = 2.0 .* r .^ -1
    @test isapprox(ZL.crossing_radius(r, y, 0.4; rstart=0.2), 5.0; rtol=2e-3)
    qrel = randn(3, 20000); dl = fill(1.0, 20000); V = fill(0.01, 20000)
    @test all(ZL.tophat_profile(qrel, dl, V, [1.0, 2.0]) .≈ 1.0)

    # --- hybrid particles + IC round trip on the fake hierarchy
    ic = ZL.hybrid_particles(s_music, 2.0; a0=0.02, Omega_m=0.31)
    @test all(sqrt.(sum(abs2, ic.qrel; dims=1)) .< 2.0) && size(ic.xrel, 2) == length(ic.V) && sum(ic.V) > 0
    pth = joinpath(mktempdir(), "ics.h5"); ZL.write_deep_zoom_ics(pth, ic; attrs=Dict("R_T" => 2.0, "R_N" => 1.0))
    r2 = ZL.read_deep_zoom_ics(pth)
    @test r2.x ≈ ic.x_c0 .+ ic.xrel && r2.p == ic.p && r2.V == ic.V && r2.level == ic.level && r2.RN == 1.0 && r2.RT == 2.0

    # --- relative shell storage: round trip, old absolute files keep reading, shell_qrel agrees
    Np = 16; Lb = 32.0; h = Lb / Np
    pk(k) = 40.0 * (k / 0.3)^(-1.5) * exp(-(k / 3.0)^2)
    f = ZL.linear_field_from_seed(Np, Lb, pk; seed=3)
    S = ZL.ZoomSetup(ZL.linear_field(f.delta .* (0.5 / std(f.delta)); L=Lb); q_c=[16.0, 16.0, 16.0], R_N=3.0, w=4.0, order=1, l_max=8, shapes=nothing)
    tabA = ZL.generate_table(S; N_t=4, Drange=(0.05, 0.5))          # lattice generator: absolute q
    @test tabA.shell_q_frame == "absolute"
    pa = joinpath(mktempdir(), "a.h5"); ZL.write_table(pa, tabA); tA2 = ZL.read_table(pa)
    @test tA2.shell_q_frame == "absolute" && ZL.shell_qrel(tA2) ≈ ZL.shell_qrel(tabA)
    tabR = ZL.ZoomTable(; (n => getfield(tabA, n) for n in fieldnames(ZL.ZoomTable) if n != :shell_q_frame && n != :shell)..., shell=ZL.ShellData(ZL.shell_qrel(tabA), tabA.shell.V, tabA.shell.psi1, tabA.shell.psi2), shell_q_frame="relative")
    pr = joinpath(mktempdir(), "r.h5"); ZL.write_table(pr, tabR); tR2 = ZL.read_table(pr)
    @test tR2.shell_q_frame == "relative" && ZL.shell_qrel(tR2) == ZL.shell_qrel(tabA)
end

# ---------------------------------------------------------------------------------------------------------------------------------------------
# P6a (ADR-0008): MUSIC region sized by the zone-S radius, frame-relative IC/table interfaces, exact lattice origin.  CPU, no MUSIC.
# ---------------------------------------------------------------------------------------------------------------------------------------------
@testset "deepzoom P6a: layout, relative interfaces, deep hierarchy (levels to 48)" begin
    L = 100.0; lmax = 48; dxf = L / 2.0^lmax
    spec = ZL.DeepZoomSpec(; name="synthetic48", descriptor="x", target=(; centre=(39.55, 33.5, 16.31)), levelmax=lmax, deepdisp_above=100, n_amr=3, amr_footprint=false, ext_validity_check=false)
    R_N = 30 * dxf; R_T = 2R_N; w = 1.1 * R_T
    lay = ZL.deep_zoom_layout(spec, R_N, w)
    @test lay.lmax == 48 && lay.l_top == 45 && lay.h_top ≈ 8dxf && lay.NB % 16 == 0 && lay.NB * lay.h_top ≥ 2.4 * lay.Rcov * (1 - 1e-12)
    @test lay.G[lay.l_top-spec.levelmin+1] ≥ lay.Rcov && lay.padding ≥ 8
    # the layout's guaranteed half-extents hold for MUSIC's integer rule (emulated on a Int128 lattice, finest patch ~ (2·38)³ cells)
    ns = ZL.nested_synthetic(; L, lmax, E_f=lay.E_f, padding=lay.padding, order=2, bulk=[0.31 0.01; -0.27 0.0; 0.12 0.0])
    src = ns.src
    @test length(src) < 6_000_000 && ZL.nested_check_tiling(src) < 1e-13
    for l in spec.levelmin+1:lmax
        st = ns.starts[l]; n = ns.sizes[l]; dxl = L / 2.0^l
        cl = [Float64(ns.origin.idx2[a]) / 2.0^(lmax - l + 1) for a in 1:3]            # q_ref in level-l cells (exact: idx2 < 2^53)
        half = minimum(min(cl[a] - Float64(st[a]), Float64(st[a] + n[a]) - cl[a]) for a in 1:3) * dxl
        @test half ≥ lay.G[l-spec.levelmin+1] * (1 - 1e-9)            # the patch really contains the guaranteed extent
    end
    # nested_setup (zone S covered by cells with dx ≤ h_top) does not throw; a smaller padding is NOT enough once the margin is gone
    mp = ZL.nested_mean_psi(src, R_T)
    NS = ZL.nested_setup(src; R_N=R_T, w, h_top=lay.h_top, t=lay.t, mean_psi=mp, l_max=8)
    @test NS.info.n_S > 100 && sum(NS.info.per_level_S[1:lay.l_top-spec.levelmin]) == 0     # no coarse cell in zone S
    # qrel exact to the cell fraction at level 48 (the Float64 q_ref has 0.02-cell resolution there; the lattice origin has none)
    fin = findall(src.li .== length(src.levels))
    kk = src.qrel[:, fin] ./ dxf .- 0.5
    @test maximum(abs.(kk .- round.(kk))) < 1e-6                 # q_ref sits on a cell corner (idx2 even): exactly half-integers in cells

    # --- hybrid particles: frame-relative xrel/prel are formed from the stored local ψ only; the bulk never enters
    a0 = 1 / 51; Ωm = 0.3099
    zero_loc = (l, st, n, o) -> [zeros(n[1], n[2], n[3], 3) for _ in 1:o]
    ns4 = ZL.nested_synthetic(; L, lmax, E_f=lay.E_f, padding=lay.padding, order=2, bulk=[5.0 0.1; -3.0 0.2; 2.0 -0.3], psi_local=zero_loc)
    ns5 = ZL.nested_synthetic(; L, lmax, E_f=lay.E_f, padding=lay.padding, order=2, bulk=zeros(3, 2), psi_local=zero_loc)
    ic4a = ZL.hybrid_particles(ns4.src, R_T; a0, Omega_m=Ωm); ic5 = ZL.hybrid_particles(ns5.src, R_T; a0, Omega_m=Ωm)
    @test size(ic4a.xrel, 2) == length(ic4a.V) > 1000 && maximum(abs.(ic4a.xrel)) < 2 * R_T
    @test ic4a.xrel == ic5.xrel && ic4a.prel == ic5.prel && ic4a.xrel == ic5.qrel      # zero local ψ: the lattice is at rest in the frame, whatever the bulk (Zel'dovich bulk flow)
    @test maximum(abs.(ic5.prel)) == 0.0 && norm(ic4a.x_c0_rel) > 1e-3 && ic4a.p ≈ ic4a.p_f0 .+ ic4a.prel
    # with local ψ the relative position is qrel + Σ D0ⁿ (ψ_n − mean): a bulk-shifted copy of the same local field gives bit-identical xrel
    rl = Dict{Tuple,Any}()
    psi_loc = (l, st, n, o) -> get!(rl, (l, o)) do; [1e-12 .* randn(n[1], n[2], n[3], 3) for _ in 1:o]; end
    ns6 = ZL.nested_synthetic(; L, lmax, E_f=lay.E_f, padding=lay.padding, order=2, bulk=zeros(3, 2), psi_local=psi_loc)
    ns7 = ZL.nested_synthetic(; L, lmax, E_f=lay.E_f, padding=lay.padding, order=2, bulk=[0.31 0.01; -0.27 0.0; 0.12 0.0], psi_local=psi_loc)
    ic6 = ZL.hybrid_particles(ns6.src, R_T; a0, Omega_m=Ωm); ic7 = ZL.hybrid_particles(ns7.src, R_T; a0, Omega_m=Ωm)
    @test ic6.xrel == ic7.xrel && ic6.prel == ic7.prel && maximum(abs.(ic6.xrel .- ic6.qrel)) > 0
    # absolute-coordinate route for contrast: x_abs = q_ref + xrel + x_c0_rel in Float64 loses the sub-cell at level 48 (ulp(40) = 0.02 cell)
    xabs = ic7.q_ref .+ (ic7.xrel .+ ic7.x_c0_rel)
    err_abs = maximum(abs.((xabs .- ic7.q_ref .- ic7.x_c0_rel) .- ic7.xrel)) / dxf
    @info "absolute Float64 round trip error at level 48 (cells)" err_abs
    @test err_abs > 1e-3
    # IC file round trip (exact), old files keep reading
    pth = joinpath(mktempdir(), "ics48.h5"); ZL.write_deep_zoom_ics(pth, ic7; attrs=Dict("R_T" => R_T, "R_N" => R_N), origin=ns7.origin)
    r = ZL.read_deep_zoom_ics(pth)
    @test r.xrel == ic7.xrel && r.prel == ic7.prel && r.x_c0_rel == ic7.x_c0_rel && r.origin.idx2 == ns7.origin.idx2 && r.origin.level == 48
    # lattice_absolute_position against BigFloat
    o = (; level=48, idx2=(Int128(2)^60 + 12345, Int128(7), Int128(2)^90 + 1), boxlength=100.0)
    rel = (1.234e-11, -3.3e-12, 2.0e-13)
    ap = ZL.lattice_absolute_position(o, rel)
    for a in 1:3
        ref = BigFloat(o.idx2[a]) / 2 + BigFloat(rel[a]) / (BigFloat(100.0) / BigFloat(2)^48)
        got = BigFloat(ap.cell[a]) + BigFloat(ap.frac[a])
        @test abs(got - ref) < 1e-6
    end
end

@testset "deepzoom P6a: relative table frame (schema + shell_psi_rel)" begin
    L = 100.0; lmax = 20; dxf = L / 2.0^lmax; R_N = 50dxf; R_T = 2R_N
    sp = ZL.DeepZoomSpec(; name="s", descriptor="x", target=(; centre=(39.55, 33.5, 16.31)), levelmax=lmax, n_amr=3, amr_footprint=false, ext_validity_check=false)
    lay = ZL.deep_zoom_layout(sp, R_N, R_T)
    ns = ZL.nested_synthetic(; L, lmax, levelmin=7, E_f=lay.E_f, padding=lay.padding, order=2, bulk=[0.4 0.03; -0.2 0.0; 0.1 0.0],
                             psi_local=(l, st, n, o) -> [1e-6 .* sin.(0.1 .* (1:n[1])) .* ones(1, n[2], n[3], 3) for _ in 1:o])
    src = ns.src
    mp = ZL.nested_mean_psi(src, R_T)
    NS = ZL.nested_setup(src; R_N=R_T, w=R_T, h_top=lay.h_top, t=lay.t, mean_psi=mp, l_max=6, R_out=0.3L, t_out=0.05L)
    kw = (; N_t=4, Drange=(0.03, 0.05), Omega_m=0.31, device=:cpu, mesh=24)
    tA = ZL.generate_table_nested(NS; kw..., rel_frame=false)
    tR = ZL.generate_table_nested(NS; kw..., rel_frame=true)
    @test tA.x_c_frame == "absolute" && tR.x_c_frame == "relative" && tR.shell_psi_frame == "relative"
    @test maximum(abs, ZL.table_xc_rel(tA) .- tR.x_c) < 1e-12 && maximum(abs, ZL.table_xc_abs(tR) .- tA.x_c) < 1e-12
    pA = ZL.shell_psi_rel(tA); pR = ZL.shell_psi_rel(tR)
    @test maximum(abs, pA[1] .- pR[1]) < 1e-12 && maximum(abs, pA[2] .- pR[2]) < 1e-12 && maximum(abs, pR[1]) < 1e-4       # stored relative ψ has the local magnitude
    f = joinpath(mktempdir(), "t.h5"); ZL.write_table(f, tR); t2 = ZL.read_table(f)
    @test t2.x_c_frame == "relative" && t2.shell_psi_frame == "relative" && t2.x_c == tR.x_c && t2.shell.psi1 == tR.shell.psi1
    fa = joinpath(mktempdir(), "a.h5"); ZL.write_table(fa, tA); ta2 = ZL.read_table(fa)
    @test ta2.x_c_frame == "absolute" && ta2.shell_psi_frame == "absolute"            # attrs absent in old-format files
    D = 0.04
    @test ZL.table_eval(tR, D)[2] ≈ ZL.table_eval(tA, D)[2] atol = 1e-12                # table_eval keeps returning the ABSOLUTE x_c
end

@testset "deepzoom P6b: P1d production rules and the lattice-subtracted table" begin
    # --- P1d rules: root >= 128^3, pad >= 16, used radius <= 0.7 of the inscribed spheres (errors carry the numbers)
    L = 100.0; lmax = 30; dxf = L / 2.0^lmax; R_N = 40dxf; R_T = 2R_N
    sp = ZL.DeepZoomSpec(; name="s", descriptor="x", target=(; centre=(39.55, 33.5, 16.31)), levelmax=lmax, n_amr=10, amr_footprint=false, ext_validity_check=false)
    @test ZL.is_deep(sp, 30) && !ZL.is_deep(sp, 20)
    lay = ZL.deep_zoom_layout(sp, R_N, 1.1R_T)
    rc = ZL.deep_rules_check(sp, lmax; padding=lay.padding, G=lay.G, l_top=lay.l_top, Rcov=lay.Rcov, R_T=lay.R_T)
    @test rc.ok && lay.padding >= 16 && rc.r_top <= 0.7 + 1e-12 && rc.r_in <= 0.7 + 1e-12
    bad = ZL.deep_rules_check(sp, lmax; padding=8, G=lay.G, l_top=lay.l_top, Rcov=lay.Rcov, R_T=lay.R_T, throw_on_fail=false)
    @test !bad.ok && any(occursin("padding 8 < margin pad 16", m) for m in bad.msgs)
    G2 = copy(lay.G); G2[lay.l_top-sp.levelmin+1] = 1.1 * lay.Rcov
    err = try; ZL.deep_rules_check(sp, lmax; padding=lay.padding, G=G2, l_top=lay.l_top, Rcov=lay.Rcov, R_T=lay.R_T); ""; catch e; sprint(showerror, e); end
    @test occursin("P1d production rules violated", err) && occursin("finest outside level $(lay.l_top)", err) && occursin("> 0.7", err)
    sp6 = ZL.DeepZoomSpec(; name="s", descriptor="x", target=(; centre=(1.0, 1.0, 1.0)), levelmin=6, levelmax=lmax, n_amr=3, amr_footprint=false, ext_validity_check=false)
    err6 = try; ZL.deep_zoom_layout(sp6, R_N, R_T); ""; catch e; sprint(showerror, e); end
    @test occursin("root level", err6) && occursin("levelmin = 6", err6)
    # shallow hierarchies keep the old rule (no pad 16 / 0.7)
    sps = ZL.DeepZoomSpec(; name="s", descriptor="x", target=(; centre=(1.0, 1.0, 1.0)), levelmax=18, n_amr=3, amr_footprint=false, ext_validity_check=false)
    @test ZL.deep_zoom_layout(sps, 100 * L / 2.0^18, 300 * L / 2.0^18).padding >= 8
    # --- lattice subtraction (CPU Float64: the unperturbed reference is the same arithmetic => exactly zero for the uniform lattice)
    lm = 20; dxl = L / 2.0^lm; RN = 50dxl; RT = 2RN
    spl = ZL.DeepZoomSpec(; name="s", descriptor="x", target=(; centre=(39.55, 33.5, 16.31)), levelmax=lm, n_amr=3, amr_footprint=false, ext_validity_check=false)
    layl = ZL.deep_zoom_layout(spl, RN, RT)
    ns = ZL.nested_synthetic(; L, lmax=lm, levelmin=7, E_f=layl.E_f, padding=layl.padding, order=2, bulk=[0.4 0.03; -0.2 0.0; 0.1 0.0])
    NS = ZL.nested_setup(ns.src; R_N=RT, w=RT, h_top=layl.h_top, t=layl.t, mean_psi=ZL.nested_mean_psi(ns.src, RT), l_max=6, R_out=0.3L, t_out=0.05L)
    kw = (; N_t=3, Drange=(0.03, 0.05), Omega_m=0.31, device=:cpu, mesh=24, rel_frame=true)
    tr = ZL.generate_table_nested(NS; kw..., lattice_subtract=false)
    ts = ZL.generate_table_nested(NS; kw...)
    @test tr.alm_lattice === nothing && ts.alm_lattice !== nothing && size(ts.alm_lattice) == size(ts.alm)
    @test maximum(abs, ts.alm) <= 1e-12 * maximum(abs, ts.alm_lattice)                  # zero perturbation gives zero outside force
    @test ts.alm .+ ts.alm_lattice ≈ tr.alm                                              # the raw far field is recoverable
    @test maximum(abs, tr.alm[2:4, :]) > 0
    pth = joinpath(mktempdir(), "lat.h5"); ZL.write_table(pth, ts); t2 = ZL.read_table(pth)
    @test t2.alm_lattice == ts.alm_lattice && t2.alm == ts.alm
    pth0 = joinpath(mktempdir(), "nolat.h5"); ZL.write_table(pth0, tr); @test ZL.read_table(pth0).alm_lattice === nothing
end

@testset "deepzoom P9: many_level_layout, tier_softening, merged_lattice_tiling" begin
    ZL = ZoomLPT
    # P16 regression: the finest tier's r_out = R_f equals used_frac*G[end] analytically; rounding must not make the padding loop run away (P15, R_f = 59.0786 kpc/h)
    let nbad = 0
        for Rf in range(0.04, 0.07; length=400), lev in (25, 26)
            try; ZL.many_level_layout(; R_f=Rf, R_T=0.3484124850285937, dx_f=16384.0 / 2.0^lev, L=16384.0, R_L=0.01262, levelmin=9, w_factor=0.64, n_tiers=lev == 25 ? 5 : 6); catch e; occursin("half the box", sprint(showerror, e)) && (nbad += 1); end
        end
        @test nbad == 0
        @test ZL.many_level_layout(; R_f=0.0590786, R_T=0.3484124850285937, dx_f=16384.0 / 2.0^25, L=16384.0, R_L=0.01262, levelmin=9, w_factor=0.64, n_tiers=5).padding < 200
    end
    # doubling tiers: R_T/R_f = 16 -> 5 tiers, constant particles per tier (7/8 of the fine count) for the exact-doubling case
    lay = ZL.many_level_layout(; R_f=1.0, R_T=16.0, dx_f=1.0 / 32, L=100.0, mode=:geometric, growth=2.0)
    @test lay.J == 5 && lay.lmax == 12 && isapprox(lay.growth, 2.0; rtol=1e-12)
    @test all(t -> isapprox(t.d, (1 / 4096 * 100) * 2.0^t.j; rtol=1e-12), lay.tiers)
    @test all(t -> isapprox(t.n_part, lay.tiers[2].n_part; rtol=1e-12), lay.tiers[2:end])
    @test isapprox(lay.tiers[1].n_part / lay.tiers[2].n_part, 8 / 7; rtol=1e-12)
    @test lay.tiers[end].r_out == 16.0 && lay.saving > 50
    @test [t.level for t in lay.tiers] == collect(12:-1:8)
    @test all(t -> t.used <= 0.7 + 1e-12, lay.tiers) && lay.padding >= 16
    @test all(t -> isapprox(t.eps / t.d, 1 / 2.38; rtol=1e-12), lay.tiers)
    # equal-count mode: every tier holds the fine count and the last one is clipped at R_T
    le = ZL.many_level_layout(; R_f=1.0, R_T=15.0, dx_f=1.0 / 32, L=100.0, mode=:equal_count)
    @test all(t -> isapprox(t.n_part, le.tiers[1].n_part; rtol=1e-9), le.tiers[1:end-1]) && le.tiers[end].r_out == 15.0 && le.tiers[end].n_part <= le.tiers[1].n_part * (1 + 1e-9)
    @test_throws ErrorException ZL.many_level_layout(; R_f=1.0, R_T=1e5, dx_f=1.0 / 32, L=100.0, levelmin=7)   # too many tiers for the root
    @test ZL.tier_of_radius(0.5, [1.0, 2.0]) == 1 && ZL.tier_of_radius(1.0, [1.0, 2.0]) == 2 && ZL.tier_of_radius(2.5, [1.0, 2.0]) == 3
    # exact tiling of a small periodic lattice
    N = 64; h = 1.0; qc = (32.3, 31.9, 32.4)
    sf(i, j, k) = sqrt((i + 0.5 - qc[1])^2 + (j + 0.5 - qc[2])^2 + (k + 0.5 - qc[3])^2)
    cf(x, y, z) = sqrt((x - qc[1])^2 + (y - qc[2])^2 + (z - qc[3])^2)
    for (sizes, rin) in (([1, 4], [4.0]), ([1, 2, 4, 8], [4.0, 8.0, 12.0]))
        bl = ZL.merged_lattice_tiling(N, h, sf, cf, sizes, rin, 4.0, 30.0)
        cover = zeros(Int, N, N, N)
        for (b, I0, J0, K0) in bl, k in 0:b-1, j in 0:b-1, i in 0:b-1; cover[I0+i+1, J0+j+1, K0+k+1] += 1; end
        want = [sf(i, j, k) < 30.0 ? 1 : 0 for i in 0:N-1, j in 0:N-1, k in 0:N-1]
        @test cover == want
        @test all(((b, I0, J0, K0),) -> b == 1 || all(sf(I0 + i, J0 + j, K0 + k) >= 4.0 for i in 0:b-1, j in 0:b-1, k in 0:b-1), bl)   # fine never merged
        @test length(bl) < 0.6 * count(>(0), want)
        @test maximum(b[1] for b in bl) == sizes[end]
    end
end


@testset "deepzoom P9c: Φ_ext validity is a hard layout rule" begin
    ZL = ZoomLPT
    # T4-like: R_f = 18 h, R_T = 29.4 h, 4 tiers -> h_top = 8 h, R_S = 48 h < 14 h_top: refused with the numbers
    h = 1 / 512
    err = try; ZL.many_level_layout(; R_f=18h, R_T=29.4h, dx_f=h, L=1.0, n_tiers=4, levelmin=3, deep_pad=1); ""; catch e; sprint(showerror, e); end
    @test occursin("validity radius of Φ_ext", err) && occursin("13.9", err)
    # the override (debugging) skips the rule
    err2 = try; ZL.many_level_layout(; R_f=18h, R_T=29.4h, dx_f=h, L=1.0, n_tiers=4, levelmin=3, deep_pad=1, check_ext=false); ""; catch e; sprint(showerror, e); end
    @test !occursin("Φ_ext", err2)
    # microhalo-like: 60 cells in R_f, 5 doubling tiers: h_top = 16 d_0, R_S = 98 h_top: passes; NB >= 64
    d0 = 1024.0 / 2.0^34
    v = ZL.many_level_layout(; R_f=60d0, R_T=960d0, dx_f=d0, L=1024.0, levelmin=8)
    @test v.J == 5 && v.NB >= 64 && v.R_union_min < v.R_valid
    @test_throws ErrorException ZL.ext_validity_check(; h_top=1.0, R_S=15.0, t=4.0, n_amr=3)
    @test ZL.ext_validity_check(; h_top=1.0, R_S=40.0, t=4.0, n_amr=3).ok
    @test ZL.ext_validity_check(; h_top=1.0, R_S=5.0, t=4.0, n_amr=0).ok          # no refinement: no rule
end

@testset "deepzoom P10c: tier-shell width rule (2B+1 finest cells) is a hard layout error" begin
    ZL = ZoomLPT
    h = 1 / 1024
    # T005 of P10: R_f = 81, R_T = 120.7 cells, 3 tiers -> shells 17.9 and 21.8 cells >= 17 (B = 8): passes
    r = ZL.tier_radii(; R_f=81h, R_T=120.7h, dx_f=h, n_tiers=3)
    @test ZL.tier_shell_check(; r_out=r, dx_f=h, B=8).ok
    # B = 16 needs 33 cells: refused with the numbers
    err = try; ZL.tier_shell_check(; r_out=r, dx_f=h, B=16); ""; catch e; sprint(showerror, e); end
    @test occursin("17.9", err) && occursin("33", err)
    # the layout enforces it by default and check_tiles = false overrides
    kw = (; R_f=18h, R_T=29.4h, dx_f=h, L=1.0, n_tiers=3, levelmin=3, deep_pad=1, check_ext=false)
    errl = try; ZL.many_level_layout(; kw...); ""; catch e; sprint(showerror, e); end
    @test occursin("tier shell", errl)
    @test !occursin("tier shell", (try; ZL.many_level_layout(; kw..., check_tiles=false); ""; catch e; sprint(showerror, e); end))
end

@testset "deepzoom P10d: coarsest-tile / refined-union rule against the Phi_ext validity radius (hard error)" begin
    ZL = ZoomLPT
    h = 1 / 1024
    # P10 B': R_f = 81, R_S = 311.6, t = 4 h_top.  h_top = 4, B = 8: union 145 <= 311.6 - 8 - 8 : passes
    @test ZL.coarse_tile_check(; R_f=81h, h_top=4h, B=8, R_S=311.6h, t=16h).ok
    # h_top = 16, B = 8: union 337 cells > 311.6 - 32 - 32 = 247.6 (observed 332 cells in BlockAMR): refused with the numbers
    err = try; ZL.coarse_tile_check(; R_f=81h, h_top=16h, B=8, R_S=311.6h, t=64h); ""; catch e; sprint(showerror, e); end
    @test occursin("exceeds the Φ_ext validity", err) && occursin("coarsest tile", err)
    # B = 6 (also refused, observed 339 cells)
    @test_throws ErrorException ZL.coarse_tile_check(; R_f=81h, h_top=16h, B=6, R_S=311.6h, t=64h)
    # microhalo-like 5-tier layout still passes (R_f = 60 d0, h_top = 16 d0, R_S = 98 h_top)
    d0 = 1024.0 / 2.0^34
    @test ZL.coarse_tile_check(; R_f=60d0, h_top=16d0, B=8, R_S=1.64 * 960d0, t=64d0).ok
end
