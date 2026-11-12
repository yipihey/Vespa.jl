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
