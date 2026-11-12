# test_generator.jl — WP-D: table generator (ADR-0007).  N_p = 32, a few tens of seconds.
using Test, Random, LinearAlgebra, Statistics, FFTW, SpecialFunctions, DiscoDJNative
import ZoomLPT
const ZL = ZoomLPT

# Ewald reference (independent of the generator's multipole/mesh machinery): reduced potential gradient g=-∇Φ of neutral point charges Q at X (periodic box L)
function ewald_accel(Xe::Matrix{Float64}, Q::Vector{Float64}, P::Matrix{Float64}, L::Float64; αL=5.0, nmax=8)
    α = αL / L
    # k-space
    ks = Vector{NTuple{3,Float64}}(); 
    for a in -nmax:nmax, b in -nmax:nmax, c in -nmax:nmax
        (a,b,c)==(0,0,0) && continue
        a*a+b*b+c*c > nmax^2 && continue
        push!(ks,(2π*a/L,2π*b/L,2π*c/L))
    end
    nk=length(ks)
    # structure factor S(k)=Σ Q e^{-ik x}
    S = zeros(ComplexF64,nk)
    Threads.@threads for ik in 1:nk
        k=ks[ik]; s=0.0im
        for e in axes(Xe,2)
            s += Q[e]*cis(-(k[1]*Xe[1,e]+k[2]*Xe[2,e]+k[3]*Xe[3,e]))
        end
        S[ik]=s
    end
    g=zeros(3,size(P,2))
    # Φ = -(1/4π) Σ Q [ Σ_n erfc(αr)/r + (4π/L³) Σ_k e^{-k²/4α²}/k² cos(k·r) ]
    # g = -∇Φ = (1/4π) Σ Q ∇[...]
    Threads.@threads for ip in axes(P,2)
        gx=zeros(3)
        # k-space: ∇ cos(k·r) summed -> Re[ i k * conj? ]: Σ_j Q_j cos(k·(x-xj)) = Re[e^{ik x} S(k)]
        for ik in 1:nk
            k=ks[ik]; k2=k[1]^2+k[2]^2+k[3]^2
            w=exp(-k2/(4α^2))/k2*4π/L^3
            ph=cis(k[1]*P[1,ip]+k[2]*P[2,ip]+k[3]*P[3,ip])*S[ik]
            # ∇ Re[ph] = Re[i k ph] = -k Im[ph]
            for c in 1:3; gx[c]+= -w*k[c]*imag(ph); end
        end
        # real space
        for e in axes(Xe,2)
            d=(P[1,ip]-Xe[1,e],P[2,ip]-Xe[2,e],P[3,ip]-Xe[3,e])
            d=(d[1]-L*round(d[1]/L),d[2]-L*round(d[2]/L),d[3]-L*round(d[3]/L))
            for n1 in -1:1, n2 in -1:1, n3 in -1:1
                r1=d[1]+n1*L; r2=d[2]+n2*L; r3=d[3]+n3*L
                r=sqrt(r1^2+r2^2+r3^2); r<1e-12 && continue
                # d/dr [erfc(αr)/r] = -erfc(αr)/r² - 2α/√π e^{-α²r²}/r
                dd = -erfc(α*r)/r^2 - 2α/sqrt(π)*exp(-α^2*r^2)/r
                f=Q[e]*dd/r
                gx[1]+=f*r1; gx[2]+=f*r2; gx[3]+=f*r3
            end
        end
        g[:,ip]=gx./(4π)
    end
    return g
end


const GEN_REPORT = get(ENV, "ZOOMLPT_GEN_REPORT", "0") == "1"

@testset "generator" begin
    Np = 32; L = 64.0; h = L / Np
    pk(k) = 40.0 * (k / 0.3)^(-1.5) * exp(-(k / 3.0)^2)
    f0 = ZL.linear_field_from_seed(Np, L, pk; seed=3)
    f = ZL.linear_field(f0.delta .* (0.6 / std(f0.delta)); L)
    q_c = [32.0, 32.0, 32.0]

    @testset "shapes: divergence, 2LPT convention, filter" begin
        # brick-wall band-limited field (|k| < k_Nyq/3) so the spectral products are alias-free
        fb = ZL.linear_field(ZL.supergauss_filter(f.delta; L, k_c=π * Np / L / 3, n=64); L)
        sh = ZL.lpt_shapes(fb; order=2)
        K = DiscoDJNative.nlpt_kernels(Np, L)
        dd(a, c) = irfft((K.d_dx, K.d_dy, K.d_dz)[c] .* rfft(a, [3, 1, 2]), Np, [3, 1, 2])
        div1 = sum(dd(sh.psi[1][:, :, :, c], c) for c in 1:3)
        @test maximum(abs, div1 .+ fb.delta) < 1e-10 * std(fb.delta)
        M = [dd(sh.psi[1][:, :, :, a], b) for a in 1:3, b in 1:3]
        trM = sum(M[i, i] for i in 1:3); trM2 = sum(M[i, j] .* M[j, i] for i in 1:3, j in 1:3)
        src = trM .^ 2 .- trM2
        div2 = sum(dd(sh.psi[2][:, :, :, c], c) for c in 1:3)
        # standard 2LPT: ∇·ψ2 = −(3/14)[(tr∇ψ1)² − tr(∇ψ1)²]   (D2 = −3/7 D²)
        @test maximum(abs, div2 .+ (3 / 14) .* src) < 1e-8 * maximum(abs, src)
        # filter: ψ1_f = W ψ1 in Fourier space
        kc = 0.4 * π * Np / L
        shf = ZL.lpt_shapes(f; order=1, k_c=kc, n=4.0)
        shu = ZL.lpt_shapes(f; order=1)
        W = exp.(-(ZL._kmag(Np, L) ./ kc) .^ 4)
        a = rfft(shf.psi[1][:, :, :, 1]); b = rfft(shu.psi[1][:, :, :, 1]) .* W
        @test maximum(abs, a .- b) < 1e-9 * maximum(abs, b)
    end

    S = ZL.ZoomSetup(f; q_c, R_N=6.0, w=8.0, order=3, l_max=16)   # defaults: PCS, mesh_factor 3, image correction on
    @test S.image_correction && S.assign_order == 4 && S.mesh_factor == 3
    zs = S.zs
    @testset "zones and ICs" begin
        @test length(zs.idxN) + length(zs.idxS) > 0
        @test all(zs.s[zs.idxN] .< zs.R_N) && all(zs.s[zs.idxF] .> zs.R_S - zs.t / 2)
        # partition of unity: N (1) + S (W_S) + F (1−W_S) = 1 at every element
        w = zeros(Np^3); w[zs.idxN] .= 1; w[zs.idxS] .+= zs.wS; w[zs.idxF] .+= zs.wF
        @test all(w .≈ 1)
        Om = 0.31; a0 = 0.02
        ics = ZL.parent_ics(f; a_start=a0, Omega_m=Om, order=2)
        x, p, V = ics
        # momentum = a³E dx/da (finite difference of the 2LPT positions in a)
        xa(a) = ZL.parent_ics(f; a_start=a, Omega_m=Om, order=2)[1]
        ε = 1e-5
        dxda = (xa(a0 + ε) .- xa(a0 - ε)) ./ (2ε)
        @test maximum(abs, p .- a0^3 * ZL.pm_E(a0, Om) .* dxda) < 1e-5 * maximum(abs, p)
        xz, pz, Vz, idx = ZL.zone_subset(ics, zs)
        @test pz == p[:, idx] && Vz == V[idx]
        @test xz .- L .* zs.nshift[:, idx] == x[:, idx]
        @test all(sum(abs2, xz .- zs.q_c; dims=1) .< (zs.R_N + 5)^2)   # in the unwrapped frame about q_c
    end

    @testset "mass assignment" begin
        rng = MersenneTwister(9); X = 64 .* rand(rng, 3, 500); w = rand(rng, 500)
        for ord in (2, 3, 4)
            ρ = ZL._assign_periodic(X, w, 64.0, 16, 8.0, ord)
            @test sum(ρ) * (64.0 / 16)^3 ≈ 8.0 * sum(w) rtol = 1e-12
            # first moment conserved (exact for B-splines of order ≥ 2): centre of mass of one particle
            ρ1 = ZL._assign_periodic(reshape([10.3, 20.7, 31.1], 3, 1), [1.0], 64.0, 16, 64.0 / 16 * 0 + (64.0 / 16)^3, ord)
            xs = [(i - 1) * 4.0 for i in 1:16]
            @test sum(ρ1[i, j, k] * xs[i] for i in 1:16, j in 1:16, k in 1:16) ≈ 10.3 rtol = 1e-12
        end
    end

    @testset "frame" begin
        for D in (0.123, 0.77)
            xc, d1, d2 = ZL.frame_center(S, D)
            Ψ = ZL.displacement(S.shapes, zs.idxN, D)
            @test xc ≈ zs.q_c .+ vec(mean(Ψ; dims=2)) rtol = 1e-13
            ε = 1e-3
            xp = ZL.frame_center(S, D + ε)[1]; xm = ZL.frame_center(S, D - ε)[1]
            @test d1 ≈ (xp .- xm) ./ 2ε rtol = 1e-7
            @test d2 ≈ (xp .- 2xc .+ xm) ./ ε^2 rtol = 1e-4 atol = 1e-6
        end
    end

    # --- far field against Ewald ---
    rep = Dict{String,Any}()
    @testset "far field vs Ewald (zone-N particle positions incl. the edge)" begin
        rng = MersenneTwister(5)
        # targets: the outermost zone-N elements (r → R_N) plus a random subset of the rest
        order_s = sortperm(zs.s[zs.idxN]; rev=true)
        pick = unique(vcat(order_s[1:40], randperm(rng, length(zs.idxN))[1:40]))
        Qb = 4π * ZL.TaperProfile(zs.R_S, zs.t).Q
        dQF = sum(zs.V .* zs.wF) - (L^3 - Qb)       # lattice-vs-analytic mass; see header
        for D in (0.04, 1.0)
            alm, Rv, info = ZL.far_field(S, D)
            xc, _, _ = ZL.frame_center(S, D)
            Ψn = ZL.displacement(S.shapes, zs.idxN, D)
            pts = (zs.q[:, zs.idxN] .+ Ψn)[:, pick] .- xc
            rr = vec(sqrt.(sum(abs2, pts; dims=1)))
            Ψ = ZL.displacement(S.shapes, zs.idxF, D)
            # exact F-only field: Ewald of the displaced F elements (k = 0 dropped) + periodic analytic W_S ball
            # (iso ball + Q_b (Ewald point charge - isolated point charge)); the linear dQ_F background is removed
            gF = ewald_accel(zs.q[:, zs.idxF] .+ Ψ, zs.V .* zs.wF, pts .+ xc, L)
            gpt = ewald_accel(reshape(xc, 3, 1), [Qb], pts .+ xc, L)
            giso = -Qb .* pts ./ (4π .* reshape(rr, 1, :) .^ 3)
            gref = gF .- pts ./ 3 .+ (gpt .- giso) .- dQF .* pts ./ (3L^3)
            gtab = ZL.eval_accel(alm, pts)
            rms(g) = sqrt(mean(sum(abs2, g; dims=1)))
            gN = D * sqrt(mean(sum(abs2, S.P[1][zs.idxN, :]; dims=2)))     # linear-theory force on zone N
            e_N = maximum(norm.(eachcol(gtab .- gref))) / gN
            e_far = maximum(norm.(eachcol(gtab .- gref))) / rms(gref)
            rep["err_N_$D"] = e_N; rep["err_far_$D"] = e_far; rep["rms_gF_over_gN_$D"] = rms(gref) / gN
            rep["R_valid_$D"] = Rv; rep["R_zero_$D"] = info.R_zero; rep["R_proj_$D"] = info.R_proj
            GEN_REPORT && println("D=$D  max|Δg|/(D rms ψ1)=$e_N  /rms(g_F)=$e_far  rms(gF)/gN=$(rms(gref)/gN)  Rv=$Rv R_zero=$(info.R_zero) R_proj=$(info.R_proj)")
            @test e_far < 5e-3
            @test Rv > zs.R_N
            # the remainder source vanishes inside R_zero
            M = S.mesh_factor * Np
            Xr = (zs.q[:, zs.idxF] .- zs.q_c .+ Ψ .- (xc .- zs.q_c))[:, S.rem_idx]
            rho = ZL._assign_periodic(mod.(Xr .+ xc, L), S.rem_w, L, M, zs.V, S.assign_order)
            prof = ZL._profile_mesh(M, L, xc, S.R_out, S.t_out; R_S=zs.R_S, t=zs.t, order=S.assign_order)
            hm = L / M; mx = 0.0
            for k in 1:M, j in 1:M, i in 1:M
                d = [(i - 1) * hm, (j - 1) * hm, (k - 1) * hm] .- xc; d .-= L .* round.(d ./ L)
                norm(d) < info.R_zero && (mx = max(mx, abs(rho[i, j, k] - prof[i, j, k])))
            end
            @test mx < 1e-12
            # l = 2 (tide) vs l ≥ 3 at the region edge
            edge = zeros(3, 60)
            for i in 1:60; v = randn(rng, 3); edge[:, i] = zs.R_N .* v ./ norm(v); end
            g1 = ZL.eval_accel(alm, edge; lmin=1, lmax=1); g2 = ZL.eval_accel(alm, edge; lmin=2, lmax=2)
            g3 = ZL.eval_accel(alm, edge; lmin=3, lmax=S.l_max)
            rep["edge_l1_$D"] = rms(g1); rep["edge_l2_$D"] = rms(g2); rep["edge_l3p_$D"] = rms(g3)
            GEN_REPORT && println("   edge |g| rms: l=1 $(rms(g1))  l=2 $(rms(g2))  l>=3 $(rms(g3))")
            @test rms(g3) < rms(g2)
        end
    end

    @testset "auto_shell_width (T2a-auto)" begin
        # nonlinear-ish field, a small starting shell; the validity condition R_valid(D) ≥ max_N|x−x_c|(D)/ρ must come out
        Sa = ZL.ZoomSetup(f; q_c, R_N=6.0, w=4.5, order=3, l_max=8, mesh_factor=3)
        Ra = ZL.auto_shell_width(f; q_c, R_N=6.0, w0=4.5, order=3, rho=0.7, cap=0.45)
        @test Ra.R_S >= Sa.zs.R_S && Ra.w ≈ Ra.R_S - 6.0
        # independent check through far_field's own R_valid on a ZoomSetup built with the returned R_S
        Sb = ZL.ZoomSetup(f; q_c, R_N=6.0, R_S=Ra.R_S, order=3, l_max=8, mesh_factor=3, shapes=Sa.shapes)
        function ratio_min(S, Ds)
            m = Inf
            for D in Ds
                Ψ = ZL.displacement(S.shapes, S.zs.idxN, D); xc, _, _ = ZL.frame_center(S, D)
                rN = maximum(norm(S.zs.q[:, e] .+ Ψ[:, i] .- xc) for (i, e) in enumerate(S.zs.idxN))
                m = min(m, ZL.far_field(S, D)[2] / rN)
            end
            return m
        end
        Dtest = range(0.05, 1.0; length=7)
        if !Ra.capped
            @test ratio_min(Sb, Dtest) >= 1 / 0.7 - 1e-9
            @test Ra.ratio_min >= 1 / 0.7 - 1e-9
        end
        # minimality: one `step` (h/4) smaller and the grid condition is violated (unless R_S is the starting value)
        if Ra.R_S > Sa.zs.R_S + 1e-12 && !Ra.capped
            Rs = ZL.auto_shell_width(f; q_c, R_N=6.0, w0=Ra.w - h / 4, order=3, rho=0.7, cap=0.45, shapes=Sa.shapes)
            @test Rs.R_S ≈ Ra.R_S
        end
        # the ZoomSetup option gives the same zone split
        Sc = ZL.ZoomSetup(f; q_c, R_N=6.0, w=4.5, order=3, l_max=8, mesh_factor=3, auto_shell_width=true, auto_cap=0.45, shapes=Sa.shapes)
        @test Sc.zs.R_S ≈ Ra.R_S
        # a stricter ρ needs a wider shell, and a binding cap is reported and respected
        Rt = ZL.auto_shell_width(f; q_c, R_N=6.0, w0=4.5, order=3, rho=0.4, cap=0.45, shapes=Sa.shapes)
        @test Rt.R_S >= Ra.R_S
        Rc = ZL.auto_shell_width(f; q_c, R_N=6.0, w0=4.5, order=3, rho=0.05, cap=0.30, shapes=Sa.shapes)
        @test Rc.capped && Rc.R_S + Sa.zs.t / 2 <= 0.30 * L + 1e-9
    end

    @testset "time table, round trip" begin
        tab = ZL.generate_table(S; N_t=16, Drange=(0.05, 1.0), Omega_m=0.31, store_inside=true,
                                provenance=Dict("test" => "generator"))
        @test tab.taper_t == zs.t && tab.l_max == 16 && size(tab.alm) == (289, 16)
        @test all(tab.R_valid .> zs.R_N)
        rng = MersenneTwister(2)
        pts = zeros(3, 30)
        for i in 1:30; v = randn(rng, 3); pts[:, i] = zs.R_N .* v ./ norm(v); end
        for D in (0.137, 0.52, 0.93)
            a_t, xc_t, d1_t, d2_t = ZL.table_eval(tab, D)
            a_d = ZL.far_field(S, D)[1] .- ZL.far_field_lattice(S, D)[1]       # the table is lattice-subtracted (P6b)
            xc, d1, d2 = ZL.frame_center(S, D)
            g_d = ZL.eval_accel(a_d, pts); g_t = ZL.eval_accel(a_t, pts)
            e = maximum(norm.(eachcol(g_t .- g_d))) / sqrt(mean(sum(abs2, g_d; dims=1)))
            rep["cheb_err_$D"] = e
            GEN_REPORT && println("Chebyshev off-node D=$D rel acc err $e; frame err $(norm(xc_t - xc))")
            @test e < 1e-6     # mesh parts are C² (PCS) in D; the direct part is analytic (below)
            @test norm(xc_t .- xc) < 1e-10 && norm(d1_t .- d1) < 1e-9 && norm(d2_t .- d2) < 1e-8
        end
        # the exact direct-sum part (analytic in D) interpolates at the WP-A level
        Dn = tab.D
        Yd = hcat([ZL.far_field(S, D)[3].a_direct for D in Dn]...)
        tbd = ZL.ChebTable(Yd, tab.domain[1], tab.domain[2])
        ex = ZL.far_field(S, 0.52)[3].a_direct
        gd = ZL.eval_accel(ex, pts); gtd = ZL.eval_accel(tbd(0.52), pts)
        ed = maximum(norm.(eachcol(gd .- gtd))) / sqrt(mean(sum(abs2, gd; dims=1)))
        rep["cheb_err_direct_part"] = ed
        GEN_REPORT && println("Chebyshev, direct part only: $ed")
        @test ed < 1e-10
        path = joinpath(mktempdir(), "gen.h5")
        ZL.write_table(path, tab)
        t2 = ZL.read_table(path)          # verifies the SHA-256 checksum
        for fld in fieldnames(ZL.ZoomTable)
            a = getfield(tab, fld); b = getfield(t2, fld)
            if a isa ZL.ShellData
                @test a.q == b.q && a.V == b.V && a.psi1 == b.psi1 && a.psi2 == b.psi2 && a.psi_higher == b.psi_higher
            elseif a === nothing || b === nothing
                @test a === b
            elseif fld in (:cosmology, :provenance, :criterion)
                @test Dict(a) == Dict(b)
            else
                @test a == b
            end
        end
        GEN_REPORT && println("table file bytes: ", filesize(path), "  shell elements: ", length(tab.shell.V))
    end
    @testset "nested sources (P2, ADR-0008): bookkeeping without MUSIC" begin
        # --- a fake two-level MUSIC hierarchy (levelmin 3, patch at level 4, domain shift, wrap-around) with analytic fields
        L8 = 8.0; D0 = 0.1
        mk(l, n, st, shift) = begin
            fld = Dict{Symbol,Array{Float64,3}}()
            nl = 2^l; dxl = L8 / nl
            ix = [mod(st[1] + i - 1 - shift[1] * 2^(l - 3), nl) for i in 1:n[1]]    # true index
            fld[:dx] = [(ix[i] + 0.5) * dxl / L8 * 1e-2 * D0 for i in 1:n[1], j in 1:n[2], k in 1:n[3]]
            fld[:dy] = zeros(n...); fld[:dz] = zeros(n...); fld[:delta] = zeros(n...)
            ZL.MusicLevel(l, (0, 0, 0), st, n, fld)
        end
        shift = (2, 0, 1)
        lv3 = mk(3, (8, 8, 8), (0, 0, 0), shift)
        lv4 = mk(4, (8, 6, 6), (6, 6, 6), shift)     # parent cells [3,7)×[3,6)×[3,6) (stored frame)
        m = ZL.MusicFields(3, 4, L8, 4, shift, [lv3, lv4])
        q_ref = [4.2, 4.0, 3.9]
        src = ZL.nested_sources(m, nothing; q_ref, D=D0)
        @test ZL.nested_check_tiling(src) < 1e-13
        @test src.level_sizes == [8^3 - 4 * 3 * 3, 8 * 6 * 6]
        # every element's true cell centre is recovered exactly from qrel (minimum image about q_ref)
        for e in (1, 100, 400, length(src))
            il = Int(src.li[e]); l = src.levels[il]; dxl = L8 / 2^l
            x = src.q_ref .+ src.qrel[:, e]
            @test all(abs.(src.qrel[:, e]) .<= L8 / 2 + 1e-12)
            @test all(isapprox.(mod.(x ./ dxl .- 0.5, 1), 0; atol=1e-9) .| isapprox.(mod.(x ./ dxl .- 0.5, 1), 1; atol=1e-9))
            # psi1 = L·dx/D0 evaluated at the TRUE x index: dx = (ix+½)dxl/L8·1e-2·D0  →  ψ1_x = (ix+½) dxl · 1e-2
            ixt = mod(round(Int, (x[1] / dxl - 0.5)), 2^l)
            @test src.psi[1][1, e] ≈ (ixt + 0.5) * dxl * 1e-2
        end
        # no element of level 3 lies under the level-4 patch; the patch cells are all present
        lvl4 = findall(==(0x02), src.li)
        @test length(lvl4) == 8 * 6 * 6
        # --- restriction hierarchies of a unigrid field
        sh2 = ZL.lpt_shapes(f; order=2)
        src1 = ZL.nested_from_unigrid(sh2.psi, L; q_ref=q_c, nlev=1, patches=[])
        src2 = ZL.nested_from_unigrid(sh2.psi, L; q_ref=q_c, nlev=2, patches=[((6, 6, 6), (26, 26, 26))])
        src3 = ZL.nested_from_unigrid(sh2.psi, L; q_ref=q_c, nlev=3, patches=[((2, 2, 2), (14, 14, 14)), ((6, 6, 6), (26, 26, 26))])
        @test ZL.nested_check_tiling(src3) < 1e-13 && ZL.nested_check_tiling(src2) < 1e-13
        # volume-weighted ψ is conserved by the restriction (mass and CoM of the whole box)
        for sr in (src2, src3), o in 1:2
            @test isapprox(vec(sum(sr.psi[o] .* sr.V'; dims=2)), vec(sum(sh2.psi[o]; dims=(1, 2, 3))) .* h^3; atol=1e-9)
        end
        Sx = ZL.ZoomSetup(f; q_c, R_N=6.0, w=8.0, order=2, l_max=16, shapes=sh2)
        zsx = Sx.zs
        mkns(src) = ZL.nested_setup(src; R_N=6.0, w=8.0, h_top=h, R_out=Sx.R_out, t_out=Sx.t_out, t=zsx.t, l_max=16,
                                    normalize_profile=false, mean_psi=Sx.mean_psi)
        # zone-S coverage check: the coarse level may not reach into zone S
        @test_throws ErrorException ZL.nested_setup(ZL.nested_from_unigrid(sh2.psi, L; q_ref=q_c, nlev=2, patches=[((10, 10, 10), (22, 22, 22))]);
                                                    R_N=6.0, w=8.0, h_top=h, t=zsx.t, l_max=16)
        NS1 = mkns(src1); NS2 = mkns(src2); NS3 = mkns(src3)
        @test NS3.info.n_rem_nonroot >= 0 && NS3.info.n_N == length(zsx.idxN) && NS3.info.n_S == length(zsx.idxS)
        @test NS3.mean_psi ≈ Sx.mean_psi
        res = Dict{Int,Float64}()
        for D in (0.04, 1.0)
            alm_u, Rv_u, info_u = ZL.far_field(Sx, D)
            xc, = ZL.frame_center(Sx, D)
            pts = (zsx.q[:, zsx.idxN] .+ ZL.displacement(Sx.shapes, zsx.idxN, D)) .- xc
            g_u = ZL.eval_accel(alm_u, pts); rg(g) = sqrt(mean(sum(abs2, g; dims=1)))
            # (b) a one-level hierarchy IS the unigrid field: same table to rounding
            alm1, Rv1, _ = ZL.far_field_nested(NS1, D; M=3Np, R_proj=info_u.R_proj)
            @test maximum(abs, alm1 .- alm_u) < 1e-9 * maximum(abs, alm_u) && Rv1 ≈ Rv_u
            # (c) restriction error ~ (cell size)²: dx_root = 4 within 5e-3, ratio dx 8/4 in [2.5, 5]
            e = Float64[]
            for NS in (NS2, NS3)
                alm, = ZL.far_field_nested(NS, D; M=3Np, R_proj=info_u.R_proj)
                push!(e, rg(ZL.eval_accel(alm, pts) .- g_u) / rg(g_u))
            end
            GEN_REPORT && println("nested vs unigrid D=$D: dx_root=4 → $(e[1]), dx_root=8 → $(e[2])")
            @test e[1] < 5e-3 && 2.5 < e[2] / e[1] < 5
            # mass-neutral profile normalisation changes the table only by the (small) discrete-vs-analytic mismatch
            NS2n = ZL.nested_setup(src2; R_N=6.0, w=8.0, h_top=h, R_out=Sx.R_out, t_out=Sx.t_out, t=zsx.t, l_max=16, normalize_profile=true, mean_psi=Sx.mean_psi)
            almn, = ZL.far_field_nested(NS2n, D; M=3Np, R_proj=info_u.R_proj)
            @test rg(ZL.eval_accel(almn, pts) .- ZL.eval_accel(ZL.far_field_nested(NS2, D; M=3Np, R_proj=info_u.R_proj)[1], pts)) / rg(g_u) < 5e-2
        end
        # linearity of the direct part in the inner set (near/far budget masks)
        nm1 = ZL.nested_mask(NS3; s_hi=14.0); nm2 = ZL.nested_mask(NS3; s_lo=14.0)
        _, _, ia = ZL.far_field_nested(NS3, 0.5; M=3Np, R_proj=10.0)
        a1 = ZL.far_field_nested(nm1, 0.5; M=3Np, R_proj=10.0)[3].a_direct; a2 = ZL.far_field_nested(nm2, 0.5; M=3Np, R_proj=10.0)[3].a_direct
        @test a1 .+ a2 ≈ ia.a_direct
        # table assembly and the level layout in /lpt
        tabn = ZL.generate_table_nested(NS3; N_t=6, Drange=(0.05, 1.0), device=:cpu, mesh=3Np, store_inside=true)
        @test tabn.level_sizes == NS3.info.per_level_S && sum(tabn.level_sizes) == length(tabn.shell.V) && tabn.level_offsets == [0; cumsum(tabn.level_sizes)[1:end-1]]
        @test tabn.level_dx ≈ [8.0, 4.0, 2.0] && tabn.criterion["nested"] == 1
        @test tabn.shell.V ≈ src3.V[NS3.idxS] .* NS3.wS
        pth = joinpath(mktempdir(), "nest.h5"); ZL.write_table(pth, tabn); t2 = ZL.read_table(pth)
        @test t2.level_sizes == tabn.level_sizes && t2.level_dx == tabn.level_dx && t2.alm == tabn.alm && t2.shell.q == tabn.shell.q
        @test Dict(t2.criterion)["nest_own"] == src3.level_sizes
    end
    GEN_REPORT && (open(get(ENV, "ZOOMLPT_GEN_REPORT_FILE", "/tmp/gen_report.txt"), "w") do io
        for k in sort(collect(keys(rep))); println(io, k, " = ", rep[k]); end
    end)
end

@testset "P6b lattice subtraction, unigrid generator (CPU)" begin
    Np = 16; L = 16.0; h = L / Np
    f = ZL.linear_field_from_seed(Np, L, k -> 20.0 * (k / 0.5)^(-1.5) * exp(-(k / 3.0)^2); seed=2)
    q_c = fill(L / 2, 3)
    S = ZL.ZoomSetup(f; q_c, R_N=3.0, w=2.0, t=4h, order=2, l_max=6, mesh_factor=3, image_correction=true, image_mesh=24)
    t0 = ZL.generate_table(S; N_t=3, Drange=(0.05, 0.3), lattice_subtract=false)
    t1 = ZL.generate_table(S; N_t=3, Drange=(0.05, 0.3))
    @test t0.alm_lattice === nothing && size(t1.alm_lattice) == size(t1.alm)
    @test t1.alm .+ t1.alm_lattice ≈ t0.alm
    @test length(ZL.far_field_lattice(S, 0.2)[1]) == (6 + 1)^2
    # a field with zero perturbation (D -> 0) has zero subtracted far field at every node
    ts = ZL.generate_table(S; N_t=3, Drange=(1e-9, 2e-9))
    @test maximum(abs, ts.alm) <= 1e-6 * maximum(abs, ts.alm_lattice)
end
