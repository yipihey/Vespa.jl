# IC-fast round 2 (docs/zoomlpt/reports/IC_fast2.md): the fused/threaded host stages must reproduce the old arithmetic bit for bit.
using Test, ZoomLPT, Random
const ZL2 = ZoomLPT

function _icf2_law()
    a = collect(range(0.01, 1.0; length = 60)); D = a .^ 1.3
    W = vcat(D', (D .^ 2)'); dW = vcat((1.3 .* a .^ 0.3)', (2 .* D .* 1.3 .* a .^ 0.3)')
    aE = collect(range(0.01, 1.0; length = 50))
    d = Dict{String,Any}("a" => a, "D" => D, "W" => W, "dWda" => dW, "dDda" => dW[1, :], "aE" => aE, "E" => sqrt.(0.3 ./ aE .^ 3 .+ 0.7), "ncomp" => 1, "nord" => 2, "order2" => 1,
                         "kref" => 1.0, "scale" => 1.0, "Omega_c" => 0.25, "Omega_b" => 0.05, "species" => "c", "kband" => [1.0, 2.0], "err" => 0.0, "err_dg" => 0.0,
                         "Bk" => [1.0, 2.0], "B" => ones(2, 1))
    return ZL2.LawTime(d)
end

function _icf2_setup(; law = nothing)
    L = 100.0; lm = 20; dxl = L / 2.0^lm; RN = 50dxl; RT = 2RN
    sp = ZL2.DeepZoomSpec(; name = "s", descriptor = "x", target = (; centre = (39.55, 33.5, 16.31)), levelmax = lm, n_amr = 3, amr_footprint = false, ext_validity_check = false)
    lay = ZL2.deep_zoom_layout(sp, RN, RT)
    ns = ZL2.nested_synthetic(; L, lmax = lm, levelmin = 7, E_f = lay.E_f, padding = lay.padding, order = 2, bulk = [0.4 0.03; -0.2 0.0; 0.1 0.0])
    NS = ZL2.nested_setup(ns.src; R_N = RT, w = RT, h_top = lay.h_top, t = lay.t, mean_psi = ZL2.nested_mean_psi(ns.src, RT), l_max = 6, R_out = 0.3L, t_out = 0.05L, law)
    return NS
end

@testset "IC-fast 2: nested_r2_extrema / nested_valid_range (bit-identical to the position matrices)" begin
    for law in (nothing, _icf2_law())
        NS = _icf2_setup(; law)
        Ds = collect(range(0.02, 0.9; length = 17))
        idF = NS.idxF[NS.wF .> 1e-3]; idN = NS.idxN
        rmax = ZL2.nested_r2_extrema(NS, idN, Ds, max); rmin = ZL2.nested_r2_extrema(NS, idF, Ds, min)
        omax = [maximum(sum(abs2, ZL2.nested_positions(NS, idN, D); dims = 1)) for D in Ds]
        omin = [minimum(sum(abs2, ZL2.nested_positions(NS, idF, D); dims = 1)) for D in Ds]
        @test rmax == omax
        @test rmin == omin
        vr = ZL2.nested_valid_range(NS; Dgrid = Ds)
        @test vr.r_N == sqrt.(omax) && vr.R_valid == sqrt.(omin)
        @test ZL2.nested_r2_extrema(NS, Int[], Ds, max) == fill(-Inf, length(Ds))
    end
end

# the parity-decomposed padded solve (deepdisp_ka.jl `_iso_par!`, used for grids beyond the device budget instead of the host StreamFFT path) against the
# resident R2C padded solve `_iso_ka!`, KA CPU Float64: grad and tide outputs, a filter, windows, acc/alpha semantics, P = 2n and P < 2n (folded data)
using KernelAbstractions
@testset "IC-fast 2: parity-decomposed padded solve == resident padded solve (CPU Float64)" begin
    DDp = ZL2.DeepDisp
    Random.seed!(3)
    filt = k -> 1 + 0.3 * tanh(log(k + 1e-3))
    for (n, pad) in (((12, 10, 14), 7), ((16, 16, 16), 8), ((10, 12, 8), 4), ((14, 14, 14), 2))
        w = DDp.KAWork(KernelAbstractions.CPU(), Float64)
        src = randn(n...)
        win = ntuple(d -> 0.5 .+ rand(n[d]), 3)
        for filter in (nothing, filt)
            ftab = DDp._filter_table(w, filter, 0.05, 50.0)
            mk() = (A = randn(n..., 3), B = randn(n..., 6))
            r = mk(); q = (A = copy(r.A), B = copy(r.B))
            outs(X) = vcat(DDp._psi_outs(X.A, 0.7, -1.3, true), DDp._T_outs(X.B, 1.0, false))
            DDp._iso_ka!(w, outs(r), src, pad, 0.37; win, ftab)
            DDp._iso_par!(w, outs(q), src, pad, 0.37; win, ftab)
            eA = maximum(abs.(q.A .- r.A)) / maximum(abs.(r.A)); eB = maximum(abs.(q.B .- r.B)) / maximum(abs.(r.B))
            @test eA < 1e-12
            @test eB < 1e-12
        end
    end
end

@testset "IC-fast 2: _crop_permute == permutedims + crop" begin
    raw = randn(13, 11, 9); n = (9 - 4, 11 - 4, 13 - 4)
    @test ZL2._crop_permute(raw, n, 2) == permutedims(raw, (3, 2, 1))[3:end-2, 3:end-2, 3:end-2]
end

@testset "IC-fast 2: tophat_profile_binned == tophat_profile (round-off)" begin
    Random.seed!(11); N = 200_000
    q = randn(3, N) .* 3; d = randn(N); V = rand(N)
    radii = exp.(range(log(0.05), log(12.0); length=120))
    a = ZL2.tophat_profile(q, d, V, radii); b = ZL2.tophat_profile_binned(q, d, V, radii)
    ok = .!isnan.(a)
    @test isnan.(a) == isnan.(b)
    @test maximum(abs.(a[ok] .- b[ok])) <= 1e-12 * maximum(abs.(a[ok]))
end
