# IC-fast round 3 (docs/zoomlpt/reports/IC_fast3.md): the threaded host stages (nested_setup, hybrid_particles) reproduce round 2 bit for bit;
# the Float32 filter lookup of the device Poisson multiplier (_ftab32) agrees with the Float64 lookup to Float32 round-off.
using Test, ZoomLPT, Random
const ZL3 = ZoomLPT
function _ns_round2(src::ZL3.NestedSources; R_N::Real, w=nothing, R_S=nothing, h_top::Real, t=nothing, R_out=nothing, t_out=nothing,
                      l_max::Int=24, R_proj::Real=0.0, image_mesh::Int=48, mean_psi=nothing, normalize_profile::Bool=true, law=nothing)
    L = src.L
    RS = R_S === nothing ? (w === nothing ? throw(ArgumentError("give w or R_S")) : R_N + w) : Float64(R_S)
    tt = t === nothing ? 4 * Float64(h_top) : Float64(t)
    Ro = R_out === nothing ? 0.4L : Float64(R_out)
    to = t_out === nothing ? 0.05L : Float64(t_out)
    R_N <= RS - tt / 2 + 1e-12 || throw(ArgumentError("need R_N ≤ R_S − t/2"))
    Ro + to / 2 < L / 2 || throw(ArgumentError("R_out + t_out/2 must be < L/2"))
    RS + tt / 2 < Ro - to / 2 || @warn "R_out − t_out/2 ≤ R_S + t/2: the inner part is empty/thin" RS tt Ro to
    N = length(src)
    s = Vector{Float64}(undef, N)
    @inbounds for e in 1:N
        s[e] = sqrt(src.qrel[1, e]^2 + src.qrel[2, e]^2 + src.qrel[3, e]^2)
    end
    # ---- zone S coverage by cells of spacing ≤ h_top
    Rcov = RS + tt / 2
    for (il, dx) in enumerate(src.level_dx)
        dx <= h_top * (1 + 1e-9) && continue
        o = src.level_offsets[il]
        for e in o+1:o+src.level_sizes[il]
            d = ZL3._cell_dmin(src.qrel[1, e], src.qrel[2, e], src.qrel[3, e], dx)
            d < Rcov && error("nested_setup: level $(src.levels[il]) (dx = $(round(dx, sigdigits=4)) > h_top = $(round(h_top, sigdigits=4))) has an own cell " *
                              "at distance $(round(d, sigdigits=4)) < R_S + t/2 = $(round(Rcov, sigdigits=4)) from the target: the finest outside level must cover zone S " *
                              "(extend the MUSIC refinement region or lower the zone-S radius)")
        end
    end
    idxN = findall(<(R_N), s)
    isempty(idxN) && error("nested_setup: no element inside R_N = $R_N (the finest level does not resolve zone N)")
    idxS = findall(x -> x >= R_N && x < RS + tt / 2, s)
    wS = [ZL3.taper_weight(s[e]; R=RS, t=tt) for e in idxS]
    idxF0 = findall(>(RS - tt / 2), s)
    wF0 = [1 - ZL3.taper_weight(s[e]; R=RS, t=tt) for e in idxF0]
    keep = wF0 .> 0
    idxF = idxF0[keep]; wF = wF0[keep]
    Tout = [ZL3.taper_weight(s[e]; R=Ro, t=to) for e in idxF]
    win = wF .* Tout; wrm = wF .* (1 .- Tout)
    ii = findall(>(0), win); ir = findall(>(0), wrm)
    mp = mean_psi === nothing ? ZL3.nested_mean_psi(src, R_N) : Matrix{Float64}(mean_psi)
    size(mp) == (3, src.order) || throw(ArgumentError("mean_psi must be 3×$(src.order)"))
    nlev = length(src.levels)
    cnt(idx) = [count(e -> src.li[e] == il, idx) for il in 1:nlev]
    info = (; n_total=N, n_N=length(idxN), n_S=length(idxS), n_inner=length(ii), n_rem=length(ir),
            per_level_own=copy(src.level_sizes), per_level_S=cnt(idxS), per_level_inner=cnt(idxF[ii]), per_level_rem=cnt(idxF[ir]),
            n_rem_nonroot=count(e -> src.li[e] != 1, idxF[ir]), tiling_err=ZL3.nested_check_tiling(src))
    return ZL3.NestedSetup(src, L, Float64(h_top), Float64(R_N), RS, tt, Ro, to, l_max, Float64(R_proj), image_mesh, normalize_profile, mp, s,
                       idxN, idxS, wS, idxF, wF, ii, win[ii], ir, wrm[ir], info, law)
end

function _hyb_round2(src::ZL3.NestedSources, R_T::Real, a0::Real, order::Int, law)
    D0 = ZL3.lt_D(law, a0); w = ZL3.lt_weights(law, D0)[1:order]; dwda = ZL3.lt_dWda(law, D0)[1:order]
    pref = a0^3 * ZL3.lt_E(law, a0)
    ids = [e for e in 1:length(src) if sqrt(src.qrel[1, e]^2 + src.qrel[2, e]^2 + src.qrel[3, e]^2) < R_T]
    isempty(ids) && error("hybrid_particles: no cell inside R_T = $R_T")
    n = length(ids)
    mloc = ZL3._mean_psi_local(src, R_T); m = mloc .+ src.bulk
    xrel = Matrix{Float64}(undef, 3, n); prel = zeros(3, n); qrel = src.qrel[:, ids]
    for (a, e) in enumerate(ids), c in 1:3
        v = src.qrel[c, e]
        for o in 1:order
            dpsi = src.psi[o][c, e] - mloc[c, o]
            prel[c, a] += pref * dwda[o] * dpsi
            v += w[o] * dpsi
        end
        xrel[c, a] = v
    end
    xc0_rel = zeros(3); pf = zeros(3)
    for o in 1:order
        pf .+= pref * dwda[o] .* m[:, o]; xc0_rel .+= w[o] .* m[:, o]
    end
    lev = [src.levels[Int(src.li[e])] for e in ids]
    return (; xrel, prel, p=prel .+ pf, V=src.V[ids], level=lev, qrel, x_c0_rel=xc0_rel, x_c0=src.q_ref .+ xc0_rel, a_start=Float64(a0), D0, mean_psi=m, q_ref=copy(src.q_ref), R_T=Float64(R_T), p_f0=pf)
end

function _icf3_setup()
    L = 100.0; lm = 20; dxl = L / 2.0^lm; RN = 50dxl; RT = 2RN
    sp = ZL3.DeepZoomSpec(; name = "s", descriptor = "x", target = (; centre = (39.55, 33.5, 16.31)), levelmax = lm, n_amr = 3, amr_footprint = false, ext_validity_check = false)
    lay = ZL3.deep_zoom_layout(sp, RN, RT)
    ns = ZL3.nested_synthetic(; L, lmax = lm, levelmin = 7, E_f = lay.E_f, padding = lay.padding, order = 2, bulk = [0.4 0.03; -0.2 0.0; 0.1 0.0])
    return ns.src, lay, RT
end
function _icf3_law()
    a = collect(range(0.01, 1.0; length = 60)); D = a .^ 1.3
    W = vcat(D', (D .^ 2)'); dW = vcat((1.3 .* a .^ 0.3)', (2 .* D .* 1.3 .* a .^ 0.3)')
    aE = collect(range(0.01, 1.0; length = 50))
    d = Dict{String,Any}("a" => a, "D" => D, "W" => W, "dWda" => dW, "dDda" => dW[1, :], "aE" => aE, "E" => sqrt.(0.3 ./ aE .^ 3 .+ 0.7), "ncomp" => 1, "nord" => 2, "order2" => 1,
                         "kref" => 1.0, "scale" => 1.0, "Omega_c" => 0.25, "Omega_b" => 0.05, "species" => "c", "kband" => [1.0, 2.0], "err" => 0.0, "err_dg" => 0.0,
                         "Bk" => [1.0, 2.0], "B" => ones(2, 1))
    return ZL3.LawTime(d)
end

@testset "IC-fast 3: threaded findall / map / level counts" begin
    Random.seed!(5); old = ZL3._TCHUNK[]; ZL3._TCHUNK[] = 1000
    v = rand(250_000); li = rand(UInt8(1):UInt8(9), 250_000)
    @test ZL3._tfindall(>(0.3), v) == findall(>(0.3), v)
    @test ZL3._tfindall(x -> x < 0.0, v) == Int[]
    idx = findall(>(0.5), v)
    @test ZL3._tmap(e -> sin(v[e]), idx) == [sin(v[e]) for e in idx]
    @test ZL3._level_counts(li, idx, 9) == [count(e -> li[e] == l, idx) for l in 1:9]
    ZL3._TCHUNK[] = old
end

@testset "IC-fast 3: nested_setup (threaded) == round 2" begin
    src, lay, RT = _icf3_setup(); old = ZL3._TCHUNK[]; ZL3._TCHUNK[] = 64
    for law in (nothing, _icf3_law())
        kw = (; R_N = RT, w = RT, h_top = lay.h_top, t = lay.t, mean_psi = ZL3.nested_mean_psi(src, RT), l_max = 6, R_out = 0.3 * src.L, t_out = 0.05 * src.L, law)
        a = ZL3.nested_setup(src; kw...); b = _ns_round2(src; kw...)
        for f in fieldnames(typeof(a))
            f in (:src, :law) && continue
            @test getfield(a, f) == getfield(b, f)
        end
    end
    ZL3._TCHUNK[] = old
end

@testset "IC-fast 3: hybrid_particles (threaded, law path) == round 2" begin
    src, lay, RT = _icf3_setup(); law = _icf3_law(); old = ZL3._TCHUNK[]; ZL3._TCHUNK[] = 64
    a = ZL3.hybrid_particles(src, RT; a0 = 0.02, Omega_m = 0.3, law); b = _hyb_round2(src, RT, 0.02, src.order, law)
    for f in keys(b); @test getfield(a, f) == getfield(b, f); end
    ZL3._TCHUNK[] = old
end

@testset "IC-fast 3: Float32 filter lookup _ftab32 vs the Float64 lookup" begin
    DD3 = ZL3.DeepDisp
    for filt in (k -> exp(-(k / 3.7)^6), k -> 1 / (1 + (k / 50.0)^2), k -> 0.2 + 0.8 * tanh(k / 2))
        kmin, kmax = 0.004, 2.0e4; nt = 1 << 20
        u0 = log(kmin) - 1e-6; u1 = log(kmax) + 1e-6; du = (u1 - u0) / (nt - 1)
        ft = [Float64(filt(exp(u0 + (i - 1) * du))) for i in 1:nt]
        fk = Float32.(vcat(ft', [exp(u0 + (i - 1) * du) for i in 1:nt]'))
        Random.seed!(2); kk = Float32.(exp.(range(log(kmin^2), log(kmax^2); length = 200_001)) .* (1 .+ 1e-3 .* randn(200_001)))
        ea = 0.0; er = 0.0; fm = maximum(abs, ft)
        for x in kk
            r64 = DD3._ftab(ft, u0, du, nt, sqrt(Float64(x))); r32 = DD3._ftab32(fk, u0, du, nt, x)
            ea = max(ea, abs(r32 - r64) / fm); abs(r64) > 0.1fm && (er = max(er, abs(r32 / r64 - 1)))
        end
        @test ea < 5e-7          # abs error / max |B|: the Float32 sqrt k (dB/dln k x 6e-8) and the Float32 table values
        @test er < 3e-6          # (relative: |dln B/dln k| x Float32 eps of k; 2e-6 for the steep supergaussian)
        @info "ftab32 errors" ea er
    end
end

using KernelAbstractions
@testset "IC-fast 3: separable fine evaluation (device slab, axis-by-axis interpolation) == round-2 evaluation (CPU Float64)" begin
    DD3 = ZL3.DeepDisp
    Random.seed!(9)
    for (fpn, cs, D) in (((12, 10, 14), (40, 33, 7), 8), ((16, 16, 16), (8, 8, 8), 10))
        n = 2 .* fpn; fs = 2 .* cs
        w = DD3.KAWork(KernelAbstractions.CPU(), Float64)
        B = randn(fpn..., 3); BT = randn(fpn..., 6)
        out = Dict{Bool,Any}()
        for fe3 in (false, true)
            DD3.FE3_CPU[] = fe3
            dpsi = zeros(n..., 3); dT = zeros(n..., 6)
            DD3._fit_eval_ka!(w, dpsi, dT, B, BT, fpn, cs, fs, n, 0.37; D, ac = 0.01, af = -0.02)
            out[fe3] = (dpsi, dT)
        end
        DD3.FE3_CPU[] = false
        for q in 1:2
            a = out[false][q]; b = out[true][q]
            @test maximum(abs.(a .- b)) <= 1e-12 * maximum(abs.(a))
        end
    end
end

@testset "IC-fast 3: zero-padding-pruned resident solve == full 3-D transforms (CPU Float64)" begin
    DD3 = ZL3.DeepDisp
    Random.seed!(13)
    filt = k -> 1 + 0.3 * tanh(log(k + 1e-3))
    for (n, pad) in (((12, 10, 14), 7), ((16, 16, 16), 8), ((10, 12, 8), 4))
        src = randn(n...); win = ntuple(d -> 0.5 .+ rand(n[d]), 3)
        for filter in (nothing, filt)
            res = Dict{Bool,Any}()
            for pr in (false, true)
                DD3.PRUNE_CPU[] = pr
                w = DD3.KAWork(KernelAbstractions.CPU(), Float64); ftab = DD3._filter_table(w, filter, 0.05, 50.0)
                Random.seed!(1); X = (A = randn(n..., 3), B = randn(n..., 6))
                DD3._iso_ka!(w, vcat(DD3._psi_outs(X.A, 0.7, -1.3, true), DD3._T_outs(X.B, 1.0, false)), src, pad, 0.37; win, ftab)
                res[pr] = X
            end
            DD3.PRUNE_CPU[] = false
            @test maximum(abs.(res[true].A .- res[false].A)) <= 1e-12 * maximum(abs.(res[false].A))
            @test maximum(abs.(res[true].B .- res[false].B)) <= 1e-12 * maximum(abs.(res[false].B))
        end
    end
end

@testset "IC-fast 3: pruned r^2 extrema / nested_valid_range == the full sweep" begin
    src, lay, RT = _icf3_setup(); oldp = ZL3._PRUNE_MIN[]; ZL3._PRUNE_MIN[] = 100
    for law in (nothing, _icf3_law())
        NS = ZL3.nested_setup(src; R_N = RT, w = RT, h_top = lay.h_top, t = lay.t, mean_psi = ZL3.nested_mean_psi(src, RT), l_max = 6, R_out = 0.3 * src.L, t_out = 0.05 * src.L, law)
        Ds = collect(range(0.02, 0.9; length = 37))
        idF = NS.idxF[NS.wF .> 1e-3]; idN = NS.idxN
        @info "pruning test sizes" nN = length(idN) nF = length(idF)
        @test ZL3.nested_r2_extrema_pruned(NS, idN, Ds, max) == ZL3.nested_r2_extrema(NS, idN, Ds, max)
        @test ZL3.nested_r2_extrema_pruned(NS, idF, Ds, min) == ZL3.nested_r2_extrema(NS, idF, Ds, min)
        a = ZL3.nested_valid_range(NS; Dgrid = Ds); b = ZL3.nested_valid_range(NS; Dgrid = Ds, device = :cpu_full)
        @test a.Dmax === b.Dmax && a.r_N == b.r_N && a.R_valid == b.R_valid
    end
    ZL3._PRUNE_MIN[] = oldp
end
