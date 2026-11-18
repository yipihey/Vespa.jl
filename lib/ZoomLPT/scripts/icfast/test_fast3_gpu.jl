# IC-fast 3 GPU unit tests (docs/zoomlpt/reports/IC_fast3.md):
#  (1) the single-pass multi-field driver `tiered_sources_multi` == `tiered_sources_law_geo` per field (BIT-identical; CPU Float64 and CUDA Float32 providers, one shared KAWork);
#  (2) the Float32 filter lookup in the device Poisson multiplier and the separable fine evaluation: CUDA chain vs the CPU oracle within the round-2 tolerance,
#      and vs the round-2 CUDA paths (DEEPDISP_KA_F64FILT / DEEPDISP_KA_FE3 off);
#  (3) the segmented warp deposit == the uniform-warp kernel where warps are uniform, and closer to a Float64 deposit than the per-element atomics;
#  (4) the register direct sum == the shared-memory direct sum;  (5) gpu_r2_extrema == nested_r2_extrema (bit-identical).
#   JULIA_CUDA_HARD_MEMORY_LIMIT=8GiB numactl --cpunodebind=6 --preferred=6 julia -t 8 --project=../p10 test_fast3_gpu.jl
using Test, CUDA, KernelAbstractions, FFTW, Random, Statistics, LinearAlgebra
import ZoomLPT; const ZL = ZoomLPT; const DD = ZL.DeepDisp
const EXT = Base.get_extension(ZoomLPT, :ZoomLPTCUDAExt)
include(joinpath(@__DIR__, "..", "p12", "tiered.jl")); include(joinpath(@__DIR__, "fastsrc.jl"))
include(joinpath(@__DIR__, "test_geo.jl"))                  # synth_music (and re-runs the round-2 geometry test on the CPU)
relerr(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))

# a stand-in growth law with two components: B_1 = 1 (unity: taken from the order-2 chain), B_2 a filter (its own order-1 chain)
const LAW3 = (; c = zeros(2, 3)); const BF3 = [k -> 1.0, k -> 0.6 * exp(-(k / 0.4)^2)]
ZoomLPT.lin_Bfun(::typeof(LAW3), i::Int) = BF3[i]

@testset "IC-fast 3: single pass (tiered_sources_multi) == per-field tiered_sources_law_geo" begin
    m_in = synth_music(; seed = 7); m_out = synth_music(; seed = 7)
    for l in m_out.levels; l.fields[:delta] .*= 0.8; l.fields[:delta] .+= 1e-4 .* reshape(sin.(1:length(l.fields[:delta])), size(l.fields[:delta])); end     # a different field on the same layout
    lmax = m_in.levelmax; L = m_in.boxlength
    q_ref = collect(ZL.music_level_center(m_in, lmax)); origin = ZL.lattice_origin(m_in, lmax); dxf = L / 2.0^lmax
    rin = Dict(lmax => 0.0, lmax - 1 => 6dxf, lmax - 2 => 14dxf, lmax - 3 => 30dxf)
    lays = music_layouts(m_in); D = 0.01; lawS = LAW3
    for (be, T) in ((KernelAbstractions.CPU(), Float64), (CUDABackend(), Float32))
        geo_in = tiered_geometry(m_in; q_ref, origin, rin, smax = 20dxf); geo_out = tiered_geometry(m_out; q_ref, origin, rin)
        mk(w) = (f, o) -> DD.deepdisp_provider_ka(lays; order = o, filter = f, backend = be, T, work = w)
        a_in = tiered_sources_law_geo(m_in, geo_in; q_ref, D, law = lawS, make_provider = mk(nothing))
        a_out = tiered_sources_law_geo(m_out, geo_out; q_ref, D, law = lawS, make_provider = mk(nothing))
        wsh = DD.KAWork(be, T)
        b_in, b_out = tiered_sources_multi([m_in, m_out], [geo_in, geo_out]; q_ref, D, law = lawS, make_provider = [mk(wsh), mk(wsh)])
        for (a, b, nm) in ((a_in, b_in, "in"), (a_out, b_out, "out"))
            @test a.qrel == b.qrel && a.V == b.V && a.li == b.li && a.level_offsets == b.level_offsets && a.level_sizes == b.level_sizes
            @test a.level_start == b.level_start && a.level_n == b.level_n && a.levels == b.levels && a.order == b.order
            @test all(a.psi[o] == b.psi[o] for o in 1:a.order)
            @test a.bulk == b.bulk && a.delta == b.delta
            @info "single pass == law_geo" be T nm n = length(a.V) order = a.order
        end
    end
end

@testset "IC-fast 3: Float32 filter lookup + separable fine evaluation, CUDA chain vs CPU oracle and vs round-2 CUDA" begin
    include(joinpath(@__DIR__, "..", "..", "test", "test_deepdisp_ka.jl"))
    lev, L, xstar = _ka_hierarchy(; N = 64, nf = 64, nlev = 5, seed = 3)
    lmax = lev[end].l; cidx(lv) = Tuple(Int((xstar[d] >> (lmax - lv.l)) - lv.start[d]) + 1 for d in 1:3)
    filt = k -> 0.2 + 0.8 * exp(-(k / 3.0)^2)
    function chain(be, T, filter, order)
        w = DD.KAWork(be, T); ftab = DD._filter_table(w, filter, 2π / L * 0.5, sqrt(3.0) * π / (L / 2.0^lmax) * 1.01)
        s, ψ, ψ2 = DD.ka_root!(w, lev[1], lev[2], L, cidx(lev[1]); order, ftab)
        out = Any[(ψ, ψ2)]
        for k in 2:length(lev)
            s, ψ, ψ2 = DD.ka_level!(w, s, lev[k], k < length(lev) ? lev[k+1] : nothing, L, cidx(lev[k]); order, ftab, filter_B0 = filter === nothing ? 1.0 : filter(0.0))
            push!(out, (ψ, ψ2))
        end
        out
    end
    for (filter, order) in ((nothing, 2), (filt, 1))
        ref = chain(KernelAbstractions.CPU(), Float64, filter, order)
        new = chain(CUDABackend(), Float32, filter, order)
        DD.KA_F32FILT[] = false; DD.KA_FE3[] = false
        old = try chain(CUDABackend(), Float32, filter, order) finally DD.KA_F32FILT[] = nothing; DD.KA_FE3[] = nothing end
        for k in 2:length(lev)
            e1 = relerr(new[k][1], ref[k][1]); o1 = relerr(old[k][1], ref[k][1]); d1 = relerr(new[k][1], old[k][1])
            @test e1 < max(2e-6, 1.5 * o1)
            if order == 2
                e2 = relerr(new[k][2], ref[k][2]); o2 = relerr(old[k][2], ref[k][2])
                @test e2 < max(4e-6, 1.5 * o2)
                @info "round-3 vs round-2 CUDA chain (vs CPU F64)" level = lev[k].l e1 o1 d1 e2 o2
            else
                @info "round-3 vs round-2 CUDA filtered chain (vs CPU F64)" level = lev[k].l e1 o1 d1
            end
        end
    end
end

function pcs64(X, W, M, hm, fc, ic)
    rho = zeros(M, M, M); ihm = 1 / hm; fac = 1 / hm^3
    st(u) = (i = floor(Int, u); f = u - i; (i - 1, ((1 - f)^3 / 6, (4 - 6f^2 + 3f^3) / 6, (1 + 3f + 3f^2 - 3f^3) / 6, f^3 / 6)))
    for j in axes(X, 1)
        ia, wa = st(Float64(X[j, 1]) * Float32(ihm) + fc[1]); ib, wb = st(Float64(X[j, 2]) * Float32(ihm) + fc[2]); ic_, wc = st(Float64(X[j, 3]) * Float32(ihm) + fc[3])
        ww = Float64(W[j]) * fac
        for c in 1:4, b in 1:4, a in 1:4
            rho[mod(ic[1] + ia + a - 1, M) + 1, mod(ic[2] + ib + b - 1, M) + 1, mod(ic[3] + ic_ + c - 1, M) + 1] += ww * wa[a] * wb[b] * wc[c]
        end
    end
    return rho
end
@testset "IC-fast 3: segmented warp deposit" begin
    Random.seed!(9)
    # (a) sorted lattice rows (as the nested levels: consecutive elements along i), a few elements per mesh cell, and (b) clustered / random
    for (M, kind, n) in ((54, :rows, 1_000_000), (144, :rows, 2_000_000), (54, :cluster, 2_000_000), (48, :random, 500_000))
        hm = 16384.0 / M
        Xh = if kind === :rows
            nx = 1000; d = hm / 10; [((e - 1) % nx) * d - 0.4 * 16384 + 0.0f0 for e in 1:n] |> v -> Float32.(hcat(v, [((e - 1) ÷ nx % 100) * d for e in 1:n], [((e - 1) ÷ (100nx)) * d for e in 1:n]))
        elseif kind === :cluster
            Float32.(0.3 .* randn(n, 3))
        else
            Float32.(4000 .* randn(n, 3))
        end
        X = CuArray(Xh); W = CuArray(Float32.(1 .+ rand(n)))
        fc = Float32.((0.3, 0.6, 0.2)); ic = (7, 9, 11)
        r1 = CUDA.zeros(Float32, M, M, M); r2 = CUDA.zeros(Float32, M, M, M); r3 = CUDA.zeros(Float32, M, M, M)
        args(r) = (r, M, n, X, W, Float32(1 / hm), fc..., ic..., Float32(1 / hm^3))
        @cuda threads = 256 blocks = cld(n, 256) EXT.k_nest_dep!(args(r1)...)
        @cuda threads = 256 blocks = cld(n, 256) EXT.k_nest_dep_warp!(args(r2)...)
        @cuda threads = 256 blocks = cld(n, 256) EXT.k_nest_dep_seg!(args(r3)...)
        ref = pcs64(Xh, Array(W), M, hm, fc, ic)
        e1 = relerr(Float64.(Array(r1)), ref); e2 = relerr(Float64.(Array(r2)), ref); e3 = relerr(Float64.(Array(r3)), ref)
        @test e3 < 2e-5
        @test e3 <= max(e2, e1) * 1.01 + 1e-7
        t1 = CUDA.@elapsed (@cuda threads = 256 blocks = cld(n, 256) EXT.k_nest_dep!(args(r1)...))
        t2 = CUDA.@elapsed (@cuda threads = 256 blocks = cld(n, 256) EXT.k_nest_dep_warp!(args(r2)...))
        t3 = CUDA.@elapsed (@cuda threads = 256 blocks = cld(n, 256) EXT.k_nest_dep_seg!(args(r3)...))
        @info "segmented deposit" M kind n e_atomic = e1 e_warp = e2 e_seg = e3 t_atomic = t1 t_warp = t2 t_seg = t3
    end
end

@testset "IC-fast 3: register direct sum == shared-memory direct sum" begin
    Random.seed!(4)
    for (n, lmax) in ((300_000, 24), (70_001, 6), (5_000, 31))
        X = CuArray(Float32.(0.5 .+ 2 .* rand(n, 3)) .* Float32.(rand([-1, 1], n, 3))); W = CuArray(Float32.(rand(n)))
        tab = ZL.harm_table(lmax)
        ca = CuArray(Float32.(tab.ca)); cb = CuArray(Float32.(tab.cb)); fm = CuArray(Float32.(tab.fm)); km = CuArray(Float32.(tab.km))
        chunk = 2048; nblk = cld(n, chunk); nl = ZL.nlm(lmax); stride = iseven(lmax + 1) ? lmax + 2 : lmax + 1
        p1 = CUDA.zeros(Float32, nl, nblk); p2 = CUDA.zeros(Float32, nl, nblk)
        @cuda threads = 32 blocks = nblk EXT.k_nest_direct!(p1, n, chunk, X, W, 1f0, lmax, stride, ca, cb, fm, km)
        @cuda threads = 32 * EXT._NW_DIRECT blocks = cld(nblk, EXT._NW_DIRECT) EXT.k_nest_direct_reg!(Val(lmax), p2, n, chunk, nblk, X, W, 1f0, ca, cb, fm, km)
        a = Array(p1); b = Array(p2)
        @test a == b
        e = maximum(abs.(a .- b)) / maximum(abs.(a))
        t1 = CUDA.@elapsed (@cuda threads = 32 blocks = nblk EXT.k_nest_direct!(p1, n, chunk, X, W, 1f0, lmax, stride, ca, cb, fm, km))
        t2 = CUDA.@elapsed (@cuda threads = 32 * EXT._NW_DIRECT blocks = cld(nblk, EXT._NW_DIRECT) EXT.k_nest_direct_reg!(Val(lmax), p2, n, chunk, nblk, X, W, 1f0, ca, cb, fm, km))
        @info "direct sum" n lmax identical = (a == b) e t_shared = t1 t_reg = t2
    end
end

@testset "IC-fast 3: gpu_r2_extrema == nested_r2_extrema" begin
    include(joinpath(@__DIR__, "..", "..", "test", "test_icfast2.jl"))     # _icf2_setup, _icf2_law
    for law in (nothing, _icf2_law())
        NS = _icf2_setup(; law)
        Ds = collect(range(0.02, 0.9; length = 121))
        idF = NS.idxF[NS.wF .> 1e-3]; idN = NS.idxN
        @test ZL.gpu_r2_extrema(NS, idN, Ds, max) == ZL.nested_r2_extrema(NS, idN, Ds, max)
        @test ZL.gpu_r2_extrema(NS, idF, Ds, min) == ZL.nested_r2_extrema(NS, idF, Ds, min)
        a = ZL.nested_valid_range(NS; Dgrid = Ds, device = :gpu); b = ZL.nested_valid_range(NS; Dgrid = Ds)
        @test a.Dmax === b.Dmax && a.r_N == b.r_N && a.R_valid == b.R_valid
    end
end
