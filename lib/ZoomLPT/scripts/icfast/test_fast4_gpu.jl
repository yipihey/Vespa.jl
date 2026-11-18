# IC-fast 4 GPU unit tests (docs/zoomlpt/reports/IC_fast4.md):
#  (1) DeepDisp host-resident levels (deepdisp_ooc.jl: ka_level_host!, StreamFFT Path B + the device multiplier, z-slab fine evaluation / S) vs the in-core
#      `ka_level!` chain on the same hierarchy (both CUDA Float32; FFT round-off only) and vs the CPU Float64 oracle within the round-3 tolerance;
#  (2) the z-slab fine evaluation == the in-core `_fit_eval_ka!` (bit-identical) with several slab sizes;
#  (3) tiered_sources_multi with host levels and offload_cells == the in-core single pass (round-off), the selection/ordering bit-identical.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=12GiB numactl --cpunodebind=6 --preferred=6 julia -t 8 --project=../p10 test_fast4_gpu.jl
using Test, CUDA, KernelAbstractions, FFTW, Random, Statistics, LinearAlgebra
import ZoomLPT; const ZL = ZoomLPT; const DD = ZL.DeepDisp
include(joinpath(@__DIR__, "..", "p12", "tiered.jl")); include(joinpath(@__DIR__, "fastsrc.jl"))
include(joinpath(@__DIR__, "test_geo.jl"))
include(joinpath(@__DIR__, "..", "..", "test", "test_deepdisp_ka.jl"))
relerr(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
const LAW3 = (; c = zeros(2, 3)); const BF3 = [k -> 1.0, k -> 0.6 * exp(-(k / 0.4)^2)]
ZoomLPT.lin_Bfun(::typeof(LAW3), i::Int) = BF3[i]

function chain(be, T, lev, L, filter, order; host_n = 0, slab_gib = nothing)
    lmax = lev[end].l; xstar = CHAIN_X[]
    cidx(lv) = Tuple(Int((xstar[d] >> (lmax - lv.l)) - lv.start[d]) + 1 for d in 1:3)
    DD.KA_HOST_N[] = host_n; DD.KA_RESIDENT[] = host_n > 0 ? 1e30 : nothing
    slab_gib === nothing || (ENV["DEEPDISP_OOC_SLAB_GIB"] = string(slab_gib))
    try
        w = DD.KAWork(be, T); ftab = DD._filter_table(w, filter, 2π / L * 0.5, sqrt(3.0) * π / (L / 2.0^lmax) * 1.01)
        s, ψ, ψ2 = (host_n > 0 && !(be isa KernelAbstractions.CPU)) ? DD.ka_root_host!(w, lev[1], lev[2], L, cidx(lev[1]); order, ftab) :
                                                                      DD.ka_root!(w, lev[1], lev[2], L, cidx(lev[1]); order, ftab)
        out = Any[(ψ, ψ2, s.V, s.V2)]
        for k in 2:length(lev)
            child = k < length(lev) ? lev[k+1] : nothing
            f = (be isa KernelAbstractions.CPU || !DD._host_level(lev[k].n, order, child !== nothing, be)) ? DD.ka_level! : DD.ka_level_host!
            s, ψ, ψ2 = f(w, s, lev[k], child, L, cidx(lev[k]); order, ftab, filter_B0 = filter === nothing ? 1.0 : filter(0.0))
            push!(out, (ψ, ψ2, s.V, s.V2))
        end
        host_n > 0 && !(be isa KernelAbstractions.CPU) && @test get(w.prof, "ooc_iso", 0.0) > 0          # the out-of-core solve really ran
        return out
    finally
        DD.KA_HOST_N[] = nothing; DD.KA_RESIDENT[] = nothing; delete!(ENV, "DEEPDISP_OOC_SLAB_GIB")
    end
end
const CHAIN_X = Ref{Any}(nothing)

@testset "IC-fast 4: host-resident DeepDisp levels vs the in-core chain" begin
    lev, L, xstar = _ka_hierarchy(; N = 64, nf = 64, nlev = 5, seed = 3); CHAIN_X[] = xstar
    filt = k -> 0.2 + 0.8 * exp(-(k / 3.0)^2)
    for (filter, order) in ((nothing, 2), (filt, 1))
        ref = chain(KernelAbstractions.CPU(), Float64, lev, L, filter, order)
        inc = chain(CUDABackend(), Float32, lev, L, filter, order)
        hst = chain(CUDABackend(), Float32, lev, L, filter, order; host_n = 1)                       # every non-root level host-resident
        hs2 = chain(CUDABackend(), Float32, lev, L, filter, order; host_n = 1, slab_gib = 2e-4)       # tiny z-slabs (many slabs per field)
        for k in 1:length(lev)
            d1 = relerr(hst[k][1], inc[k][1]); e1 = relerr(hst[k][1], ref[k][1]); i1 = relerr(inc[k][1], ref[k][1])
            @test d1 < 2e-6
            @test e1 < max(2e-6, 1.5 * i1)
            @test hs2[k][1] == hst[k][1]                                       # slab size does not change a bit (per-cell kernels; only the Sw sum order)
            @test maximum(abs.(hst[k][3] .- inc[k][3])) < 1e-6 * maximum(abs.(inc[k][3]))
            if order == 2
                d2 = relerr(hst[k][2], inc[k][2]); e2 = relerr(hst[k][2], ref[k][2]); i2 = relerr(inc[k][2], ref[k][2])
                @test d2 < 4e-6
                @test e2 < max(4e-6, 1.5 * i2)
                @test relerr(hs2[k][2], hst[k][2]) < 1e-6
                @info "host vs in-core (CUDA) and vs CPU F64" level = lev[k].l d1 e1 i1 d2 e2 i2
            else
                @info "host vs in-core (CUDA, filtered order 1)" level = lev[k].l d1 e1 i1
            end
        end
    end
end

@testset "IC-fast 4: tiered_sources_multi with host levels + offload_cells == in-core single pass" begin
    m_in = synth_music(; seed = 7); m_out = synth_music(; seed = 7)
    for l in m_out.levels; l.fields[:delta] .*= 0.8; end
    lmax = m_in.levelmax; L = m_in.boxlength
    q_ref = collect(ZL.music_level_center(m_in, lmax)); origin = ZL.lattice_origin(m_in, lmax); dxf = L / 2.0^lmax
    rin = Dict(lmax => 0.0, lmax - 1 => 6dxf, lmax - 2 => 14dxf, lmax - 3 => 30dxf)
    lays = music_layouts(m_in); D = 0.01
    geo_in = tiered_geometry(m_in; q_ref, origin, rin, smax = 20dxf); geo_out = tiered_geometry(m_out; q_ref, origin, rin)
    run(hn, oc) = begin
        DD.KA_HOST_N[] = hn; DD.KA_RESIDENT[] = hn > 0 ? 1e30 : nothing
        try
            wsh = DD.KAWork(CUDABackend(), Float32); mk = (f, o) -> DD.deepdisp_provider_ka(lays; order = o, filter = f, backend = CUDABackend(), T = Float32, work = wsh)
            tiered_sources_multi([m_in, m_out], [geo_in, geo_out]; q_ref, D, law = LAW3, make_provider = [mk, mk], offload_cells = oc)
        finally
            DD.KA_HOST_N[] = nothing; DD.KA_RESIDENT[] = nothing
        end
    end
    a = run(0, typemax(Int)); nbig = prod(m_in.levels[end-1].n)
    b = run(nbig, nbig)                                                       # the two finest levels host-resident, states offloaded from there on
    for (x, y) in zip(a, b)
        @test x.qrel == y.qrel && x.V == y.V && x.li == y.li && x.level_sizes == y.level_sizes && x.delta == y.delta
        for o in 1:x.order
            @test relerr(y.psi[o], x.psi[o]) < 4e-6
            @info "multi host vs in-core" o err = relerr(y.psi[o], x.psi[o])
        end
        @test maximum(abs.(x.bulk .- y.bulk)) < 1e-6 * maximum(abs.(x.bulk))
    end
end

@testset "IC-fast 4: streamed nested table far field == resident" begin
    EXT = Base.get_extension(ZoomLPT, :ZoomLPTCUDAExt)
    Random.seed!(11); P = randn(Float32, 625, 3001)
    r = zeros(625); for j in 1:3001, i in 1:625; r[i] += Float64(P[i, j]); end
    @test r == vec(sum(Float64.(P); dims = 2))                                # the resident partial sum is column-sequential
    include(joinpath(@__DIR__, "..", "..", "test", "test_icfast2.jl"))     # _icf2_setup, _icf2_law
    for law in (nothing, _icf2_law())
        NS = _icf2_setup(; law); Dn = collect(range(0.05, 0.6; length = 5))
        a = ZL.gpu_far_fields_nested(NS, Dn; lattice = true); a2 = ZL.gpu_far_fields_nested(NS, Dn; lattice = true)
        EXT.NEST_STREAM_FORCE[] = true; ENV["ZOOMLPT_NEST_CHUNK"] = "4096"
        b = try ZL.gpu_far_fields_nested(NS, Dn; lattice = true) finally EXT.NEST_STREAM_FORCE[] = false; delete!(ENV, "ZOOMLPT_NEST_CHUNK") end
        @test b[3].streamed && b[3].ninner == a[3].ninner && b[3].nrem == a[3].nrem && b[3].M == a[3].M && b[3].R_proj == a[3].R_proj
        @test b[2] == a[2]                                                     # R_valid: exact minima
        for k in eachindex(Dn)
            @test b[3].infos[k].a_direct == a[3].infos[k].a_direct             # direct sum: same partials, same order
            for f in (:a_rem, :a_img)
                x = getfield(a[3].infos[k], f); y = getfield(b[3].infos[k], f); x2 = getfield(a2[3].infos[k], f)
                @test maximum(abs.(y .- x)) <= max(4 * maximum(abs.(x2 .- x)), 1e-6 * maximum(abs.(a[1][:, k])))      # (Float32 deposit order: a_rem / a_img are residuals of the far field)
            end
        end
        @test maximum(abs.(b[3].alm_lattice .- a[3].alm_lattice)) <= max(4 * maximum(abs.(a2[3].alm_lattice .- a[3].alm_lattice)), 1e-6 * maximum(abs.(a[3].alm_lattice)))
        @test maximum(abs.(b[1] .- a[1])) <= 1e-6 * maximum(abs.(a[1]))
        @info "streamed table vs resident" law = law !== nothing nin = a[3].ninner nrem = a[3].nrem dalm = maximum(abs.(b[1] .- a[1])) run2run = maximum(abs.(a2[1] .- a[1])) amax = maximum(abs.(a[1]))
    end
end
