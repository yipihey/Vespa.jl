# IC-fast 2 unit test: the shared tier geometry + device gather (fastsrc.jl: tiered_geometry, tiered_sources_geo) against round-1 `tiered_sources`
# on a synthetic 4-level MUSIC hierarchy, with the KA DeepDisp provider on the CPU (Float64) and, if `cuda` is given, on CUDA (Float32).
# Must be BIT-IDENTICAL (same selection rule and order, same arithmetic; the gather only moves the selected values).
#   julia -t 8 --project=../p10 test_geo.jl [cuda]
using Test, KernelAbstractions, Random, FFTW, Statistics
import ZoomLPT; const ZL = ZoomLPT; const DD = ZL.DeepDisp
include(joinpath(@__DIR__, "..", "p12", "tiered.jl")); include(joinpath(@__DIR__, "fastsrc.jl"))
const USE_CUDA = "cuda" in ARGS
USE_CUDA && (using CUDA)

function synth_music(; N=32, nf=32, nlev=4, L=64.0, seed=7)
    Random.seed!(seed)
    smooth(A, s) = (F = fft(A); n = size(A); for i in 1:n[1], j in 1:n[2], l in 1:n[3]
        q2 = sum(abs2, (min(i - 1, n[1] - i + 1) / n[1], min(j - 1, n[2] - j + 1) / n[2], min(l - 1, n[3] - l + 1) / n[3])); F[i, j, l] *= exp(-q2 * s)
    end; real(ifft(F)))
    lmin = 5; levs = [ZL.MusicLevel(lmin, (0, 0, 0), (0, 0, 0), (N, N, N), Dict(:delta => 0.01 .* smooth(randn(N, N, N), 20.0)))]
    for k in 2:nlev
        o = (8, 8, 8); st = ntuple(a -> 2 * (levs[end].start[a] + o[a]), 3)
        push!(levs, ZL.MusicLevel(lmin + k - 1, o, st, (nf, nf, nf), Dict(:delta => 0.005 .* smooth(randn(nf, nf, nf), 20.0))))
    end
    return ZL.MusicFields(lmin, lmin + nlev - 1, L, 4, (0, 0, 0), levs)
end

@testset "IC-fast 2: shared tier geometry + device gather == tiered_sources" begin
    m = synth_music(); lmax = m.levelmax; L = m.boxlength
    q_ref = collect(ZL.music_level_center(m, lmax)); origin = ZL.lattice_origin(m, lmax)
    dxf = L / 2.0^lmax
    rin = Dict(lmax => 0.0, lmax - 1 => 6dxf, lmax - 2 => 14dxf, lmax - 3 => 30dxf)
    lays = music_layouts(m)
    D = 0.01
    backends = Any[(KernelAbstractions.CPU(), Float64)]
    USE_CUDA && push!(backends, (CUDABackend(), Float32))
    filt = k -> 1 + 0.3 * tanh(log(k + 1e-3))
    for (be, T) in backends, smax in (Inf, 20dxf)
        geo = tiered_geometry(m; q_ref, origin, rin, smax)
        for (order, filter) in ((2, nothing), (1, filt))
            mk() = DD.deepdisp_provider_ka(lays; order, filter, backend=be, T)
            old = tiered_sources(m, order == 2 ? m : nothing; q_ref, D, provider=mk(), origin, rin, smax)
            new = tiered_sources_geo(m, geo; q_ref, D, provider=mk(), order)
            tag = "$(typeof(be)) $T order $order smax $smax"
            @test new.qrel == old.qrel
            @test new.V == old.V && new.li == old.li && new.level_sizes == old.level_sizes && new.level_offsets == old.level_offsets
            @test new.level_start == old.level_start && new.level_n == old.level_n && new.levels == old.levels
            @test all(new.psi[o] == old.psi[o] for o in 1:order)
            @test new.bulk == old.bulk
            @test new.delta == old.delta
            @info "geo == tiered_sources" tag n = length(new.V)
        end
    end
    # a provider that returns FULL arrays (not ld.sel-aware) gives the same result through the host gather fallback
    geo = tiered_geometry(m; q_ref, origin, rin)
    full = DD.deepdisp_provider_ka(lays; order=2, backend=KernelAbstractions.CPU(), T=Float64)
    strip = ld -> full(Base.structdiff(ld, NamedTuple{(:sel,)}))
    a = tiered_sources_geo(m, geo; q_ref, D, provider=strip, order=2)
    b = tiered_sources(m, m; q_ref, D, provider=DD.deepdisp_provider_ka(lays; order=2, backend=KernelAbstractions.CPU(), T=Float64), origin, rin)
    @test a.psi[1] == b.psi[1] && a.psi[2] == b.psi[2] && a.qrel == b.qrel
end
