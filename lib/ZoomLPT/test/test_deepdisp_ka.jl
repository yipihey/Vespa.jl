# IC-fast: the KernelAbstractions DeepDisp chain (deepdisp_ka.jl) on the CPU backend in Float64 against the original `solve_deep` / `_deep_step`
# (same formulation; differences are round-off: summation order of the separable evaluation, the interpolation taps, the 2x2x2 window average,
# the tabulated filter).  CUDA Float32 vs this oracle: scripts/icfast/test_ka_gpu.jl.
using Test, LinearAlgebra, Statistics, Random, FFTW
import ZoomLPT
const DDk = ZoomLPT.DeepDisp
using KernelAbstractions

function _ka_hierarchy(; N=32, nf=32, nlev=4, L=64.0, seed=11)
    Random.seed!(seed)
    smooth(A, s) = (F = fft(A); n = size(A); for i in 1:n[1], j in 1:n[2], l in 1:n[3]
        q2 = sum(abs2, (min(i - 1, n[1] - i + 1) / n[1], min(j - 1, n[2] - j + 1) / n[2], min(l - 1, n[3] - l + 1) / n[3])); F[i, j, l] *= exp(-q2 * s)
    end; real(ifft(F)))
    lev = [DDk.DLevel(5, (0, 0, 0), (N, N, N), smooth(randn(N, N, N), 20.0))]
    st = (16, 16, 16)
    for k in 2:nlev
        push!(lev, DDk.DLevel(4 + k, Int64.(st), (nf, nf, nf), 0.5 .* smooth(randn(nf, nf, nf), 20.0)))
        st = 2 .* (st .+ 8)
    end
    xstar = Int64.(lev[end].start .+ nf ÷ 2)
    return lev, L, xstar
end

@testset "deepdisp KA chain (CPU Float64 vs solve_deep)" begin
    lev, L, xstar = _ka_hierarchy()
    lmax = lev[end].l
    cidx(lv) = Tuple(Int((xstar[d] >> (lmax - lv.l)) - lv.start[d]) + 1 for d in 1:3)
    filt = k -> 1 + 0.3 * tanh(log(k + 1e-3))          # a smooth k-dependent growth component
    for (order, filter) in ((2, nothing), (1, filt))
        ref = if order == 2
            DDk.solve_deep(lev, L, xstar)
        else
            r = [DDk.deep_root(lev[1], L, cidx(lev[1]); filter)]
            for k in 2:length(lev); push!(r, DDk.deep_step(r[k-1], lev[k-1], lev[k], L, cidx(lev[k]); filter, filter_B0=filter(0.0))); end
            r
        end
        w = DDk.KAWork(KernelAbstractions.CPU(), Float64)
        hmin = L / 2.0^lmax
        ftab = DDk._filter_table(w, filter, 2π / L * 0.5, sqrt(3.0) * π / hmin * 1.01; nt=1 << 22)
        s, ψ, ψ2 = DDk.ka_root!(w, lev[1], lev[2], L, cidx(lev[1]); order, filter, ftab)
        eR = maximum(abs.(ψ .- ref[1].ψ)) / maximum(abs.(ref[1].ψ)); @test eR < 1e-9
        order == 2 && (eR2 = maximum(abs.(ψ2 .- ref[1].ψ2)) / maximum(abs.(ref[1].ψ2)); @test eR2 < 1e-9; @info "KA root vs deep_root" eR eR2)
        for k in 2:length(lev)
            child = k < length(lev) ? lev[k+1] : nothing
            s, ψ, ψ2 = DDk.ka_level!(w, s, lev[k], child, L, cidx(lev[k]); order, ftab, filter_B0=(filter === nothing ? 1.0 : filter(0.0)))
            eψ = maximum(abs.(ψ .- ref[k].ψ)) / maximum(abs.(ref[k].ψ))
            eV = maximum(abs.(s.V .- ref[k].V)) / maximum(abs.(ref[k].V))
            @test eψ < 1e-9
            @test eV < 1e-9
            if order == 2
                e2 = maximum(abs.(ψ2 .- ref[k].ψ2)) / maximum(abs.(ref[k].ψ2)); eV2 = maximum(abs.(s.V2 .- ref[k].V2)) / maximum(abs.(ref[k].V2))
                @test e2 < 1e-9
                @test eV2 < 1e-9
                @info "KA vs solve_deep" order level = lev[k].l eψ eV e2 eV2
            else
                @test ψ2 === nothing
                @info "KA vs deep_step(filter)" order level = lev[k].l eψ eV
            end
        end
    end
end
