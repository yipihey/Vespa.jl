# P1c: the correction-form provider vs the :music provider on a shallow (level 20) hierarchy.
#   julia --project=.. -t 8 test_deepdisp_provider.jl [RUN_1LPT RUN_2LPT]     (defaults: p1/val/L20/{a,a2}, made by deep_validate.jl / mk2lpt)
# Criteria: identical element tiling; frame-relative psi1 (all elements, relative to the target) agrees to <= 5 % rms and the bulk psi1 at the target to 5 %; psi2 to 25 %
# (the reference itself is limited: MUSIC's 2LPT source is a finite-difference stencil, 10-27 % rms off for an UNFILTERED spectrum, T0 sec. 2b / P1 sec. 1 of this report;
# the L20 test runs use the unfiltered table, the P2 filtered tables have 3 %).
using Test, Statistics, LinearAlgebra, Printf, FFTW
import ZoomLPT; const ZL = ZoomLPT
include(joinpath(@__DIR__, "..", "..", "src", "deepdisp.jl")); using .DeepDisp
FFTW.set_num_threads(1); LinearAlgebra.BLAS.set_num_threads(8)
d1 = length(ARGS) >= 1 ? ARGS[1] : "/zpool/nvme/data/tabel_scratch/deepzoom/p1/val/L20/a"
d2 = length(ARGS) >= 2 ? ARGS[2] : "/zpool/nvme/data/tabel_scratch/deepzoom/p1/val/L20/a2"
L = 100.0
sh = ZL.music_domain_shift(joinpath(d1, "log.txt")); D = ZL.music_dplus_start(joinpath(d1, "log.txt"))
m1 = ZL.read_music_generic(joinpath(d1, "ic.hdf5"); boxlength=L, shift=sh); m2 = ZL.read_music_generic(joinpath(d2, "ic.hdf5"); boxlength=L, shift=sh)
q_ref = collect(ZL.music_level_center(m1, m1.levelmax))
@printf("hierarchy levels %d..%d, shift %s, D=%.7f, q_ref=%s\n", m1.levelmin, m1.levelmax, sh, D, round.(q_ref, digits=6))
s_m = ZL.nested_sources(m1, m2; q_ref, D)
t = @elapsed s_p = ZL.nested_sources(m1, m2; q_ref, D, provider=deepdisp_provider(order=2))
@printf("provider time %.1f s\n", t)
e0 = argmin(vec(sum(abs2, s_m.qrel; dims=1)))            # element nearest to the target = reference for the frame-relative comparison
@testset "deepdisp provider vs :music (level 20)" begin
    @test s_p.qrel == s_m.qrel && s_p.V == s_m.V && s_p.levels == s_m.levels
    for o in 1:2
        om = s_m.psi[o][:, e0] .+ s_m.bulk[:, o]; op = s_p.psi[o][:, e0] .+ s_p.bulk[:, o]
        ψm = (s_m.psi[o] .+ s_m.bulk[:, o]) .- om; ψp = (s_p.psi[o] .+ s_p.bulk[:, o]) .- op
        tot = sqrt(mean((ψp .- ψm) .^ 2)) / sqrt(mean(ψm .^ 2))
        @printf("order %d: bulk psi at target: provider %s  MUSIC %s  (|diff|/|MUSIC| = %.3e)\n", o, round.(op, sigdigits=5), round.(om, sigdigits=5), norm(op .- om) / norm(om))
        @printf("order %d: frame-relative, all elements: rms(diff)/rms(MUSIC) = %.3e\n", o, tot)
        for (il, lev) in enumerate(s_m.levels)
            e = s_m.level_offsets[il]+1:s_m.level_offsets[il]+s_m.level_sizes[il]
            r = sqrt(mean((ψp[:, e] .- ψm[:, e]) .^ 2)) / sqrt(mean(ψm[:, e] .^ 2))
            lev in (7, 10, 14, 17, 20) && @printf("   level %2d (%d own cells): %.3e\n", lev, length(e), r)
        end
        @test tot <= (o == 1 ? 0.05 : 0.25)
        @test norm(op .- om) / norm(om) <= (o == 1 ? 0.05 : 0.25)
    end
end
