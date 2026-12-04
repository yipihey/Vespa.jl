# Laplacian-rms of (psi - lowpass) comp1 for given blocks (lattice lo in the p_abs frame), harness host path; same number as the "[BL asm]" log of the real run.
# usage: julia -t 8 --project=../p10 hp_lap_harness.jl <meta> <ddchain> <l0> <lt> lo1x,lo1y,lo1z lo2x,lo2y,lo2z ...
using Serialization, Printf, Statistics, FFTW, ZoomLPT, Panphasia, KernelAbstractions
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; FFTW.set_num_threads(4)
dn, ddir, l0, lt = ARGS[1], ARGS[2], parse(Int, ARGS[3]), parse(Int, ARGS[4]); los = [Tuple(parse.(Int, split(a, ","))) for a in ARGS[5:end]]
ch = BL.bl_context(dn; l_base=l0, order=1); d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0)))
ab(A, V) = [Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]; ch.base[l0] = (; lo=Tuple(Int.(ch.mt.lev[l0].p_abs)), psi=ab(d0.psi, d0.V), psi2=Vector{Array{Float64,3}}(), T=Vector{Array{Float64,3}}())
lapr(D) = sqrt(sum(abs2, D[1:end-2, 2:end-1, 2:end-1] .+ D[3:end, 2:end-1, 2:end-1] .+ D[2:end-1, 1:end-2, 2:end-1] .+ D[2:end-1, 3:end, 2:end-1] .+ D[2:end-1, 2:end-1, 1:end-2] .+ D[2:end-1, 2:end-1, 3:end] .- 6 .* D[2:end-1, 2:end-1, 2:end-1]) / (62^3))
for lo in los
    est = BL.fields_region(ch, lt, lo, lo .+ 63, [:psi])[:psi]
    plo = ntuple(a -> fld(lo[a], 2) - 3 - ch.S, 3); phi = ntuple(a -> fld(lo[a] + 63, 2) + 4 + ch.S, 3); plo, phi = BL.cubify(plo, phi)
    lp = BL.lowpass(ch, BL.fields_region(ch, lt - 1, plo, phi, [:psi])[:psi], lt, lo, (64, 64, 64)); D = est[1] .- lp[1]
    @printf("harness L%d block %s: rms(out - lowpass) comp1 %.4e ; Laplacian-rms of (out - lowpass) %.4e\n", lt, string(lo), sqrt(mean(abs2, D .- mean(D))), lapr(D))
end
