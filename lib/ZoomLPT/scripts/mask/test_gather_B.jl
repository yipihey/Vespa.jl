# gather() with different block sizes (BL_B) on the same cells: B = 64 vs 128 vs 192 must agree to the truncation level (2-3e-4 of the field rms) and each be at the dense level.  CPU KA backend, order 1.
using Serialization, Printf, Statistics, Random, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; Random.seed!(5); FFTW.set_num_threads(8); BL.PROFLOG[] = false
dn, ddir, lt = ARGS[1], ARGS[2], parse(Int, ARGS[3]); DS = 157.7502; BL.HPSCALE[] = DS
w = DD.KAWork(KernelAbstractions.CPU(), Float32); c = BL.bl_context(dn; l_base=22, order=1, dev_w=w); d0 = deserialize(joinpath(ddir, "L22.jls")); dd = deserialize(joinpath(ddir, @sprintf("L%02d.jls", lt)))
ab(A, V) = [DS .* Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]
c.base[22] = (; lo=Tuple(Int.(c.mt.lev[22].p_abs)), psi=ab(d0.psi, d0.V), psi2=Vector{Array{Float64,3}}(), T=Vector{Array{Float64,3}}())
org = c.mt.lev[lt].p_abs; n = dd.n; refall = ab(dd.psi, dd.V); ctr = ntuple(a -> org[a] + div(n[a], 2), 3)
ne = 6000; cells = hcat([[ctr[1] - 90 + rand(0:179), ctr[2] - 90 + rand(0:179), ctr[3] - 90 + rand(0:179)] for _ in 1:ne]...)
ref = [refall[d][cells[3, e] - org[3] + 1, cells[2, e] - org[2] + 1, cells[1, e] - org[1] + 1] for d in 1:3, e in 1:ne]
rms(x) = sqrt(mean(abs2, x)); mr(x) = x .- mean(x; dims=2); res = Dict()
for B in (64, 128, 192)
    ENV["BL_B"] = string(B); t0 = time(); a1, _ = BL.gather(c, lt, cells); res[B] = a1; @printf("B=%d: %d cells, %.1f s ; rel diff vs dense (mean removed) %.3e\n", B, ne, time() - t0, rms(mr(a1) .- mr(ref)) / rms(mr(ref)))
end
@printf("B=128 vs B=64: %.3e ; B=192 vs B=64: %.3e ; B=192 vs B=128: %.3e (relative to the field rms)\n", rms(mr(res[128]) .- mr(res[64])) / rms(mr(ref)), rms(mr(res[192]) .- mr(res[64])) / rms(mr(ref)), rms(mr(res[192]) .- mr(res[128])) / rms(mr(ref)))
