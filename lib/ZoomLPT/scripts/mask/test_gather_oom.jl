# the gather queue with the measured-budget probe and the out-of-memory retry (CPU KA backend, hooks faked): results must equal the plain run; the fake OOM must only cost retries.
using Serialization, Printf, Statistics, Random, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; Random.seed!(5); FFTW.set_num_threads(8); BL.PROFLOG[] = false
dn, ddir, lt = ARGS[1], ARGS[2], parse(Int, ARGS[3]); DS = 157.7502; BL.HPSCALE[] = DS; ENV["BL_B"] = "64"
w = DD.KAWork(KernelAbstractions.CPU(), Float32); c = BL.bl_context(dn; l_base=22, order=1, dev_w=w); d0 = deserialize(joinpath(ddir, "L22.jls"))
ab(A, V) = [DS .* Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]
c.base[22] = (; lo=Tuple(Int.(c.mt.lev[22].p_abs)), psi=ab(d0.psi, d0.V), psi2=Vector{Array{Float64,3}}(), T=Vector{Array{Float64,3}}())
org = c.mt.lev[lt].p_abs; ctr = ntuple(a -> org[a] + 225, 3); ne = 3000; cells = hcat([[ctr[1] - 64 + rand(0:127), ctr[2] - 64 + rand(0:127), ctr[3] - 64 + rand(0:127)] for _ in 1:ne]...)
a0, _ = BL.gather(c, lt, cells)                                           # plain (no hooks)
BL.BL_USED_HOOK[] = () -> 123_456_789; BL.BL_FREEMEM_HOOK[] = () -> 40 * 2^30; BL.FAKE_OOM_N[] = 3; BL.FAKE_OOM[] = 3
a1, _ = BL.gather(c, lt, cells)                                           # probe + 3 injected OOM failures
@printf("probe + injected OOM retries: max |difference| to the plain run = %.3e ; probe recorded: %s\n", maximum(abs.(a1 .- a0)), string(BL.BLOCK_PEAK))
