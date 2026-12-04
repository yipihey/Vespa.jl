# smoke test of the gather profiler (BL_PROFLOG) on the CPU KA backend: one block of L23 cells on the production geometry, order 1
using Serialization, Printf, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; FFTW.set_num_threads(4)
dn, ddir = ARGS[1], ARGS[2]; w = DD.KAWork(KernelAbstractions.CPU(), Float32)
c = BL.bl_context(dn; l_base=22, order=1, dev_w=w); d0 = deserialize(joinpath(ddir, "L22.jls"))
ab(A, V) = [Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]
c.base[22] = (; lo=Tuple(Int.(c.mt.lev[22].p_abs)), psi=ab(d0.psi, d0.V), psi2=Vector{Array{Float64,3}}(), T=Vector{Array{Float64,3}}())
org = c.mt.lev[23].p_abs; B = 64; lo = (div(org[1] + 225, B) * B, div(org[2] + 225, B) * B, div(org[3] + 225, B) * B)
cells = hcat([[lo[1] + i, lo[2] + j, lo[3] + k] for i in 0:7:63, j in 0:7:63, k in 0:7:63]...)
a1, a2 = BL.gather(c, 23, cells); println("gather done: ", size(a1), " rms ", sqrt(sum(abs2, a1) / length(a1)))
