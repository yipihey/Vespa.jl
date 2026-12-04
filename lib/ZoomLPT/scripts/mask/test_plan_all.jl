# the gather queue with the measured-budget probe and the out-of-memory retry (CPU KA backend, hooks faked): results must equal the plain run; the fake OOM must only cost retries.
using Serialization, Printf, Statistics, Random, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; Random.seed!(5); FFTW.set_num_threads(8); BL.PROFLOG[] = false
dn, ddir, lt = ARGS[1], ARGS[2], parse(Int, ARGS[3]); DS = 157.7502; BL.HPSCALE[] = DS; ENV["BL_B"] = "64"
w = DD.KAWork(KernelAbstractions.CPU(), Float32); c = BL.bl_context(dn; l_base=22, order=1, dev_w=w); d0 = deserialize(joinpath(ddir, "L22.jls"))
ab(A, V) = [DS .* Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]
c.base[22] = (; lo=Tuple(Int.(c.mt.lev[22].p_abs)), psi=ab(d0.psi, d0.V), psi2=Vector{Array{Float64,3}}(), T=Vector{Array{Float64,3}}())
org = c.mt.lev[lt].p_abs; ctr = ntuple(a -> org[a] + 225, 3); ne = 3000; cells = hcat([[ctr[1] - 64 + rand(0:127), ctr[2] - 64 + rand(0:127), ctr[3] - 64 + rand(0:127)] for _ in 1:ne]...)
# plan_all!: stores planned from the whole geometry up front (levels 23..lt); the gathers must then not rebuild anything, and shrink on/off must agree to the block-size level
n = c.mt.lev[lt].p_n; sel = [(cells[1, e] - org[1] + 1) + n[1] * ((cells[2, e] - org[2]) + n[2] * (cells[3, e] - org[3])) for e in 1:ne]
BL.PLAN_GEO[] = [(; level=lt, n=Tuple(n), sel=sel)]; BL.start_plan_async!(c); BL.wait_store(lt); wait(BL.PLAN_TASK[]); ids = Dict(k => objectid(v.R) for (k, v) in BL.NSTORES)
a0, _ = BL.gather(c, lt, cells); same = all(objectid(BL.NSTORES[k].R) == v for (k, v) in ids); println("stores rebuilt by the gather: ", !same, " ; levels planned: ", sort([k[4] for k in keys(ids)]))
BL.BL_SHRINK[] = false; a1, _ = BL.gather(c, lt, cells); BL.BL_SHRINK[] = true
rms(x) = sqrt(sum(abs2, x) / length(x)); @printf("shrunk blocks vs full lattice blocks: rel rms difference of psi1 = %.2e\n", rms(a0 .- a1) / rms(a1))
