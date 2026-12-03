# R7: stage profile of dev_psi2 and dev_restricted (one 64^3 block, device-synced).  usage: julia prof2_dev.jl <meta> <ddchain> <TDIR> <l_base> [cuda]
using Serialization, Printf, Statistics, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; const P = Panphasia; const ZL = ZoomLPT; FFTW.set_num_threads(4)
dn, ddir, tdir, l0 = ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]); backend = length(ARGS) >= 5 && ARGS[5] == "cuda" ? (using CUDA; CUDABackend()) : KernelAbstractions.CPU()
w = DD.KAWork(backend, Float32); c = BL.bl_context(dn; l_base=l0, order=2, dev_w=w, dev_engine=(backend isa KernelAbstractions.CPU ? nothing : P.Engine(backend)))
c0 = BL.bl_context(dn; l_base=l0, order=1); noise(ll, np) = (g = P.level_geom(c0.pm, ll); Tuple(g.n) == Tuple(np) || error("geom"); P.level_noise(c0.e, g))
rr = ZL.music_conv_fields(dn; backend=KernelAbstractions.CPU(), T=Float64, wait=false, noise, tabs=[DD.read_tf_table(joinpath(dn, "tf1.bin"))], shift=(0, 0, 0)); mm = rr.fields[1]
d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0))); tb = deserialize(joinpath(tdir, @sprintf("T%02d.jls", l0)))
ab(A, V) = [Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]
c.base[l0] = (; delta=[permutedims(mm.levels[l0 - mm.levelmin + 1].fields[:delta], (3, 2, 1))], lo=Tuple(Int.(c.mt.lev[l0].p_abs)), psi=ab(d0.psi, d0.V), psi2=ab(d0.psi2, d0.V2), T=[Float64.(permutedims(tb.T[:, :, :, q], (3, 2, 1))) for q in 1:6])
LV = c.mt.levelmax; D = c.dev
function prof(nm, g, lo, lo2)       # warm at block lo (compile, plans, tiles), time the neighbouring block lo2 (steady state of a sweep)
    g(lo); BL.BL_PROF[] = Dict{String,Float64}(); BL.NTILE_MISS[] = 0; KernelAbstractions.synchronize(backend); t0 = time(); g(lo2); KernelAbstractions.synchronize(backend); tot = time() - t0
    @printf("[%s] total %.3f s (%d cell tiles evaluated)\n", nm, tot, BL.NTILE_MISS[]); inc = 0.0
    for (k, v) in sort(collect(BL.BL_PROF[]); by=x -> -x[2]); @printf("   %-44s %7.3f s  %5.1f %%\n", k, v, 100v / tot); occursin("inclusive", k) || (inc += v); end
    @printf("   %-44s %7.3f s  %5.1f %%\n", "untimed (allocation, launches, host)", tot - inc, 100 * (tot - inc) / tot); BL.BL_PROF[] = nothing; tot
end
org = c.mt.lev[LV].p_abs; n = c.mt.lev[LV].p_n; lo = ntuple(a -> org[a] + div(n[a], 2) - 32, 3); lo2 = lo .+ (64, 0, 0)
prof("dev_psi2 at LEV (64^3 block)", q -> BL.dev_psi2(c, D, LV, q, q .+ 63), lo, lo2)
l = LV - 1; org1 = c.mt.lev[l].p_abs; n1 = c.mt.lev[l].p_n; lr = ntuple(a -> org1[a] + div(n1[a], 2) - 32, 3); lr2 = lr .+ (64, 0, 0)
prof("dev_restricted at LEV-1 (64^3 block)", q -> BL.dev_restricted(c, D, l, q, q .+ 63), lr, lr2)
